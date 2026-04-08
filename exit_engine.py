"""
exit_engine.py — Dynamic Exit Strategy Engine
══════════════════════════════════════════════
Implements four adaptive exit mechanisms that replace (or complement)
static TP/SL targets. Each strategy can be enabled independently in config.py.

Strategy 1 — Confidence Exit
  The ML model's direction probability is re-evaluated every poll cycle
  while a position is open. If confidence for the current trade direction
  drops below EXIT_CONFIDENCE_THRESHOLD while the trade is in profit, the
  position is closed immediately.
  Why: the model's "belief" that the trend will continue has evaporated —
  better to lock in profit now than wait for a fixed TP that may never hit.

Strategy 2 — ATR Trailing Stop
  Stop-loss dynamically follows price at a distance of EXIT_ATR_TRAIL_MULT × ATR.
  After profit reaches EXIT_ATR_TRAIL_ARM_PCT, the trail activates.
  Unlike the percentage-based trailing in risk_manager.py, this uses live
  ATR so the trail widens in volatile markets and tightens when price quiets.
  Why: adapts to the coin's current volatility, not a fixed callback %.

Strategy 3 — Market Exhaustion / Climax Detection
  Detects overbought (for longs) or oversold (for shorts) extremes using a
  composite of RSI, Stochastic, Williams %R, Bollinger %B, and MACD slope.
  An exhaustion_score of 0.0–1.0 is computed; if it exceeds
  EXIT_EXHAUSTION_THRESHOLD while the trade is in profit by at least
  EXIT_EXHAUSTION_MIN_PROFIT, the bot closes before a likely reversal.
  Why: captures profit at climax tops/bottoms before the big players unwind.

Strategy 4 — Trend-Strength Partial Close + Hold
  When TP1 is hit: close EXIT_PARTIAL_RATIO of the position (default 50%).
  Evaluate trend strength using ADX + MACD histogram + EMA alignment.
  If trend is strong (EXIT_TREND_STRONG_THRESHOLD): let the rest run with
  an ATR-based trailing stop. If trend is weak: close the remainder immediately.
  Why: captures partial profit while staying in strong trends for maximum gain.

All strategies are evaluated in order inside ExitEngine.evaluate().
The first trigger that fires wins. Strategies can be stacked — e.g. you
can run Confidence Exit + ATR Trailing + Exhaustion simultaneously.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ── Config import with safe fallbacks ─────────────────────────────────────
try:
    from config import (
        # Strategy toggles
        EXIT_USE_CONFIDENCE,
        EXIT_USE_ATR_TRAIL,
        EXIT_USE_EXHAUSTION,
        EXIT_USE_PARTIAL_HOLD,
        # Confidence exit
        EXIT_CONFIDENCE_THRESHOLD,
        EXIT_CONFIDENCE_MIN_PROFIT,
        EXIT_CONFIDENCE_CHECK_INTERVAL,
        # ATR trailing
        EXIT_ATR_TRAIL_MULT,
        EXIT_ATR_TRAIL_ARM_PCT,
        # Exhaustion detection
        EXIT_EXHAUSTION_THRESHOLD,
        EXIT_EXHAUSTION_MIN_PROFIT,
        EXIT_EXHAUSTION_RSI_LONG,
        EXIT_EXHAUSTION_RSI_SHORT,
        EXIT_EXHAUSTION_STOCH_LONG,
        EXIT_EXHAUSTION_STOCH_SHORT,
        # Partial close + hold
        EXIT_PARTIAL_RATIO,
        EXIT_TREND_STRONG_THRESHOLD,
        EXIT_PARTIAL_MIN_PROFIT,
    )
except ImportError:
    EXIT_USE_CONFIDENCE               = True
    EXIT_USE_ATR_TRAIL                = True
    EXIT_USE_EXHAUSTION               = True
    EXIT_USE_PARTIAL_HOLD             = True
    EXIT_CONFIDENCE_THRESHOLD         = 0.45
    EXIT_CONFIDENCE_MIN_PROFIT        = 0.005
    EXIT_CONFIDENCE_CHECK_INTERVAL    = 3
    EXIT_ATR_TRAIL_MULT               = 1.8
    EXIT_ATR_TRAIL_ARM_PCT            = 0.008
    EXIT_EXHAUSTION_THRESHOLD         = 0.78
    EXIT_EXHAUSTION_MIN_PROFIT        = 0.012
    EXIT_EXHAUSTION_RSI_LONG          = 76.0
    EXIT_EXHAUSTION_RSI_SHORT         = 24.0
    EXIT_EXHAUSTION_STOCH_LONG        = 82.0
    EXIT_EXHAUSTION_STOCH_SHORT       = 18.0
    EXIT_PARTIAL_RATIO                = 0.50
    EXIT_TREND_STRONG_THRESHOLD       = 0.60
    EXIT_PARTIAL_MIN_PROFIT           = 0.008


# ── Exit Decision dataclass ────────────────────────────────────────────────

@dataclass
class ExitDecision:
    """
    Returned by ExitEngine.evaluate().
    action  : "CLOSE_FULL" | "CLOSE_PARTIAL" | "HOLD" | "HOLD_TRAIL"
    reason  : human-readable explanation (shown in log + Telegram)
    partial_ratio : fraction to close (only used when action="CLOSE_PARTIAL")
    confidence    : ML confidence at time of decision (for logging)
    exhaustion    : exhaustion score (0-1) if computed
    trend_score   : trend strength score (0-1) if computed
    atr_trail_sl  : new ATR-based trailing SL price (if active)
    """
    action:        str   = "HOLD"
    reason:        str   = ""
    partial_ratio: float = 0.0
    confidence:    float = 0.0
    exhaustion:    float = 0.0
    trend_score:   float = 0.0
    atr_trail_sl:  Optional[float] = None


# ── ExitEngine ─────────────────────────────────────────────────────────────

class ExitEngine:
    """
    Evaluates all enabled exit strategies on every poll cycle for each
    open position. Returns an ExitDecision — the caller (main.py) acts on it.

    State per symbol:
      _atr_trail_peaks : highest/lowest price reached since ATR trail armed
      _partial_done    : set of symbols where the partial close already fired
      _last_conf_check : timestamp of last confidence evaluation
      _conf_below_count: consecutive polls where confidence was below threshold
    """

    def __init__(self):
        self._atr_trail_peaks:  dict = {}   # symbol → peak price
        self._partial_done:     set  = set()
        self._last_conf_check:  dict = {}
        self._conf_below_count: dict = {}

    # ── Main entry point ──────────────────────────────────────────────────

    def evaluate(
        self,
        symbol:        str,
        side:          str,          # "LONG" | "SHORT"
        entry:         float,
        current_price: float,
        df:            pd.DataFrame, # inference df with all indicators
        ml_engine,                   # MLEngine instance (for re-predict)
        equity_curve:  list,
        is_weekend:    bool = False,
    ) -> ExitDecision:
        """
        Run all enabled exit strategies in priority order.
        Returns the first decision that is not HOLD, or HOLD if nothing fires.
        """
        decision = ExitDecision()

        profit_pct = self._profit_pct(side, entry, current_price)
        atr        = self._get_atr(df)

        # ── Strategy 1: ATR Trailing Stop (highest priority — pure protection) ─
        if EXIT_USE_ATR_TRAIL:
            d = self._check_atr_trail(symbol, side, entry, current_price, atr)
            if d.action != "HOLD":
                return d

        # ── Strategy 2: Confidence Exit ───────────────────────────────────
        if EXIT_USE_CONFIDENCE:
            d = self._check_confidence(
                symbol, side, entry, current_price, profit_pct,
                df, ml_engine, equity_curve, is_weekend,
            )
            if d.action != "HOLD":
                return d

        # ── Strategy 3: Exhaustion / Climax Detection ─────────────────────
        if EXIT_USE_EXHAUSTION:
            d = self._check_exhaustion(symbol, side, profit_pct, df)
            if d.action != "HOLD":
                return d

        # ── Strategy 4: Partial Close + Trend Hold ────────────────────────
        if EXIT_USE_PARTIAL_HOLD and symbol not in self._partial_done:
            d = self._check_partial_hold(
                symbol, side, profit_pct, df, current_price, entry, atr
            )
            if d.action != "HOLD":
                if d.action == "CLOSE_PARTIAL":
                    self._partial_done.add(symbol)
                return d

        # Update ATR trail peak even when holding
        if EXIT_USE_ATR_TRAIL and profit_pct >= EXIT_ATR_TRAIL_ARM_PCT:
            self._update_atr_peak(symbol, side, current_price)

        return ExitDecision(action="HOLD", reason="No exit signal")

    def clear(self, symbol: str):
        """Call when a position is fully closed."""
        self._atr_trail_peaks.pop(symbol, None)
        self._partial_done.discard(symbol)
        self._last_conf_check.pop(symbol, None)
        self._conf_below_count.pop(symbol, None)

    def partial_fired(self, symbol: str) -> bool:
        return symbol in self._partial_done

    # ── Strategy 1: ATR Trailing Stop ────────────────────────────────────

    def _check_atr_trail(
        self,
        symbol:        str,
        side:          str,
        entry:         float,
        price:         float,
        atr:           float,
    ) -> ExitDecision:
        """
        ATR-based trailing stop.
        - Arms when profit >= EXIT_ATR_TRAIL_ARM_PCT.
        - Trail distance = EXIT_ATR_TRAIL_MULT × ATR.
        - LONG: trail_sl = peak × (1 - (ATR_MULT × ATR / peak))
        - SHORT: trail_sl = trough × (1 + (ATR_MULT × ATR / trough))
        """
        if atr <= 0:
            return ExitDecision(action="HOLD")

        profit_pct = self._profit_pct(side, entry, price)
        if profit_pct < EXIT_ATR_TRAIL_ARM_PCT:
            return ExitDecision(action="HOLD")

        # Update peak
        self._update_atr_peak(symbol, side, price)
        peak = self._atr_trail_peaks.get(symbol)
        if peak is None:
            return ExitDecision(action="HOLD")

        if side == "LONG":
            trail_dist = EXIT_ATR_TRAIL_MULT * atr
            trail_sl   = peak - trail_dist
            if price <= trail_sl:
                return ExitDecision(
                    action       = "CLOSE_FULL",
                    reason       = (
                        f"ATR Trail | peak={peak:.4f} | "
                        f"trail_sl={trail_sl:.4f} | "
                        f"dist={trail_dist:.4f} ({EXIT_ATR_TRAIL_MULT}×ATR)"
                    ),
                    atr_trail_sl = trail_sl,
                )
        else:  # SHORT
            trail_dist = EXIT_ATR_TRAIL_MULT * atr
            trail_sl   = peak + trail_dist
            if price >= trail_sl:
                return ExitDecision(
                    action       = "CLOSE_FULL",
                    reason       = (
                        f"ATR Trail | trough={peak:.4f} | "
                        f"trail_sl={trail_sl:.4f} | "
                        f"dist={trail_dist:.4f} ({EXIT_ATR_TRAIL_MULT}×ATR)"
                    ),
                    atr_trail_sl = trail_sl,
                )

        return ExitDecision(
            action       = "HOLD",
            atr_trail_sl = peak - EXIT_ATR_TRAIL_MULT * atr if side == "LONG"
                           else peak + EXIT_ATR_TRAIL_MULT * atr,
        )

    def _update_atr_peak(self, symbol: str, side: str, price: float):
        if side == "LONG":
            self._atr_trail_peaks[symbol] = max(
                self._atr_trail_peaks.get(symbol, price), price
            )
        else:
            self._atr_trail_peaks[symbol] = min(
                self._atr_trail_peaks.get(symbol, price), price
            )

    # ── Strategy 2: Confidence Exit ──────────────────────────────────────

    def _check_confidence(
        self,
        symbol:        str,
        side:          str,
        entry:         float,
        price:         float,
        profit_pct:    float,
        df:            pd.DataFrame,
        ml_engine,
        equity_curve:  list,
        is_weekend:    bool,
    ) -> ExitDecision:
        """
        Re-run ML predict on the current bar. If confidence in the
        trade direction drops below EXIT_CONFIDENCE_THRESHOLD while
        the position is in profit, close it.

        Rate-limited by EXIT_CONFIDENCE_CHECK_INTERVAL (poll cycles).
        Requires 2 consecutive low-confidence readings before closing
        (prevents false triggers on a single noisy bar).
        """
        if profit_pct < EXIT_CONFIDENCE_MIN_PROFIT:
            # Not enough profit to justify an early exit
            return ExitDecision(action="HOLD")

        # Rate limit: only check every N poll cycles per symbol
        now     = time.monotonic()
        last_ts = self._last_conf_check.get(symbol, 0.0)
        if now - last_ts < EXIT_CONFIDENCE_CHECK_INTERVAL:
            return ExitDecision(action="HOLD")
        self._last_conf_check[symbol] = now

        try:
            pred = ml_engine.predict(df, equity_curve=equity_curve,
                                     is_weekend=is_weekend)
        except Exception as e:
            logger.debug(f"[{symbol}] confidence check predict error: {e}")
            return ExitDecision(action="HOLD")

        # Direction confidence: probability that the current direction continues
        if side == "LONG":
            conf = pred.get("long_prob", 0.5)
        else:
            conf = pred.get("short_prob", 0.5)

        # Track consecutive low-confidence readings
        if conf < EXIT_CONFIDENCE_THRESHOLD:
            self._conf_below_count[symbol] = self._conf_below_count.get(symbol, 0) + 1
        else:
            self._conf_below_count[symbol] = 0

        logger.debug(
            f"[{symbol}] Confidence check: {side} conf={conf:.2%} "
            f"(below={self._conf_below_count.get(symbol,0)}/2 needed)"
        )

        # Require 2 consecutive low readings to avoid single-bar false triggers
        if self._conf_below_count.get(symbol, 0) >= 2:
            return ExitDecision(
                action     = "CLOSE_FULL",
                reason     = (
                    f"Confidence Exit | {side} prob={conf:.2%} < "
                    f"{EXIT_CONFIDENCE_THRESHOLD:.2%} for 2 bars | "
                    f"profit={profit_pct:.2%}"
                ),
                confidence = conf,
            )

        return ExitDecision(action="HOLD", confidence=conf)

    # ── Strategy 3: Exhaustion / Climax Detection ─────────────────────────

    def _check_exhaustion(
        self,
        symbol:     str,
        side:       str,
        profit_pct: float,
        df:         pd.DataFrame,
    ) -> ExitDecision:
        """
        Composite market exhaustion score (0–1).
        Components (each 0–1, averaged):
          - RSI extreme (>76 for long exit, <24 for short exit)
          - Stochastic extreme (>82 for long, <18 for short)
          - Williams %R extreme (>-10 for long, <-90 for short)
          - Bollinger %B extreme (>0.95 for long, <0.05 for short)
          - MACD histogram slope reversal (histogram turning against direction)
          - Volume spike (vol_ratio > 2.0 — climax volume)

        If exhaustion_score >= EXIT_EXHAUSTION_THRESHOLD AND
        profit_pct >= EXIT_EXHAUSTION_MIN_PROFIT → close position.
        """
        if profit_pct < EXIT_EXHAUSTION_MIN_PROFIT:
            return ExitDecision(action="HOLD")

        score, components = self._exhaustion_score(side, df)

        logger.debug(
            f"[{symbol}] Exhaustion: {score:.2f} | "
            f"{' '.join(f'{k}={v:.2f}' for k,v in components.items())}"
        )

        if score >= EXIT_EXHAUSTION_THRESHOLD:
            comp_str = " | ".join(f"{k}:{v:.2f}" for k, v in components.items())
            return ExitDecision(
                action     = "CLOSE_FULL",
                reason     = (
                    f"Exhaustion/Climax | score={score:.2f} ≥ "
                    f"{EXIT_EXHAUSTION_THRESHOLD:.2f} | {comp_str} | "
                    f"profit={profit_pct:.2%}"
                ),
                exhaustion = score,
            )

        return ExitDecision(action="HOLD", exhaustion=score)

    def _exhaustion_score(self, side: str, df: pd.DataFrame) -> Tuple[float, dict]:
        """Compute 0–1 exhaustion score from indicator extremes."""
        row = df.iloc[-1]
        prev = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]

        def get(col, default=0.0):
            return float(row.get(col, default)) if col in df.columns else default

        scores = {}
        is_long = (side == "LONG")

        # RSI extreme
        rsi = get("rsi", 50)
        if is_long:
            scores["rsi"] = max(0.0, (rsi - EXIT_EXHAUSTION_RSI_LONG) /
                                (100 - EXIT_EXHAUSTION_RSI_LONG))
        else:
            scores["rsi"] = max(0.0, (EXIT_EXHAUSTION_RSI_SHORT - rsi) /
                                EXIT_EXHAUSTION_RSI_SHORT)

        # Stochastic extreme
        stoch = get("stoch_k", 50)
        if is_long:
            scores["stoch"] = max(0.0, (stoch - EXIT_EXHAUSTION_STOCH_LONG) /
                                  (100 - EXIT_EXHAUSTION_STOCH_LONG))
        else:
            scores["stoch"] = max(0.0, (EXIT_EXHAUSTION_STOCH_SHORT - stoch) /
                                  EXIT_EXHAUSTION_STOCH_SHORT)

        # Williams %R extreme (-100 to 0; near 0 = overbought, near -100 = oversold)
        wr = get("williams_r", -50)
        if is_long:
            scores["wr"] = max(0.0, (wr + 10) / 10)   # >-10 → score > 0
        else:
            scores["wr"] = max(0.0, (-90 - wr) / 10)  # <-90 → score > 0

        # Bollinger %B (0=bottom band, 1=top band, >1 or <0 = extreme)
        bb_pct = get("bb_pct", 0.5)
        if is_long:
            scores["bb"] = max(0.0, min(1.0, (bb_pct - 0.92) / 0.08))
        else:
            scores["bb"] = max(0.0, min(1.0, (0.08 - bb_pct) / 0.08))

        # MACD histogram slope reversal (hist turning against direction)
        hist_now  = get("macd_hist", 0)
        hist_prev = float(prev.get("macd_hist", 0)) if "macd_hist" in df.columns else 0
        if is_long:
            # Histogram was positive but now decreasing
            slope_against = (hist_now < hist_prev) and (hist_now > 0)
        else:
            # Histogram was negative but now increasing
            slope_against = (hist_now > hist_prev) and (hist_now < 0)
        scores["macd_turn"] = 1.0 if slope_against else 0.0

        # Volume climax (vol_ratio > 2× average signals potential exhaustion)
        vol_ratio = get("vol_ratio", 1.0)
        scores["vol_climax"] = min(1.0, max(0.0, (vol_ratio - 2.0) / 1.5))

        composite = float(np.mean(list(scores.values())))
        return composite, scores

    # ── Strategy 4: Partial Close + Trend Hold ────────────────────────────

    def _check_partial_hold(
        self,
        symbol:        str,
        side:          str,
        profit_pct:    float,
        df:            pd.DataFrame,
        price:         float,
        entry:         float,
        atr:           float,
    ) -> ExitDecision:
        """
        When profit reaches EXIT_PARTIAL_MIN_PROFIT:
          - Close EXIT_PARTIAL_RATIO of position (default 50%).
          - Evaluate trend strength.
          - If strong (score >= EXIT_TREND_STRONG_THRESHOLD):
              return HOLD_TRAIL → let remainder run with ATR trail.
          - If weak:
              return CLOSE_PARTIAL (caller will close the remaining 50% too).

        Trend strength score (0–1) from:
          ADX > 25 (40%), MACD histogram direction (30%), EMA alignment (30%)
        """
        if profit_pct < EXIT_PARTIAL_MIN_PROFIT:
            return ExitDecision(action="HOLD")

        trend_score = self._trend_strength(side, df)

        logger.debug(
            f"[{symbol}] Partial Hold check: profit={profit_pct:.2%} | "
            f"trend_score={trend_score:.2f}"
        )

        if trend_score >= EXIT_TREND_STRONG_THRESHOLD:
            # Trend is strong — close partial, let the rest ride with ATR trail
            return ExitDecision(
                action        = "CLOSE_PARTIAL",
                reason        = (
                    f"Partial Close {EXIT_PARTIAL_RATIO:.0%} | "
                    f"trend=STRONG ({trend_score:.2f} ≥ {EXIT_TREND_STRONG_THRESHOLD}) | "
                    f"remainder rides ATR trail"
                ),
                partial_ratio = EXIT_PARTIAL_RATIO,
                trend_score   = trend_score,
            )
        else:
            # Trend is weakening — close partial and let caller manage the rest
            # (the rest will be closed by normal TP/SL logic)
            return ExitDecision(
                action        = "CLOSE_PARTIAL",
                reason        = (
                    f"Partial Close {EXIT_PARTIAL_RATIO:.0%} | "
                    f"trend=WEAK ({trend_score:.2f} < {EXIT_TREND_STRONG_THRESHOLD}) | "
                    f"remainder on normal SL/TP"
                ),
                partial_ratio = EXIT_PARTIAL_RATIO,
                trend_score   = trend_score,
            )

    def _trend_strength(self, side: str, df: pd.DataFrame) -> float:
        """
        Composite trend strength score (0–1).
        Components:
          ADX ≥ 25 (0.40 weight): strong trend present
          MACD histogram aligned with direction (0.30 weight)
          EMA fast > EMA slow for LONG / reversed for SHORT (0.30 weight)
        """
        row = df.iloc[-1]
        is_long = (side == "LONG")

        def get(col, default=0.0):
            return float(row.get(col, default)) if col in df.columns else default

        # ADX component (0 to 1)
        adx = get("adx", 0)
        adx_score = min(1.0, max(0.0, (adx - 15) / 25))   # 0 at ADX=15, 1 at ADX=40

        # MACD histogram aligned with direction
        hist = get("macd_hist", 0)
        macd_score = 1.0 if (is_long and hist > 0) or (not is_long and hist < 0) else 0.0

        # EMA alignment
        ema_diff = get("ema_diff", 0)   # (ema_fast - ema_slow) / ema_slow
        ema_score = min(1.0, max(0.0, abs(ema_diff) * 50))  # bigger divergence = stronger
        if is_long and ema_diff < 0:
            ema_score = 0.0
        elif not is_long and ema_diff > 0:
            ema_score = 0.0

        composite = 0.40 * adx_score + 0.30 * macd_score + 0.30 * ema_score
        return float(composite)

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _profit_pct(side: str, entry: float, price: float) -> float:
        if entry <= 0:
            return 0.0
        if side == "LONG":
            return (price - entry) / entry
        else:
            return (entry - price) / entry

    @staticmethod
    def _get_atr(df: pd.DataFrame) -> float:
        if "atr" in df.columns:
            return float(df["atr"].iloc[-1])
        return 0.0
