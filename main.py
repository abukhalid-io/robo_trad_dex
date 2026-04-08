"""
main.py — Bitget Trading Bot v4.2
══════════════════════════════════
Changes v4.2:
  - Risk metrics (Sharpe, Sortino, Calmar, Kelly, PF, VaR, CVaR) now fully
    wired to Telegram status — no more zeroes.
  - Calmar ratio fixed: requires 30+ trades, exponent capped at 100.
  - Dynamic leverage now uses 8 metrics (added Sortino, PF, VaR, streak).
  - Position Holding (HOLD_TREND_*): when all TPs hit, bot checks trend
    strength and holds the remaining position with an ATR trail instead
    of immediately closing. Configurable from config.py.
  - MIN_NOTIONAL_USDT guard: prevents error [45111].
"""

import os
import sys
import csv
import time
import logging
import signal
import multiprocessing
from datetime import datetime, timezone
from collections import defaultdict

import pandas as pd

multiprocessing.freeze_support()

from config import (
    SYMBOLS, TIMEFRAME, TREND_TIMEFRAME, POLL_INTERVAL,
    MAX_OPEN_POSITIONS, COMPOUNDING, INITIAL_CAPITAL,
    LOG_FILE, LOG_LEVEL, TRADE_HISTORY_FILE,
    LEVERAGE, FIXED_SL_PCT, TP_LEVELS, TP1_SL_ADVANCE, TRAIL_AFTER_TP1,
    ADV_CONFIG, ADV_MIN_SCORE,
    WEEKEND_LEVERAGE_MIN, WEEKEND_LEVERAGE_MAX, WEEKEND_MAX_POSITIONS,
    REGIME_SKIP_HIGH_VOL, REGIME_REDUCE_SIZE_RANGING,
    ICT_MIN_SCORE, ICT_SILVER_BULLET_OVERRIDE,
    HIGH_PRICE_THRESHOLD, HIGH_PRICE_LEV_MIN, HIGH_PRICE_LEV_MAX,
    API_INFERENCE_CANDLES, DATA_CACHE_TTL,
    MP_TRAINING_WORKERS, MP_TRAINING_BATCH_SIZE,
    EXIT_USE_CONFIDENCE, EXIT_USE_ATR_TRAIL,
    EXIT_USE_EXHAUSTION, EXIT_USE_PARTIAL_HOLD,
    EXIT_PARTIAL_RATIO, EXIT_TREND_STRONG_THRESHOLD,
    MIN_NOTIONAL_USDT, MAX_POSITION_USDT, MIN_POSITION_USDT,
    # Position holding
    HOLD_TREND_ENABLED, HOLD_TREND_ADX_MIN, HOLD_TREND_SCORE_MIN,
    HOLD_TREND_ATR_MULT, HOLD_TREND_MAX_BARS,
)
from exit_engine       import ExitEngine
from bitget_client     import BitgetClient
from data_manager      import DataManager
from training_worker   import TrainingEngine, DataFetcher
from indicators        import compute_features, get_signal_conditions, detect_regime
from ml_engine         import MLEngine
from risk_manager      import RiskManager
from telegram_handler  import TelegramHandler
from ict_engine        import run_ict_analysis, ICTAnalysis
from state_manager     import StateManager
from risk_metrics      import (
    build_risk_report, build_portfolio_report,
    compare_portfolios, MetricsState,
)
from advanced_indicators import add_all_advanced_features, compute_advanced_score

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("main")


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_weekend_session() -> bool:
    """Fri 20:00 UTC → Mon 08:00 UTC."""
    now = datetime.now(timezone.utc)
    wd, h = now.weekday(), now.hour
    return (wd == 4 and h >= 20) or wd == 5 or wd == 6 or (wd == 0 and h < 8)


def _safe_sym(symbol: str) -> str:
    return symbol.replace("/", "_").replace(":", "_")


def _trend_strength_score(df: pd.DataFrame, side: str) -> float:
    """
    Compute 0–1 trend strength for position holding decisions.
    Components: ADX (40%), MACD histogram aligned (30%), EMA alignment (30%).
    """
    row     = df.iloc[-1]
    is_long = (side == "LONG")

    def get(col, default=0.0):
        return float(row[col]) if col in df.columns else default

    adx       = get("adx", 0)
    adx_score = min(1.0, max(0.0, (adx - 15) / 25))   # 0 at ADX=15, 1 at ADX=40

    hist       = get("macd_hist", 0)
    macd_score = 1.0 if (is_long and hist > 0) or (not is_long and hist < 0) else 0.0

    ema_diff   = get("ema_diff", 0)
    ema_score  = min(1.0, max(0.0, abs(ema_diff) * 50))
    if (is_long and ema_diff < 0) or (not is_long and ema_diff > 0):
        ema_score = 0.0

    return float(0.40 * adx_score + 0.30 * macd_score + 0.30 * ema_score)


# ── TradingBot ─────────────────────────────────────────────────────────────────

class TradingBot:

    def __init__(self):
        logger.info("=" * 65)
        logger.info("  BITGET TRADING BOT v4.2 — Decoupled Architecture")
        logger.info(f"  Workers: {MP_TRAINING_WORKERS} | Pairs: {len(SYMBOLS)}")
        logger.info(f"  Timeframe: {TIMEFRAME}/{TREND_TIMEFRAME}")
        logger.info(f"  Position Hold: {'ON' if HOLD_TREND_ENABLED else 'OFF'}")
        logger.info("=" * 65)

        self.client   = BitgetClient()
        self.risk     = RiskManager()
        self.telegram = TelegramHandler()
        self.data_mgr = DataManager(self.client)

        self.training_engine = TrainingEngine(
            data_manager = self.data_mgr,
            models_dir   = "models",
            project_root = os.path.abspath("."),
        )
        self.data_fetcher = DataFetcher(
            data_manager    = self.data_mgr,
            training_engine = self.training_engine,
        )

        self.state_mgr     = StateManager(INITIAL_CAPITAL)
        self.metrics_state = MetricsState()
        self.exit_engine   = ExitEngine()
        logger.info(self.state_mgr.summary())

        # Load ML models
        self.ml_engines: dict[str, MLEngine] = {}
        loaded = 0
        for sym in SYMBOLS:
            engine = MLEngine(sym)
            if engine.load():
                loaded += 1
            self.ml_engines[sym] = engine
        logger.info(f"ML engines: {loaded}/{len(SYMBOLS)} loaded from disk")

        self.open_trades: dict[str, dict] = {}
        self.tp_status:   dict[str, list] = defaultdict(list)
        self._model_mtime: dict[str, float] = {}

        # Position holding state: tracks how many bars position held beyond all TPs
        self._hold_bars: dict[str, int] = {}

        self.running = True
        signal.signal(signal.SIGINT,  self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

        self._init_csv()
        self._sync_open_positions()

        self.training_engine.start()
        self.data_fetcher.start(fetch_immediately=True)

        from config import MODEL_FORMAT
        self.telegram.send_info(
            f"Bot v4.2 started — {MP_TRAINING_WORKERS} workers | "
            f"{len(SYMBOLS)} pairs | {TIMEFRAME}/{TREND_TIMEFRAME} | "
            f"Format: {MODEL_FORMAT.upper()} | "
            f"Hold: {'ON' if HOLD_TREND_ENABLED else 'OFF'}"
        )

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def _shutdown(self, *_):
        logger.info("Shutdown requested...")
        self.running = False
        self.data_fetcher.stop()
        self.training_engine.stop()
        self.telegram.send_info("Bot stopped.")
        sys.exit(0)

    # ── CSV ────────────────────────────────────────────────────────────────────

    def _init_csv(self):
        if not os.path.exists(TRADE_HISTORY_FILE):
            with open(TRADE_HISTORY_FILE, "w", newline="") as f:
                csv.writer(f).writerow([
                    "time", "symbol", "side", "entry", "exit",
                    "size", "leverage", "pnl_usdt", "pnl_pct", "reason"
                ])

    def _log_trade(self, symbol, side, entry, exit_p, size, leverage, pnl, reason):
        pnl_pct = pnl / (entry * size / leverage) if entry and size else 0
        with open(TRADE_HISTORY_FILE, "a", newline="") as f:
            csv.writer(f).writerow([
                datetime.now(timezone.utc).isoformat(), symbol, side, entry,
                exit_p, size, leverage, round(pnl, 4), round(pnl_pct, 4), reason
            ])

    def _load_trades_df(self, symbol: str = None) -> pd.DataFrame:
        if not os.path.exists(TRADE_HISTORY_FILE):
            return pd.DataFrame(columns=["pnl_usdt", "pnl_pct"])
        try:
            df = pd.read_csv(TRADE_HISTORY_FILE)
            if symbol and "symbol" in df.columns:
                df = df[df["symbol"] == symbol]
            for col in ["pnl_usdt", "pnl_pct"]:
                if col not in df.columns:
                    df[col] = 0.0
            return df[["pnl_usdt", "pnl_pct"]].dropna()
        except Exception:
            return pd.DataFrame(columns=["pnl_usdt", "pnl_pct"])

    # ── Risk report helper ─────────────────────────────────────────────────────

    def _get_risk_report(self, symbol: str):
        """Build RiskReport for a symbol — used in leverage decisions."""
        return build_risk_report(symbol, self._load_trades_df(symbol), INITIAL_CAPITAL)

    def _get_all_symbol_reports(self) -> list:
        return [self._get_risk_report(s) for s in SYMBOLS]

    # ── Position recovery ──────────────────────────────────────────────────────

    def _sync_open_positions(self):
        logger.info("Checking Bitget for existing open positions...")
        try:
            positions = self.client.fetch_positions()
        except Exception as e:
            logger.error(f"fetch_positions error: {e}")
            return
        if not positions:
            logger.info("No open positions found.")
            return
        for pos in positions:
            raw_sym  = pos.get("symbol", "")
            symbol   = f"{raw_sym.replace('USDT', '')}/USDT:USDT"
            side     = "LONG" if pos.get("holdSide", "long") == "long" else "SHORT"
            size     = float(pos.get("total", 0))
            entry    = float(pos.get("averageOpenPrice") or pos.get("openPriceAvg") or 0)
            leverage = int(float(pos.get("leverage", LEVERAGE)))
            if size == 0 or entry == 0:
                continue
            sl  = entry * (1 - FIXED_SL_PCT if side == "LONG" else 1 + FIXED_SL_PCT)
            tps = []
            for lvl in TP_LEVELS:
                dist  = entry * lvl["pct"]
                price = (entry + dist) if side == "LONG" else (entry - dist)
                tps.append({"price": price, "close_ratio": lvl["close_ratio"]})
            self.open_trades[symbol] = {
                "side": side, "entry": entry, "size": size,
                "leverage": leverage, "sl": sl, "tps": tps,
                "remaining": 1.0, "time": datetime.now(timezone.utc),
                "df_snap": None, "equity_snap": None,
                "holding": False,   # not in hold-trend mode
            }
            self.tp_status[symbol] = [False] * len(tps)
            self.risk.init_trailing(symbol, entry, side)
            logger.info(f"  Recovered: {symbol} {side} @ {entry:.6f} | {leverage}x")
            self.telegram.send_info(
                f"Recovered: {symbol} {side} @ {entry:.6f} | {leverage}x"
            )
        if self.open_trades:
            logger.info(f"Synced {len(self.open_trades)} open position(s).")

    # ── Hot-reload ─────────────────────────────────────────────────────────────

    def _reload_if_updated(self, symbol: str):
        path = os.path.join("models", f"{_safe_sym(symbol)}.pkl")
        if not os.path.exists(path):
            return
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return
        if mtime > self._model_mtime.get(symbol, 0):
            if self.ml_engines[symbol].load():
                self._model_mtime[symbol] = mtime
                logger.info(f"[{symbol}] Model hot-swapped")

    # ── Data helpers ───────────────────────────────────────────────────────────

    def _get_df(self, symbol: str, timeframe: str,
                add_advanced: bool = True) -> pd.DataFrame | None:
        raw = self.data_mgr.fetch_inference_df(
            symbol, timeframe, limit=API_INFERENCE_CANDLES, ttl=DATA_CACHE_TTL
        )
        if raw is None or len(raw) < 30:
            return None
        try:
            df = compute_features(raw)
            if add_advanced:
                df = add_all_advanced_features(df, ADV_CONFIG)
            return df
        except Exception as e:
            logger.warning(f"[{symbol}] compute_features: {e}")
            return None

    def _inject_extras(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        try:
            fr = self.client.fetch_funding_rate(symbol)
            oi = self.client.fetch_open_interest(symbol)
            df["funding_rate"]  = fr.get("current_rate", 0.0)
            df["oi_change_pct"] = oi.get("oi_change_pct", 0.0)
        except Exception:
            df["funding_rate"]  = 0.0
            df["oi_change_pct"] = 0.0
        return df

    def _equity_curve(self, symbol: str) -> list:
        return self._get_risk_report(symbol).equity_curve or [INITIAL_CAPITAL]

    # ── Signal logic ───────────────────────────────────────────────────────────

    def _decide_entry(self, symbol: str, df: pd.DataFrame,
                      df_trend: pd.DataFrame,
                      weekend: bool = False) -> tuple:
        now_utc = datetime.now(timezone.utc)
        conds   = get_signal_conditions(df)

        regime = detect_regime(df)
        if REGIME_SKIP_HIGH_VOL and regime["is_high_vol"]:
            logger.info(f"[{symbol}] HIGH_VOL (ATR×{regime['atr_ratio']:.2f}) — skip")
            return "", ICTAnalysis(), regime

        df_ml   = self._inject_extras(df.copy(), symbol)
        ml_pred = self.ml_engines[symbol].predict(
            df_ml, equity_curve=self._equity_curve(symbol), is_weekend=weekend,
        )
        ml_sig    = ml_pred["signal"]
        conf      = ml_pred["confidence"]
        threshold = ml_pred.get("threshold", 0.60)

        trend_conds = get_signal_conditions(df_trend)
        trend_long  = trend_conds["above_trend_ema"]
        trend_short = not trend_conds["above_trend_ema"]

        bull_ct = sum([
            conds["ema_cross_up"], conds["rsi_oversold"],
            conds["macd_cross_up"], conds["bb_bounce_low"],
            conds["vol_surge"],    conds["stoch_cross_up"],
        ])
        bear_ct = sum([
            conds["ema_cross_down"], conds["rsi_overbought"],
            conds["macd_cross_down"], conds["bb_rejection_hi"],
            conds["vol_surge"],      conds["stoch_cross_down"],
        ])

        extra = 1 if regime["is_ranging"] else 0
        ict   = run_ict_analysis(df, now_utc)
        adv   = compute_advanced_score(df)
        empty = ICTAnalysis()

        if ml_sig == "LONG" and bull_ct >= (2 + extra) and trend_long:
            logger.info(
                f"[{symbol}] LONG | ML:{conf:.2%}>{threshold:.0%} "
                f"Bulls:{bull_ct} ICT:{ict.long_score:.0f} "
                f"ADV:{adv['long_score']:.0f} {regime['regime']}"
            )
            for r in ict.reasons_long:
                logger.info(f"  {r}")
            if adv["long_score"] >= ADV_MIN_SCORE or ict.long_score >= ICT_SILVER_BULLET_OVERRIDE:
                return "LONG", ict, regime
            logger.info(f"[{symbol}] LONG filtered (ADV/ICT too low)")

        if ml_sig == "SHORT" and bear_ct >= (2 + extra) and trend_short:
            logger.info(
                f"[{symbol}] SHORT | ML:{conf:.2%}>{threshold:.0%} "
                f"Bears:{bear_ct} ICT:{ict.short_score:.0f} "
                f"ADV:{adv['short_score']:.0f} {regime['regime']}"
            )
            for r in ict.reasons_short:
                logger.info(f"  {r}")
            if adv["short_score"] >= ADV_MIN_SCORE or ict.short_score >= ICT_SILVER_BULLET_OVERRIDE:
                return "SHORT", ict, regime
            logger.info(f"[{symbol}] SHORT filtered (ADV/ICT too low)")

        if ict.in_silver_bullet and conf >= threshold:
            sb      = ict.silver_bullet_dir
            ict_scr = ict.long_score if sb == "LONG" else ict.short_score
            adv_ok  = adv["long_score" if sb == "LONG" else "short_score"] >= ADV_MIN_SCORE
            if sb == "LONG" and trend_long and (adv_ok or ict_scr >= ICT_SILVER_BULLET_OVERRIDE):
                logger.info(f"[{symbol}] Silver Bullet LONG")
                return "LONG", ict, regime
            if sb == "SHORT" and trend_short and (adv_ok or ict_scr >= ICT_SILVER_BULLET_OVERRIDE):
                logger.info(f"[{symbol}] Silver Bullet SHORT")
                return "SHORT", ict, regime

        return "", empty, regime

    # ── Trade entry ────────────────────────────────────────────────────────────

    def _enter_trade(self, symbol: str, side: str, df: pd.DataFrame,
                     ict=None, regime: dict = None, weekend: bool = False):
        balance = self.client.fetch_balance() if COMPOUNDING else INITIAL_CAPITAL
        price   = self.client.get_current_price(symbol)
        atr_val = float(df["atr"].iloc[-1])
        atr_pct = float(df["atr_pct"].iloc[-1])
        rep     = self._get_risk_report(symbol)

        # ── Build leverage kwargs with all 8 risk metrics ────────────────────
        lev_kw = dict(
            atr_pct    = atr_pct,
            calmar     = rep.calmar_ratio,
            mdd        = rep.max_drawdown,
            kelly      = rep.kelly_pct,
            win_rate   = self.state_mgr.win_rate,
            sortino    = rep.sortino_ratio,
            profit_fac = rep.profit_factor if rep.profit_factor < 50 else 2.0,
            var_pct    = (rep.var_95 / balance) if balance > 0 else 0.0,
            streak_loss= rep.max_loss_streak,
        )

        # ── Priority 1: Weekend (ALL symbols forced) ────────────────────────
        if weekend:
            lev_kw.update(
                lev_override_min = WEEKEND_LEVERAGE_MIN,
                lev_override_max = WEEKEND_LEVERAGE_MAX,
            )
            logger.info(
                f"[{symbol}] 🌙 Weekend override: "
                f"{WEEKEND_LEVERAGE_MIN}-{WEEKEND_LEVERAGE_MAX}x (all pairs)"
            )
        # ── Priority 2: High-price weekday ──────────────────────────────────
        elif price > HIGH_PRICE_THRESHOLD:
            lev_kw.update(
                lev_override_min = HIGH_PRICE_LEV_MIN,
                lev_override_max = HIGH_PRICE_LEV_MAX,
            )
            logger.info(
                f"[{symbol}] 💰 High-price lev: "
                f"{HIGH_PRICE_LEV_MIN}-{HIGH_PRICE_LEV_MAX}x (price={price:,.0f})"
            )

        leverage = self.risk.get_leverage(**lev_kw)

        self.metrics_state.update_report(rep)
        self.client.set_margin_mode(symbol)
        for ls in ["long", "short"]:
            self.client.set_leverage(symbol, leverage, side=ls)

        sl   = self.risk.calc_sl(price, side, atr_val)
        tps  = self.risk.calc_tp_levels(price, side, atr_val)

        # ── Kelly Criterion Position Sizing ───────────────────────────────────
        regime_str = regime.get("regime", "TRENDING") if regime else "TRENDING"
        risk_pct = self.risk.get_kelly_risk(
            win_rate    = self.state_mgr.win_rate,
            avg_win     = rep.avg_win,
            avg_loss    = abs(rep.avg_loss),
            total_trades = rep.total_trades,
            regime      = regime_str,
        )
        size = self.risk.position_size(balance, price, sl, leverage, risk_pct=risk_pct)

        if regime and regime.get("is_ranging"):
            size *= REGIME_REDUCE_SIZE_RANGING
            logger.info(f"[{symbol}] Ranging → size ×{REGIME_REDUCE_SIZE_RANGING:.2f}")

        # ── Guard: exchange min amount ───────────────────────────────────────
        min_amount = self.client.get_min_amount(symbol)
        if size < min_amount:
            logger.warning(
                f"[{symbol}] Size {size:.6f} < exchange min {min_amount:.6f} — skip"
            )
            return

        # ── Guard: minimum notional (fixes error 45111) ──────────────────────
        notional = size * price
        if MIN_NOTIONAL_USDT > 0 and notional < MIN_NOTIONAL_USDT:
            logger.warning(
                f"[{symbol}] Notional {notional:.2f} USDT < "
                f"MIN_NOTIONAL {MIN_NOTIONAL_USDT} USDT — skip "
                f"(balance={balance:.2f} lev={leverage}x price={price:.4f})"
            )
            return

        # ── Optional USDT margin cap/floor ──────────────────────────────────
        margin = (size * price) / leverage
        if MAX_POSITION_USDT > 0 and margin > MAX_POSITION_USDT:
            size   = (MAX_POSITION_USDT * leverage) / price
        if MIN_POSITION_USDT > 0 and margin < MIN_POSITION_USDT:
            logger.warning(f"[{symbol}] Margin {margin:.2f} < MIN {MIN_POSITION_USDT} — skip")
            return

        order = self.client.place_market_order(
            symbol, "buy" if side == "LONG" else "sell", size
        )
        if not order:
            return

        entry_price = float(order.get("average", price))
        eq_curve    = rep.equity_curve or [INITIAL_CAPITAL]
        ml_conf     = self.ml_engines[symbol].predict(
            df, equity_curve=eq_curve, is_weekend=weekend,
        )["confidence"]

        self.open_trades[symbol] = {
            "side":        side,
            "entry":       entry_price,
            "size":        size,
            "leverage":    leverage,
            "sl":          sl,
            "tps":         tps,
            "remaining":   1.0,
            "time":        datetime.now(timezone.utc),
            "df_snap":     df.copy(),
            "equity_snap": eq_curve.copy(),
            "holding":     False,   # True when in hold-trend mode beyond all TPs
        }
        self.tp_status[symbol]  = [False] * len(tps)
        self._hold_bars[symbol] = 0
        self.risk.init_trailing(symbol, entry_price, side)
        self.risk.record_trade_opened()

        tag = "🌙 " if weekend else ""
        reg = f"[{regime['regime']}]" if regime else ""
        logger.info(
            f"[{symbol}] {tag}ENTERED {side} @ {entry_price:.4f} | "
            f"{leverage}x | SL:{sl:.4f} | notional:{notional:.2f} USDT {reg}"
        )
        self.telegram.send_entry(
            symbol=symbol, side=side, entry=entry_price,
            sl=sl, tp_levels=tps, size=size,
            leverage=leverage, ml_conf=ml_conf, balance=balance, ict=ict,
        )

    # ── Position holding ───────────────────────────────────────────────────────

    def _check_hold_trend(self, symbol: str, price: float,
                          df: pd.DataFrame) -> bool:
        """
        Called when all TPs are hit. Returns True if position should be HELD.

        Conditions to hold:
          1. HOLD_TREND_ENABLED = True in config
          2. Trend strength score >= HOLD_TREND_SCORE_MIN
          3. ADX >= HOLD_TREND_ADX_MIN (trending market)
          4. Hold bar counter < HOLD_TREND_MAX_BARS
          5. Not weekend (weekend = always close promptly)

        When holding, the bot applies a tight ATR trailing stop.
        """
        if not HOLD_TREND_ENABLED:
            return False

        if is_weekend_session():
            return False   # never hold on weekends

        trade = self.open_trades.get(symbol)
        if not trade:
            return False

        # Check max hold bar limit
        bars_held = self._hold_bars.get(symbol, 0)
        if bars_held >= HOLD_TREND_MAX_BARS:
            logger.info(
                f"[{symbol}] Hold-trend: max bars {HOLD_TREND_MAX_BARS} reached — closing"
            )
            return False

        side   = trade["side"]
        score  = _trend_strength_score(df, side)
        adx    = float(df["adx"].iloc[-1]) if "adx" in df.columns else 0.0

        holding = score >= HOLD_TREND_SCORE_MIN and adx >= HOLD_TREND_ADX_MIN

        if holding:
            logger.info(
                f"[{symbol}] 🔒 Hold-trend active | "
                f"score={score:.2f} ADX={adx:.1f} bars={bars_held+1}/{HOLD_TREND_MAX_BARS}"
            )
        return holding

    def _apply_hold_trail(self, symbol: str, price: float,
                          df: pd.DataFrame) -> bool:
        """
        Apply ATR-based trailing stop for held position.
        Returns True if position should close (trail hit).
        """
        trade = self.open_trades.get(symbol)
        if not trade:
            return False

        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else 0.0
        if atr <= 0:
            return False

        side  = trade["side"]
        entry = trade["entry"]

        if side == "LONG":
            # Update peak
            prev_peak = self._hold_bars.get(f"{symbol}_peak", price)
            peak      = max(prev_peak, price)
            self._hold_bars[f"{symbol}_peak"] = peak
            trail_sl  = peak - HOLD_TREND_ATR_MULT * atr
            if price <= trail_sl:
                logger.info(
                    f"[{symbol}] Hold-trail hit | peak={peak:.4f} "
                    f"trail={trail_sl:.4f} price={price:.4f}"
                )
                return True
        else:
            prev_trough = self._hold_bars.get(f"{symbol}_peak", price)
            trough      = min(prev_trough, price)
            self._hold_bars[f"{symbol}_peak"] = trough
            trail_sl    = trough + HOLD_TREND_ATR_MULT * atr
            if price >= trail_sl:
                logger.info(
                    f"[{symbol}] Hold-trail hit | trough={trough:.4f} "
                    f"trail={trail_sl:.4f} price={price:.4f}"
                )
                return True
        return False

    # ── Position management ────────────────────────────────────────────────────

    def _manage_trade(self, symbol: str, price: float, df: pd.DataFrame):
        trade = self.open_trades.get(symbol)
        if not trade:
            return
        side, entry, sl = trade["side"], trade["entry"], trade["sl"]
        tps, remaining  = trade["tps"], trade["remaining"]
        weekend         = is_weekend_session()

        # Layer 1: Hard stop-loss
        if (side == "LONG" and price <= sl) or (side == "SHORT" and price >= sl):
            self._close(symbol, price, "Stop-Loss")
            return

        # Layer 2: Legacy percentage trailing stop
        should_close, trail_p = self.risk.check_trailing(symbol, price, entry, side)
        if should_close:
            self._close(symbol, price, f"Trailing @ {trail_p:.4f}")
            return

        # ── Hold-trend mode ────────────────────────────────────────────────────
        # If position is already in hold mode, check the ATR trail
        if trade.get("holding"):
            self._hold_bars[symbol] = self._hold_bars.get(symbol, 0) + 1
            if self._apply_hold_trail(symbol, price, df):
                self._close(symbol, price, "Hold-Trend ATR Trail")
                return
            # Also check max bars
            if self._hold_bars.get(symbol, 0) >= HOLD_TREND_MAX_BARS:
                self._close(symbol, price, f"Hold-Trend max bars ({HOLD_TREND_MAX_BARS})")
                return
            # Still holding — skip TP logic
            return

        # Layer 3: Dynamic Exit Engine
        decision = self.exit_engine.evaluate(
            symbol        = symbol,
            side          = side,
            entry         = entry,
            current_price = price,
            df            = df,
            ml_engine     = self.ml_engines[symbol],
            equity_curve  = self._equity_curve(symbol),
            is_weekend    = weekend,
        )

        if decision.action == "CLOSE_FULL":
            logger.info(f"[{symbol}] Dynamic Exit: {decision.reason}")
            self.telegram.send_info(
                f"Dynamic Exit [{symbol}] {side}\n{decision.reason}"
            )
            self._close(symbol, price, decision.reason)
            return

        if decision.action == "CLOSE_PARTIAL" and not self.exit_engine.partial_fired(symbol):
            pos = self.client.get_position_for_symbol(symbol)
            if pos:
                ratio    = decision.partial_ratio
                res      = self.client.close_partial(symbol, pos, ratio)
                if res:
                    pnl_part  = (
                        (price - entry) * trade["size"] * ratio
                        if side == "LONG" else
                        (entry - price) * trade["size"] * ratio
                    )
                    remaining          = remaining * (1 - ratio)
                    trade["remaining"] = remaining
                    logger.info(
                        f"[{symbol}] Partial {ratio:.0%} @ {price:.4f} | "
                        f"PnL:{pnl_part:+.4f} | {decision.reason}"
                    )
                    self.telegram.send_tp_hit(symbol, 0, price, pnl_part, remaining)
                    self.telegram.send_info(
                        f"Partial {ratio:.0%} [{symbol}] {side} | "
                        f"trend={decision.trend_score:.2f} | {decision.reason}"
                    )
                    if decision.trend_score >= EXIT_TREND_STRONG_THRESHOLD:
                        self.risk.activate_trailing(symbol)

        # Layer 4: Static TP levels
        pos = self.client.get_position_for_symbol(symbol)
        for i, (tp, hit) in enumerate(zip(tps, self.tp_status[symbol])):
            if hit:
                continue
            reached = (side == "LONG" and price >= tp["price"]) or \
                      (side == "SHORT" and price <= tp["price"])
            if reached and pos:
                res = self.client.close_partial(symbol, pos, tp["close_ratio"])
                if res:
                    self.tp_status[symbol][i] = True
                    pnl_part  = (
                        (price - entry) * trade["size"] * tp["close_ratio"]
                        if side == "LONG" else
                        (entry - price) * trade["size"] * tp["close_ratio"]
                    )
                    remaining          = remaining * (1 - tp["close_ratio"])
                    trade["remaining"] = remaining
                    logger.info(f"[{symbol}] TP{i+1} @ {price:.4f} | PnL:{pnl_part:+.4f}")
                    self.telegram.send_tp_hit(symbol, i+1, price, pnl_part, remaining)
                    if i == 0:
                        adv = TP1_SL_ADVANCE * abs(tp["price"] - entry)
                        if side == "LONG":
                            trade["sl"] = max(entry + adv, trade["sl"])
                        else:
                            trade["sl"] = min(entry - adv, trade["sl"])
                        logger.info(f"[{symbol}] SL advanced → {trade['sl']:.4f}")
                        if TRAIL_AFTER_TP1:
                            self.risk.activate_trailing(symbol)

        # ── All TPs hit: close or hold ─────────────────────────────────────────
        if all(self.tp_status[symbol]) and remaining > 0.01:
            if self._check_hold_trend(symbol, price, df):
                # Enter hold-trend mode — attach ATR trail to remainder
                trade["holding"] = True
                self._hold_bars[symbol] = 0
                self._hold_bars[f"{symbol}_peak"] = price
                logger.info(
                    f"[{symbol}] 🔒 Entering HOLD-TREND mode | "
                    f"remaining={remaining:.0%} | price={price:.4f}"
                )
                self.telegram.send_info(
                    f"🔒 Hold-Trend [{symbol}] {side} | "
                    f"remaining={remaining:.0%} | "
                    f"ATR trail ×{HOLD_TREND_ATR_MULT}"
                )
            else:
                self._close(symbol, price, "All TPs hit")

    def _close(self, symbol: str, price: float, reason: str = "Manual"):
        trade = self.open_trades.get(symbol)
        if not trade:
            return
        pos = self.client.get_position_for_symbol(symbol)
        if pos:
            self.client.close_position(symbol, pos)

        side, entry, size = trade["side"], trade["entry"], trade["size"]
        pnl = (price - entry) * size if side == "LONG" else (entry - price) * size

        balance = self.client.fetch_total_balance()
        self.state_mgr.record_trade(symbol, pnl, balance)
        self.risk.update_balance(balance)
        self.risk.record_trade_result(pnl)
        self.risk.clear_trailing(symbol)
        self.exit_engine.clear(symbol)

        # Clean hold-trend state
        self._hold_bars.pop(symbol, None)
        self._hold_bars.pop(f"{symbol}_peak", None)

        logger.info(
            f"[{symbol}] CLOSED {side} @ {price:.4f} | "
            f"PnL:{pnl:+.4f} | {reason}"
        )
        self.telegram.send_close(symbol, price, pnl, reason)
        self._log_trade(
            symbol, side, entry, price, size, trade["leverage"], pnl, reason
        )

        # ML Feedback (win = reward, loss = penalty)
        df_snap = trade.get("df_snap")
        if df_snap is not None and self.ml_engines[symbol].is_trained:
            try:
                self.ml_engines[symbol].record_trade_outcome(df_snap, side, pnl)
            except Exception as e:
                logger.debug(f"[{symbol}] ML feedback error: {e}")

        del self.open_trades[symbol]
        self.tp_status.pop(symbol, None)

    # ── Main inference loop ────────────────────────────────────────────────────

    def run(self):
        status_counter = 0
        logger.info("Inference loop started.")

        while self.running:
            t_start = time.time()

            halted, halt_reason = self.risk.is_halted()
            if halted:
                if status_counter % 60 == 0:
                    logger.warning(f"HALTED: {halt_reason}")
                    self.telegram.send_halt(halt_reason)
                time.sleep(POLL_INTERVAL)
                status_counter += 1
                continue

            weekend = is_weekend_session()
            max_pos = WEEKEND_MAX_POSITIONS if weekend else MAX_OPEN_POSITIONS

            if self.training_engine.is_training and status_counter % 20 == 0:
                logger.info("Training in background — inference continues")

            for symbol in SYMBOLS:
                try:
                    self._reload_if_updated(symbol)

                    df       = self._get_df(symbol, TIMEFRAME,       add_advanced=True)
                    df_trend = self._get_df(symbol, TREND_TIMEFRAME, add_advanced=False)
                    if df is None or df_trend is None:
                        continue

                    price = float(df["close"].iloc[-1])

                    if symbol in self.open_trades:
                        self._manage_trade(symbol, price, df)
                    elif len(self.open_trades) < max_pos:
                        if not self.ml_engines[symbol].is_trained:
                            logger.debug(f"[{symbol}] No model yet")
                            continue
                        direction, ict, regime = self._decide_entry(
                            symbol, df, df_trend, weekend=weekend
                        )
                        if direction:
                            can_trade, trade_reason = self.risk.can_open_trade(
                                total_trades=self.state_mgr.total_trades
                            )
                            if not can_trade:
                                logger.info(f"[{symbol}] Skipped: {trade_reason}")
                            else:
                                self._enter_trade(
                                    symbol, direction, df,
                                    ict=ict, regime=regime, weekend=weekend,
                                )

                except Exception as e:
                    logger.error(f"[{symbol}] Inference error: {e}", exc_info=True)
                    self.telegram.send_error(f"[{symbol}] {str(e)[:120]}")

            status_counter += 1
            if status_counter % (1800 // POLL_INTERVAL) == 0:
                self._status_report()

            elapsed = time.time() - t_start
            time.sleep(max(0, POLL_INTERVAL - elapsed))

    # ── Status report (fully wired risk metrics) ───────────────────────────────

    def _status_report(self):
        try:
            balance  = self.client.fetch_total_balance()
            self.state_mgr.update_peak(balance)

            # Open position summary
            open_pos = []
            for sym, trade in self.open_trades.items():
                p    = self.client.get_current_price(sym)
                side = trade["side"]
                pnl  = ((p - trade["entry"]) * trade["size"]
                        if side == "LONG" else
                        (trade["entry"] - p) * trade["size"])
                hold_tag = " 🔒" if trade.get("holding") else ""
                open_pos.append({
                    "symbol":        sym + hold_tag,
                    "side":          side,
                    "entry":         trade["entry"],
                    "unrealized_pnl": pnl,
                })

            # ── Build aggregate portfolio risk report ────────────────────────
            sym_reports   = self._get_all_symbol_reports()
            portfolio_rep = build_portfolio_report(sym_reports, INITIAL_CAPITAL)

            # ── Bot status strings ───────────────────────────────────────────
            train_status = (
                "⚙ Training in progress"
                if self.training_engine.is_training
                else "✅ Models current"
            )
            ws_status = self.client.price_feed.status()
            lev_mode  = (
                f"🌙 Weekend {WEEKEND_LEVERAGE_MIN}-{WEEKEND_LEVERAGE_MAX}x"
                if is_weekend_session() else "Weekday dynamic leverage"
            )

            # Feedback summary
            fb_parts = [
                f"{s.split('/')[0]}:{len(self.ml_engines[s]._feedback_buf)}fb"
                for s in SYMBOLS
                if self.ml_engines[s].is_trained and self.ml_engines[s]._feedback_buf
            ]
            fb_summary = " | ".join(fb_parts) if fb_parts else ""

            logger.info(
                f"Status | Balance:{balance:.2f} | Pos:{len(open_pos)} | "
                f"WR:{self.state_mgr.win_rate:.1%} | "
                f"Calmar:{portfolio_rep.calmar_ratio:.2f} | "
                f"Sortino:{portfolio_rep.sortino_ratio:.2f} | "
                f"MaxDD:{portfolio_rep.max_drawdown:.1%} | "
                f"VaR95:{portfolio_rep.var_95:.2f} | "
                f"{train_status} | {ws_status} | {lev_mode}"
                + (f" | Feedback: {fb_summary}" if fb_summary else "")
            )

            # ── Send to Telegram with ALL risk metrics ───────────────────────
            self.telegram.send_status(
                balance       = balance,
                open_positions= open_pos,
                daily_pnl     = self.state_mgr.daily_pnl,
                total_trades  = self.state_mgr.total_trades,
                win_rate      = self.state_mgr.win_rate,
                all_time_pnl  = self.state_mgr.all_time_pnl,
                # Risk metrics from portfolio report
                calmar        = portfolio_rep.calmar_ratio,
                max_dd        = portfolio_rep.max_drawdown,
                sharpe        = portfolio_rep.sharpe_ratio,
                sortino       = portfolio_rep.sortino_ratio,
                kelly         = portfolio_rep.kelly_pct,
                profit_factor = portfolio_rep.profit_factor,
                var_95        = portfolio_rep.var_95,
                cvar_95       = portfolio_rep.cvar_95,
                best_trade    = portfolio_rep.best_trade,
                worst_trade   = portfolio_rep.worst_trade,
                max_win_streak  = portfolio_rep.max_win_streak,
                max_loss_streak = portfolio_rep.max_loss_streak,
                train_status  = train_status,
                ws_status     = ws_status,
                lev_mode      = lev_mode,
            )

            # Portfolio table in log
            cmp = compare_portfolios(sym_reports)
            logger.info("\nPortfolio:\n" + cmp.to_string(index=False))

        except Exception as e:
            logger.error(f"Status report error: {e}", exc_info=True)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    bot = TradingBot()
    bot.run()
