"""
risk_manager.py — Position Sizing, SL/TP & Drawdown Control v4.2

Leverage priority (highest wins):
  1. Weekend → WEEKEND_LEVERAGE_MIN/MAX (ALL pairs, no exceptions)
  2. High-price weekday → HIGH_PRICE_LEV_MIN/MAX
  3. Normal weekday → LEVERAGE / LEVERAGE_MAX

All 8 risk metrics now feed into the leverage decision:
  ATR, MDD, Calmar, Sortino, Kelly, WinRate, ProfitFactor, VaR
"""

import logging
from config import (
    RISK_PER_TRADE, LEVERAGE, LEVERAGE_MAX, LEVERAGE_DYNAMIC,
    LEVERAGE_REDUCE_FACTOR, FIXED_SL_PCT, ATR_SL_MULTIPLIER,
    ATR_TP_MULTIPLIERS, USE_ATR_TP, TP_LEVELS,
    TRAILING_STOP, TRAILING_ACTIVATION, TRAILING_CALLBACK,
    TRAIL_AFTER_TP1, MAX_DAILY_LOSS_PCT, MAX_DRAWDOWN_PCT, INITIAL_CAPITAL,
    MAX_POSITION_USDT, MIN_POSITION_USDT,
    KELLY_SIZING_ENABLED, KELLY_SIZING_MODE, KELLY_MIN_TRADES,
    KELLY_REGIME_ADJUST,
    LOSS_STREAK_HALT, MAX_TRADES_PER_DAY, MIN_TRADES_FOR_STREAK,
)
from risk_metrics import risk_adjusted_leverage, kelly_criterion

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Handles:
      - Dynamic position sizing with USDT margin cap
      - SL/TP calculation (ATR-based or fixed %)
      - Dynamic trailing stop (TP1-gated or profit-% mode)
      - Daily loss & max drawdown circuit breakers
      - Risk-adjusted dynamic leverage using 8 metrics
      - Kelly Criterion position sizing (optional)
      - Loss streak halt (consecutive losses protection)
      - Max trades per day limit
    """

    def __init__(self):
        self.starting_balance    = INITIAL_CAPITAL
        self.daily_start_balance = INITIAL_CAPITAL
        self.peak_balance        = INITIAL_CAPITAL
        self._trailing_highs:  dict = {}
        self._trailing_lows:   dict = {}
        self._trailing_active: set  = set()
        self.trading_halted = False
        self.halt_reason    = ""
        self._consecutive_losses = 0
        self._daily_trades_count = 0
        self._total_trades_seen  = 0

    # ── Kelly Criterion Position Sizing ─────────────────────────────────────────

    def get_kelly_risk(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        total_trades: int,
        regime: str = "TRENDING",
    ) -> float:
        """
        Calculate optimal risk % using Kelly Criterion.

        Args:
            win_rate: Historical win rate (0.0 - 1.0)
            avg_win: Average winning trade PnL in USDT
            avg_loss: Average losing trade PnL in USDT (positive number)
            total_trades: Number of historical trades
            regime: Current market regime for adjustment

        Returns:
            Risk % to use for position sizing (capped at config limits)
        """
        if not KELLY_SIZING_ENABLED:
            return RISK_PER_TRADE

        if total_trades < KELLY_MIN_TRADES:
            logger.debug(
                f"Kelly: {total_trades} trades < {KELLY_MIN_TRADES} min — "
                f"using fixed {RISK_PER_TRADE:.2%}"
            )
            return RISK_PER_TRADE

        kelly_raw = kelly_criterion(win_rate, avg_win, avg_loss)

        if kelly_raw <= 0:
            logger.debug(
                f"Kelly: negative edge (kelly={kelly_raw:.4f}) — "
                f"using conservative {RISK_PER_TRADE:.2%}"
            )
            return RISK_PER_TRADE

        kelly_mode = KELLY_SIZING_MODE.lower()
        if kelly_mode == "full":
            kelly_adj = kelly_raw
        elif kelly_mode == "quarter":
            kelly_adj = kelly_raw * 0.25
        else:
            kelly_adj = kelly_raw * 0.5

        if KELLY_REGIME_ADJUST:
            if regime in ("RANGING", "HIGH_VOLATILITY"):
                kelly_adj *= 0.7
                logger.debug(
                    f"Kelly: {regime} regime — reduced by 30% → {kelly_adj:.3%}"
                )
            elif regime == "TRENDING":
                kelly_adj *= 1.0

        max_risk = RISK_PER_TRADE * 2.0
        min_risk = RISK_PER_TRADE * 0.5
        kelly_final = max(min_risk, min(kelly_adj, max_risk))

        logger.info(
            f"Kelly sizing: win_rate={win_rate:.1%} avg_W={avg_win:.2f} "
            f"avg_L={avg_loss:.2f} → kelly_raw={kelly_raw:.3%} "
            f"→ {KELLY_SIZING_MODE}={kelly_adj:.3%} → final={kelly_final:.3%}"
        )
        return kelly_final

    # ── Leverage ───────────────────────────────────────────────────────────────

    def get_leverage(
        self,
        atr_pct:          float,
        calmar:           float = 0.0,
        mdd:              float = 0.0,
        kelly:            float = 0.0,
        win_rate:         float = 0.5,
        lev_override_min: int   = None,
        lev_override_max: int   = None,
        # Extended risk metrics
        sortino:          float = 0.0,
        profit_fac:       float = 1.0,
        var_pct:          float = 0.0,
        streak_loss:      int   = 0,
    ) -> int:
        """
        Compute dynamic leverage using all 8 risk metrics.

        Priority (caller passes overrides):
          Weekend    → WEEKEND_LEVERAGE_MIN/MAX forced for all symbols
          High-price → HIGH_PRICE_LEV_MIN/MAX on weekdays
          Normal     → LEVERAGE/LEVERAGE_MAX from config

        LEVERAGE_DYNAMIC=False → always return lev_min.
        """
        lev_min = lev_override_min if lev_override_min is not None else LEVERAGE
        lev_max = lev_override_max if lev_override_max is not None else LEVERAGE_MAX

        if not LEVERAGE_DYNAMIC:
            return lev_min

        return risk_adjusted_leverage(
            atr_pct    = atr_pct,
            calmar     = calmar,
            mdd        = mdd,
            kelly      = kelly,
            win_rate   = win_rate,
            lev_min    = lev_min,
            lev_max    = lev_max,
            sortino    = sortino,
            profit_fac = profit_fac,
            var_pct    = var_pct,
            streak_loss= streak_loss,
        )

    # ── Position Sizing ────────────────────────────────────────────────────────

    def position_size(
        self,
        balance: float,
        entry: float,
        sl: float,
        leverage: int,
        risk_pct: float = None,
    ) -> float:
        """
        Risk-based position sizing with USDT margin cap.

        Args:
            balance: Current account balance in USDT
            entry: Entry price
            sl: Stop-loss price
            leverage: Leverage multiplier
            risk_pct: Optional risk %. If None, uses Kelly or RISK_PER_TRADE.

        Steps:
          1. size = (balance × risk% / SL_distance) × leverage
          2. margin = size × entry / leverage
          3. Clamp margin to MAX_POSITION_USDT (if enabled)
          4. Skip if margin < MIN_POSITION_USDT (if enabled)
          5. Hard cap at 95% of available leveraged balance

        Returns base-asset size, or 0.0 to skip the trade.
        """
        sl_distance = abs(entry - sl)
        if sl_distance == 0 or entry == 0:
            return 0.0

        risk_amount = balance * (risk_pct if risk_pct else RISK_PER_TRADE)
        size        = (risk_amount / sl_distance) * leverage
        margin_usdt = (size * entry) / leverage

        if MAX_POSITION_USDT > 0 and margin_usdt > MAX_POSITION_USDT:
            margin_usdt = MAX_POSITION_USDT
            size        = (margin_usdt * leverage) / entry
            logger.debug(
                f"Position capped → {MAX_POSITION_USDT} USDT margin | "
                f"size={size:.6f} @ {entry:.4f} {leverage}x"
            )

        if MIN_POSITION_USDT > 0 and margin_usdt < MIN_POSITION_USDT:
            logger.debug(
                f"Position too small: {margin_usdt:.2f} USDT < "
                f"min {MIN_POSITION_USDT} USDT — skip"
            )
            return 0.0

        max_size = (balance * leverage * 0.95) / entry
        return min(size, max_size)

    # ── Stop-Loss ──────────────────────────────────────────────────────────────

    def calc_sl(self, entry: float, side: str, atr: float) -> float:
        sl_dist = atr * ATR_SL_MULTIPLIER if atr else entry * FIXED_SL_PCT
        return entry - sl_dist if side == "LONG" else entry + sl_dist

    # ── Take-Profit Levels ─────────────────────────────────────────────────────

    def calc_tp_levels(self, entry: float, side: str, atr: float) -> list:
        tps = []
        if USE_ATR_TP and atr:
            ratios = [lvl["close_ratio"] for lvl in TP_LEVELS]
            for mult, ratio in zip(ATR_TP_MULTIPLIERS, ratios):
                dist  = atr * mult
                price = (entry + dist) if side == "LONG" else (entry - dist)
                tps.append({"price": price, "close_ratio": ratio})
        else:
            for lvl in TP_LEVELS:
                dist  = entry * lvl["pct"]
                price = (entry + dist) if side == "LONG" else (entry - dist)
                tps.append({"price": price, "close_ratio": lvl["close_ratio"]})
        return tps

    # ── Trailing Stop ──────────────────────────────────────────────────────────

    def init_trailing(self, symbol: str, entry: float, side: str):
        if side == "LONG":
            self._trailing_highs[symbol] = entry
        else:
            self._trailing_lows[symbol] = entry
        self._trailing_active.discard(symbol)

    def activate_trailing(self, symbol: str):
        if symbol not in self._trailing_active:
            self._trailing_active.add(symbol)
            logger.info(f"[{symbol}] Trailing stop ARMED")

    def check_trailing(self, symbol: str, current_price: float,
                       entry: float, side: str) -> tuple:
        """
        Returns (should_close: bool, trail_sl: float | None).

        TRAIL_AFTER_TP1=True  → trailing only runs when armed by TP1 hit.
        TRAIL_AFTER_TP1=False → auto-arms when profit exceeds TRAILING_ACTIVATION.
        """
        if not TRAILING_STOP:
            return False, None

        if TRAIL_AFTER_TP1:
            if symbol not in self._trailing_active:
                return False, None
        else:
            if symbol not in self._trailing_active:
                profit_pct = (
                    (current_price - entry) / entry if side == "LONG"
                    else (entry - current_price) / entry
                )
                if profit_pct < TRAILING_ACTIVATION:
                    return False, None
                self.activate_trailing(symbol)

        if side == "LONG":
            prev = self._trailing_highs.get(symbol, entry)
            self._trailing_highs[symbol] = max(prev, current_price)
            high     = self._trailing_highs[symbol]
            trail_sl = high * (1 - TRAILING_CALLBACK)
            return current_price <= trail_sl, trail_sl
        else:
            prev = self._trailing_lows.get(symbol, entry)
            self._trailing_lows[symbol] = min(prev, current_price)
            low      = self._trailing_lows[symbol]
            trail_sl = low * (1 + TRAILING_CALLBACK)
            return current_price >= trail_sl, trail_sl

    def clear_trailing(self, symbol: str):
        self._trailing_highs.pop(symbol, None)
        self._trailing_lows.pop(symbol, None)
        self._trailing_active.discard(symbol)

    # ── Circuit Breakers ───────────────────────────────────────────────────────

    def update_balance(self, balance: float):
        self.peak_balance = max(self.peak_balance, balance)
        drawdown   = (self.peak_balance - balance) / self.peak_balance if self.peak_balance > 0 else 0.0
        daily_loss = (self.daily_start_balance - balance) / self.daily_start_balance if self.daily_start_balance > 0 else 0.0

        if drawdown >= MAX_DRAWDOWN_PCT:
            self.trading_halted = True
            self.halt_reason    = f"Max drawdown reached ({drawdown:.1%})"
            logger.error(f"🛑 TRADING HALTED: {self.halt_reason}")
        elif daily_loss >= MAX_DAILY_LOSS_PCT:
            self.trading_halted = True
            self.halt_reason    = f"Daily loss limit reached ({daily_loss:.1%})"
            logger.error(f"🛑 TRADING HALTED: {self.halt_reason}")

    def reset_daily(self, balance: float):
        self.daily_start_balance = balance
        self._daily_trades_count = 0
        if self.trading_halted and self.halt_reason.startswith("Daily"):
            self.trading_halted = False
            self.halt_reason    = ""
            logger.info("Daily reset — trading resumed.")

    def is_halted(self) -> tuple:
        return self.trading_halted, self.halt_reason

    # ── Extra Capital Protection ────────────────────────────────────────────────

    def can_open_trade(self, total_trades: int = 0) -> tuple:
        """
        Check if new trade is allowed based on:
        1. Loss streak halt
        2. Max trades per day limit
        3. Existing circuit breakers

        Returns: (allowed: bool, reason: str)
        """
        if self.trading_halted:
            return False, self.halt_reason

        if LOSS_STREAK_HALT > 0:
            if self._total_trades_seen >= MIN_TRADES_FOR_STREAK:
                if self._consecutive_losses >= LOSS_STREAK_HALT:
                    self.trading_halted = True
                    self.halt_reason = f"Loss streak halt ({LOSS_STREAK_HALT} consecutive losses)"
                    logger.error(f"🛑 TRADING HALTED: {self.halt_reason}")
                    return False, self.halt_reason

        if MAX_TRADES_PER_DAY > 0:
            if self._daily_trades_count >= MAX_TRADES_PER_DAY:
                reason = f"Max trades per day reached ({MAX_TRADES_PER_DAY})"
                logger.warning(f"⛔ {reason}")
                return False, reason

        return True, ""

    def record_trade_opened(self):
        """Call when a new trade is opened."""
        self._daily_trades_count += 1
        self._total_trades_seen += 1

    def record_trade_result(self, pnl: float):
        """
        Call when a trade is closed to update streak tracking.
        Resets loss streak on win, increments on loss.
        """
        if pnl > 0:
            if self._consecutive_losses > 0:
                logger.info(f"✅ Win after {self._consecutive_losses} losses — streak reset")
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            if LOSS_STREAK_HALT > 0 and self._consecutive_losses >= LOSS_STREAK_HALT:
                logger.warning(
                    f"⚠️ {self._consecutive_losses} consecutive losses — "
                    f"approaching halt threshold ({LOSS_STREAK_HALT})"
                )

    def get_protection_status(self) -> dict:
        """Return current protection status for logging/debugging."""
        return {
            "consecutive_losses": self._consecutive_losses,
            "loss_streak_limit": LOSS_STREAK_HALT,
            "daily_trades": self._daily_trades_count,
            "daily_trades_limit": MAX_TRADES_PER_DAY,
            "total_trades": self._total_trades_seen,
            "halted": self.trading_halted,
            "halt_reason": self.halt_reason,
        }
