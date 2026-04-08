"""
state_manager.py — Persistent Bot State (survives restarts & reboots)
═══════════════════════════════════════════════════════════════════════
Stores:
  - Total trades (all-time)
  - Wins / Losses
  - All-time PnL
  - Daily PnL (resets at midnight UTC)
  - Per-symbol stats
  - Peak balance (for drawdown tracking)

Reads trade_history.csv on startup to rebuild state from file
so even if state.json is lost, stats can be recovered.
"""

import json
import os
import csv
import logging
from datetime import datetime, timezone
from dataclasses import dataclass, asdict, field

logger = logging.getLogger(__name__)

STATE_FILE        = "bot_state.json"
TRADE_HISTORY_FILE = "trade_history.csv"


@dataclass
class BotState:
    total_trades:     int   = 0
    wins:             int   = 0
    losses:           int   = 0
    all_time_pnl:     float = 0.0
    daily_pnl:        float = 0.0
    daily_date:       str   = ""     # "2026-03-24" — reset daily_pnl when date changes
    peak_balance:     float = 0.0
    starting_balance: float = 0.0
    per_symbol:       dict  = field(default_factory=dict)
    # per_symbol[sym] = {"trades":0,"wins":0,"losses":0,"pnl":0.0}


class StateManager:
    """
    Manages persistent bot statistics across restarts.
    Writes state to JSON after every trade.
    Recovers from CSV if JSON is missing.
    """

    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.state = self._load(initial_capital)

    # ── Load ──────────────────────────────────────────────────────────────

    def _load(self, initial_capital: float) -> BotState:
        # Try JSON first
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE) as f:
                    d = json.load(f)
                state = BotState(**{k: d[k] for k in BotState.__dataclass_fields__ if k in d})
                if state.peak_balance == 0:
                    state.peak_balance = initial_capital
                logger.info(
                    f"State loaded from {STATE_FILE} — "
                    f"Trades: {state.total_trades} | "
                    f"WR: {self._win_rate(state):.1%} | "
                    f"All-time PnL: {state.all_time_pnl:+.2f} USDT"
                )
                return state
            except Exception as e:
                logger.warning(f"State JSON load failed ({e}) — rebuilding from CSV")

        # Fallback: rebuild from CSV
        return self._rebuild_from_csv(initial_capital)

    def _rebuild_from_csv(self, initial_capital: float) -> BotState:
        state = BotState(
            starting_balance=initial_capital,
            peak_balance=initial_capital,
        )
        if not os.path.exists(TRADE_HISTORY_FILE):
            logger.info("No trade history found — starting fresh.")
            return state

        try:
            with open(TRADE_HISTORY_FILE, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        pnl    = float(row.get("pnl_usdt", 0))
                        symbol = row.get("symbol", "ALL")
                        state.total_trades += 1
                        state.all_time_pnl += pnl
                        if pnl > 0:
                            state.wins += 1
                        else:
                            state.losses += 1
                        if symbol not in state.per_symbol:
                            state.per_symbol[symbol] = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
                        state.per_symbol[symbol]["trades"] += 1
                        state.per_symbol[symbol]["pnl"]    += pnl
                        if pnl > 0:
                            state.per_symbol[symbol]["wins"] += 1
                        else:
                            state.per_symbol[symbol]["losses"] += 1
                    except Exception:
                        continue
            logger.info(
                f"State rebuilt from CSV — "
                f"Trades: {state.total_trades} | WR: {self._win_rate(state):.1%} | "
                f"PnL: {state.all_time_pnl:+.2f}"
            )
        except Exception as e:
            logger.error(f"CSV rebuild failed: {e}")

        state.peak_balance = initial_capital + max(0, state.all_time_pnl)
        return state

    # ── Save ──────────────────────────────────────────────────────────────

    def save(self):
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(asdict(self.state), f, indent=2)
        except Exception as e:
            logger.error(f"State save failed: {e}")

    # ── Update ────────────────────────────────────────────────────────────

    def record_trade(self, symbol: str, pnl: float, balance: float):
        """Call after every closed trade."""
        self.state.total_trades += 1
        self.state.all_time_pnl += pnl
        if pnl > 0:
            self.state.wins += 1
        else:
            self.state.losses += 1

        # Daily PnL — reset if new day
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.state.daily_date != today:
            self.state.daily_pnl  = 0.0
            self.state.daily_date = today
        self.state.daily_pnl += pnl

        # Peak balance
        self.state.peak_balance = max(self.state.peak_balance, balance)

        # Per-symbol
        if symbol not in self.state.per_symbol:
            self.state.per_symbol[symbol] = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
        s = self.state.per_symbol[symbol]
        s["trades"] += 1
        s["pnl"]    += pnl
        if pnl > 0:
            s["wins"] += 1
        else:
            s["losses"] += 1

        self.save()

    def reset_daily(self, balance: float):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.state.daily_date != today:
            self.state.daily_pnl  = 0.0
            self.state.daily_date = today
            self.save()

    def update_peak(self, balance: float):
        if balance > self.state.peak_balance:
            self.state.peak_balance = balance
            self.save()

    # ── Accessors ─────────────────────────────────────────────────────────

    def _win_rate(self, state: BotState = None) -> float:
        s = state or self.state
        return s.wins / s.total_trades if s.total_trades else 0.0

    @property
    def total_trades(self) -> int:
        return self.state.total_trades

    @property
    def wins(self) -> int:
        return self.state.wins

    @property
    def losses(self) -> int:
        return self.state.losses

    @property
    def win_rate(self) -> float:
        return self._win_rate()

    @property
    def daily_pnl(self) -> float:
        return self.state.daily_pnl

    @property
    def all_time_pnl(self) -> float:
        return self.state.all_time_pnl

    @property
    def peak_balance(self) -> float:
        return self.state.peak_balance

    def summary(self) -> str:
        wr = self.win_rate
        return (
            f"📊 All-time: {self.total_trades} trades | "
            f"WR: {wr:.1%} | W:{self.wins} L:{self.losses} | "
            f"PnL: {self.all_time_pnl:+.2f} USDT | "
            f"Peak: {self.peak_balance:.2f} USDT"
        )

    def symbol_summary(self) -> str:
        lines = []
        for sym, s in self.state.per_symbol.items():
            t  = s["trades"]
            wr = s["wins"] / t if t else 0
            lines.append(f"  {sym}: {t}T | WR {wr:.0%} | {s['pnl']:+.2f} USDT")
        return "\n".join(lines) if lines else "  (no trades yet)"
