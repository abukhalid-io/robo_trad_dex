"""
risk_metrics.py — Advanced Risk Metrics Engine v4.2
══════════════════════════════════════════════════════
Metrics implemented:
  - Maximum Drawdown (MDD)
  - Calmar Ratio   (fixed: min 30 trades, exponent cap 100)
  - Sharpe Ratio
  - Sortino Ratio  (penalises downside volatility only)
  - Kelly Criterion
  - Profit Factor
  - Value at Risk (VaR 95%)  ← NEW
  - Expected Shortfall / CVaR  ← NEW
  - Win Streak / Loss Streak  ← NEW
  - Risk-Adjusted Dynamic Leverage (uses ALL metrics above)
  - Portfolio comparison
  - ML equity-curve features

Reference: QuantInsti Performance & Risk Metrics
  https://blog.quantinsti.com/performance-metrics-risk-metrics-optimization/
"""

import numpy as np
import pandas as pd
import json
import os
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Optional

logger = logging.getLogger(__name__)

METRICS_FILE = "risk_metrics_state.json"


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class RiskReport:
    symbol:           str   = ""
    total_trades:     int   = 0
    wins:             int   = 0
    losses:           int   = 0
    win_rate:         float = 0.0
    total_pnl:        float = 0.0
    avg_win:          float = 0.0
    avg_loss:         float = 0.0
    profit_factor:    float = 0.0   # gross profit / gross loss
    max_drawdown:     float = 0.0   # fraction (0.15 = 15%)
    max_drawdown_abs: float = 0.0   # in USDT
    calmar_ratio:     float = 0.0
    sharpe_ratio:     float = 0.0
    sortino_ratio:    float = 0.0
    kelly_pct:        float = 0.0   # Kelly fraction 0–0.25
    var_95:           float = 0.0   # Value at Risk 95% (loss in USDT)
    cvar_95:          float = 0.0   # Expected Shortfall (avg loss beyond VaR)
    best_trade:       float = 0.0   # Best single trade PnL
    worst_trade:      float = 0.0   # Worst single trade PnL
    max_win_streak:   int   = 0
    max_loss_streak:  int   = 0
    recommended_risk: float = 0.02
    suggested_leverage: int = 5
    equity_curve:     list  = field(default_factory=list)


# ── Core Math ──────────────────────────────────────────────────────────────────

def max_drawdown(equity_curve: list) -> tuple:
    """
    Maximum Drawdown from equity curve.
    Returns (mdd_pct, mdd_abs, peak_idx, trough_idx).
    MDD = (Peak - Trough) / Peak
    """
    if len(equity_curve) < 2:
        return 0.0, 0.0, 0, 0

    eq   = np.array(equity_curve, dtype=float)
    mdd  = 0.0
    mdd_abs  = 0.0
    peak_idx = trough_idx = 0
    running_peak     = eq[0]
    running_peak_idx = 0

    for i in range(1, len(eq)):
        if eq[i] > running_peak:
            running_peak     = eq[i]
            running_peak_idx = i
        dd     = (running_peak - eq[i]) / running_peak if running_peak > 0 else 0.0
        dd_abs = running_peak - eq[i]
        if dd > mdd:
            mdd        = dd
            mdd_abs    = dd_abs
            peak_idx   = running_peak_idx
            trough_idx = i

    return float(mdd), float(mdd_abs), peak_idx, trough_idx


def calmar_ratio(equity_curve: list, periods_per_year: int = 8760) -> float:
    """
    Calmar = Annualised Return / Max Drawdown.

    FIX (v4.2):
      - Requires ≥ 30 equity points; returns 0.0 with less history.
        With only 10-11 trades the exponent 8760/11 ≈ 796 causes float overflow.
      - Exponent hard-capped at 100 as a safety net.
      - Result capped at ±99.99 so display is always sane.

    periods_per_year reference:
      Hourly: 8760 | Daily: 365 | Weekly: 52
    """
    MIN_PERIODS = 30
    if len(equity_curve) < MIN_PERIODS:
        return 0.0

    mdd, _, _, _ = max_drawdown(equity_curve)
    if mdd == 0:
        return 0.0

    eq        = np.array(equity_curve, dtype=float)
    total_ret = (eq[-1] - eq[0]) / eq[0] if eq[0] > 0 else 0.0
    n_periods = len(eq)

    # Cap exponent to prevent overflow: 8760/11 = 796 → catastrophic
    exponent = min(periods_per_year / n_periods, 100.0)

    try:
        ann_ret = (1 + total_ret) ** exponent - 1
    except (OverflowError, ValueError):
        return 0.0

    result = ann_ret / mdd
    return float(max(-99.99, min(99.99, result)))


def sharpe_ratio(returns: list, risk_free: float = 0.0,
                 periods_per_year: int = 8760) -> float:
    """
    Sharpe = (Mean Return - Risk Free Rate) / Std Dev × sqrt(periods).
    Returns per-trade % returns list.
    """
    if len(returns) < 3:
        return 0.0
    r  = np.array(returns, dtype=float)
    mu = r.mean() - risk_free
    sd = r.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(np.clip(mu / sd * np.sqrt(periods_per_year), -99.99, 99.99))


def sortino_ratio(returns: list, risk_free: float = 0.0,
                  periods_per_year: int = 8760) -> float:
    """
    Sortino = (Mean Return - Risk Free) / Downside Deviation × sqrt(periods).
    Only penalises NEGATIVE returns — more realistic than Sharpe for trading.
    Reference: QuantInsti Risk Metrics Guide.

    Interpretation:
      < 1.0  : poor risk-adjusted return
      1.0–2.0: acceptable
      > 2.0  : excellent
      > 3.0  : exceptional
    """
    if len(returns) < 3:
        return 0.0
    r       = np.array(returns, dtype=float)
    mu      = r.mean() - risk_free
    neg     = r[r < 0]
    if len(neg) == 0:
        return 10.0   # no losses → perfect sortino (capped for display)
    down_dev = np.sqrt(np.mean(neg ** 2))
    if down_dev == 0:
        return 0.0
    return float(np.clip(mu / down_dev * np.sqrt(periods_per_year), -99.99, 99.99))


def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """
    Kelly % = W - (1-W) / R
    W = win rate, R = avg_win / avg_loss (reward/risk ratio).

    Returns optimal fraction of capital to risk (capped at 0.25).
    We use Half-Kelly (×0.5) for practical safety.

    Negative Kelly → no statistical edge → return 0.0.
    Reference: Kelly (1956) "A New Interpretation of Information Rate".
    """
    if avg_loss == 0 or win_rate <= 0:
        return 0.0
    R     = abs(avg_win) / abs(avg_loss)
    kelly = win_rate - (1 - win_rate) / R
    kelly *= 0.5   # Half-Kelly for safety
    return float(max(0.0, min(kelly, 0.25)))


def profit_factor_calc(wins_pnl: list, losses_pnl: list) -> float:
    """
    Gross Profit / Gross Loss.
    > 1.5 = good  |  > 2.0 = excellent  |  < 1.0 = losing strategy.
    """
    gross_win  = sum(p for p in wins_pnl if p > 0)
    gross_loss = abs(sum(p for p in losses_pnl if p < 0))
    if gross_loss == 0:
        return 999.0
    return float(gross_win / gross_loss)


def value_at_risk(pnl_list: list, confidence: float = 0.95) -> tuple:
    """
    Historical VaR and CVaR (Expected Shortfall) at given confidence level.

    VaR 95%: the maximum loss you'd expect in 95% of trading periods.
             Only 5% of days will lose more than this amount.

    CVaR 95% (Expected Shortfall): average loss in the worst 5% of cases.
             More conservative than VaR — tells you how bad the tail really is.

    Returns: (var_usdt, cvar_usdt)  both as positive numbers (loss amounts).

    Reference: QuantInsti Risk Metrics — VaR section.
    """
    if len(pnl_list) < 10:
        return 0.0, 0.0

    pnl    = np.array(pnl_list, dtype=float)
    cutoff = np.percentile(pnl, (1 - confidence) * 100)  # e.g. 5th percentile
    var    = float(max(0.0, -cutoff))   # loss is positive

    # CVaR = mean of losses worse than VaR
    tail   = pnl[pnl <= cutoff]
    cvar   = float(max(0.0, -tail.mean())) if len(tail) > 0 else var
    return round(var, 4), round(cvar, 4)


def streak_stats(pnl_list: list) -> tuple:
    """
    Compute max win streak and max loss streak from trade PnL history.
    Returns (max_win_streak, max_loss_streak).
    """
    if not pnl_list:
        return 0, 0
    max_w = max_l = 0
    cur_w = cur_l = 0
    for pnl in pnl_list:
        if pnl > 0:
            cur_w += 1
            cur_l  = 0
        else:
            cur_l += 1
            cur_w  = 0
        max_w = max(max_w, cur_w)
        max_l = max(max_l, cur_l)
    return max_w, max_l


# ── Risk-Adjusted Leverage Optimizer ──────────────────────────────────────────

def risk_adjusted_leverage(
    atr_pct:    float,
    calmar:     float,
    mdd:        float,
    kelly:      float,
    win_rate:   float,
    lev_min:    int   = 4,
    lev_max:    int   = 8,
    sortino:    float = 0.0,
    profit_fac: float = 1.0,
    var_pct:    float = 0.0,   # VaR as % of capital (0.05 = 5%)
    streak_loss: int  = 0,      # current or recent max loss streak
) -> int:
    """
    Dynamically select leverage in [lev_min, lev_max].

    Scoring system — starts at midpoint, positive = go higher, negative = go lower.
    All 8 factors contribute, giving a more balanced and robust decision than the old 5.

    Factor weights (approx):
      ATR volatility     : ±2.0  (highest weight — immediate risk)
      Max Drawdown       : ±3.0  (second highest — historical worst-case)
      Calmar ratio       : ±2.0  (quality of returns vs drawdown)
      Sortino ratio      : ±1.5  (downside-only risk quality)
      Kelly fraction     : ±1.5  (statistical edge strength)
      Win rate           : ±1.5  (base performance)
      Profit factor      : ±1.0  (gross profitability)
      VaR / Streak       : ±1.0  (tail risk + momentum)
    """
    mid   = (lev_min + lev_max) / 2.0
    score = 0.0

    # ── Factor 1: ATR volatility (immediate market risk) ─────────────────────
    if atr_pct < 0.005:
        score += 2.0    # very calm — can leverage higher
    elif atr_pct < 0.010:
        score += 1.0
    elif atr_pct < 0.015:
        score += 0.0
    elif atr_pct < 0.020:
        score -= 1.0
    elif atr_pct < 0.030:
        score -= 1.5
    else:
        score -= 2.0    # very volatile — reduce hard

    # ── Factor 2: Max Drawdown (historical worst case) ────────────────────────
    if mdd < 0.05:
        score += 2.0    # excellent — almost no drawdown
    elif mdd < 0.08:
        score += 1.0
    elif mdd < 0.12:
        score += 0.0
    elif mdd < 0.18:
        score -= 1.0
    elif mdd < 0.25:
        score -= 2.0
    else:
        score -= 3.0    # dangerous drawdown history

    # ── Factor 3: Calmar ratio (returns/drawdown quality) ────────────────────
    if calmar > 3.0:
        score += 2.0
    elif calmar > 1.5:
        score += 1.0
    elif calmar > 0.5:
        score += 0.0
    elif calmar > 0:
        score -= 0.5
    else:
        score -= 1.5   # negative or near-zero Calmar → bad track record

    # ── Factor 4: Sortino ratio (downside risk quality) ───────────────────────
    if sortino > 3.0:
        score += 1.5
    elif sortino > 1.5:
        score += 0.75
    elif sortino > 0.5:
        score += 0.0
    elif sortino > 0:
        score -= 0.5
    else:
        score -= 1.0   # negative Sortino — losses dominate

    # ── Factor 5: Kelly fraction (edge strength) ──────────────────────────────
    if kelly > 0.15:
        score += 1.5
    elif kelly > 0.10:
        score += 0.75
    elif kelly > 0.05:
        score += 0.0
    else:
        score -= 0.75  # weak or no statistical edge

    # ── Factor 6: Win rate ────────────────────────────────────────────────────
    if win_rate > 0.65:
        score += 1.5
    elif win_rate > 0.55:
        score += 0.5
    elif win_rate > 0.45:
        score -= 0.25
    else:
        score -= 1.5

    # ── Factor 7: Profit factor ───────────────────────────────────────────────
    if profit_fac > 2.0:
        score += 1.0
    elif profit_fac > 1.5:
        score += 0.5
    elif profit_fac > 1.2:
        score += 0.0
    elif profit_fac > 1.0:
        score -= 0.25
    else:
        score -= 1.0   # losing money overall

    # ── Factor 8: VaR % and loss streak (tail risk + momentum) ───────────────
    # VaR as fraction of capital (e.g. 0.05 = 5% capital at risk in worst 5% days)
    if var_pct > 0.15:
        score -= 1.0   # heavy tail risk
    elif var_pct > 0.08:
        score -= 0.5
    elif 0 < var_pct < 0.03:
        score += 0.25  # small tail risk

    # Consecutive losses (momentum penalty)
    if streak_loss >= 5:
        score -= 1.0
    elif streak_loss >= 3:
        score -= 0.5

    # ── Map total score → leverage ─────────────────────────────────────────────
    # Score range: roughly -13 to +13 (sum of all max weights)
    # Normalise to [-1, +1] with divisor 12
    lev_range  = lev_max - lev_min
    normalised = np.clip(score / 12.0, -1.0, 1.0)
    lev_raw    = mid + normalised * lev_range / 2.0
    lev        = int(round(max(lev_min, min(lev_max, lev_raw))))

    logger.info(
        f"RiskLeverage | score={score:+.1f} | "
        f"ATR={atr_pct:.2%} MDD={mdd:.1%} Calmar={calmar:.2f} "
        f"Sortino={sortino:.2f} Kelly={kelly:.1%} WR={win_rate:.1%} "
        f"PF={profit_fac:.2f} VaR={var_pct:.1%} LossStreak={streak_loss} "
        f"→ {lev}x [range {lev_min}-{lev_max}x]"
    )
    return lev


# ── Full Report Generator ──────────────────────────────────────────────────────

def build_risk_report(symbol: str, trades_df: pd.DataFrame,
                      initial_capital: float) -> RiskReport:
    """
    Build a complete RiskReport from a trades DataFrame.
    trades_df must have columns: pnl_usdt, pnl_pct
    """
    r = RiskReport(symbol=symbol)
    if trades_df is None or len(trades_df) == 0:
        return r

    df = trades_df.copy()
    r.total_trades = len(df)
    wins_df  = df[df["pnl_usdt"] > 0]
    loss_df  = df[df["pnl_usdt"] <= 0]
    r.wins   = len(wins_df)
    r.losses = len(loss_df)
    r.win_rate    = r.wins / r.total_trades if r.total_trades else 0.0
    r.total_pnl   = float(df["pnl_usdt"].sum())
    r.avg_win     = float(wins_df["pnl_usdt"].mean()) if len(wins_df) else 0.0
    r.avg_loss    = float(loss_df["pnl_usdt"].mean()) if len(loss_df) else 0.0
    r.best_trade  = float(df["pnl_usdt"].max())
    r.worst_trade = float(df["pnl_usdt"].min())
    r.profit_factor = profit_factor_calc(
        wins_df["pnl_usdt"].tolist(), loss_df["pnl_usdt"].tolist()
    )

    # Equity curve
    equity = [initial_capital] + (initial_capital + df["pnl_usdt"].cumsum()).tolist()
    r.equity_curve = [float(e) for e in equity]

    # Drawdown
    r.max_drawdown, r.max_drawdown_abs, _, _ = max_drawdown(equity)

    # Ratios
    returns = df["pnl_pct"].tolist()
    pnl_list = df["pnl_usdt"].tolist()

    r.calmar_ratio  = calmar_ratio(equity)
    r.sharpe_ratio  = sharpe_ratio(returns)
    r.sortino_ratio = sortino_ratio(returns)
    r.kelly_pct     = kelly_criterion(r.win_rate, r.avg_win, abs(r.avg_loss))

    # VaR / CVaR
    r.var_95, r.cvar_95 = value_at_risk(pnl_list, confidence=0.95)

    # Streaks
    r.max_win_streak, r.max_loss_streak = streak_stats(pnl_list)

    # Recommended risk (Half-Kelly, capped between 0.5% and 5%)
    r.recommended_risk = round(max(0.005, min(r.kelly_pct, 0.05)), 3)

    return r


# ── Aggregate Portfolio Report ─────────────────────────────────────────────────

def build_portfolio_report(symbol_reports: List[RiskReport],
                           initial_capital: float) -> RiskReport:
    """
    Aggregate all symbol reports into a single portfolio-level report.
    This gives accurate cross-symbol metrics for Telegram status.
    """
    all_pnl  = []
    all_pct  = []
    all_wins = 0
    all_loss = 0
    total    = 0

    for r in symbol_reports:
        if r.total_trades == 0:
            continue
        total    += r.total_trades
        all_wins += r.wins
        all_loss += r.losses

    # Build combined equity from initial_capital + all trades (sorted by trade order is unknown,
    # so we use the sum of total PnL across all symbols for the equity curve)
    # For a proper multi-symbol equity curve we need all trades combined from CSV.
    # This function provides a reasonable approximation.
    total_pnl = sum(r.total_pnl for r in symbol_reports)
    active_reports = [r for r in symbol_reports if r.total_trades > 0]
    best  = max([r.best_trade  for r in active_reports], default=0.0)
    worst = min([r.worst_trade for r in active_reports], default=0.0)

    agg = RiskReport(symbol="PORTFOLIO")
    agg.total_trades  = total
    agg.wins          = all_wins
    agg.losses        = all_loss
    agg.win_rate      = all_wins / total if total else 0.0
    agg.total_pnl     = total_pnl
    agg.best_trade    = best
    agg.worst_trade   = worst

    # Average weighted ratios across symbols that have trades
    active = [r for r in symbol_reports if r.total_trades >= 5]
    if active:
        agg.calmar_ratio  = float(np.mean([r.calmar_ratio  for r in active]))
        agg.sharpe_ratio  = float(np.mean([r.sharpe_ratio  for r in active]))
        agg.sortino_ratio = float(np.mean([r.sortino_ratio for r in active]))
        agg.kelly_pct     = float(np.mean([r.kelly_pct     for r in active]))
        agg.profit_factor = float(np.mean([r.profit_factor for r in active]))
        agg.max_drawdown  = max(r.max_drawdown for r in active)
        agg.var_95        = float(np.mean([r.var_95  for r in active]))
        agg.cvar_95       = float(np.mean([r.cvar_95 for r in active]))
        agg.max_win_streak  = max([r.max_win_streak  for r in active], default=0)
        agg.max_loss_streak = max([r.max_loss_streak for r in active], default=0)

    return agg


# ── Portfolio Comparison Table ─────────────────────────────────────────────────

def compare_portfolios(reports: List[RiskReport]) -> pd.DataFrame:
    """Tabular comparison of all symbol reports."""
    rows = []
    for r in reports:
        rows.append({
            "Symbol":      r.symbol,
            "Trades":      r.total_trades,
            "WinRate":     f"{r.win_rate:.1%}",
            "TotalPnL":    f"{r.total_pnl:+.2f}",
            "MaxDD":       f"{r.max_drawdown:.1%}",
            "Calmar":      f"{r.calmar_ratio:.2f}",
            "Sharpe":      f"{r.sharpe_ratio:.2f}",
            "Sortino":     f"{r.sortino_ratio:.2f}",
            "Kelly%":      f"{r.kelly_pct:.1%}",
            "ProfitFactor":f"{r.profit_factor:.2f}",
            "VaR95":       f"{r.var_95:+.2f}",
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_calmar_num"] = [r.calmar_ratio for r in reports]
        df = df.sort_values("_calmar_num", ascending=False).drop("_calmar_num", axis=1)
    return df


# ── ML Equity Feature Extraction ──────────────────────────────────────────────

def equity_curve_features(equity_curve: list) -> dict:
    """
    Extract numerical ML features from the equity curve.
    Added to every training sample so the model learns to reduce size
    during drawdown regimes.
    """
    if len(equity_curve) < 5:
        return {
            "eq_momentum_5":    0.0,
            "eq_momentum_10":   0.0,
            "eq_drawdown_now":  0.0,
            "eq_recovery":      0.0,
            "eq_volatility":    0.0,
            "eq_is_recovering": 0,
        }
    eq  = np.array(equity_curve[-50:], dtype=float)
    ret = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1)

    peak      = eq.max()
    curr      = eq[-1]
    dd_now    = (peak - curr) / peak if peak > 0 else 0.0
    eq_range  = peak - eq.min()
    recovery  = (curr - eq.min()) / eq_range if eq_range > 0 else 1.0
    mom_5     = (eq[-1] / eq[-5]  - 1) if len(eq) >= 5  else 0.0
    mom_10    = (eq[-1] / eq[-10] - 1) if len(eq) >= 10 else 0.0
    volatility = float(ret.std()) if len(ret) > 1 else 0.0

    return {
        "eq_momentum_5":    float(mom_5),
        "eq_momentum_10":   float(mom_10),
        "eq_drawdown_now":  float(dd_now),
        "eq_recovery":      float(recovery),
        "eq_volatility":    float(volatility),
        "eq_is_recovering": int(mom_5 > 0 and dd_now > 0.02),
    }


# ── Persistent Metrics State ───────────────────────────────────────────────────

class MetricsState:
    """Saves risk metrics state across restarts."""

    def __init__(self, filepath: str = METRICS_FILE):
        self.filepath = filepath
        self.data     = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"reports": {}, "equity_curves": {}}

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.error(f"MetricsState save failed: {e}")

    def update_report(self, report: RiskReport):
        d = asdict(report)
        d.pop("equity_curve", None)
        self.data["reports"][report.symbol] = d
        self.data["equity_curves"][report.symbol] = report.equity_curve[-200:]
        self.save()

    def get_report(self, symbol: str) -> dict:
        return self.data["reports"].get(symbol, {})

    def get_equity_curve(self, symbol: str) -> list:
        return self.data["equity_curves"].get(symbol, [])

    def get_all_reports(self) -> dict:
        return self.data.get("reports", {})
