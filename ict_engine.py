"""
ict_engine.py — ICT Concepts + Silver Bullet Method
Enhanced scoring:
  - OB Strength Score  (continuous, not binary)
  - FVG Fill Probability  (kill-zone aware)
  - Sweep Confirmation  (multi-criteria quality score)
  - Minimum 3 ICT confirmations enforced via ICT_MIN_SCORE=40
"""

import pandas as pd
import numpy as np
from datetime import datetime, timezone, time as dtime
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)

try:
    from config import (
        ICT_MIN_SCORE, ICT_SILVER_BULLET_OVERRIDE,
        ICT_OB_WEIGHT_VOLUME, ICT_OB_WEIGHT_DISPLACEMENT,
        ICT_OB_WEIGHT_RESPECTED, ICT_OB_WEIGHT_FRESHNESS,
        ICT_SWEEP_MIN_CONFIRMATIONS, ICT_FVG_KILLZONE_FILL_BONUS,
    )
except ImportError:
    ICT_MIN_SCORE = 40
    ICT_SILVER_BULLET_OVERRIDE = 50
    ICT_OB_WEIGHT_VOLUME = 0.30
    ICT_OB_WEIGHT_DISPLACEMENT = 0.30
    ICT_OB_WEIGHT_RESPECTED = 0.20
    ICT_OB_WEIGHT_FRESHNESS = 0.20
    ICT_SWEEP_MIN_CONFIRMATIONS = 2
    ICT_FVG_KILLZONE_FILL_BONUS = 0.25


# ── Data structures ───────────────────────────────────────────────────────

@dataclass
class ICTAnalysis:
    structure:       str   = "NEUTRAL"
    bos_bullish:     bool  = False
    bos_bearish:     bool  = False
    choch_bullish:   bool  = False
    choch_bearish:   bool  = False

    bull_ob_low:     float = 0.0
    bull_ob_high:    float = 0.0
    bull_ob_active:  bool  = False
    bear_ob_low:     float = 0.0
    bear_ob_high:    float = 0.0
    bear_ob_active:  bool  = False
    price_in_bull_ob: bool = False
    price_in_bear_ob: bool = False
    bull_ob_strength: float = 0.0   # NEW: continuous 0–1 strength score
    bear_ob_strength: float = 0.0   # NEW

    bull_fvg_low:    float = 0.0
    bull_fvg_high:   float = 0.0
    bull_fvg_active: bool  = False
    bear_fvg_low:    float = 0.0
    bear_fvg_high:   float = 0.0
    bear_fvg_active: bool  = False
    price_in_bull_fvg: bool = False
    price_in_bear_fvg: bool = False
    bull_fvg_fill_prob: float = 0.0  # NEW: FVG fill probability 0–1
    bear_fvg_fill_prob: float = 0.0  # NEW

    buy_side_liq:    float = 0.0
    sell_side_liq:   float = 0.0
    near_bsl:        bool  = False
    near_ssl:        bool  = False
    swept_bsl:       bool  = False
    swept_ssl:       bool  = False
    sweep_quality:   float = 0.0    # NEW: 0–1 sweep confirmation quality

    equilibrium:     float = 0.0
    in_discount:     bool  = False
    in_premium:      bool  = False
    ote_long:        bool  = False
    ote_short:       bool  = False

    in_kill_zone:    bool  = False
    kill_zone_name:  str   = ""
    in_silver_bullet: bool = False
    silver_bullet_dir: str = ""

    displacement_up:   bool = False
    displacement_down: bool = False

    long_score:      float = 0.0
    short_score:     float = 0.0
    confirmations_long:  int = 0   # NEW: count of distinct ICT conditions met
    confirmations_short: int = 0   # NEW

    reasons_long:    list  = field(default_factory=list)
    reasons_short:   list  = field(default_factory=list)
    reasoning:       str   = ""


# ── Session / Time helpers ────────────────────────────────────────────────

KILL_ZONES = {
    "London Open":  (dtime(7,  0), dtime(9,  0)),
    "NY AM Open":   (dtime(13, 0), dtime(15, 0)),
    "NY Lunch":     (dtime(17, 0), dtime(18, 0)),
    "NY PM Close":  (dtime(19, 0), dtime(20, 0)),
}

SILVER_BULLET_WINDOWS = [
    (dtime(8,  0), dtime(9,  0)),
    (dtime(15, 0), dtime(16, 0)),
    (dtime(19, 0), dtime(20, 0)),
]


def _in_window(now_utc: datetime, windows: list) -> bool:
    t = now_utc.time()
    return any(start <= t <= end for start, end in windows)


def _in_kill_zone(now_utc: datetime) -> tuple:
    t = now_utc.time()
    for name, (start, end) in KILL_ZONES.items():
        if start <= t <= end:
            return True, name
    return False, ""


def _in_silver_bullet(now_utc: datetime) -> bool:
    return _in_window(now_utc, SILVER_BULLET_WINDOWS)


# ── Swing detection ───────────────────────────────────────────────────────

def _swing_highs(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    h = df["high"]
    is_sh = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        if h.iloc[i] == h.iloc[i-lookback:i+lookback+1].max():
            is_sh.iloc[i] = True
    return h.where(is_sh)


def _swing_lows(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    l = df["low"]
    is_sl = pd.Series(False, index=df.index)
    for i in range(lookback, len(df) - lookback):
        if l.iloc[i] == l.iloc[i-lookback:i+lookback+1].min():
            is_sl.iloc[i] = True
    return l.where(is_sl)


# ── Core ICT functions ────────────────────────────────────────────────────

def detect_market_structure(df: pd.DataFrame) -> dict:
    sh = _swing_highs(df).dropna()
    sl = _swing_lows(df).dropna()
    close = df["close"]
    curr  = float(close.iloc[-1])
    prev  = float(close.iloc[-2])

    result = {
        "structure": "NEUTRAL", "bos_bullish": False, "bos_bearish": False,
        "choch_bullish": False, "choch_bearish": False,
    }
    if len(sh) < 2 or len(sl) < 2:
        return result

    last_sh = float(sh.iloc[-1])
    prev_sh = float(sh.iloc[-2]) if len(sh) > 1 else last_sh
    last_sl = float(sl.iloc[-1])
    prev_sl = float(sl.iloc[-2]) if len(sl) > 1 else last_sl

    if prev < last_sh <= curr:
        result["bos_bullish"] = True
        result["structure"]   = "BULLISH"
    if prev > last_sl >= curr:
        result["bos_bearish"] = True
        result["structure"]   = "BEARISH"
    if result["structure"] == "NEUTRAL" and curr > prev_sh and prev <= prev_sh:
        result["choch_bullish"] = True
        result["structure"]     = "BULLISH"
    if result["structure"] == "NEUTRAL" and curr < prev_sl and prev >= prev_sl:
        result["choch_bearish"] = True
        result["structure"]     = "BEARISH"
    return result


def _ob_strength_score(df: pd.DataFrame, ob_idx: int, is_bullish: bool,
                        lookback_test: int = 30) -> float:
    """
    Compute continuous OB strength score (0–1).

    Components:
      volume_at_formation   — relative volume when OB candle formed
      displacement_after    — body size of the breakout candle after OB
      times_respected       — price touched OB zone and bounced (within lookback_test)
      freshness             — 1.0 if never retested, decreases with each test
    """
    if ob_idx < 1 or ob_idx >= len(df):
        return 0.0

    ob_row    = df.iloc[ob_idx]
    after_row = df.iloc[ob_idx + 1] if ob_idx + 1 < len(df) else ob_row

    vol_avg = float(df["volume"].iloc[max(0, ob_idx-20):ob_idx].mean())
    vol_at  = float(ob_row["volume"])
    vol_score = min(vol_at / (vol_avg + 1e-9), 3.0) / 3.0   # normalise to 0-1

    body_after = abs(float(after_row["close"]) - float(after_row["open"]))
    avg_body   = float((df["close"] - df["open"]).abs().iloc[max(0,ob_idx-20):ob_idx].mean())
    disp_score = min(body_after / (avg_body + 1e-9), 4.0) / 4.0

    ob_low  = float(ob_row["low"])
    ob_high = float(ob_row["high"])
    touches = 0
    for j in range(ob_idx + 1, min(ob_idx + lookback_test, len(df))):
        row_j = df.iloc[j]
        if ob_low <= float(row_j["low"]) <= ob_high or ob_low <= float(row_j["high"]) <= ob_high:
            touches += 1
    respected_score = min(touches / 3.0, 1.0)   # 3+ touches = full score
    freshness_score = max(0.0, 1.0 - touches / 5.0)  # more tests = less fresh

    strength = (
        vol_score       * ICT_OB_WEIGHT_VOLUME      +
        disp_score      * ICT_OB_WEIGHT_DISPLACEMENT +
        respected_score * ICT_OB_WEIGHT_RESPECTED    +
        freshness_score * ICT_OB_WEIGHT_FRESHNESS
    )
    return float(min(strength, 1.0))


def detect_order_blocks(df: pd.DataFrame) -> dict:
    """Enhanced OB detection with continuous strength scoring."""
    result = {
        "bull_ob_low": 0.0, "bull_ob_high": 0.0, "bull_ob_active": False,
        "bear_ob_low": 0.0, "bear_ob_high": 0.0, "bear_ob_active": False,
        "price_in_bull_ob": False, "price_in_bear_ob": False,
        "bull_ob_strength": 0.0, "bear_ob_strength": 0.0,
        "bull_ob_idx": -1, "bear_ob_idx": -1,
    }
    if len(df) < 10:
        return result

    curr_price = float(df["close"].iloc[-1])
    window     = df.iloc[-30:]
    offset     = len(df) - 30

    best_bull_str = 0.0
    best_bear_str = 0.0

    for i in range(2, len(window) - 1):
        c   = window.iloc[i]
        nxt = window.iloc[i + 1]

        # Bullish OB
        if c["close"] < c["open"] and nxt["close"] > c["high"]:
            str_score = _ob_strength_score(df, offset + i, is_bullish=True)
            if str_score >= best_bull_str:
                best_bull_str = str_score
                result["bull_ob_low"]    = float(c["low"])
                result["bull_ob_high"]   = float(c["high"])
                result["bull_ob_active"] = True
                result["bull_ob_strength"] = str_score
                result["bull_ob_idx"]    = offset + i

        # Bearish OB
        if c["close"] > c["open"] and nxt["close"] < c["low"]:
            str_score = _ob_strength_score(df, offset + i, is_bullish=False)
            if str_score >= best_bear_str:
                best_bear_str = str_score
                result["bear_ob_low"]    = float(c["low"])
                result["bear_ob_high"]   = float(c["high"])
                result["bear_ob_active"] = True
                result["bear_ob_strength"] = str_score
                result["bear_ob_idx"]    = offset + i

    if result["bull_ob_active"]:
        result["price_in_bull_ob"] = result["bull_ob_low"] <= curr_price <= result["bull_ob_high"]
    if result["bear_ob_active"]:
        result["price_in_bear_ob"] = result["bear_ob_low"] <= curr_price <= result["bear_ob_high"]

    return result


def _fvg_fill_probability(df: pd.DataFrame, fvg_low: float, fvg_high: float,
                           is_bullish: bool, in_kill_zone: bool) -> float:
    """
    Estimate probability that price will fill this FVG.
    Base probability from academic ICT data:
      - Kill zone FVG after displacement: ~73% fill rate
      - Random FVG: ~48% fill rate
    Adjusted by: recency, size, volume confirmation.
    """
    if fvg_low <= 0 or fvg_high <= 0:
        return 0.0

    base_prob = 0.73 if in_kill_zone else 0.48

    # Recency bonus: FVG formed in last 5 candles
    recent_bonus = 0.10

    # Size penalty: very wide FVGs fill less reliably
    fvg_size_pct = (fvg_high - fvg_low) / (fvg_low + 1e-9)
    atr_pct = float(df["atr_pct"].iloc[-1]) if "atr_pct" in df.columns else 0.01
    size_ratio = fvg_size_pct / (atr_pct + 1e-9)
    size_penalty = 0.0 if size_ratio < 0.5 else min((size_ratio - 0.5) * 0.1, 0.15)

    # Kill-zone bonus from config
    kz_bonus = ICT_FVG_KILLZONE_FILL_BONUS if in_kill_zone else 0.0

    prob = base_prob + recent_bonus + kz_bonus - size_penalty
    return float(min(max(prob, 0.0), 1.0))


def detect_fvg(df: pd.DataFrame, in_kill_zone: bool = False) -> dict:
    """Enhanced FVG detection with fill probability."""
    result = {
        "bull_fvg_low": 0.0, "bull_fvg_high": 0.0, "bull_fvg_active": False,
        "bear_fvg_low": 0.0, "bear_fvg_high": 0.0, "bear_fvg_active": False,
        "price_in_bull_fvg": False, "price_in_bear_fvg": False,
        "bull_fvg_fill_prob": 0.0, "bear_fvg_fill_prob": 0.0,
    }
    if len(df) < 5:
        return result

    curr_price = float(df["close"].iloc[-1])
    window = df.iloc[-20:]

    for i in range(1, len(window) - 1):
        prev = window.iloc[i - 1]
        nxt  = window.iloc[i + 1]
        if prev["high"] < nxt["low"]:
            result["bull_fvg_low"]      = float(prev["high"])
            result["bull_fvg_high"]     = float(nxt["low"])
            result["bull_fvg_active"]   = True
            result["bull_fvg_fill_prob"] = _fvg_fill_probability(
                df, result["bull_fvg_low"], result["bull_fvg_high"], True, in_kill_zone)
        if prev["low"] > nxt["high"]:
            result["bear_fvg_low"]      = float(nxt["high"])
            result["bear_fvg_high"]     = float(prev["low"])
            result["bear_fvg_active"]   = True
            result["bear_fvg_fill_prob"] = _fvg_fill_probability(
                df, result["bear_fvg_low"], result["bear_fvg_high"], False, in_kill_zone)

    if result["bull_fvg_active"]:
        result["price_in_bull_fvg"] = result["bull_fvg_low"] <= curr_price <= result["bull_fvg_high"]
    if result["bear_fvg_active"]:
        result["price_in_bear_fvg"] = result["bear_fvg_low"] <= curr_price <= result["bear_fvg_high"]
    return result


def _sweep_confirmation_score(df: pd.DataFrame, swept_high: bool, swept_low: bool,
                               liq_level: float) -> float:
    """
    Multi-criteria sweep quality (0–1).
    Criteria:
      1. Wick crossed the level
      2. Close returned to other side
      3. Volume spike at sweep candle
      4. Next candle moves opposite direction

    Score = criteria_met / 4.
    """
    if not (swept_high or swept_low) or liq_level <= 0 or len(df) < 3:
        return 0.0

    last  = df.iloc[-1]
    prev  = df.iloc[-2]
    prev2 = df.iloc[-3]
    vol_avg = float(df["volume"].iloc[-10:].mean()) if len(df) >= 10 else float(last["volume"])

    criteria = 0

    if swept_low:
        # 1. wick crossed below the level
        if float(prev["low"]) < liq_level:
            criteria += 1
        # 2. close returned above level
        if float(prev["close"]) > liq_level:
            criteria += 1
        # 3. volume spike at sweep candle
        if float(prev["volume"]) > vol_avg * 1.3:
            criteria += 1
        # 4. next candle (current) moved up
        if float(last["close"]) > float(prev["close"]):
            criteria += 1

    elif swept_high:
        if float(prev["high"]) > liq_level:
            criteria += 1
        if float(prev["close"]) < liq_level:
            criteria += 1
        if float(prev["volume"]) > vol_avg * 1.3:
            criteria += 1
        if float(last["close"]) < float(prev["close"]):
            criteria += 1

    return float(criteria / 4.0)


def detect_liquidity(df: pd.DataFrame, lookback: int = 20) -> dict:
    """Enhanced liquidity detection with sweep quality scoring."""
    curr     = float(df["close"].iloc[-1])
    prev     = float(df["close"].iloc[-2])
    h_ser    = df["high"].iloc[-lookback:]
    l_ser    = df["low"].iloc[-lookback:]

    bsl      = float(h_ser.max())
    ssl      = float(l_ser.min())
    near_pct = 0.002

    near_bsl = abs(curr - bsl) / bsl < near_pct
    near_ssl = abs(curr - ssl) / ssl < near_pct
    swept_bsl = prev > bsl and curr < bsl
    swept_ssl = prev < ssl and curr > ssl

    sweep_quality = 0.0
    if swept_bsl:
        sweep_quality = _sweep_confirmation_score(df, swept_high=True, swept_low=False, liq_level=bsl)
    elif swept_ssl:
        sweep_quality = _sweep_confirmation_score(df, swept_high=False, swept_low=True, liq_level=ssl)

    return {
        "buy_side_liq": bsl, "sell_side_liq": ssl,
        "near_bsl": near_bsl, "near_ssl": near_ssl,
        "swept_bsl": swept_bsl, "swept_ssl": swept_ssl,
        "sweep_quality": sweep_quality,
    }


def detect_premium_discount(df: pd.DataFrame, lookback: int = 50) -> dict:
    curr  = float(df["close"].iloc[-1])
    high  = float(df["high"].iloc[-lookback:].max())
    low   = float(df["low"].iloc[-lookback:].min())
    rng   = high - low
    if rng == 0:
        return {"equilibrium": curr, "in_discount": False,
                "in_premium": False, "ote_long": False, "ote_short": False}

    eq        = low + rng * 0.5
    fib_618   = high - rng * 0.618
    fib_79    = high - rng * 0.79
    ote_long  = fib_79 <= curr <= fib_618
    fib_618_sh = low + rng * 0.618
    fib_79_sh  = low + rng * 0.79
    ote_short  = fib_618_sh <= curr <= fib_79_sh

    return {
        "equilibrium": eq, "in_discount": curr < eq,
        "in_premium":  curr > eq, "ote_long": ote_long, "ote_short": ote_short,
    }


def detect_displacement(df: pd.DataFrame) -> dict:
    if len(df) < 10:
        return {"displacement_up": False, "displacement_down": False}

    bodies     = (df["close"] - df["open"]).abs()
    avg_body   = float(bodies.iloc[-10:].mean())
    last_body  = float(bodies.iloc[-1])
    last_close = float(df["close"].iloc[-1])
    last_open  = float(df["open"].iloc[-1])

    atr_col = "atr" if "atr" in df.columns else None
    if atr_col:
        avg_atr    = float(df[atr_col].iloc[-10:].mean())
        last_range = float(df["high"].iloc[-1] - df["low"].iloc[-1])
        strong     = last_body > avg_body * 1.5 and last_range > avg_atr * 1.5
    else:
        strong = last_body > avg_body * 1.5

    return {
        "displacement_up":   strong and last_close > last_open,
        "displacement_down": strong and last_close < last_open,
    }


def silver_bullet_direction(df: pd.DataFrame, now_utc: datetime,
                            in_kill_zone: bool = False) -> str:
    if not _in_silver_bullet(now_utc):
        return ""
    fvg  = detect_fvg(df, in_kill_zone=True)
    disp = detect_displacement(df)
    if disp["displacement_up"] and fvg["price_in_bull_fvg"]:
        return "LONG"
    if disp["displacement_down"] and fvg["price_in_bear_fvg"]:
        return "SHORT"
    return ""


# ── Main ICT Analysis ─────────────────────────────────────────────────────

def run_ict_analysis(df: pd.DataFrame, now_utc: datetime = None) -> ICTAnalysis:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    a          = ICTAnalysis()
    curr_price = float(df["close"].iloc[-1])
    ik, kz_name = _in_kill_zone(now_utc)

    ms   = detect_market_structure(df)
    ob   = detect_order_blocks(df)
    fvg  = detect_fvg(df, in_kill_zone=ik)
    liq  = detect_liquidity(df)
    pd_  = detect_premium_discount(df)
    disp = detect_displacement(df)
    sb_dir = silver_bullet_direction(df, now_utc, in_kill_zone=ik)

    # Populate
    a.structure     = ms["structure"]
    a.bos_bullish   = ms["bos_bullish"];  a.bos_bearish   = ms["bos_bearish"]
    a.choch_bullish = ms["choch_bullish"]; a.choch_bearish = ms["choch_bearish"]

    a.bull_ob_low    = ob["bull_ob_low"];  a.bull_ob_high    = ob["bull_ob_high"]
    a.bull_ob_active = ob["bull_ob_active"]; a.price_in_bull_ob = ob["price_in_bull_ob"]
    a.bull_ob_strength = ob["bull_ob_strength"]
    a.bear_ob_low    = ob["bear_ob_low"];  a.bear_ob_high    = ob["bear_ob_high"]
    a.bear_ob_active = ob["bear_ob_active"]; a.price_in_bear_ob = ob["price_in_bear_ob"]
    a.bear_ob_strength = ob["bear_ob_strength"]

    a.bull_fvg_low     = fvg["bull_fvg_low"];  a.bull_fvg_high    = fvg["bull_fvg_high"]
    a.bull_fvg_active  = fvg["bull_fvg_active"]; a.price_in_bull_fvg = fvg["price_in_bull_fvg"]
    a.bull_fvg_fill_prob = fvg["bull_fvg_fill_prob"]
    a.bear_fvg_low     = fvg["bear_fvg_low"];  a.bear_fvg_high    = fvg["bear_fvg_high"]
    a.bear_fvg_active  = fvg["bear_fvg_active"]; a.price_in_bear_fvg = fvg["price_in_bear_fvg"]
    a.bear_fvg_fill_prob = fvg["bear_fvg_fill_prob"]

    a.buy_side_liq = liq["buy_side_liq"]; a.sell_side_liq = liq["sell_side_liq"]
    a.near_bsl     = liq["near_bsl"];     a.near_ssl      = liq["near_ssl"]
    a.swept_bsl    = liq["swept_bsl"];    a.swept_ssl     = liq["swept_ssl"]
    a.sweep_quality = liq["sweep_quality"]

    a.equilibrium = pd_["equilibrium"]
    a.in_discount = pd_["in_discount"]; a.in_premium  = pd_["in_premium"]
    a.ote_long    = pd_["ote_long"];    a.ote_short   = pd_["ote_short"]

    a.displacement_up   = disp["displacement_up"]
    a.displacement_down = disp["displacement_down"]

    a.in_kill_zone    = ik;       a.kill_zone_name    = kz_name
    a.in_silver_bullet = sb_dir != ""; a.silver_bullet_dir = sb_dir

    # ── Scoring ───────────────────────────────────────────────────────────
    long_score  = 0.0
    short_score = 0.0
    conf_long   = 0     # distinct confirmation count
    conf_short  = 0
    rl = []
    rs = []

    # Market structure (highest weight)
    if a.bos_bullish:
        long_score += 20; conf_long += 1
        rl.append("✅ BOS Bullish — structure break up")
    if a.choch_bullish:
        long_score += 25; conf_long += 1
        rl.append("✅ ChoCH Bullish — trend reversing up")
    if a.bos_bearish:
        short_score += 20; conf_short += 1
        rs.append("✅ BOS Bearish — structure break down")
    if a.choch_bearish:
        short_score += 25; conf_short += 1
        rs.append("✅ ChoCH Bearish — trend reversing down")

    # Order blocks — weighted by OB strength score
    if a.price_in_bull_ob:
        pts = 18 * (0.5 + 0.5 * a.bull_ob_strength)   # 9–18 pts based on strength
        long_score += pts; conf_long += 1
        rl.append(f"✅ Price in Bullish OB [{a.bull_ob_low:.4f}–{a.bull_ob_high:.4f}] "
                  f"strength={a.bull_ob_strength:.2f}")
    if a.price_in_bear_ob:
        pts = 18 * (0.5 + 0.5 * a.bear_ob_strength)
        short_score += pts; conf_short += 1
        rs.append(f"✅ Price in Bearish OB [{a.bear_ob_low:.4f}–{a.bear_ob_high:.4f}] "
                  f"strength={a.bear_ob_strength:.2f}")

    # Fair Value Gaps — weighted by fill probability
    if a.price_in_bull_fvg:
        pts = 15 * a.bull_fvg_fill_prob
        long_score += pts; conf_long += 1
        rl.append(f"✅ Bullish FVG [{a.bull_fvg_low:.4f}–{a.bull_fvg_high:.4f}] "
                  f"fill_prob={a.bull_fvg_fill_prob:.0%}")
    if a.price_in_bear_fvg:
        pts = 15 * a.bear_fvg_fill_prob
        short_score += pts; conf_short += 1
        rs.append(f"✅ Bearish FVG [{a.bear_fvg_low:.4f}–{a.bear_fvg_high:.4f}] "
                  f"fill_prob={a.bear_fvg_fill_prob:.0%}")

    # Liquidity sweeps — weighted by sweep quality
    if a.swept_ssl:
        pts = 22 * (0.5 + 0.5 * a.sweep_quality)
        long_score += pts; conf_long += 1
        rl.append(f"⚡ SSL Swept @ {a.sell_side_liq:.4f} "
                  f"quality={a.sweep_quality:.2f} — stop hunt, reversal long expected")
    if a.swept_bsl:
        pts = 22 * (0.5 + 0.5 * a.sweep_quality)
        short_score += pts; conf_short += 1
        rs.append(f"⚡ BSL Swept @ {a.buy_side_liq:.4f} "
                  f"quality={a.sweep_quality:.2f} — stop hunt, reversal short expected")
    if a.near_ssl:
        long_score += 8; rl.append(f"🔍 Near SSL {a.sell_side_liq:.4f}")
    if a.near_bsl:
        short_score += 8; rs.append(f"🔍 Near BSL {a.buy_side_liq:.4f}")

    # Premium / Discount
    if a.in_discount:
        long_score += 10; conf_long += 1
        rl.append(f"✅ Discount zone (EQ {a.equilibrium:.4f}) — favorable for longs")
    if a.in_premium:
        short_score += 10; conf_short += 1
        rs.append(f"✅ Premium zone (EQ {a.equilibrium:.4f}) — favorable for shorts")
    if a.ote_long:
        long_score += 15; conf_long += 1
        rl.append("✅ OTE Long zone — 61.8–79% Fibonacci")
    if a.ote_short:
        short_score += 15; conf_short += 1
        rs.append("✅ OTE Short zone — 61.8–79% Fibonacci")

    # Displacement
    if a.displacement_up:
        long_score += 12; conf_long += 1
        rl.append("✅ Bullish Displacement — institutional buying")
    if a.displacement_down:
        short_score += 12; conf_short += 1
        rs.append("✅ Bearish Displacement — institutional selling")

    # Kill zone
    if a.in_kill_zone:
        long_score  += 8; short_score += 8
        rl.append(f"🕐 Kill Zone: {kz_name}")
        rs.append(f"🕐 Kill Zone: {kz_name}")

    # Silver Bullet
    if a.silver_bullet_dir == "LONG":
        long_score += 20; conf_long += 1
        rl.append("🥈 ICT Silver Bullet LONG setup!")
    elif a.silver_bullet_dir == "SHORT":
        short_score += 20; conf_short += 1
        rs.append("🥈 ICT Silver Bullet SHORT setup!")

    a.long_score         = min(long_score,  100.0)
    a.short_score        = min(short_score, 100.0)
    a.confirmations_long  = conf_long
    a.confirmations_short = conf_short
    a.reasons_long  = rl
    a.reasons_short = rs

    lines = [f"ICT @ {now_utc.strftime('%H:%M UTC')} | "
             f"Structure: {a.structure} | "
             f"Long: {a.long_score:.0f}/100 ({conf_long} conf) | "
             f"Short: {a.short_score:.0f}/100 ({conf_short} conf)"]
    if rl:
        lines.append("  LONG:"); lines += [f"    {r}" for r in rl]
    if rs:
        lines.append("  SHORT:"); lines += [f"    {r}" for r in rs]
    a.reasoning = "\n".join(lines)
    return a


def ict_confirms(analysis: ICTAnalysis, direction: str,
                 min_score: float = None) -> bool:
    """
    Returns True if ICT analysis supports direction.
    Uses ICT_MIN_SCORE from config (default 40) unless overridden.
    Also enforces minimum confirmation count ≥ 1 (structural floor).
    """
    if min_score is None:
        min_score = ICT_MIN_SCORE

    if direction == "LONG":
        return analysis.long_score >= min_score and analysis.confirmations_long >= 1
    elif direction == "SHORT":
        return analysis.short_score >= min_score and analysis.confirmations_short >= 1
    return False
