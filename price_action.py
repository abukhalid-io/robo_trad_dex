"""
price_action.py — Price Action Patterns + ICT Features for ML
══════════════════════════════════════════════════════════════
Extracts numerical features from:
  Candlestick patterns: Pin Bar, Engulfing, Inside Bar, Doji, Marubozu,
                        Morning/Evening Star, Hammer, Shooting Star
  ICT concepts (enhanced — continuous, not binary):
      OB Strength Score     — continuous 0–1 (volume × displacement × freshness)
      FVG Fill Probability  — continuous 0–1 (kill-zone + displacement aware)
      Sweep Quality Score   — continuous 0–1 (4-criteria multi-confirmation)
      OTE Depth             — continuous 0–1 (how deep inside the 61.8–79% zone)
      Displacement Strength — continuous 0–1 (body × range relative to averages)

Binary flags are kept only where the condition is genuinely on/off (sessions,
BOS/ChoCH) — all strength/quality measures are continuous so the ML can weight
a "weak sweep" differently from a "perfect sweep."
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


# ── Candlestick Pattern Features ──────────────────────────────────────────

def candle_features(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    body       = (c - o).abs()
    full_range = h - l
    avg_body   = body.rolling(20).mean()
    avg_range  = full_range.rolling(20).mean()
    upper_wick = h - pd.concat([c, o], axis=1).max(axis=1)
    lower_wick = pd.concat([c, o], axis=1).min(axis=1) - l

    # ── Pin Bar ───────────────────────────────────────────────────────
    df["pa_bullish_pinbar"] = (
        (lower_wick > full_range * 0.60) &
        (body < full_range * 0.25) & (body > 0)
    ).astype(int)
    df["pa_bearish_pinbar"] = (
        (upper_wick > full_range * 0.60) &
        (body < full_range * 0.25) & (body > 0)
    ).astype(int)

    # ── Engulfing ─────────────────────────────────────────────────────
    prev_body_h = pd.concat([o.shift(1), c.shift(1)], axis=1).max(axis=1)
    prev_body_l = pd.concat([o.shift(1), c.shift(1)], axis=1).min(axis=1)
    curr_body_h = pd.concat([o, c], axis=1).max(axis=1)
    curr_body_l = pd.concat([o, c], axis=1).min(axis=1)
    df["pa_bull_engulf"] = (
        (c > o) & (o.shift(1) > c.shift(1)) &
        (curr_body_l < prev_body_l) & (curr_body_h > prev_body_h)
    ).astype(int)
    df["pa_bear_engulf"] = (
        (c < o) & (c.shift(1) > o.shift(1)) &
        (curr_body_h > prev_body_h) & (curr_body_l < prev_body_l)
    ).astype(int)

    # ── Inside Bar / Doji ─────────────────────────────────────────────
    df["pa_inside_bar"] = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)
    df["pa_doji"]       = (body < avg_body * 0.15).astype(int)

    # ── Marubozu ─────────────────────────────────────────────────────
    df["pa_bull_marubozu"] = (
        (c > o) & (body > avg_body * 1.5) &
        (upper_wick < body * 0.05) & (lower_wick < body * 0.05)
    ).astype(int)
    df["pa_bear_marubozu"] = (
        (c < o) & (body > avg_body * 1.5) &
        (upper_wick < body * 0.05) & (lower_wick < body * 0.05)
    ).astype(int)

    # ── Hammer / Shooting Star ────────────────────────────────────────
    df["pa_hammer"] = (
        (lower_wick > body * 2) & (upper_wick < body * 0.3) & (body > 0)
    ).astype(int)
    df["pa_shooting_star"] = (
        (upper_wick > body * 2) & (lower_wick < body * 0.3) & (body > 0)
    ).astype(int)

    # ── Morning / Evening Star ────────────────────────────────────────
    df["pa_morning_star"] = (
        (o.shift(2) > c.shift(2)) & (body.shift(1) < avg_body * 0.3) &
        (c > o) & (c > (o.shift(2) + c.shift(2)) / 2)
    ).astype(int)
    df["pa_evening_star"] = (
        (c.shift(2) > o.shift(2)) & (body.shift(1) < avg_body * 0.3) &
        (c < o) & (c < (o.shift(2) + c.shift(2)) / 2)
    ).astype(int)

    # ── Continuous ratio features ─────────────────────────────────────
    df["pa_body_ratio"]       = (body / full_range.replace(0, np.nan)).fillna(0)
    df["pa_upper_wick_ratio"] = (upper_wick / full_range.replace(0, np.nan)).fillna(0)
    df["pa_lower_wick_ratio"] = (lower_wick / full_range.replace(0, np.nan)).fillna(0)
    df["pa_body_vs_avg"]      = (body / avg_body.replace(0, np.nan)).fillna(1)
    df["pa_range_vs_avg"]     = (full_range / avg_range.replace(0, np.nan)).fillna(1)
    df["pa_close_position"]   = ((c - l) / full_range.replace(0, np.nan)).fillna(0.5)
    df["pa_3_bull"] = ((c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2))).astype(int)
    df["pa_3_bear"] = ((c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2))).astype(int)

    return df


# ── ICT Strength Helpers (vectorised) ─────────────────────────────────────

def _ob_strength_series(c: pd.Series, o: pd.Series, h: pd.Series,
                         l: pd.Series, vol: pd.Series,
                         lookback: int = 10) -> tuple:
    """
    For each row i, score the strongest OB formed in the previous `lookback` bars.
    Components: relative volume (35%), displacement after OB (35%), freshness (30%).
    Returns two Series: bull_ob_strength, bear_ob_strength  (both 0–1).
    """
    n         = len(c)
    bull_s    = np.zeros(n)
    bear_s    = np.zeros(n)
    avg_vol   = vol.rolling(20).mean().values
    avg_body  = (c - o).abs().rolling(20).mean().values
    c_arr, o_arr, h_arr, l_arr, v_arr = (
        c.values, o.values, h.values, l.values, vol.values)

    for i in range(2, n):
        for j in range(max(1, i - lookback), i - 1):
            nj = j + 1
            if nj >= n:
                continue
            av  = avg_vol[j] if avg_vol[j] > 0 else 1.0
            ab  = avg_body[j] if avg_body[j] > 0 else 1.0
            fresh = 1.0 - (i - j) / lookback

            # Bullish OB: bearish candle → strong bullish break
            if c_arr[j] < o_arr[j] and c_arr[nj] > h_arr[j]:
                vol_sc  = min(v_arr[j] / av, 3.0) / 3.0
                bod_sc  = min(abs(c_arr[nj] - o_arr[nj]) / ab, 4.0) / 4.0
                s = 0.35 * vol_sc + 0.35 * bod_sc + 0.30 * max(fresh, 0)
                bull_s[i] = max(bull_s[i], min(s, 1.0))

            # Bearish OB: bullish candle → strong bearish break
            if c_arr[j] > o_arr[j] and c_arr[nj] < l_arr[j]:
                vol_sc  = min(v_arr[j] / av, 3.0) / 3.0
                bod_sc  = min(abs(c_arr[nj] - o_arr[nj]) / ab, 4.0) / 4.0
                s = 0.35 * vol_sc + 0.35 * bod_sc + 0.30 * max(fresh, 0)
                bear_s[i] = max(bear_s[i], min(s, 1.0))

    return pd.Series(bull_s, index=c.index), pd.Series(bear_s, index=c.index)


def _fvg_fill_prob_series(h: pd.Series, l: pd.Series,
                           atr_pct: pd.Series, in_kz: pd.Series) -> tuple:
    """
    For each bar, estimate fill probability of the most recent FVG.
    Base: 0.73 (kill-zone) / 0.48 (other) + recency bonus − size penalty.
    Returns: bull_fvg_fill_prob, bear_fvg_fill_prob  (both 0–1).
    """
    n         = len(h)
    bull_fp   = np.zeros(n)
    bear_fp   = np.zeros(n)
    h_arr     = h.values
    l_arr     = l.values
    atr_arr   = atr_pct.values
    kz_arr    = in_kz.values

    for i in range(2, n):
        ph = h_arr[i - 2]
        pl = l_arr[i - 2]
        nh = h_arr[i]
        nl = l_arr[i]
        atr_now = atr_arr[i] if atr_arr[i] > 0 else 0.01
        base    = 0.73 if kz_arr[i] else 0.48

        if ph < nl:   # bullish FVG
            gap_pct   = (nl - ph) / (ph + 1e-9)
            size_pen  = min(max(gap_pct / atr_now - 0.5, 0) * 0.10, 0.15)
            bull_fp[i] = min(base + 0.10 - size_pen, 1.0)

        if pl > nh:   # bearish FVG
            gap_pct   = (pl - nh) / (nh + 1e-9)
            size_pen  = min(max(gap_pct / atr_now - 0.5, 0) * 0.10, 0.15)
            bear_fp[i] = min(base + 0.10 - size_pen, 1.0)

    return pd.Series(bull_fp, index=h.index), pd.Series(bear_fp, index=h.index)


def _sweep_quality_series(h: pd.Series, l: pd.Series, c: pd.Series,
                           vol: pd.Series, lookback: int = 10) -> tuple:
    """
    For each bar i, score the sweep quality of a liquidity sweep that may
    have occurred on bar i-1.
    4 criteria × 0.25 each:
      1. Wick crossed swing level
      2. Close returned to other side
      3. Volume spike vs average
      4. Current bar confirms reversal

    Returns: ssl_quality, bsl_quality  (both 0–1).
    """
    n         = len(c)
    ssl_q     = np.zeros(n)
    bsl_q     = np.zeros(n)
    avg_vol   = vol.rolling(10).mean().values
    h_arr     = h.values
    l_arr     = l.values
    c_arr     = c.values
    v_arr     = vol.values

    for i in range(lookback + 1, n):
        rec_h  = h_arr[i - lookback: i - 1].max()
        rec_l  = l_arr[i - lookback: i - 1].min()
        ph     = h_arr[i - 1]
        pl     = l_arr[i - 1]
        pc     = c_arr[i - 1]
        cc     = c_arr[i]
        pv     = v_arr[i - 1]
        av     = avg_vol[i] if avg_vol[i] > 0 else pv

        # SSL sweep (price wicked below recent low then recovered)
        if pl < rec_l and pc > rec_l:
            q = 0.25  # wick-through always true here
            q += 0.25                         # close-back (condition above)
            if pv > av * 1.3: q += 0.25      # volume spike
            if cc > pc:       q += 0.25      # reversal candle
            ssl_q[i] = q

        # BSL sweep (price wicked above recent high then fell back)
        if ph > rec_h and pc < rec_h:
            q = 0.25
            q += 0.25
            if pv > av * 1.3: q += 0.25
            if cc < pc:       q += 0.25
            bsl_q[i] = q

    return pd.Series(ssl_q, index=c.index), pd.Series(bsl_q, index=c.index)


# ── ICT Numerical Features for ML ────────────────────────────────────────

def ict_ml_features(df: pd.DataFrame, lookback: int = 30) -> pd.DataFrame:
    """
    Convert ICT concepts into continuous numerical ML features.
    All strength/quality metrics are 0–1 floats.
    Binary flags kept only where on/off is genuinely the right representation.
    """
    c, h, l, o, vol = df["close"], df["high"], df["low"], df["open"], df["volume"]

    # ── Range position ─────────────────────────────────────────────────
    swing_high = h.rolling(lookback).max()
    swing_low  = l.rolling(lookback).min()
    full_range = (swing_high - swing_low).replace(0, np.nan)

    df["ict_dist_from_high"] = ((swing_high - c) / full_range).fillna(0.5)
    df["ict_dist_from_low"]  = ((c - swing_low)  / full_range).fillna(0.5)
    df["ict_range_position"] = df["ict_dist_from_low"]
    df["ict_in_discount"]    = (df["ict_range_position"] < 0.4).astype(int)
    df["ict_in_premium"]     = (df["ict_range_position"] > 0.6).astype(int)

    # ── OTE zones — binary + continuous depth ─────────────────────────
    fib_618  = swing_high - full_range * 0.618
    fib_79   = swing_high - full_range * 0.79
    zone_w_l = (fib_618 - fib_79).replace(0, np.nan)
    df["ict_ote_long"]       = ((c >= fib_79) & (c <= fib_618)).astype(int)
    df["ict_ote_long_depth"] = ((c - fib_79) / zone_w_l).clip(0, 1).fillna(0)

    fib_618s = swing_low + full_range * 0.618
    fib_79s  = swing_low + full_range * 0.79
    zone_w_s = (fib_79s - fib_618s).replace(0, np.nan)
    df["ict_ote_short"]       = ((c >= fib_618s) & (c <= fib_79s)).astype(int)
    df["ict_ote_short_depth"] = ((fib_79s - c) / zone_w_s).clip(0, 1).fillna(0)

    # ── Kill zone mask (needed for FVG fill prob) ──────────────────────
    if hasattr(df.index, "hour"):
        hour  = df.index.hour
        in_kz = pd.Series(
            ((hour >= 7)  & (hour < 9))  |
            ((hour >= 13) & (hour < 15)) |
            ((hour >= 19) & (hour < 20)),
            index=df.index
        ).astype(float)
    else:
        in_kz = pd.Series(0.0, index=df.index)

    # ── FVG — binary presence + continuous fill probability ───────────
    bull_fvg_bin = (h.shift(1) < l.shift(-1)).astype(float)
    bear_fvg_bin = (l.shift(1) > h.shift(-1)).astype(float)
    df["ict_bull_fvg_present"] = bull_fvg_bin.rolling(5).max().fillna(0).astype(int)
    df["ict_bear_fvg_present"] = bear_fvg_bin.rolling(5).max().fillna(0).astype(int)

    atr_pct_col = df["atr_pct"] if "atr_pct" in df.columns else pd.Series(0.01, index=df.index)
    bull_fp, bear_fp = _fvg_fill_prob_series(h, l, atr_pct_col, in_kz)
    df["ict_bull_fvg_fill_prob"] = bull_fp
    df["ict_bear_fvg_fill_prob"] = bear_fp

    # ── OB — binary + continuous strength ────────────────────────────
    bull_obs, bear_obs = _ob_strength_series(c, o, h, l, vol, lookback=10)
    df["ict_bull_ob_strength"] = bull_obs
    df["ict_bear_ob_strength"] = bear_obs
    df["ict_bull_ob_recent"]   = (bull_obs > 0.10).astype(int)
    df["ict_bear_ob_recent"]   = (bear_obs > 0.10).astype(int)

    # ── Sweep — binary + continuous quality ───────────────────────────
    ssl_q, bsl_q = _sweep_quality_series(h, l, c, vol, lookback=10)
    df["ict_swept_low_quality"]  = ssl_q
    df["ict_swept_high_quality"] = bsl_q
    df["ict_swept_low"]          = (ssl_q > 0.25).astype(int)
    df["ict_swept_high"]         = (bsl_q > 0.25).astype(int)

    # ── BOS / ChoCH proxy ─────────────────────────────────────────────
    df["ict_bos_up"]   = (c > h.shift(1).rolling(lookback).max().shift(1)).astype(int)
    df["ict_bos_down"] = (c < l.shift(1).rolling(lookback).min().shift(1)).astype(int)

    # ── Displacement — binary + continuous strength ───────────────────
    body      = (c - o).abs()
    avg_body  = body.rolling(20).mean()
    atr_proxy = (h - l).rolling(14).mean()

    disp_up_str = (
        (c > o).astype(float) *
        (body / avg_body.replace(0, np.nan)).clip(0, 4) / 4 *
        ((h - l) / atr_proxy.replace(0, np.nan)).clip(0, 4) / 4
    ).fillna(0)
    disp_dn_str = (
        (c < o).astype(float) *
        (body / avg_body.replace(0, np.nan)).clip(0, 4) / 4 *
        ((h - l) / atr_proxy.replace(0, np.nan)).clip(0, 4) / 4
    ).fillna(0)
    df["ict_displacement_up_str"]   = disp_up_str
    df["ict_displacement_down_str"] = disp_dn_str
    df["ict_displacement_up"]   = ((c > o) & (body > avg_body * 1.5) & ((h - l) > atr_proxy * 1.5)).astype(int)
    df["ict_displacement_down"] = ((c < o) & (body > avg_body * 1.5) & ((h - l) > atr_proxy * 1.5)).astype(int)

    # ── Sessions (genuinely binary) ────────────────────────────────────
    if hasattr(df.index, "hour"):
        hour = df.index.hour
        df["ict_london"]    = ((hour >= 7)  & (hour < 9)).astype(int)
        df["ict_ny_am"]     = ((hour >= 13) & (hour < 15)).astype(int)
        df["ict_ny_pm"]     = ((hour >= 19) & (hour < 20)).astype(int)
        df["ict_sb_win1"]   = ((hour >= 8)  & (hour < 9)).astype(int)
        df["ict_sb_win2"]   = ((hour >= 15) & (hour < 16)).astype(int)
        df["ict_sb_win3"]   = ((hour >= 19) & (hour < 20)).astype(int)
        df["ict_kill_zone"] = in_kz.astype(int)
    else:
        for col in ["ict_london", "ict_ny_am", "ict_ny_pm",
                    "ict_sb_win1", "ict_sb_win2", "ict_sb_win3", "ict_kill_zone"]:
            df[col] = 0

    # ── Weighted confluence (continuous, not a raw count) ──────────────
    # Each component weighted by its signal quality contribution
    long_confluence = (
        df["ict_in_discount"]            * 0.10 +
        df["ict_ote_long_depth"]         * 0.12 +   # depth inside zone
        df["ict_bull_fvg_fill_prob"]     * 0.15 +   # probabilistic
        df["ict_bull_ob_strength"]       * 0.18 +   # strength score
        df["ict_swept_low_quality"]      * 0.20 +   # sweep confirmation
        df["ict_bos_up"]                 * 0.12 +
        df["ict_displacement_up_str"]    * 0.13     # strength score
    )
    short_confluence = (
        df["ict_in_premium"]             * 0.10 +
        df["ict_ote_short_depth"]        * 0.12 +
        df["ict_bear_fvg_fill_prob"]     * 0.15 +
        df["ict_bear_ob_strength"]       * 0.18 +
        df["ict_swept_high_quality"]     * 0.20 +
        df["ict_bos_down"]               * 0.12 +
        df["ict_displacement_down_str"]  * 0.13
    )
    df["ict_long_confluence"]  = long_confluence.clip(0, 1)
    df["ict_short_confluence"] = short_confluence.clip(0, 1)

    return df


# ── Combined feature builder ──────────────────────────────────────────────

def add_all_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    df = candle_features(df)
    df = ict_ml_features(df)
    if "rs_trend" not in df.columns:
        try:
            from advanced_indicators import add_all_advanced_features
            df = add_all_advanced_features(df)
        except Exception as e:
            logger.warning(f"add_all_advanced_features fallback failed: {e}")
    return df


# ── Feature column list ───────────────────────────────────────────────────

PA_FEATURE_COLS = [
    # Candle patterns (binary — naturally on/off)
    "pa_bullish_pinbar", "pa_bearish_pinbar",
    "pa_bull_engulf", "pa_bear_engulf",
    "pa_inside_bar", "pa_doji",
    "pa_bull_marubozu", "pa_bear_marubozu",
    "pa_hammer", "pa_shooting_star",
    "pa_morning_star", "pa_evening_star",
    # Candle ratios (continuous)
    "pa_body_ratio", "pa_upper_wick_ratio", "pa_lower_wick_ratio",
    "pa_body_vs_avg", "pa_range_vs_avg", "pa_close_position",
    "pa_3_bull", "pa_3_bear",

    # ICT — range position (continuous)
    "ict_dist_from_high", "ict_dist_from_low", "ict_range_position",
    "ict_in_discount", "ict_in_premium",

    # ICT — OTE (binary + continuous depth)
    "ict_ote_long", "ict_ote_short",
    "ict_ote_long_depth", "ict_ote_short_depth",

    # ICT — FVG (binary presence + continuous fill probability)
    "ict_bull_fvg_present", "ict_bear_fvg_present",
    "ict_bull_fvg_fill_prob", "ict_bear_fvg_fill_prob",

    # ICT — OB (binary + continuous strength)
    "ict_bull_ob_recent", "ict_bear_ob_recent",
    "ict_bull_ob_strength", "ict_bear_ob_strength",

    # ICT — sweep (binary + continuous quality)
    "ict_swept_high", "ict_swept_low",
    "ict_swept_high_quality", "ict_swept_low_quality",

    # ICT — BOS
    "ict_bos_up", "ict_bos_down",

    # ICT — displacement (binary + continuous strength)
    "ict_displacement_up", "ict_displacement_down",
    "ict_displacement_up_str", "ict_displacement_down_str",

    # Sessions (binary)
    "ict_london", "ict_ny_am", "ict_ny_pm",
    "ict_sb_win1", "ict_sb_win2", "ict_sb_win3", "ict_kill_zone",

    # Weighted confluence (continuous)
    "ict_long_confluence", "ict_short_confluence",
]
