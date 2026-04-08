"""
advanced_indicators.py — Advanced Market Analysis Engine
══════════════════════════════════════════════════════════
Converts four advanced analytical methods from Pine Script to Python.
All outputs are numerical ML features — no visual/drawing code.

Modules:
  1. Rolling Segment         — ATR-propelled trend line with fast/slow modes
  2. Volume Surprise         — Expected vs actual volume by time-of-day pattern
  3. K-Means Volume Clusters — Institutional price/volume clustering + POC finder
  4. Anchored Market Structure (AMS) — ST / IT / LT  BOS & CHoCH detection
"""

import numpy as np
import pandas as pd
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# 1. ROLLING SEGMENT
# ══════════════════════════════════════════════════════════════════════════

def rolling_segment(
    df: pd.DataFrame,
    fast_length: int      = 5,
    slow_length: int      = 10,
    atr_length: int       = 200,
    fast_threshold: float = 1.0,
    reverse_threshold: float = 2.0,
) -> pd.DataFrame:
    """
    An ATR-propelled rolling segment that tracks trend direction.

    Concept:
      - A segment line advances by atr/length each bar in the trend direction.
      - FAST mode: price moved > fast_threshold × ATR from segment → steeper slope.
      - Reversal: price moves > reverse_threshold × ATR against trend → flip.

    Features added:
        rs_trend            : +1 (bull) or -1 (bear)
        rs_bull_reversal    : 1 on the bar a bull reversal fires
        rs_bear_reversal    : 1 on the bar a bear reversal fires
        rs_is_fast_mode     : 1 when fast-slope mode is active
        rs_dist_normalized  : (close − segment) / ATR, clipped ±3
        rs_price_vs_seg     : 1 if close > segment, else 0
    """
    df      = df.copy()
    n       = len(df)
    close   = df["close"].values
    atr_col = df["atr"].values if "atr" in df.columns else _atr_series(df, atr_length)

    roll_seg      = np.full(n, np.nan)
    trend_arr     = np.zeros(n)
    bull_rev_arr  = np.zeros(n)
    bear_rev_arr  = np.zeros(n)
    fast_arr      = np.zeros(n)
    dist_norm_arr = np.zeros(n)

    roll_seg[0]  = close[0]
    cur_trend    = 1
    active_slope = 0.0
    cur_fast     = False

    for i in range(1, n):
        atr_i = atr_col[i]
        if np.isnan(atr_i) or atr_i == 0:
            roll_seg[i]  = close[i]
            trend_arr[i] = float(cur_trend)
            continue

        dist   = close[i] - roll_seg[i - 1]
        b_rev  = (cur_trend == -1) and (dist  >  reverse_threshold * atr_i)
        br_rev = (cur_trend ==  1) and (-dist >  reverse_threshold * atr_i)

        if b_rev:
            cur_trend        = 1
            bull_rev_arr[i]  = 1.0
        elif br_rev:
            cur_trend        = -1
            bear_rev_arr[i]  = 1.0

        new_fast      = abs(dist) > fast_threshold * atr_i
        speed_changed = new_fast != cur_fast

        if b_rev or br_rev or speed_changed or active_slope == 0.0:
            cur_fast     = new_fast
            active_slope = atr_i / fast_length if cur_fast else atr_i / slow_length

        roll_seg[i]      = roll_seg[i - 1] + cur_trend * active_slope
        trend_arr[i]     = float(cur_trend)
        fast_arr[i]      = float(cur_fast)
        dist_norm_arr[i] = float(np.clip(dist / atr_i, -3.0, 3.0))

    seg_series             = pd.Series(roll_seg, index=df.index)
    df["rs_trend"]         = trend_arr
    df["rs_bull_reversal"] = bull_rev_arr
    df["rs_bear_reversal"] = bear_rev_arr
    df["rs_is_fast_mode"]  = fast_arr
    df["rs_dist_normalized"] = dist_norm_arr
    df["rs_price_vs_seg"]  = (df["close"] > seg_series).astype(float)
    return df


# ══════════════════════════════════════════════════════════════════════════
# 2. VOLUME SURPRISE
# ══════════════════════════════════════════════════════════════════════════

def volume_surprise(
    df: pd.DataFrame,
    length: int            = 50,
    smooth: int            = 1,
    consider_minutes: bool = True,
    consider_hours: bool   = True,
) -> pd.DataFrame:
    """
    Compares current volume to historically expected volume at the same
    time-of-day, building a per-symbol volume seasonality model.

    Concept:
      Each candle is matched by its time key (HH:MM). The expected volume
      is the rolling mean of the last `length` candles at that same time.
      A surprise_ratio > 1 means more activity than usual — can signal
      institutional participation.

    Features added:
        vs_surprise_ratio    : vol / expected  (clipped 0–5)
        vs_is_above_expected : 1 if vol > expected
        vs_diff_normalized   : (vol − expected) / expected  (clipped ±3)
        vs_high_vol_event    : 1 if surprise_ratio > 1.5
    """
    df  = df.copy()
    vol = df["volume"].rolling(max(smooth, 1)).mean().fillna(df["volume"])

    # Build time key from DatetimeIndex
    if hasattr(df.index, "hour"):
        if consider_hours and consider_minutes:
            time_keys = df.index.strftime("%H:%M")
        elif consider_hours:
            time_keys = df.index.strftime("%H")
        elif consider_minutes:
            time_keys = df.index.strftime("%M")
        else:
            time_keys = pd.Index(["00"] * len(df))
    else:
        time_keys = pd.Index(["00"] * len(df))

    # Rolling expected volume per time key (mean of last `length` occurrences)
    expected = np.full(len(df), np.nan)
    history  = defaultdict(list)

    for i in range(len(df)):
        key  = time_keys[i]
        hist = history[key]
        if len(hist) >= 1:
            expected[i] = float(np.mean(hist[-length:]))
        else:
            expected[i] = float(vol.iloc[i])
        hist.append(float(vol.iloc[i]))

    exp_s = pd.Series(expected, index=df.index).replace(0, np.nan)
    ratio = (vol / exp_s).fillna(1.0).clip(0, 5)
    diff  = ((vol - exp_s) / exp_s).fillna(0.0).clip(-3, 3)

    df["vs_surprise_ratio"]    = ratio
    df["vs_is_above_expected"] = (vol > exp_s).astype(float)
    df["vs_diff_normalized"]   = diff
    df["vs_high_vol_event"]    = (ratio > 1.5).astype(float)
    return df


# ══════════════════════════════════════════════════════════════════════════
# 3. K-MEANS VOLUME CLUSTERS
# ══════════════════════════════════════════════════════════════════════════

def kmeans_clusters(
    df: pd.DataFrame,
    lookback: int         = 200,
    n_clusters: int       = 5,
    n_iters: int          = 50,
    rows_per_cluster: int = 20,
) -> pd.DataFrame:
    """
    Groups the last `lookback` bars into K price clusters weighted by volume,
    then computes a fine-grained volume profile inside each cluster to find
    the Point of Control (POC) — the price level with highest traded volume.

    Concept:
      Institutions leave their footprint in volume at key price levels.
      Price tends to gravitate toward high-volume nodes (POC) and respect
      cluster boundaries as support/resistance.

    Features added:
        km_cluster_id          : cluster index (0 = lowest price cluster)
        km_poc_distance_pct    : abs % distance from close to nearest cluster POC
        km_is_at_poc           : 1 if within 0.3% of POC
        km_cluster_vol_rank    : volume rank of current cluster (0=weakest, 1=strongest)
        km_in_high_vol_cluster : 1 if current cluster has the highest total volume
        km_poc_above           : 1 if nearest POC is above price
        km_poc_below           : 1 if nearest POC is below price
        km_cluster_confluence  : fraction of all POCs within 0.5% of price
    """
    df = df.copy()
    n  = len(df)

    # Zero-fill defaults
    for col in ["km_cluster_id", "km_poc_distance_pct", "km_is_at_poc",
                "km_cluster_vol_rank", "km_in_high_vol_cluster",
                "km_poc_above", "km_poc_below", "km_cluster_confluence"]:
        df[col] = 0.0

    actual_lb = min(lookback, n)
    if actual_lb < n_clusters * 3:
        return df

    start   = n - actual_lb
    hl2     = (df["high"].values[start:] + df["low"].values[start:]) / 2
    volumes = df["volume"].values[start:]
    highs   = df["high"].values[start:]
    lows    = df["low"].values[start:]
    closes  = df["close"].values[start:]

    min_p, max_p = hl2.min(), hl2.max()
    if max_p == min_p:
        return df

    # ── Volume-weighted K-Means ───────────────────────────────────────────
    centroids = np.linspace(min_p, max_p, n_clusters + 2)[1:-1].copy()

    for _ in range(n_iters):
        dists       = np.abs(hl2[:, None] - centroids[None, :])
        assignments = dists.argmin(axis=1)
        new_c       = np.zeros(n_clusters)
        for k in range(n_clusters):
            mask = assignments == k
            if mask.any():
                w = volumes[mask]
                new_c[k] = np.dot(hl2[mask], w) / w.sum() if w.sum() > 0 else centroids[k]
            else:
                new_c[k] = centroids[k]
        if np.allclose(centroids, new_c, rtol=1e-4):
            break
        centroids = new_c

    # Sort clusters low → high so cluster 0 = lowest price zone
    order       = np.argsort(centroids)
    centroids   = centroids[order]
    inv_order   = np.argsort(order)
    assignments = inv_order[assignments]

    # ── Fine-grained POC per cluster (bin sweep) ──────────────────────────
    cluster_vols = np.zeros(n_clusters)
    poc_prices   = centroids.copy()

    for k in range(n_clusters):
        mask = assignments == k
        if not mask.any():
            continue
        cluster_vols[k] = volumes[mask].sum()

        c_min = lows[mask].min()
        c_max = highs[mask].max()
        if c_max <= c_min:
            continue

        bin_size = (c_max - c_min) / rows_per_cluster
        bin_vols = np.zeros(rows_per_cluster)

        for j in np.where(mask)[0]:
            wick = max(highs[j] - lows[j], 1e-10)
            for b in range(rows_per_cluster):
                b_lo  = c_min + b * bin_size
                b_hi  = b_lo + bin_size
                ov_lo = max(lows[j], b_lo)
                ov_hi = min(highs[j], b_hi)
                if ov_hi > ov_lo:
                    bin_vols[b] += volumes[j] * (ov_hi - ov_lo) / wick

        poc_bin       = int(bin_vols.argmax())
        poc_prices[k] = c_min + (poc_bin + 0.5) * bin_size

    vol_ranks       = cluster_vols.argsort().argsort().astype(float)
    max_vol_cluster = int(cluster_vols.argmax())
    norm_ranks      = vol_ranks / max(n_clusters - 1, 1)

    # ── Assign features to all bars in lookback window ────────────────────
    km_cid   = df["km_cluster_id"].values.copy()
    km_pdpct = df["km_poc_distance_pct"].values.copy()
    km_atpoc = df["km_is_at_poc"].values.copy()
    km_vrank = df["km_cluster_vol_rank"].values.copy()
    km_highv = df["km_in_high_vol_cluster"].values.copy()
    km_above = df["km_poc_above"].values.copy()
    km_below = df["km_poc_below"].values.copy()
    km_conf  = df["km_cluster_confluence"].values.copy()

    for i in range(actual_lb):
        curr    = closes[i]
        cluster = int(np.abs(curr - centroids).argmin())
        poc     = poc_prices[cluster]
        dist_pct = abs(curr - poc) / poc * 100 if poc > 0 else 0.0
        confluence = sum(
            1 for p in poc_prices if p > 0 and abs(curr - p) / curr < 0.005
        )

        idx = start + i
        km_cid[idx]   = float(cluster)
        km_pdpct[idx] = dist_pct
        km_atpoc[idx] = float(dist_pct < 0.3)
        km_vrank[idx] = norm_ranks[cluster]
        km_highv[idx] = float(cluster == max_vol_cluster)
        km_above[idx] = float(poc > curr)
        km_below[idx] = float(poc < curr)
        km_conf[idx]  = float(confluence / n_clusters)

    df["km_cluster_id"]          = km_cid
    df["km_poc_distance_pct"]    = km_pdpct
    df["km_is_at_poc"]           = km_atpoc
    df["km_cluster_vol_rank"]    = km_vrank
    df["km_in_high_vol_cluster"] = km_highv
    df["km_poc_above"]           = km_above
    df["km_poc_below"]           = km_below
    df["km_cluster_confluence"]  = km_conf
    return df


# ══════════════════════════════════════════════════════════════════════════
# 4. ANCHORED MARKET STRUCTURE  (ST / IT / LT)
# ══════════════════════════════════════════════════════════════════════════

def anchored_market_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects ICT market structures at three timeframe degrees:
      Short Term  (ST) : 2-bar swing lookback
      Intermediate (IT): 5-bar swing lookback
      Long Term   (LT) : 10-bar swing lookback

    For each level tracks:
      BOS  (Break of Structure)   — trend-confirming break
      CHoCH (Change of Character) — counter-trend reversal break
      Sweep — wick beyond swing high/low then close back inside

    Composite structure score weights LT most heavily:
      score = LT × 0.5 + IT × 0.3 + ST × 0.2  (range: −1 to +1)

    Features added:
        ams_st_bos_bull / bear, ams_st_choch_bull / bear
        ams_it_bos_bull / bear, ams_it_choch_bull / bear
        ams_lt_bos_bull / bear, ams_lt_choch_bull / bear
        ams_st_structure, ams_it_structure, ams_lt_structure  (−1 / 0 / +1)
        ams_sweep_high, ams_sweep_low
        ams_structure_score  (weighted composite, −1 to +1)
    """
    df    = df.copy()
    n     = len(df)
    high  = df["high"].values
    low   = df["low"].values
    close = df["close"].values

    # ── Swing detection helper ────────────────────────────────────────────
    def find_swings(arr: np.ndarray, is_high: bool, lb: int) -> np.ndarray:
        out = np.full(n, np.nan)
        for i in range(lb, n - lb):
            window = arr[i - lb: i + lb + 1]
            if is_high:
                if arr[i] == window.max():
                    out[i] = arr[i]
            else:
                if arr[i] == window.min():
                    out[i] = arr[i]
        return out

    # ── Per-level BOS / CHoCH detection ──────────────────────────────────
    def detect_structures(sh_arr: np.ndarray, sl_arr: np.ndarray):
        bos_bull  = np.zeros(n)
        bos_bear  = np.zeros(n)
        choch_bull = np.zeros(n)
        choch_bear = np.zeros(n)
        structure  = np.zeros(n)  # running: +1=bull, -1=bear, 0=neutral

        last_sh = np.nan
        last_sl = np.nan
        ms      = 0

        for i in range(1, n):
            # Update pivots when new swing forms
            if not np.isnan(sh_arr[i]):
                last_sh = sh_arr[i]
            if not np.isnan(sl_arr[i]):
                last_sl = sl_arr[i]

            # Bullish break: close crossed above last swing high
            if not np.isnan(last_sh):
                if close[i - 1] <= last_sh < close[i]:
                    if ms == -1:
                        choch_bull[i] = 1.0   # was bearish → reversal
                    else:
                        bos_bull[i]   = 1.0   # continuation
                    ms = 1

            # Bearish break: close crossed below last swing low
            if not np.isnan(last_sl):
                if close[i - 1] >= last_sl > close[i]:
                    if ms == 1:
                        choch_bear[i] = 1.0   # was bullish → reversal
                    else:
                        bos_bear[i]   = 1.0   # continuation
                    ms = -1

            structure[i] = float(ms)

        return bos_bull, bos_bear, choch_bull, choch_bear, structure

    # Short Term (tight swings)
    st_sh = find_swings(high, True, 2);  st_sl = find_swings(low, False, 2)
    st_bb, st_br, st_cb, st_cr, st_str = detect_structures(st_sh, st_sl)

    # Intermediate Term
    it_sh = find_swings(high, True, 5);  it_sl = find_swings(low, False, 5)
    it_bb, it_br, it_cb, it_cr, it_str = detect_structures(it_sh, it_sl)

    # Long Term (major swings)
    lt_sh = find_swings(high, True, 10); lt_sl = find_swings(low, False, 10)
    lt_bb, lt_br, lt_cb, lt_cr, lt_str = detect_structures(lt_sh, lt_sl)

    # ── Sweep detection (wick beyond recent swing, close back inside) ─────
    sweep_high = np.zeros(n)
    sweep_low  = np.zeros(n)
    lb_sw = 20
    for i in range(lb_sw, n):
        rec_h = high[i - lb_sw: i].max()
        rec_l = low[i  - lb_sw: i].min()
        if high[i] > rec_h and close[i] < rec_h:
            sweep_high[i] = 1.0
        if low[i]  < rec_l and close[i] > rec_l:
            sweep_low[i]  = 1.0

    # Composite score: LT carries most weight
    score = lt_str * 0.5 + it_str * 0.3 + st_str * 0.2

    df["ams_st_bos_bull"]    = st_bb;  df["ams_st_bos_bear"]    = st_br
    df["ams_st_choch_bull"]  = st_cb;  df["ams_st_choch_bear"]  = st_cr
    df["ams_it_bos_bull"]    = it_bb;  df["ams_it_bos_bear"]    = it_br
    df["ams_it_choch_bull"]  = it_cb;  df["ams_it_choch_bear"]  = it_cr
    df["ams_lt_bos_bull"]    = lt_bb;  df["ams_lt_bos_bear"]    = lt_br
    df["ams_lt_choch_bull"]  = lt_cb;  df["ams_lt_choch_bear"]  = lt_cr
    df["ams_st_structure"]   = st_str
    df["ams_it_structure"]   = it_str
    df["ams_lt_structure"]   = lt_str
    df["ams_sweep_high"]     = sweep_high
    df["ams_sweep_low"]      = sweep_low
    df["ams_structure_score"] = score
    return df


# ══════════════════════════════════════════════════════════════════════════
# 5. ADVANCED ENTRY SCORE  (for signal decision in main.py)
# ══════════════════════════════════════════════════════════════════════════

def compute_advanced_score(df: pd.DataFrame) -> dict:
    """
    Reads the latest bar's advanced features and returns a directional
    score (0–100) for LONG and SHORT, plus human-readable reasons.
    Used alongside the ICT score in _decide_entry().
    """
    row = df.iloc[-1]

    def get(col, default=0.0):
        return float(row[col]) if col in df.columns else default

    long_score  = 0.0
    short_score = 0.0
    rl = []
    rs = []

    # ── Rolling Segment ───────────────────────────────────────────────────
    rs_trend = get("rs_trend")
    if rs_trend == 1.0:
        long_score += 15.0;  rl.append("✅ Rolling Segment: bullish trend active")
    elif rs_trend == -1.0:
        short_score += 15.0; rs.append("✅ Rolling Segment: bearish trend active")

    if get("rs_bull_reversal"):
        long_score  += 18.0; rl.append("⚡ Rolling Segment: bull reversal fired this bar")
    if get("rs_bear_reversal"):
        short_score += 18.0; rs.append("⚡ Rolling Segment: bear reversal fired this bar")

    if get("rs_price_vs_seg") == 1.0:
        long_score  += 5.0;  rl.append("↑ Price above rolling segment")
    else:
        short_score += 5.0;  rs.append("↓ Price below rolling segment")

    # ── Volume Surprise ───────────────────────────────────────────────────
    vs_ratio = get("vs_surprise_ratio", 1.0)
    if get("vs_high_vol_event"):
        # High volume confirms both sides — weight by trend direction
        long_score  += 8.0;  rl.append(f"📊 Volume {vs_ratio:.1f}× expected (high activity)")
        short_score += 8.0;  rs.append(f"📊 Volume {vs_ratio:.1f}× expected (high activity)")

    # Volume direction alignment
    if get("vs_is_above_expected") and rs_trend == 1.0:
        long_score  += 5.0;  rl.append("📊 Above-average volume confirms uptrend")
    if (not get("vs_is_above_expected")) and rs_trend == -1.0:
        short_score += 5.0;  rs.append("📊 Below-average volume confirms downtrend selling")

    # ── K-Means Clusters ──────────────────────────────────────────────────
    poc_pct = get("km_poc_distance_pct")

    if get("km_is_at_poc"):
        long_score  += 10.0; rl.append(f"🎯 Price at cluster POC ({poc_pct:.2f}% away)")
        short_score += 10.0; rs.append(f"🎯 Price at cluster POC ({poc_pct:.2f}% away)")

    if get("km_in_high_vol_cluster"):
        long_score  += 8.0;  rl.append("🔵 Price in highest-volume cluster (institutional zone)")
        short_score += 8.0;  rs.append("🔵 Price in highest-volume cluster (institutional zone)")

    confluence = get("km_cluster_confluence")
    if confluence > 0.4:
        long_score  += 7.0;  rl.append(f"🔵 Multiple POC confluence ({confluence:.0%})")
        short_score += 7.0;  rs.append(f"🔵 Multiple POC confluence ({confluence:.0%})")

    if get("km_poc_above"):
        long_score  += 5.0;  rl.append("↑ Cluster POC above price — bullish target")
    if get("km_poc_below"):
        short_score += 5.0;  rs.append("↓ Cluster POC below price — bearish target")

    # ── Anchored Market Structure ─────────────────────────────────────────
    # Long Term (highest weight — major trend)
    if get("ams_lt_choch_bull"):
        long_score  += 22.0; rl.append("✅ AMS LT-CHoCH Bullish — major trend reversal up")
    if get("ams_lt_choch_bear"):
        short_score += 22.0; rs.append("✅ AMS LT-CHoCH Bearish — major trend reversal down")
    if get("ams_lt_bos_bull"):
        long_score  += 18.0; rl.append("✅ AMS LT-BOS Bullish — long-term uptrend continues")
    if get("ams_lt_bos_bear"):
        short_score += 18.0; rs.append("✅ AMS LT-BOS Bearish — long-term downtrend continues")

    # Intermediate Term
    if get("ams_it_choch_bull"):
        long_score  += 15.0; rl.append("✅ AMS IT-CHoCH Bullish — intermediate reversal")
    if get("ams_it_choch_bear"):
        short_score += 15.0; rs.append("✅ AMS IT-CHoCH Bearish — intermediate reversal")
    if get("ams_it_bos_bull"):
        long_score  += 12.0; rl.append("✅ AMS IT-BOS Bullish — intermediate uptrend")
    if get("ams_it_bos_bear"):
        short_score += 12.0; rs.append("✅ AMS IT-BOS Bearish — intermediate downtrend")

    # Short Term
    if get("ams_st_bos_bull") or get("ams_st_choch_bull"):
        long_score  += 7.0;  rl.append("✅ AMS ST Bullish structure")
    if get("ams_st_bos_bear") or get("ams_st_choch_bear"):
        short_score += 7.0;  rs.append("✅ AMS ST Bearish structure")

    # Sweeps (strongest reversal signal)
    if get("ams_sweep_low"):
        long_score  += 14.0; rl.append("⚡ AMS: Swing low swept → bull reversal expected")
    if get("ams_sweep_high"):
        short_score += 14.0; rs.append("⚡ AMS: Swing high swept → bear reversal expected")

    # All-timeframe alignment bonus
    ams_score = get("ams_structure_score")
    if ams_score > 0.5:
        long_score  += 5.0;  rl.append(f"📈 AMS all TFs bullish (score {ams_score:+.2f})")
    elif ams_score < -0.5:
        short_score += 5.0;  rs.append(f"📉 AMS all TFs bearish (score {ams_score:+.2f})")

    return {
        "long_score":   min(long_score,  100.0),
        "short_score":  min(short_score, 100.0),
        "reasons_long":  rl,
        "reasons_short": rs,
    }


# ══════════════════════════════════════════════════════════════════════════
# 6. COMBINED BUILDER
# ══════════════════════════════════════════════════════════════════════════

def add_all_advanced_features(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Run all four modules and attach their features to df.
    config dict maps parameter names to values (from ADV_CONFIG in config.py).
    Failures are caught and logged — bot continues with zero-filled columns.
    """
    cfg = config or {}

    modules = [
        (rolling_segment, "Rolling Segment", dict(
            fast_length       = cfg.get("RS_FAST_LENGTH",       5),
            slow_length       = cfg.get("RS_SLOW_LENGTH",       10),
            atr_length        = cfg.get("RS_ATR_LENGTH",        200),
            fast_threshold    = cfg.get("RS_FAST_THRESHOLD",    1.0),
            reverse_threshold = cfg.get("RS_REVERSE_THRESHOLD", 2.0),
        )),
        (volume_surprise, "Volume Surprise", dict(
            length           = cfg.get("VS_LENGTH",           50),
            smooth           = cfg.get("VS_SMOOTH",           1),
            consider_minutes = cfg.get("VS_CONSIDER_MINUTES", True),
            consider_hours   = cfg.get("VS_CONSIDER_HOURS",   True),
        )),
        (kmeans_clusters, "K-Means Clusters", dict(
            lookback         = cfg.get("KM_LOOKBACK",         200),
            n_clusters       = cfg.get("KM_N_CLUSTERS",       5),
            n_iters          = cfg.get("KM_ITERATIONS",       50),
            rows_per_cluster = cfg.get("KM_ROWS_PER_CLUSTER", 20),
        )),
        (anchored_market_structure, "AMS", {}),
    ]

    for fn, name, kwargs in modules:
        try:
            df = fn(df, **kwargs)
        except Exception as e:
            logger.warning(f"[AdvIndicators] {name} failed: {e}")

    return df


# ══════════════════════════════════════════════════════════════════════════
# 7. FEATURE COLUMN LIST  (for ML engine)
# ══════════════════════════════════════════════════════════════════════════

ADVANCED_FEATURE_COLS = [
    # Rolling Segment (6)
    "rs_trend", "rs_bull_reversal", "rs_bear_reversal",
    "rs_is_fast_mode", "rs_dist_normalized", "rs_price_vs_seg",
    # Volume Surprise (4)
    "vs_surprise_ratio", "vs_is_above_expected",
    "vs_diff_normalized", "vs_high_vol_event",
    # K-Means Clusters (8)
    "km_cluster_id", "km_poc_distance_pct", "km_is_at_poc",
    "km_cluster_vol_rank", "km_in_high_vol_cluster",
    "km_poc_above", "km_poc_below", "km_cluster_confluence",
    # Anchored Market Structure (18)
    "ams_st_bos_bull",  "ams_st_bos_bear",
    "ams_st_choch_bull","ams_st_choch_bear",
    "ams_it_bos_bull",  "ams_it_bos_bear",
    "ams_it_choch_bull","ams_it_choch_bear",
    "ams_lt_bos_bull",  "ams_lt_bos_bear",
    "ams_lt_choch_bull","ams_lt_choch_bear",
    "ams_st_structure", "ams_it_structure", "ams_lt_structure",
    "ams_sweep_high", "ams_sweep_low", "ams_structure_score",
]


# ══════════════════════════════════════════════════════════════════════════
# Helper — ATR fallback if not in df
# ══════════════════════════════════════════════════════════════════════════

def _atr_series(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high  = df["high"].values
    low   = df["low"].values
    close = df["close"].values
    n     = len(close)
    tr    = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i]  - close[i - 1]))
    atr = np.full(n, np.nan)
    if n > period:
        atr[period] = tr[1: period + 1].mean()
        alpha = 1.0 / period
        for i in range(period + 1, n):
            atr[i] = atr[i - 1] * (1 - alpha) + tr[i] * alpha
    return atr
