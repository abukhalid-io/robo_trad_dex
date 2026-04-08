"""
indicators.py — Technical Analysis Engine
Computes all indicators used for signal generation and ML features.
Added: ADX + regime detection (trending / ranging / high-volatility).
"""

import numpy as np
import pandas as pd
from config import (
    EMA_FAST, EMA_SLOW, EMA_TREND,
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, ATR_PERIOD, VOLUME_MA_PERIOD, FEATURE_WINDOW,
    ADX_PERIOD, REGIME_ADX_TRENDING, REGIME_ADX_RANGING, REGIME_ATR_HIGH_MULT,
)


# ── Helpers ────────────────────────────────────────────────────────────────

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


# ── Individual Indicators ──────────────────────────────────────────────────

def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series):
    fast   = _ema(close, MACD_FAST)
    slow   = _ema(close, MACD_SLOW)
    line   = fast - slow
    signal = _ema(line, MACD_SIGNAL)
    hist   = line - signal
    return line, signal, hist


def bollinger_bands(close: pd.Series, period: int = BB_PERIOD, std: float = BB_STD):
    mid   = _sma(close, period)
    sigma = close.rolling(period).std()
    upper = mid + std * sigma
    lower = mid - std * sigma
    width = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return upper, mid, lower, width, pct_b


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = ATR_PERIOD) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()


def volume_features(volume: pd.Series, close: pd.Series):
    vol_ma    = _sma(volume, VOLUME_MA_PERIOD)
    vol_ratio = volume / vol_ma.replace(0, np.nan)
    obv       = (np.sign(close.diff()) * volume).cumsum()
    return vol_ma, vol_ratio, obv


def stochastic(high, low, close, k_period=14, d_period=3):
    lowest  = low.rolling(k_period).min()
    highest = high.rolling(k_period).max()
    k = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    d = _sma(k, d_period)
    return k, d


def williams_r(high, low, close, period=14):
    highest = high.rolling(period).max()
    lowest  = low.rolling(period).min()
    return -100 * (highest - close) / (highest - lowest).replace(0, np.nan)


# ── ADX (Average Directional Index) ───────────────────────────────────────

def adx(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = ADX_PERIOD) -> tuple:
    """
    Wilder's ADX.
    Returns (adx_series, plus_di, minus_di).
    ADX > 25 → trending, ADX < 20 → ranging.
    """
    prev_high  = high.shift(1)
    prev_low   = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs()
    ], axis=1).max(axis=1)

    plus_dm  = high - prev_high
    minus_dm = prev_low - low

    plus_dm  = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    atr_s    = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di  = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr_s.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr_s.replace(0, np.nan))

    dx_num   = (plus_di - minus_di).abs()
    dx_den   = (plus_di + minus_di).replace(0, np.nan)
    dx       = 100 * (dx_num / dx_den)
    adx_s    = dx.ewm(alpha=1/period, adjust=False).mean()

    return adx_s, plus_di, minus_di


# ── Regime Detection ──────────────────────────────────────────────────────

REGIME_TRENDING    = "TRENDING"
REGIME_RANGING     = "RANGING"
REGIME_HIGH_VOL    = "HIGH_VOLATILITY"
REGIME_UNKNOWN     = "UNKNOWN"


def detect_regime(df: pd.DataFrame) -> dict:
    """
    Classify the current market regime on the latest bar.

    Returns dict:
        regime      : "TRENDING" | "RANGING" | "HIGH_VOLATILITY" | "UNKNOWN"
        adx_value   : float  — current ADX reading
        is_trending : bool
        is_ranging  : bool
        is_high_vol : bool
        atr_ratio   : float  — current ATR / 20-bar avg ATR
        direction   : "BULL" | "BEAR" | "NEUTRAL"  — trend direction (trending only)
    """
    if "adx" not in df.columns or "atr" not in df.columns:
        return {
            "regime": REGIME_UNKNOWN, "adx_value": 0.0,
            "is_trending": False, "is_ranging": False,
            "is_high_vol": False, "atr_ratio": 1.0,
            "direction": "NEUTRAL",
        }

    last = df.iloc[-1]
    adx_val  = float(last.get("adx", 0))
    plus_di  = float(last.get("plus_di", 0))
    minus_di = float(last.get("minus_di", 0))
    atr_now  = float(last.get("atr", 0))

    # ATR ratio vs recent average
    atr_avg  = float(df["atr"].iloc[-20:].mean()) if len(df) >= 20 else atr_now
    atr_ratio = atr_now / atr_avg if atr_avg > 0 else 1.0

    is_high_vol = atr_ratio >= REGIME_ATR_HIGH_MULT
    is_trending = adx_val >= REGIME_ADX_TRENDING and not is_high_vol
    is_ranging  = adx_val < REGIME_ADX_RANGING and not is_high_vol

    if is_high_vol:
        regime = REGIME_HIGH_VOL
    elif is_trending:
        regime = REGIME_TRENDING
    elif is_ranging:
        regime = REGIME_RANGING
    else:
        regime = REGIME_UNKNOWN

    # Directional bias from DI lines
    if plus_di > minus_di:
        direction = "BULL"
    elif minus_di > plus_di:
        direction = "BEAR"
    else:
        direction = "NEUTRAL"

    return {
        "regime":      regime,
        "adx_value":   adx_val,
        "is_trending": is_trending,
        "is_ranging":  is_ranging,
        "is_high_vol": is_high_vol,
        "atr_ratio":   atr_ratio,
        "direction":   direction,
    }


# ── Main Feature Engineering ───────────────────────────────────────────────

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes OHLCV DataFrame and returns a DataFrame enriched with all
    technical features used by both the signal logic and the ML models.
    Includes ADX and regime columns.
    """
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    # ── EMAs ──────────────────────────────────────────────────────────────
    df["ema_fast"]  = _ema(c, EMA_FAST)
    df["ema_slow"]  = _ema(c, EMA_SLOW)
    df["ema_trend"] = _ema(c, EMA_TREND)
    df["ema_cross"] = (df["ema_fast"] > df["ema_slow"]).astype(int)
    df["ema_diff"]  = (df["ema_fast"] - df["ema_slow"]) / df["ema_slow"]

    # ── RSI ───────────────────────────────────────────────────────────────
    df["rsi"]      = rsi(c)
    df["rsi_prev"] = df["rsi"].shift(1)

    # ── MACD ─────────────────────────────────────────────────────────────
    df["macd_line"], df["macd_signal"], df["macd_hist"] = macd(c)
    df["macd_cross"] = ((df["macd_line"] > df["macd_signal"]) &
                        (df["macd_line"].shift(1) <= df["macd_signal"].shift(1))).astype(int)

    # ── Bollinger Bands ───────────────────────────────────────────────────
    df["bb_upper"], df["bb_mid"], df["bb_lower"], df["bb_width"], df["bb_pct"] = bollinger_bands(c)

    # ── ATR ───────────────────────────────────────────────────────────────
    df["atr"]     = atr(h, l, c)
    df["atr_pct"] = df["atr"] / c

    # ── ADX + DI ──────────────────────────────────────────────────────────
    df["adx"], df["plus_di"], df["minus_di"] = adx(h, l, c)

    # ── Volume ────────────────────────────────────────────────────────────
    df["vol_ma"], df["vol_ratio"], df["obv"] = volume_features(v, c)
    df["vol_surge"] = (df["vol_ratio"] > 1.5).astype(int)

    # ── Stochastic ────────────────────────────────────────────────────────
    df["stoch_k"], df["stoch_d"] = stochastic(h, l, c)

    # ── Williams %R ───────────────────────────────────────────────────────
    df["williams_r"] = williams_r(h, l, c)

    # ── Price momentum ────────────────────────────────────────────────────
    for w in [3, 5, 10, FEATURE_WINDOW]:
        df[f"ret_{w}"] = c.pct_change(w)
        df[f"vol_{w}"] = c.pct_change().rolling(w).std()

    # ── Candle features ───────────────────────────────────────────────────
    df["body"]       = (c - df["open"]).abs() / df["open"]
    df["upper_wick"] = (h - df[["close", "open"]].max(axis=1)) / df["open"]
    df["lower_wick"] = (df[["close", "open"]].min(axis=1) - l) / df["open"]
    df["bullish"]    = (c > df["open"]).astype(int)

    # ── Trend regime ─────────────────────────────────────────────────────
    df["above_trend"] = (c > df["ema_trend"]).astype(int)

    # ── ATR ratio for regime detection ───────────────────────────────────
    df["atr_avg_20"]  = df["atr"].rolling(20).mean()
    df["atr_ratio"]   = df["atr"] / df["atr_avg_20"].replace(0, np.nan)

    df.dropna(inplace=True)
    return df


def get_signal_conditions(df: pd.DataFrame) -> dict:
    """
    Returns a dict of classic indicator signal booleans on the latest candle.
    """
    row  = df.iloc[-1]
    prev = df.iloc[-2]

    return {
        # Bullish conditions
        "ema_cross_up":    (row["ema_fast"] > row["ema_slow"]) and (prev["ema_fast"] <= prev["ema_slow"]),
        "rsi_oversold":    row["rsi"] < 38,
        "macd_cross_up":   (row["macd_line"] > row["macd_signal"]) and (prev["macd_line"] <= prev["macd_signal"]),
        "bb_bounce_low":   row["close"] <= row["bb_lower"] * 1.002,
        "vol_surge":       row["vol_ratio"] > 1.5,
        "above_trend_ema": row["close"] > row["ema_trend"],
        "stoch_cross_up":  (row["stoch_k"] > row["stoch_d"]) and (prev["stoch_k"] <= prev["stoch_d"]) and row["stoch_k"] < 30,

        # Bearish conditions
        "ema_cross_down":  (row["ema_fast"] < row["ema_slow"]) and (prev["ema_fast"] >= prev["ema_slow"]),
        "rsi_overbought":  row["rsi"] > 62,
        "macd_cross_down": (row["macd_line"] < row["macd_signal"]) and (prev["macd_line"] >= prev["macd_signal"]),
        "bb_rejection_hi": row["close"] >= row["bb_upper"] * 0.998,
        "below_trend_ema": row["close"] < row["ema_trend"],
        "stoch_cross_down": (row["stoch_k"] < row["stoch_d"]) and (prev["stoch_k"] >= prev["stoch_d"]) and row["stoch_k"] > 70,

        # Shared
        "atr_pct":         float(row["atr_pct"]),
        "atr":             float(row["atr"]),
        "close":           float(row["close"]),
    }
