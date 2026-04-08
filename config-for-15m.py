"""
╔══════════════════════════════════════════════════════════════╗
║           BITGET TRADING BOT - CONFIGURATION FILE           ║
║                   Edit this file carefully                   ║
╚══════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────
# 🔑 API CREDENTIALS — Bitget
# ─────────────────────────────────────────────
# morbtale
#BITGET_API_KEY    = "bg_b9ee2179786f5cab1571bff5fd5bb11c"
#BITGET_API_SECRET = "4dc0fe2af50cbeddb8176ea495e38b9e027f01e742fd40948d2338df32a1799c"
#BITGET_PASSPHRASE = "BotBitgetToRun123"   # Bitget requires a passphrase too

# DEMO
BITGET_API_KEY    = "bg_e0856fe9c4a75444bc3aab9fda6378ed"
BITGET_API_SECRET = "59c7bf09b3e163a3a3f714149d30345c9e107271dea3931a99233af91954868b"
BITGET_PASSPHRASE = "BotBitgetToRun123"   # Bitget requires a passphrase too

# ─────────────────────────────────────────────
# 🤖 TELEGRAM
# ─────────────────────────────────────────────
TELEGRAM_TOKEN   = "8699641676:AAFDURuJO6-EPpvziQseFleuMEP1RSx16-o"
TELEGRAM_CHAT_ID  = "639494327"     # Your personal chat ID (from @userinfobot)
#TELEGRAM_GROUP_ID = "-1003874214603"         # Group chat ID (negative number e.g. -1001234567890)
                                                  # Leave as "YOUR_GROUP_CHAT_ID" to disable group alerts

# ─────────────────────────────────────────────
# 📈 TRADING PAIRS — Add as many as you want
# ─────────────────────────────────────────────
SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "ADA/USDT:USDT",
    "XRP/USDT:USDT",
    "BCH/USDT:USDT",
    "AVAX/USDT:USDT",
    "NEAR/USDT:USDT",
    "DOT/USDT:USDT",
    "AAVE/USDT:USDT",
    "ZEC/USDT:USDT",
    "SUI/USDT:USDT",
    "ENA/USDT:USDT",
    "APT/USDT:USDT",
]

# "XAU/USDT:USDT",

# Primary timeframe for signals
TIMEFRAME = "15m"         # Options: 1m, 5m, 15m, 1h, 4h
# Higher timeframe for trend filter
TREND_TIMEFRAME = "1h"    # Must be higher than TIMEFRAME

# ─────────────────────────────────────────────
# ⚡ LEVERAGE SETTINGS
# ─────────────────────────────────────────────
LEVERAGE               = 4         # MINIMUM leverage (dynamic range starts here)
LEVERAGE_MAX           = 9         # MAXIMUM leverage (hard cap)
# Bot dynamically picks leverage between LEVERAGE and LEVERAGE_MAX based on:
# ATR volatility, Calmar ratio, Max Drawdown, Kelly %, Win Rate
# Example: set LEVERAGE=4, LEVERAGE_MAX=8 → bot will choose 4x to 8x dynamically
LEVERAGE_DYNAMIC       = True      # True = use dynamic selection, False = always use LEVERAGE
LEVERAGE_REDUCE_FACTOR = 0.7       # Legacy fallback (only used if LEVERAGE_DYNAMIC=False)
MARGIN_MODE            = "isolated" # "isolated" (safer) or "cross"

# ─────────────────────────────────────────────
# ⚡ HIGH-PRICE PAIR LEVERAGE OVERRIDE
# ─────────────────────────────────────────────
# Pairs like BTC whose price is very high produce tiny position sizes at low
# leverage (e.g. 4x on BTC = almost no return per USDT risked).
# When current price > HIGH_PRICE_THRESHOLD the bot uses a SEPARATE, higher
# leverage range so the dollar return stays comparable to cheaper coins.
#
# Example with defaults below:
#   BTC @ $83,000 > $350 → leverage range 10–20x  (bot picks dynamically)
#   ADA @ $0.60  < $350 → normal range  4–8x
#
# Set HIGH_PRICE_THRESHOLD = 0 to disable this feature entirely.
HIGH_PRICE_THRESHOLD   = 750       # USD price above which override kicks in
HIGH_PRICE_LEV_MIN     = 10        # Minimum leverage for high-price pairs
HIGH_PRICE_LEV_MAX     = 20        # Maximum leverage for high-price pairs (hard cap)

# ─────────────────────────────────────────────
# 💰 CAPITAL & RISK
# ─────────────────────────────────────────────
INITIAL_CAPITAL        = 16      # Your starting capital in USDT
RISK_PER_TRADE         = 0.03      # Risk 2% of balance per trade - I set 3%
MAX_OPEN_POSITIONS     = 3         # Max simultaneous open trades
COMPOUNDING            = True      # Grow position sizes as balance grows
MAX_DAILY_LOSS_PCT     = 0.08        # Halt if daily loss > 8%
                                     # (tighter than 11% — 30m allows more trades/day)
MAX_DRAWDOWN_PCT       = 0.20        # Emergency halt if drawdown > 20%

# ─────────────────────────────────────────────
# 🎯 TAKE-PROFIT LEVELS (Dynamic Multi-TP)
# ─────────────────────────────────────────────
TP_LEVELS = [
    {"pct": 0.0128, "close_ratio": 0.40},   # TP1: +1.28%  → close 40% of position
    {"pct": 0.024, "close_ratio": 0.35},   # TP2: +2.4%  → close 35% of position
    {"pct": 0.042, "close_ratio": 0.25},   # TP3: +4.2%  → close 25% of position
]
USE_ATR_TP             = True      # Override above with ATR-based dynamic TP
ATR_TP_MULTIPLIERS     = [2.2, 4.0, 7.0]  # ATR multiples for TP1/2/3
ATR_SL_MULTIPLIER      = 2.25       # SL = entry ± ATR * this value

# ─────────────────────────────────────────────
# 🛡️ STOP-LOSS & TRAILING
# ─────────────────────────────────────────────
FIXED_SL_PCT           = 0.014     # 1.4% fixed SL fallback (when ATR unavailable)
TRAILING_STOP          = True      # Enable trailing stop
TRAIL_AFTER_TP1        = False      # True  → trailing only starts when TP1 hits (recommended)
                                    # False → trailing starts at TRAILING_ACTIVATION profit +1.5% - I set +1.8%
TRAILING_ACTIVATION    = 0.015     # Only used when TRAIL_AFTER_TP1 = False
TRAILING_CALLBACK      = 0.008     # Trail by 0.8% from highest price reached
 
# After TP1 hits, SL advances to: entry + TP1_SL_ADVANCE × (TP1_price − entry)
# 0.0 = break-even (old behaviour)   0.2 = 20% of the way from entry toward TP1 - I set 17% 
# 0.5 = halfway to TP1               1.0 = exactly at TP1 price
TP1_SL_ADVANCE         = 0.17


# ─────────────────────────────────────────────
# 🧠 ML MODEL SETTINGS
# ─────────────────────────────────────────────
ML_LOOKBACK            = 450       # Candles used to train ML models
ML_CONFIDENCE_THRESHOLD= 0.60     # Minimum model confidence to place a trade
ML_RETRAIN_INTERVAL    = 5400      # Retrain models every N seconds (1 hour) - use 5400 for 30m or 7200
FEATURE_WINDOW         = 20        # Rolling window for feature engineering

# ─────────────────────────────────────────────
# 📊 TECHNICAL INDICATOR SETTINGS
# ─────────────────────────────────────────────
# EMA periods are timeframe-agnostic — 9/21/50 works well on any TF.
EMA_FAST   = 9
EMA_SLOW   = 21
EMA_TREND  = 50

# RSI thresholds are tighter on 30m — fewer but more reliable extremes.
RSI_PERIOD     = 14
RSI_OVERSOLD   = 32   # More selective on 30m (was 35 on 15m)
RSI_OVERBOUGHT = 68   # More selective on 30m (was 65 on 15m)

# MACD standard settings work across all timeframes.
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# Bollinger Bands — standard.
BB_PERIOD = 20
BB_STD    = 2

# ATR — standard.
ATR_PERIOD       = 14
VOLUME_MA_PERIOD = 20

# ─────────────────────────────────────────────
# ⚙️ BOT BEHAVIOR
# ─────────────────────────────────────────────
POLL_INTERVAL          = 45        # Seconds between signal checks
TESTNET                = True     # Set True to use Bitget testnet
LOG_LEVEL              = "INFO"    # DEBUG / INFO / WARNING / ERROR
LOG_FILE               = "bot.log"
TRADE_HISTORY_FILE     = "trade_history.csv"


# ─────────────────────────────────────────────
# 📡 ADVANCED INDICATORS
# ─────────────────────────────────────────────

# ── Rolling Segment ───────────────────────────────────────────
# ATR-based trend line.
# RS_ATR_LENGTH = 100 on 30m (200 was designed for 1h+ data density,
# too laggy for 30m intraday conditions).
RS_FAST_LENGTH         = 3      # Fast-mode slope divisor — quick trend response
RS_SLOW_LENGTH         = 7      # Slow-mode slope divisor
RS_ATR_LENGTH          = 100    # ATR smoothing window for segment slope
RS_FAST_THRESHOLD      = 1.2    # Distance (ATR×) to trigger fast mode
RS_REVERSE_THRESHOLD   = 2.5    # Distance (ATR×) against trend to flip direction
                                 # Slightly higher than default = fewer false reversals

# ── Volume Surprise ────────────────────────────────────────────
# Time-of-day volume model.
# 35 observations per time slot ≈ 17 days of 30m history,
# giving a stable expected-volume baseline without old data.
VS_LENGTH           = 35    # Same-slot candles to average for expected vol
VS_SMOOTH           = 1     # Raw volume; set to 3 for very noisy pairs
VS_CONSIDER_MINUTES = True  # Include minutes in the time key (HH:MM)
VS_CONSIDER_HOURS   = True  # Include hours in the time key

# ── K-Means Volume Clusters ────────────────────────────────────
# 150 candles ≈ 3 days of 30m data.
# Captures recent institutional footprint without including stale levels.
KM_LOOKBACK         = 150   # Candles in the clustering window
KM_N_CLUSTERS       = 5     # Price clusters (2–10)
KM_ITERATIONS       = 50    # K-Means iterations
KM_ROWS_PER_CLUSTER = 20    # Volume-profile bins per cluster

# ── Advanced entry gate ────────────────────────────────────────
# Minimum advanced-indicator score (0–100) to allow an entry.
# 25 is slightly stricter than default 20 — each 30m trade is wider
# so quality filtering matters more.
ADV_MIN_SCORE = 25

# Config dict passed into add_all_advanced_features()
ADV_CONFIG = {
    "RS_FAST_LENGTH":       RS_FAST_LENGTH,
    "RS_SLOW_LENGTH":       RS_SLOW_LENGTH,
    "RS_ATR_LENGTH":        RS_ATR_LENGTH,
    "RS_FAST_THRESHOLD":    RS_FAST_THRESHOLD,
    "RS_REVERSE_THRESHOLD": RS_REVERSE_THRESHOLD,
    "VS_LENGTH":            VS_LENGTH,
    "VS_SMOOTH":            VS_SMOOTH,
    "VS_CONSIDER_MINUTES":  VS_CONSIDER_MINUTES,
    "VS_CONSIDER_HOURS":    VS_CONSIDER_HOURS,
    "KM_LOOKBACK":          KM_LOOKBACK,
    "KM_N_CLUSTERS":        KM_N_CLUSTERS,
    "KM_ITERATIONS":        KM_ITERATIONS,
    "KM_ROWS_PER_CLUSTER":  KM_ROWS_PER_CLUSTER,
}