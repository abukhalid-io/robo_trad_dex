
"""
╔══════════════════════════════════════════════════════════════╗
║           BITGET TRADING BOT v4.1 — CONFIGURATION FILE       ║
║                   Edit this file carefully                   ║
╚══════════════════════════════════════════════════════════════╝

HOW TO USE THIS FILE:
  1. Fill in API credentials and Telegram keys (required)
  2. Set INITIAL_CAPITAL to match your real account balance
  3. Choose a TIMEFRAME preset (15m or 30m — see README)
  4. Run on TESTNET = True for at least 1 week first
  5. Go live only after demo results look reasonable
"""

# ─────────────────────────────────────────────────────────────────────────────
# 🔑 API CREDENTIALS — Bitget
# ─────────────────────────────────────────────────────────────────────────────
# HOW TO GET THESE:
#   Live key:  bitget.com → Avatar → API Management → Create API
#              Permissions: CHECK Read + CHECK Futures  (do NOT enable Withdraw)
#   Demo key:  bitget.com → "Demo Trading" (top menu) → Avatar → API Management
#
#   WARNING: Demo key and Live key are COMPLETELY SEPARATE accounts.
#            Using a live key with TESTNET=True will cause error 40099.

# morbtale - randex
#BITGET_API_KEY    = "bg_e0856fe9c4a75444bc3aab9fda6378ed"
#BITGET_API_SECRET = "59c7bf09b3e163a3a3f714149d30345c9e107271dea3931a99233af91954868b"
#BITGET_PASSPHRASE = "BotBitgetToRun123"


# DEMO - 30m/4h
BITGET_API_KEY    = "bg_78b879e609526e15aed339afd561718a"
BITGET_API_SECRET = "8dfc31286041719374021a48f56c503f74862502f3ebe31b23a291af9d85c35e"
BITGET_PASSPHRASE = "BotBitgetToRun123"


# ─────────────────────────────────────────────
# 🤖 TELEGRAM
# ─────────────────────────────────────────────
# HOW TO GET THESE:
#   Token  : Search @BotFather → /newbot → copy the token
#   Chat ID: Search @userinfobot → /start → copy your numeric ID
#   Group ID: Add your bot to a group → visit
#             https://api.telegram.org/bot<TOKEN>/getUpdates → find negative number
#
# Leave TELEGRAM_GROUP_ID = "YOUR_GROUP_CHAT_ID" to disable group alerts.

TELEGRAM_TOKEN    = "8028537436:AAEkgOe9-qanSGV6A3dlgtHTE0TwzH68dbY"    # Randex Trader 30m/4h - 
TELEGRAM_CHAT_ID  = "5243904740"
TELEGRAM_GROUP_ID = "-1003874214603"

# TELEGRAM_TOKEN    = "8648332847:AAFgtL9GIkQ8SpyMFqlWlr9jE390HCgLiHE"    # Bot 15m/1h
# TELEGRAM_CHAT_ID  = "639494327"

# ─────────────────────────────────────────────
# 📈 TRADING PAIRS
# ─────────────────────────────────────────────
# Format: "BASE/USDT:USDT" for USDT-margined perpetuals (all caps).
# Recommended: 6–12 symbols.
#   More symbols = more API calls + more CPU for ML retraining.
# Best picks: top 20 by trading volume — tighter spreads, better fills.
SYMBOLS = [
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "ADA/USDT:USDT",
    "XRP/USDT:USDT",
    "AVAX/USDT:USDT",
    "NEAR/USDT:USDT",
]

#    "ADA/USDT:USDT",
#    "XRP/USDT:USDT",
#    "BCH/USDT:USDT",
#    "AVAX/USDT:USDT",
#    "NEAR/USDT:USDT",
#    "DOT/USDT:USDT",
#    "AAVE/USDT:USDT",
#    "ZEC/USDT:USDT",
#    "SUI/USDT:USDT",
#    "ENA/USDT:USDT",
#    "APT/USDT:USDT",

# PRIMARY TIMEFRAME — where entry signals are generated.
# Options: "1m" "5m" "15m" "30m" "1h" "4h"
TIMEFRAME = "30m"

# TREND TIMEFRAME — higher timeframe used to filter directional bias.
# Rule: TREND_TIMEFRAME must always be strictly higher than TIMEFRAME.
# Recommended pairs: 15m+1h, 30m+4h, 1h+4h
TREND_TIMEFRAME = "4h"    # Must be higher than TIMEFRAME

# ─────────────────────────────────────────────
# ⚡ LEVERAGE SETTINGS
# ─────────────────────────────────────────────
# DYNAMIC LEVERAGE (when LEVERAGE_DYNAMIC = True):
#   The bot picks a leverage between LEVERAGE and LEVERAGE_MAX for each trade
#   based on 5 real-time factors:
#     1. ATR% volatility    high volatility = lower leverage
#     2. Calmar ratio       good risk-adjusted history = higher leverage
#     3. Max drawdown       large drawdown history = lower leverage
#     4. Kelly fraction     strong statistical edge = higher leverage
#     5. Win rate           good track record = slightly higher leverage
#
#   A brand-new bot starts at the midpoint of your range and adjusts over time.
#
# FIXED LEVERAGE (when LEVERAGE_DYNAMIC = False):
#   Always uses the LEVERAGE value exactly. Simple but does not adapt.
#
# SAFE RANGES:
#   Conservative: LEVERAGE=2, LEVERAGE_MAX=4
#   Standard:     LEVERAGE=4, LEVERAGE_MAX=8  (recommended)
#   Aggressive:   LEVERAGE=6, LEVERAGE_MAX=12 (experienced only)

LEVERAGE               = 2         # MINIMUM leverage (dynamic range starts here)
LEVERAGE_MAX           = 10         # MAXIMUM leverage (hard cap)

# Bot dynamically picks leverage between LEVERAGE and LEVERAGE_MAX based on:
# ATR volatility, Calmar ratio, Max Drawdown, Kelly %, Win Rate
# Example: set LEVERAGE=4, LEVERAGE_MAX=8 → bot will choose 4x to 8x dynamically

LEVERAGE_DYNAMIC       = True      # True = use dynamic selection, False = always use LEVERAGE
LEVERAGE_REDUCE_FACTOR = 0.7       # Legacy fallback (only used if LEVERAGE_DYNAMIC=False)
MARGIN_MODE            = "isolated" # "isolated" (safer) or "cross"

# ─────────────────────────────────────────────
# 🌙 WEEKEND SESSION SETTINGS
# ─────────────────────────────────────────────
# WHY WEEKEND MODE?
#   Crypto weekends (Friday 20:00 UTC to Monday 08:00 UTC) are different:
#     - Lower volume: institutional desks are closed
#     - Wider bid-ask spreads: fills at worse prices
#     - More erratic price action: dominated by retail stop hunts
#     - ICT setups are less reliable without institutional participation
#
# HOW IT WORKS:
#   The bot automatically detects the weekend window by UTC time.
#   During this period it applies three conservative changes:
#     1. Leverage is capped at WEEKEND_LEVERAGE_MAX (default 5x)
#     2. ML confidence must reach WEEKEND_ML_CONFIDENCE (default 67%)
#        so only the highest-conviction setups are taken
#     3. Maximum concurrent positions drops to WEEKEND_MAX_POSITIONS (default 2)
#
# HOW TO TUNE:
#   Stop trading entirely on weekends: set WEEKEND_MAX_POSITIONS = 0
#   Use same settings as weekdays:     match WEEKEND values to normal values
#   Even more conservative:            raise WEEKEND_ML_CONFIDENCE to 0.72

# Active: Friday 20:00 UTC → Monday 08:00 UTC
# Lower leverage + higher confidence = more conservative weekend trading

WEEKEND_LEVERAGE_MIN    = 1        # Min leverage during weekend session
WEEKEND_LEVERAGE_MAX    = 5        # Max leverage during weekend session
WEEKEND_ML_CONFIDENCE   = 0.99     # Higher bar (vs 0.60 weekdays)
WEEKEND_MAX_POSITIONS   = 1        # Fewer concurrent trades on weekend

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
#   BTC at $87,000 with 4x leverage produces a tiny USDT return per trade.
#   ADA at $0.60 with the same settings fills a much larger notional position.
#   The dollar P&L becomes incomparable across the pair list.
#
# Set HIGH_PRICE_THRESHOLD = 0 to disable this feature entirely.

HIGH_PRICE_THRESHOLD   = 750       # USD price above which override kicks in
HIGH_PRICE_LEV_MIN     = 6        # Minimum leverage for high-price pairs
HIGH_PRICE_LEV_MAX     = 13        # Maximum leverage for high-price pairs (hard cap)

#
# ⚠ WEEKEND ALWAYS OVERRIDES: On weekend sessions (Fri 20:00 – Mon 08:00 UTC)
#   WEEKEND_LEVERAGE_MIN/MAX applies to ALL pairs, including BTC/ETH above
#   this threshold. Weekend = conservative (3-5x) for every pair, no exceptions.

# ─────────────────────────────────────────────
# 💰 CAPITAL & RISK
# ─────────────────────────────────────────────
# INITIAL_CAPITAL:
#   Set this to your ACTUAL starting balance in USDT.
#   Used for: drawdown calculations, state recovery, Kelly sizing baseline.
#   Does NOT need updating as your balance grows - the bot reads live balance.
#
# RISK_PER_TRADE:
#   Fraction of balance risked on each individual trade.
#   Formula: Risked_USDT = Balance x RISK_PER_TRADE
#            Position_Size = Risked_USDT / SL_Distance x Leverage
#   Example: $1,000 balance x 2% = $20 risked per trade.
#   Safe range: 0.01 to 0.03. Above 0.05 is very aggressive.
#
# COMPOUNDING:
#   True  = position sizes grow proportionally as balance grows (recommended).
#   False = always calculates from INITIAL_CAPITAL, flat sizing.
#
# Circuit breakers:
#   MAX_DAILY_LOSS_PCT:  halts trading for the rest of the day.
#                        Resets automatically at midnight UTC.
#   MAX_DRAWDOWN_PCT:    permanently halts until you manually restart.
#                        Your "nuclear stop" for catastrophic drawdown.

INITIAL_CAPITAL        = 39      # Your starting capital in USDT
RISK_PER_TRADE         = 0.02      # Risk 2% of balance per trade - I set 3%
MAX_OPEN_POSITIONS     = 8         # Max simultaneous open trades
COMPOUNDING            = True      # Grow position sizes as balance grows
MAX_DAILY_LOSS_PCT     = 0.07        # Halt if daily loss > 7%
                                     # (tighter than 11% — 30m allows more trades/day)
MAX_DRAWDOWN_PCT       = 0.20        # Emergency halt if drawdown > 20%

# ─────────────────────────────────────────────────────────────────────────────
# 🛡️ EXTRA CAPITAL PROTECTION ← NEW
# ─────────────────────────────────────────────────────────────────────────────
# LOSS_STREAK_HALT:
#   Halt trading if consecutive losses reach this threshold.
#   Prevents revenge trading and emotional decisions.
#   Set to 0 to disable.
#   Resets automatically when bot gets a winning trade.
#
# MAX_TRADES_PER_DAY:
#   Maximum trades per day to prevent overtrading.
#   Set to 0 to disable.
#   Resets at midnight UTC.
#
# MIN_TRADES_FOR_STREAK_CHECK:
#   Minimum total trades before loss streak halt activates.
#   Prevents early halt when bot is still learning.
#   Set to 0 to disable check.

LOSS_STREAK_HALT         = 3         # Halt after 3 consecutive losses (0 = disable)
MAX_TRADES_PER_DAY       = 5         # Max 5 trades per day (0 = disable)
MIN_TRADES_FOR_STREAK    = 5         # Min trades before streak halt activates

# ─────────────────────────────────────────────────────────────────────────────
# 💵 POSITION SIZE CONTROLS
# ─────────────────────────────────────────────────────────────────────────────
# MAX_POSITION_USDT  : Hard cap on USDT margin per trade. 0 = disabled.
# MIN_POSITION_USDT  : Skip trade if margin < this. 0 = disabled.
# MIN_NOTIONAL_USDT  : Min position value (size × price, before leverage).
#                      FIX for error [45111] "less than minimum order quantity".
#                      Bitget requires ≥ $5 notional; $15 gives a safe margin.
#                      Raise to 20 if you still see 45111 on specific pairs.

MAX_POSITION_USDT      = 52     # Max USDT margin per trade (0 = disabled)
MIN_POSITION_USDT      = 2     # Skip trade below this margin USDT (0 = disabled)
MIN_NOTIONAL_USDT      = 15    # Min notional (size × price) in USDT — fixes 45111

# ─────────────────────────────────────────────────────────────────────────────
# 📊 KELLY CRITERION POSITION SIZING  ← NEW
# ─────────────────────────────────────────────────────────────────────────────
# KELLY_SIZING_ENABLED:
#   True = use Kelly Criterion for dynamic risk sizing
#   False = use fixed RISK_PER_TRADE
#
# HOW IT WORKS:
#   Kelly % = WinRate - (1-WinRate) / (AvgWin/AvgLoss)
#   We use Half-Kelly (50%) for safety — reduces volatility while keeping edge.
#
#   Dynamic risk based on:
#     - Your real win rate from trade history
#     - Your real avg win/loss ratio
#     - Current market regime (trending vs ranging)
#
# BENEFITS:
#   - More aggressive sizing when you have statistical edge
#   - More conservative when edge is weak
#   - Automatically adapts as your track record changes
#
# KELLY_SIZING_MODE:
#   "full"      = use full Kelly % (aggressive)
#   "half"      = use 50% Kelly % (recommended - balances edge vs volatility)
#   "quarter"   = use 25% Kelly % (conservative)
#
# KELLY_MIN_TRADES:
#   Minimum trades needed before Kelly sizing activates.
#   Below this, use fixed RISK_PER_TRADE.
#
# KELLY_REGIME_ADJUST:
#   True = reduce Kelly risk by 30% in ranging/volatile regimes
#   False = same risk across all regimes

KELLY_SIZING_ENABLED   = True   # Enable Kelly Criterion for position sizing
KELLY_SIZING_MODE      = "half" # "full" | "half" (recommended) | "quarter"
KELLY_MIN_TRADES      = 10      # Min trades before Kelly activates (0 = always)
KELLY_REGIME_ADJUST    = True   # Reduce Kelly 30% in ranging/volatile regimes

# ─────────────────────────────────────────────
# 🎯 TAKE-PROFIT LEVELS
# ─────────────────────────────────────────────
# The bot closes positions in 3 stages as price reaches each target.
# This locks in profit progressively rather than waiting for one final exit.
#
# close_ratio: fraction of the REMAINING position to close at this TP.
#   TP1 closes 40%, TP2 closes 35% of what's left, TP3 closes the remainder.
#   The three ratios must sum to 1.0 (100%).
#
# pct: fixed percentage from entry price.
#   Only used when USE_ATR_TP = False. With ATR-based TPs, this is ignored.
#
# WHAT HAPPENS AFTER TP1:
#   The stop-loss automatically advances by TP1_SL_ADVANCE (see below).
#   This makes the remaining position risk-free (worse case = break-even).

TP_LEVELS = [
    {"pct": 0.0128, "close_ratio": 0.45},   # TP1: +1.28%  → close 40% of position  |  "close_ratio": 0.40  |  "close_ratio": 0.80
    {"pct": 0.024, "close_ratio": 0.35},   # TP2: +2.4%  → close 35% of position  |  "close_ratio": 0.35  |  "close_ratio": 0.20
    {"pct": 0.042, "close_ratio": 0.20},   # TP3: +4.2%  → close 25% of position  |  "close_ratio": 0.25  |  "close_ratio": 0.00
]

# USE_ATR_TP = True (strongly recommended):
#   TP distances scale automatically with market volatility.
#   TP Distance = ATR x ATR_TP_MULTIPLIER
#   Volatile coin (BTC) -> wide ATR -> wider targets -> catches bigger moves
#   Calm coin -> small ATR -> tighter realistic targets
#
# USE_ATR_TP = False:
#   Uses fixed pct values from TP_LEVELS above. All coins get same distances.
USE_ATR_TP             = True      # Override above with ATR-based dynamic TP

# ATR multipliers for TP1 / TP2 / TP3
# 15m preset: [1.2, 2.0, 3.0]  smaller, faster targets for intraday
# 15m preset: [1.8, 3.0, 4.5]  balanced targets for 15m (my personal favorite)
# 30m preset: [2.2, 4.0, 7.0]  wider targets appropriate for swing moves
#
# If using ATR-based TP and Dynamic Exit Strategy, make sure to set wider TP
# ATR_TP_MULTIPLIERS = [3.0, 5.0, 8.0]
ATR_TP_MULTIPLIERS     = [3.0, 5.0, 8.0]  # ATR multiples for TP1/2/3  30m = [2.0, 4.0, 7.0]  15m = [1.8, 3.2, 5.5] 

# ATR multiplier for Stop-Loss distance
# SL = Entry plus/minus (ATR x ATR_SL_MULTIPLIER)
# 15m preset: 1.5  |  30m preset: 2.0-2.25  |  Highly volatile: 2.5
# 30m = 2.25 / 2.5 SL = entry ± ATR * this value  |  15m = 1.8
ATR_SL_MULTIPLIER      = 2.5       # SL = entry ± ATR * this value  [2.25]

# ─────────────────────────────────────────────
# 🛡️ STOP-LOSS & TRAILING
# ─────────────────────────────────────────────
# FIXED_SL_PCT: fallback SL percentage used only when ATR is unavailable.
#   (e.g. immediately after bot restart before data is loaded)
FIXED_SL_PCT           = 0.014     # 1.4% fixed SL fallback (when ATR unavailable)
TRAILING_STOP          = True      # Enable trailing stop

# TRAIL_AFTER_TP1 = True:
#   Trailing ONLY starts after TP1 is hit. Hard SL protects until then.
#   Best for: volatile spiky markets, avoids premature trail-outs.
#
# TRAIL_AFTER_TP1 = False:
#   Trailing starts as soon as profit reaches TRAILING_ACTIVATION.
#   Best for: smooth trending markets, earlier profit protection.
TRAIL_AFTER_TP1        = False      # True  → trailing only starts when TP1 hits (recommended)
                                    # False → trailing starts at TRAILING_ACTIVATION profit +1.5% - I set +1.8%

# TRAILING_ACTIVATION: minimum profit % to arm the trailing stop.
#   Only relevant when TRAIL_AFTER_TP1 = False.
#   Example: 0.015 = trailing arms once trade shows +1.5% profit.
#   Set higher on slower timeframes to give price more room.
TRAILING_ACTIVATION    = 0.015     # # Arm trailing after +1.5% unrealized profit | Only used when TRAIL_AFTER_TP1 = False

# TRAILING_CALLBACK: maximum retracement from peak before trail fires.
#   Example: peak $100,000 x (1 - 0.008) = $99,200 trail stop.
#   If price falls below this, the full remaining position closes.
#   Rule: set to roughly 0.3-0.5 x ATR% so normal candles do not trigger it.
TRAILING_CALLBACK      = 0.008     # Trail by 0.8% from highest price reached
 
# TP1_SL_ADVANCE: after TP1 hits, how far to move SL toward entry.
#   0.00 = SL moves to exact entry (break-even classic)
#   0.17 = SL moves 17% of the distance from entry to TP1
#   0.50 = SL moves halfway between entry and TP1
#   1.00 = SL moves all the way to TP1 price
#
#   Example: Entry=$100, TP1=$102, TP1_SL_ADVANCE=0.17
#   advance = 0.17 x ($102-$100) = $0.34
#   new_SL  = $100.00 + $0.34  = $100.34
TP1_SL_ADVANCE         = 0.17

# ─────────────────────────────────────────────────────────────────────────────
# 🔒 POSITION HOLDING — Hold when market still trending after all TPs
# ─────────────────────────────────────────────────────────────────────────────
# WHAT THIS DOES:
#   Normally when all 3 TPs are hit, the bot closes the remaining position.
#   With HOLD_TREND_ENABLED=True, the bot first checks if the trend is still
#   strong. If it is, the remaining position is HELD with an ATR-based trailing
#   stop instead of being closed immediately.
#
# WHY IT MATTERS:
#   Strong trending moves often run far beyond TP3. Holding the remainder
#   with a dynamic trail captures the extra move while the stop-loss protects
#   the existing profit. Without this, you always sell the strongest trends early.
#
# HOW IT WORKS:
#   1. All 3 TPs hit → bot checks trend strength (ADX + MACD + EMA score 0-1).
#   2. If score >= HOLD_TREND_SCORE_MIN AND ADX >= HOLD_TREND_ADX_MIN → HOLD.
#   3. Position is held with ATR trail = HOLD_TREND_ATR_MULT × ATR from peak.
#   4. Position closes when trail is hit OR HOLD_TREND_MAX_BARS bars pass.
#   5. Weekend sessions: NEVER hold (thin markets, always close after TPs).
#
# TUNING GUIDE:
#   More aggressive hold (catch bigger trends):
#     HOLD_TREND_SCORE_MIN=0.55  HOLD_TREND_ADX_MIN=22  HOLD_TREND_ATR_MULT=2.5
#   More conservative hold (only very strong trends):
#     HOLD_TREND_SCORE_MIN=0.70  HOLD_TREND_ADX_MIN=30  HOLD_TREND_ATR_MULT=1.5
#   Disable completely: HOLD_TREND_ENABLED=False

HOLD_TREND_ENABLED   = True   # True = hold when trend still strong after all TPs
HOLD_TREND_ADX_MIN   = 25     # Minimum ADX to consider trend strong enough to hold
HOLD_TREND_SCORE_MIN = 0.60   # Minimum trend score (0-1): ADX+MACD+EMA composite
HOLD_TREND_ATR_MULT  = 2.0    # ATR multiplier for the hold trailing stop
                               # 1.5=tight 2.0=balanced(default) 2.5=wide
HOLD_TREND_MAX_BARS  = 10     # Maximum bars to hold beyond all TPs before forced close
                               # On 30m: 10 bars = 5 hours max extra hold time


# ─────────────────────────────────────────────────────────────────────────────
# 🎯 DYNAMIC EXIT STRATEGY  (Adaptive Take Profit)
# ─────────────────────────────────────────────────────────────────────────────
# Four independent exit strategies that replace or complement static TP levels.
# Enable any combination — they run in order; first to fire wins.
# See HOW_TO_CONFIGURE.md → Dynamic Exit Strategy for full explanation.
#
# QUICK SETUP (copy one of these presets):
#
#   Preset A — Conservative  (protect capital, exit quickly on weakness)
#     EXIT_USE_CONFIDENCE=True  EXIT_CONFIDENCE_THRESHOLD=0.50
#     EXIT_USE_ATR_TRAIL=True   EXIT_ATR_TRAIL_MULT=1.5
#     EXIT_USE_EXHAUSTION=False EXIT_USE_PARTIAL_HOLD=False
#
#   Preset B — Balanced  (default — good for 30m timeframe)
#     All four strategies enabled with the default values below.
#
#   Preset C — Trend Rider  (hold strong trends as long as possible)
#     EXIT_USE_CONFIDENCE=False EXIT_USE_ATR_TRAIL=True EXIT_ATR_TRAIL_MULT=2.5
#     EXIT_USE_EXHAUSTION=True  EXIT_USE_PARTIAL_HOLD=True
#     EXIT_TREND_STRONG_THRESHOLD=0.50  EXIT_PARTIAL_RATIO=0.40

# ── Enable / Disable each strategy ───────────────────────────────────────────
EXIT_USE_CONFIDENCE    = True    # Strategy 1: close when ML confidence fades
EXIT_USE_ATR_TRAIL     = False    # Strategy 2: dynamic ATR-based trailing stop
EXIT_USE_EXHAUSTION    = False    # Strategy 3: close at market climax/exhaustion
EXIT_USE_PARTIAL_HOLD  = True    # Strategy 4: partial close + hold for strong trends

# ── Strategy 1: Confidence Exit ───────────────────────────────────────────────
# The ML model re-evaluates direction probability while the trade is open.
# If confidence drops below EXIT_CONFIDENCE_THRESHOLD for 2 consecutive checks
# AND the trade is in profit by at least EXIT_CONFIDENCE_MIN_PROFIT → CLOSE.
#
# EXIT_CONFIDENCE_THRESHOLD: probability below which we "lose faith" in the move.
#   0.45 = exit when model is nearly neutral (safer, more exits)
#   0.40 = only exit when model leans opposite direction (fewer exits, bigger profit)
EXIT_CONFIDENCE_THRESHOLD      = 0.45   # Exit when direction prob drops here
EXIT_CONFIDENCE_MIN_PROFIT     = 0.005  # Min 0.5% profit before confidence exit applies
EXIT_CONFIDENCE_CHECK_INTERVAL = 3      # Check every N seconds (avoids overloading ML)

# ── Strategy 2: ATR Trailing Stop ─────────────────────────────────────────────
# Replaces the fixed-percentage trailing stop with a volatility-aware version.
# Trail distance = EXIT_ATR_TRAIL_MULT × current ATR.
# Wider in volatile markets, tighter when price is calm.
#
# EXIT_ATR_TRAIL_MULT: multiplier applied to ATR for trail distance.
#   1.5 = tight trail (exits quickly on reversal, misses final spike)
#   1.8 = balanced ← default
#   2.5 = wide trail (holds longer, risks giving back more profit)
EXIT_ATR_TRAIL_MULT      = 2.0   # Trail = 1.8 × ATR from highest/lowest price
EXIT_ATR_TRAIL_ARM_PCT   = 0.008 # Arm ATR trail after +0.8% profit

# ── Strategy 3: Exhaustion / Climax Detection ─────────────────────────────────
# Closes position when multiple indicators simultaneously signal extreme
# overbought (for longs) or oversold (for shorts) — the "greedy moment".
# Composite score uses: RSI + Stochastic + Williams %R + BB%B + MACD slope + Volume.
#
# EXIT_EXHAUSTION_THRESHOLD: composite score (0-1) needed to trigger.
#   0.70 = moderately selective (more exits, safer)
#   0.78 = balanced ← default
#   0.85 = very selective (only true parabolic moves)
EXIT_EXHAUSTION_THRESHOLD  = 0.79   # Composite exhaustion score to close (0-1)
EXIT_EXHAUSTION_MIN_PROFIT = 0.012  # Min 1.2% profit before exhaustion exit applies
EXIT_EXHAUSTION_RSI_LONG   = 76.0   # RSI above this = overbought (for long exits)
EXIT_EXHAUSTION_RSI_SHORT  = 24.0   # RSI below this = oversold (for short exits)
EXIT_EXHAUSTION_STOCH_LONG  = 82.0  # Stochastic above this = overbought
EXIT_EXHAUSTION_STOCH_SHORT = 18.0  # Stochastic below this = oversold

# ── Strategy 4: Partial Close + Trend Hold ────────────────────────────────────
# When profit reaches EXIT_PARTIAL_MIN_PROFIT, close EXIT_PARTIAL_RATIO of position.
# Then evaluate trend strength (ADX + MACD + EMA alignment, 0-1 score).
# Strong trend (score ≥ EXIT_TREND_STRONG_THRESHOLD): remainder rides ATR trail.
# Weak trend (score < EXIT_TREND_STRONG_THRESHOLD): remainder managed by normal SL/TP.
#
# EXIT_PARTIAL_RATIO: fraction to close at the partial exit trigger.
#   0.40 = close 40%, hold 60% (more exposure to trend upside)
#   0.50 = close half, hold half ← default
#   0.60 = close 60%, hold 40% (more conservative)
EXIT_PARTIAL_RATIO            = 0.50   # Close 50% at partial trigger
EXIT_PARTIAL_MIN_PROFIT       = 0.008  # Min 0.8% profit to trigger partial close
EXIT_TREND_STRONG_THRESHOLD   = 0.60   # Trend score above this = "strong" (0-1)

# ─────────────────────────────────────────────────────────────────────────────
# 🎓 ML REWARD / PENALTY FEEDBACK SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
# After every closed trade the ML engine stores the outcome as a weighted
# training sample. Mixed into the next retrain with boosted weights.
#
#   WIN  → features that led to this entry get weight = ML_REWARD_WIN
#   LOSS → same features get weight = ML_PENALTY_LOSS (model penalised harder)
#
# Buffer keeps only the last ML_FEEDBACK_WINDOW samples (sliding window).
# ML_FEEDBACK_RETRAIN = True triggers an immediate retrain after 5+ new samples.
#
# TUNING:
#   Conservative: ML_REWARD_WIN=1.5  ML_PENALTY_LOSS=2.0
#   Standard:     ML_REWARD_WIN=2.0  ML_PENALTY_LOSS=4.0 ← default
#   Aggressive:   ML_REWARD_WIN=2.5  ML_PENALTY_LOSS=6.0

ML_REWARD_WIN        = 2.0    # Weight multiplier for winning trades
ML_PENALTY_LOSS      = 5.0    # Weight multiplier for losing trades
ML_FEEDBACK_WINDOW   = 200    # Max feedback samples per symbol (sliding window)
ML_FEEDBACK_RETRAIN  = True   # Extra retrain trigger after 5+ new samples

# ─────────────────────────────────────────────────────────────────────────────
# 💾 MODEL FORMAT — PKL or ONNX
# ─────────────────────────────────────────────────────────────────────────────
# "pkl"  = standard pickle (default, no extra install)
# "onnx" = ONNX export for faster CPU inference
#          Requires: pip install onnxruntime skl2onnx
#          Falls back to pkl if libs not installed.
MODEL_FORMAT = "pkl"

# ─────────────────────────────────────────────
# 🧠 ML MODEL SETTINGS
# ─────────────────────────────────────────────
# v4.0 uses a STACKING ensemble instead of simple averaging.
# See the full architecture explanation in the ML ARCHITECTURE section below.

# ML_LOOKBACK: number of candles used to train all base models.
#   More = richer training data but slower retrains.
#   Recommended: 300-500 for 30m | 200-300 for 15m
ML_LOOKBACK            = 500       # Candles used to train ML models

# ML_CONFIDENCE_THRESHOLD: minimum output probability (weekdays) to enter.
#   The ensemble outputs a 0-1 probability for LONG and for SHORT.
#   Only signals exceeding this threshold trigger an entry.
#   Weekend threshold is separately controlled by WEEKEND_ML_CONFIDENCE.
#   Range: 0.55 (active, more trades) to 0.80 (very selective, fewer trades)
#   ⚠️ Higher = safer but fewer trades. Recommended: 0.70-0.75 for capital protection
ML_CONFIDENCE_THRESHOLD= 0.65     # Minimum model confidence to place a trade (↑ dari 0.67)

# ML_RETRAIN_INTERVAL: seconds between automatic model retrains.
#   5400 = 90 minutes. Good for 30m (about 3 new candles per retrain).
#   3600 = 60 minutes. Good for 15m.
ML_RETRAIN_INTERVAL    = 5400      # Retrain models every N seconds (1 hour) - use 5400 for 30m or 7200

# FEATURE_WINDOW: rolling window for momentum and volatility feature calculations.
#   Affects ret_20, vol_20 etc. Leave at 20 unless you have specific reasons.
FEATURE_WINDOW         = 20        # Rolling window for feature engineering

# ─────────────────────────────────────────────────────────────────────────────
# 🤖 ML ARCHITECTURE — STACKING META-LEARNING
# ─────────────────────────────────────────────────────────────────────────────
#
# WHAT IS STACKING?
#   Old approach (v3): XGBoost + RandomForest probabilities are averaged.
#   New approach (v4): 4 base models + 1 meta-model that learns how to
#                      COMBINE the base models intelligently.
#
#   The meta-model learns from experience:
#   - XGBoost tends to be more accurate when ADX > 25 (trending)
#   - RandomForest tends to be more stable during ranging markets
#   - LightGBM handles high-dimensional features efficiently
#   - TemporalMLP captures sequential patterns the others miss
#   This improves win rate by 3-7% vs simple averaging (published research).
#
# LAYER 1 — BASE MODELS (all train independently):
#
#   1. XGBoost (gradient boosted trees)
#      - Fastest learner, good on tabular data
#      - Handles feature interactions well
#      - Most important single model
#
#   2. RandomForest (bagged decision trees)
#      - Robust to outliers and noisy features
#      - Less overfitting than XGBoost
#      - Good ensemble partner
#
#   3. LightGBM (Microsoft gradient boosting)
#      - Faster and lighter than XGBoost
#      - Handles high-dimensional data (100+ features) very well
#      - Requires: pip install lightgbm
#      - Disable: set ML_USE_LIGHTGBM = False
#
#   4. TemporalLSTM (Bidirectional LSTM on lagged features)
#      - Uses TensorFlow Keras LSTM (if available) or MLP fallback
#      - Bidirectional: processes sequence in both directions
#      - Better at detecting temporal patterns vs simple MLP
#      - Fed ML_TEMPORAL_LAGS candles of history simultaneously
#      - Captures sequential patterns: "if last 5 candles did X then Y"
#      - The other 3 models only see the current candle
#      - Requires: pip install tensorflow (optional — falls back to MLP if not installed)
#      - Disable: set ML_USE_TEMPORAL_MODEL = False
#
#   LSTM Benefits:
#     - Captures long-range dependencies in price sequences
#     - Bidirectional processing captures both past and future context
#     - Batch normalization + dropout prevents overfitting
#     - Expected improvement: +2-5% accuracy over MLP
#
# LAYER 2 — META-LEARNER (trains on base model outputs):
#
#   Input:  OOF (out-of-fold) probabilities from all 4 base models
#   Output: Final LONG/SHORT probability
#
#   "logistic" = Logistic Regression
#     - Fast, low risk of overfitting
#     - Recommended until you have 200+ closed trades
#     - The meta-features it learns are: linear weights per base model
#
#   "xgboost" = Small XGBoost meta-model
#     - Learns more complex relationships between base models
#     - May overfit with limited trade history
#     - Switch to this after 200+ trades

ML_USE_LIGHTGBM                = True      # Add LightGBM as base model
ML_USE_TEMPORAL_MODEL          = True      # MLP with lagged features (LSTM proxy)
ML_META_LEARNER                = "logistic" # "logistic" or "xgboost"
ML_TEMPORAL_LAGS               = 5         # Number of lagged candles fed to temporal model

# ─────────────────────────────────────────────────────────────────────────────
# ✂️ FEATURE IMPORTANCE PRUNING
# ─────────────────────────────────────────────────────────────────────────────
# WHAT IS THIS?
#   The bot generates 100+ features. Many are noise rather than signal.
#   After the first training pass, it ranks all features by average importance
#   across XGBoost, RandomForest, and LightGBM.
#   Features below the threshold are permanently removed from training.
#
# WHY IT WORKS:
#   Research consistently shows models with 25-35 well-selected features
#   outperform models with 75-100+ features because:
#   - Less overfitting to noise in training data
#   - Better generalization to new, unseen market conditions
#   - Each remaining feature carries more predictive weight
#   This is especially relevant for ICT features — not all 25 ICT features
#   are equally predictive for crypto 30m trading.
#
# ML_FEATURE_IMPORTANCE_THRESHOLD:
#   Average importance fraction below which a feature is pruned.
#   0.005 = prune any feature contributing less than 0.5% to predictions.
#   Lower (0.002) = keep more features.
#   Higher (0.010) = prune more aggressively.
#
# ML_MIN_FEATURES_AFTER_PRUNE:
#   Hard floor. The pruner never removes features if doing so would drop
#   the total below this count. Prevents the model becoming too simple.
#   Recommended: 20-30.

ML_FEATURE_IMPORTANCE_THRESHOLD = 0.005    # Prune features with importance < 0.5%
ML_MIN_FEATURES_AFTER_PRUNE    = 20        # Never prune below this count

# ─────────────────────────────────────────────────────────────────────────────
# 🧪 PURGED CROSS-VALIDATION (Lopez de Prado, 2018)
# ─────────────────────────────────────────────────────────────────────────────
# WHAT IS THIS?
#   Standard k-fold CV splits data randomly. For time-series this leaks
#   future information into training — a bug called look-ahead bias.
#   This inflates cross-validation accuracy far above real live performance.
#
#   Purged CV fixes this by enforcing two rules:
#   1. Training data is always OLDER than test data (no shuffling)
#   2. An EMBARGO gap of N candles separates train end from test start.
#      This prevents autocorrelation leakage: candle[t] and candle[t+1]
#      are highly correlated, so without the gap the model effectively
#      "sees" test-period patterns in the training set.
#
#   This is the industry-standard method used by quant hedge funds.
#   Source: Marcos Lopez de Prado, "Advances in Financial Machine Learning", 2018.
#
# ML_STACKING_FOLDS:
#   Number of purged folds for generating OOF (out-of-fold) meta-features.
#   More folds = more OOF training data for the meta-learner = better quality.
#   4 folds balances quality with training speed.
#
# ML_PURGE_EMBARGO:
#   Candles to exclude between each train set end and test set start.
#   Should be >= FEATURE_WINDOW (20) ideally, but 5 is a practical minimum.
#   Increase to 10-20 if you see suspiciously high CV accuracy.

ML_STACKING_FOLDS              = 5         # OOF folds for meta-learner training
ML_PURGE_EMBARGO               = 5         # Candles to embargo between train/test in purged CV

# ─────────────────────────────────────────────────────────────────────────────
# 📊 TECHNICAL INDICATOR SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

# EMA (Exponential Moving Average)
# EMA_FAST (9)  = short-term momentum — responds quickly to price changes
# EMA_SLOW (21) = medium-term trend  — filters noise from EMA_FAST
# EMA_TREND (50)= directional bias   — price above = bullish, below = bearish
# The 9/21/50 set is widely-tested and works well across all timeframes.

EMA_FAST   = 9
EMA_SLOW   = 21
EMA_TREND  = 50

# RSI (Relative Strength Index)
# RSI_OVERSOLD:   below this = price considered cheap -> long consideration
# RSI_OVERBOUGHT: above this = price considered expensive -> short consideration
# 15m presets:  35 / 65  |  30m presets: 32 / 68  (tighter = fewer signals)
RSI_PERIOD     = 14
RSI_OVERSOLD   = 32  # 30m = 32  |  15m = 35
RSI_OVERBOUGHT = 68  # 30m = 68  |  15m = 65

# MACD (Moving Average Convergence/Divergence)
# Standard 12/26/9 settings work well across all timeframes.
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL = 9

# Bollinger Bands
BB_PERIOD = 20
BB_STD    = 2

# ATR — measures average candle volatility. Core of SL/TP sizing.
ATR_PERIOD       = 14
VOLUME_MA_PERIOD = 20

# ADX — used by regime detection. Do not change without understanding implications.
ADX_PERIOD = 14      # ADX period for regime detection

# ─────────────────────────────────────────────────────────────────────────────
# 🔭 REGIME DETECTION
# ─────────────────────────────────────────────────────────────────────────────
# WHAT IS REGIME DETECTION?
#   Markets cycle through three distinct conditions:
#
#   TRENDING    ADX > 25. Price moves consistently in one direction.
#               Trend-following strategies work well.
#               Bot behavior: normal entry rules, full position size.
#
#   RANGING     ADX < 20. Price oscillates between support and resistance.
#               Trend-following signals produce false entries.
#               Bot behavior: requires 1 extra indicator confirmation,
#               position size reduced to REGIME_REDUCE_SIZE_RANGING.
#
#   HIGH_VOL    ATR > 2x its 20-bar average. Abnormally large candles.
#               Typically occurs during news events or liquidation cascades.
#               Bot behavior: skips ALL new entries (if REGIME_SKIP_HIGH_VOL=True).
#
#   UNKNOWN     ADX is between 20-25. Mixed conditions.
#               Bot behavior: applies normal entry rules.
#
# WHY THIS MATTERS:
#   A model trained on all regime types simultaneously learns contradictory
#   signals. RSI=65 after a BOS in a trending market = continuation.
#   RSI=65 in a ranging market = reversal. Without regime context, the model
#   cannot distinguish. Regime detection pre-filters which signals to trust.
#
# ADX VALUE REFERENCE:
#   0-20:  Ranging (no clear trend)
#   20-25: Transition (weakening or building trend)
#   25-40: Clear trend
#   40-60: Strong trend
#   60+:   Very strong trend (often unsustainable)
#
# TUNING:
#   Too many skipped entries  -> lower REGIME_ADX_TRENDING to 22
#   Too many bad ranging trades -> raise REGIME_ADX_RANGING to 22
#   Want to trade in HIGH_VOL  -> set REGIME_SKIP_HIGH_VOL = False (not recommended)
#
# SOURCE: Ang & Timmermann, "Regime Changes and Financial Markets", 2012.

# ADX-based regime filter — based on Wilder's Directional Movement  |  ADX regime detection is timeframe-agnostic
REGIME_ADX_TRENDING  = 25     # ADX > 25 → trending → trust trend-following signals
REGIME_ADX_RANGING   = 20     # ADX < 20 → ranging → reduce conviction
REGIME_ATR_HIGH_MULT = 2.0    # ATR > 2× avg ATR → high volatility → skip or reduce size
REGIME_SKIP_HIGH_VOL = True   # True = skip entries in high-volatility regime
REGIME_REDUCE_SIZE_RANGING = 0.5  # Position size multiplier in ranging regime (0.5 = half)

# ─────────────────────────────────────────────
# 🏛️ ICT SETTINGS
# ─────────────────────────────────────────────
# ICT_MIN_SCORE: minimum score (out of 100) for ICT to confirm an entry.
#   Raised from 25 to 40 in v4.0. With the enhanced continuous scoring,
#   40 points requires approximately 2-3 distinct conditions to align.
#   Raise to 50 for maximum selectivity. Lower to 30 for more entries.
#
# ICT_SILVER_BULLET_OVERRIDE:
#   When the ICT score reaches this level, it bypasses the Advanced Indicator
#   gate. A very strong ICT setup does not need ADV confirmation.
#   Default 50 = very strong ICT overrides ADV check.

ICT_MIN_SCORE               = 40   # 30m = 40  |  15m = 35 is slightly more permissive
ICT_SILVER_BULLET_OVERRIDE  = 50   # Silver Bullet can override ADV gate at this score

# ── Order Block Strength Scoring ─────────────────────────────────────────
# v4.0 CHANGE: OB scoring is now continuous (0.0 to 1.0) instead of binary.
# The OB contributes up to 18 ICT points scaled by this strength score.
# A weak OB (low volume, no displacement) contributes ~9 points.
# A strong OB (high volume, strong displacement, fresh, respected) contributes ~18.
#
# Score = weighted sum of 4 components (weights must sum to 1.0):
#
# VOLUME_WEIGHT (0.30):
#   Volume at the moment the OB candle formed relative to 20-bar average.
#   High volume = institutional participation at this exact price level.
#   A volume 3x the average scores 1.0 (maximum).
#
# DISPLACEMENT_WEIGHT (0.30):
#   Body size of the candle immediately after the OB relative to avg body.
#   Large displacement = strong institutional intent to move price away.
#   4x average body scores 1.0 (maximum).
#
# RESPECTED_WEIGHT (0.20):
#   How many times price has touched the OB zone and reversed.
#   3+ bounces = full score (1.0). The level is "respected" by the market.
#   This confirms the OB is genuine rather than random.
#
# FRESHNESS_WEIGHT (0.20):
#   How untested/fresh the OB is. First touch = maximum score (1.0).
#   More tests = score decreases. After 5 tests = score approaches 0.
#   Fresh OBs have not yet been exploited by algorithms hunting the level.

ICT_OB_WEIGHT_VOLUME      = 0.30   # Volume at OB formation
ICT_OB_WEIGHT_DISPLACEMENT = 0.30  # Move strength after OB
ICT_OB_WEIGHT_RESPECTED   = 0.20   # Times OB was respected
ICT_OB_WEIGHT_FRESHNESS   = 0.20   # How fresh (untested) the OB is

# ── Liquidity Sweep Confirmation ─────────────────────────────────────────
# v4.0 CHANGE: Sweeps are graded on 4 quality criteria (not just detected/not).
# The sweep adds up to 22 ICT points scaled by quality (0.0 to 1.0).
#
# 4 criteria (each adds 0.25 to quality score):
#   1. Wick extended beyond the liquidity level (confirmed sweep range)
#   2. Candle closed BACK on the other side (institutional rejection)
#   3. Volume at sweep candle was above 20-bar average (real participation)
#   4. The next candle moved in the reversal direction (follow-through)
#
# Full sweep (4/4 criteria): 22 x 1.0 = 22 ICT points
# Weak sweep (1/4 criteria): 22 x 0.25 = 5.5 ICT points
# This parameter is informational for documentation — it's enforced by the score.

# Sweep confirmation — require at least N of 4 criteria
ICT_SWEEP_MIN_CONFIRMATIONS = 3    # (wick-through, close-back, volume-spike, reversal-candle)

# ── FVG Fill Probability  |  FVG Fill Probability ─────────────────────────────────────────────────
# v4.0 CHANGE: FVGs (Fair Value Gaps) are now scored by fill probability.
# Not all FVGs get filled. Research shows:
#   Kill-zone FVG + displacement candle: ~73% fill probability
#   Random FVG:                          ~48% fill probability
#
# The FVG contributes up to 15 ICT points scaled by fill_probability.
# ICT_FVG_KILLZONE_FILL_BONUS adds to the base probability when the
# FVG was formed during a kill-zone session (London or NY open).
# 0.25 = +25% fill probability bonus = base 0.48 becomes 0.73.

ICT_FVG_KILLZONE_FILL_BONUS = 0.25  # Add to fill probability when FVG in kill zone

# ─────────────────────────────────────────────
# ⚙️ BOT BEHAVIOR
# ─────────────────────────────────────────────
POLL_INTERVAL          = 45
TESTNET                = True
LOG_LEVEL              = "INFO"
LOG_FILE               = "bot_live30m.log"
TRADE_HISTORY_FILE     = "trade_history_live30m.csv"

# ─────────────────────────────────────────────────────────────────────────────
# 🚀 MULTIPROCESSING — Parallel Training
# ─────────────────────────────────────────────────────────────────────────────
# Training runs in a background ProcessPoolExecutor, fully decoupled from
# the inference loop. Inference keeps using last saved .pkl — no blocking.
# ── Process Settings ─────────────────────────────────────────────────────────
# MP_TRAINING_WORKERS: parallel ML training workers inside the training process.
#   Set to CPU-count-1. On a 2-core VPS use 1 (training sequential per symbol,
#   still decoupled from inference). On 4-core use 3.
MP_TRAINING_WORKERS     = 2

# MP_TRAINING_BATCH_SIZE: symbols submitted per ProcessPoolExecutor batch.
#   Reduce on low-RAM machines (each worker loads ~400MB model in RAM).
#   4GB VPS: 5-7.  2GB VPS: 3-4.  8GB VPS: 14 (all symbols at once).
MP_TRAINING_BATCH_SIZE  = 4

# MP_SPAWN_METHOD: "spawn" works on all platforms.
#   "fork" is Linux-only and faster but can cause issues with some ML libs.
#   Recommendation: keep "spawn".
MP_SPAWN_METHOD         = "spawn"

# TRAINING_DATA_DIR: where pre-fetched DataFrames are written for the training
#   subprocess to read. Using disk avoids passing large DataFrames through the
#   IPC Queue (which is slow). Created automatically on first run.
TRAINING_DATA_DIR       = "temp_training_data"

# ── API Rate Limiting ─────────────────────────────────────────────────────────
# ALL OHLCV fetching happens sequentially in the main process with a fixed
# delay between each request. Training workers NEVER call the API.
# This completely eliminates 429 errors even with multiprocessing.
#
# API_REQUEST_DELAY: seconds between consecutive fetch_ohlcv() calls.
#   0.8s is safe for most IPs. Increase to 1.5 on shared/VPS IPs.
API_REQUEST_DELAY       = 1.8

# API_MAX_RETRIES: retry attempts on 429 or network timeout.
API_MAX_RETRIES         = 3

# API_RETRY_DELAY: base seconds to wait after a 429 error.
#   Actual wait = API_RETRY_DELAY * attempt (backoff: 12s, 24s, 36s).
API_RETRY_DELAY         = 15.5

# API_INFERENCE_CANDLES: candles fetched per symbol in the inference loop.
#   Keep ≤100 — inference only needs recent price action, not full history.
API_INFERENCE_CANDLES   = 80

# DATA_CACHE_TTL: seconds the in-memory inference cache stays valid.
#   Set slightly below POLL_INTERVAL so each cycle gets fresh data.
DATA_CACHE_TTL          = 30

# DATA_TRAINING_CANDLES: candles per symbol for training data fetch.
#   Must be >= ML_LOOKBACK + 100.
DATA_TRAINING_CANDLES   = 750

# TRAINING_RESULT_CHECK_INTERVAL: how often (seconds) the inference loop
#   polls the result queue to check if new models are ready.
TRAINING_RESULT_CHECK_INTERVAL = 17

# ─────────────────────────────────────────────────────────────────────────────
# 🔌 WEBSOCKET PRICE FEED — ccxt.pro primary, ccxt REST fallback
# ─────────────────────────────────────────────────────────────────────────────
# The price feed runs in a background asyncio loop on a daemon thread.
# It subscribes to live ticker streams for all SYMBOLS via WebSocket.
# The inference loop reads from an in-memory price cache (< 1ms) instead
# of calling REST fetch_ticker() every poll cycle.
#
# FALLBACK CHAIN:
#   1. ccxt.pro watch_tickers()  (WebSocket — real-time, lowest latency)
#   2. ccxt REST fetch_ticker()  (if WS disconnects or errors)
#   3. Last known price cache    (if both fail — prevents crash)

# WS_ENABLED: True = use WebSocket feed. False = REST only (safe fallback).
#   Requires ccxt.pro installed: pip install ccxt[pro]
#   If ccxt.pro is not installed, bot auto-detects and falls back to REST.
WS_ENABLED              = True

# WS_RECONNECT_DELAY: seconds to wait before reconnecting after WS drops.
WS_RECONNECT_DELAY      = 3.0

# WS_MAX_RETRIES: how many WS reconnect attempts before switching to REST mode.
#   Once REST mode is active, the bot periodically tries to reconnect WS.
WS_MAX_RETRIES          = 5

# WS_PRICE_STALE_SECS: if WS price cache is older than this, treat as stale
#   and fall back to REST for that symbol.
WS_PRICE_STALE_SECS     = 10.0

# WS_REST_FALLBACK_DELAY: seconds to wait between REST fetch_ticker() calls
#   when running in REST fallback mode (prevents 429 errors).
WS_REST_FALLBACK_DELAY  = 1.0

# WS_RECONNECT_INTERVAL: seconds between periodic WS reconnect attempts
#   when in REST fallback mode.
WS_RECONNECT_INTERVAL   = 60.0

# ─────────────────────────────────────────────────────────────────────────────
# 📡 ADVANCED INDICATORS (4 analytical modules)
# ─────────────────────────────────────────────────────────────────────────────
# These 4 modules add ~36 extra ML features and contribute to the ADV score.
# Generally, these do not need tuning unless you have specific reasons.

# ── Rolling Segment (ATR-propelled trend line) ────────────────────────────
# Tracks trend direction via an ATR-scaled line that advances each bar.
# Reversal when price moves RS_REVERSE_THRESHOLD x ATR against the trend.
# RS_ATR_LENGTH = 100 is tuned for 30m. Use 200 for 1h+ timeframes.

RS_FAST_LENGTH         = 3
RS_SLOW_LENGTH         = 7       # 30m = 7 on 30m - slightly faster on 15m = 6
RS_ATR_LENGTH          = 100      # 30m = 100  |  15m = 75 - less smoothing needed on 15m
RS_FAST_THRESHOLD      = 1.2     # 30m = 1.2  |  15m = 1.0 - easier fast-mode trigger on 15m  |  Distance in ATR to trigger fast slope mode
RS_REVERSE_THRESHOLD   = 2.5     # 30m = 2.5  |  15m = 2.2 - Was 2.5 — slightly lower for 15m  |  Distance in ATR against trend to flip direction

# ── Volume Surprise (time-of-day volume model) ────────────────────────────
# Compares current volume to historical expected volume at the same time-of-day.
# Detects institutional activity (volume 1.5x+ expected).
# VS_LENGTH=35: 35 same-slot candles on 30m = ~17 days of baseline data.

VS_LENGTH           = 35     # 30m = 35  |  15m = 25 - 25 slots ≈ 12.5 days of 15m history  |  Historical same-slot candles to average
VS_SMOOTH           = 1      # Raw volume (set to 3 for very noisy pairs)
VS_CONSIDER_MINUTES = True   # Include minutes in time key (HH:MM precision)
VS_CONSIDER_HOURS   = True   # Include hours in time key

# ── K-Means Volume Clusters (institutional price zones) ──────────────────
# Groups recent candles into K volume-weighted price clusters.
# Finds Point of Control (POC) — price level with highest traded volume.
# Institutions leave footprints in volume. Price gravitates toward POC.
# KM_LOOKBACK=150 on 30m = ~3 days of data.

KM_LOOKBACK         = 150   # 30m = 150  |  15m = 120 - 120 candles ≈ 30h of 15m data  |  Candles in clustering window (~3 days on 30m)
KM_N_CLUSTERS       = 5     # Number of price clusters (2-10 range)
KM_ITERATIONS       = 50    # K-Means convergence iterations
KM_ROWS_PER_CLUSTER = 20    # Volume-profile bins per cluster for POC finding

# ── Advanced entry gate ───────────────────────────────────────────────────
# Minimum combined score from the 4 advanced modules to allow an entry.
# Can be bypassed by a strong ICT signal (score >= ICT_SILVER_BULLET_OVERRIDE).

# Entry gate — slightly lower than 30m (15m has more setups but fewer are
# as clean as 30m setups, so we don't want to over-filter)
ADV_MIN_SCORE = 20          # 30m = 20  |  15m = 25 

# Internal config dict — passed to add_all_advanced_features(). Do not edit.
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
