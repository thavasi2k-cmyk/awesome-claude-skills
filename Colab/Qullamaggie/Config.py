# Configuration File for Qullamaggie Trading System
# Edit these parameters to customize the strategy

# ============================================================================
# CAPITAL MANAGEMENT
# ============================================================================
STARTING_CAPITAL = 1000000  # ₹10 Lakhs

# How much to risk per trade (as decimal)
# 0.01 = 1%, 0.015 = 1.5%, 0.02 = 2%
RISK_PER_TRADE = 0.015  # 1.5% is conservative, Qullamaggie uses 2-3%

# Maximum number of positions to hold simultaneously
MAX_POSITIONS = 8

# Don't let a single position exceed this % of capital
MAX_POSITION_SIZE_PCT = 0.25  # 25%

# ============================================================================
# TRANSACTION COSTS
# ============================================================================
# Broker commission per side (as decimal)
# Zerodha: ~0.0003 (₹20 or 0.03%, whichever is lower)
# Traditional: ~0.001 to 0.005
COMMISSION_RATE = 0.001  # 0.1% per side

# Expected slippage (market impact + timing)
SLIPPAGE_RATE = 0.002  # 0.2%

# ============================================================================
# STRATEGY PARAMETERS - ENTRY CRITERIA
# ============================================================================
# Minimum 3-month price gain required (as decimal)
# 0.25 = 25%, 0.30 = 30%, 0.40 = 40%
MIN_3MONTH_MOMENTUM = 0.30  # Qullamaggie typically wants 30%+

# Minimum relative volume for entry
# 1.5 = 1.5x average, 2.0 = 2x average
MIN_RELATIVE_VOLUME = 1.8

# How far from 10-day EMA price can be (as decimal)
# -0.02 = 2% below, 0.05 = 5% above
MIN_EMA10_DISTANCE = -0.02  # Can be up to 2% below
MAX_EMA10_DISTANCE = 0.05   # Can be up to 5% above

# Maximum 10-day volatility range (prevents chasing overextended stocks)
# 0.20 = 20% range, 0.30 = 30% range
MAX_10DAY_VOLATILITY = 0.25

# Require EMA alignment (EMA10 > EMA20 > SMA50)?
# True = stricter (fewer signals), False = more permissive
REQUIRE_TREND_ALIGNMENT = True

# ============================================================================
# RISK MANAGEMENT - STOPS AND TARGETS
# ============================================================================
# Stop loss placement (multiplier of ATR)
# 2.0 = 2x ATR, 1.5 = tighter stops, 3.0 = wider stops
STOP_LOSS_ATR_MULTIPLIER = 2.0

# Profit target (multiplier of risk)
# 3.0 = 3:1 risk-reward, 2.0 = 2:1, 4.0 = 4:1
PROFIT_TARGET_MULTIPLIER = 3.0

# After profit target hit, trail stop at:
TRAILING_STOP_EMA = 10  # 10-day EMA

# Maximum holding period (days) before forcing exit
MAX_HOLDING_PERIOD = 30

# ============================================================================
# MARKET REGIME FILTER
# ============================================================================
# Reference index for market regime
MARKET_INDEX = "^NSEI"  # Nifty 50

# Use this SMA for market trend determination
MARKET_TREND_SMA = 200

# Require market to be bullish?
# True = only trade in uptrend, False = trade in all conditions
REQUIRE_BULL_MARKET = True

# If market is bearish but you want to trade, reduce position size:
BEAR_MARKET_POSITION_REDUCTION = 0.5  # 50% smaller positions

# ============================================================================
# SECTOR ROTATION
# ============================================================================
# Maximum stocks per sector (for diversification)
MAX_STOCKS_PER_SECTOR = 2

# Bonus score if sector is strong (3-month return threshold)
STRONG_SECTOR_THRESHOLD = 0.15  # 15%
STRONG_SECTOR_BONUS = 20  # points added to score

# ============================================================================
# SIGNAL SCORING
# ============================================================================
# Base score for BUY signal
BASE_BUY_SCORE = 100

# Bonus points for:
HIGH_VOLUME_THRESHOLD = 3.0  # 3x average volume
HIGH_VOLUME_BONUS = 15

EXTREME_MOMENTUM_THRESHOLD = 0.50  # 50% 3-month move
EXTREME_MOMENTUM_BONUS = 10

# Episodic Pivot criteria
EP_GAP_THRESHOLD = 0.04  # 4% gap up
EP_VOLUME_THRESHOLD = 3.0  # 3x volume
EP_BASE_SCORE = 90

# Building signal criteria
BUILDING_MOMENTUM_THRESHOLD = 0.25  # 25%
BUILDING_VOLUME_THRESHOLD = 1.3  # 1.3x
BUILDING_BASE_SCORE = 60

# ============================================================================
# EXECUTION SETTINGS
# ============================================================================
# Number of parallel downloads (higher = faster but more CPU)
DOWNLOAD_WORKERS = 20

# Scanning period
SCAN_PERIOD = "8mo"  # How much historical data to download

# Minimum number of trading days required
MIN_TRADING_DAYS = 80

# ============================================================================
# BACKTEST SETTINGS
# ============================================================================
# Backtest period
BACKTEST_MONTHS = 6  # Look back 6 months

# Exit simulation method
# "CONSERVATIVE" = assume stop hits more often
# "REALISTIC" = balance between stops and targets
# "OPTIMISTIC" = assume targets hit more often
BACKTEST_EXIT_MODE = "REALISTIC"

# ============================================================================
# DISPLAY SETTINGS
# ============================================================================
# Show these columns in output
DISPLAY_COLUMNS = [
    'Symbol', 'Price', 'Stop', 'Shares', 'Position_Value',
    'Risk%', 'Sector', 'Score', 'Status'
]

# Color output?
USE_COLORS = True

# Verbosity level (1-3)
# 1 = Minimal, 2 = Normal, 3 = Detailed
VERBOSITY = 2

# ============================================================================
# NOTES FOR TUNING
# ============================================================================
"""
CONSERVATIVE SETTINGS (Lower risk, fewer trades):
- RISK_PER_TRADE = 0.01
- MIN_3MONTH_MOMENTUM = 0.40
- MIN_RELATIVE_VOLUME = 2.5
- MAX_POSITIONS = 5

AGGRESSIVE SETTINGS (Higher risk, more trades):
- RISK_PER_TRADE = 0.025
- MIN_3MONTH_MOMENTUM = 0.25
- MIN_RELATIVE_VOLUME = 1.5
- MAX_POSITIONS = 12

QULLAMAGGIE BASELINE (His actual approach):
- RISK_PER_TRADE = 0.02 to 0.03
- MIN_3MONTH_MOMENTUM = 0.30
- MIN_RELATIVE_VOLUME = 1.5 to 2.0
- Focuses on leading stocks in leading sectors
- Very active trader (20-30+ positions)

FOR INDIAN MARKET SPECIFICS:
- Consider higher commission rates if not using discount broker
- Increase slippage for less liquid stocks
- Market regime filter is CRITICAL (India more volatile than US)
- Sector rotation stronger in India (focus on leaders)
"""

# ============================================================================
# SECTOR DEFINITIONS (Customize for your universe)
# ============================================================================
CUSTOM_SECTORS = {
    "IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM", "LTIM", "COFORGE", "PERSISTENT", "MPHASIS"],
    "BANK": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANDHANBNK"],
    "AUTO": ["MARUTI", "TATAMOTORS", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "ASHOKLEY"],
    "PHARMA": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP", "BIOCON", "ALKEM"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR", "MARICO", "TATACONSUM"],
    "ENERGY": ["RELIANCE", "ONGC", "BPCL", "IOC", "ADANIGREEN", "NTPC", "POWERGRID"],
    "METAL": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "NATIONALUM", "HINDZINC", "NMDC"],
    "INFRA": ["LT", "ADANIPORTS", "CUMMINSIND", "ABB", "SIEMENS", "BHARTIARTL", "ULTRACEMCO"],
    "FINANCE": ["BAJFINANCE", "BAJAJFINSV", "HDFCLIFE", "SBILIFE", "ICICIGI", "HDFCAMC"],
    "CONSUMER": ["TITAN", "DMART", "PIDILITIND", "HAVELLS", "VOLTAS", "CROMPTON"]
}

# Fallback stocks if CSV download fails
FALLBACK_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS"
]

# ============================================================================
# ALERTS & NOTIFICATIONS (Future enhancement)
# ============================================================================
# Send email alerts?
EMAIL_ALERTS = False
EMAIL_ADDRESS = "your_email@example.com"

# Send Telegram alerts?
TELEGRAM_ALERTS = False
TELEGRAM_BOT_TOKEN = "your_bot_token"
TELEGRAM_CHAT_ID = "your_chat_id"

# Alert conditions
ALERT_ON_BUY_SIGNAL = True
ALERT_ON_EP_SIGNAL = True
ALERT_ON_STOP_HIT = True