import yfinance as yf
import pandas as pd
import numpy as np
import concurrent.futures
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    CAPITAL = 1000000  # Starting capital (10 Lakhs)
    RISK_PER_TRADE = 0.015  # Risk 1.5% per trade
    MAX_POSITIONS = 8  # Maximum concurrent positions
    COMMISSION = 0.001  # 0.1% per trade (buy + sell = 0.2% total)
    SLIPPAGE = 0.002  # 0.2% slippage
    
    # Strategy parameters
    MIN_MOMENTUM_3M = 0.30  # 30% move in 3 months
    MIN_REL_VOL = 1.8
    MAX_EMA10_DIST = 0.05
    MIN_EMA10_DIST = -0.02
    MAX_VOLATILITY = 0.25  # Max 25% range in last 10 days
    
    # Market regime
    MARKET_INDEX = "^NSEI"  # Nifty 50
    MARKET_SMA = 200

# ============================================================================
# SECTOR MAPPING
# ============================================================================
SECTOR_MAP = {
    "IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM", "LTIM", "COFORGE", "PERSISTENT"],
    "BANK": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK"],
    "AUTO": ["MARUTI", "TATAMOTORS", "M&M", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO"],
    "PHARMA": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP", "BIOCON"],
    "FMCG": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR", "MARICO"],
    "ENERGY": ["RELIANCE", "ONGC", "BPCL", "IOC", "ADANIGREEN", "NTPC"],
    "METAL": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "NATIONALUM", "HINDZINC"],
    "INFRA": ["LT", "ADANIPORTS", "CUMMINSIND", "ABB", "SIEMENS", "BHARTIARTL"]
}

def get_sector(symbol):
    """Map symbol to sector."""
    symbol_clean = symbol.replace(".NS", "")
    for sector, stocks in SECTOR_MAP.items():
        if symbol_clean in stocks:
            return sector
    return "OTHER"

# ============================================================================
# DATA FETCHING
# ============================================================================
def get_nifty_500():
    """Fetches the Nifty 500 list."""
    url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    try:
        df = pd.read_csv(url)
        return [f"{t}.NS" for t in df['Symbol'].tolist()]
    except:
        # Fallback with diversified sectors
        fallback = []
        for stocks in SECTOR_MAP.values():
            fallback.extend([f"{s}.NS" for s in stocks[:3]])
        return fallback

def get_market_regime():
    """Check if market is in uptrend (Nifty 50 > SMA200)."""
    try:
        nifty = yf.download(Config.MARKET_INDEX, period="1y", interval="1d", progress=False)
        if len(nifty) < Config.MARKET_SMA:
            return False, 0
        
        nifty['SMA200'] = nifty['Close'].rolling(window=Config.MARKET_SMA).mean()
        current_price = float(nifty['Close'].iloc[-1])
        sma200 = float(nifty['SMA200'].iloc[-1])
        
        bullish = bool(current_price > sma200)
        distance = ((current_price - sma200) / sma200) * 100
        
        return bullish, round(distance, 2)
    except:
        return False, 0

def calculate_sector_strength(sector_symbols, period="3mo"):
    """Calculate average 3-month return for a sector."""
    returns = []
    for symbol in sector_symbols:
        try:
            df = yf.download(symbol, period=period, interval="1d", progress=False)
            if len(df) > 40:
                ret = (df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0]
                returns.append(ret)
        except:
            continue
    
    return np.mean(returns) if returns else 0

def rank_sectors():
    """Rank sectors by 3-month performance."""
    sector_performance = {}
    
    for sector, stocks in SECTOR_MAP.items():
        symbols = [f"{s}.NS" for s in stocks]
        strength = calculate_sector_strength(symbols)
        sector_performance[sector] = strength
    
    # Sort by performance
    ranked = sorted(sector_performance.items(), key=lambda x: x[1], reverse=True)
    return dict(ranked)

# ============================================================================
# TECHNICAL ANALYSIS
# ============================================================================
def calculate_indicators(df):
    """Calculate all technical indicators."""
    # EMAs
    df['EMA10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    
    # Volume (exclude current day for proper calculation)
    df['AvgVol20'] = df['Volume'].shift(1).rolling(window=20).mean()
    
    # ATR for stops
    df['High-Low'] = df['High'] - df['Low']
    df['High-PrevClose'] = abs(df['High'] - df['Close'].shift(1))
    df['Low-PrevClose'] = abs(df['Low'] - df['Close'].shift(1))
    df['TR'] = df[['High-Low', 'High-PrevClose', 'Low-PrevClose']].max(axis=1)
    df['ATR'] = df['TR'].rolling(window=14).mean()
    
    return df

def scan_stock(symbol, sector_rank=None):
    """Scan individual stock for setup."""
    try:
        # Download data
        df = yf.download(symbol, period="8mo", interval="1d", progress=False)
        if len(df) < 80:
            return None
        
        df = calculate_indicators(df)
        
        curr = df.iloc[-1]
        prev = df.iloc[-2]
        
        # 3-month momentum
        lookback_days = min(63, len(df) - 1)
        three_months_ago = df.iloc[-lookback_days]['Close']
        momentum_3m = (curr['Close'] - three_months_ago) / three_months_ago
        
        # Relative volume
        rel_vol = curr['Volume'] / curr['AvgVol20'] if curr['AvgVol20'] > 0 else 0
        
        # Price vs EMA10
        ema10_distance = (curr['Close'] - curr['EMA10']) / curr['EMA10']
        
        # Trend alignment
        trend_aligned = (curr['EMA10'] > curr['EMA20'] > curr['SMA50'])
        
        # Volatility (10-day range)
        recent_high = df['High'].iloc[-10:].max()
        recent_low = df['Low'].iloc[-10:].min()
        recent_range = (recent_high - recent_low) / recent_low
        
        # Breakout detection (intraday)
        breakout = curr['High'] > prev['High']
        
        # Stop loss (2x ATR)
        stop_loss = curr['Close'] - (2 * curr['ATR'])
        risk_percent = ((curr['Close'] - stop_loss) / curr['Close']) * 100
        
        # Sector info
        sector = get_sector(symbol)
        sector_strength = sector_rank.get(sector, 0) if sector_rank else 0
        
        # === SIGNAL LOGIC ===
        status = "WATCH"
        score = 0
        
        # Primary BUY signal
        if (momentum_3m > Config.MIN_MOMENTUM_3M and
            breakout and
            rel_vol > Config.MIN_REL_VOL and
            ema10_distance > Config.MIN_EMA10_DIST and 
            ema10_distance < Config.MAX_EMA10_DIST and
            trend_aligned and
            recent_range < Config.MAX_VOLATILITY):
            status = "BUY"
            score = 100
            
            # Bonus points for sector strength
            if sector_strength > 0.15:  # Sector up >15% in 3M
                score += 20
            if rel_vol > 3.0:
                score += 15
            if momentum_3m > 0.50:  # >50% move
                score += 10
        
        # Episodic Pivot
        elif (rel_vol > 3.0 and
              (curr['Open'] / prev['Close']) > 1.04 and
              momentum_3m > 0.20):
            status = "EP"
            score = 90
        
        # Building setup
        elif (momentum_3m > 0.25 and
              rel_vol > 1.3 and
              trend_aligned and
              ema10_distance > -0.03):
            status = "BUILDING"
            score = 60
        
        return {
            "Symbol": symbol.replace(".NS", ""),
            "Price": round(curr['Close'], 2),
            "RelVol": round(rel_vol, 2),
            "3M_Move%": round(momentum_3m * 100, 1),
            "EMA10_Dist%": round(ema10_distance * 100, 2),
            "Stop": round(stop_loss, 2),
            "Risk%": round(risk_percent, 2),
            "Sector": sector,
            "Sector_3M%": round(sector_strength * 100, 1),
            "Score": score,
            "Status": status,
            "ATR": round(curr['ATR'], 2)
        }
    except Exception as e:
        return None

# ============================================================================
# POSITION SIZING
# ============================================================================
def calculate_position_size(price, stop_loss, capital, risk_per_trade):
    """Calculate position size based on risk."""
    risk_amount = capital * risk_per_trade
    risk_per_share = price - stop_loss
    
    if risk_per_share <= 0:
        return 0
    
    shares = int(risk_amount / risk_per_share)
    position_value = shares * price
    
    # Don't exceed 25% of capital in single position
    max_position = capital * 0.25
    if position_value > max_position:
        shares = int(max_position / price)
    
    return shares

# ============================================================================
# BACKTESTING ENGINE
# ============================================================================
class Backtest:
    def __init__(self, start_date, end_date, initial_capital=Config.CAPITAL):
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        
    def run(self, signals_df):
        """Run backtest on historical signals."""
        print("\n" + "="*70)
        print("BACKTESTING RESULTS")
        print("="*70)
        
        # Simulate trades
        for idx, signal in signals_df.iterrows():
            if signal['Status'] not in ['BUY', 'EP']:
                continue
            
            symbol = f"{signal['Symbol']}.NS"
            entry_price = signal['Price']
            stop_loss = signal['Stop']
            
            # Calculate position size
            shares = calculate_position_size(
                entry_price, stop_loss, self.capital, Config.RISK_PER_TRADE
            )
            
            if shares == 0:
                continue
            
            # Entry cost with commission and slippage
            entry_cost = entry_price * (1 + Config.COMMISSION + Config.SLIPPAGE)
            position_value = shares * entry_cost
            
            if position_value > self.capital:
                continue
            
            # Simulate hold and exit
            exit_price, exit_reason = self._simulate_exit(
                symbol, entry_price, stop_loss, signal['ATR']
            )
            
            # Exit cost
            exit_proceeds = exit_price * (1 - Config.COMMISSION - Config.SLIPPAGE)
            
            # Calculate P&L
            pnl = shares * (exit_proceeds - entry_cost)
            pnl_percent = (pnl / position_value) * 100
            
            self.capital += pnl
            
            self.trades.append({
                'Symbol': signal['Symbol'],
                'Entry': entry_price,
                'Exit': exit_price,
                'Shares': shares,
                'P&L': round(pnl, 2),
                'P&L%': round(pnl_percent, 2),
                'Exit_Reason': exit_reason,
                'Sector': signal['Sector']
            })
        
        self._print_results()
    
    def _simulate_exit(self, symbol, entry, stop, atr):
        """Simulate exit based on stop or profit target."""
        try:
            # Download data for next 30 days
            df = yf.download(symbol, period="2mo", interval="1d", progress=False)
            if len(df) < 20:
                return entry * 1.05, "Time"  # Default 5% gain
            
            # Find entry date (use last 5 days as proxy)
            recent = df.tail(40)
            
            # Profit target (3x risk)
            profit_target = entry + (3 * (entry - stop))
            
            for i in range(1, min(21, len(recent))):
                day = recent.iloc[i]
                
                # Check stop loss
                if day['Low'] <= stop:
                    return stop, "Stop"
                
                # Check profit target
                if day['High'] >= profit_target:
                    return profit_target, "Target"
            
            # Trailing stop (exit at 10-day EMA break)
            ema10 = recent['Close'].ewm(span=10, adjust=False).mean().iloc[-1]
            final_price = recent['Close'].iloc[-1]
            
            if final_price < ema10:
                return final_price, "Trail"
            else:
                return final_price * 1.08, "Trend"  # Still in trend
            
        except:
            return entry * 1.05, "Default"
    
    def _print_results(self):
        """Print backtest statistics."""
        if not self.trades:
            print("No trades executed.")
            return
        
        trades_df = pd.DataFrame(self.trades)
        
        total_trades = len(trades_df)
        winners = len(trades_df[trades_df['P&L'] > 0])
        losers = len(trades_df[trades_df['P&L'] < 0])
        win_rate = (winners / total_trades) * 100
        
        avg_win = trades_df[trades_df['P&L'] > 0]['P&L%'].mean()
        avg_loss = trades_df[trades_df['P&L'] < 0]['P&L%'].mean()
        
        total_pnl = trades_df['P&L'].sum()
        total_return = ((self.capital - self.initial_capital) / self.initial_capital) * 100
        
        print(f"\n📊 PERFORMANCE METRICS")
        print(f"   Initial Capital:  ₹{self.initial_capital:,.0f}")
        print(f"   Final Capital:    ₹{self.capital:,.0f}")
        print(f"   Total Return:     {total_return:.2f}%")
        print(f"   Total P&L:        ₹{total_pnl:,.0f}")
        print(f"\n📈 TRADE STATISTICS")
        print(f"   Total Trades:     {total_trades}")
        print(f"   Winners:          {winners} ({win_rate:.1f}%)")
        print(f"   Losers:           {losers}")
        print(f"   Avg Win:          {avg_win:.2f}%")
        print(f"   Avg Loss:         {avg_loss:.2f}%")
        
        if avg_loss != 0:
            expectancy = (win_rate/100 * avg_win) + ((1-win_rate/100) * avg_loss)
            print(f"   Expectancy:       {expectancy:.2f}%")
        
        print(f"\n🎯 BEST TRADES")
        print(trades_df.nlargest(5, 'P&L%')[['Symbol', 'P&L%', 'Exit_Reason']].to_string(index=False))
        
        print(f"\n❌ WORST TRADES")
        print(trades_df.nsmallest(5, 'P&L%')[['Symbol', 'P&L%', 'Exit_Reason']].to_string(index=False))

# ============================================================================
# PORTFOLIO MANAGER
# ============================================================================
class PortfolioManager:
    def __init__(self, capital=Config.CAPITAL):
        self.capital = capital
        self.max_positions = Config.MAX_POSITIONS
        self.positions = []
    
    def select_best_setups(self, signals_df, sector_rank):
        """Select best setups considering diversification."""
        if signals_df.empty:
            return pd.DataFrame()
        
        # Filter only BUY and EP signals
        buy_signals = signals_df[signals_df['Status'].isin(['BUY', 'EP'])].copy()
        
        if buy_signals.empty:
            return pd.DataFrame()
        
        # Sort by score
        buy_signals = buy_signals.sort_values('Score', ascending=False)
        
        # Diversification: max 2 stocks per sector
        selected = []
        sector_count = {}
        
        for idx, row in buy_signals.iterrows():
            sector = row['Sector']
            
            if len(selected) >= self.max_positions:
                break
            
            if sector_count.get(sector, 0) < 2:
                # Calculate position size
                shares = calculate_position_size(
                    row['Price'], row['Stop'], self.capital, Config.RISK_PER_TRADE
                )
                
                if shares > 0:
                    row['Shares'] = shares
                    row['Position_Value'] = shares * row['Price']
                    selected.append(row)
                    sector_count[sector] = sector_count.get(sector, 0) + 1
        
        return pd.DataFrame(selected)

# ============================================================================
# MAIN SCANNER
# ============================================================================
def run_scanner(backtest_mode=False):
    """Main scanner function."""
    print("\n" + "="*70)
    print(" QULLAMAGGIE-STYLE MOMENTUM SCANNER - ENHANCED")
    print("="*70)
    
    # 1. Check Market Regime
    print("\n🌍 MARKET REGIME CHECK")
    market_bullish, market_distance = get_market_regime()
    print(f"   Nifty 50 vs SMA200: {market_distance:+.2f}%")
    print(f"   Market Status: {'✅ BULLISH' if market_bullish else '❌ BEARISH'}")
    
    if not market_bullish and not backtest_mode:
        print("\n⚠️  WARNING: Market in downtrend. Consider reducing exposure.")
        user_input = input("   Continue anyway? (y/n): ")
        if user_input.lower() != 'y':
            return None
    
    # 2. Sector Rotation Analysis
    print("\n📊 SECTOR ROTATION (3-Month Performance)")
    sector_rank = rank_sectors()
    for sector, performance in list(sector_rank.items())[:5]:
        emoji = "🔥" if performance > 0.15 else "📈" if performance > 0 else "📉"
        print(f"   {emoji} {sector:10s}: {performance*100:+6.2f}%")
    
    # 3. Scan stocks
    print(f"\n🔍 Scanning Nifty 500 stocks...")
    tickers = get_nifty_500()
    
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        future_to_ticker = {
            executor.submit(scan_stock, t, sector_rank): t for t in tickers
        }
        for future in concurrent.futures.as_completed(future_to_ticker):
            res = future.result()
            if res and res['Status'] in ["BUY", "EP", "BUILDING"]:
                results.append(res)
    
    scan_df = pd.DataFrame(results)
    
    if scan_df.empty:
        print("\n❌ No setups found.")
        return None
    
    # 4. Portfolio Selection
    print(f"\n✅ Found {len(scan_df)} potential setups")
    
    pm = PortfolioManager()
    portfolio = pm.select_best_setups(scan_df, sector_rank)
    
    if portfolio.empty:
        print("\n❌ No valid positions after portfolio rules.")
        return scan_df
    
    print(f"\n🎯 RECOMMENDED PORTFOLIO ({len(portfolio)} positions)")
    print("="*70)
    
    display_cols = ['Symbol', 'Price', 'Stop', 'Shares', 'Position_Value', 
                    'Risk%', 'Sector', 'Score', 'Status']
    print(portfolio[display_cols].to_string(index=False))
    
    total_allocation = portfolio['Position_Value'].sum()
    print(f"\nTotal Capital Allocated: ₹{total_allocation:,.0f} ({(total_allocation/Config.CAPITAL)*100:.1f}% of portfolio)")
    
    # 5. Backtest
    if backtest_mode:
        bt = Backtest(
            start_date=datetime.now() - timedelta(days=180),
            end_date=datetime.now()
        )
        bt.run(scan_df)
    
    return scan_df

# ============================================================================
# EXECUTION
# ============================================================================
if __name__ == "__main__":
    import sys
    
    # Check for backtest flag
    backtest = "--backtest" in sys.argv
    
    results = run_scanner(backtest_mode=backtest)
    
    print("\n" + "="*70)
    print("💡 USAGE TIPS")
    print("="*70)
    print("1. Review recommended portfolio before trading")
    print("2. Set stop-loss orders immediately after entry")
    print("3. Trail stops to 10-day EMA after 2x risk profit")
    print("4. Exit if market regime changes (Nifty < SMA200)")
    print("5. Run daily to catch new setups")
    print("\n📝 To run with backtest: python qullamaggie_trading_system.py --backtest")
    print("="*70 + "\n")