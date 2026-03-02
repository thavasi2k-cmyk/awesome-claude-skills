"""
5-STAR TRADING SYSTEM - NSE STOCK ANALYZER
==========================================
Developed by: Senior Python Developer & Stock Analyst
Purpose: Identify high-probability buy setups based on institutional-grade criteria

"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class FiveStarTradingSystem:
    """
    Advanced Trading System implementing institutional-grade stock analysis
    """
    
    def __init__(self):
        self.nifty_data = None
        self.min_liquidity = 1000000  # Minimum daily volume
        
    def fetch_stock_data(self, symbol, period='6mo'):
        """Fetch historical data from Yahoo Finance for NSE stocks"""
        try:
            ticker = f"{symbol}.NS"
            stock = yf.Ticker(ticker)
            data = stock.history(period=period)
            
            if data.empty:
                return None
            
            # Calculate technical indicators
            data['MA20'] = data['Close'].rolling(window=20).mean()
            data['MA50'] = data['Close'].rolling(window=50).mean()
            data['Volume_MA'] = data['Volume'].rolling(window=20).mean()
            
            return data
        except Exception as e:
            print(f"Error fetching {symbol}: {str(e)}")
            return None
    
    def fetch_nifty_data(self):
        """Fetch Nifty 50 index data for relative strength calculation"""
        try:
            nifty = yf.Ticker("^NSEI")
            self.nifty_data = nifty.history(period='6mo')
            return True
        except:
            return False
    
    # ================== STAR 1: TREND ALIGNMENT ==================
    def check_trend_alignment(self, data):
        """
        Star 1: Price above MA20 & MA50, all MAs rising
        Returns: (score, details)
        """
        if data is None or len(data) < 50:
            return 0, "Insufficient data"
        
        latest = data.iloc[-1]
        prev_20 = data.iloc[-20]
        
        score = 0
        details = []
        
        # Check if price is above MA20 and MA50
        if latest['Close'] > latest['MA20']:
            score += 0.3
            details.append("✓ Price > MA20")
        else:
            details.append("✗ Price < MA20")
            
        if latest['Close'] > latest['MA50']:
            score += 0.3
            details.append("✓ Price > MA50")
        else:
            details.append("✗ Price < MA50")
        
        # Check if MAs are rising
        if latest['MA20'] > prev_20['MA20']:
            score += 0.2
            details.append("✓ MA20 Rising")
        else:
            details.append("✗ MA20 Falling")
            
        if latest['MA50'] > data.iloc[-50]['MA50']:
            score += 0.2
            details.append("✓ MA50 Rising")
        else:
            details.append("✗ MA50 Falling")
        
        return score, " | ".join(details)
    
    # ================== STAR 2: FUNDAMENTALS ==================
    def check_fundamentals(self, symbol):
        """
        Star 2: EPS growth >50% or Sales growth >20%
        Returns: (score, details)
        """
        try:
            ticker = f"{symbol}.NS"
            stock = yf.Ticker(ticker)
            
            # Get financial data
            info = stock.info
            
            score = 0
            details = []
            
            # Check earnings growth
            earnings_growth = info.get('earningsGrowth', 0)
            if earnings_growth and earnings_growth > 0.5:
                score += 0.5
                details.append(f"✓ EPS Growth: {earnings_growth*100:.1f}%")
            elif earnings_growth:
                details.append(f"○ EPS Growth: {earnings_growth*100:.1f}%")
            else:
                details.append("○ EPS data N/A")
            
            # Check revenue growth
            revenue_growth = info.get('revenueGrowth', 0)
            if revenue_growth and revenue_growth > 0.2:
                score += 0.5
                details.append(f"✓ Revenue Growth: {revenue_growth*100:.1f}%")
            elif revenue_growth:
                details.append(f"○ Revenue Growth: {revenue_growth*100:.1f}%")
            else:
                details.append("○ Revenue data N/A")
            
            # If no fundamental data, give neutral score
            if not details:
                return 0.3, "Fundamental data unavailable"
            
            return score, " | ".join(details)
            
        except Exception as e:
            return 0.3, f"Fundamental check failed"
    
    # ================== STAR 3: TECHNICAL STRUCTURE ==================
    def check_technical_structure(self, data):
        """
        Star 3: VCP, Tight bases, Volatility contraction
        Returns: (score, details)
        """
        if data is None or len(data) < 50:
            return 0, "Insufficient data"
        
        score = 0
        details = []
        
        # Calculate volatility contraction
        recent_volatility = data['Close'].iloc[-10:].std()
        older_volatility = data['Close'].iloc[-30:-10].std()
        
        if recent_volatility < older_volatility * 0.7:
            score += 0.4
            details.append("✓ Volatility Contracting")
        else:
            details.append("○ Normal Volatility")
        
        # Check for tight price range (base formation)
        recent_high = data['High'].iloc[-20:].max()
        recent_low = data['Low'].iloc[-20:].min()
        price_range = (recent_high - recent_low) / recent_low
        
        if price_range < 0.15:  # Less than 15% range
            score += 0.3
            details.append(f"✓ Tight Base ({price_range*100:.1f}%)")
        elif price_range < 0.25:
            score += 0.15
            details.append(f"○ Moderate Base ({price_range*100:.1f}%)")
        else:
            details.append(f"✗ Wide Range ({price_range*100:.1f}%)")
        
        # Check for higher lows (accumulation pattern)
        lows = data['Low'].iloc[-20:].values
        higher_lows = sum([lows[i] > lows[i-5] for i in range(5, len(lows))]) > len(lows)//2
        
        if higher_lows:
            score += 0.3
            details.append("✓ Higher Lows Pattern")
        
        return score, " | ".join(details)
    
    # ================== STAR 4: RELATIVE STRENGTH ==================
    def check_relative_strength(self, data, symbol):
        """
        Star 4: Stock outperforming market (RS behavior)
        Returns: (score, details)
        """
        if data is None or self.nifty_data is None or len(data) < 50:
            return 0.5, "RS Check Skipped"
        
        # Calculate returns
        stock_return_1m = (data['Close'].iloc[-1] / data['Close'].iloc[-20] - 1) * 100
        stock_return_3m = (data['Close'].iloc[-1] / data['Close'].iloc[-60] - 1) * 100
        
        nifty_return_1m = (self.nifty_data['Close'].iloc[-1] / self.nifty_data['Close'].iloc[-20] - 1) * 100
        nifty_return_3m = (self.nifty_data['Close'].iloc[-1] / self.nifty_data['Close'].iloc[-60] - 1) * 100
        
        score = 0
        details = []
        
        # 1-month RS
        if stock_return_1m > nifty_return_1m + 5:
            score += 0.5
            details.append(f"✓ 1M RS: Stock {stock_return_1m:.1f}% vs Nifty {nifty_return_1m:.1f}%")
        elif stock_return_1m > nifty_return_1m:
            score += 0.25
            details.append(f"○ 1M RS: Stock {stock_return_1m:.1f}% vs Nifty {nifty_return_1m:.1f}%")
        else:
            details.append(f"✗ 1M RS: Stock {stock_return_1m:.1f}% vs Nifty {nifty_return_1m:.1f}%")
        
        # 3-month RS
        if stock_return_3m > nifty_return_3m + 10:
            score += 0.5
            details.append(f"✓ 3M RS: Stock {stock_return_3m:.1f}% vs Nifty {nifty_return_3m:.1f}%")
        elif stock_return_3m > nifty_return_3m:
            score += 0.25
            details.append(f"○ 3M RS: Stock {stock_return_3m:.1f}% vs Nifty {nifty_return_3m:.1f}%")
        
        return score, " | ".join(details)
    
    # ================== STAR 5: VOLUME CONFIRMATION ==================
    def check_volume_confirmation(self, data):
        """
        Star 5: Multiple 2x average volume spikes on up days
        Returns: (score, details)
        """
        if data is None or len(data) < 50:
            return 0, "Insufficient data"
        
        score = 0
        details = []
        
        # Look at last 20 days
        recent_data = data.iloc[-20:]
        
        # Count 2x volume spikes on up days
        volume_spikes = 0
        up_day_volume_spikes = 0
        
        for i in range(len(recent_data)):
            if recent_data['Volume'].iloc[i] > recent_data['Volume_MA'].iloc[i] * 2:
                volume_spikes += 1
                if recent_data['Close'].iloc[i] > recent_data['Open'].iloc[i]:
                    up_day_volume_spikes += 1
        
        if up_day_volume_spikes >= 3:
            score += 0.6
            details.append(f"✓ {up_day_volume_spikes} Volume Spikes on Up Days")
        elif up_day_volume_spikes >= 2:
            score += 0.4
            details.append(f"○ {up_day_volume_spikes} Volume Spikes on Up Days")
        else:
            details.append(f"✗ Only {up_day_volume_spikes} Volume Spike(s)")
        
        # Check recent volume trend
        recent_avg_vol = recent_data['Volume'].mean()
        older_avg_vol = data.iloc[-40:-20]['Volume'].mean()
        
        if recent_avg_vol > older_avg_vol * 1.3:
            score += 0.4
            details.append("✓ Increasing Volume Trend")
        
        return score, " | ".join(details)
    
    # ================== STAR 6: RISK FILTER ==================
    def check_market_direction(self):
        """
        Star 6: Market direction check (Nifty trend)
        Returns: (score, details)
        """
        if self.nifty_data is None:
            return 0.5, "Market check skipped"
        
        latest = self.nifty_data.iloc[-1]
        
        # Calculate Nifty MAs
        nifty_ma20 = self.nifty_data['Close'].rolling(window=20).mean().iloc[-1]
        nifty_ma50 = self.nifty_data['Close'].rolling(window=50).mean().iloc[-1]
        
        score = 0
        details = []
        
        if latest['Close'] > nifty_ma20 and latest['Close'] > nifty_ma50:
            score = 1.0
            details.append("✓ Market in Uptrend")
        elif latest['Close'] > nifty_ma20:
            score = 0.6
            details.append("○ Market Above MA20")
        else:
            score = 0.3
            details.append("✗ Market Choppy/Down")
        
        return score, " | ".join(details)
    
    # ================== STAR 7: LIQUIDITY CHECK ==================
    def check_liquidity(self, data):
        """
        Star 7: Liquidity rules - minimum volume requirements
        Returns: (score, details)
        """
        if data is None:
            return 0, "No data"
        
        avg_volume = data['Volume'].mean()
        latest_volume = data['Volume'].iloc[-1]
        
        score = 0
        details = []
        
        if avg_volume > self.min_liquidity:
            score = 1.0
            details.append(f"✓ Liquid Stock (Avg Vol: {avg_volume/1000000:.2f}M)")
        elif avg_volume > self.min_liquidity * 0.5:
            score = 0.6
            details.append(f"○ Moderate Liquidity (Avg Vol: {avg_volume/1000000:.2f}M)")
        else:
            details.append(f"✗ Low Liquidity (Avg Vol: {avg_volume/1000000:.2f}M)")
        
        return score, " | ".join(details)
    
    # ================== ANALYSIS FUNCTIONS ==================
    def calculate_buy_price_and_stop(self, data):
        """Calculate optimal buy price and stop loss using VTR method"""
        if data is None or len(data) < 20:
            return None, None
        
        latest_close = data['Close'].iloc[-1]
        recent_high = data['High'].iloc[-20:].max()
        recent_low = data['Low'].iloc[-20:].min()
        
        # Buy price: Near recent resistance or current price
        buy_price = min(latest_close * 1.02, recent_high)
        
        # VTR Stop Loss: Below recent consolidation low
        # Typically 7-8% below buy price or below key support
        support_level = recent_low
        stop_loss = max(support_level * 0.98, buy_price * 0.92)
        
        return round(buy_price, 2), round(stop_loss, 2)
    
    def analyze_stock(self, symbol):
        """
        Complete 5-star analysis of a stock
        Returns: Dictionary with all metrics
        """
        print(f"\nAnalyzing {symbol}...")
        
        # Fetch data
        data = self.fetch_stock_data(symbol)
        if data is None:
            return None
        
        # Run all checks
        star1_score, star1_details = self.check_trend_alignment(data)
        star2_score, star2_details = self.check_fundamentals(symbol)
        star3_score, star3_details = self.check_technical_structure(data)
        star4_score, star4_details = self.check_relative_strength(data, symbol)
        star5_score, star5_details = self.check_volume_confirmation(data)
        star6_score, star6_details = self.check_market_direction()
        star7_score, star7_details = self.check_liquidity(data)
        
        # Calculate total score (out of 5 stars)
        total_score = (star1_score + star2_score + star3_score + 
                      star4_score + star5_score + star6_score + star7_score) / 7 * 5
        
        # Calculate probability (0-100%)
        probability = min(total_score * 20, 100)
        
        # Determine rating
        if total_score >= 4.0:
            rating = "STRONG BUY"
        elif total_score >= 3.0:
            rating = "BUY"
        elif total_score >= 2.0:
            rating = "HOLD"
        else:
            rating = "SKIP"
        
        # Calculate buy price and stop loss
        buy_price, stop_loss = self.calculate_buy_price_and_stop(data)
        
        return {
            'Symbol': symbol,
            'Rating': rating,
            'Score': round(total_score, 2),
            'Probability': f"{round(probability, 1)}%",
            'Buy Price': buy_price,
            'Stop Loss': stop_loss,
            'Current Price': round(data['Close'].iloc[-1], 2),
            'Risk %': round((buy_price - stop_loss) / buy_price * 100, 2) if buy_price and stop_loss else None,
            'Star1_Trend': round(star1_score, 2),
            'Star2_Fundamentals': round(star2_score, 2),
            'Star3_Structure': round(star3_score, 2),
            'Star4_RS': round(star4_score, 2),
            'Star5_Volume': round(star5_score, 2),
            'Star6_Market': round(star6_score, 2),
            'Star7_Liquidity': round(star7_score, 2),
            'Details': {
                'Trend': star1_details,
                'Fundamentals': star2_details,
                'Structure': star3_details,
                'RS': star4_details,
                'Volume': star5_details,
                'Market': star6_details,
                'Liquidity': star7_details
            }
        }
    
    def scan_stocks(self, stock_list):
        """
        Scan multiple stocks and return sorted results
        """
        print("=" * 80)
        print("5-STAR TRADING SYSTEM - NSE STOCK SCANNER")
        print("=" * 80)
        
        # Fetch Nifty data first
        print("\nFetching Nifty 50 data for RS calculation...")
        self.fetch_nifty_data()
        
        results = []
        
        for symbol in stock_list:
            result = self.analyze_stock(symbol)
            if result:
                results.append(result)
        
        # Sort by score
        results.sort(key=lambda x: x['Score'], reverse=True)
        
        return results
    
    def display_results(self, results):
        """Display results in a formatted table"""
        
        if not results:
            print("\n❌ No results to display")
            return
        
        # Create DataFrame for main results
        df = pd.DataFrame(results)
        
        # Select columns for display
        display_cols = ['Symbol', 'Rating', 'Score', 'Probability', 
                       'Current Price', 'Buy Price', 'Stop Loss', 'Risk %']
        
        print("\n" + "=" * 120)
        print("ANALYSIS RESULTS - 5-STAR TRADING SYSTEM".center(120))
        print("=" * 120)
        print(df[display_cols].to_string(index=False))
        print("=" * 120)
        
        # Display detailed star ratings
        print("\n" + "=" * 120)
        print("DETAILED STAR RATINGS (0-1 scale per star)".center(120))
        print("=" * 120)
        
        star_cols = ['Symbol', 'Rating', 'Star1_Trend', 'Star2_Fundamentals', 
                    'Star3_Structure', 'Star4_RS', 'Star5_Volume', 
                    'Star6_Market', 'Star7_Liquidity']
        
        print(df[star_cols].to_string(index=False))
        print("=" * 120)
        
        # Display top picks
        strong_buys = df[df['Rating'] == 'STRONG BUY']
        if not strong_buys.empty:
            print("\n🌟 STRONG BUY OPPORTUNITIES:")
            print("-" * 120)
            for idx, row in strong_buys.iterrows():
                print(f"\n{row['Symbol']} - Score: {row['Score']}/5 | Probability: {row['Probability']}")
                print(f"  Buy Price: ₹{row['Buy Price']} | Stop Loss: ₹{row['Stop Loss']} | Risk: {row['Risk %']}%")
                print(f"  📊 Trend: {row['Details']['Trend']}")
                print(f"  💰 Fundamentals: {row['Details']['Fundamentals']}")
                print(f"  📈 Structure: {row['Details']['Structure']}")
                print(f"  🎯 RS: {row['Details']['RS']}")
                print(f"  📊 Volume: {row['Details']['Volume']}")
        
        buys = df[df['Rating'] == 'BUY']
        if not buys.empty:
            print("\n✅ BUY OPPORTUNITIES:")
            print("-" * 120)
            for idx, row in buys.iterrows():
                print(f"\n{row['Symbol']} - Score: {row['Score']}/5 | Probability: {row['Probability']}")
                print(f"  Buy Price: ₹{row['Buy Price']} | Stop Loss: ₹{row['Stop Loss']} | Risk: {row['Risk %']}%")
        
        print("\n" + "=" * 120)
        print(f"Analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 120)
        
        return df


# ================== MAIN EXECUTION ==================
if __name__ == "__main__":
    
    # Initialize system
    scanner = FiveStarTradingSystem()
    
    # NSE stock list - Popular liquid stocks
    # You can expand this list with any NSE stocks
    nse_stocks = [
        'RELIANCE','WHEELS', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK',
        'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
        'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'TITAN',
        'SUNPHARMA', 'ULTRACEMCO', 'BAJFINANCE', 'NESTLEIND', 'WIPRO',
        'HCLTECH', 'TECHM', 'POWERGRID', 'NTPC', 'ONGC',
        'TATASTEEL', 'TATAMOTORS', 'ADANIPORTS', 'JSWSTEEL', 'INDUSINDBK',
        'HINDALCO', 'COALINDIA', 'GRASIM', 'DRREDDY', 'DIVISLAB',
        'BRITANNIA', 'CIPLA', 'M&M', 'EICHERMOT', 'HEROMOTOCO',
        'BAJAJFINSV', 'SHREECEM', 'UPL', 'SBILIFE', 'HDFCLIFE',
        'TATACONSUM', 'APOLLOHOSP', 'PIDILITIND', 'VEDL', 'ADANIENT','IDBI',
        'FEDERALBNK'
    ]
    
      
    # Combine lists
    all_stocks = list(set(nse_stocks ))
    
    print("\n🔍 Scanning stocks from NSE...")
    print(f"Total stocks to analyze: {len(all_stocks)}")
    
    # Scan stocks
    results = scanner.scan_stocks(all_stocks)
    
    # Display results
    results_df = scanner.display_results(results)
    
    # Save to CSV
    if results_df is not None:
        output_file = f'/home/claude/5star_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        results_df.to_csv(output_file, index=False)
        print(f"\n💾 Results saved to: {output_file}")
    
    print("\n" + "=" * 120)
    print("DISCLAIMER: This is for educational purposes only. Always do your own research.")
    print("=" * 120)