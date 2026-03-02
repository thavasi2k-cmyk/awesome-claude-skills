"""
NSE Trade Analyzer - 9 Star System
Analyzes stocks based on technical and fundamental criteria
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings('ignore')

class NSETradeAnalyzer:
    def __init__(self, symbol):
        """
        Initialize analyzer with NSE stock symbol
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE', 'TCS', 'INFY')
        """
        self.symbol = symbol
        self.nse_symbol = f"{symbol}.NS"
        self.data = None
        self.analysis_results = {}
        
    def fetch_data(self, period='1y'):
        """Fetch historical data from Yahoo Finance"""
        try:
            print(f"Fetching data for {self.symbol}...")
            stock = yf.Ticker(self.nse_symbol)
            self.data = stock.history(period=period)
            self.info = stock.info
            
            if self.data.empty:
                raise ValueError(f"No data found for {self.symbol}")
            
            return True
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def calculate_indicators(self):
        """Calculate all technical indicators"""
        df = self.data.copy()
        
        # Moving Averages
        df['MA20'] = df['Close'].rolling(window=20).mean()
        df['MA50'] = df['Close'].rolling(window=50).mean()
        df['MA200'] = df['Close'].rolling(window=200).mean()
        
        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Volatility (ATR - Average True Range)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # Relative Strength Index (RSI)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Volatility Contraction
        df['ATR_20'] = true_range.rolling(20).mean()
        df['ATR_50'] = true_range.rolling(50).mean()
        df['Volatility_Ratio'] = df['ATR_20'] / df['ATR_50']
        
        self.data = df
        return df
    
    def star1_trend_alignment(self):
        """Star 1: Trend Alignment - Price above MA20 & MA50, MAs rising"""
        current_price = self.data['Close'].iloc[-1]
        ma20 = self.data['MA20'].iloc[-1]
        ma50 = self.data['MA50'].iloc[-1]
        
        # Check if MAs are rising (compare last 5 days)
        ma20_rising = self.data['MA20'].iloc[-1] > self.data['MA20'].iloc[-5]
        ma50_rising = self.data['MA50'].iloc[-1] > self.data['MA50'].iloc[-5]
        
        # Price above MAs
        price_above_ma20 = current_price > ma20
        price_above_ma50 = current_price > ma50
        
        score = 0
        reasons = []
        
        if price_above_ma20 and price_above_ma50:
            score += 0.5
            reasons.append("✓ Price above MA20 & MA50")
        else:
            reasons.append("✗ Price NOT above both MAs")
        
        if ma20_rising and ma50_rising:
            score += 0.5
            reasons.append("✓ MAs rising")
        else:
            reasons.append("✗ MAs not both rising")
        
        return {
            'score': score,
            'passed': score == 1.0,
            'reasons': reasons,
            'details': {
                'current_price': current_price,
                'MA20': ma20,
                'MA50': ma50,
                'price_above_ma20': price_above_ma20,
                'price_above_ma50': price_above_ma50,
                'ma20_rising': ma20_rising,
                'ma50_rising': ma50_rising
            }
        }
    
    def star2_fundamentals(self):
        """Star 2: Fundamentals - EPS growth, Sales growth, Institutional buying"""
        score = 0
        reasons = []
        
        try:
            # Get quarterly earnings growth
            quarterly_earnings_growth = self.info.get('earningsQuarterlyGrowth', None)
            revenue_growth = self.info.get('revenueGrowth', None)
            
            if quarterly_earnings_growth and quarterly_earnings_growth > 0.50:
                score += 0.5
                reasons.append(f"✓ EPS growth: {quarterly_earnings_growth*100:.1f}%")
            elif quarterly_earnings_growth:
                reasons.append(f"✗ EPS growth only {quarterly_earnings_growth*100:.1f}%")
            else:
                reasons.append("⚠ EPS growth data not available")
            
            if revenue_growth and revenue_growth > 0.20:
                score += 0.5
                reasons.append(f"✓ Revenue growth: {revenue_growth*100:.1f}%")
            elif revenue_growth:
                reasons.append(f"✗ Revenue growth only {revenue_growth*100:.1f}%")
            else:
                reasons.append("⚠ Revenue growth data not available")
                
        except:
            reasons.append("⚠ Fundamental data not available")
        
        return {
            'score': score,
            'passed': score >= 0.5,
            'reasons': reasons,
            'details': {
                'eps_growth': quarterly_earnings_growth,
                'revenue_growth': revenue_growth
            }
        }
    
    def star3_technical_structure(self):
        """Star 3: Technical Structure - VCP, Volatility contraction"""
        volatility_ratio = self.data['Volatility_Ratio'].iloc[-1]
        
        # Check for volatility contraction (VCP pattern)
        # Ideal is ratio < 0.8 (current volatility less than recent average)
        vcp_forming = volatility_ratio < 0.8
        
        # Check for tight trading range (last 10 days)
        recent_high = self.data['High'].iloc[-10:].max()
        recent_low = self.data['Low'].iloc[-10:].min()
        current_price = self.data['Close'].iloc[-1]
        range_tightness = (recent_high - recent_low) / current_price
        
        tight_range = range_tightness < 0.10  # Less than 10% range
        
        score = 0
        reasons = []
        
        if vcp_forming:
            score += 0.5
            reasons.append(f"✓ Volatility contracting (ratio: {volatility_ratio:.2f})")
        else:
            reasons.append(f"✗ Volatility expanding (ratio: {volatility_ratio:.2f})")
        
        if tight_range:
            score += 0.5
            reasons.append(f"✓ Tight range ({range_tightness*100:.1f}%)")
        else:
            reasons.append(f"✗ Wide range ({range_tightness*100:.1f}%)")
        
        return {
            'score': score,
            'passed': score >= 0.5,
            'reasons': reasons,
            'details': {
                'volatility_ratio': volatility_ratio,
                'range_tightness': range_tightness,
                'vcp_forming': vcp_forming
            }
        }
    
    def star4_relative_strength(self):
        """Star 4: Relative Strength"""
        # Calculate relative strength vs NIFTY50
        try:
            nifty = yf.Ticker("^NSEI")
            nifty_data = nifty.history(period='3mo')
            
            # Calculate 3-month performance
            stock_perf = (self.data['Close'].iloc[-1] / self.data['Close'].iloc[-63] - 1) * 100
            nifty_perf = (nifty_data['Close'].iloc[-1] / nifty_data['Close'].iloc[-63] - 1) * 100
            
            outperforming = stock_perf > nifty_perf
            
            # RSI check (should be strong but not overbought)
            rsi = self.data['RSI'].iloc[-1]
            rsi_good = 50 < rsi < 80
            
            score = 0
            reasons = []
            
            if outperforming:
                score += 0.5
                reasons.append(f"✓ Outperforming NIFTY ({stock_perf:.1f}% vs {nifty_perf:.1f}%)")
            else:
                reasons.append(f"✗ Underperforming NIFTY ({stock_perf:.1f}% vs {nifty_perf:.1f}%)")
            
            if rsi_good:
                score += 0.5
                reasons.append(f"✓ RSI strong ({rsi:.1f})")
            else:
                reasons.append(f"✗ RSI weak or overbought ({rsi:.1f})")
            
            return {
                'score': score,
                'passed': score >= 0.5,
                'reasons': reasons,
                'details': {
                    'stock_performance': stock_perf,
                    'nifty_performance': nifty_perf,
                    'rsi': rsi
                }
            }
        except:
            return {
                'score': 0,
                'passed': False,
                'reasons': ["⚠ Could not calculate RS"],
                'details': {}
            }
    
    def star5_volume_confirmation(self):
        """Star 5: Volume Confirmation"""
        recent_volume = self.data['Volume'].iloc[-5:]
        avg_volume = self.data['Volume_MA'].iloc[-1]
        
        # Count days with 2x volume
        volume_spikes = (recent_volume > 2 * avg_volume).sum()
        
        # Check if recent up days had good volume
        recent_data = self.data.iloc[-5:]
        up_days = recent_data[recent_data['Close'] > recent_data['Close'].shift()]
        
        if len(up_days) > 0:
            avg_up_volume = up_days['Volume'].mean()
            avg_down_volume = recent_data[recent_data['Close'] < recent_data['Close'].shift()]['Volume'].mean()
            volume_quality = avg_up_volume > avg_down_volume if avg_down_volume > 0 else True
        else:
            volume_quality = False
        
        score = 0
        reasons = []
        
        if volume_spikes >= 1:
            score += 0.5
            reasons.append(f"✓ Volume spikes detected ({volume_spikes} days)")
        else:
            reasons.append("✗ No significant volume spikes")
        
        if volume_quality:
            score += 0.5
            reasons.append("✓ Strong volume on up days")
        else:
            reasons.append("✗ Weak volume pattern")
        
        return {
            'score': score,
            'passed': score >= 0.5,
            'reasons': reasons,
            'details': {
                'volume_spikes': volume_spikes,
                'current_volume': recent_volume.iloc[-1],
                'avg_volume': avg_volume
            }
        }
    
    def star6_risk_filter(self):
        """Star 6: Risk Filter - Market conditions"""
        try:
            nifty = yf.Ticker("^NSEI")
            nifty_data = nifty.history(period='3mo')
            nifty_data['MA20'] = nifty_data['Close'].rolling(20).mean()
            nifty_data['MA50'] = nifty_data['Close'].rolling(50).mean()
            
            nifty_price = nifty_data['Close'].iloc[-1]
            nifty_ma20 = nifty_data['MA20'].iloc[-1]
            nifty_ma50 = nifty_data['MA50'].iloc[-1]
            
            market_uptrend = nifty_price > nifty_ma20 and nifty_price > nifty_ma50
            
            score = 1.0 if market_uptrend else 0
            reasons = []
            
            if market_uptrend:
                reasons.append("✓ Market in uptrend")
            else:
                reasons.append("✗ Market not in clear uptrend")
            
            return {
                'score': score,
                'passed': market_uptrend,
                'reasons': reasons,
                'details': {
                    'nifty_price': nifty_price,
                    'nifty_ma20': nifty_ma20,
                    'nifty_ma50': nifty_ma50
                }
            }
        except:
            return {
                'score': 0.5,
                'passed': True,
                'reasons': ["⚠ Could not assess market"],
                'details': {}
            }
    
    def star7_liquidity_rules(self):
        """Star 7: Liquidity Rules"""
        avg_volume = self.data['Volume'].iloc[-20:].mean()
        current_price = self.data['Close'].iloc[-1]
        
        # Liquidity = Average daily value traded
        avg_value = avg_volume * current_price
        
        # Good liquidity: > 10 crore daily
        liquid = avg_value > 10_00_00_000
        
        score = 1.0 if liquid else 0.5
        reasons = []
        
        if liquid:
            reasons.append(f"✓ Highly liquid (₹{avg_value/10000000:.1f} Cr daily)")
        else:
            reasons.append(f"⚠ Low liquidity (₹{avg_value/10000000:.1f} Cr daily)")
        
        return {
            'score': score,
            'passed': liquid,
            'reasons': reasons,
            'details': {
                'avg_volume': avg_volume,
                'avg_value_cr': avg_value/10000000
            }
        }
    
    def star8_conviction_check(self):
        """Star 8: Conviction Check - Overall structure"""
        # This is based on overall score from other stars
        total_score = sum([
            self.analysis_results.get('star1', {}).get('score', 0),
            self.analysis_results.get('star2', {}).get('score', 0),
            self.analysis_results.get('star3', {}).get('score', 0),
            self.analysis_results.get('star4', {}).get('score', 0),
            self.analysis_results.get('star5', {}).get('score', 0),
        ]) / 5
        
        conviction = total_score > 0.6
        
        score = 1.0 if conviction else 0
        reasons = []
        
        if conviction:
            reasons.append(f"✓ Setup looks structured ({total_score*100:.0f}% score)")
        else:
            reasons.append(f"✗ Setup not convincing ({total_score*100:.0f}% score)")
        
        return {
            'score': score,
            'passed': conviction,
            'reasons': reasons,
            'details': {
                'overall_score': total_score
            }
        }
    
    def calculate_trade_levels(self):
        """Calculate buy price, stop loss, and targets"""
        current_price = self.data['Close'].iloc[-1]
        atr = self.data['ATR'].iloc[-1]
        
        # Buy price (current price)
        buy_price = current_price
        
        # VTR Stop Loss (using 2x ATR)
        stop_loss = buy_price - (2 * atr)
        stop_loss_pct = ((buy_price - stop_loss) / buy_price) * 100
        
        # Targets
        target_10 = buy_price * 1.10
        target_15 = buy_price * 1.15
        target_20 = buy_price * 1.20
        
        # Risk-Reward Ratios
        rr_10 = 10 / stop_loss_pct
        rr_15 = 15 / stop_loss_pct
        rr_20 = 20 / stop_loss_pct
        
        return {
            'buy_price': buy_price,
            'stop_loss': stop_loss,
            'stop_loss_pct': stop_loss_pct,
            'target_10': target_10,
            'target_15': target_15,
            'target_20': target_20,
            'risk_reward_10': rr_10,
            'risk_reward_15': rr_15,
            'risk_reward_20': rr_20,
            'atr': atr
        }
    
    def generate_signal(self):
        """Generate BUY/SELL/HOLD signal"""
        total_score = sum([
            self.analysis_results.get(f'star{i}', {}).get('score', 0)
            for i in range(1, 9)
        ])
        
        max_score = 8.0
        score_pct = (total_score / max_score) * 100
        
        # Signal logic
        if score_pct >= 75:
            signal = "STRONG BUY"
            color = "🟢"
        elif score_pct >= 60:
            signal = "BUY"
            color = "🟢"
        elif score_pct >= 45:
            signal = "HOLD"
            color = "🟡"
        else:
            signal = "AVOID"
            color = "🔴"
        
        return {
            'signal': signal,
            'color': color,
            'score': total_score,
            'score_pct': score_pct,
            'stars_passed': sum([1 for i in range(1, 9) if self.analysis_results.get(f'star{i}', {}).get('passed', False)])
        }
    
    def analyze(self):
        """Run complete analysis"""
        if not self.fetch_data():
            return None
        
        self.calculate_indicators()
        
        # Run all star checks
        self.analysis_results['star1'] = self.star1_trend_alignment()
        self.analysis_results['star2'] = self.star2_fundamentals()
        self.analysis_results['star3'] = self.star3_technical_structure()
        self.analysis_results['star4'] = self.star4_relative_strength()
        self.analysis_results['star5'] = self.star5_volume_confirmation()
        self.analysis_results['star6'] = self.star6_risk_filter()
        self.analysis_results['star7'] = self.star7_liquidity_rules()
        self.analysis_results['star8'] = self.star8_conviction_check()
        
        # Calculate trade levels
        self.analysis_results['trade_levels'] = self.calculate_trade_levels()
        
        # Generate signal
        self.analysis_results['signal'] = self.generate_signal()
        
        return self.analysis_results
    
    def print_detailed_report(self):
        """Print detailed analysis report"""
        print("\n" + "="*80)
        print(f"TRADE ANALYSIS REPORT: {self.symbol}")
        print("="*80)
        
        signal = self.analysis_results['signal']
        print(f"\n{signal['color']} SIGNAL: {signal['signal']}")
        print(f"Overall Score: {signal['score']:.2f}/8.00 ({signal['score_pct']:.1f}%)")
        print(f"Stars Passed: {signal['stars_passed']}/8")
        
        print("\n" + "-"*80)
        print("TRADE LEVELS")
        print("-"*80)
        
        levels = self.analysis_results['trade_levels']
        print(f"Buy Price:      ₹{levels['buy_price']:.2f}")
        print(f"Stop Loss:      ₹{levels['stop_loss']:.2f} ({levels['stop_loss_pct']:.2f}%)")
        print(f"Target 10%:     ₹{levels['target_10']:.2f} (R:R = {levels['risk_reward_10']:.2f})")
        print(f"Target 15%:     ₹{levels['target_15']:.2f} (R:R = {levels['risk_reward_15']:.2f})")
        print(f"Target 20%:     ₹{levels['target_20']:.2f} (R:R = {levels['risk_reward_20']:.2f})")
        print(f"ATR:            ₹{levels['atr']:.2f}")
        
        print("\n" + "-"*80)
        print("9-STAR ANALYSIS")
        print("-"*80)
        
        stars = [
            ("Star 1: Trend Alignment", 'star1'),
            ("Star 2: Fundamentals", 'star2'),
            ("Star 3: Technical Structure", 'star3'),
            ("Star 4: Relative Strength", 'star4'),
            ("Star 5: Volume Confirmation", 'star5'),
            ("Star 6: Risk Filter", 'star6'),
            ("Star 7: Liquidity Rules", 'star7'),
            ("Star 8: Conviction Check", 'star8'),
        ]
        
        for star_name, star_key in stars:
            result = self.analysis_results[star_key]
            status = "✓ PASS" if result['passed'] else "✗ FAIL"
            print(f"\n{star_name}: {status} ({result['score']:.2f}/1.00)")
            for reason in result['reasons']:
                print(f"  {reason}")
        
        print("\n" + "="*80)


def analyze_multiple_stocks(symbols):
    """Analyze multiple stocks and create summary table"""
    results = []
    
    for symbol in symbols:
        print(f"\n{'='*80}")
        print(f"Analyzing {symbol}...")
        print('='*80)
        
        analyzer = NSETradeAnalyzer(symbol)
        analysis = analyzer.analyze()
        
        if analysis:
            analyzer.print_detailed_report()
            
            # Collect summary data
            results.append({
                'Symbol': symbol,
                'Signal': analysis['signal']['signal'],
                'Score': f"{analysis['signal']['score_pct']:.1f}%",
                'Stars': f"{analysis['signal']['stars_passed']}/8",
                'Buy Price': f"₹{analysis['trade_levels']['buy_price']:.2f}",
                'Stop Loss': f"₹{analysis['trade_levels']['stop_loss']:.2f}",
                'SL %': f"{analysis['trade_levels']['stop_loss_pct']:.2f}%",
                'Target 10%': f"₹{analysis['trade_levels']['target_10']:.2f}",
                'Target 15%': f"₹{analysis['trade_levels']['target_15']:.2f}",
                'Target 20%': f"₹{analysis['trade_levels']['target_20']:.2f}",
                'R:R (20%)': f"{analysis['trade_levels']['risk_reward_20']:.2f}"
            })
    
    # Create summary table
    if results:
        print("\n\n" + "="*80)
        print("SUMMARY TABLE - ALL STOCKS")
        print("="*80 + "\n")
        
        df = pd.DataFrame(results)
        print(df.to_string(index=False))
        
        # Save to CSV - FIXED: Use current directory instead of hardcoded path
        output_file = 'trade_analysis_summary.csv'
        df.to_csv(output_file, index=False)
        print(f"\n✓ Summary saved to: {os.path.abspath(output_file)}")
        
        return df
    
    return None


if __name__ == "__main__":
    # Example usage
    print("NSE Trade Analyzer - 9 Star System")
    print("="*80)
    
    # Get stock symbols from user
    print("\nEnter NSE stock symbols separated by comma (e.g., RELIANCE,TCS,INFY)")
    print("Or press Enter for default stocks: RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK")
    
    user_input = input("\nStocks: ").strip()
    
    if user_input:
        symbols = [s.strip().upper() for s in user_input.split(',')]
    else:
        symbols = ['FEDERALBNK',
        'MOTHERSON',
        'IDBI',
        'HDFCBANK',
        'BAJFINANCE','BAJAJCON','RELIANCE', 'HDFCBANK', 'BHARTIARTL', 'TCS', 'ICICIBANK',
    'SBIN', 'INFY', 'BAJFINANCE', 'HINDUNILVR', 'LT',
    'MARUTI', 'M&M', 'HCLTECH', 'KOTAKBANK', 'AXISBANK',
    'ITC', 'SUNPHARMA', 'ULTRACEMCO', 'TITAN', 'ADANIPORTS',
    'NTPC', 'ONGC', 'BAJAJFINSV', 'ASIANPAINT', 'TATAMOTORS',
    'POWERGRID', 'NESTLEIND', 'WIPRO', 'TATASTEEL', 'ADANIENT',
    'HINDALCO', 'COALINDIA', 'TECHM', 'JSWSTEEL', 'INDUSINDBK',
    'TATACONSUM', 'APOLLOHOSP', 'EICHERMOT', 'DIVISLAB', 'CIPLA',
    'BRITANNIA', 'SHRIRAMFIN', 'DRREDDY', 'BPCL', 'GRASIM',
    'HEROMOTOCO', 'LTIM', 'ADANIGREEN', 'BAJAJ-AUTO', 'MAXHEALTH']
    
    # Analyze stocks
    summary_df = analyze_multiple_stocks(symbols)
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    