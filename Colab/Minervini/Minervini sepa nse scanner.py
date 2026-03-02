"""
Mark Minervini's SEPA (Specific Entry Point Analysis) Trading Strategy
NSE Stock Scanner with Live Yahoo Finance Data - WINDOWS COMPATIBLE VERSION

Strategy Components:
1. Trend Template - Moving Average Criteria
2. Fundamental Analysis - EPS/Sales Growth, Margins
3. Relative Strength - Price performance vs market
4. Risk Management - VTR Stop Loss, Targets
5. Visual Analysis - Charts and Signals

Author: AI Stock Analyst & Python Expert
Date: February 2026
Platform: Windows/Linux/macOS Compatible
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Cross-platform path handling
import os
from pathlib import Path

# Visualization libraries
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import seaborn as sns

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.size'] = 10

# Create output directory in current working directory
OUTPUT_DIR = Path.cwd() / "sepa_output"
OUTPUT_DIR.mkdir(exist_ok=True)

print(f"📁 Output directory: {OUTPUT_DIR}")


class MinerviniSEPA:
    """
    Implementation of Mark Minervini's SEPA Trading Strategy
    """
    
    def __init__(self, ticker, period='1y'):
        """
        Initialize the SEPA analyzer
        
        Parameters:
        -----------
        ticker : str
            NSE stock ticker (e.g., 'RELIANCE.NS')
        period : str
            Historical data period (default: 1 year)
        """
        self.ticker = ticker
        self.period = period
        self.data = None
        self.stock_info = None
        self.signals = {}
        self.score = 0
        
    def fetch_data(self):
        """Fetch stock data from Yahoo Finance"""
        try:
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(period=self.period)
            self.stock_info = stock.info
            
            if self.data.empty:
                print(f"⚠️  No data available for {self.ticker}")
                return False
            
            print(f"✓ Data fetched for {self.ticker}: {len(self.data)} days")
            return True
            
        except Exception as e:
            print(f"❌ Error fetching data for {self.ticker}: {str(e)}")
            return False
    
    def calculate_moving_averages(self):
        """Calculate required moving averages for Trend Template"""
        self.data['SMA_10'] = self.data['Close'].rolling(window=10).mean()
        self.data['SMA_20'] = self.data['Close'].rolling(window=20).mean()
        self.data['SMA_50'] = self.data['Close'].rolling(window=50).mean()
        self.data['SMA_150'] = self.data['Close'].rolling(window=150).mean()
        self.data['SMA_200'] = self.data['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages for additional analysis
        self.data['EMA_8'] = self.data['Close'].ewm(span=8, adjust=False).mean()
        self.data['EMA_21'] = self.data['Close'].ewm(span=21, adjust=False).mean()
    
    def check_trend_template(self):
        """
        Mark Minervini's Trend Template Criteria:
        1. Current price > 150 SMA and 200 SMA
        2. 150 SMA > 200 SMA
        3. 200 SMA trending up for at least 1 month
        4. 50 SMA > 150 SMA and 200 SMA
        5. Current price > 50 SMA
        6. Current price at least 30% above 52-week low
        7. Current price within 25% of 52-week high
        8. RS Rating > 70 (relative strength vs market)
        """
        current_price = self.data['Close'].iloc[-1]
        sma_50 = self.data['SMA_50'].iloc[-1]
        sma_150 = self.data['SMA_150'].iloc[-1]
        sma_200 = self.data['SMA_200'].iloc[-1]
        sma_200_20_days_ago = self.data['SMA_200'].iloc[-20]
        
        low_52_week = self.data['Low'].iloc[-252:].min()
        high_52_week = self.data['High'].iloc[-252:].max()
        
        # Check each criterion
        criterion_1 = current_price > sma_150 and current_price > sma_200
        criterion_2 = sma_150 > sma_200
        criterion_3 = sma_200 > sma_200_20_days_ago
        criterion_4 = sma_50 > sma_150 and sma_50 > sma_200
        criterion_5 = current_price > sma_50
        criterion_6 = current_price >= (1.3 * low_52_week)
        criterion_7 = current_price >= (0.75 * high_52_week)
        
        # Store individual results
        self.signals['trend_template'] = {
            'Price > 150 & 200 SMA': criterion_1,
            '150 SMA > 200 SMA': criterion_2,
            '200 SMA Trending Up': criterion_3,
            '50 SMA > 150 & 200': criterion_4,
            'Price > 50 SMA': criterion_5,
            'Price 30% Above 52w Low': criterion_6,
            'Price Within 25% of 52w High': criterion_7
        }
        
        # Calculate score
        trend_score = sum([criterion_1, criterion_2, criterion_3, criterion_4, 
                          criterion_5, criterion_6, criterion_7])
        
        return trend_score, 7
    
    def calculate_relative_strength(self):
        """
        Calculate Relative Strength vs NIFTY 50
        RS = (Stock Price % Change) / (Index % Change) * 100
        """
        try:
            # Fetch NIFTY 50 data
            nifty = yf.Ticker("^NSEI")
            nifty_data = nifty.history(period=self.period)
            
            # Calculate percentage changes over different periods
            periods = [20, 60, 120, 252]  # 1M, 3M, 6M, 1Y
            rs_scores = []
            
            for period in periods:
                if len(self.data) >= period and len(nifty_data) >= period:
                    stock_change = ((self.data['Close'].iloc[-1] - self.data['Close'].iloc[-period]) 
                                   / self.data['Close'].iloc[-period] * 100)
                    nifty_change = ((nifty_data['Close'].iloc[-1] - nifty_data['Close'].iloc[-period]) 
                                   / nifty_data['Close'].iloc[-period] * 100)
                    
                    if nifty_change != 0:
                        rs = (stock_change / nifty_change) * 50 + 50  # Normalize to 0-100
                        rs_scores.append(min(max(rs, 0), 100))  # Clamp between 0-100
            
            rs_rating = np.mean(rs_scores) if rs_scores else 50
            self.signals['rs_rating'] = rs_rating
            
            return rs_rating
            
        except Exception as e:
            print(f"⚠️  Could not calculate RS: {str(e)}")
            self.signals['rs_rating'] = 50
            return 50
    
    def analyze_fundamentals(self):
        """
        Analyze fundamental criteria:
        - EPS growth (quarterly and annual)
        - Sales growth
        - Profit margins
        - ROE (Return on Equity)
        """
        fundamental_score = 0
        fundamental_details = {}
        
        try:
            info = self.stock_info
            
            # EPS Growth
            eps_growth = info.get('earningsQuarterlyGrowth', 0) or 0
            if eps_growth > 0.25:  # 25%+ growth
                fundamental_score += 2
                fundamental_details['EPS Growth'] = f"{eps_growth*100:.1f}% ✓✓"
            elif eps_growth > 0.15:  # 15%+ growth
                fundamental_score += 1
                fundamental_details['EPS Growth'] = f"{eps_growth*100:.1f}% ✓"
            else:
                fundamental_details['EPS Growth'] = f"{eps_growth*100:.1f}%"
            
            # Revenue Growth
            revenue_growth = info.get('revenueGrowth', 0) or 0
            if revenue_growth > 0.20:  # 20%+ growth
                fundamental_score += 2
                fundamental_details['Revenue Growth'] = f"{revenue_growth*100:.1f}% ✓✓"
            elif revenue_growth > 0.10:  # 10%+ growth
                fundamental_score += 1
                fundamental_details['Revenue Growth'] = f"{revenue_growth*100:.1f}% ✓"
            else:
                fundamental_details['Revenue Growth'] = f"{revenue_growth*100:.1f}%"
            
            # Profit Margins
            profit_margin = info.get('profitMargins', 0) or 0
            if profit_margin > 0.20:  # 20%+ margins
                fundamental_score += 2
                fundamental_details['Profit Margin'] = f"{profit_margin*100:.1f}% ✓✓"
            elif profit_margin > 0.10:  # 10%+ margins
                fundamental_score += 1
                fundamental_details['Profit Margin'] = f"{profit_margin*100:.1f}% ✓"
            else:
                fundamental_details['Profit Margin'] = f"{profit_margin*100:.1f}%"
            
            # Return on Equity
            roe = info.get('returnOnEquity', 0) or 0
            if roe > 0.20:  # 20%+ ROE
                fundamental_score += 2
                fundamental_details['ROE'] = f"{roe*100:.1f}% ✓✓"
            elif roe > 0.15:  # 15%+ ROE
                fundamental_score += 1
                fundamental_details['ROE'] = f"{roe*100:.1f}% ✓"
            else:
                fundamental_details['ROE'] = f"{roe*100:.1f}%"
            
            self.signals['fundamentals'] = fundamental_details
            
        except Exception as e:
            print(f"⚠️  Limited fundamental data available: {str(e)}")
            self.signals['fundamentals'] = {'Status': 'Limited data available'}
        
        return fundamental_score, 8
    
    def calculate_vtr_stop_loss(self):
        """
        Calculate Volatility Stop (VTR) using Average True Range (ATR)
        VTR Stop = Current Price - (2.5 * ATR)
        """
        # Calculate True Range
        high_low = self.data['High'] - self.data['Low']
        high_close = np.abs(self.data['High'] - self.data['Close'].shift())
        low_close = np.abs(self.data['Low'] - self.data['Close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        
        # ATR (14-period)
        atr = true_range.rolling(window=14).mean()
        self.data['ATR'] = atr
        
        current_price = self.data['Close'].iloc[-1]
        current_atr = atr.iloc[-1]
        
        # VTR Stop Loss (2.5 ATR below current price)
        vtr_stop = current_price - (2.5 * current_atr)
        
        # Alternative: 7-8% stop loss (Minervini's typical range)
        percentage_stop = current_price * 0.93  # 7% below current price
        
        # Use the tighter of the two stops
        stop_loss = max(vtr_stop, percentage_stop)
        
        return stop_loss, current_atr
    
    def calculate_targets(self):
        """Calculate price targets based on current price"""
        current_price = self.data['Close'].iloc[-1]
        
        target_10_pct = current_price * 1.10
        target_15_pct = current_price * 1.15
        
        # Calculate potential reward-to-risk ratios
        stop_loss, _ = self.calculate_vtr_stop_loss()
        risk = current_price - stop_loss
        
        reward_10 = target_10_pct - current_price
        reward_15 = target_15_pct - current_price
        
        rr_10 = reward_10 / risk if risk > 0 else 0
        rr_15 = reward_15 / risk if risk > 0 else 0
        
        return {
            '10% Target': target_10_pct,
            '15% Target': target_15_pct,
            'R:R for 10%': rr_10,
            'R:R for 15%': rr_15
        }
    
    def detect_stage_2_breakout(self):
        """
        Detect Stage 2 breakout pattern (Minervini/Weinstein methodology)
        Stage 2 = Advancing stage with increasing volume
        """
        current_price = self.data['Close'].iloc[-1]
        
        # Check if price is making new highs
        recent_high = self.data['High'].iloc[-20:].max()
        is_near_high = current_price >= (recent_high * 0.98)
        
        # Check volume expansion
        avg_volume_50 = self.data['Volume'].iloc[-50:].mean()
        recent_volume = self.data['Volume'].iloc[-5:].mean()
        volume_expansion = recent_volume > (avg_volume_50 * 1.2)
        
        # Check if breaking above consolidation
        consolidation_high = self.data['High'].iloc[-60:-10].max()
        breaking_out = current_price > consolidation_high
        
        stage_2_score = sum([is_near_high, volume_expansion, breaking_out])
        
        self.signals['stage_2'] = {
            'Near Recent High': is_near_high,
            'Volume Expansion': volume_expansion,
            'Breaking Consolidation': breaking_out,
            'Score': stage_2_score
        }
        
        return stage_2_score, 3
    
    def generate_signal(self):
        """
        Generate BUY/SELL/HOLD signal based on all criteria
        """
        # Calculate all components
        trend_score, trend_max = self.check_trend_template()
        rs_rating = self.calculate_relative_strength()
        fundamental_score, fundamental_max = self.analyze_fundamentals()
        stage_2_score, stage_2_max = self.detect_stage_2_breakout()
        
        # Total score calculation
        total_score = 0
        max_score = 100
        
        # Weights
        total_score += (trend_score / trend_max) * 40  # 40% weight
        total_score += (rs_rating / 100) * 25  # 25% weight
        total_score += (fundamental_score / fundamental_max) * 25  # 25% weight
        total_score += (stage_2_score / stage_2_max) * 10  # 10% weight
        
        # Determine signal
        if total_score >= 75 and rs_rating >= 70:
            signal = "STRONG BUY"
            probability = min(95, total_score + 10)
        elif total_score >= 60:
            signal = "BUY"
            probability = min(85, total_score + 5)
        elif total_score >= 45:
            signal = "HOLD"
            probability = total_score
        elif total_score >= 30:
            signal = "WEAK HOLD"
            probability = total_score - 5
        else:
            signal = "SELL"
            probability = max(20, total_score - 10)
        
        self.score = total_score
        
        return signal, probability
    
    def create_visualization(self):
        """
        Create comprehensive visualization with:
        1. Price chart with MAs
        2. Volume chart
        3. Signal dashboard
        4. Risk/Reward visualization
        """
        fig = plt.figure(figsize=(18, 12))
        gs = gridspec.GridSpec(3, 2, height_ratios=[2, 1, 1.5], hspace=0.3, wspace=0.3)
        
        # Get current data
        current_price = self.data['Close'].iloc[-1]
        stop_loss, atr = self.calculate_vtr_stop_loss()
        targets = self.calculate_targets()
        signal, probability = self.generate_signal()
        
        # Color scheme
        color_buy = '#00ff00'
        color_sell = '#ff3333'
        color_hold = '#ffaa00'
        
        signal_color = color_buy if 'BUY' in signal else (color_sell if signal == 'SELL' else color_hold)
        
        # --- CHART 1: Price and Moving Averages ---
        ax1 = plt.subplot(gs[0, :])
        
        # Plot price
        ax1.plot(self.data.index, self.data['Close'], label='Price', color='#1f77b4', linewidth=2)
        
        # Plot moving averages
        ax1.plot(self.data.index, self.data['SMA_10'], label='SMA 10', color='#ff7f0e', alpha=0.7, linewidth=1)
        ax1.plot(self.data.index, self.data['SMA_50'], label='SMA 50', color='#2ca02c', alpha=0.7, linewidth=1.5)
        ax1.plot(self.data.index, self.data['SMA_150'], label='SMA 150', color='#d62728', alpha=0.7, linewidth=1.5)
        ax1.plot(self.data.index, self.data['SMA_200'], label='SMA 200', color='#9467bd', alpha=0.7, linewidth=2)
        
        # Mark current price, stop loss, and targets
        ax1.axhline(y=current_price, color='white', linestyle='--', alpha=0.5, label=f'Current: ₹{current_price:.2f}')
        ax1.axhline(y=stop_loss, color=color_sell, linestyle='--', alpha=0.7, label=f'Stop Loss: ₹{stop_loss:.2f}')
        ax1.axhline(y=targets['10% Target'], color=color_buy, linestyle='--', alpha=0.5, label=f'10% Target: ₹{targets["10% Target"]:.2f}')
        ax1.axhline(y=targets['15% Target'], color=color_buy, linestyle=':', alpha=0.5, label=f'15% Target: ₹{targets["15% Target"]:.2f}')
        
        # Fill between stop and targets
        ax1.fill_between(self.data.index, stop_loss, current_price, alpha=0.1, color=color_sell)
        ax1.fill_between(self.data.index, current_price, targets['10% Target'], alpha=0.1, color=color_buy)
        
        ax1.set_title(f'{self.ticker} - Mark Minervini SEPA Analysis | Signal: {signal} ({probability:.0f}% Confidence)', 
                     fontsize=16, fontweight='bold', color=signal_color)
        ax1.set_ylabel('Price (₹)', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # --- CHART 2: Volume ---
        ax2 = plt.subplot(gs[1, :], sharex=ax1)
        
        colors = ['green' if self.data['Close'].iloc[i] >= self.data['Open'].iloc[i] else 'red' 
                 for i in range(len(self.data))]
        ax2.bar(self.data.index, self.data['Volume'], color=colors, alpha=0.5)
        ax2.plot(self.data.index, self.data['Volume'].rolling(window=20).mean(), 
                color='orange', label='20-day Avg Volume', linewidth=2)
        
        ax2.set_ylabel('Volume', fontsize=12, fontweight='bold')
        ax2.legend(loc='upper left', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # --- CHART 3: Signal Dashboard ---
        ax3 = plt.subplot(gs[2, 0])
        ax3.axis('off')
        
        # Create signal dashboard
        dashboard_text = f"""
╔══════════════════════════════════════╗
║   MINERVINI SEPA SIGNAL DASHBOARD    ║
╚══════════════════════════════════════╝

📊 OVERALL SIGNAL: {signal}
📈 Confidence: {probability:.1f}%
⭐ SEPA Score: {self.score:.1f}/100

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💰 PRICE LEVELS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Current Price:    ₹{current_price:.2f}
VTR Stop Loss:    ₹{stop_loss:.2f} ({((current_price-stop_loss)/current_price*100):.1f}% risk)
10% Target:       ₹{targets['10% Target']:.2f}
15% Target:       ₹{targets['15% Target']:.2f}

Reward/Risk (10%): {targets['R:R for 10%']:.2f}:1
Reward/Risk (15%): {targets['R:R for 15%']:.2f}:1

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📈 RELATIVE STRENGTH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RS Rating: {self.signals['rs_rating']:.1f}/100
{'✓ Strong (>70)' if self.signals['rs_rating'] >= 70 else '⚠ Weak (<70)'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 TREND TEMPLATE ({sum(self.signals['trend_template'].values())}/7)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for criterion, passed in self.signals['trend_template'].items():
            status = '✓' if passed else '✗'
            dashboard_text += f"{status} {criterion}\n"
        
        ax3.text(0.05, 0.95, dashboard_text, transform=ax3.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.8, edgecolor=signal_color, linewidth=2))
        
        # --- CHART 4: Fundamentals & Stage Analysis ---
        ax4 = plt.subplot(gs[2, 1])
        ax4.axis('off')
        
        fundamentals_text = """
╔══════════════════════════════════════╗
║     FUNDAMENTALS & STAGE ANALYSIS    ║
╚══════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💼 FUNDAMENTAL METRICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        if self.signals.get('fundamentals'):
            for metric, value in self.signals['fundamentals'].items():
                fundamentals_text += f"{metric}: {value}\n"
        else:
            fundamentals_text += "Limited fundamental data\n"
        
        fundamentals_text += """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🚀 STAGE 2 BREAKOUT ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        if self.signals.get('stage_2'):
            stage_2 = self.signals['stage_2']
            for criterion, value in stage_2.items():
                if criterion != 'Score':
                    status = '✓' if value else '✗'
                    fundamentals_text += f"{status} {criterion}\n"
            fundamentals_text += f"\nStage 2 Score: {stage_2['Score']}/3\n"
        
        fundamentals_text += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚡ VOLATILITY METRICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ATR (14): ₹{atr:.2f}
ATR %: {(atr/current_price*100):.2f}%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📅 Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
"""
        
        ax4.text(0.05, 0.95, fundamentals_text, transform=ax4.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='black', alpha=0.8, edgecolor=signal_color, linewidth=2))
        
        plt.suptitle(f'Mark Minervini SEPA Strategy - {self.stock_info.get("longName", self.ticker)}',
                    fontsize=18, fontweight='bold', y=0.995)
        
        return fig
    
    def run_analysis(self):
        """Run complete SEPA analysis"""
        print(f"\n{'='*60}")
        print(f"🔍 Analyzing {self.ticker} using Minervini's SEPA Strategy")
        print(f"{'='*60}\n")
        
        # Fetch data
        if not self.fetch_data():
            return None
        
        # Calculate indicators
        print("📊 Calculating technical indicators...")
        self.calculate_moving_averages()
        
        # Run analysis
        print("✓ Checking Trend Template...")
        trend_score, _ = self.check_trend_template()
        
        print("✓ Calculating Relative Strength...")
        rs_rating = self.calculate_relative_strength()
        
        print("✓ Analyzing Fundamentals...")
        fundamental_score, _ = self.analyze_fundamentals()
        
        print("✓ Detecting Stage 2 Breakout...")
        stage_2_score, _ = self.detect_stage_2_breakout()
        
        # Generate signal
        signal, probability = self.generate_signal()
        
        print(f"\n{'='*60}")
        print(f"🎯 ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Signal: {signal}")
        print(f"Confidence: {probability:.1f}%")
        print(f"SEPA Score: {self.score:.1f}/100")
        print(f"{'='*60}\n")
        
        # Create visualization
        print("📈 Creating visualization...")
        fig = self.create_visualization()
        
        return fig


def scan_nse_stocks(tickers):
    """
    Scan multiple NSE stocks and rank them by SEPA score
    
    Parameters:
    -----------
    tickers : list
        List of NSE ticker symbols (e.g., ['RELIANCE.NS', 'TCS.NS'])
    """
    results = []
    
    print("\n" + "="*80)
    print("🚀 MARK MINERVINI SEPA SCANNER - NSE STOCKS")
    print("="*80 + "\n")
    
    for ticker in tickers:
        try:
            analyzer = MinerviniSEPA(ticker)
            
            if analyzer.fetch_data():
                analyzer.calculate_moving_averages()
                analyzer.check_trend_template()
                analyzer.calculate_relative_strength()
                analyzer.analyze_fundamentals()
                analyzer.detect_stage_2_breakout()
                signal, probability = analyzer.generate_signal()
                
                current_price = analyzer.data['Close'].iloc[-1]
                stop_loss, _ = analyzer.calculate_vtr_stop_loss()
                targets = analyzer.calculate_targets()
                
                results.append({
                    'Ticker': ticker,
                    'Signal': signal,
                    'SEPA Score': analyzer.score,
                    'Probability': probability,
                    'Current Price': current_price,
                    'Stop Loss': stop_loss,
                    '10% Target': targets['10% Target'],
                    '15% Target': targets['15% Target'],
                    'RS Rating': analyzer.signals['rs_rating'],
                    'Analyzer': analyzer
                })
                
                print(f"✓ {ticker}: {signal} ({probability:.0f}%) - Score: {analyzer.score:.1f}")
            
        except Exception as e:
            print(f"❌ Error analyzing {ticker}: {str(e)}")
            continue
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    if not df_results.empty:
        # Sort by SEPA Score
        df_results = df_results.sort_values('SEPA Score', ascending=False)
        
        print("\n" + "="*80)
        print("📊 SCAN RESULTS - RANKED BY SEPA SCORE")
        print("="*80 + "\n")
        
        print(df_results[['Ticker', 'Signal', 'SEPA Score', 'Probability', 
                         'Current Price', 'Stop Loss', 'RS Rating']].to_string(index=False))
        
        # Generate detailed analysis for top 3 stocks
        print("\n" + "="*80)
        print("🎯 DETAILED ANALYSIS - TOP 3 STOCKS")
        print("="*80 + "\n")
        
        for idx, row in df_results.head(3).iterrows():
            print(f"\n📈 Generating chart for {row['Ticker']}...")
            fig = row['Analyzer'].create_visualization()
            
            # Save to output directory (cross-platform)
            chart_path = OUTPUT_DIR / f"{row['Ticker'].replace('.NS', '')}_sepa_analysis.png"
            plt.savefig(chart_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✓ Chart saved: {chart_path}")
            plt.close(fig)
    
    return df_results


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    
    # Example 1: Analyze a single stock
    print("\n" + "🔷"*40)
    print("EXAMPLE 1: Single Stock Analysis")
    print("🔷"*40 + "\n")
    
    # Replace with your desired NSE stock
    single_stock = "RELIANCE.NS"  # Reliance Industries
    
    analyzer = MinerviniSEPA(single_stock, period='1y')
    fig = analyzer.run_analysis()
    
    if fig:
        # Save to output directory (cross-platform)
        single_chart_path = OUTPUT_DIR / "single_stock_analysis.png"
        plt.savefig(single_chart_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        print(f"✓ Chart saved: {single_chart_path}")
    
    
    # Example 2: Scan multiple NSE stocks
    print("\n\n" + "🔷"*40)
    print("EXAMPLE 2: Multi-Stock Scanner")
    print("🔷"*40 + "\n")
    
    # Popular NSE stocks to scan
    nse_stocks = [
        'RELIANCE.NS',   # Reliance Industries
        'TCS.NS',        # Tata Consultancy Services
        'INFY.NS',       # Infosys
        'HDFCBANK.NS',   # HDFC Bank
        'ICICIBANK.NS',  # ICICI Bank
        'BHARTIARTL.NS', # Bharti Airtel
        'ITC.NS',        # ITC Limited
        'KOTAKBANK.NS',  # Kotak Mahindra Bank
        'LT.NS',         # Larsen & Toubro
        'AXISBANK.NS',   # Axis Bank
    ]
    
    # Run scanner
    results_df = scan_nse_stocks(nse_stocks)
    
    # Save results to CSV (cross-platform)
    if results_df is not None and not results_df.empty:
        csv_path = OUTPUT_DIR / "sepa_scan_results.csv"
        results_df[['Ticker', 'Signal', 'SEPA Score', 'Probability', 
                   'Current Price', 'Stop Loss', '10% Target', '15% Target', 
                   'RS Rating']].to_csv(csv_path, index=False)
        print(f"\n✓ Results saved: {csv_path}")
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80 + "\n")
    
    print(f"""
    📌 All outputs saved to: {OUTPUT_DIR}
    
    📁 Files generated:
    - single_stock_analysis.png
    - *_sepa_analysis.png (for top 3 stocks)
    - sepa_scan_results.csv
    
    📌 Next Steps:
    1. Review the generated charts for visual confirmation
    2. Check the fundamentals and news for selected stocks
    3. Wait for proper entry points (pullbacks to support)
    4. Use the VTR stop loss for risk management
    5. Set alerts at the calculated target levels
    
    ⚠️  Remember: 
    - This is a screening tool, not investment advice
    - Always do your own due diligence
    - Consider position sizing and portfolio risk
    - Markets can remain irrational longer than you can remain solvent!
    """)