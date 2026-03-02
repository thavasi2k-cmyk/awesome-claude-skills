#!/usr/bin/env python3
"""
CANSLIM Trading Algorithm for NSE Stocks
Author: Trading Algorithm SME
Features: Live data, VTR Stop Loss, Buy/Sell Signals, Visual Analysis
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CANSLIMTrader:
    """
    CANSLIM Trading System for NSE Stocks
    Implements William O'Neil's methodology with VTR stop loss
    """
    
    def __init__(self, symbol, market_index='^NSEI'):
        self.symbol = symbol
        self.market_index = market_index
        self.stock_data = None
        self.market_data = None
        self.info = None
        
    def fetch_live_data(self, period='2y', interval='1d'):
     """Fetch live data with MultiIndex flattening"""
     try:
        print(f"📊 Fetching live data for {self.symbol}...")
        
        # Download data
        self.stock_data = yf.download(self.symbol, period=period, interval=interval, progress=False)
        self.market_data = yf.download(self.market_index, period=period, interval=interval, progress=False)

        # 1. Check if download actually returned data
        if self.stock_data is None or self.stock_data.empty:
            print(f"❌ No data found for {self.symbol}. Check the ticker symbol.")
            return False

        # 2. Flatten MultiIndex if present (The fix for your previous ValueError)
        if isinstance(self.stock_data.columns, pd.MultiIndex):
            self.stock_data.columns = self.stock_data.columns.get_level_values(0)
        if isinstance(self.market_data.columns, pd.MultiIndex):
            self.market_data.columns = self.market_data.columns.get_level_values(0)

        # 3. Get fundamentals
        ticker = yf.Ticker(self.symbol)
        self.info = ticker.info
        
        # Ensure price is a scalar, not a Series
        latest_price = self.stock_data['Close'].iloc[-1]
        if isinstance(latest_price, pd.Series):
            latest_price = latest_price.iloc[0]

        print(f"✅ Data fetched successfully!")
        print(f"   Latest Price: ₹{float(latest_price):.2f}")
        return True
        
     except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return False
    
    def calculate_technical_indicators(self):
        """Calculate all required technical indicators"""
        df = self.stock_data.copy()
        
        # Simple Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_150'] = df['Close'].rolling(window=150).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages
        df['EMA_21'] = df['Close'].ewm(span=21, adjust=False).mean()
        
        # Average True Range (ATR) for VTR
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        df['ATR_14'] = true_range.rolling(14).mean()
        df['ATR_20'] = true_range.rolling(20).mean()
        
        # Volume Analysis
        df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_SMA_50'] = df['Volume'].rolling(window=50).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_50']
        
        # Price Performance
        df['Return_1D'] = df['Close'].pct_change(1) * 100
        df['Return_5D'] = df['Close'].pct_change(5) * 100
        df['Return_1M'] = df['Close'].pct_change(21) * 100
        df['Return_3M'] = df['Close'].pct_change(63) * 100
        df['Return_6M'] = df['Close'].pct_change(126) * 100
        
        # 52-Week High/Low
        df['52W_High'] = df['Close'].rolling(window=252).max()
        df['52W_Low'] = df['Close'].rolling(window=252).min()
        df['Pct_From_52W_High'] = ((df['Close'] - df['52W_High']) / df['52W_High']) * 100
        df['Pct_From_52W_Low'] = ((df['Close'] - df['52W_Low']) / df['52W_Low']) * 100
        
        # Relative Strength vs Market
        market_df = self.market_data.copy()
        market_df['Market_Return'] = market_df['Close'].pct_change(126)
        df['Stock_Return'] = df['Close'].pct_change(126)
        
        # Align indices
        common_index = df.index.intersection(market_df.index)
        df_aligned = df.loc[common_index]
        market_aligned = market_df.loc[common_index]
        
        df.loc[common_index, 'RS_vs_Market'] = (
            (df_aligned['Stock_Return'] - market_aligned['Market_Return']) * 100
        )
        
        self.stock_data = df
        
    def calculate_vtr_stop_loss(self, atr_multiplier=3.0):
        """
        Calculate Volatility-based Trailing Stop (VTR)
        
        Parameters:
        -----------
        atr_multiplier : float
            Multiplier for ATR (default 3.0)
            
        Returns:
        --------
        dict : VTR stop loss details
        """
        df = self.stock_data
        current_price = float(df['Close'].iloc[-1])
        current_atr = float(df['ATR_14'].iloc[-1])
        
        # Calculate stop loss
        long_stop = current_price - (atr_multiplier * current_atr)
        short_stop = current_price + (atr_multiplier * current_atr)
        
        # Risk metrics
        risk_amount = atr_multiplier * current_atr
        risk_percent = (risk_amount / current_price) * 100
        
        return {
            'current_price': round(current_price, 2),
            'atr': round(current_atr, 2),
            'multiplier': atr_multiplier,
            'long_stop': round(long_stop, 2),
            'short_stop': round(short_stop, 2),
            'risk_amount': round(risk_amount, 2),
            'risk_percent': round(risk_percent, 2)
        }
    
    def check_C_current_earnings(self):
        """C - Current Quarterly Earnings (>20% growth)"""
        try:
            qtr_growth = self.info.get('earningsQuarterlyGrowth', None)
            
            if qtr_growth is not None and not np.isnan(qtr_growth):
                value = qtr_growth * 100
                score = value >= 20
                
                return {
                    'criteria': 'C - Current Earnings',
                    'value': round(value, 2),
                    'threshold': 20,
                    'pass': score,
                    'description': f'{value:.1f}% quarterly growth',
                    'weight': 1.0
                }
            
            return {
                'criteria': 'C - Current Earnings',
                'value': None,
                'threshold': 20,
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
            
        except:
            return {
                'criteria': 'C - Current Earnings',
                'value': None,
                'threshold': 20,
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
    
    def check_A_annual_earnings(self):
        """A - Annual Earnings Growth (>25% over 3 years)"""
        try:
            annual_growth = self.info.get('earningsGrowth', None)
            
            if annual_growth is not None and not np.isnan(annual_growth):
                value = annual_growth * 100
                score = value >= 25
                
                return {
                    'criteria': 'A - Annual Earnings',
                    'value': round(value, 2),
                    'threshold': 25,
                    'pass': score,
                    'description': f'{value:.1f}% annual growth',
                    'weight': 1.0
                }
            
            return {
                'criteria': 'A - Annual Earnings',
                'value': None,
                'threshold': 25,
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
            
        except:
            return {
                'criteria': 'A - Annual Earnings',
                'value': None,
                'threshold': 25,
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
    
    def check_N_new_high(self):
        """N - New High (within 15% of 52-week high)"""
        df = self.stock_data
        pct_from_high = float(df['Pct_From_52W_High'].iloc[-1])
        
        score = pct_from_high >= -15
        
        return {
            'criteria': 'N - New High',
            'value': round(pct_from_high, 2),
            'threshold': -15,
            'pass': score,
            'description': f'{pct_from_high:.1f}% from 52W high',
            'weight': 1.0
        }
    
    def check_S_supply_demand(self):
        """S - Supply and Demand (Strong volume)"""
        df = self.stock_data
        
        # Check last 5 days average volume
        recent_vol_ratio = float(df['Volume_Ratio'].tail(5).mean())
        
        score = recent_vol_ratio > 1.3
        
        return {
            'criteria': 'S - Supply/Demand',
            'value': round(recent_vol_ratio, 2),
            'threshold': 1.3,
            'pass': score,
            'description': f'{recent_vol_ratio:.1f}x avg volume',
            'weight': 1.0
        }
    
    def check_L_leader(self):
        """L - Leader (Relative Strength vs Market)"""
        df = self.stock_data
        
        rs_value = df['RS_vs_Market'].iloc[-1]
        
        if pd.isna(rs_value):
            return {
                'criteria': 'L - Leader',
                'value': None,
                'threshold': 0,
                'pass': None,
                'description': 'RS data unavailable',
                'weight': 0.0
            }
        
        rs_value = float(rs_value)
        score = rs_value > 0
        
        return {
            'criteria': 'L - Leader',
            'value': round(rs_value, 2),
            'threshold': 0,
            'pass': score,
            'description': f'{rs_value:+.1f}% vs market',
            'weight': 1.0
        }
    
    def check_I_institutional(self):
        """I - Institutional Sponsorship (10-60%)"""
        try:
            inst_pct = self.info.get('heldPercentInstitutions', None)
            
            if inst_pct is not None and not np.isnan(inst_pct):
                value = inst_pct * 100
                score = 10 <= value <= 60
                
                return {
                    'criteria': 'I - Institutional',
                    'value': round(value, 2),
                    'threshold': (10, 60),
                    'pass': score,
                    'description': f'{value:.1f}% institutional',
                    'weight': 1.0
                }
            
            return {
                'criteria': 'I - Institutional',
                'value': None,
                'threshold': (10, 60),
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
            
        except:
            return {
                'criteria': 'I - Institutional',
                'value': None,
                'threshold': (10, 60),
                'pass': None,
                'description': 'Data unavailable',
                'weight': 0.0
            }
    
    def check_M_market_direction(self):
        """M - Market Direction (Bullish trend)"""
        market_df = self.market_data
        
        # Calculate market trend
        market_df['SMA_50'] = market_df['Close'].rolling(50).mean()
        market_df['SMA_200'] = market_df['Close'].rolling(200).mean()
        
        current_price = float(market_df['Close'].iloc[-1])
        sma_50 = float(market_df['SMA_50'].iloc[-1])
        sma_200 = float(market_df['SMA_200'].iloc[-1])
        
        # Bullish if Price > SMA50 > SMA200
        score = (current_price > sma_50) and (sma_50 > sma_200)
        
        trend = "BULLISH" if score else "BEARISH"
        
        return {
            'criteria': 'M - Market Direction',
            'value': 1 if score else 0,
            'threshold': 1,
            'pass': score,
            'description': f'{trend} trend',
            'weight': 1.5  # Higher weight for market
        }
    
    def analyze_canslim(self):
        """Run complete CANSLIM analysis"""
        results = [
            self.check_C_current_earnings(),
            self.check_A_annual_earnings(),
            self.check_N_new_high(),
            self.check_S_supply_demand(),
            self.check_L_leader(),
            self.check_I_institutional(),
            self.check_M_market_direction()
        ]
        
        # Calculate weighted score
        total_weight = sum([r['weight'] for r in results])
        weighted_score = sum([
            (1 if r['pass'] else 0) * r['weight'] 
            for r in results if r['pass'] is not None
        ])
        
        if total_weight > 0:
            canslim_score = (weighted_score / total_weight) * 100
        else:
            canslim_score = 0
        
        return results, canslim_score
    
    def generate_trading_signal(self):
        """Generate BUY/SELL/HOLD signal with price targets"""
        df = self.stock_data
        canslim_results, canslim_score = self.analyze_canslim()
        vtr = self.calculate_vtr_stop_loss()
        
        current_price = float(df['Close'].iloc[-1])
        sma_50 = float(df['SMA_50'].iloc[-1])
        sma_200 = float(df['SMA_200'].iloc[-1])
        
        # Get market direction result
        market_result = [r for r in canslim_results if r['criteria'] == 'M - Market Direction'][0]
        market_bullish = market_result['pass']
        
        # Signal generation logic
        signal = "HOLD"
        signal_strength = 0
        action = "WAIT"
        
        # STRONG BUY conditions
        if (canslim_score >= 75 and 
            current_price > sma_50 and 
            market_bullish):
            signal = "STRONG BUY"
            signal_strength = 5
            action = "BUY"
            
        # BUY conditions
        elif (canslim_score >= 60 and 
              current_price > sma_50 and 
              market_bullish):
            signal = "BUY"
            signal_strength = 4
            action = "BUY"
            
        # HOLD conditions
        elif (canslim_score >= 50 and 
              current_price > sma_200):
            signal = "HOLD"
            signal_strength = 3
            action = "HOLD"
            
        # SELL conditions
        elif (canslim_score < 40 or 
              current_price < sma_200 or
              current_price < vtr['long_stop']):
            signal = "SELL"
            signal_strength = 1
            action = "SELL"
            
        # STRONG SELL conditions
        elif (canslim_score < 30 and 
              not market_bullish):
            signal = "STRONG SELL"
            signal_strength = 0
            action = "SELL"
        
        # Calculate targets
        target_1 = current_price * 1.10  # 10% gain
        target_2 = current_price * 1.20  # 20% gain
        target_3 = current_price * 1.30  # 30% gain
        
        # Risk/Reward calculation
        if action == "BUY":
            risk = current_price - vtr['long_stop']
            reward = target_2 - current_price
            risk_reward_ratio = reward / risk if risk > 0 else 0
        else:
            risk_reward_ratio = 0
        
        return {
            'signal': signal,
            'action': action,
            'strength': signal_strength,
            'canslim_score': round(canslim_score, 2),
            'entry_price': round(current_price, 2),
            'stop_loss': vtr['long_stop'],
            'target_1': round(target_1, 2),
            'target_2': round(target_2, 2),
            'target_3': round(target_3, 2),
            'risk_reward': round(risk_reward_ratio, 2),
            'market_trend': market_result['description']
        }
    
    def create_comprehensive_chart(self):
        """Create comprehensive trading visualization"""
        df = self.stock_data.copy()
        canslim_results, canslim_score = self.analyze_canslim()
        signal_data = self.generate_trading_signal()
        vtr = self.calculate_vtr_stop_loss()
        
        # Setup figure
        fig = plt.figure(figsize=(18, 14))
        fig.patch.set_facecolor('white')
        gs = GridSpec(5, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        # Color scheme
        colors = {
            'buy': '#00C853',
            'sell': '#FF3D00',
            'hold': '#FF9800',
            'price': '#1565C0',
            'sma50': '#FFA726',
            'sma200': '#AB47BC'
        }
        
        # Determine signal color
        if signal_data['action'] == 'BUY':
            signal_color = colors['buy']
        elif signal_data['action'] == 'SELL':
            signal_color = colors['sell']
        else:
            signal_color = colors['hold']
        
        # ====================================================================
        # PANEL 1: Price Chart with SMAs and VTR Stop
        # ====================================================================
        ax1 = fig.add_subplot(gs[0:2, :])
        
        # Plot price and indicators
        ax1.plot(df.index, df['Close'], label='Price', linewidth=2.5, 
                color=colors['price'], zorder=3)
        ax1.plot(df.index, df['SMA_50'], label='SMA 50', linestyle='--', 
                alpha=0.8, color=colors['sma50'], linewidth=2)
        ax1.plot(df.index, df['SMA_200'], label='SMA 200', linestyle='--', 
                alpha=0.8, color=colors['sma200'], linewidth=2)
        
        # VTR Stop Loss line
        ax1.axhline(y=vtr['long_stop'], color=colors['sell'], linestyle=':', 
                   linewidth=3, label=f"VTR Stop: ₹{vtr['long_stop']}", zorder=2)
        
        # Target lines
        ax1.axhline(y=signal_data['target_1'], color=colors['buy'], 
                   linestyle=':', alpha=0.5, linewidth=1.5)
        ax1.axhline(y=signal_data['target_2'], color=colors['buy'], 
                   linestyle=':', alpha=0.7, linewidth=2)
        
        # Current price marker
        current_price = float(df['Close'].iloc[-1])
        ax1.scatter(df.index[-1], current_price, color=signal_color, 
                   s=250, zorder=5, edgecolors='black', linewidth=2.5)
        
        # Annotation
        bbox_props = dict(boxstyle='round,pad=0.8', facecolor=signal_color, 
                         alpha=0.9, edgecolor='black', linewidth=2)
        ax1.annotate(f'₹{current_price:.2f}\n{signal_data["signal"]}',
                    xy=(df.index[-1], current_price),
                    xytext=(30, 30), textcoords='offset points',
                    bbox=bbox_props, fontsize=12, fontweight='bold',
                    color='white', ha='left',
                    arrowprops=dict(arrowstyle='->', lw=2.5, color='black'))
        
        # Formatting
        title = (f'{self.symbol} - Technical Analysis & CANSLIM Strategy\n'
                f'Signal: {signal_data["signal"]} | Score: {canslim_score:.1f}% | '
                f'R:R = {signal_data["risk_reward"]:.2f}:1')
        ax1.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax1.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Price (₹)', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=10, framealpha=0.95)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_facecolor('#f8f9fa')
        
        # ====================================================================
        # PANEL 2: Volume Analysis
        # ====================================================================
        ax2 = fig.add_subplot(gs[2, :])
        
        # Color volume bars
        vol_colors = [colors['buy'] if df['Close'].iloc[i] > df['Close'].iloc[i-1] 
                     else colors['sell'] for i in range(1, len(df))]
        vol_colors.insert(0, colors['buy'])
        
        ax2.bar(df.index, df['Volume'], color=vol_colors, alpha=0.6, width=0.8)
        ax2.plot(df.index, df['Volume_SMA_50'], color='#1565C0', 
                label='Volume SMA 50', linewidth=2.5, zorder=3)
        
        # Highlight high volume
        high_vol_mask = df['Volume'] > df['Volume_SMA_50'] * 1.5
        if high_vol_mask.sum() > 0:
            ax2.scatter(df.index[high_vol_mask], df['Volume'][high_vol_mask],
                       color='yellow', s=80, zorder=4, edgecolors='black',
                       linewidth=1.5, label='High Volume', alpha=0.8)
        
        ax2.set_title('Volume Analysis & Institutional Activity', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Volume', fontsize=11, fontweight='bold')
        ax2.legend(loc='upper left', fontsize=10, framealpha=0.95)
        ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
        ax2.set_facecolor('#f8f9fa')
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
        
        # ====================================================================
        # PANEL 3: CANSLIM Scorecard
        # ====================================================================
        ax3 = fig.add_subplot(gs[3, 0:2])
        
        criteria_names = [r['criteria'].split(' - ')[0] for r in canslim_results]
        scores = []
        bar_colors = []
        
        for result in canslim_results:
            if result['pass'] is None:
                scores.append(0.5)
                bar_colors.append('gray')
            elif result['pass']:
                scores.append(1)
                bar_colors.append(colors['buy'])
            else:
                scores.append(0)
                bar_colors.append(colors['sell'])
        
        y_pos = np.arange(len(criteria_names))
        bars = ax3.barh(y_pos, scores, color=bar_colors, alpha=0.8, 
                        edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for i, (bar, result) in enumerate(zip(bars, canslim_results)):
            width = bar.get_width()
            label = result['description']
            ax3.text(width + 0.02, bar.get_y() + bar.get_height()/2,
                    label, ha='left', va='center', fontsize=9, fontweight='bold')
        
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(criteria_names, fontsize=11, fontweight='bold')
        ax3.set_xlabel('Score', fontsize=11, fontweight='bold')
        ax3.set_title('CANSLIM Criteria Breakdown', fontsize=14, fontweight='bold')
        ax3.set_xlim([0, 1.5])
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.set_facecolor('#f8f9fa')
        
        # ====================================================================
        # PANEL 4: Trading Signal Summary
        # ====================================================================
        ax4 = fig.add_subplot(gs[3:5, 2])
        ax4.axis('off')
        
        summary_text = f"""
╔═══════════════════════════════════╗
║   TRADING SIGNAL SUMMARY          ║
╠═══════════════════════════════════╣
║                                   ║
║  Signal: {signal_data['signal']:^23} ║
║  Action: {signal_data['action']:^23} ║
║                                   ║
╠═══════════════════════════════════╣
║  PRICE LEVELS                     ║
╠═══════════════════════════════════╣
║                                   ║
║  Current:    ₹{signal_data['entry_price']:>16,.2f} ║
║  Stop Loss:  ₹{signal_data['stop_loss']:>16,.2f} ║
║                                   ║
║  Target 1:   ₹{signal_data['target_1']:>16,.2f} ║
║  Target 2:   ₹{signal_data['target_2']:>16,.2f} ║
║  Target 3:   ₹{signal_data['target_3']:>16,.2f} ║
║                                   ║
╠═══════════════════════════════════╣
║  RISK METRICS                     ║
╠═══════════════════════════════════╣
║                                   ║
║  CANSLIM Score:  {canslim_score:>13.1f}% ║
║  Risk/Reward:    {signal_data['risk_reward']:>13.2f}:1 ║
║  ATR (14):       ₹{vtr['atr']:>12,.2f} ║
║  Risk Amount:    ₹{vtr['risk_amount']:>12,.2f} ║
║  Risk %:         {vtr['risk_percent']:>13.2f}% ║
║                                   ║
╠═══════════════════════════════════╣
║  MARKET CONDITIONS                ║
╠═══════════════════════════════════╣
║                                   ║
║  {signal_data['market_trend']:^33} ║
║                                   ║
╚═══════════════════════════════════╝

POSITION SIZING (1% Risk):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Account: ₹10,00,000
Risk: 1% = ₹10,000
Risk/Share: ₹{vtr['risk_amount']:.2f}
Quantity: {int(10000/vtr['risk_amount'])} shares
Investment: ₹{int(10000/vtr['risk_amount']) * signal_data['entry_price']:,.0f}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """
        
        ax4.text(0.5, 0.5, summary_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', fontweight='bold',
                bbox=dict(boxstyle='round,pad=1.5', facecolor=signal_color, 
                         alpha=0.15, edgecolor='black', linewidth=2))
        
        # ====================================================================
        # PANEL 5: Performance Metrics
        # ====================================================================
        ax5 = fig.add_subplot(gs[4, 0:2])
        
        # Performance data
        returns = {
            '1 Day': df['Return_1D'].iloc[-1],
            '5 Days': df['Return_5D'].iloc[-1],
            '1 Month': df['Return_1M'].iloc[-1],
            '3 Months': df['Return_3M'].iloc[-1],
            '6 Months': df['Return_6M'].iloc[-1]
        }
        
        periods = list(returns.keys())
        values = [returns[p] if not pd.isna(returns[p]) else 0 for p in periods]
        ret_colors = [colors['buy'] if v > 0 else colors['sell'] for v in values]
        
        bars = ax5.bar(periods, values, color=ret_colors, alpha=0.7, 
                       edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:+.1f}%', ha='center', va='bottom' if val > 0 else 'top',
                    fontsize=10, fontweight='bold')
        
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax5.set_ylabel('Return (%)', fontsize=11, fontweight='bold')
        ax5.set_title('Price Performance Analysis', fontsize=14, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')
        ax5.set_facecolor('#f8f9fa')
        
        # Main title
        fig.suptitle(f'CANSLIM Trading System - {self.symbol}',
                    fontsize=18, fontweight='bold', y=0.995)
        
        return fig
    
    def print_analysis_report(self):
        """Print detailed analysis report to console"""
        canslim_results, canslim_score = self.analyze_canslim()
        signal_data = self.generate_trading_signal()
        vtr = self.calculate_vtr_stop_loss()
        
        # Convert to scalar values
        entry_price = float(signal_data['entry_price'])
        
        print("\n" + "="*70)
        print(f"{'CANSLIM TRADING ANALYSIS':^70}")
        print("="*70)
        print(f"\n📊 Stock: {self.symbol}")
        print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"💰 Current Price: ₹{entry_price:,.2f}")
        
        print(f"\n{'-'*70}")
        print(f"{'CANSLIM CRITERIA ANALYSIS':^70}")
        print(f"{'-'*70}")
        
        for result in canslim_results:
            status = "✅" if result['pass'] else "❌" if result['pass'] is False else "⚠️"
            print(f"{status} {result['criteria']:<25} {result['description']}")
        
        print(f"\n{'Overall CANSLIM Score:':<30} {canslim_score:>6.1f}%")
        
        print(f"\n{'-'*70}")
        print(f"{'TRADING SIGNAL':^70}")
        print(f"{'-'*70}")
        
        print(f"\n🎯 Signal: {signal_data['signal']}")
        print(f"📈 Action: {signal_data['action']}")
        print(f"🔢 Strength: {'█' * signal_data['strength']}{'░' * (5-signal_data['strength'])} ({signal_data['strength']}/5)")
        
        print(f"\n{'-'*70}")
        print(f"{'PRICE TARGETS':^70}")
        print(f"{'-'*70}")
        
        print(f"\n📍 Entry Price:    ₹{float(signal_data['entry_price']):>12,.2f}")
        print(f"🛑 Stop Loss:      ₹{float(signal_data['stop_loss']):>12,.2f}")
        print(f"🎯 Target 1 (10%): ₹{float(signal_data['target_1']):>12,.2f}")
        print(f"🎯 Target 2 (20%): ₹{float(signal_data['target_2']):>12,.2f}")
        print(f"🎯 Target 3 (30%): ₹{float(signal_data['target_3']):>12,.2f}")
        
        print(f"\n{'-'*70}")
        print(f"{'RISK MANAGEMENT':^70}")
        print(f"{'-'*70}")
        
        print(f"\n📊 ATR (14):           ₹{float(vtr['atr']):>10,.2f}")
        print(f"⚠️  Risk per Share:    ₹{float(vtr['risk_amount']):>10,.2f} ({float(vtr['risk_percent']):.2f}%)")
        print(f"💎 Risk/Reward Ratio:  {float(signal_data['risk_reward']):>10.2f}:1")
        
        # Position sizing
        account_size = 1000000
        risk_pct = 1
        risk_amount = account_size * (risk_pct / 100)
        risk_per_share = float(vtr['risk_amount'])
        quantity = int(risk_amount / risk_per_share) if risk_per_share > 0 else 0
        investment = quantity * float(signal_data['entry_price'])
        
        print(f"\n{'-'*70}")
        print(f"{'POSITION SIZING (1% Account Risk)':^70}")
        print(f"{'-'*70}")
        
        print(f"\n💰 Account Size:   ₹{account_size:>15,.0f}")
        print(f"📉 Risk Amount:    ₹{risk_amount:>15,.0f} ({risk_pct}%)")
        print(f"📊 Quantity:       {quantity:>15} shares")
        print(f"💵 Investment:     ₹{investment:>15,.0f}")
        print(f"📈 Allocation:     {(investment/account_size)*100:>14.1f}%")
        
        print(f"\n{'-'*70}")
        print(f"{'MARKET TREND':^70}")
        print(f"{'-'*70}")
        
        print(f"\n🌍 {signal_data['market_trend']}")
        
        print(f"\n{'='*70}\n")
        
    def run_complete_analysis(self, save_chart=True):
        """Run complete trading analysis and save to current directory"""
        print("\n🚀 Starting CANSLIM Trading Analysis...")
        
        if not self.fetch_live_data():
            return None
        
        print("🔧 Calculating technical indicators...")
        self.calculate_technical_indicators()
        
        self.print_analysis_report()
        
        if save_chart:
            print("📊 Generating visualization...")
            fig = self.create_comprehensive_chart()
            
            # REMOVED '/home/claude/' path - now saves to current working directory
            filename = f'canslim_{self.symbol}_{datetime.now().strftime("%Y%m%d_%H%M")}.png'
            
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"✅ Chart saved in current folder: {filename}")
            plt.close()
            return filename
        
        return None


def scan_multiple_stocks(stock_list, top_n=10):
    """Scan multiple stocks and rank by CANSLIM score"""
    print(f"\n{'='*70}")
    print(f"{'SCANNING MULTIPLE STOCKS':^70}")
    print(f"{'='*70}\n")
    
    results = []
    
    for symbol in stock_list:
        try:
            print(f"\nAnalyzing {symbol}...")
            trader = CANSLIMTrader(symbol)
            
            if trader.fetch_live_data():
                trader.calculate_technical_indicators()
                _, score = trader.analyze_canslim()
                signal = trader.generate_trading_signal()
                vtr = trader.calculate_vtr_stop_loss()
                
                results.append({
                    'Symbol': symbol,
                    'CANSLIM': float(score),
                    'Signal': signal['signal'],
                    'Price': float(signal['entry_price']),
                    'Stop': float(vtr['long_stop']),
                    'Target': float(signal['target_2']),
                    'R:R': float(signal['risk_reward']),
                    'Trend': signal['market_trend']
                })
                
        except Exception as e:
            print(f"❌ Error analyzing {symbol}: {e}")
    
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values('CANSLIM', ascending=False).head(top_n)
        
        print(f"\n{'='*90}")
        print(f"{'TOP STOCKS BY CANSLIM SCORE':^90}")
        print(f"{'='*90}\n")
        print(df.to_string(index=False))
        print(f"\n{'='*90}\n")
        
        return df
    
    return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║         CANSLIM TRADING ALGORITHM FOR NSE STOCKS              ║
    ║                                                               ║
    ║  Based on William J. O'Neil's CANSLIM Methodology             ║
    ║  Features: Live Data, VTR Stop Loss, Visual Analysis          ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Single stock analysis
    print("\n📊 SINGLE STOCK ANALYSIS")
    print("-" * 70)
    
    stock = "ONGC.NS"  # Change to any NSE stock
    trader = CANSLIMTrader(stock)
    chart_path = trader.run_complete_analysis(save_chart=True)
    
    # Multiple stock screening (uncomment to use)
    
    print("\n\n📋 MULTI-STOCK SCREENING")
    print("-" * 70)
    
    nifty_50_stocks = [
        'FEDERALBNK.NS', 'IDBI.NS', 'HDFCBANK.NS', 'INFY.NS', 'HINDUNILVR.NS',
        'ICICIBANK.NS', 'KOTAKBANK.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'ITC.NS',
        'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS', 'HCLTECH.NS',
        'WIPRO.NS', 'ULTRACEMCO.NS', 'TITAN.NS', 'SUNPHARMA.NS', 'NESTLEIND.NS','BEL.NS'
    ]
    
    rankings = scan_multiple_stocks(nifty_50_stocks, top_n=len(nifty_50_stocks))
    
    
    print("\n✅ Analysis Complete!")
    print("\n💡 Remember: This is for educational purposes. Always do your own research!")