import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MizanNSETradingSystem:
    """
    MIZAN Trading System for NSE Stocks
    Supports: Intraday, Swing Trading, and Long-term Investment
    """
    
    def __init__(self, ticker, trading_style="swing"):
        """
        Initialize with NSE ticker symbol and trading style
        
        Parameters:
        - ticker: NSE Stock symbol (e.g., 'RELIANCE', 'TCS')
        - trading_style: 'intraday', 'swing', or 'longterm'
        """
        # Add .NS suffix if not present for NSE stocks
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"
        
        self.ticker = ticker
        self.trading_style = trading_style.lower()
        
        # Configure parameters based on trading style
        self.configure_strategy()
        
        self.data = None
        self.indicators = {}
        self.signals = {}
        self.trading_recommendation = {}
        
    def configure_strategy(self):
        """Configure parameters based on trading style"""
        
        if self.trading_style == "intraday":
            # INTRADAY TRADING (Minutes to Hours)
            self.period = "5d"           # Last 5 days
            self.interval = "5m"         # 5-minute candles
            self.rsi_period = 9          # Faster RSI
            self.macd_fast = 6
            self.macd_slow = 13
            self.macd_signal = 5
            self.adx_period = 7
            self.bb_period = 10
            self.atr_multiplier = 1.5    # Tighter stops
            self.reward_risk_ratio = 2.0  # 2:1 R:R
            self.ema_periods = [5, 9, 13, 21, 50]
            self.strategy_name = "⚡ INTRADAY SCALPING/DAY TRADING"
            
        elif self.trading_style == "swing":
            # SWING TRADING (Days to Weeks)
            self.period = "6mo"          # Last 6 months
            self.interval = "1d"         # Daily candles
            self.rsi_period = 14         # Standard RSI
            self.macd_fast = 12
            self.macd_slow = 26
            self.macd_signal = 9
            self.adx_period = 14
            self.bb_period = 20
            self.atr_multiplier = 1.0    # Standard stops
            self.reward_risk_ratio = 2.0  # 2:1 R:R
            self.ema_periods = [5, 8, 13, 21, 34, 55, 89, 144, 200]
            self.strategy_name = "📊 SWING TRADING (3-30 Days)"
            
        else:  # longterm
            # LONG-TERM INVESTMENT (Months to Years)
            self.period = "5y"           # Last 5 years
            self.interval = "1wk"        # Weekly candles
            self.rsi_period = 14         # Standard RSI
            self.macd_fast = 12
            self.macd_slow = 26
            self.macd_signal = 9
            self.adx_period = 14
            self.bb_period = 20
            self.atr_multiplier = 0.5    # Wider stops for long-term
            self.reward_risk_ratio = 3.0  # 3:1 R:R for long-term
            self.ema_periods = [13, 26, 50, 100, 200]
            self.strategy_name = "📈 LONG-TERM INVESTMENT (Months/Years)"
    
    def fetch_data(self):
        """Fetch live data from Yahoo Finance"""
        try:
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(period=self.period, interval=self.interval)
            
            if self.data.empty:
                print(f"❌ No data found for {self.ticker}")
                return False
            
            # Get additional stock info
            try:
                info = stock.info
                self.stock_name = info.get('longName', self.ticker)
                self.sector = info.get('sector', 'N/A')
                self.market_cap = info.get('marketCap', 0)
                self.pe_ratio = info.get('trailingPE', 0)
                self.industry = info.get('industry', 'N/A')
            except:
                self.stock_name = self.ticker
                self.sector = 'N/A'
                self.market_cap = 0
                self.pe_ratio = 0
                self.industry = 'N/A'
            
            print(f"✓ Fetched {len(self.data)} data points for {self.ticker} ({self.trading_style})")
            return True
        except Exception as e:
            print(f"❌ Error fetching data for {self.ticker}: {e}")
            return False
    
    # ==================== VOLUME-BACKED INDICATORS ====================
    
    def calculate_vwap(self):
        """Volume Weighted Average Price"""
        typical_price = (self.data['High'] + self.data['Low'] + self.data['Close']) / 3
        
        if self.trading_style == "intraday":
            # Reset VWAP daily for intraday
            self.data['Date'] = pd.to_datetime(self.data.index).date
            vwap_list = []
            
            for date in self.data['Date'].unique():
                day_data = self.data[self.data['Date'] == date]
                day_tp = typical_price[self.data['Date'] == date]
                day_volume = self.data['Volume'][self.data['Date'] == date]
                day_vwap = (day_tp * day_volume).cumsum() / day_volume.cumsum()
                vwap_list.extend(day_vwap.values)
            
            self.data['VWAP'] = vwap_list
            vwap = pd.Series(vwap_list, index=self.data.index)
        else:
            vwap = (typical_price * self.data['Volume']).cumsum() / self.data['Volume'].cumsum()
            self.data['VWAP'] = vwap
        
        self.indicators['VWAP'] = vwap.iloc[-1]
        
        current_price = self.data['Close'].iloc[-1]
        deviation = ((current_price - vwap.iloc[-1]) / vwap.iloc[-1]) * 100
        
        if current_price > vwap.iloc[-1]:
            self.signals['VWAP'] = {'signal': 'BULLISH', 'strength': min(abs(deviation) * 10, 100), 'value': deviation}
        else:
            self.signals['VWAP'] = {'signal': 'BEARISH', 'strength': min(abs(deviation) * 10, 100), 'value': deviation}
    
    def calculate_obv(self):
        """On-Balance Volume"""
        obv = [0]
        for i in range(1, len(self.data)):
            if self.data['Close'].iloc[i] > self.data['Close'].iloc[i-1]:
                obv.append(obv[-1] + self.data['Volume'].iloc[i])
            elif self.data['Close'].iloc[i] < self.data['Close'].iloc[i-1]:
                obv.append(obv[-1] - self.data['Volume'].iloc[i])
            else:
                obv.append(obv[-1])
        
        self.data['OBV'] = obv
        self.indicators['OBV'] = obv[-1]
        
        # OBV trend
        lookback = 10 if self.trading_style == "intraday" else 20
        obv_sma = pd.Series(obv).rolling(window=lookback).mean()
        obv_trend = ((obv[-1] - obv_sma.iloc[-1]) / obv_sma.iloc[-1]) * 100 if obv_sma.iloc[-1] != 0 else 0
        
        if obv[-1] > obv_sma.iloc[-1]:
            self.signals['OBV'] = {'signal': 'BULLISH', 'strength': min(abs(obv_trend) * 5, 100), 'value': obv_trend}
        else:
            self.signals['OBV'] = {'signal': 'BEARISH', 'strength': min(abs(obv_trend) * 5, 100), 'value': obv_trend}
    
    def calculate_cmf(self):
        """Chaikin Money Flow"""
        period = 10 if self.trading_style == "intraday" else 20
        
        mfm = ((self.data['Close'] - self.data['Low']) - (self.data['High'] - self.data['Close'])) / (self.data['High'] - self.data['Low'])
        mfm = mfm.fillna(0)
        mfv = mfm * self.data['Volume']
        cmf = mfv.rolling(window=period).sum() / self.data['Volume'].rolling(window=period).sum()
        self.data['CMF'] = cmf
        self.indicators['CMF'] = cmf.iloc[-1]
        
        current_cmf = cmf.iloc[-1]
        threshold = 0.05
        
        if current_cmf > threshold:
            self.signals['CMF'] = {'signal': 'BULLISH', 'strength': min(current_cmf * 500, 100), 'value': current_cmf}
        elif current_cmf < -threshold:
            self.signals['CMF'] = {'signal': 'BEARISH', 'strength': min(abs(current_cmf) * 500, 100), 'value': current_cmf}
        else:
            self.signals['CMF'] = {'signal': 'NEUTRAL', 'strength': 50, 'value': current_cmf}
    
    def calculate_vpt(self):
        """Volume Price Trend"""
        vpt = [0]
        for i in range(1, len(self.data)):
            price_change = (self.data['Close'].iloc[i] - self.data['Close'].iloc[i-1]) / self.data['Close'].iloc[i-1]
            vpt.append(vpt[-1] + (self.data['Volume'].iloc[i] * price_change))
        
        self.data['VPT'] = vpt
        self.indicators['VPT'] = vpt[-1]
        
        lookback = 10 if self.trading_style == "intraday" else 20
        vpt_sma = pd.Series(vpt).rolling(window=lookback).mean()
        
        if vpt[-1] > vpt_sma.iloc[-1]:
            self.signals['VPT'] = {'signal': 'BULLISH', 'strength': 70, 'value': vpt[-1]}
        else:
            self.signals['VPT'] = {'signal': 'BEARISH', 'strength': 70, 'value': vpt[-1]}
    
    # ==================== MOMENTUM & TREND INDICATORS ====================
    
    def calculate_rsi(self):
        """Relative Strength Index"""
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        self.data['RSI'] = rsi
        self.indicators['RSI'] = rsi.iloc[-1]
        
        current_rsi = rsi.iloc[-1]
        
        # Different thresholds for different styles
        if self.trading_style == "intraday":
            overbought, oversold = 75, 25
        else:
            overbought, oversold = 70, 30
        
        if current_rsi > overbought:
            self.signals['RSI'] = {'signal': 'OVERBOUGHT', 'strength': min((current_rsi - overbought) * 3.33, 100), 'value': current_rsi}
        elif current_rsi < oversold:
            self.signals['RSI'] = {'signal': 'OVERSOLD', 'strength': min((oversold - current_rsi) * 3.33, 100), 'value': current_rsi}
        elif current_rsi > 50:
            self.signals['RSI'] = {'signal': 'BULLISH', 'strength': 60, 'value': current_rsi}
        else:
            self.signals['RSI'] = {'signal': 'BEARISH', 'strength': 60, 'value': current_rsi}
    
    def calculate_macd(self):
        """Moving Average Convergence Divergence"""
        ema_fast = self.data['Close'].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = self.data['Close'].ewm(span=self.macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=self.macd_signal, adjust=False).mean()
        histogram = macd - signal_line
        
        self.data['MACD'] = macd
        self.data['MACD_Signal'] = signal_line
        self.data['MACD_Hist'] = histogram
        
        self.indicators['MACD'] = macd.iloc[-1]
        self.indicators['MACD_Signal'] = signal_line.iloc[-1]
        self.indicators['MACD_Hist'] = histogram.iloc[-1]
        
        if macd.iloc[-1] > signal_line.iloc[-1] and histogram.iloc[-1] > 0:
            self.signals['MACD'] = {'signal': 'BULLISH', 'strength': min(abs(histogram.iloc[-1]) * 100, 100), 'value': histogram.iloc[-1]}
        elif macd.iloc[-1] < signal_line.iloc[-1] and histogram.iloc[-1] < 0:
            self.signals['MACD'] = {'signal': 'BEARISH', 'strength': min(abs(histogram.iloc[-1]) * 100, 100), 'value': histogram.iloc[-1]}
        else:
            self.signals['MACD'] = {'signal': 'NEUTRAL', 'strength': 50, 'value': histogram.iloc[-1]}
    
    def calculate_adx(self):
        """Average Directional Index"""
        high_diff = self.data['High'].diff()
        low_diff = -self.data['Low'].diff()
        
        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
        
        tr1 = self.data['High'] - self.data['Low']
        tr2 = abs(self.data['High'] - self.data['Close'].shift())
        tr3 = abs(self.data['Low'] - self.data['Close'].shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(window=self.adx_period).mean()
        
        plus_di = 100 * (plus_dm.rolling(window=self.adx_period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=self.adx_period).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=self.adx_period).mean()
        
        self.data['ADX'] = adx
        self.data['+DI'] = plus_di
        self.data['-DI'] = minus_di
        
        self.indicators['ADX'] = adx.iloc[-1]
        self.indicators['+DI'] = plus_di.iloc[-1]
        self.indicators['-DI'] = minus_di.iloc[-1]
        
        current_adx = adx.iloc[-1]
        
        # Different ADX thresholds
        if self.trading_style == "intraday":
            strong_trend = 20
        else:
            strong_trend = 25
        
        if current_adx > strong_trend:
            if plus_di.iloc[-1] > minus_di.iloc[-1]:
                self.signals['ADX'] = {'signal': 'STRONG_UPTREND', 'strength': min(current_adx * 2, 100), 'value': current_adx}
            else:
                self.signals['ADX'] = {'signal': 'STRONG_DOWNTREND', 'strength': min(current_adx * 2, 100), 'value': current_adx}
        else:
            self.signals['ADX'] = {'signal': 'WEAK_TREND', 'strength': 30, 'value': current_adx}
    
    def calculate_bollinger_bands(self):
        """Bollinger Bands"""
        sma = self.data['Close'].rolling(window=self.bb_period).mean()
        std = self.data['Close'].rolling(window=self.bb_period).std()
        
        std_multiplier = 2 if self.trading_style != "intraday" else 1.5
        
        self.data['BB_Upper'] = sma + (std * std_multiplier)
        self.data['BB_Middle'] = sma
        self.data['BB_Lower'] = sma - (std * std_multiplier)
        
        self.indicators['BB_Upper'] = self.data['BB_Upper'].iloc[-1]
        self.indicators['BB_Middle'] = self.data['BB_Middle'].iloc[-1]
        self.indicators['BB_Lower'] = self.data['BB_Lower'].iloc[-1]
        
        current_price = self.data['Close'].iloc[-1]
        bb_upper = self.data['BB_Upper'].iloc[-1]
        bb_lower = self.data['BB_Lower'].iloc[-1]
        bb_width = bb_upper - bb_lower
        
        position = ((current_price - bb_lower) / bb_width) * 100 if bb_width > 0 else 50
        
        if position > 80:
            self.signals['Bollinger'] = {'signal': 'OVERBOUGHT', 'strength': min((position - 80) * 5, 100), 'value': position}
        elif position < 20:
            self.signals['Bollinger'] = {'signal': 'OVERSOLD', 'strength': min((20 - position) * 5, 100), 'value': position}
        else:
            self.signals['Bollinger'] = {'signal': 'NEUTRAL', 'strength': 50, 'value': position}
    
    def calculate_cci(self):
        """Commodity Channel Index"""
        period = 10 if self.trading_style == "intraday" else 20
        
        typical_price = (self.data['High'] + self.data['Low'] + self.data['Close']) / 3
        sma = typical_price.rolling(window=period).mean()
        mad = typical_price.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (typical_price - sma) / (0.015 * mad)
        
        self.data['CCI'] = cci
        self.indicators['CCI'] = cci.iloc[-1]
        
        current_cci = cci.iloc[-1]
        if current_cci > 100:
            self.signals['CCI'] = {'signal': 'OVERBOUGHT', 'strength': min((current_cci - 100) / 2, 100), 'value': current_cci}
        elif current_cci < -100:
            self.signals['CCI'] = {'signal': 'OVERSOLD', 'strength': min((abs(current_cci) - 100) / 2, 100), 'value': current_cci}
        else:
            self.signals['CCI'] = {'signal': 'NEUTRAL', 'strength': 50, 'value': current_cci}
    
    def calculate_roc(self):
        """Rate of Change"""
        period = 5 if self.trading_style == "intraday" else 12
        
        roc = ((self.data['Close'] - self.data['Close'].shift(period)) / self.data['Close'].shift(period)) * 100
        self.data['ROC'] = roc
        self.indicators['ROC'] = roc.iloc[-1]
        
        current_roc = roc.iloc[-1]
        if current_roc > 0:
            self.signals['ROC'] = {'signal': 'BULLISH', 'strength': min(abs(current_roc) * 5, 100), 'value': current_roc}
        else:
            self.signals['ROC'] = {'signal': 'BEARISH', 'strength': min(abs(current_roc) * 5, 100), 'value': current_roc}
    
    def calculate_ema_ribbons(self):
        """EMA Ribbons"""
        for period in self.ema_periods:
            self.data[f'EMA_{period}'] = self.data['Close'].ewm(span=period, adjust=False).mean()
        
        current_price = self.data['Close'].iloc[-1]
        
        # Get key EMAs
        short_ema = self.data[f'EMA_{self.ema_periods[0]}'].iloc[-1]
        mid_ema = self.data[f'EMA_{self.ema_periods[len(self.ema_periods)//2]}'].iloc[-1]
        long_ema = self.data[f'EMA_{self.ema_periods[-1]}'].iloc[-1]
        
        self.indicators[f'EMA_{self.ema_periods[0]}'] = short_ema
        self.indicators[f'EMA_{self.ema_periods[-1]}'] = long_ema
        
        # Check alignment
        emas_sorted = sorted([short_ema, mid_ema, long_ema])
        
        if emas_sorted == [long_ema, mid_ema, short_ema] and current_price > short_ema:
            self.signals['EMA_Ribbon'] = {'signal': 'STRONG_BULLISH', 'strength': 95, 'value': 'Perfect Bullish Alignment'}
        elif emas_sorted == [short_ema, mid_ema, long_ema] and current_price < short_ema:
            self.signals['EMA_Ribbon'] = {'signal': 'STRONG_BEARISH', 'strength': 95, 'value': 'Perfect Bearish Alignment'}
        elif current_price > long_ema:
            self.signals['EMA_Ribbon'] = {'signal': 'BULLISH', 'strength': 70, 'value': f'Above {self.ema_periods[-1]} EMA'}
        elif current_price < long_ema:
            self.signals['EMA_Ribbon'] = {'signal': 'BEARISH', 'strength': 70, 'value': f'Below {self.ema_periods[-1]} EMA'}
        else:
            self.signals['EMA_Ribbon'] = {'signal': 'NEUTRAL', 'strength': 50, 'value': 'Mixed'}
    
    def calculate_atr(self):
        """Average True Range"""
        period = 7 if self.trading_style == "intraday" else 14
        
        tr1 = self.data['High'] - self.data['Low']
        tr2 = abs(self.data['High'] - self.data['Close'].shift())
        tr3 = abs(self.data['Low'] - self.data['Close'].shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        self.data['ATR'] = atr
        self.indicators['ATR'] = atr.iloc[-1]
        
        # ATR as percentage of price
        current_price = self.data['Close'].iloc[-1]
        atr_pct = (atr.iloc[-1] / current_price) * 100
        
        self.signals['ATR'] = {'signal': 'VOLATILITY', 'strength': min(atr_pct * 20, 100), 'value': atr_pct}
    
    def calculate_support_resistance(self):
        """Calculate Support and Resistance levels"""
        lookback = 20 if self.trading_style == "intraday" else 50
        
        recent_high = self.data['High'].tail(lookback).max()
        recent_low = self.data['Low'].tail(lookback).min()
        
        # Pivot points
        pivot = (self.data['High'].iloc[-1] + self.data['Low'].iloc[-1] + self.data['Close'].iloc[-1]) / 3
        resistance1 = (2 * pivot) - self.data['Low'].iloc[-1]
        support1 = (2 * pivot) - self.data['High'].iloc[-1]
        resistance2 = pivot + (self.data['High'].iloc[-1] - self.data['Low'].iloc[-1])
        support2 = pivot - (self.data['High'].iloc[-1] - self.data['Low'].iloc[-1])
        
        self.indicators['Resistance_Strong'] = recent_high
        self.indicators['Resistance_1'] = resistance1
        self.indicators['Pivot'] = pivot
        self.indicators['Support_1'] = support1
        self.indicators['Support_Strong'] = recent_low
    
    # ==================== SCORING & RECOMMENDATION ====================
    
    def calculate_composite_score(self):
        """Calculate weighted composite score from all indicators"""
        bullish_score = 0
        bearish_score = 0
        total_weight = 0
        
        # Weight assignments based on trading style
        if self.trading_style == "intraday":
            weights = {
                'VWAP': 20,
                'MACD': 15,
                'RSI': 12,
                'ADX': 12,
                'EMA_Ribbon': 10,
                'OBV': 8,
                'CMF': 8,
                'Bollinger': 7,
                'VPT': 5,
                'CCI': 3,
                'ROC': 0,
                'ATR': 0
            }
        elif self.trading_style == "swing":
            weights = {
                'ADX': 15,
                'EMA_Ribbon': 15,
                'MACD': 12,
                'RSI': 10,
                'VWAP': 10,
                'OBV': 8,
                'CMF': 8,
                'VPT': 7,
                'Bollinger': 6,
                'CCI': 5,
                'ROC': 4,
                'ATR': 0
            }
        else:  # longterm
            weights = {
                'EMA_Ribbon': 20,
                'ADX': 15,
                'MACD': 12,
                'OBV': 10,
                'CMF': 10,
                'RSI': 8,
                'VPT': 8,
                'ROC': 7,
                'Bollinger': 5,
                'CCI': 5,
                'VWAP': 0,
                'ATR': 0
            }
        
        for indicator, signal_data in self.signals.items():
            if indicator not in weights:
                continue
            
            weight = weights[indicator]
            signal = signal_data['signal']
            strength = signal_data['strength']
            
            if 'BULLISH' in signal or 'OVERSOLD' in signal or 'UPTREND' in signal:
                bullish_score += (strength * weight) / 100
            elif 'BEARISH' in signal or 'OVERBOUGHT' in signal or 'DOWNTREND' in signal:
                bearish_score += (strength * weight) / 100
            
            total_weight += weight
        
        # Normalize scores
        if total_weight > 0:
            bullish_pct = (bullish_score / total_weight) * 100
            bearish_pct = (bearish_score / total_weight) * 100
        else:
            bullish_pct = bearish_pct = 50
        
        net_score = bullish_pct - bearish_pct
        
        return {
            'bullish_pct': bullish_pct,
            'bearish_pct': bearish_pct,
            'net_score': net_score,
            'confidence': max(bullish_pct, bearish_pct)
        }
    
    def generate_trading_recommendation(self):
        """Generate detailed trading recommendation with entry/exit prices"""
        score = self.calculate_composite_score()
        
        current_price = self.data['Close'].iloc[-1]
        atr = self.indicators['ATR']
        
        # Adjust thresholds based on trading style
        if self.trading_style == "intraday":
            strong_threshold = 25
            weak_threshold = 10
        elif self.trading_style == "swing":
            strong_threshold = 30
            weak_threshold = 10
        else:  # longterm
            strong_threshold = 35
            weak_threshold = 15
        
        # Determine regime
        if score['net_score'] > strong_threshold:
            regime = 'STRONG BULLISH'
            action = '🟢 STRONG BUY'
        elif score['net_score'] > weak_threshold:
            regime = 'BULLISH'
            action = '🟢 BUY'
        elif score['net_score'] < -strong_threshold:
            regime = 'STRONG BEARISH'
            action = '🔴 STRONG SELL'
        elif score['net_score'] < -weak_threshold:
            regime = 'BEARISH'
            action = '🔴 SELL'
        else:
            regime = 'NEUTRAL'
            action = '🟡 HOLD'
        
        # Calculate entry, stop-loss, and target prices
        if 'BUY' in action:
            entry_price = current_price
            stop_loss = entry_price - (atr * self.atr_multiplier)
            risk = entry_price - stop_loss
            target_price = entry_price + (risk * self.reward_risk_ratio)
            reward = target_price - entry_price
            
            target_conservative = self.indicators.get('Resistance_1', target_price)
            target_aggressive = self.indicators.get('Resistance_Strong', target_price)
            
        elif 'SELL' in action:
            entry_price = current_price
            stop_loss = entry_price + (atr * self.atr_multiplier)
            risk = stop_loss - entry_price
            target_price = entry_price - (risk * self.reward_risk_ratio)
            reward = entry_price - target_price
            
            target_conservative = self.indicators.get('Support_1', target_price)
            target_aggressive = self.indicators.get('Support_Strong', target_price)
            
        else:  # HOLD
            entry_price = current_price
            stop_loss = current_price - (atr * self.atr_multiplier)
            target_price = current_price + (atr * self.atr_multiplier * self.reward_risk_ratio)
            risk = atr * self.atr_multiplier
            reward = risk * self.reward_risk_ratio
            target_conservative = current_price
            target_aggressive = current_price
        
        # Calculate percentages
        risk_pct = (risk / entry_price) * 100
        reward_pct = (reward / entry_price) * 100
        rr_ratio = reward / risk if risk > 0 else 0
        
        # Time horizon
        if self.trading_style == "intraday":
            time_horizon = "Minutes to Hours"
        elif self.trading_style == "swing":
            time_horizon = "3-30 Days"
        else:
            time_horizon = "Months to Years"
        
        self.trading_recommendation = {
            'action': action,
            'regime': regime,
            'confidence': score['confidence'],
            'net_score': score['net_score'],
            'current_price': current_price,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'target_price': target_price,
            'target_conservative': target_conservative,
            'target_aggressive': target_aggressive,
            'risk': risk,
            'reward': reward,
            'risk_pct': risk_pct,
            'reward_pct': reward_pct,
            'rr_ratio': rr_ratio,
            'time_horizon': time_horizon
        }
        
        return self.trading_recommendation
    
    # ==================== ANALYSIS & DISPLAY ====================
    
    def run_full_analysis(self):
        """Run complete MIZAN analysis"""
        if not self.fetch_data():
            return None
        
        # Calculate all indicators
        self.calculate_vwap()
        self.calculate_obv()
        self.calculate_cmf()
        self.calculate_vpt()
        self.calculate_rsi()
        self.calculate_macd()
        self.calculate_adx()
        self.calculate_bollinger_bands()
        self.calculate_cci()
        self.calculate_roc()
        self.calculate_ema_ribbons()
        self.calculate_atr()
        self.calculate_support_resistance()
        
        # Generate recommendation
        recommendation = self.generate_trading_recommendation()
        
        return recommendation
    
    def display_analysis(self):
        """Display complete analysis"""
        rec = self.trading_recommendation
        
        print(f"\n{'='*95}")
        print(f"🎯 {self.strategy_name}")
        print(f"   {self.ticker} - {self.stock_name}")
        print(f"   Sector: {self.sector} | Industry: {self.industry}")
        print(f"   Market Cap: ₹{self.market_cap/10000000:.2f} Cr | PE Ratio: {self.pe_ratio:.2f}")
        print(f"{'='*95}")
        
        # Current Status
        print(f"\n📊 CURRENT STATUS:")
        print(f"{'─'*95}")
        print(f"   Current Price:        ₹{rec['current_price']:.2f}")
        print(f"   Market Regime:        {rec['regime']}")
        print(f"   Confidence Score:     {rec['confidence']:.1f}%")
        print(f"   Net Score:            {rec['net_score']:.1f}")
        print(f"   Time Horizon:         {rec['time_horizon']}")
        
        # Trading Recommendation
        print(f"\n{rec['action']}")
        print(f"{'─'*95}")
        print(f"   📍 Entry Price:       ₹{rec['entry_price']:.2f}")
        print(f"   🛑 Stop Loss:         ₹{rec['stop_loss']:.2f}  (Risk: ₹{rec['risk']:.2f} | {rec['risk_pct']:.2f}%)")
        print(f"   🎯 Target Price:      ₹{rec['target_price']:.2f}  (Reward: ₹{rec['reward']:.2f} | {rec['reward_pct']:.2f}%)")
        print(f"   📊 Risk/Reward Ratio: {rec['rr_ratio']:.1f}:1")
        
        # Alternative Targets
        print(f"\n🎯 ALTERNATIVE TARGETS:")
        print(f"{'─'*95}")
        print(f"   Conservative Target:  ₹{rec['target_conservative']:.2f}")
        print(f"   Aggressive Target:    ₹{rec['target_aggressive']:.2f}")
        
        # Support & Resistance
        print(f"\n📐 KEY LEVELS:")
        print(f"{'─'*95}")
        print(f"   Strong Resistance:    ₹{self.indicators.get('Resistance_Strong', 0):.2f}")
        print(f"   Resistance 1:         ₹{self.indicators.get('Resistance_1', 0):.2f}")
        print(f"   Pivot:                ₹{self.indicators.get('Pivot', 0):.2f}")
        print(f"   Support 1:            ₹{self.indicators.get('Support_1', 0):.2f}")
        print(f"   Strong Support:       ₹{self.indicators.get('Support_Strong', 0):.2f}")
        
        # Show key indicators summary
        print(f"\n🔍 KEY INDICATORS:")
        print(f"{'─'*95}")
        key_indicators = ['VWAP', 'RSI', 'MACD', 'ADX', 'EMA_Ribbon']
        for indicator in key_indicators:
            if indicator in self.signals:
                signal_data = self.signals[indicator]
                signal = signal_data['signal']
                
                if 'BULLISH' in signal or 'UPTREND' in signal or 'OVERSOLD' in signal:
                    emoji = '🟢'
                elif 'BEARISH' in signal or 'DOWNTREND' in signal or 'OVERBOUGHT' in signal:
                    emoji = '🔴'
                else:
                    emoji = '🟡'
                
                print(f"   {emoji} {indicator:15s}: {signal}")
        
        print(f"\n{'='*95}\n")
    
    def get_summary_row(self):
        """Get summary as dictionary for table display"""
        rec = self.trading_recommendation
        
        return {
            'Ticker': self.ticker.replace('.NS', ''),
            'Stock': self.stock_name[:25],
            'Sector': self.sector[:15],
            'Price': f"₹{rec['current_price']:.2f}",
            'Action': rec['action'],
            'Entry': f"₹{rec['entry_price']:.2f}",
            'Stop Loss': f"₹{rec['stop_loss']:.2f}",
            'Target': f"₹{rec['target_price']:.2f}",
            'Risk%': f"{rec['risk_pct']:.2f}%",
            'Reward%': f"{rec['reward_pct']:.2f}%",
            'R:R': f"{rec['rr_ratio']:.1f}:1",
            'Confidence': f"{rec['confidence']:.0f}%",
            'Score': f"{rec['net_score']:.1f}"
        }
    
    def get_detailed_summary(self):
        """Get detailed summary for comprehensive table"""
        rec = self.trading_recommendation
        
        # Count bullish/bearish signals
        bullish = sum(1 for s in self.signals.values() if 'BULLISH' in s['signal'] or 'OVERSOLD' in s['signal'] or 'UPTREND' in s['signal'])
        bearish = sum(1 for s in self.signals.values() if 'BEARISH' in s['signal'] or 'OVERBOUGHT' in s['signal'] or 'DOWNTREND' in s['signal'])
        neutral = len(self.signals) - bullish - bearish
        
        return {
            'Ticker': self.ticker.replace('.NS', ''),
            'Name': self.stock_name[:30],
            'Sector': self.sector[:20],
            'Industry': self.industry[:20],
            'Style': self.trading_style.upper()[:8],
            'Price': rec['current_price'],
            'Action': rec['action'].replace('🟢 ', '').replace('🔴 ', '').replace('🟡 ', ''),
            'Regime': rec['regime'],
            'Entry': rec['entry_price'],
            'Stop': rec['stop_loss'],
            'Target': rec['target_price'],
            'Risk_Rs': rec['risk'],
            'Reward_Rs': rec['reward'],
            'Risk_%': rec['risk_pct'],
            'Reward_%': rec['reward_pct'],
            'R:R': rec['rr_ratio'],
            'Confidence': rec['confidence'],
            'Net_Score': rec['net_score'],
            'Bullish_Signals': bullish,
            'Bearish_Signals': bearish,
            'Neutral_Signals': neutral,
            'RSI': self.indicators.get('RSI', 0),
            'ADX': self.indicators.get('ADX', 0),
            'VWAP': self.indicators.get('VWAP', 0),
            'Support': self.indicators.get('Support_Strong', 0),
            'Resistance': self.indicators.get('Resistance_Strong', 0),
            'Volatility_%': self.signals.get('ATR', {}).get('value', 0)
        }


# ==================== ENHANCED PORTFOLIO ANALYSIS WITH SUMMARY TABLES ====================

def analyze_multi_style_portfolio(tickers, styles=['intraday', 'swing', 'longterm']):
    """Analyze stocks across multiple trading styles with comprehensive summary tables"""
    
    print(f"\n{'='*95}")
    print(f"🚀 MIZAN NSE MULTI-STYLE TRADING SYSTEM")
    print(f"   Analysis Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*95}\n")
    
    all_results = {style: [] for style in styles}
    all_detailed = {style: [] for style in styles}
    
    for style in styles:
        print(f"\n{'#'*95}")
        print(f"📊 ANALYZING: {style.upper()} TRADING STRATEGY")
        print(f"{'#'*95}\n")
        
        for ticker in tickers:
            try:
                print(f"Analyzing {ticker} for {style}...")
                analyzer = MizanNSETradingSystem(ticker, trading_style=style)
                
                if analyzer.run_full_analysis():
                    analyzer.display_analysis()
                    all_results[style].append(analyzer.get_summary_row())
                    all_detailed[style].append(analyzer.get_detailed_summary())
                else:
                    print(f"⚠️  Skipping {ticker} - No data available\n")
                    
            except Exception as e:
                print(f"❌ Error analyzing {ticker}: {e}\n")
                continue
    
    # ==================== SUMMARY TABLES ====================
    
    print(f"\n{'='*110}")
    print(f"📊 COMPREHENSIVE PORTFOLIO SUMMARY TABLES")
    print(f"{'='*110}\n")
    
    # Table 1: Quick Summary by Style
    for style in styles:
        if all_results[style]:
            print(f"\n{'='*110}")
            print(f"📋 TABLE 1: {style.upper()} TRADING - QUICK SUMMARY")
            print(f"{'='*110}")
            df = pd.DataFrame(all_results[style])
            print(df.to_string(index=False))
            print(f"{'='*110}\n")
            
            # Export quick summary
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"MIZAN_{style.upper()}_QuickSummary_{timestamp}.csv"
            df.to_csv(filename, index=False)
            print(f"✓ Exported to: {filename}\n")
    
    # Table 2: Detailed Summary with All Indicators
    for style in styles:
        if all_detailed[style]:
            print(f"\n{'='*140}")
            print(f"📋 TABLE 2: {style.upper()} TRADING - DETAILED ANALYSIS")
            print(f"{'='*140}")
            df_detailed = pd.DataFrame(all_detailed[style])
            
            # Format numeric columns
            numeric_cols = ['Price', 'Entry', 'Stop', 'Target', 'Risk_Rs', 'Reward_Rs', 
                          'Risk_%', 'Reward_%', 'R:R', 'Confidence', 'Net_Score', 
                          'RSI', 'ADX', 'VWAP', 'Support', 'Resistance', 'Volatility_%']
            
            for col in numeric_cols:
                if col in df_detailed.columns:
                    df_detailed[col] = pd.to_numeric(df_detailed[col], errors='coerce').round(2)
            
            print(df_detailed.to_string(index=False))
            print(f"{'='*140}\n")
            
            # Export detailed summary
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"MIZAN_{style.upper()}_DetailedAnalysis_{timestamp}.csv"
            df_detailed.to_csv(filename, index=False)
            print(f"✓ Exported to: {filename}\n")
    
    # Table 3: Combined Buy/Sell Recommendations
    print(f"\n{'='*110}")
    print(f"📋 TABLE 3: COMBINED BUY/SELL RECOMMENDATIONS (ALL STYLES)")
    print(f"{'='*110}")
    
    combined_recommendations = []
    for style in styles:
        for result in all_results[style]:
            combined_recommendations.append({
                'Style': style.upper(),
                'Ticker': result['Ticker'],
                'Stock': result['Stock'],
                'Price': result['Price'],
                'Action': result['Action'],
                'Entry': result['Entry'],
                'Stop Loss': result['Stop Loss'],
                'Target': result['Target'],
                'R:R': result['R:R'],
                'Confidence': result['Confidence']
            })
    
    if combined_recommendations:
        df_combined = pd.DataFrame(combined_recommendations)
        
        # Sort by Action (BUY first, then SELL, then HOLD)
        action_order = {'🟢 STRONG BUY': 0, '🟢 BUY': 1, '🟡 HOLD': 2, '🔴 SELL': 3, '🔴 STRONG SELL': 4}
        df_combined['Sort_Order'] = df_combined['Action'].map(action_order)
        df_combined = df_combined.sort_values('Sort_Order').drop('Sort_Order', axis=1)
        
        print(df_combined.to_string(index=False))
        print(f"{'='*110}\n")
        
        # Export combined
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"MIZAN_Combined_Recommendations_{timestamp}.csv"
        df_combined.to_csv(filename, index=False)
        print(f"✓ Exported to: {filename}\n")
    
    # Table 4: Top Opportunities
    print(f"\n{'='*110}")
    print(f"📋 TABLE 4: TOP TRADING OPPORTUNITIES (Sorted by Confidence)")
    print(f"{'='*110}")
    
    top_opportunities = []
    for style in styles:
        for detail in all_detailed[style]:
            if 'BUY' in detail['Action'] or 'SELL' in detail['Action']:
                top_opportunities.append({
                    'Ticker': detail['Ticker'],
                    'Name': detail['Name'][:25],
                    'Style': detail['Style'],
                    'Action': detail['Action'],
                    'Price': f"₹{detail['Price']:.2f}",
                    'Entry': f"₹{detail['Entry']:.2f}",
                    'Target': f"₹{detail['Target']:.2f}",
                    'Reward_%': f"{detail['Reward_%']:.2f}%",
                    'R:R': f"{detail['R:R']:.1f}:1",
                    'Confidence': f"{detail['Confidence']:.0f}%",
                    'Net_Score': f"{detail['Net_Score']:.1f}",
                    'Regime': detail['Regime']
                })
    
    if top_opportunities:
        df_top = pd.DataFrame(top_opportunities)
        
        # Sort by confidence descending
        df_top['Conf_Sort'] = df_top['Confidence'].str.replace('%', '').astype(float)
        df_top = df_top.sort_values('Conf_Sort', ascending=False).drop('Conf_Sort', axis=1)
        
        print(df_top.head(15).to_string(index=False))  # Show top 15
        print(f"{'='*110}\n")
        
        # Export top opportunities
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"MIZAN_Top_Opportunities_{timestamp}.csv"
        df_top.to_csv(filename, index=False)
        print(f"✓ Exported to: {filename}\n")
    
    # Table 5: Signal Distribution Analysis
    print(f"\n{'='*110}")
    print(f"📋 TABLE 5: SIGNAL DISTRIBUTION ANALYSIS")
    print(f"{'='*110}")
    
    signal_analysis = []
    for style in styles:
        for detail in all_detailed[style]:
            signal_analysis.append({
                'Style': detail['Style'],
                'Ticker': detail['Ticker'],
                'Stock': detail['Name'][:20],
                'Action': detail['Action'],
                'Bullish_Signals': detail['Bullish_Signals'],
                'Bearish_Signals': detail['Bearish_Signals'],
                'Neutral_Signals': detail['Neutral_Signals'],
                'Total_Signals': detail['Bullish_Signals'] + detail['Bearish_Signals'] + detail['Neutral_Signals'],
                'Bullish_%': f"{(detail['Bullish_Signals'] / (detail['Bullish_Signals'] + detail['Bearish_Signals'] + detail['Neutral_Signals']) * 100):.1f}%",
                'Net_Score': f"{detail['Net_Score']:.1f}"
            })
    
    if signal_analysis:
        df_signals = pd.DataFrame(signal_analysis)
        print(df_signals.to_string(index=False))
        print(f"{'='*110}\n")
        
        # Export signal analysis
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"MIZAN_Signal_Analysis_{timestamp}.csv"
        df_signals.to_csv(filename, index=False)
        print(f"✓ Exported to: {filename}\n")
    
    # Table 6: Risk-Reward Summary
    print(f"\n{'='*110}")
    print(f"📋 TABLE 6: RISK-REWARD ANALYSIS")
    print(f"{'='*110}")
    
    rr_analysis = []
    for style in styles:
        for detail in all_detailed[style]:
            if 'BUY' in detail['Action'] or 'SELL' in detail['Action']:
                rr_analysis.append({
                    'Ticker': detail['Ticker'],
                    'Stock': detail['Name'][:20],
                    'Style': detail['Style'],
                    'Action': detail['Action'],
                    'Entry': f"₹{detail['Entry']:.2f}",
                    'Stop': f"₹{detail['Stop']:.2f}",
                    'Target': f"₹{detail['Target']:.2f}",
                    'Risk_Rs': f"₹{detail['Risk_Rs']:.2f}",
                    'Reward_Rs': f"₹{detail['Reward_Rs']:.2f}",
                    'Risk_%': f"{detail['Risk_%']:.2f}%",
                    'Reward_%': f"{detail['Reward_%']:.2f}%",
                    'R:R_Ratio': f"{detail['R:R']:.1f}:1",
                    'Volatility': f"{detail['Volatility_%']:.2f}%"
                })
    
    if rr_analysis:
        df_rr = pd.DataFrame(rr_analysis)
        
        # Sort by R:R ratio
        df_rr['RR_Sort'] = df_rr['R:R_Ratio'].str.replace(':1', '').astype(float)
        df_rr = df_rr.sort_values('RR_Sort', ascending=False).drop('RR_Sort', axis=1)
        
        print(df_rr.to_string(index=False))
        print(f"{'='*110}\n")
        
        # Export R:R analysis
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"MIZAN_RiskReward_Analysis_{timestamp}.csv"
        df_rr.to_csv(filename, index=False)
        print(f"✓ Exported to: {filename}\n")
    
    # Summary Statistics
    print(f"\n{'='*110}")
    print(f"📊 PORTFOLIO STATISTICS SUMMARY")
    print(f"{'='*110}\n")
    
    for style in styles:
        if all_results[style]:
            print(f"{style.upper()} STATISTICS:")
            print(f"{'─'*50}")
            
            actions = [r['Action'] for r in all_results[style]]
            buy_count = sum(1 for a in actions if 'BUY' in a)
            sell_count = sum(1 for a in actions if 'SELL' in a)
            hold_count = sum(1 for a in actions if 'HOLD' in a)
            
            print(f"  Total Stocks Analyzed:    {len(all_results[style])}")
            print(f"  🟢 Buy Signals:           {buy_count} ({buy_count/len(all_results[style])*100:.1f}%)")
            print(f"  🔴 Sell Signals:          {sell_count} ({sell_count/len(all_results[style])*100:.1f}%)")
            print(f"  🟡 Hold Signals:          {hold_count} ({hold_count/len(all_results[style])*100:.1f}%)")
            
            # Average metrics
            if all_detailed[style]:
                avg_confidence = np.mean([d['Confidence'] for d in all_detailed[style]])
                avg_rr = np.mean([d['R:R'] for d in all_detailed[style]])
                avg_reward = np.mean([d['Reward_%'] for d in all_detailed[style] if 'BUY' in d['Action'] or 'SELL' in d['Action']])
                
                print(f"  Average Confidence:       {avg_confidence:.1f}%")
                print(f"  Average R:R Ratio:        {avg_rr:.2f}:1")
                print(f"  Average Reward %:         {avg_reward:.2f}%")
            
            print()
    
    print(f"{'='*110}")
    print(f"✅ Multi-Style Portfolio Analysis Complete!")
    print(f"   All tables exported to CSV files")
    print(f"{'='*110}\n")


# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    
    # Comprehensive NSE stock list
    nse_tickers = [
        'RELIANCE',    # Reliance Industries
        'TCS',         # Tata Consultancy Services
        'INFY',        # Infosys
        'HDFCBANK',    # HDFC Bank
        'ICICIBANK',   # ICICI Bank
        'HINDUNILVR',  # Hindustan Unilever
        'BAJFINANCE',  # Bajaj Finance
        'BHARTIARTL',  # Bharti Airtel
        'ITC',         # ITC Limited
        'SBIN',        # State Bank of India
        'KOTAKBANK',   # Kotak Mahindra Bank
        'LT',          # Larsen & Toubro
        'ASIANPAINT',  # Asian Paints
        'AXISBANK',    # Axis Bank
        'MARUTI',      # Maruti Suzuki
    ]
    
    print("\n" + "="*95)
    print("🎯 MIZAN NSE TRADING SYSTEM - CHOOSE YOUR STRATEGY")
    print("="*95)
    print("1. ⚡ INTRADAY   - Minutes to Hours (5-min candles, Fast signals)")
    print("2. 📊 SWING      - 3-30 Days (Daily candles, Medium-term)")
    print("3. 📈 LONG-TERM  - Months to Years (Weekly candles, Investment)")
    print("4. 🔄 ALL STYLES - Compare all three strategies with FULL SUMMARY TABLES")
    print("="*95 + "\n")
    
    choice = input("Enter your choice (1/2/3/4): ").strip()
    
    if choice == '4':
        print("\n🔄 Running ALL STYLES Analysis with Comprehensive Summary Tables...\n")
        analyze_multi_style_portfolio(nse_tickers, ['intraday', 'swing', 'longterm'])
    
    else:
        # Single style analysis with summary table
        style_map = {'1': 'intraday', '2': 'swing', '3': 'longterm'}
        selected_style = style_map.get(choice, 'swing')
        
        print(f"\n📊 Running {selected_style.upper()} Analysis...\n")
        
        results = []
        for ticker in nse_tickers:
            try:
                analyzer = MizanNSETradingSystem(ticker, trading_style=selected_style)
                if analyzer.run_full_analysis():
                    analyzer.display_analysis()
                    results.append(analyzer.get_summary_row())
            except Exception as e:
                print(f"Error: {e}\n")
        
        # Display summary table
        if results:
            print(f"\n{'='*110}")
            print(f"📋 {selected_style.upper()} TRADING - SUMMARY TABLE")
            print(f"{'='*110}")
            df = pd.DataFrame(results)
            print(df.to_string(index=False))
            print(f"{'='*110}\n")
            
            # Export
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"MIZAN_{selected_style.upper()}_Summary_{timestamp}.csv"
            df.to_csv(filename, index=False)
            print(f"✓ Summary exported to: {filename}\n")
    
    print("\n✅ Analysis Complete!\n")