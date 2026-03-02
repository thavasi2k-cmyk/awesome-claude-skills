"""
NSE Stock Analysis and Forecasting System
Using LSTM and Random Forest Models
Fetches live data from Yahoo Finance India
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import sys
import os

# Set style for better looking charts
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class NSEStockAnalyzer:
    def __init__(self, ticker, period='2y'):
        self.ticker = ticker
        self.nse_ticker = f"{ticker}.NS" if not ticker.endswith('.NS') else ticker
        self.period = period
        self.data = None
        self.current_price = None
        self.lstm_prediction = None
        self.rf_prediction = None
        self.ensemble_prediction = None
        self.signal = None
        self.stop_loss = None
        self.target_10 = None
        self.target_15 = None
        self.confidence = None
        
    def fetch_data(self):
        """Fetch stock data from Yahoo Finance for NSE"""
        try:
            print(f"Fetching data for {self.nse_ticker}...")
            stock = yf.Ticker(self.nse_ticker)
            self.data = stock.history(period=self.period)
            
            if self.data.empty:
                print(f"❌ No data found for {self.nse_ticker}")
                return False
            
            self.current_price = self.data['Close'].iloc[-1]
            print(f"✓ Data fetched successfully. Current Price: ₹{self.current_price:.2f}")
            return True
        except Exception as e:
            print(f"❌ Error fetching data for {self.nse_ticker}: {str(e)}")
            return False
    
    def calculate_technical_indicators(self):
        """Calculate technical indicators"""
        df = self.data.copy()
        
        # Moving averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        # ATR (Average True Range)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        
        # Price momentum
        df['ROC'] = ((df['Close'] - df['Close'].shift(12)) / df['Close'].shift(12)) * 100
        
        self.data = df.dropna()
        return self.data
    
    def prepare_lstm_data(self, lookback=60):
        """Prepare data for LSTM model"""
        data = self.data['Close'].values.reshape(-1, 1)
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        return X, y, scaler
    
    def build_lstm_model(self, input_shape):
        """Build LSTM model"""
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(units=50, return_sequences=True),
            Dropout(0.2),
            LSTM(units=50),
            Dropout(0.2),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        return model
    
    def predict_lstm(self, days_ahead=30):
        """Make predictions using LSTM"""
        try:
            lookback = 60
            X, y, scaler = self.prepare_lstm_data(lookback)
            
            # Split data
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Build and train model
            model = self.build_lstm_model((X_train.shape[1], 1))
            
            early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
            
            model.fit(X_train, y_train, epochs=50, batch_size=32, 
                     callbacks=[early_stop], verbose=0)
            
            # Make prediction
            last_sequence = X[-1].reshape(1, lookback, 1)
            
            predictions = []
            current_sequence = last_sequence.copy()
            
            for _ in range(days_ahead):
                pred = model.predict(current_sequence, verbose=0)
                predictions.append(pred[0, 0])
                
                # Update sequence
                current_sequence = np.roll(current_sequence, -1, axis=1)
                current_sequence[0, -1, 0] = pred[0, 0]
            
            # Inverse transform predictions
            predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
            
            self.lstm_prediction = predictions[-1][0]
            
            return self.lstm_prediction
            
        except Exception as e:
            print(f"Error in LSTM prediction: {str(e)}")
            self.lstm_prediction = self.current_price
            return self.lstm_prediction
    
    def prepare_rf_features(self):
        """Prepare features for Random Forest"""
        df = self.data.copy()
        
        # Create features
        features = pd.DataFrame()
        features['SMA_20'] = df['SMA_20']
        features['SMA_50'] = df['SMA_50']
        features['RSI'] = df['RSI']
        features['MACD'] = df['MACD']
        features['ATR'] = df['ATR']
        features['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        features['Price_to_SMA20'] = df['Close'] / df['SMA_20']
        features['ROC'] = df['ROC']
        features['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        # Target: next day's price
        target = df['Close'].shift(-1)
        
        # Remove NaN values
        features = features[:-1]
        target = target[:-1]
        
        return features.dropna(), target.dropna()
    
    def predict_random_forest(self, days_ahead=30):
        """Make predictions using Random Forest"""
        try:
            X, y = self.prepare_rf_features()
            
            # Split data
            train_size = int(len(X) * 0.8)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]
            
            # Train Random Forest
            rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, 
                                            random_state=42, n_jobs=-1)
            rf_model.fit(X_train, y_train)
            
            # Make prediction for the next period
            last_features = X.iloc[-1:].values
            
            predictions = []
            for _ in range(days_ahead):
                pred = rf_model.predict(last_features)[0]
                predictions.append(pred)
            
            self.rf_prediction = predictions[-1]
            
            return self.rf_prediction
            
        except Exception as e:
            print(f"Error in Random Forest prediction: {str(e)}")
            self.rf_prediction = self.current_price
            return self.rf_prediction
    
    def calculate_ensemble_prediction(self):
        """Combine LSTM and RF predictions"""
        # Weighted average (60% LSTM, 40% RF)
        self.ensemble_prediction = (0.6 * self.lstm_prediction + 0.4 * self.rf_prediction)
        return self.ensemble_prediction
    
    def calculate_vtr_stop_loss(self):
        """Calculate Volatility-based Trailing Stop Loss"""
        atr = self.data['ATR'].iloc[-1]
        # VTR Stop Loss = Current Price - (2 * ATR)
        self.stop_loss = self.current_price - (2 * atr)
        return self.stop_loss
    
    def calculate_targets(self):
        """Calculate target prices"""
        self.target_10 = self.current_price * 1.10  # 10% target
        self.target_15 = self.current_price * 1.15  # 15% target
        return self.target_10, self.target_15
    
    def generate_signal(self):
        """Generate Buy/Sell/Hold signal"""
        price_change_pct = ((self.ensemble_prediction - self.current_price) / self.current_price) * 100
        
        # Get latest technical indicators
        latest = self.data.iloc[-1]
        rsi = latest['RSI']
        macd = latest['MACD']
        signal_line = latest['Signal_Line']
        sma_20 = latest['SMA_20']
        sma_50 = latest['SMA_50']
        
        # Scoring system
        score = 0
        
        # Price prediction signal
        if price_change_pct > 5:
            score += 3
        elif price_change_pct > 2:
            score += 2
        elif price_change_pct < -3:
            score -= 3
        elif price_change_pct < -1:
            score -= 2
        
        # RSI signal
        if rsi < 30:
            score += 2  # Oversold
        elif rsi > 70:
            score -= 2  # Overbought
        elif 40 < rsi < 60:
            score += 1  # Neutral zone
        
        # MACD signal
        if macd > signal_line:
            score += 1
        else:
            score -= 1
        
        # Moving average signal
        if self.current_price > sma_20 > sma_50:
            score += 2  # Bullish trend
        elif self.current_price < sma_20 < sma_50:
            score -= 2  # Bearish trend
        
        # Generate signal based on score
        if score >= 5:
            self.signal = "BUY"
            self.confidence = "High"
        elif score >= 3:
            self.signal = "BUY"
            self.confidence = "Medium"
        elif score <= -5:
            self.signal = "SELL"
            self.confidence = "High"
        elif score <= -3:
            self.signal = "SELL"
            self.confidence = "Medium"
        else:
            self.signal = "HOLD"
            self.confidence = "Low"
        
        return self.signal, self.confidence
    
    def analyze(self):
        """Complete analysis pipeline"""
        if not self.fetch_data():
            return None
        
        self.calculate_technical_indicators()
        
        print("Running LSTM prediction...")
        self.predict_lstm()
        
        print("Running Random Forest prediction...")
        self.predict_random_forest()
        
        self.calculate_ensemble_prediction()
        self.calculate_vtr_stop_loss()
        self.calculate_targets()
        self.generate_signal()
        
        return self.get_results()
    
    def get_results(self):
        """Return analysis results"""
        return {
            'Ticker': self.ticker,
            'Current Price': f"₹{self.current_price:.2f}",
            'LSTM Prediction': f"₹{self.lstm_prediction:.2f}",
            'RF Prediction': f"₹{self.rf_prediction:.2f}",
            'Ensemble Prediction': f"₹{self.ensemble_prediction:.2f}",
            'Target 10%': f"₹{self.target_10:.2f}",
            'Target 15%': f"₹{self.target_15:.2f}",
            'VTR Stop Loss': f"₹{self.stop_loss:.2f}",
            'Signal': self.signal,
            'Confidence': self.confidence
        }
    
    def plot_analysis(self, save_path=None):
        """Generate comprehensive analysis charts"""
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Price and Moving Averages
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2, color='#2E86AB')
        ax1.plot(self.data.index, self.data['SMA_20'], label='SMA 20', linewidth=1.5, color='#A23B72')
        ax1.plot(self.data.index, self.data['SMA_50'], label='SMA 50', linewidth=1.5, color='#F18F01')
        ax1.set_title(f'{self.ticker} - Price & Moving Averages', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Price (₹)')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        
        # 2. Bollinger Bands
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2, color='#2E86AB')
        ax2.plot(self.data.index, self.data['BB_Upper'], label='Upper Band', linewidth=1, 
                linestyle='--', color='red', alpha=0.7)
        ax2.plot(self.data.index, self.data['BB_Middle'], label='Middle Band', linewidth=1, 
                linestyle='--', color='gray', alpha=0.7)
        ax2.plot(self.data.index, self.data['BB_Lower'], label='Lower Band', linewidth=1, 
                linestyle='--', color='green', alpha=0.7)
        ax2.fill_between(self.data.index, self.data['BB_Upper'], self.data['BB_Lower'], alpha=0.1)
        ax2.set_title(f'{self.ticker} - Bollinger Bands', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Price (₹)')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        # 3. Volume
        ax3 = plt.subplot(3, 3, 3)
        colors = ['green' if self.data['Close'].iloc[i] > self.data['Close'].iloc[i-1] 
                 else 'red' for i in range(1, len(self.data))]
        colors = ['gray'] + colors
        ax3.bar(self.data.index, self.data['Volume'], color=colors, alpha=0.6)
        ax3.plot(self.data.index, self.data['Volume_SMA'], label='Volume SMA', 
                linewidth=2, color='blue')
        ax3.set_title(f'{self.ticker} - Volume Analysis', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Volume')
        ax3.legend(loc='best')
        ax3.grid(True, alpha=0.3)
        
        # 4. RSI
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(self.data.index, self.data['RSI'], linewidth=2, color='purple')
        ax4.axhline(y=70, color='r', linestyle='--', label='Overbought (70)', alpha=0.7)
        ax4.axhline(y=30, color='g', linestyle='--', label='Oversold (30)', alpha=0.7)
        ax4.axhline(y=50, color='gray', linestyle=':', alpha=0.5)
        ax4.fill_between(self.data.index, 30, 70, alpha=0.1, color='yellow')
        ax4.set_title(f'{self.ticker} - RSI (14)', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('RSI')
        ax4.set_ylim(0, 100)
        ax4.legend(loc='best')
        ax4.grid(True, alpha=0.3)
        
        # 5. MACD
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(self.data.index, self.data['MACD'], label='MACD', linewidth=2, color='blue')
        ax5.plot(self.data.index, self.data['Signal_Line'], label='Signal Line', 
                linewidth=2, color='red')
        histogram = self.data['MACD'] - self.data['Signal_Line']
        colors = ['green' if val > 0 else 'red' for val in histogram]
        ax5.bar(self.data.index, histogram, color=colors, alpha=0.3, label='Histogram')
        ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax5.set_title(f'{self.ticker} - MACD', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Date')
        ax5.set_ylabel('MACD')
        ax5.legend(loc='best')
        ax5.grid(True, alpha=0.3)
        
        # 6. ATR
        ax6 = plt.subplot(3, 3, 6)
        ax6.plot(self.data.index, self.data['ATR'], linewidth=2, color='orange')
        ax6.fill_between(self.data.index, self.data['ATR'], alpha=0.3, color='orange')
        ax6.set_title(f'{self.ticker} - Average True Range (ATR)', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Date')
        ax6.set_ylabel('ATR')
        ax6.grid(True, alpha=0.3)
        
        # 7. Price Prediction Comparison
        ax7 = plt.subplot(3, 3, 7)
        models = ['Current\nPrice', 'LSTM\nPrediction', 'Random Forest\nPrediction', 
                 'Ensemble\nPrediction']
        values = [self.current_price, self.lstm_prediction, self.rf_prediction, 
                 self.ensemble_prediction]
        colors_bar = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        bars = ax7.bar(models, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width()/2., height,
                    f'₹{value:.2f}',
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        ax7.set_title(f'{self.ticker} - Price Predictions', fontsize=12, fontweight='bold')
        ax7.set_ylabel('Price (₹)')
        ax7.grid(True, alpha=0.3, axis='y')
        
        # 8. Targets and Stop Loss
        ax8 = plt.subplot(3, 3, 8)
        levels = ['Current\nPrice', 'Target\n10%', 'Target\n15%', 'Stop\nLoss']
        level_values = [self.current_price, self.target_10, self.target_15, self.stop_loss]
        colors_levels = ['blue', 'green', 'darkgreen', 'red']
        
        bars = ax8.barh(levels, level_values, color=colors_levels, alpha=0.7, 
                       edgecolor='black', linewidth=1.5)
        
        for bar, value in zip(bars, level_values):
            width = bar.get_width()
            ax8.text(width, bar.get_y() + bar.get_height()/2.,
                    f' ₹{value:.2f}',
                    ha='left', va='center', fontweight='bold', fontsize=10)
        
        ax8.set_title(f'{self.ticker} - Price Levels', fontsize=12, fontweight='bold')
        ax8.set_xlabel('Price (₹)')
        ax8.grid(True, alpha=0.3, axis='x')
        
        # 9. Signal Summary
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        
        signal_color = {'BUY': 'green', 'SELL': 'red', 'HOLD': 'orange'}
        
        summary_text = f"""
        📊 ANALYSIS SUMMARY
        {'='*40}
        
        Ticker: {self.ticker}
        Current Price: ₹{self.current_price:.2f}
        
        🎯 Predictions:
        LSTM: ₹{self.lstm_prediction:.2f}
        Random Forest: ₹{self.rf_prediction:.2f}
        Ensemble: ₹{self.ensemble_prediction:.2f}
        
        📈 Targets:
        10% Target: ₹{self.target_10:.2f}
        15% Target: ₹{self.target_15:.2f}
        
        🛡️ Risk Management:
        VTR Stop Loss: ₹{self.stop_loss:.2f}
        
        ⚡ Trading Signal: {self.signal}
        Confidence: {self.confidence}
        
        Latest Indicators:
        RSI: {self.data['RSI'].iloc[-1]:.2f}
        MACD: {self.data['MACD'].iloc[-1]:.2f}
        """
        
        ax9.text(0.1, 0.5, summary_text, transform=ax9.transAxes,
                fontsize=11, verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Add signal indicator
        signal_box_color = signal_color[self.signal]
        ax9.add_patch(plt.Rectangle((0.75, 0.35), 0.2, 0.15, 
                                    transform=ax9.transAxes,
                                    facecolor=signal_box_color, alpha=0.7,
                                    edgecolor='black', linewidth=2))
        ax9.text(0.85, 0.425, self.signal, transform=ax9.transAxes,
                fontsize=20, fontweight='bold', ha='center', va='center',
                color='white')
        
        plt.suptitle(f'NSE Stock Analysis - {self.ticker}', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Chart saved to: {save_path}")
        
        return fig


def read_tickers_from_file(filename):
    """Read stock tickers from text file"""
    try:
        with open(filename, 'r') as f:
            tickers = [line.strip() for line in f if line.strip()]
        return tickers
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found!")
        return []


def main():
    """Main execution function"""
    print("=" * 80)
    print("NSE STOCK ANALYSIS SYSTEM")
    print("Using LSTM and Random Forest Models")
    print("=" * 80)
    print()
    
    # Read tickers from file
    ticker_file = 'nse_tickers.txt'
    
    if not os.path.exists(ticker_file):
        print(f"⚠️  Ticker file '{ticker_file}' not found!")
        print("Creating sample ticker file...")
        
        sample_tickers = [    'FEDERALBNK',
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
        with open(ticker_file, 'w') as f:
            for ticker in sample_tickers:
                f.write(f"{ticker}\n")
        
        print(f"✓ Sample ticker file created with: {', '.join(sample_tickers)}")
        print()
    
    tickers = read_tickers_from_file(ticker_file)
    
    if not tickers:
        print("No tickers found. Exiting...")
        return
    
    print(f"Found {len(tickers)} tickers to analyze: {', '.join(tickers)}")
    print()
    
    # Analyze each stock
    results = []
    
    for i, ticker in enumerate(tickers, 1):
        print(f"\n{'='*80}")
        print(f"Analyzing {i}/{len(tickers)}: {ticker}")
        print('='*80)
        
        analyzer = NSEStockAnalyzer(ticker, period='2y')
        result = analyzer.analyze()
        
        if result:
            results.append(result)
            
            # Generate chart
            # OLD (Linux-specific):
#OUTPUT_DIR = '/mnt/user-data/outputs/'

            # NEW (Cross-platform):
            OUTPUT_DIR = os.path.join(os.getcwd(), 'stock_analysis_output')
            os.makedirs(OUTPUT_DIR, exist_ok=True)

            # Path construction:
            chart_path = os.path.join(OUTPUT_DIR, f'{ticker}_analysis.png')
            analyzer.plot_analysis(save_path=chart_path)
            plt.close()
    
    # Create results table
    if results:
        print("\n" + "="*80)
        print("ANALYSIS RESULTS - ALL STOCKS")
        print("="*80)
        
        df_results = pd.DataFrame(results)
        
        # Save to CSV
        output_file = 'ML_trade_analysis_summary.csv'
        df_results.to_csv(output_file, index=False)
        print(f"\n✓ Summary saved to: {os.path.abspath(output_file)}")
        
        # Display table
        print("\n" + df_results.to_string(index=False))
        print()
        
        # Create summary visualization
        create_summary_chart(results)
        
        print(f"\n✓ Analysis complete!")
        print(f"✓ Results saved to: {csv_path}")
        print(f"✓ Individual charts saved for each stock")
        print(f"✓ Summary chart saved")
    else:
        print("\n❌ No results to display. All analyses failed.")


def create_summary_chart(results):
    """Create a summary comparison chart for all stocks"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    tickers = [r['Ticker'] for r in results]
    
    # Extract numeric values
    current_prices = [float(r['Current Price'].replace('₹', '').replace(',', '')) for r in results]
    ensemble_pred = [float(r['Ensemble Prediction'].replace('₹', '').replace(',', '')) for r in results]
    target_10 = [float(r['Target 10%'].replace('₹', '').replace(',', '')) for r in results]
    stop_loss = [float(r['VTR Stop Loss'].replace('₹', '').replace(',', '')) for r in results]
    
    # 1. Current Prices
    ax1 = axes[0, 0]
    bars1 = ax1.bar(tickers, current_prices, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.set_title('Current Stock Prices', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price (₹)', fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')
    for bar, price in zip(bars1, current_prices):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'₹{price:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 2. Price vs Prediction
    ax2 = axes[0, 1]
    x = np.arange(len(tickers))
    width = 0.35
    bars1 = ax2.bar(x - width/2, current_prices, width, label='Current Price', 
                    color='steelblue', alpha=0.7, edgecolor='black')
    bars2 = ax2.bar(x + width/2, ensemble_pred, width, label='Predicted Price', 
                    color='coral', alpha=0.7, edgecolor='black')
    ax2.set_title('Current vs Predicted Prices', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Price (₹)', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 3. Trading Signals
    ax3 = axes[1, 0]
    signals = [r['Signal'] for r in results]
    signal_colors = {'BUY': 'green', 'SELL': 'red', 'HOLD': 'orange'}
    colors = [signal_colors[s] for s in signals]
    bars3 = ax3.bar(tickers, [1]*len(tickers), color=colors, alpha=0.7, edgecolor='black')
    ax3.set_title('Trading Signals', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 1.5)
    ax3.set_yticks([])
    for bar, signal, conf in zip(bars3, signals, [r['Confidence'] for r in results]):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height()/2.,
                f'{signal}\n({conf})', ha='center', va='center', 
                fontsize=11, fontweight='bold', color='white')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Risk-Reward Ratio
    ax4 = axes[1, 1]
    upside = [(t - c) / c * 100 for t, c in zip(target_10, current_prices)]
    downside = [(c - s) / c * 100 for c, s in zip(current_prices, stop_loss)]
    
    x = np.arange(len(tickers))
    width = 0.35
    bars1 = ax4.bar(x - width/2, upside, width, label='Upside (10% Target)', 
                    color='green', alpha=0.7, edgecolor='black')
    bars2 = ax4.bar(x + width/2, downside, width, label='Downside (Stop Loss)', 
                    color='red', alpha=0.7, edgecolor='black')
    ax4.set_title('Risk-Reward Analysis', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Percentage (%)', fontsize=12)
    ax4.set_xticks(x)
    ax4.set_xticklabels(tickers)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.suptitle('NSE Stock Analysis - Summary Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    summary_path = '/mnt/user-data/outputs/summary_analysis.png'
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    print(f"Summary chart saved to: {summary_path}")
    plt.close()


if __name__ == "__main__":
    main()