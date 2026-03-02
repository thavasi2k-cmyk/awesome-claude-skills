import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from datetime import datetime

# ==========================================
#ticker_symbol = "INFY.NS" 
ticker_symbol = "SBIN.NS" 
# ==========================================

# 1. LIVE DATA
data = yf.download(ticker_symbol, period="3y", interval="1d")
if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.get_level_values(0)

# 2. FEATURE ENGINEERING
data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
data['Volatility'] = data['Log_Returns'].rolling(window=10).std()

# ATR for Stop Loss
high_low = data['High'] - data['Low']
high_cp = np.abs(data['High'] - data['Close'].shift(1))
low_cp = np.abs(data['Low'] - data['Close'].shift(1))
data['ATR'] = pd.concat([high_low, high_cp, low_cp], axis=1).max(axis=1).rolling(window=14).mean()

# MACD for Momentum
data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
data['MACD'] = data['EMA_12'] - data['EMA_26']
data['MACD_Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

df = data.dropna().copy()

# 3. GMM REGIME MODELING
model = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
df['State'] = model.fit_predict(df[['Log_Returns', 'Volatility']].values)
stats = df.groupby('State')['Log_Returns'].mean()
bull_v = stats.idxmax()
label_map = {bull_v: 'Bull'} # We only care about identifying the Bull state
df['Label'] = df['State'].map(lambda x: 'Bull' if x == bull_v else 'Non-Bull')

# 4. BACKTEST LOGIC (RELAXED)
df_3m = df[df.index >= (df.index[-1] - pd.DateOffset(months=3))].copy()
trades, strategy_rets = [], []
active_pos, sl_price, tp_price = None, None, None
be_triggered = False

for i in range(len(df_3m)):
    row = df_3m.iloc[i]
    curr_price = float(row['Close'])
    
    if active_pos is not None:
        # Break-Even at 5%
        if not be_triggered and curr_price >= active_pos * 1.05:
            sl_price = active_pos
            be_triggered = True

        hit_sl, hit_tp = curr_price <= sl_price, curr_price >= tp_price
        reg_exit = row['Label'] != 'Bull'
        
        if hit_sl or hit_tp or reg_exit:
            trades.append({'Type': 'SELL', 'Date': df_3m.index[i].date(), 'Price': round(curr_price, 2), 
                           'Profit': round(curr_price - active_pos, 2), 
                           'Reason': "TP" if hit_tp else ("BE/SL" if hit_sl else "Regime Exit")})
            active_pos, sl_price, tp_price, be_triggered = None, None, None, False
            strategy_rets.append(0)
        else: strategy_rets.append(row['Log_Returns'])
            
    # RELAXED ENTRY: Just Bull State + MACD Momentum
    elif row['Label'] == 'Bull' and row['MACD'] > row['MACD_Signal']:
        active_pos = curr_price
        sl_price = active_pos - (2 * row['ATR'])
        tp_price = active_pos * 1.15
        trades.append({'Type': 'BUY', 'Date': df_3m.index[i].date(), 'Price': round(curr_price, 2)})
        strategy_rets.append(row['Log_Returns'])
    else: strategy_rets.append(0)

# 5. DASHBOARD PRINT
print("\n" + "="*60)
print(f"   RELAXED STRATEGY DASHBOARD: {ticker_symbol}")
print("="*60)
trade_df = pd.DataFrame(trades)
if not trade_df.empty:
    print(trade_df.to_string(index=False))
    print(f"\nTOTAL NET P/L: ₹{float(trade_df['Profit'].sum()):.2f}")
else:
    print("STILL NO TRADES: This stock has not entered a 'Bull' state in 3 months.")
print("="*60)

# 6. VISUALS
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
ax1.plot(df_3m.index, df_3m['Close'], color='black', alpha=0.4)
ax1.fill_between(df_3m.index, df_3m['Close'].min(), df_3m['Close'].max(), 
                 where=df_3m['Label']=='Bull', color='green', alpha=0.1, label='Bull Regime')

for t in trades:
    ax1.scatter(pd.to_datetime(t['Date']), t['Price'], marker='^' if t['Type']=='BUY' else 'v', 
                color='green' if t['Type']=='BUY' else 'red', s=150)
    ax1.text(pd.to_datetime(t['Date']), t['Price'], f" {t['Price']}", verticalalignment='bottom' if t['Type']=='BUY' else 'top')

ax1.set_title(f"{ticker_symbol}: Bull Regime + MACD Entry")
ax2.plot(df_3m.index, df_3m['MACD'], color='blue', label='MACD')
ax2.plot(df_3m.index, df_3m['MACD_Signal'], color='orange', label='Signal')
ax2.bar(df_3m.index, df_3m['MACD']-df_3m['MACD_Signal'], color='gray', alpha=0.2)
plt.tight_layout()
plt.show()