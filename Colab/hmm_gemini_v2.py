import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# 1. DATA ACQUISITION
ticker = "INFY.NS"
data = yf.download(ticker, period="2y", interval="1d")

# Data Cleaning (Handling Multi-index if present)
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
data['Volatility'] = data['Log_Returns'].rolling(window=10).std()
df = data[['Close', 'Log_Returns', 'Volatility']].dropna().copy()

# 2. HMM MODEL (3 States)
model = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
df['State'] = model.fit_predict(df[['Log_Returns', 'Volatility']].values)

# Map States: High Return -> Bull, Low Return -> Bear
stats = df.groupby('State')['Log_Returns'].mean()
bull_val, bear_val = stats.idxmax(), stats.idxmin()
side_val = [s for s in [0, 1, 2] if s not in [bull_val, bear_val]][0]

label_map = {bull_val: 'Bull', bear_val: 'Bear', side_val: 'Sideways'}
color_map = {'Bull': '#2ecc71', 'Bear': '#e74c3c', 'Sideways': '#f1c40f'}
df['Label'] = df['State'].map(label_map)

# 3. SHARPE RATIO CALCULATION
# Strategy: Hold INFY only during Bull regime, else Cash (0 returns)
df['Strategy_Returns'] = np.where(df['Label'] == 'Bull', df['Log_Returns'], 0)

def get_sharpe(returns):
    if returns.std() == 0: return 0
    return (returns.mean() / returns.std()) * np.sqrt(252)

strategy_sharpe = get_sharpe(df['Strategy_Returns'])
market_sharpe = get_sharpe(df['Log_Returns'])

# 4. SIGNALS & PERFORMANCE (Last 3 Months)
three_months_ago = df.index[-1] - pd.DateOffset(months=3)
df_3m = df[df.index >= three_months_ago].copy()

df_3m['Signal'] = "Hold"
df_3m.loc[(df_3m['Label'] == 'Bull') & (df_3m['Label'].shift(1) != 'Bull'), 'Signal'] = 'BUY'
df_3m.loc[(df_3m['Label'] != 'Bull') & (df_3m['Label'].shift(1) == 'Bull'), 'Signal'] = 'SELL'

trades = []
active_pos = None
for i in range(len(df_3m)):
    sig = df_3m['Signal'].iloc[i]
    price = df_3m['Close'].iloc[i]
    date = df_3m.index[i]
    
    if sig == 'BUY':
        active_pos = price
        trades.append({'Type': 'BUY', 'Date': date.date(), 'Price': round(float(price), 2)})
    elif sig == 'SELL' and active_pos is not None:
        profit = price - active_pos
        trades.append({'Type': 'SELL', 'Date': date.date(), 'Price': round(float(price), 2), 'Profit': round(float(profit), 2)})
        active_pos = None

# 5. VISUALIZATION
plt.figure(figsize=(16, 9))
plt.plot(df_3m.index, df_3m['Close'], color='black', alpha=0.8, label='INFY Price')

# Background Shading with explicit Labels
for label, color in color_map.items():
    mask = df_3m['Label'] == label
    plt.fill_between(df_3m.index, df_3m['Close'].min()*0.9, df_3m['Close'].max()*1.1, 
                     where=mask, color=color, alpha=0.2, label=f'Regime: {label}')

# Trade Callouts (Date + Price)
for t in trades:
    color = 'green' if t['Type'] == 'BUY' else 'red'
    marker = '^' if t['Type'] == 'BUY' else 'v'
    plt.scatter(pd.to_datetime(t['Date']), t['Price'], marker=marker, s=200, color=color, edgecolors='k', zorder=5)
    plt.text(pd.to_datetime(t['Date']), t['Price'], f" ₹{t['Price']}\n{t['Date']}", 
             fontsize=9, fontweight='bold', ha='center', va='bottom' if t['Type'] == 'BUY' else 'top')

plt.title(f"Infosys (INFY.NS) Regime Strategy & Trade Log", fontsize=16)
plt.ylabel("Price (INR)")
plt.ylim(df_3m['Close'].min()*0.98, df_3m['Close'].max()*1.05)
plt.legend(loc='upper left', ncol=2)
plt.grid(alpha=0.2)
plt.show()

# 6. PERFORMANCE REPORTS
print("\n" + "="*50)
print(f"      RISK-ADJUSTED PERFORMANCE (Annualized)")
print("="*50)
print(f"HMM Strategy Sharpe Ratio: {strategy_sharpe:.2f}")
print(f"Buy & Hold Sharpe Ratio:   {market_sharpe:.2f}")

print("\n" + "="*50)
print(f"      TRADE LOG & P/L (PER 1 SHARE)")
print("="*50)
trade_df = pd.DataFrame(trades)
if not trade_df.empty:
    print(trade_df.to_string(index=False))
    if 'Profit' in trade_df.columns:
        # FIXED: Forced cast to float to prevent TypeError
        total_p = float(trade_df['Profit'].sum())
        print("-" * 50)
        print(f"TOTAL NET PROFIT/LOSS: ₹{total_p:.2f}")
else:
    print("No signals triggered in the last 3 months.")
print("="*50)