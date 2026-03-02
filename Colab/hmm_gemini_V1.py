import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.mixture import GaussianMixture

# 1. SETUP & DATA
#ticker = "SBIN.NS"
ticker = 'INFY.NS'
data = yf.download(ticker, period="2y", interval="1d")

# 2. FEATURE ENGINEERING
data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))
data['Volatility'] = data['Log_Returns'].rolling(window=10).std()
df = data[['Close', 'Log_Returns', 'Volatility']].dropna().copy()

# 3. TRAIN GMM (3 STATES)
X = df[['Log_Returns', 'Volatility']].values
model = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
df['State'] = model.fit_predict(X)

# 4. MAP STATES TO HUMAN LABELS
stats = df.groupby('State')['Log_Returns'].mean()
bull_val, bear_val = stats.idxmax(), stats.idxmin()
side_val = [s for s in [0,1,2] if s not in [bull_val, bear_val]][0]

label_map = {bull_val: 'Bull', bear_val: 'Bear', side_val: 'Sideways'}
color_map = {'Bull': '#2ecc71', 'Bear': '#e74c3c', 'Sideways': '#f1c40f'}
df['Label'] = df['State'].map(label_map)

# 5. CALCULATE TRANSITION MATRIX
n_states = 3
trans_matrix = np.zeros((n_states, n_states))
states = df['State'].values
for (s_t, s_t1) in zip(states[:-1], states[1:]):
    trans_matrix[s_t, s_t1] += 1

# Normalize to get probabilities
trans_matrix = trans_matrix / trans_matrix.sum(axis=1, keepdims=True)

# 6. FIX: FILTER LAST 3 MONTHS (Manual slice to avoid .last error)
three_months_ago = df.index[-1] - pd.DateOffset(months=3)
df_3m = df[df.index >= three_months_ago].copy()

# 7. GENERATE SIGNALS
df_3m['Signal'] = "Hold"
df_3m.loc[(df_3m['Label'] == 'Bull') & (df_3m['Label'].shift(1) != 'Bull'), 'Signal'] = 'BUY'
df_3m.loc[(df_3m['Label'] != 'Bull') & (df_3m['Label'].shift(1) == 'Bull'), 'Signal'] = 'SELL'

# --- PRINTED MATRIX OUTPUT ---
print("-" * 30)
print(f"TRANSITION MATRIX FOR {ticker}")
print("-" * 30)
# Create a readable DataFrame for the matrix
tm_df = pd.DataFrame(trans_matrix, 
                     index=[label_map[i] for i in range(3)], 
                     columns=[label_map[j] for j in range(3)])
print(tm_df.round(3))
print("\n" + "-" * 30)

# 8. PREDICTION FOR TOMORROW
current_state = df['State'].iloc[-1]
probs = trans_matrix[current_state]
print(f"LATEST REGIME (Feb 4, 2026): {label_map[current_state].upper()}")
print(f"Probability for Tomorrow:")
print(f" - To stay {label_map[current_state]}: {probs[current_state]:.2%}")
print(f" - To flip to Bull: {probs[bull_val]:.2%}")
print(f" - To flip to Bear: {probs[bear_val]:.2%}")
print("-" * 30)

# 9. VISUALIZATION
plt.figure(figsize=(15, 8))
plt.plot(df_3m.index, df_3m['Close'], color='black', linewidth=1.5, label='SBI Price')

# Background Shading
df_3m['segment'] = (df_3m['Label'] != df_3m['Label'].shift(1)).cumsum()
for _, seg in df_3m.groupby('segment'):
    plt.axvspan(seg.index[0], seg.index[-1], color=color_map[seg['Label'].iloc[0]], alpha=0.3)

# Scatter Signals
buy = df_3m[df_3m['Signal'] == 'BUY']
sell = df_3m[df_3m['Signal'] == 'SELL']
plt.scatter(buy.index, buy['Close'], marker='^', color='green', s=150, label='BUY (Enter Bull)', edgecolors='k', zorder=5)
plt.scatter(sell.index, sell['Close'], marker='v', color='red', s=150, label='SELL (Exit Bull)', edgecolors='k', zorder=5)

plt.title(f"SBI.NS Regime Signals & Transitions (Feb 2026 Context)", fontsize=16)
plt.ylabel("Price (INR)")
plt.legend(loc='upper left')
plt.grid(alpha=0.3)
plt.show()