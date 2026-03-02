import pandas as pd
import numpy as np
from hmmlearn import hmm

df = pd.read_csv('SBIN.NS.csv', parse_dates=['Date'], index_col='Date')
df['returns'] = np.log(df['Close'] / df['Close'].shift(1))
X = df[['returns']].dropna().values

model = hmm.GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000)
model.fit(X)
hidden_states = model.predict(X)

# Backtest: buy when state==0, sell when state==2
