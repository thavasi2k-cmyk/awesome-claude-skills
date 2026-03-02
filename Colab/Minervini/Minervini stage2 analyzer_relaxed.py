import yfinance as yf
import pandas as pd
import requests
from io import StringIO
import warnings
import time

warnings.filterwarnings('ignore')

class RelaxedMinerviniAnalyzer:
    def __init__(self):
        self.tickers = []
        self.buy_signals = []
        self.watchlist = []
        self.headers = {'User-Agent': 'Mozilla/5.0'}

    def get_nifty500_tickers(self):
        try:
            url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
            response = requests.get(url, headers=self.headers, timeout=15)
            df = pd.read_csv(StringIO(response.text))
            self.tickers = [s.replace('&', '%26') + '.NS' for s in df['Symbol'].tolist()]
            return True
        except Exception:
            self.tickers = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS'] 
            return True

    def is_vcp_tightening(self, df):
        if len(df) < 20: return False
        # VCP Logic: Identifying price "tightness"
        recent_range = (df['High'].iloc[-5:].max() - df['Low'].iloc[-5:].min()) / df['Close'].iloc[-1]
        prior_range = (df['High'].iloc[-20:-5].max() - df['Low'].iloc[-20:-5].min()) / df['Close'].iloc[-20]
        # Relaxed VCP: 20% tightening instead of 40%
        return recent_range < (prior_range * 0.8) 

    def run(self):
        self.get_nifty500_tickers()
        nifty = yf.download('^NSEI', period='1y', progress=False)
        
        print(f"Scanning {len(self.tickers)} stocks with Relaxed Criteria...")
        
        chunk_size = 50
        for i in range(0, len(self.tickers), chunk_size):
            chunk = self.tickers[i:i + chunk_size]
            data = yf.download(chunk, period='1y', group_by='ticker', progress=False)
            
            for ticker in chunk:
                try:
                    df = data[ticker].dropna()
                    if len(df) < 200: continue
                    
                    close = df['Close']
                    ema_150 = close.ewm(span=150, adjust=False).mean()
                    ema_200 = close.ewm(span=200, adjust=False).mean()
                    curr_price = close.iloc[-1]
                    
                    # 1. Relaxed Trend Template: Price above 200 EMA
                    trend_ok = (curr_price > ema_200.iloc[-1])
                    
                    # 2. Relaxed Relative Strength: 
                    # Allows stocks that are up to 5% behind the benchmark
                    stock_ret = (curr_price / close.iloc[-60]) - 1
                    nifty_ret = (nifty['Close'].iloc[-1] / nifty['Close'].iloc[-60]) - 1
                    rs_score = stock_ret - nifty_ret
                    
                    vcp_ready = self.is_vcp_tightening(df)

                    stock_info = {
                        'Ticker': ticker.replace('.NS', ''),
                        'Price': round(curr_price, 2),
                        'RS_Score': round(rs_score * 100, 2)
                    }

                    # Logic: If it's in Stage 2 and not trailing the market by more than 5%
                    if trend_ok and rs_score > -0.05:
                        if vcp_ready:
                            self.buy_signals.append(stock_info)
                        else:
                            self.watchlist.append(stock_info)
                except: continue
            time.sleep(1)

        # Output
        print("\n" + "🚀 RELAXED VCP BUY SIGNALS")
        if self.buy_signals:
            print(pd.DataFrame(self.buy_signals).sort_values('RS_Score', ascending=False).head(20).to_string(index=False))
        
        print("\n" + "🔭 EXPANDED WATCHLIST")
        if self.watchlist:
            print(pd.DataFrame(self.watchlist).sort_values('RS_Score', ascending=False).head(20).to_string(index=False))

if __name__ == "__main__":
    RelaxedMinerviniAnalyzer().run()