import yfinance as yf
import pandas as pd
import requests
from io import StringIO
import warnings
import time
import logging

# Silence the noise
warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

class SuperRelaxedAnalyzer:
    def __init__(self):
        self.tickers = []
        self.results = []
        self.headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

    def get_nifty500_tickers(self):
        try:
            url = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
            response = requests.get(url, headers=self.headers, timeout=15)
            df = pd.read_csv(StringIO(response.text))
            self.tickers = [s.replace('&', '%26') + '.NS' for s in df['Symbol'].tolist()]
            return True
        except:
            self.tickers = ['RELIANCE.NS', 'TCS.NS', 'BHARTIARTL.NS', 'ICICIBANK.NS']
            return True

    def run(self):
        self.get_nifty500_tickers()
        
        print("Downloading NIFTY 50 benchmark...")
        nifty = yf.download('^NSEI', period='1y', progress=False)
        # Ensure we get a single float value for nifty return
        nifty_ret = float((nifty['Close'].iloc[-1] / nifty['Close'].iloc[-60]) - 1)
        
        print(f"Scanning {len(self.tickers)} stocks for 'Uptrend + Consolidation'...")
        
        chunk_size = 40
        for i in range(0, len(self.tickers), chunk_size):
            chunk = self.tickers[i:i + chunk_size]
            data = yf.download(chunk, period='1y', group_by='ticker', progress=False)
            
            for ticker in chunk:
                try:
                    # Handle yfinance MultiIndex or SingleIndex data safely
                    if ticker not in data: continue
                    df = data[ticker].dropna()
                    if len(df) < 150: continue
                    
                    # Force values to be single floats (scalars) to avoid "Ambiguous Series" error
                    curr_price = float(df['Close'].iloc[-1])
                    ema_200 = float(df['Close'].ewm(span=200, adjust=False).mean().iloc[-1])
                    hi_52w = float(df['High'].max())
                    
                    # 3-Month Performance
                    past_price = float(df['Close'].iloc[-60])
                    stock_ret = (curr_price / past_price) - 1
                    rs_score = stock_ret - nifty_ret
                    
                    # RE-RELAXED LOGIC: 
                    # 1. Price is above 200 EMA
                    # 2. Within 20% of 52-week high
                    if curr_price > ema_200 and curr_price > (hi_52w * 0.80):
                        self.results.append({
                            'Ticker': ticker.replace('.NS', ''),
                            'Price': round(curr_price, 2),
                            'Dist_from_High%': round(((curr_price / hi_52w) - 1) * 100, 2),
                            'RS_Score': round(rs_score * 100, 2)
                        })
                except Exception:
                    continue
            
            print(f"Checked {min(i + chunk_size, len(self.tickers))} stocks...")
            time.sleep(0.5)

        print("\n" + "🔥 STRENGTH SCAN (Uptrending & Near Highs)")
        print("-" * 65)
        if self.results:
            final_df = pd.DataFrame(self.results)
            # Sorting the cleaned data
            sorted_df = final_df.sort_values(by='RS_Score', ascending=False)
            print(sorted_df.head(25).to_string(index=False))
        else:
            print("No stocks met the criteria. Market may be in a broad correction.")

if __name__ == "__main__":
    SuperRelaxedAnalyzer().run()