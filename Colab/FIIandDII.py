import requests
import pandas as pd
import io
import time
from datetime import datetime, timedelta

class NSEBreakoutScanner:
    def __init__(self):
        self.session = requests.Session()
        # Use a more modern, complete header set
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
        }
        self.init_session()

    def init_session(self):
        try:
            print("🔑 Initializing session...")
            # Visit the specific report page first to get relevant cookies
            self.session.get("https://www.nseindia.com/report-detail/display-bulk-and-block-deals", headers=self.headers, timeout=15)
            time.sleep(3) 
        except Exception as e:
            print(f"⚠️ Handshake warning: {e}")

    def fetch_data(self, days_needed):
        all_dfs = []
        found = 0
        current_date = datetime.now()
        attempts = 0

        while found < days_needed and attempts < 3:
            attempts += 1
            if current_date.weekday() >= 5: # Weekend
                current_date -= timedelta(days=1)
                continue

            date_str = current_date.strftime("%d%m%Y")
            # This is the direct archive link
            url = f"https://nsearchives.nseindia.com/content/reports/bulk-deals/bulk_{date_str}.csv"
            
            try:
                # Adding a referer specifically for the archive
                self.headers["Referer"] = "https://www.nseindia.com/"
                response = self.session.get(url, headers=self.headers, timeout=10)
                
                if response.status_code == 200 and len(response.text) > 50:
                    df = pd.read_csv(io.StringIO(response.text))
                    # FORCE COLUMN CLEANING
                    df.columns = [c.strip().upper() for c in df.columns]
                    
                    if 'SYMBOL' in df.columns:
                        df['FETCHED_DATE'] = current_date.strftime("%Y-%m-%d")
                        all_dfs.append(df)
                        found += 1
                        print(f"✅ Found: {current_date.strftime('%d-%b-%Y')}")
                else:
                    # Likely a holiday or data not yet uploaded
                    pass
            except:
                pass

            current_date -= timedelta(days=1)
            time.sleep(1.5) # Crucial: Don't spam the server

        return pd.concat(all_dfs, ignore_index=True) if all_dfs else None

    def analyze(self, df):
        print("\n🔍 Analyzing Market Divergence...")
        
        # Mapping variations of Buy/Sell text
        df['BUY_SELL'] = df['BUY/SELL'].str.strip().str.upper()
        
        # Clean numeric data
        for col in ['QUANTITY', 'PRICE']:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')
        
        df['VALUE_CR'] = (df['QUANTITY'] * df['PRICE']) / 10000000

        # Grouping
        results = []
        for symbol, group in df.groupby('SYMBOL'):
            buy_val = group[group['BUY_SELL'] == 'BUY']['VALUE_CR'].sum()
            sell_val = group[group['BUY_SELL'] == 'SELL']['VALUE_CR'].sum()
            net_val = buy_val - sell_val
            
            price_end = group['PRICE'].iloc[0]
            price_start = group['PRICE'].iloc[-1]
            pct_change = ((price_end - price_start) / price_start) * 100 if price_start != 0 else 0

            # Logic Signals
            signal = "NEUTRAL"
            if net_val > 10: signal = "BULLISH"
            elif net_val < -10: signal = "BEARISH"

            div = "-"
            if net_val > 15 and pct_change < -2: div = "🌟 BULLISH DIV"
            
            breakout = "-"
            if net_val > 12 and -1.0 <= pct_change <= 1.5: breakout = "🚀 ACCUMULATION"

            results.append({
                'Symbol': symbol,
                'Net_CR': net_val,
                'Price_Pct': pct_change,
                'Signal': signal,
                'Divergence': div,
                'Breakout': breakout
            })

        return pd.DataFrame(results).query('Signal != "NEUTRAL"').sort_values('Net_CR', ascending=False)

# ... (Main block remains the same)