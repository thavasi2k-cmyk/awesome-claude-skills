import pandas as pd
import yfinance as yf
import numpy as np
import time
import random
import io
import requests

def get_nifty_500_tickers():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers)
        df = pd.read_csv(io.StringIO(response.text))
        return [f"{s}.NS" for s in df['Symbol'].tolist()]
    except:
        return ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"] # Fallback

def screen_stocks():
    tickers = get_nifty_500_tickers()
    results = []
    
    # Baseline Index for RS
    index_df = yf.download("^CRSLDX", period="14mo", interval="1d", progress=False)
    index_df.columns = [col[0] if isinstance(col, tuple) else col for col in index_df.columns]
    idx_ret = (float(index_df['Close'].iloc[-1]) / index_df['Close'].iloc[-252]) - 1

    print(f"Scanning {len(tickers)} stocks...")

    for symbol in tickers[:100]: # Batching first 100 for speed
        try:
            df = yf.download(symbol, period="14mo", interval="1d", progress=False)
            if df.empty or len(df) < 252: continue
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

            # Price & Technicals
            close = float(df['Close'].iloc[-1])
            sma_50 = df['Close'].rolling(50).mean().iloc[-1]
            sma_150 = df['Close'].rolling(150).mean().iloc[-1]
            sma_200 = df['Close'].rolling(200).mean().iloc[-1]
            sma_200_1m = df['Close'].rolling(200).mean().iloc[-22]
            ema_10 = df['Close'].ewm(span=10, adjust=False).mean().iloc[-1]
            
            low_52 = float(df['Low'].rolling(252).min().iloc[-1])
            high_52 = float(df['High'].rolling(252).max().iloc[-1])
            
            # Volume Metrics
            curr_vol = float(df['Volume'].iloc[-1])
            vol_m = curr_vol / 1_000_000
            avg_vol_30 = df['Volume'].rolling(30).mean().iloc[-1]
            vol_spike = curr_vol / avg_vol_30

            # RS Calculation
            stock_ret = (close / df['Close'].iloc[-252]) - 1
            rs_value = round((stock_ret - idx_ret) * 100, 2)

            # --- Trend Template Filters ---
            trend_ok = (close > sma_50 > sma_150 > sma_200) and (sma_150 > sma_200) and (sma_200 > sma_200_1m)
            price_ok = (close >= low_52 * 1.30) and (close >= high_52 * 0.75)
            
            if trend_ok and price_ok and rs_value > 20:
                # VTR Stop Loss (2x ATR)
                tr = pd.concat([df['High']-df['Low'], abs(df['High']-df['Close'].shift()), abs(df['Low']-df['Close'].shift())], axis=1).max(axis=1)
                vtr_sl = close - (2 * tr.rolling(14).mean().iloc[-1])

                results.append({
                    "Ticker": symbol,
                    "Signal": "STRONG BUY 1.5X Vol" if vol_spike > 1.5 else "BUY",
                    "Vol (M)": f"{round(vol_m, 2)}M",
                    "Vol Spike": f"{round(vol_spike, 2)}x",
                    "curr Price": round(close, 2),
                    "Buy at": round(ema_10, 2),
                    "Tgt 5%": round(close * 1.05, 2),
                    "Tgt 10%": round(close * 1.10, 2),
                    "Tgt 15%": round(close * 1.15, 2),
                    "VTR SL": round(vtr_sl, 2),
                    "RS Value": rs_value
                })
            
            time.sleep(random.uniform(0.1, 0.3))
        except:
            continue

    return pd.DataFrame(results)

# Display Results
output = screen_stocks()
if not output.empty:
    print(output.sort_values(by="Vol Spike", ascending=False).to_markdown(index=False))