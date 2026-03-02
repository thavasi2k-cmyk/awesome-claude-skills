import yfinance as yf
import pandas as pd

# 2026 Watchlist of Institutional Favourites
WATCHLIST = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "FEDERALBNK.NS", "GOKEX.NS", "ABCAPITAL.NS"]

def get_institutional_signals(tickers):
    results = []
    print("--- 📊 Institutional Signal Report (Feb 2026) ---")
    
    for symbol in tickers:
        try:
            ticker = yf.Ticker(symbol)
            # 1. Get Institutional Holders % (Updated for 2026)
            holders = ticker.major_holders
            inst_pct = holders.iloc[1, 0] if not holders.empty else "N/A"
            
            # 2. Get Live Price & Volume
            data = ticker.history(period="5d")
            curr_price = data['Close'].iloc[-1]
            avg_vol = data['Volume'].mean()
            curr_vol = data['Volume'].iloc[-1]
            vol_ratio = curr_vol / avg_vol
            
            # 3. Buy/Sell Signal Logic
            # Institutional Buying = Volume Ratio > 1.5 AND Price Change > 0
            signal = "NEUTRAL"
            if vol_ratio > 1.5 and curr_price > data['Close'].iloc[-2]:
                signal = "STRONG BUY (Inst. Accumulation)"
            elif vol_ratio > 1.5 and curr_price < data['Close'].iloc[-2]:
                signal = "STRONG SELL (Inst. Distribution)"
                
            results.append({
                "Ticker": symbol.replace(".NS", ""),
                "Price": round(curr_price, 2),
                "Inst_Holding": inst_pct,
                "Vol_Ratio": round(vol_ratio, 2),
                "Signal": signal
            })
        except Exception as e:
            continue
            
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = get_institutional_signals(WATCHLIST)
    print(df.to_string(index=False))
