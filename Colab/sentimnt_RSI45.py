import yfinance as yf
import pandas_ta as ta
import pandas as pd
import textwrap
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from datetime import datetime

# Initialize FinBERT
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

def get_sentiment_data(text_list):
    if not text_list: return 0.0
    inputs = tokenizer(text_list, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    return (predictions[:, 0].mean() - predictions[:, 1].mean()).item()

def analyze_market_v13(symbols):
    # Benchmark return (Nifty 50) up to current timestamp
    nifty = yf.download("^NSEI", period="6mo", interval="1d", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex): nifty.columns = nifty.columns.get_level_values(0)
    nifty_ref_return = (nifty['Close'].iloc[-1] / nifty['Close'].iloc[-21]) - 1

    strategy_results = []
    headline_results = []

    print(f"--- Live Analysis as of: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")

    for symbol in symbols:
        try:
            ticker_ns = f"{symbol}.NS"
            tick_obj = yf.Ticker(ticker_ns)
            # Fetching up to the latest available candle
            df = tick_obj.history(period="6mo")
            if df.empty: continue
            
            # Technicals
            df['EMA20'] = ta.ema(df['Close'], length=20)
            df['EMA50'] = ta.ema(df['Close'], length=50)
            df['RSI'] = ta.rsi(df['Close'], length=14)
            df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
            
            curr_price = float(df['Close'].iloc[-1])
            rsi_val = float(df['RSI'].iloc[-1])
            is_bull = float(df['EMA20'].iloc[-1]) > float(df['EMA50'].iloc[-1])
            atr = float(df['ATR'].iloc[-1])
            
            # RS Calculation
            stock_return = (curr_price / float(df['Close'].iloc[-21])) - 1
            rs_diff = stock_return - nifty_ref_return
            rs_msg = "💪 STRONG OUT" if rs_diff > 0.03 else "📈 BEATING" if rs_diff > 0 else "🐌 LAGGING"

            # Volume & Sector
            vol_ratio = float(df['Volume'].iloc[-1]) / float(df['Volume'].tail(20).mean())
            sector = tick_obj.info.get('sector', 'N/A')

            # Conviction Logic (60% Volume / 40% Sentiment)
            headlines = [item.get('title', 'N/A') for item in tick_obj.news[:3]]
            sent_score = get_sentiment_data(headlines)
            vol_comp = min(vol_ratio / 2.0, 1.0) 
            sent_comp = (sent_score + 1) / 2
            conviction = round((vol_comp * 6 + sent_comp * 4), 1)

            # Signal Logic (Updated to RSI 45)
            if not is_bull: 
                signal = "💰 CASH"
            elif vol_ratio < 1.1: 
                signal = "⚠️ VOL FAKE"
            else:
                if rsi_val < 35: signal = "🔨 HAMMER"
                elif 35 <= rsi_val < 45: signal = "✅ BUY"
                else: signal = "🛑 OVERHOT"

            # Profit Projection (1 Share)
            risk_amt = atr * 1.5
            target_gain = atr * 3.0

            strategy_results.append({
                "Ticker": symbol,
                "Price": f"₹{curr_price:,.2f}",
                "Sector": sector[:12],
                "Mkt Status": rs_msg,
                "RSI": round(rsi_val, 1),
                "Signal": signal,
                "Convict": conviction,
                "Risk/Shr": f"₹{risk_amt:.2f}",
                "Proj. Profit": f"₹{target_gain:.2f}"
            })

            headline_results.append({
                "Ticker": symbol,
                "Latest Market News": "\n---\n".join([textwrap.fill(h, width=50) for h in headlines])
            })

        except Exception as e:
            print(f"Error {symbol}: {e}")

    # Output Tables
    print("\n" + "="*115)
    print("                TABLE 1: LIVE STRATEGY (RSI 45 LIMIT | 60% VOL WEIGHT)")
    print("="*115)
    print(pd.DataFrame(strategy_results).to_markdown(index=False))
    
    print("\n" + "="*60)
    print("           TABLE 2: NEWS FEED")
    print("="*60)
    print(pd.DataFrame(headline_results).to_markdown(index=False))

ticker_list = ["SBIN", "RELIANCE", "TCS", "HDFCBANK", "INFY", "ZOMATO"]
analyze_market_v13(ticker_list)