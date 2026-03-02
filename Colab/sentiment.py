import yfinance as yf
import pandas_ta as ta
import pandas as pd
import textwrap
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Initialize FinBERT
tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")

def get_sentiment_data(text_list):
    if not text_list: return 0.0
    inputs = tokenizer(text_list, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    # Score from -1 (Bad) to +1 (Good)
    return (predictions[:, 0].mean() - predictions[:, 1].mean()).item()

def analyze_market_v9(symbols):
    # Benchmark return (Nifty 50)
    nifty = yf.download("^NSEI", period="6mo", interval="1d", progress=False)
    if isinstance(nifty.columns, pd.MultiIndex): nifty.columns = nifty.columns.get_level_values(0)
    nifty_ref_return = (nifty['Close'].iloc[-1] / nifty['Close'].iloc[-21]) - 1

    strategy_results = []
    headline_results = []

    for symbol in symbols:
        try:
            ticker_ns = f"{symbol}.NS"
            tick_obj = yf.Ticker(ticker_ns)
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
            rs_msg = "💪 STRONG OUT" if rs_diff > 0.03 else "📈 BEATING" if rs_diff > 0 else "🐌 LAGGING" if rs_diff > -0.03 else "⚠️ WEAK"

            # Volume & Sector
            vol_ratio = float(df['Volume'].iloc[-1]) / float(df['Volume'].tail(20).mean())
            sector = tick_obj.info.get('sector', 'N/A')

            # --- NEW CONVICTION LOGIC (60% Volume / 40% Sentiment) ---
            headlines = [item.get('title', 'N/A') for item in tick_obj.news[:3]]
            sent_score = get_sentiment_data(headlines)
            
            # Normalize components to 0-1
            vol_comp = min(vol_ratio / 2.0, 1.0) # Maxes out at 2x volume
            sent_comp = (sent_score + 1) / 2
            
            # Weighted calculation (60/40)
            conviction = round((vol_comp * 6 + sent_comp * 4), 1)

            # Signal Logic
            if not is_bull: signal = "💰 CASH"
            elif vol_ratio < 1.1: signal = "⚠️ VOL FAKE"
            else:
                if rsi_val < 30: signal = "🔨 HAMMER"
                elif 30 <= rsi_val < 45: signal = "✅ BUY"
                else: signal = "🛑 OVERHOT"

            strategy_results.append({
                "Ticker": symbol,
                "Sector": sector[:12],
                "Mkt Status": rs_msg,
                "Vol": f"{vol_ratio:.1f}x",
                "Signal": signal,
                "Convict": conviction,
                "Risk/Shr": f"₹{atr * 1.5:.2f}",
                "VTR Stop": round(curr_price - (atr * 1.5), 2),
                "Target": round(curr_price + (atr * 2), 2)
            })

            headline_results.append({
                "Ticker": symbol,
                "Latest Market News": "\n---\n".join([textwrap.fill(h, width=50) for h in headlines])
            })

        except Exception as e:
            print(f"Error {symbol}: {e}")

    # Output
    print("\n" + "="*115 + "\nTABLE 1: VOL-WEIGHTED STRATEGY (60% VOL / 40% SENT)\n" + "="*115)
    print(pd.DataFrame(strategy_results).to_markdown(index=False))
    print("\n" + "="*60 + "\nTABLE 2: NEWS FEED\n" + "="*60)
    print(pd.DataFrame(headline_results).to_markdown(index=False))

ticker_list = ["SBIN", "RELIANCE", "TCS", "HDFCBANK", "INFY", "ZOMATO"]
analyze_market_v9(ticker_list)