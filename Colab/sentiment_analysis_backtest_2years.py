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
    return (predictions[:, 0].mean() - predictions[:, 1].mean()).item()

def run_backtest(df):
    """2-Year Backtest: Bull Trend (EMA20>50) + RSI < 30"""
    df = df.copy()
    df['EMA20'] = ta.ema(df['Close'], length=20)
    df['EMA50'] = ta.ema(df['Close'], length=50)
    df['RSI'] = ta.rsi(df['Close'], length=14)
    
    # Entry Signal
    df['Signal'] = (df['EMA20'] > df['EMA50']) & (df['RSI'] < 45)
    trades = df[df['Signal']]
    
    if len(trades) == 0: return "N/A (No Sig)"
    
    wins = 0
    for idx in trades.index:
        try:
            loc = df.index.get_loc(idx)
            if loc + 10 < len(df):
                if df['Close'].iloc[loc + 10] > df['Close'].iloc[loc]:
                    wins += 1
        except: continue
        
    return f"{(wins/len(trades))*100:.0f}% ({len(trades)} Trades)"

def analyze_market_v11(symbols):
    strategy_results = []
    headline_results = []

    for symbol in symbols:
        try:
            ticker_ns = f"{symbol}.NS"
            tick_obj = yf.Ticker(ticker_ns)
            df_full = tick_obj.history(period="2y")
            if df_full.empty: continue
            
            # Current Analysis
            df = df_full.tail(100).copy()
            df['EMA20'] = ta.ema(df['Close'], length=20)
            df['EMA50'] = ta.ema(df['Close'], length=50)
            df['RSI'] = ta.rsi(df['Close'], length=14)
            df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
            
            curr_price = float(df['Close'].iloc[-1])
            rsi_val = float(df['RSI'].iloc[-1])
            is_bull = float(df['EMA20'].iloc[-1]) > float(df['EMA50'].iloc[-1])
            atr = float(df['ATR'].iloc[-1])
            vol_ratio = float(df['Volume'].iloc[-1]) / float(df['Volume'].tail(20).mean())
            
            # Risk/Reward (Assumes 1 Share)
            risk_amt = atr * 1.5
            target_gain = atr * 3.0
            vtr_stop = curr_price - risk_amt
            target_price = curr_price + target_gain
            
            # FIXED: Better news handling
            headlines = []
            sent_score = 0.0
            try:
                news_items = tick_obj.news
                if news_items and isinstance(news_items, list) and len(news_items) > 0:
                    headlines = [item.get('title', 'N/A') for item in news_items[:3] if isinstance(item, dict) and 'title' in item]
                    if headlines:
                        sent_score = get_sentiment_data(headlines)
                else:
                    headlines = ["No news available"]
            except Exception as e:
                print(f"News fetch error for {symbol}: {e}")
                headlines = ["News unavailable"]
            
            # Sentiment/Conviction
            conviction = round((min(vol_ratio/2, 1) * 6 + ((sent_score+1)/2) * 4), 1)

            strategy_results.append({
                "Ticker": symbol,
                "Signal": "🔨 HAMMER" if (is_bull and rsi_val < 30) else "✅ BUY" if (is_bull and rsi_val < 50) else "💰 CASH",
                "Convict": conviction,
                "RR Ratio": f"{round(target_gain/risk_amt, 1)}:1",
                "Risk/Share": f"₹{risk_amt:.2f}",
                "Proj. Profit": f"₹{target_gain:.2f}",
                "VTR Stop": round(vtr_stop, 2),
                "2Y WinRate": run_backtest(df_full)
            })

            # FIXED: Always append headline results
            headline_results.append({
                "Ticker": symbol,
                "Latest News Summary": "\n---\n".join([textwrap.fill(h, width=50) for h in headlines]) if headlines else "No news available"
            })

        except Exception as e:
            print(f"Error {symbol}: {e}")

    # FIXED: Print tables even if empty
    if strategy_results:
        print("\n" + "="*120 + "\nTABLE 1: 1-SHARE PROFIT PROJECTION & 2Y BACKTEST\n" + "="*120)
        print(pd.DataFrame(strategy_results).to_markdown(index=False))
    else:
        print("\n[TABLE 1: No strategy results available]")
    
    if headline_results:
        print("\n" + "="*60 + "\nTABLE 2: NEWS FEED\n" + "="*60)
        print(pd.DataFrame(headline_results).to_markdown(index=False))
    else:
        print("\n[TABLE 2: No headline results available]")

ticker_list = ['BAJAJCON',"SBIN", "RELIANCE", "TCS", "HDFCBANK", "INFY", "ZOMATO", "TATAMOTORS"]
analyze_market_v11(ticker_list)