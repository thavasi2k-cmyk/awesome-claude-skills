#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║      Nifty 500 Screener — Ripster Cloud + RSI Signals           ║
║  Logic: Fast Cloud(8/9) + Slow Cloud(34/50) + RSI Filter        ║
╚══════════════════════════════════════════════════════════════════╝

Output columns (horizontal):
  Ticker | Signal | Score | Price | Vol(M) | VolSpk | RSI | UD |
  Buy | SL | Risk% | T5% | T10% | T15% | EMA | VOL | STRUCT | TRIG | LEAD

Usage:
  pip install yfinance pandas numpy requests
  python nifty500_screener.py

  Optional flags:
    --signal BUY          → only show BUY rows
    --signal SELL         → only show SELL rows
    --min-score 3         → only show score >= 3
    --tickers RELIANCE INFY TCS  → custom ticker list
    --no-color            → disable ANSI colors
"""

import argparse
import io
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# LIVE NIFTY 500 CONSTITUENT FETCH FROM NSE
# ──────────────────────────────────────────────

def fetch_nifty500_symbols() -> list[str]:
    """
    Download the live Nifty 500 constituent list from NSE India.
    Primary  : niftyindices.com CSV (official index provider)
    Fallback : NSE API  /api/equity-stockIndices?index=NIFTY%20500
    Returns a list of clean NSE ticker symbols (no .NS suffix).
    """
    # ── Source 1: niftyindices.com official CSV ────────────────────────
    csv_url = (
        "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    )
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0 Safari/537.36"
        ),
        "Referer": "https://niftyindices.com/",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        r = requests.get(csv_url, headers=headers, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        # Column is usually "Symbol"
        col = next(
            c for c in df.columns
            if "symbol" in c.lower() or "ticker" in c.lower()
        )
        symbols = df[col].dropna().str.strip().tolist()
        if len(symbols) > 100:
            print(f"  ✔  Fetched {len(symbols)} constituents from niftyindices.com")
            return symbols
    except Exception as e:
        print(f"  ⚠  niftyindices.com failed ({e}), trying NSE API…")

    # ── Source 2: NSE India API ────────────────────────────────────────
    nse_url = (
        "https://www.nseindia.com/api/equity-stockIndices"
        "?index=NIFTY%20500"
    )
    session = requests.Session()
    # Must hit the main page first to get cookies
    try:
        session.get("https://www.nseindia.com", headers=headers, timeout=15)
        r = session.get(nse_url, headers=headers, timeout=20)
        r.raise_for_status()
        data = r.json()
        symbols = [
            item["symbol"]
            for item in data.get("data", [])
            if item.get("symbol") and item["symbol"] != "NIFTY 500"
        ]
        if len(symbols) > 100:
            print(f"  ✔  Fetched {len(symbols)} constituents from NSE API")
            return symbols
    except Exception as e:
        print(f"  ⚠  NSE API failed ({e})")

    # ── Source 3: Wikipedia scrape (last resort) ───────────────────────
    try:
        wiki_url = "https://en.wikipedia.org/wiki/NIFTY_500"
        r = requests.get(wiki_url, headers=headers, timeout=15)
        tables = pd.read_html(io.StringIO(r.text))
        for t in tables:
            cols_lower = [c.lower() for c in t.columns]
            if any("symbol" in c or "ticker" in c for c in cols_lower):
                col = t.columns[
                    next(i for i, c in enumerate(cols_lower)
                         if "symbol" in c or "ticker" in c)
                ]
                symbols = t[col].dropna().str.strip().tolist()
                if len(symbols) > 100:
                    print(f"  ✔  Fetched {len(symbols)} constituents from Wikipedia")
                    return symbols
    except Exception as e:
        print(f"  ⚠  Wikipedia fallback failed ({e})")

    print("  ✖  All sources failed — aborting. Check your internet connection.")
    sys.exit(1)

# ──────────────────────────────────────────────
# COLOUR HELPERS
# ──────────────────────────────────────────────
USE_COLOR = True

def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else str(text)

def green(t):  return _c(t, "92")
def red(t):    return _c(t, "91")
def yellow(t): return _c(t, "93")
def cyan(t):   return _c(t, "96")
def bold(t):   return _c(t, "1")
def dim(t):    return _c(t, "2")

# ──────────────────────────────────────────────
# INDICATOR CALCULATIONS
# ──────────────────────────────────────────────

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    ag    = gain.ewm(com=period - 1, adjust=False).mean()
    al    = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = ag / al
    return 100 - (100 / (1 + rs))

def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hi, lo, cl = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        hi - lo,
        (hi - cl.shift()).abs(),
        (lo - cl.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()

# ──────────────────────────────────────────────
# SCORING RUBRIC  (max = 10)
# ──────────────────────────────────────────────
#
#  +1  Cloud 1 (Trigger 8/9) bullish/bearish
#  +1  Cloud 2 (Momentum 5/12) agrees
#  +1  Cloud 3 (Trend 34/50) agrees
#  +1  RSI in favourable zone
#  +1  Price above/below EMA-200
#  +1  Volume spike (> 1.5× 20d avg)
#  +1  Price structure (breakout/breakdown)
#  +1  ADX-like trend strength proxy
#  +1  Entry fired on this bar
#  +1  All 3 clouds aligned

# ──────────────────────────────────────────────
# CORE SCREENER FUNCTION
# ──────────────────────────────────────────────

def screen(symbol: str,
           c1s=8, c1l=9,
           c2s=5, c2l=12,
           c3s=34, c3l=50,
           rsi_len=14, rsi_ob=70, rsi_os=30,
           rsi_long_max=50, rsi_short_min=50,
           require_c3=True) -> dict | None:
    """Download data and compute all signals for one symbol."""
    ticker = symbol if symbol.endswith(".NS") else symbol + ".NS"
    try:
        raw = yf.download(ticker, period="6mo", interval="1d",
                          progress=False, auto_adjust=True, threads=False)
        if raw is None or len(raw) < max(c3l + 10, 60):
            return None

        df = raw.copy()
        df.columns = df.columns.get_level_values(0)   # flatten MultiIndex if needed

        src = (df["High"] + df["Low"]) / 2            # hl2

        # ── EMAs ──────────────────────────────────
        e1s = ema(src, c1s);  e1l = ema(src, c1l)
        e2s = ema(src, c2s);  e2l = ema(src, c2l)
        e3s = ema(src, c3s);  e3l = ema(src, c3l)
        e200= ema(df["Close"], 200)
        e50 = ema(df["Close"], 50)
        e21 = ema(df["Close"], 21)

        rsi_s  = rsi(df["Close"], rsi_len)
        atr_s  = atr(df)

        # ── Latest values ─────────────────────────
        c1g  = bool(e1s.iloc[-1] >= e1l.iloc[-1])
        c2g  = bool(e2s.iloc[-1] >= e2l.iloc[-1])
        c3g  = bool(e3s.iloc[-1] >= e3l.iloc[-1])

        c1g_ = bool(e1s.iloc[-2] >= e1l.iloc[-2])   # prev bar
        c3g_ = bool(e3s.iloc[-2] >= e3l.iloc[-2])

        rsi_v  = float(rsi_s.iloc[-1])
        price  = float(df["Close"].iloc[-1])
        vol    = float(df["Volume"].iloc[-1])
        avg_v  = float(df["Volume"].rolling(20).mean().iloc[-1])
        atr_v  = float(atr_s.iloc[-1])
        e200_v = float(e200.iloc[-1])
        e50_v  = float(e50.iloc[-1])
        e21_v  = float(e21.iloc[-1])

        # ── Signal logic (mirrors Pine Script) ────
        trend_bull = c3g if require_c3 else True
        trend_bear = (not c3g) if require_c3 else True

        long_zone  = c1g and trend_bull and rsi_v < rsi_long_max and rsi_v < rsi_ob
        short_zone = (not c1g) and trend_bear and rsi_v > rsi_short_min and rsi_v > rsi_os

        # Entry fired on current bar?
        prev_long  = c1g_ and (c3g_ if require_c3 else True)
        prev_short = (not c1g_) and ((not c3g_) if require_c3 else True)
        long_entry  = long_zone  and not prev_long
        short_entry = short_zone and not prev_short

        signal = "BUY"  if long_zone  else \
                 "SELL" if short_zone else "WAIT"

        # ── Score 0-10 ────────────────────────────
        score = 0
        if long_zone or short_zone:
            score += 1                                  # cloud1 aligned
            if c2g == c1g:             score += 1      # cloud2 agrees
            if c3g == c1g:             score += 1      # cloud3 agrees
            if long_zone  and rsi_v < 45: score += 1  # RSI room
            if short_zone and rsi_v > 55: score += 1
            if price > e200_v if long_zone else price < e200_v:  score += 1
            if vol > avg_v * 1.5:       score += 1     # vol spike
            # price near 20-day high/low breakout
            h20 = df["High"].rolling(20).max().iloc[-1]
            l20 = df["Low"].rolling(20).min().iloc[-1]
            if long_zone  and price >= h20 * 0.985:   score += 1
            if short_zone and price <= l20 * 1.015:   score += 1
            if long_entry or short_entry:              score += 1  # fresh entry
            if c1g == c2g == c3g:                     score += 1  # all 3 clouds

        # ── Derived fields ────────────────────────
        vol_spike = "YES" if vol > avg_v * 1.5 else "no"
        ud = "↑ UP"   if df["Close"].iloc[-1] > df["Close"].iloc[-5] else "↓ DN"

        # SL / Targets
        if signal == "BUY":
            sl      = round(price - 2 * atr_v, 2)
            risk_pct= round(((price - sl) / price) * 100, 1)
            buy_px  = round(price, 2)
            t5      = round(price * 1.05, 2)
            t10     = round(price * 1.10, 2)
            t15     = round(price * 1.15, 2)
        elif signal == "SELL":
            sl      = round(price + 2 * atr_v, 2)
            risk_pct= round(((sl - price) / price) * 100, 1)
            buy_px  = round(price, 2)
            t5      = round(price * 0.95, 2)
            t10     = round(price * 0.90, 2)
            t15     = round(price * 0.85, 2)
        else:
            sl       = round(price - 2 * atr_v, 2)
            risk_pct = round(((price - sl) / price) * 100, 1)
            buy_px   = "-"
            t5 = t10 = t15 = "-"

        # EMA stack status
        if price > e21_v > e50_v > e200_v:
            ema_status = "BULL↑"
        elif price < e21_v < e50_v < e200_v:
            ema_status = "BEAR↓"
        elif price > e200_v:
            ema_status = "Above"
        else:
            ema_status = "Below"

        # Volume label
        vol_lbl = "HIGH" if vol > avg_v * 1.2 else ("AVG" if vol > avg_v * 0.8 else "low")

        # Structure
        h20 = df["High"].rolling(20).max().iloc[-1]
        l20 = df["Low"].rolling(20).min().iloc[-1]
        if   price >= h20 * 0.98:  struct = "BRKOUT"
        elif price <= l20 * 1.02:  struct = "BRKDWN"
        elif price > (h20 + l20) / 2: struct = "Upper"
        else:                          struct = "Lower"

        # TRIG: Cloud 1 direction
        trig = "GRN" if c1g else "RED"

        # LEAD: Cloud 2 (momentum lead)
        lead = "BULL" if c2g else "BEAR"

        return {
            "Ticker": symbol,
            "Signal": signal,
            "Score":  score,
            "Price":  round(price, 2),
            "Vol(M)": round(vol / 1e6, 2),
            "VolSpk": vol_spike,
            "RSI":    round(rsi_v, 1),
            "UD":     ud,
            "Buy":    buy_px,
            "SL":     sl,
            "Risk%":  risk_pct,
            "T5%":    t5,
            "T10%":   t10,
            "T15%":   t15,
            "EMA":    ema_status,
            "VOL":    vol_lbl,
            "STRUCT": struct,
            "TRIG":   trig,
            "LEAD":   lead,
        }
    except Exception:
        return None

# ──────────────────────────────────────────────
# COLOUR-MAP HELPERS
# ──────────────────────────────────────────────

def color_signal(v):
    if v == "BUY":  return green(bold(v))
    if v == "SELL": return red(bold(v))
    return dim(v)

def color_score(v):
    if v >= 7:  return green(bold(str(v)))
    if v >= 4:  return yellow(str(v))
    return dim(str(v))

def color_rsi(v):
    if v >= 70:  return red(str(v))
    if v <= 30:  return cyan(str(v))
    if v <= 50:  return green(str(v))
    return yellow(str(v))

def color_ud(v):
    return green(v) if "UP" in v else red(v)

def color_ema(v):
    if "BULL" in v: return green(v)
    if "BEAR" in v: return red(v)
    if "Above" in v: return yellow(v)
    return dim(v)

def color_struct(v):
    if "BRKOUT" in v: return green(bold(v))
    if "BRKDWN" in v: return red(bold(v))
    return dim(v)

def color_trig(v):
    return green(v) if v == "GRN" else red(v)

def color_lead(v):
    return green(v) if v == "BULL" else red(v)

def color_vol(v):
    if v == "HIGH": return cyan(bold(v))
    return dim(v)

def color_volspk(v):
    return cyan(bold(v)) if v == "YES" else dim(v)

# ──────────────────────────────────────────────
# TABLE PRINTER  (no tabulate dependency)
# ──────────────────────────────────────────────

COLS = [
    "Ticker","Signal","Score","Price","Vol(M)","VolSpk",
    "RSI","UD","Buy","SL","Risk%","T5%","T10%","T15%",
    "EMA","VOL","STRUCT","TRIG","LEAD",
]

COL_W = {
    "Ticker":6,"Signal":5,"Score":5,"Price":8,"Vol(M)":7,"VolSpk":6,
    "RSI":5,"UD":5,"Buy":8,"SL":8,"Risk%":5,"T5%":8,"T10%":8,"T15%":8,
    "EMA":6,"VOL":5,"STRUCT":6,"TRIG":4,"LEAD":4,
}

COLOR_FN = {
    "Signal": color_signal,
    "Score":  color_score,
    "RSI":    color_rsi,
    "UD":     color_ud,
    "EMA":    color_ema,
    "STRUCT": color_struct,
    "TRIG":   color_trig,
    "LEAD":   color_lead,
    "VOL":    color_vol,
    "VolSpk": color_volspk,
}

def strip_ansi(s):
    import re
    return re.sub(r"\033\[\d+m", "", str(s))

def pad(text, width, align="right"):
    raw = strip_ansi(str(text))
    pad_n = max(0, width - len(raw))
    if align == "left":
        return str(text) + " " * pad_n
    return " " * pad_n + str(text)

SEP = " | "   # column delimiter

def print_header():
    parts = []
    for c in COLS:
        w = COL_W[c]
        parts.append(bold(pad(c, w, "left" if c == "Ticker" else "right")))
    print(SEP.join(parts))
    # separator — account for " | " width between columns
    total_w = sum(COL_W[c] for c in COLS) + len(SEP) * (len(COLS) - 1)
    print("─" * total_w)

def print_row(row: dict):
    parts = []
    for c in COLS:
        val = row.get(c, "-")
        w   = COL_W[c]
        fn  = COLOR_FN.get(c)
        colored = fn(val) if fn else str(val)
        align = "left" if c == "Ticker" else "right"
        parts.append(pad(colored, w, align))
    print(SEP.join(parts))

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    global USE_COLOR

    parser = argparse.ArgumentParser(description="Nifty 500 Ripster+RSI Screener")
    parser.add_argument("--signal",    choices=["BUY","SELL","WAIT","ALL"], default="ALL")
    parser.add_argument("--min-score", type=int, default=0, metavar="N",
                        help="Minimum score to display (0–10)")
    parser.add_argument("--tickers",   nargs="+", metavar="SYM",
                        help="Override with custom ticker list (no .NS suffix)")
    parser.add_argument("--workers",   type=int, default=20,
                        help="Parallel download threads (default 20)")
    parser.add_argument("--no-color",  action="store_true")
    parser.add_argument("--no-c3",     action="store_true",
                        help="Disable Cloud-3 trend filter (more signals)")
    parser.add_argument("--sort",      choices=COLS, default="Score",
                        help="Column to sort by (default: Score)")
    args = parser.parse_args()

    if args.no_color:
        USE_COLOR = False

    symbols = args.tickers if args.tickers else fetch_nifty500_symbols()
    require_c3 = not args.no_c3

    print(bold(f"\n  ╔═══ Nifty 500  Ripster + RSI Screener  {'(C3 filter ON)' if require_c3 else '(C3 filter OFF)'} ═══╗"))
    print(bold(f"  ║  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}   Stocks: {len(symbols)}   Workers: {args.workers}  ║\n"))

    results = []
    errors  = 0
    done    = 0
    total   = len(symbols)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(screen, sym, require_c3=require_c3): sym for sym in symbols}
        for fut in as_completed(futs):
            done += 1
            sym = futs[fut]
            r   = fut.result()
            if r:
                results.append(r)
            else:
                errors += 1
            # progress
            pct = int(done / total * 40)
            bar = "█" * pct + "░" * (40 - pct)
            print(f"\r  [{bar}] {done}/{total}  ", end="", flush=True)

    print("\n")

    if not results:
        print(red("  No results found. Check your internet connection or ticker list."))
        sys.exit(1)

    df = pd.DataFrame(results)

    # ── Filter ─────────────────────────────────
    if args.signal != "ALL":
        df = df[df["Signal"] == args.signal]
    df = df[df["Score"] >= args.min_score]

    # ── Sort ───────────────────────────────────
    try:
        df = df.sort_values(args.sort, ascending=False)
    except Exception:
        pass

    if df.empty:
        print(yellow(f"  No stocks match: signal={args.signal}  min-score={args.min_score}"))
        sys.exit(0)

    # ── Print table ────────────────────────────
    print_header()
    for _, row in df.iterrows():
        print_row(row.to_dict())

    # ── Summary footer ─────────────────────────
    n_buy  = (df["Signal"] == "BUY").sum()
    n_sell = (df["Signal"] == "SELL").sum()
    n_wait = (df["Signal"] == "WAIT").sum()
    print()
    print(bold(f"  RESULTS: {len(df)} stocks shown   │  "
               f"{green(f'BUY:{n_buy}')}  {red(f'SELL:{n_sell}')}  {dim(f'WAIT:{n_wait}')}  │  "
               f"Errors/skipped: {errors}"))
    print()
    print(dim("  LEGEND ──────────────────────────────────────────────────────────────────"))
    print(dim("  TRIG   = Cloud 1 (8/9 EMA)     LEAD   = Cloud 2 (5/12 EMA)"))
    print(dim("  EMA    = EMA 21/50/200 stack    STRUCT = 20-bar price structure"))
    print(dim("  VolSpk = Vol > 1.5× 20d avg     UD     = 5-bar price direction"))
    print(dim("  Score  = confluence (0-10)      SL     = 2×ATR(14) stop-loss"))
    print(dim("  T5/10/15% = price targets from entry for BUY (reverse for SELL)\n"))

if __name__ == "__main__":
    main()