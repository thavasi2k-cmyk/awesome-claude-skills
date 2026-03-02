"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         NIFTY 500 PRE-BREAKOUT SCREENER — 5-SIGN CHECKLIST                 ║
║                                                                              ║
║  Signals:                                                                    ║
║  1. EMA Alignment     — Price > 50 DMA, 11/21 EMA launchpad                ║
║  2. Volume Behaviour  — Pocket Pivots, U/D ratio, RVOL                      ║
║  3. Structure         — NR3/NR5, tight flags, shallow pullbacks              ║
║  4. Trigger           — Range breakout, RVOL ≥ 1.5, ADR ≥ 3%               ║
║  5. Leadership        — RS Strength, near 52W high (within 20%)             ║
║                                                                              ║
║  Output: Ticker | Signal | Volume | Vol-Spike | RS | Price |                ║
║          Buy-Price | VTR-SL | T5% | T10% | T15%                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

Requirements:
    pip install yfinance pandas numpy requests tabulate colorama tqdm

Usage:
    python nifty500_prebreakout_screener.py

    Optional args via editing CONFIG below:
      - LOOKBACK_DAYS  : history to fetch (default 365)
      - MIN_SCORE      : minimum checklist score to display (0–5)
      - SAVE_CSV       : True/False to save results to CSV
      - WORKERS        : parallel download threads
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import time
import math
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "LOOKBACK_DAYS"        : 400,    # trading history to download
    "MIN_SCORE"            : 3,      # min checklist score to include (0-5)
    "SAVE_CSV"             : True,   # save results to nifty500_signals.csv
    "WORKERS"              : 20,     # parallel yfinance download threads
    "BENCHMARK_TICKER"     : "^NSEI",# Nifty 50 index for RS calculation
    "RS_PERIOD"            : 63,     # RS lookback in trading days (~3 months)
    "ATR_PERIOD"           : 14,     # ATR period for VTR stop-loss
    "ATR_SL_MULT"          : 2.0,    # ATR multiplier for stop-loss
    "VOL_MA_PERIOD"        : 20,     # MA period for average volume
    "RVOL_THRESHOLD"       : 1.5,    # relative volume trigger threshold
    "ADR_THRESHOLD"        : 3.0,    # average daily range % threshold
    "UD_RATIO_MIN"         : 2.0,    # up/down volume ratio minimum
    "PULLBACK_MAX_PCT"     : 15.0,   # max pullback % from high (tight flag)
    "HIGH52W_PCT"          : 20.0,   # max % below 52-week high (leadership)
    "POCKET_PIVOT_DAYS"    : 10,     # pocket pivot look-back days
    "EMA_FAST"             : 11,
    "EMA_SLOW"             : 21,
    "SMA_TREND"            : 50,
    "PRINT_TOP_N"          : 50,     # top N results to print
}


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — FETCH NIFTY 500 TICKERS
# ─────────────────────────────────────────────────────────────────────────────
def get_nifty500_tickers() -> list[str]:
    """Download live Nifty 500 constituent list from NSE India."""
    url = (
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    )
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        # Column might be 'Symbol' or 'SYMBOL'
        sym_col = [c for c in df.columns if "symbol" in c.lower()][0]
        tickers = [s.strip() + ".NS" for s in df[sym_col].tolist()]
        print(f"[✓] Fetched {len(tickers)} Nifty 500 tickers from NSE.")
        return tickers
    except Exception as e:
        print(f"[!] NSE fetch failed ({e}). Trying backup list …")
        return _backup_nifty500()


def _backup_nifty500() -> list[str]:
    """Small hardcoded backup — replace/extend as needed."""
    symbols = [
        "RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","ITC",
        "SBIN","BHARTIARTL","KOTAKBANK","LT","AXISBANK","HCLTECH","ASIANPAINT",
        "MARUTI","BAJFINANCE","TITAN","SUNPHARMA","ULTRACEMCO","WIPRO",
        "NESTLEIND","POWERGRID","NTPC","TECHM","ONGC","TATAMOTORS","TATASTEEL",
        "M&M","ADANIPORTS","BAJAJFINSV","INDUSINDBK","DRREDDY","CIPLA",
        "DIVISLAB","GRASIM","BPCL","COALINDIA","BRITANNIA","HINDALCO","VEDL",
        "JSWSTEEL","EICHERMOT","SHREECEM","APOLLOHOSP","PIDILITIND","HAVELLS",
        "DABUR","MUTHOOTFIN","TATACONSUM","BERGEPAINT",
    ]
    tickers = [s + ".NS" for s in symbols]
    print(f"[i] Using backup list of {len(tickers)} tickers.")
    return tickers


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — DOWNLOAD OHLCV DATA
# ─────────────────────────────────────────────────────────────────────────────
def download_ohlcv(tickers: list[str], days: int) -> dict[str, pd.DataFrame]:
    """
    Parallel download via yfinance Ticker.history() — avoids the MultiIndex
    column-mixing bug that occurs with yf.download() in newer yfinance builds.
    Returns {ticker: OHLCV DataFrame}.
    """
    end   = datetime.today()
    start = end - timedelta(days=days)
    data  = {}
    errors = 0

    def _fetch(t):
        try:
            tkr = yf.Ticker(t)
            df  = tkr.history(start=start, end=end, auto_adjust=True)
            if df is None or df.empty or len(df) < 60:
                return t, None
            # Ticker.history() always returns simple column names
            # Standardise to the 5 columns we need
            df = df.rename(columns={
                "open": "Open", "high": "High", "low": "Low",
                "close": "Close", "volume": "Volume",
            })
            # Keep only OHLCV; strip timezone from index safely
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            idx = pd.to_datetime(df.index)
            df.index = idx.tz_convert(None) if idx.tzinfo is not None else idx
            df = df.dropna()
            if len(df) < 60:
                return t, None
            return t, df
        except Exception:
            return t, None

    print(f"\n[→] Downloading {len(tickers)} tickers ({CONFIG['WORKERS']} threads) …")
    iterator = tickers
    if HAS_TQDM:
        iterator = tqdm(tickers, desc="Downloading", unit="tk")

    with ThreadPoolExecutor(max_workers=CONFIG["WORKERS"]) as ex:
        futures = {ex.submit(_fetch, t): t for t in tickers}
        for fut in as_completed(futures):
            t, df = fut.result()
            if df is not None:
                data[t] = df
            else:
                errors += 1

    print(f"[✓] Downloaded {len(data)} stocks  |  Failed/Skipped: {errors}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS — INDICATORS
# ─────────────────────────────────────────────────────────────────────────────
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()

def atr(df: pd.DataFrame, period: int) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([
        h - l,
        (h - prev_c).abs(),
        (l - prev_c).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def rs_strength(stock_close: pd.Series,
                bench_close: pd.Series,
                period: int = 63) -> float:
    """
    Relative Strength = (Stock % change over N days) - (Benchmark % change).
    Normalised 0–100 using percentile rank vs own history.
    """
    if len(stock_close) < period + 1 or len(bench_close) < period + 1:
        return np.nan
    stock_ret = stock_close.iloc[-1] / stock_close.iloc[-period] - 1
    bench_ret = bench_close.iloc[-1] / bench_close.iloc[-period] - 1
    return round((stock_ret - bench_ret) * 100, 2)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — APPLY EACH SIGNAL CRITERION
# ─────────────────────────────────────────────────────────────────────────────
def check_ema_alignment(df: pd.DataFrame) -> tuple[bool, str]:
    """
    1. Price > 50 SMA
    2. Price between or above 11/21 EMA (launchpad region)
    3. 11 EMA > 21 EMA (bullish stack)
    """
    c = df["Close"]
    sma50  = sma(c,  CONFIG["SMA_TREND"]).iloc[-1]
    ema11  = ema(c,  CONFIG["EMA_FAST"]).iloc[-1]
    ema21  = ema(c,  CONFIG["EMA_SLOW"]).iloc[-1]
    price  = c.iloc[-1]

    above_50sma  = price > sma50
    bullish_emas = ema11 > ema21
    # Launchpad: price is within ±3% of 21 EMA or above it
    near_launchpad = price >= ema21 * 0.97

    passed = above_50sma and bullish_emas and near_launchpad
    detail = (
        f"Price={price:.2f} > 50SMA={sma50:.2f}: {above_50sma}  |  "
        f"EMA11={ema11:.2f} > EMA21={ema21:.2f}: {bullish_emas}  |  "
        f"Near launchpad: {near_launchpad}"
    )
    return passed, detail


def check_volume_behaviour(df: pd.DataFrame) -> tuple[bool, str, float, float]:
    """
    1. Pocket pivot: today's volume > max down-day vol of prior N days
    2. U/D ratio > threshold
    3. RVOL ≥ 1.5
    Returns: (passed, detail, rvol, ud_ratio)
    """
    vol   = df["Volume"]
    close = df["Close"]
    pp_days = CONFIG["POCKET_PIVOT_DAYS"]
    vol_ma  = CONFIG["VOL_MA_PERIOD"]

    # Down days and their volumes
    daily_ret = close.pct_change()
    down_mask = daily_ret < 0

    if len(df) < pp_days + 2:
        return False, "Not enough data", np.nan, np.nan

    # Pocket pivot check
    prior_down_vols = vol[down_mask].iloc[-(pp_days + 1):-1]
    max_down_vol    = prior_down_vols.max() if len(prior_down_vols) > 0 else 0
    today_vol       = vol.iloc[-1]
    pocket_pivot    = today_vol > max_down_vol

    # U/D ratio over last 20 days
    recent_ret  = daily_ret.iloc[-vol_ma:]
    recent_vol  = vol.iloc[-vol_ma:]
    up_vol   = recent_vol[recent_ret > 0].sum()
    down_vol = recent_vol[recent_ret < 0].sum()
    ud_ratio = round(up_vol / down_vol, 2) if down_vol > 0 else 99.0

    # RVOL = today / avg(last 20d)
    avg_vol = vol.iloc[-vol_ma - 1:-1].mean()
    rvol    = round(today_vol / avg_vol, 2) if avg_vol > 0 else 0.0

    vol_spike_x = round(today_vol / avg_vol, 2) if avg_vol > 0 else 0.0

    passed  = pocket_pivot and ud_ratio >= CONFIG["UD_RATIO_MIN"] and rvol >= CONFIG["RVOL_THRESHOLD"]
    detail  = (
        f"PocketPivot={pocket_pivot}  |  U/D={ud_ratio:.2f}  |  "
        f"RVOL={rvol:.2f}x  |  AvgVol={avg_vol:,.0f}"
    )
    return passed, detail, vol_spike_x, ud_ratio


def check_structure(df: pd.DataFrame) -> tuple[bool, str]:
    """
    1. NR3 or NR5: today's range is the narrowest in last 3 or 5 bars
    2. Shallow pullback: current price is within 15% of recent 20-day high
    3. No wide/whipsaw candles (body/range ratio > 30%)
    """
    h, l, c = df["High"], df["Low"], df["Close"]
    rng    = (h - l).abs()
    today_range = rng.iloc[-1]

    nr3 = today_range == rng.iloc[-3:].min()
    nr5 = today_range == rng.iloc[-5:].min() if len(df) >= 5 else False

    recent_high    = h.iloc[-20:].max()
    pullback_pct   = (recent_high - c.iloc[-1]) / recent_high * 100
    tight_flag     = pullback_pct <= CONFIG["PULLBACK_MAX_PCT"]

    # Whipsaw check: if last 3 candles all have range > 2x their body
    bodies   = (c - df["Open"]).abs().iloc[-3:]
    ranges_3 = rng.iloc[-3:]
    noisy = ((ranges_3 / (bodies + 1e-9)) > 3).all()  # all 3 are spinning tops

    passed = (nr3 or nr5) and tight_flag and not noisy
    detail = (
        f"NR3={nr3}, NR5={nr5}  |  Pullback={pullback_pct:.1f}%  |  "
        f"TightFlag={tight_flag}  |  Noisy={noisy}"
    )
    return passed, detail


def check_trigger(df: pd.DataFrame) -> tuple[bool, str]:
    """
    1. Today breaks above the highest close of last 20 bars (tight range breakout)
    2. RVOL ≥ 1.5 on breakout bar
    3. ADR (avg daily range%) ≥ 3%
    """
    h, l, c = df["High"], df["Low"], df["Close"]
    vol      = df["Volume"]

    resistance   = c.iloc[-21:-1].max()        # prior 20-bar high
    breakout     = c.iloc[-1] > resistance

    avg_vol      = vol.iloc[-21:-1].mean()
    rvol         = vol.iloc[-1] / avg_vol if avg_vol > 0 else 0
    rvol_ok      = rvol >= CONFIG["RVOL_THRESHOLD"]

    adr_vals     = ((h - l) / l * 100).iloc[-20:]
    adr          = adr_vals.mean()
    adr_ok       = adr >= CONFIG["ADR_THRESHOLD"]

    passed = breakout and rvol_ok and adr_ok
    detail = (
        f"Breakout(>{resistance:.2f})={breakout}  |  "
        f"RVOL={rvol:.2f}x  |  ADR={adr:.2f}%"
    )
    return passed, detail


def check_leadership(df: pd.DataFrame, bench_close: pd.Series,
                     rs: float) -> tuple[bool, str]:
    """
    1. RS strength > 0 (outperforming benchmark)
    2. Price within 20% of 52-week high
    3. Multiple resistance tests (touched recent high 2+ times in past 20 bars)
    """
    c = df["Close"]
    h = df["High"]

    high52w = c.iloc[-252:].max() if len(c) >= 252 else c.max()
    price   = c.iloc[-1]
    pct_from_52w = (high52w - price) / high52w * 100
    near_52w = pct_from_52w <= CONFIG["HIGH52W_PCT"]

    # Multiple resistance tests: how many times high touched the 20-bar high zone
    recent_high = h.iloc[-20:].max()
    threshold   = recent_high * 0.99
    tests       = (h.iloc[-20:] >= threshold).sum()
    multi_test  = tests >= 2

    rs_positive = (not math.isnan(rs)) and rs > 0

    passed = rs_positive and near_52w and multi_test
    detail = (
        f"RS={rs:.2f}  |  {pct_from_52w:.1f}% from 52W-High  |  "
        f"ResTests={tests}  |  Near52W={near_52w}"
    )
    return passed, detail


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — SCORE & BUILD OUTPUT ROW
# ─────────────────────────────────────────────────────────────────────────────
def analyse_stock(ticker: str, df: pd.DataFrame,
                  bench_close: pd.Series) -> dict | None:
    """
    Run all 5 checks, compute output fields.
    Returns None if score < MIN_SCORE.
    """
    try:
        close  = df["Close"]
        high   = df["High"]
        volume = df["Volume"]
        price  = round(float(close.iloc[-1]), 2)

        # ── 5 Criteria ──────────────────────────────────────────────────────
        p1, d1            = check_ema_alignment(df)
        p2, d2, vol_x, ud = check_volume_behaviour(df)
        p3, d3            = check_structure(df)
        p4, d4            = check_trigger(df)
        rs                = rs_strength(close, bench_close, CONFIG["RS_PERIOD"])
        p5, d5            = check_leadership(df, bench_close, rs)

        score = sum([p1, p2, p3, p4, p5])
        if score < CONFIG["MIN_SCORE"]:
            return None

        # ── Signal ──────────────────────────────────────────────────────────
        if score == 5:
            signal = "STRONG BUY"
        elif score >= 4:
            signal = "BUY"
        elif score == 3:
            signal = "WATCH"
        else:
            signal = "NEUTRAL"

        # ── Buy Price = yesterday close (entry on breakout) ──────────────
        buy_price = round(float(close.iloc[-1]), 2)

        # ── VTR Stop-Loss = price – (ATR_MULT × ATR) ────────────────────
        atr_val    = atr(df, CONFIG["ATR_PERIOD"]).iloc[-1]
        vtr_sl     = round(buy_price - CONFIG["ATR_SL_MULT"] * atr_val, 2)

        # ── Targets ──────────────────────────────────────────────────────
        t5   = round(buy_price * 1.05, 2)
        t10  = round(buy_price * 1.10, 2)
        t15  = round(buy_price * 1.15, 2)

        # ── Volume Spike ─────────────────────────────────────────────────
        today_vol  = int(volume.iloc[-1])
        avg_vol    = int(volume.iloc[-CONFIG["VOL_MA_PERIOD"]-1:-1].mean())
        vol_spike  = round(today_vol / avg_vol, 2) if avg_vol > 0 else 0.0
        vol_M      = round(today_vol / 1_000_000, 2)   # millions

        return {
            "Ticker" : ticker.replace(".NS", ""),
            "Signal" : signal,
            "Score"  : f"{score}/5",
            "Price"  : price,
            "Vol(M)" : vol_M,
            "VolSpk" : vol_spike,
            "RS"     : rs,
            "UD"     : ud,
            "Buy"    : buy_price,
            "SL"     : vtr_sl,
            "Risk%"  : round((buy_price - vtr_sl) / buy_price * 100, 2),
            "T5%"    : t5,
            "T10%"   : t10,
            "T15%"   : t15,
            "EMA"    : "✓" if p1 else "✗",
            "VOL"    : "✓" if p2 else "✗",
            "STRUCT" : "✓" if p3 else "✗",
            "TRIG"   : "✓" if p4 else "✗",
            "LEAD"   : "✓" if p5 else "✗",
        }
    except Exception as e:
        # Silently skip broken tickers
        return None


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — RUN SCREENER
# ─────────────────────────────────────────────────────────────────────────────
def run_screener():
    print("\n" + "═" * 70)
    print("  NIFTY 500 PRE-BREAKOUT SCREENER  —  5-Sign Checklist")
    print(f"  Run date : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═" * 70)

    # 1. Get tickers
    tickers = get_nifty500_tickers()

    # 2. Download benchmark (Nifty 50) — Ticker.history() avoids MultiIndex bug
    print(f"\n[→] Downloading benchmark {CONFIG['BENCHMARK_TICKER']} …")
    bench_raw   = yf.Ticker(CONFIG["BENCHMARK_TICKER"]).history(period="2y", auto_adjust=True)
    bidx = pd.to_datetime(bench_raw.index)
    bench_raw.index = bidx.tz_convert(None) if bidx.tzinfo is not None else bidx
    # Normalise column name (may be 'Close' or 'close')
    bench_raw.columns = [c.capitalize() for c in bench_raw.columns]
    bench_close = bench_raw["Close"].dropna()
    print(f"[✓] Benchmark loaded: {len(bench_close)} rows")

    # 3. Download all OHLCV
    ohlcv_data = download_ohlcv(tickers, CONFIG["LOOKBACK_DAYS"])

    # 4. Analyse each stock
    print(f"\n[→] Analysing {len(ohlcv_data)} stocks …")
    results = []
    iterator = ohlcv_data.items()
    if HAS_TQDM:
        iterator = tqdm(ohlcv_data.items(), desc="Screening", unit="stk")

    for ticker, df in iterator:
        row = analyse_stock(ticker, df, bench_close)
        if row:
            results.append(row)

    if not results:
        print("\n[!] No stocks passed the minimum score filter.")
        return

    # 5. Sort: STRONG BUY first, then by score & RS
    signal_order = {"STRONG BUY": 0, "BUY": 1, "WATCH": 2, "NEUTRAL": 3}
    df_out = pd.DataFrame(results)
    df_out["_sig_rank"] = df_out["Signal"].map(signal_order)
    df_out = df_out.sort_values(
        ["_sig_rank", "VolSpk"], ascending=[True, False]
    ).drop(columns=["_sig_rank"]).reset_index(drop=True)

    # 6. Save CSV
    if CONFIG["SAVE_CSV"]:
        csv_name = f"nifty500_signals_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        df_out.to_csv(csv_name, index=False)
        print(f"\n[✓] Results saved → {csv_name}")

    # 7. Print summary table
    display_cols = [
        "Ticker", "Signal", "Score",
        "Price", "Vol(M)", "VolSpk",
        "RS", "UD",
        "Buy", "SL", "Risk%",
        "T5%", "T10%", "T15%",
        "EMA", "VOL", "STRUCT", "TRIG", "LEAD",
    ]
    top_n = min(CONFIG["PRINT_TOP_N"], len(df_out))
    display_df = df_out[display_cols].head(top_n)

    print(f"\n{'═'*70}")
    print(f"  TOP {top_n} RESULTS  (min score = {CONFIG['MIN_SCORE']}/5 | "
          f"total passed = {len(df_out)})")
    print(f"{'═'*70}\n")

    if HAS_TABULATE:
        print(tabulate(
            display_df,
            headers="keys",
            tablefmt="rounded_outline",
            showindex=True,
            floatfmt=".2f"
        ))
    else:
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 200)
        pd.set_option("display.float_format", "{:.2f}".format)
        print(display_df.to_string(index=True))

    # 8. Signal summary
    print(f"\n{'─'*50}")
    print("  SIGNAL BREAKDOWN")
    print(f"{'─'*50}")
    for sig, grp in df_out.groupby("Signal"):
        tag = ""
        if HAS_COLOR:
            if   sig == "STRONG BUY" : tag = Fore.GREEN  + "● " + Style.RESET_ALL
            elif sig == "BUY"        : tag = Fore.CYAN   + "● " + Style.RESET_ALL
            elif sig == "WATCH"      : tag = Fore.YELLOW + "● " + Style.RESET_ALL
            else                     : tag = "  "
        print(f"  {tag}{sig:12s}  →  {len(grp):3d} stocks")

    print(f"\n  Screened   : {len(ohlcv_data)} stocks")
    print(f"  Qualified  : {len(df_out)} stocks")
    print(f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*70}\n")

    return df_out


# ─────────────────────────────────────────────────────────────────────────────
#  LEGEND
# ─────────────────────────────────────────────────────────────────────────────
LEGEND = """
╔═══════════════════════════════════════════════════════════════════╗
║  COLUMN LEGEND                                                    ║
╠═══════════════════════════════════════════════════════════════════╣
║  Ticker  NSE symbol                                              ║
║  Signal  STRONG BUY / BUY / WATCH / NEUTRAL                     ║
║  Score   Criteria met out of 5                                   ║
║  Price   Last close price (₹)                                    ║
║  Vol(M)  Last bar volume in millions                             ║
║  VolSpk  Volume spike: today ÷ 20-day avg (e.g. 2.5x)           ║
║  RS      Relative Strength vs Nifty50 over 63 days (%)           ║
║  UD      Up-day vol / Down-day vol ratio (20 days)               ║
║  Buy     Suggested entry price (last close, ₹)                  ║
║  SL      VTR Stop-Loss = Buy − (2 × ATR14)                      ║
║  Risk%   % distance from Buy to Stop-Loss                        ║
║  T5%     +5% target  from Buy                                    ║
║  T10%    +10% target from Buy                                    ║
║  T15%    +15% target from Buy                                    ║
║  EMA     Price > 50SMA + 11/21 EMA launchpad                    ║
║  VOL     Pocket Pivot + U/D ≥ 2 + RVOL ≥ 1.5                   ║
║  STRUCT  NR3/NR5 + tight flag (≤15% pullback)                   ║
║  TRIG    Range breakout + RVOL ≥ 1.5 + ADR ≥ 3%                ║
║  LEAD    RS > 0 + within 20% of 52W high + multi-resistance     ║
╚═══════════════════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(LEGEND)
    df_results = run_screener()