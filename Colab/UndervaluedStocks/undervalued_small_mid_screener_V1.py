#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   NSE Mid-Cap & Small-Cap Undervalued Stock Screener  v3.0                 ║
║   Scoring-first design — almost no hard filters, max real results          ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALL:
    pip install yfinance pandas numpy tabulate requests

RUN:
    python3 nse_screener.py           # full run
    python3 nse_screener.py --debug   # show why each stock is rejected
    python3 nse_screener.py --test    # quick test on first 25 symbols

WHAT CHANGED FROM v2 → v3:
  • Only 2 true hard gates: valid MarketCap + valid PE
  • RSI moved to SOFT bonus (no more hard rejection)
  • CAGR moved to SOFT bonus (data gaps no longer kill the stock)
  • D/E normalization bug fixed (yfinance returns 85 → means 0.85)
  • 8 financial row name aliases for newer yfinance API compatibility
  • Score range 0–11, show stocks ≥ 2 by default
  • Volume spike threshold lowered to 1.2× for bonus
"""

import sys
import time
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tabulate import tabulate

warnings.filterwarnings("ignore")

DEBUG = "--debug" in sys.argv
TEST  = "--test"  in sys.argv

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CFG = {
    # ══ ONLY 2 HARD GATES (must pass) ══════════════════════════════════════
    "market_cap_cr_min"    : 300,    # ₹ Crore minimum
    "pe_max_hard"          : 500,    # sanity ceiling only (eliminates junk)

    # ══ SOFT SCORE THRESHOLDS (each awards +1 point) ═══════════════════════
    # Fundamental
    "roe_bonus_pct"        : 10.0,   # ROE ≥ this → +1
    "de_bonus_max"         : 1.0,    # D/E ≤ this → +1
    "pb_bonus_max"         : 2.0,    # P/B ≤ this → +1
    "sales_cagr_bonus"     : 8.0,    # Sales CAGR ≥ this % → +1
    "profit_cagr_bonus"    : 8.0,    # Profit CAGR ≥ this % → +1
    "promoter_bonus_min"   : 30.0,   # Promoter % ≥ this → +1
    # Technical
    "rsi_bonus_min"        : 30.0,   # RSI in this band → +1
    "rsi_bonus_max"        : 55.0,
    "vol_spike_bonus"      : 1.2,    # Vol spike ≥ this → +1
    # Extra quality
    # OCF > Net Profit → +1
    # PE < sector median → +1 (post-process)
    # Div yield ≥ set avg → +1 (post-process)

    # ══ DISPLAY CUTOFF ═════════════════════════════════════════════════════
    "min_score_to_show"    : 2,      # 0 = show all, raise to 3-4 to tighten

    # ══ TECHNICAL PARAMS ═══════════════════════════════════════════════════
    "vol_lookback_days"    : 20,
    "target_pct"           : 10.0,
    "atr_period"           : 14,
    "atr_sl_multiplier"    : 1.5,
    "rsi_period"           : 14,
    "history_days"         : 180,    # 6 months for RSI warmup
    "sleep_sec"            : 0.6,    # polite delay between yfinance calls
}

# ─────────────────────────────────────────────────────────────────────────────
# UNIVERSE
# ─────────────────────────────────────────────────────────────────────────────
MIDCAP_150 = [
    "AARTIIND","ABCAPITAL","ABFRL","AJANTPHARM","ALKEM","AMARAJABAT",
    "APOLLOHOSP","ASHOKLEY","AUROPHARMA","BAJAJHLDNG","BALKRISIND",
    "BALRAMCHIN","BANDHANBNK","BATAINDIA","BHARATFORG","BHEL","BIOCON",
    "BOSCHLTD","CANFINHOME","CASTROLIND","CESC","CHAMBLFERT","CHOLAFIN",
    "COFORGE","CONCOR","CROMPTON","CUMMINSIND","CYIENT","DALBHARAT",
    "DEEPAKNTR","DELTACORP","DIXON","ESCORTS","EXIDEIND",
    "FEDERALBNK","GLENMARK","GMRINFRA","GNFC","GODREJAGRO","GODREJPROP",
    "GRANULES","GUJGASLTD","HAL","HDFCAMC","HDFCLIFE","HINDPETRO",
    "IBULHSGFIN","ICICIPRULI","ICICIGI","IDFCFIRSTB","IGL",
    "INDHOTEL","INDIACEM","INDIAMART","INDIGO","IRCTC","JKCEMENT","JKTYRE",
    "JUBLFOOD","KAJARIACER","KANSAINER","KEI","KPITTECH","LALPATHLAB",
    "LTTS","LUPIN","MAHABANK","MAHINDCIE","MANAPPURAM","MARICO",
    "MCDOWELL-N","METROPOLIS","MFSL","MRF","MUTHOOTFIN",
    "NATIONALUM","NAVINFLUOR","NBCC","NCC","NMDC","OBEROIRLTY","OIL",
    "PAGEIND","PERSISTENT","PETRONET","PFC","PHOENIXLTD","PIIND",
    "RADICO","RAIN","RAMCOCEM","ROUTE","RVNL",
    "SAIL","SBICARD","SBILIFE","SHRIRAMFIN","SIEMENS","SJVN","SKFINDIA",
    "SONACOMS","SRTRANSFIN","SUNDARMFIN","SUNDRMFAST","SYNGENE","TATACHEM",
    "TATACOMM","TATAELXSI","TATAPOWER","TEAMLEASE","THERMAX",
    "TIINDIA","TIMKEN","TRENT","TRIDENT","TVSMOTORS","UBL",
    "UJJIVANSFB","UNIONBANK","UPL","VGUARD","VOLTAS","ZOMATO",
]

SMALLCAP_250 = [
    "AARTIDRUGS","AAVAS","ACE","AEGISLOG","AIAENG","AKZOINDIA",
    "ALEMBICLTD","ALEMBICPH","ALKYLAMINE","ALLCARGO","AMBIKCO","ANGELONE",
    "APARINDS","APOLLOTYRE","ASTRAL","ATUL","AVANTIFEED",
    "BAJAJCON","BALAMINES","BALMLAWRIE","BASF","BAYERCROP",
    "BEML","BERGEPAINT","BIRLASOFT","BLUEDART","BRIGADE",
    "CAPLIPOINT","CARBORUNIV","CCL","CDSL","CENTURYPLY","CERA",
    "CHEMCON","CHENNPETRO","CLEAN","COCHINSHIP","COROMANDEL",
    "COSMOFILMS","CRAFTSMAN","CRISIL","DATAMATICS","DEEPAKFERT",
    "DHANUKA","DODLA","ECLERX","EIDPARRY","ELGIEQUIP","EMAMILTD",
    "ERIS","ESABINDIA","FINEORG","FIRSTSOURCE","GABRIEL","GALAXYSURF",
    "GARFIBRES","GHCL","GILLETTE","GLAND","GLAXO","GODREJIND",
    "GPIL","GRINDWELL","GRSE","GULFOILLUB","HATSUN","HERITGFOOD",
    "HFCL","HIKAL","HINDCOPPER","HOMEFIRST","ICRA","IFBIND","IMFA",
    "INTELLECT","IPCALAB","IRB","IRCON","JBCHEPHARM","JCHAC",
    "JKLAKSHMI","JKPAPER","JMFINANCIL","JSWENERGY","JUBLINGREA",
    "JUSTDIAL","KALPATPOWR","KAMDHENU","KFINTECH","KIRLOSBROS",
    "KNRCON","KOLTEPATIL","KRBL","KSCL","LAXMIMACH","LAOPALA",
    "LEMONTREE","LUXIND","MANINFRA","MASFIN","MATRIMONY",
    "MINDACORP","MOSCHIP","MRPL","NAUKRI","NEWGEN","NFL","NLCINDIA",
    "NUVOCO","NYKAA","ORCHPHARMA","ORIENTBELL","ORIENTCEM",
    "PATELENG","PEL","PGIL","PIRAMALENT","PNBHOUSING","POLYCAB",
    "PRESTIGE","PRINCEPIPES","PSPPROJECT","PURVA","RAJRATAN","RALLIS",
    "RAMCOSYS","RATNAMANI","RBLBANK","RECLTD","REDINGTON","RITES",
    "ROSSARI","RPOWER","SAGCEM","SAREGAMA","SCHAEFFLER","SEQUENT",
    "SHAKTIPUMP","SHILPAMED","SHOPERSTOP","SOLARA","SOLARINDS",
    "SPANDANA","STARCEMENT","SUBROS","SUMICHEM","SUPRIYA","SURYAROSNI",
    "SYMPHONY","TANLA","TATAINVEST","TATATECH","TCI","TEJASNET",
    "THANGAMAYL","THYROCARE","TIRUMALCHM","TTKPRESTIG","TVTODAY",
    "UCALFUEL","UFLEX","UJJIVAN","ULTRAMARINE","UNIPARTS","VESUVIUS",
    "VIMTALABS","VOLTAMP","VRLLOG","VSTIND","VSTILE","WABAG",
    "WELCORP","WELSPUNIND","WESTLIFE","WONDERLA","YATHARTH","ZEEL",
    "ZYDUSLIFE",
]

ALL_SYMBOLS = sorted(set(MIDCAP_150 + SMALLCAP_250))
if TEST:
    ALL_SYMBOLS = ALL_SYMBOLS[:25]
    print("  [TEST MODE] Screening first 25 symbols\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def safe(val, default=None):
    try:
        if val is None:
            return default
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return default


def cagr_pct(start, end, years):
    try:
        if None in (start, end) or start == 0 or years < 0.5:
            return None
        if start < 0 and end < 0:          # both negative — invert direction
            return ((abs(start) / abs(end)) ** (1 / years) - 1) * 100
        if start < 0 or end < 0:
            return None                    # sign change — unreliable
        return ((end / start) ** (1 / years) - 1) * 100
    except Exception:
        return None


def calc_rsi(close: pd.Series, period=14):
    if len(close) < period + 5:
        return None
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    rsi      = 100 - (100 / (1 + rs))
    v = rsi.iloc[-1]
    return round(float(v), 2) if not np.isnan(v) else None


def calc_atr(high, low, close, period=14):
    prev = close.shift(1)
    tr   = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(com=period - 1, min_periods=period).mean()
    v   = atr.iloc[-1]
    return round(float(v), 4) if not np.isnan(v) else None


def series_cagr(series: pd.Series):
    """CAGR from a time-indexed Series (e.g., annual revenue)."""
    s = series.dropna().sort_index()
    if len(s) < 2:
        return None
    years = (s.index[-1] - s.index[0]).days / 365.25
    return cagr_pct(float(s.iloc[0]), float(s.iloc[-1]), years)


# ── financial row finder with many aliases ───────────────────────────────────
REV_ALIASES  = [
    ["total revenue"], ["revenue"], ["net revenue"],
    ["total sales"], ["sales"], ["operating revenue"],
    ["gross profit"],                        # fallback
]
NET_ALIASES  = [
    ["net income"], ["net profit"], ["profit after tax"],
    ["pat"], ["profit for the period"],
    ["net income from continuing operations"],
]
OCF_ALIASES  = [
    ["operating activities"],
    ["cash from operations"],
    ["net cash from operating"],
    ["operating cash flow"],
    ["cash generated from operations"],
]


def find_row(df: pd.DataFrame, alias_groups: list):
    """Try each alias group in order; return first match."""
    for keywords in alias_groups:
        for idx in df.index:
            s = str(idx).lower()
            if all(k.lower() in s for k in keywords):
                return df.loc[idx]
    return None


def vol_stats(hist: pd.DataFrame, lookback=20):
    if hist is None or hist.empty or "Volume" not in hist.columns:
        return None, None
    vol = hist["Volume"].dropna()
    if len(vol) < lookback + 1:
        return None, None
    cur = float(vol.iloc[-1])
    avg = float(vol.iloc[-(lookback + 1):-1].mean())
    return round(cur / 1e6, 3), (round(cur / avg, 2) if avg > 0 else None)


def normalise_de(raw):
    """
    yfinance debtToEquity quirks:
      - Returns the value already as a percentage-style float (e.g. 85 → D/E 0.85)
      - Values > 500 are almost certainly errors
    We convert to standard ratio: divide by 100 always.
    """
    if raw is None:
        return None
    v = float(raw)
    if v < 0 or v > 2000:
        return None
    return round(v / 100, 3)   # 85 → 0.85, 150 → 1.50


# ─────────────────────────────────────────────────────────────────────────────
# CORE SCREENER
# ─────────────────────────────────────────────────────────────────────────────

def screen(symbol: str):
    import yfinance as yf

    score  = 0
    notes  = []   # debug annotations

    def dbg(msg):
        if DEBUG:
            notes.append(msg)

    # ── Fetch ─────────────────────────────────────────────────────────────────
    try:
        tk   = yf.Ticker(symbol + ".NS")
        info = tk.info or {}
    except Exception as e:
        if DEBUG:
            print(f"    ✗ {symbol}: API fetch error — {e}")
        return None

    if not info or info.get("quoteType") not in ("EQUITY", "MUTUALFUND", None):
        if DEBUG and info:
            print(f"    ✗ {symbol}: Not equity ({info.get('quoteType')})")
        return None

    # ══ HARD GATE 1: Market Cap ══════════════════════════════════════════════
    mcap = safe(info.get("marketCap"))
    if not mcap or mcap < CFG["market_cap_cr_min"] * 1e7:
        if DEBUG:
            print(f"    ✗ {symbol}: MCap ₹{round(mcap/1e7) if mcap else '?'} Cr — below threshold")
        return None

    # ══ HARD GATE 2: PE must be a sane positive number ═══════════════════════
    pe = safe(info.get("trailingPE")) or safe(info.get("forwardPE"))
    if pe is None or pe <= 0 or pe > CFG["pe_max_hard"]:
        if DEBUG:
            print(f"    ✗ {symbol}: PE={pe} invalid/missing")
        return None

    # ── Collect fundamentals (all SOFT) ──────────────────────────────────────
    roe    = safe(info.get("returnOnEquity"))   # decimal e.g. 0.18
    de     = normalise_de(info.get("debtToEquity"))
    pb     = safe(info.get("priceToBook"))
    div_raw= safe(info.get("dividendYield"))
    div_pct= round(div_raw * 100, 2) if div_raw else None
    sector = info.get("sector", "Unknown")

    # Score: ROE
    if roe is not None:
        roe_pct = roe * 100
        if roe_pct >= CFG["roe_bonus_pct"]:
            score += 1
            dbg(f"ROE {round(roe_pct,1)}% ✅")
        else:
            dbg(f"ROE {round(roe_pct,1)}% (below {CFG['roe_bonus_pct']}%)")
    else:
        dbg("ROE N/A")
        roe_pct = None

    # Score: D/E
    if de is not None:
        if de <= CFG["de_bonus_max"]:
            score += 1
            dbg(f"D/E {de} ✅")
        else:
            dbg(f"D/E {de} (above {CFG['de_bonus_max']})")
    else:
        dbg("D/E N/A")

    # Score: P/B
    if pb is not None and pb > 0:
        if pb <= CFG["pb_bonus_max"]:
            score += 1
            dbg(f"P/B {round(pb,2)} ✅")
        else:
            dbg(f"P/B {round(pb,2)} (above {CFG['pb_bonus_max']})")
    else:
        dbg("P/B N/A")

    # ── Financials: Revenue & Net Profit CAGR (SOFT) ─────────────────────────
    sales_cagr  = None
    profit_cagr = None
    net_row     = None
    try:
        fin = tk.financials          # columns = dates, index = metric names
        if fin is not None and not fin.empty:
            rev_row = find_row(fin, REV_ALIASES)
            net_row = find_row(fin, NET_ALIASES)

            if rev_row is not None:
                sales_cagr = series_cagr(rev_row)
                if sales_cagr is not None and sales_cagr >= CFG["sales_cagr_bonus"]:
                    score += 1
                    dbg(f"Sales CAGR {round(sales_cagr,1)}% ✅")
                else:
                    dbg(f"Sales CAGR {sales_cagr and round(sales_cagr,1)}%")
            else:
                dbg("Revenue row not found in financials")

            if net_row is not None:
                profit_cagr = series_cagr(net_row)
                if profit_cagr is not None and profit_cagr >= CFG["profit_cagr_bonus"]:
                    score += 1
                    dbg(f"Profit CAGR {round(profit_cagr,1)}% ✅")
                else:
                    dbg(f"Profit CAGR {profit_cagr and round(profit_cagr,1)}%")
            else:
                dbg("Net income row not found in financials")
        else:
            dbg("No financials data available")
    except Exception as e:
        dbg(f"Financials error: {e}")

    # ── OCF > Net Profit (SOFT) ───────────────────────────────────────────────
    ocf_gt_np = False
    try:
        cf = tk.cashflow
        if cf is not None and not cf.empty and net_row is not None:
            ocf_row = find_row(cf, OCF_ALIASES)
            if ocf_row is not None:
                ocf = safe(ocf_row.dropna().iloc[0] if not ocf_row.dropna().empty else None)
                np_ = safe(net_row.dropna().iloc[0] if not net_row.dropna().empty else None)
                if ocf is not None and np_ is not None and ocf > np_:
                    ocf_gt_np = True
                    score += 1
                    dbg("OCF > NP ✅")
                else:
                    dbg(f"OCF {ocf} vs NP {np_}")
    except Exception as e:
        dbg(f"Cashflow error: {e}")

    # ── Price History: RSI, ATR, Volume (RSI is SOFT) ────────────────────────
    rsi      = None
    atr      = None
    cur_price= None
    vol_m    = None
    spike    = None
    try:
        end   = datetime.today()
        start = end - timedelta(days=CFG["history_days"])
        hist  = tk.history(
            start=start.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
            timeout=15,
        )
        if hist is not None and len(hist) >= CFG["rsi_period"] + 10:
            rsi       = calc_rsi(hist["Close"], CFG["rsi_period"])
            atr       = calc_atr(hist["High"], hist["Low"], hist["Close"], CFG["atr_period"])
            cur_price = round(float(hist["Close"].iloc[-1]), 2)
            vol_m, spike = vol_stats(hist, CFG["vol_lookback_days"])

            # Soft: RSI in accumulation zone
            if rsi is not None and CFG["rsi_bonus_min"] <= rsi <= CFG["rsi_bonus_max"]:
                score += 1
                dbg(f"RSI {rsi} in bonus band ✅")
            else:
                dbg(f"RSI {rsi} outside bonus band")

            # Soft: volume spike
            if spike and spike >= CFG["vol_spike_bonus"]:
                score += 1
                dbg(f"Vol spike {spike}× ✅")
            else:
                dbg(f"Vol spike {spike}×")
        else:
            dbg(f"Insufficient price history ({len(hist) if hist is not None else 0} bars)")
    except Exception as e:
        dbg(f"Price history error: {e}")

    # If we couldn't get a price at all, skip
    if cur_price is None:
        if DEBUG:
            print(f"    ✗ {symbol}: No price data")
            for n in notes:
                print(f"         {n}")
        return None

    # ── Promoter / Insider holding (SOFT) ────────────────────────────────────
    promoter_pct = None
    try:
        mh = tk.major_holders
        if mh is not None and not mh.empty:
            for i in range(len(mh)):
                label = str(mh.iloc[i, 1]).lower() if mh.shape[1] > 1 else ""
                if "insider" in label or "promoter" in label:
                    v = safe(mh.iloc[i, 0])
                    if v is not None:
                        promoter_pct = round(v * 100 if v <= 1.0 else v, 1)
                        if promoter_pct >= CFG["promoter_bonus_min"]:
                            score += 1
                            dbg(f"Promoter {promoter_pct}% ✅")
                        else:
                            dbg(f"Promoter {promoter_pct}%")
                        break
    except Exception as e:
        dbg(f"Major holders error: {e}")

    if DEBUG:
        status = "✅ PASS" if score >= CFG["min_score_to_show"] else "⚪ LOW SCORE"
        print(f"    {status}  {symbol}  score={score}")
        for n in notes:
            print(f"         • {n}")

    return {
        "symbol"          : symbol,
        "sector"          : sector,
        "industry"        : info.get("industry", "Unknown"),
        "mcap_cr"         : round(mcap / 1e7),
        "pe"              : round(pe, 1),
        "roe_pct"         : round(roe_pct, 1) if roe_pct is not None else None,
        "de"              : de,
        "pb"              : round(pb, 2) if pb else None,
        "sales_cagr"      : round(sales_cagr, 1) if sales_cagr is not None else None,
        "profit_cagr"     : round(profit_cagr, 1) if profit_cagr is not None else None,
        "ocf_gt_np"       : "✅" if ocf_gt_np else "—",
        "div_pct"         : div_pct,
        "rsi"             : rsi,
        "atr"             : atr,
        "price"           : cur_price,
        "vol_m"           : vol_m,
        "vol_spike"       : spike,
        "promoter"        : promoter_pct,
        "score"           : score,
        "below_sector_pe" : False,   # filled in post_process
        "div_above_avg"   : False,   # filled in post_process
    }


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESS  (sector PE + avg dividend + final score filter)
# ─────────────────────────────────────────────────────────────────────────────

def post_process(results: list) -> list:
    if not results:
        return results

    # ── Sector median PE bonus ────────────────────────────────────────────────
    sector_pes: dict = {}
    for r in results:
        sector_pes.setdefault(r["sector"], []).append(r["pe"])
    sector_median = {s: float(np.median(v)) for s, v in sector_pes.items()}

    for r in results:
        med = sector_median.get(r["sector"], r["pe"] + 1)
        if r["pe"] < med:
            r["below_sector_pe"] = True
            r["score"] += 1

    # ── Dividend yield vs set average bonus ───────────────────────────────────
    yields    = [r["div_pct"] for r in results if r["div_pct"] is not None]
    avg_yield = float(np.mean(yields)) if yields else 0.0
    for r in results:
        if r["div_pct"] is not None and r["div_pct"] >= avg_yield:
            r["div_above_avg"] = True
            r["score"] += 1

    # ── Score filter ──────────────────────────────────────────────────────────
    filtered = [r for r in results if r["score"] >= CFG["min_score_to_show"]]
    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL LOGIC
# ─────────────────────────────────────────────────────────────────────────────

def signal(r: dict) -> str:
    spike = r.get("vol_spike") or 0
    score = r.get("score", 0)
    rsi   = r.get("rsi") or 99

    if spike >= 1.5 and score >= 6 and rsi <= 55:
        return "🟢 STRONG BUY"
    if score >= 6 or (spike >= 1.3 and score >= 4):
        return "🟢 BUY"
    if spike >= 1.1 or score >= 4:
        return "🟡 WATCH"
    return "🔵 ACCUMULATE"


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────────────────────────────────────

def fmt(val, fmt_str, prefix="", suffix="", fallback="—"):
    if val is None:
        return fallback
    try:
        return f"{prefix}{val:{fmt_str}}{suffix}"
    except Exception:
        return str(val)


def display(results: list, screened: int) -> None:
    if not results:
        print("\n  ❌  No stocks reached the score threshold.")
        print(f"  → Set  min_score_to_show = 0  in CFG to see ALL screened stocks.")
        print("  → Run with --debug to inspect per-stock scoring.\n")
        return

    results.sort(key=lambda x: x.get("vol_spike") or 0, reverse=True)

    rows = []
    for r in results:
        spike  = r["vol_spike"]
        atr    = r["atr"] or 0
        buy    = r["price"]
        target = round(buy * (1 + CFG["target_pct"] / 100), 2)
        vtr_sl = round(buy - atr * CFG["atr_sl_multiplier"], 2)
        pe_f   = "✅" if r["below_sector_pe"] else " "
        dv_f   = "✅" if r["div_above_avg"]   else " "
        promo  = f"{r['promoter']}%" if r["promoter"] is not None else "N/A"

        rows.append([
            r["symbol"],
            signal(r),
            r["score"],
            fmt(r["vol_m"],   ".3f"),
            fmt(spike,        ".2f", suffix="×"),
            fmt(buy,          ".2f", prefix="₹"),
            fmt(buy,          ".2f", prefix="₹"),
            fmt(target,       ".2f", prefix="₹"),
            fmt(vtr_sl,       ".2f", prefix="₹"),
            fmt(r["rsi"],     ".1f"),
            f"{fmt(r['pe'],'.1f')} {pe_f}",
            fmt(r["pb"],      ".2f"),
            fmt(r["roe_pct"], ".1f", suffix="%"),
            fmt(r["de"],      ".2f"),
            (f"{r['div_pct']:.2f}% {dv_f}" if r["div_pct"] else "—"),
            r["ocf_gt_np"],
            fmt(r["sales_cagr"],  ".1f", suffix="%"),
            fmt(r["profit_cagr"], ".1f", suffix="%"),
            promo,
            r["sector"][:16],
        ])

    headers = [
        "Ticker","Signal","Score","Vol(M)","VolSpike",
        "Price","Buy@","Target\n+10%","VTR Stop",
        "RSI","P/E","P/B","ROE","D/E",
        "Div%","OCF>NP",
        "SalesCAGR\n5Y","ProfitCAGR\n5Y",
        "Promoter","Sector",
    ]

    W = 195
    sep = "═" * W
    print(f"\n{sep}")
    print("  NSE MID/SMALL CAP UNDERVALUED SCREENER  v3.0  —  Scoring-First Design")
    print(
        f"  {datetime.now():%d-%b-%Y  %H:%M}  |  "
        f"Universe: {screened}  |  "
        f"Passed hard gates: {screened}  |  "
        f"Score≥{CFG['min_score_to_show']}: {len(results)}"
    )
    print("─" * W)
    print(
        f"  HARD (2 gates): MCap≥₹{CFG['market_cap_cr_min']}Cr  |  PE valid (0–{CFG['pe_max_hard']})\n"
        f"  SCORE (+1 each): ROE≥{CFG['roe_bonus_pct']}%  D/E≤{CFG['de_bonus_max']}  P/B≤{CFG['pb_bonus_max']}  "
        f"SalesCAGR≥{CFG['sales_cagr_bonus']}%  ProfitCAGR≥{CFG['profit_cagr_bonus']}%  "
        f"OCF>NP  RSI {CFG['rsi_bonus_min']}–{CFG['rsi_bonus_max']}  "
        f"VolSpike≥{CFG['vol_spike_bonus']}×  PE<Sector  DivYld>avg  Promoter≥{CFG['promoter_bonus_min']}%"
    )
    print(sep)
    print()
    print(tabulate(rows, headers=headers, tablefmt="rounded_outline", stralign="center"))
    print()
    print("  LEGEND")
    print("  ─────────────────────────────────────────────────────────────────────────")
    print("  ✅ in P/E  = PE below sector peers median")
    print("  ✅ in Div% = Dividend yield above screened-set average")
    print("  VTR Stop   = Buy Price − (ATR14 × 1.5)  [Volatility-Adjusted Trailing Risk]")
    print("  Target     = Buy Price × 1.10  (10% upside)")
    print("  Score      = Count of soft criteria met (max 11)")
    print()
    print("  SIGNALS")
    print("  🟢 STRONG BUY  spike≥1.5× + score≥6 + RSI≤55")
    print("  🟢 BUY         score≥6  OR  (spike≥1.3 + score≥4)")
    print("  🟡 WATCH       spike≥1.1  OR  score≥4")
    print("  🔵 ACCUMULATE  low volume, build position gradually")
    print()
    print("  ⚠️  For educational / research use only.  Not SEBI-registered investment advice.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    try:
        import yfinance  # noqa
    except ImportError:
        print("\n  ❌  Install: pip install yfinance pandas numpy tabulate")
        sys.exit(1)

    total = len(ALL_SYMBOLS)
    print(f"\n  🔍  NSE Screener v3.0 — {total} stocks  |  Hard gates: MCap + valid PE only")
    if DEBUG:
        print("  [DEBUG ON — per-stock scoring shown]\n")
    else:
        print("  (use --debug to see per-stock scoring details)\n")

    results = []
    errors  = 0

    for i, sym in enumerate(ALL_SYMBOLS, 1):
        pad = f"  [{i:>3}/{total}]  {sym:<18}"
        print(pad, end="\r", flush=True)
        try:
            r = screen(sym)
            if r is not None:
                results.append(r)
                bar  = "█" * r["score"] + "░" * (11 - r["score"])
                rsi_s = f"RSI={r['rsi']}" if r["rsi"] else "RSI=—"
                spk_s = f"Spk={r['vol_spike']}×" if r["vol_spike"] else "Spk=—"
                print(f"{pad}  [{bar}] score={r['score']}  {rsi_s}  {spk_s}")
        except Exception as e:
            errors += 1
            if DEBUG:
                print(f"{pad}  ⚠️  {e}")
        time.sleep(CFG["sleep_sec"])

    print(f"\n\n  {'─'*60}")
    print(f"  Screened      : {total} stocks")
    print(f"  Passed gates  : {len(results)}")
    print(f"  Errors/skip   : {errors}")

    if not results:
        print("\n  ❌  Zero stocks passed even the 2 hard gates (MCap + valid PE).")
        print("\n  This usually means:")
        print("  1.  yfinance is rate-limited or offline — wait 10 min and retry")
        print("  2.  Run --test to check 25 stocks and confirm connectivity")
        print("  3.  Run --debug to see what data is coming back per stock")
        return

    final = post_process(results)
    print(f"  Score≥{CFG['min_score_to_show']}       : {len(final)} stocks")
    print(f"  {'─'*60}\n")
    display(final, len(results))


if __name__ == "__main__":
    main()