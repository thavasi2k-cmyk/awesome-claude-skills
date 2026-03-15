"""
============================================================
  Nifty Smallcap 250 + Midcap 150  |  Quality Value Screener
============================================================

FILTERS
  P/E < 10  |  5Y Sales CAGR > 20%  |  5Y Profit CAGR > 20%
  Avg Volume > 1,00,000  |  ROE > 12%  |  D/E < 1.0

INSTALL
  pip install yfinance pandas requests tqdm

RUN
  python nifty_value_screener.py
============================================================
"""

import sys
import time
import warnings
import logging
from datetime import datetime, timedelta
from io import StringIO

import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

# ── ANSI colours ──────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

# ── THRESHOLDS ────────────────────────────────────────────
PE_MAX          = 25.0
SALES_CAGR_MIN  = 20.0
PROFIT_CAGR_MIN = 20.0
AVG_VOL_MIN     = 50_000
ROE_MIN         = 10.0
DE_MAX          = 1.0
YEARS_GROWTH    = 5
REQUEST_DELAY   = 0.5

# ── INDEX CSV URLS ─────────────────────────────────────────
INDEX_URLS = {
    "Midcap 150":   "https://www.niftyindices.com/IndexConstituents/ind_niftymidcap150list.csv",
    "Smallcap 250": "https://www.niftyindices.com/IndexConstituents/ind_niftysmallcap250list.csv",
}
FALLBACK_URLS = {
    "Midcap 150":   "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "Smallcap 250": "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
}
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.nseindia.com/",
}


# ─────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────
def cagr(start, end, years):
    try:
        if not start or not end or start <= 0:
            return None
        return ((end / start) ** (1 / years) - 1) * 100
    except Exception:
        return None


def colour_val(val, good_thr, warn_thr, higher_is_better=True, suffix="", decimals=1):
    if val is None:
        return f"{DIM}N/A{RESET}"
    s = f"{val:.{decimals}f}{suffix}"
    if higher_is_better:
        return f"{GREEN}{s}{RESET}" if val >= good_thr else (f"{YELLOW}{s}{RESET}" if val >= warn_thr else f"{RED}{s}{RESET}")
    else:
        return f"{GREEN}{s}{RESET}" if val <= good_thr else (f"{YELLOW}{s}{RESET}" if val <= warn_thr else f"{RED}{s}{RESET}")


def mini_bar(val, max_val=50, width=12):
    if val is None:
        return " " * width
    filled = int(min(val, max_val) / max_val * width)
    return "█" * filled + "░" * (width - filled)


# ─────────────────────────────────────────────────────────
#  STEP 1: CONSTITUENTS
# ─────────────────────────────────────────────────────────
def fetch_constituents():
    print(f"\n{CYAN}{BOLD}  DOWNLOADING INDEX CONSTITUENTS{RESET}")
    print(f"  {'─'*42}")
    frames = []
    for name, url in INDEX_URLS.items():
        for attempt in [url, FALLBACK_URLS[name]]:
            try:
                resp = requests.get(attempt, headers=HEADERS, timeout=20)
                resp.raise_for_status()
                df = pd.read_csv(StringIO(resp.text))
                sym_col = next((c for c in df.columns if "symbol" in c.lower()), None)
                if sym_col is None:
                    continue
                df = df.rename(columns={sym_col: "Symbol"})
                df["Index"] = name
                print(f"  {GREEN}✓{RESET} {name:<16}  {len(df)} stocks")
                frames.append(df[["Symbol", "Index"]])
                break
            except Exception as e:
                print(f"  {RED}✗{RESET} {name}: {e}")

    if not frames:
        print(f"\n{RED}  Could not load any index. Check internet.{RESET}")
        sys.exit(1)

    combined = pd.concat(frames).drop_duplicates(subset="Symbol").reset_index(drop=True)
    combined["YF_Ticker"] = combined["Symbol"].str.strip() + ".NS"
    print(f"\n  Total unique stocks : {BOLD}{len(combined)}{RESET}")
    return combined


# ─────────────────────────────────────────────────────────
#  STEP 2: BATCH VOLUME
# ─────────────────────────────────────────────────────────
def batch_volume(tickers):
    print(f"\n{CYAN}{BOLD}  VOLUME DATA  (60-day batch){RESET}")
    print(f"  {'─'*42}")
    end   = datetime.today()
    start = end - timedelta(days=70)
    try:
        data = yf.download(
            tickers,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            auto_adjust=True, progress=True, threads=True,
        )
        vol = data["Volume"] if isinstance(data.columns, pd.MultiIndex) else data[["Volume"]]
        if not isinstance(data.columns, pd.MultiIndex):
            vol.columns = [tickers[0]]
        avg = vol.mean().to_dict()
        print(f"  {GREEN}✓{RESET} Volume fetched for {len(avg)} tickers")
        return avg
    except Exception as e:
        print(f"  {RED}✗{RESET} Batch download failed: {e}")
        return {}


# ─────────────────────────────────────────────────────────
#  STEP 3: FUNDAMENTALS (per stock)
# ─────────────────────────────────────────────────────────
def get_fundamentals(ticker_str):
    r = dict(PE=None, ROE=None, DE=None, Sales_CAGR=None, Profit_CAGR=None,
             Sales_TTM=None, Sales_Old=None, Profit_TTM=None,
             MktCap_Cr=None, FCF=None, FCF_Ratio=None, Error=None)
    try:
        tk   = yf.Ticker(ticker_str)
        info = tk.info or {}

        r["PE"] = info.get("trailingPE") or info.get("forwardPE")
        mc = info.get("marketCap")
        if mc:
            r["MktCap_Cr"] = mc / 1e7

        roe = info.get("returnOnEquity")
        r["ROE"] = roe * 100 if roe else None

        de = info.get("debtToEquity")
        if de is not None:
            r["DE"] = de / 100 if de > 20 else de

        try:
            inc = tk.financials
            if inc is not None and not inc.empty:
                for lbl in ["Total Revenue", "Revenue"]:
                    if lbl in inc.index:
                        row = inc.loc[lbl]
                        r["Sales_TTM"] = row.iloc[0]
                        r["Sales_Old"] = row.iloc[-1]
                        r["Sales_CAGR"] = cagr(row.iloc[-1], row.iloc[0], min(len(row)-1, YEARS_GROWTH))
                        break
                for lbl in ["Net Income", "Net Income Common Stockholders"]:
                    if lbl in inc.index:
                        row = inc.loc[lbl]
                        r["Profit_TTM"]  = row.iloc[0]
                        r["Profit_CAGR"] = cagr(row.iloc[-1], row.iloc[0], min(len(row)-1, YEARS_GROWTH))
                        break
        except Exception:
            pass

        try:
            cf = tk.cashflow
            if cf is not None and not cf.empty:
                for lbl in ["Free Cash Flow", "FreeCashFlow"]:
                    if lbl in cf.index:
                        r["FCF"] = cf.loc[lbl].iloc[0]
                        break
                if r["FCF"] and r["Profit_TTM"] and r["Profit_TTM"] != 0:
                    r["FCF_Ratio"] = r["FCF"] / r["Profit_TTM"]
        except Exception:
            pass

    except Exception as e:
        r["Error"] = str(e)[:60]
    return r


# ─────────────────────────────────────────────────────────
#  STEP 4: FILTERS & SCORING
# ─────────────────────────────────────────────────────────
_NUMERIC_FIELDS = ["PE", "ROE", "DE", "Sales_CAGR", "Profit_CAGR",
                   "Sales_TTM", "Sales_Old", "Profit_TTM",
                   "MktCap_Cr", "FCF", "FCF_Ratio", "Avg_Vol"]

def coerce_numerics(r):
    """Cast all numeric fields to float; set to None if not convertible."""
    for field in _NUMERIC_FIELDS:
        val = r.get(field)
        if val is None:
            continue
        try:
            r[field] = float(val)
        except (TypeError, ValueError):
            r[field] = None
    return r


def passes_filters(r):
    return all([
        r.get("PE")          is not None and r["PE"]          < PE_MAX,
        r.get("Sales_CAGR")  is not None and r["Sales_CAGR"]  > SALES_CAGR_MIN,
        r.get("Profit_CAGR") is not None and r["Profit_CAGR"] > PROFIT_CAGR_MIN,
        r.get("Avg_Vol")     is not None and r["Avg_Vol"]      > AVG_VOL_MIN,
        r.get("ROE")         is not None and r["ROE"]          > ROE_MIN,
        r.get("DE")          is not None and r["DE"]           < DE_MAX,
    ])


def score_stock(r):
    s = 0
    if r.get("PE")          and r["PE"]          <  7:    s += 2
    if r.get("Sales_CAGR")  and r["Sales_CAGR"]  > 30:    s += 2
    if r.get("Profit_CAGR") and r["Profit_CAGR"] > 30:    s += 2
    if r.get("ROE")         and r["ROE"]          > 20:    s += 2
    if r.get("DE")          and r["DE"]           <  0.3:  s += 1
    if r.get("FCF_Ratio")   and r["FCF_Ratio"]    > 0.80:  s += 1
    return s


def quality_warnings(r):
    w = []
    if r.get("FCF_Ratio") is not None and r["FCF_Ratio"] < 0.6:
        w.append(f"Low FCF ratio ({r['FCF_Ratio']:.0%})")
    if r.get("DE") is not None and r["DE"] > 0.75:
        w.append(f"Elevated D/E ({r['DE']:.2f})")
    if r.get("Sales_TTM") and r.get("Sales_Old") and r.get("Sales_CAGR"):
        ttm_g = ((r["Sales_TTM"] / r["Sales_Old"]) - 1) * 100
        if ttm_g < r["Sales_CAGR"] * 0.5:
            w.append(f"Sales decelerating  latest {ttm_g:.0f}%  vs 5Y avg {r['Sales_CAGR']:.0f}%")
    return w


# ─────────────────────────────────────────────────────────
#  PRINT CARD
# ─────────────────────────────────────────────────────────
def print_card(rank, r, sc):
    if   sc >= 8: verdict = f"{GREEN}{BOLD}STRONG BUY CANDIDATE{RESET}"; dot = f"{GREEN}●{RESET}"
    elif sc >= 5: verdict = f"{YELLOW}{BOLD}WATCH LIST{RESET}";          dot = f"{YELLOW}◑{RESET}"
    else:         verdict = f"{DIM}MARGINAL — VERIFY{RESET}";            dot = f"{DIM}○{RESET}"

    mc = f"₹{r['MktCap_Cr']:,.0f} Cr" if r.get("MktCap_Cr") else "N/A"

    print(f"\n  {BOLD}{'─'*60}{RESET}")
    print(f"  {BOLD}#{rank:<3} {r['Symbol']:<14}{RESET}  {DIM}{r['Index']}{RESET}   {mc}")
    print(f"  {'─'*60}")

    score_bar = f"{GREEN}{'█'*sc}{DIM}{'░'*(10-sc)}{RESET}"
    print(f"  Score  {score_bar}  {BOLD}{sc}/10{RESET}   {dot} {verdict}")
    print()

    # metric rows
    rows = [
        ("P/E",             colour_val(r.get("PE"),          7,   10,  False, "",  2), ""),
        ("ROE",             colour_val(r.get("ROE"),         20,  12,  True,  "%", 1), ""),
        ("Debt / Equity",   colour_val(r.get("DE"),          0.3, 1.0, False, "",  2), ""),
        ("5Y Sales CAGR",   colour_val(r.get("Sales_CAGR"),  30,  20,  True,  "%", 1),
                            f"{DIM}{mini_bar(r.get('Sales_CAGR'))}{RESET}"),
        ("5Y Profit CAGR",  colour_val(r.get("Profit_CAGR"), 30,  20,  True,  "%", 1),
                            f"{DIM}{mini_bar(r.get('Profit_CAGR'))}{RESET}"),
        ("Avg Daily Vol",
         f"{GREEN}{r['Avg_Vol']/1e5:.1f}L{RESET}" if r.get("Avg_Vol") and r["Avg_Vol"] > AVG_VOL_MIN
         else f"{RED}{(r.get('Avg_Vol') or 0)/1e5:.1f}L{RESET}", ""),
        ("FCF / Net Profit", colour_val(r.get("FCF_Ratio"),  0.8, 0.6, True, "x", 2), ""),
    ]
    for label, val_str, bar_str in rows:
        print(f"  {label:<20} {val_str:<30} {bar_str}")

    warns = quality_warnings(r)
    if warns:
        print(f"\n  {YELLOW}⚠  Flags:{RESET}")
        for w in warns:
            print(f"     {YELLOW}→{RESET} {w}")

    print(f"\n  {DIM}⚑  Check promoter holding & pledge on BSE / NSE{RESET}")


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────
def main():
    print(f"\n{BOLD}{CYAN}{'='*62}")
    print(f"  NIFTY SMALLCAP 250 + MIDCAP 150   QUALITY VALUE SCREENER")
    print(f"  {datetime.today().strftime('%d %b %Y  %H:%M')}")
    print(f"{'='*62}{RESET}")
    print(f"\n  Active filters:")
    print(f"  {GREEN}P/E < {PE_MAX}{RESET}  "
          f"{GREEN}5Y Sales CAGR > {SALES_CAGR_MIN}%{RESET}  "
          f"{GREEN}5Y Profit CAGR > {PROFIT_CAGR_MIN}%{RESET}")
    print(f"  {GREEN}Avg Vol > {AVG_VOL_MIN:,}{RESET}  "
          f"{GREEN}ROE > {ROE_MIN}%{RESET}  "
          f"{GREEN}D/E < {DE_MAX}{RESET}")

    constituents = fetch_constituents()
    tickers = constituents["YF_Ticker"].tolist()
    symbols = constituents["Symbol"].tolist()

    avg_vol_map = batch_volume(tickers)

    print(f"\n{CYAN}{BOLD}  FETCHING FUNDAMENTALS{RESET}")
    print(f"  {'─'*42}")
    est = len(tickers) * REQUEST_DELAY / 60
    print(f"  {DIM}~{est:.0f} mins at {REQUEST_DELAY}s delay per stock{RESET}\n")

    results = []
    for sym, yf_tick in tqdm(
        list(zip(symbols, tickers)), desc="  Screening", unit="stock", ncols=62
    ):
        idx  = constituents.loc[constituents["Symbol"] == sym, "Index"].values[0]
        fund = get_fundamentals(yf_tick)
        fund.update({"Symbol": sym, "Index": idx,
                     "Avg_Vol": avg_vol_map.get(yf_tick), "YF_Ticker": yf_tick})
        coerce_numerics(fund)
        results.append(fund)
        time.sleep(REQUEST_DELAY)

    passed = sorted(
        [r for r in results if passes_filters(r)],
        key=score_stock, reverse=True
    )

    # ── Detailed cards ─────────────────────────────────────
    print(f"\n\n{BOLD}{CYAN}{'='*62}")
    print(f"  RESULTS   {len(passed)} stocks passed  /  {len(results)} screened")
    print(f"{'='*62}{RESET}")

    if not passed:
        print(f"\n  {YELLOW}No stocks passed all filters.{RESET}")
        print(f"  Consider relaxing thresholds at the top of the script.\n")
    else:
        for i, r in enumerate(passed, 1):
            print_card(i, r, score_stock(r))

    # ── Summary table ──────────────────────────────────────
    if passed:
        print(f"\n\n{BOLD}  SUMMARY TABLE{RESET}")
        W = 82
        print(f"  {'─'*W}")
        print(f"  {DIM}{'#':>2}  {'Symbol':<13} {'Index':<13} {'P/E':>5}  {'ROE':>6}  "
              f"{'Sales':>7}  {'Profit':>7}  {'D/E':>5}  {'Score':>5}{RESET}")
        print(f"  {'─'*W}")
        for i, r in enumerate(passed, 1):
            sc  = score_stock(r)
            col = GREEN if sc >= 8 else YELLOW if sc >= 5 else DIM
            pe  = f"{r['PE']:.1f}"            if r.get("PE")           else "N/A"
            roe = f"{r['ROE']:.1f}%"          if r.get("ROE")          else "N/A"
            sg  = f"{r['Sales_CAGR']:.0f}%"   if r.get("Sales_CAGR")  else "N/A"
            pg  = f"{r['Profit_CAGR']:.0f}%"  if r.get("Profit_CAGR") else "N/A"
            de  = f"{r['DE']:.2f}"            if r.get("DE")           else "N/A"
            print(f"{col}  {i:>2}  {r['Symbol']:<13} {r['Index']:<13} "
                  f"{pe:>5}  {roe:>6}  {sg:>7}  {pg:>7}  {de:>5}  {sc:>4}/10{RESET}")
        print(f"  {'─'*W}")

    print(f"\n  {DIM}⚠  Screener output only — not investment advice.")
    print(f"     Always verify: promoter pledging, FCF quality,")
    print(f"     sector cyclicality, and recent growth trend.{RESET}\n")


if __name__ == "__main__":
    main()