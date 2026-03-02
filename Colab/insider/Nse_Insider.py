"""
NSE Insider Trading Scanner — Last 10 Days
===========================================
Fixed: proper NSE cookie bootstrap + multiple endpoint fallbacks.

NSE requires JavaScript-set cookies (nseappid, nsit).
We get them by hitting the right sequence of pages before any API call.

Usage:
    pip install requests pandas tabulate
    python nse_insider_scanner.py

    # Debug mode (prints raw response for diagnosis):
    python nse_insider_scanner.py --debug
"""

import requests
import pandas as pd
import time
import sys
import random
import argparse
from datetime import datetime, timedelta
from tabulate import tabulate

# ── Date Range (last 10 days) ─────────────────────────────────────────────────
TODAY     = datetime.today()
TO_DATE   = TODAY.strftime("%d-%m-%Y")
FROM_DATE = (TODAY - timedelta(days=10)).strftime("%d-%m-%Y")

NSE_BASE  = "https://www.nseindia.com"
NSE_API   = f"{NSE_BASE}/api"

HEADERS = {
    "User-Agent":      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept":          "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer":         "https://www.nseindia.com/companies-listing/corporate-filings-insider-trading",
    "Connection":      "keep-alive",
    "X-Requested-With": "XMLHttpRequest",
}

# ── Session Bootstrap ─────────────────────────────────────────────────────────

def create_session(debug: bool = False) -> requests.Session:
    """
    NSE sets critical cookies (nseappid, nsit) via JavaScript on certain pages.
    We must visit the exact page that loads the PIT widget to get them.
    """
    s = requests.Session()
    s.headers.update(HEADERS)

    warmup_sequence = [
        # Step 1: Root domain — sets initial cookies
        (f"{NSE_BASE}/", "text/html"),
        # Step 2: The insider trading page — triggers nseappid + nsit
        (f"{NSE_BASE}/companies-listing/corporate-filings-insider-trading", "text/html"),
        # Step 3: A known working API call — validates cookie state
        (f"{NSE_API}/market-status", "application/json"),
    ]

    print("[Init] Bootstrapping NSE session ...")
    for url, _ in warmup_sequence:
        try:
            r = s.get(url, timeout=20)
            cookies_now = list(s.cookies.keys())
            print(f"       {url.replace(NSE_BASE,'')[:62]:.<64} {r.status_code}  cookies: {cookies_now}")
            if debug:
                print(f"         Response headers: {dict(r.headers)}")
        except Exception as e:
            print(f"       [WARN] {e}")
        time.sleep(random.uniform(2.0, 3.5))

    # Show what cookies we have
    cookie_names = list(s.cookies.keys())
    print(f"\n[Init] Active cookies: {cookie_names}")
    has_needed = any(c in cookie_names for c in ["nseappid", "nsit", "bm_sz", "_ga"])
    if not has_needed:
        print("[WARN] Key NSE cookies not found — responses may be empty.")
        print("       Try running again; NSE sometimes needs 2 attempts to seed cookies.\n")
    else:
        print("[Init] Session ready.\n")

    return s

# ── HTTP GET with retry ───────────────────────────────────────────────────────

def safe_get(session: requests.Session, url: str, debug: bool = False):
    """GET with retry, returns parsed JSON or None."""
    for attempt in range(1, 4):
        try:
            r = session.get(url, timeout=30)
            if debug:
                print(f"  [DEBUG] Status: {r.status_code}")
                print(f"  [DEBUG] Response headers: {dict(r.headers)}")
                print(f"  [DEBUG] Body (first 500 chars): {r.text[:500]!r}")

            if r.status_code == 200 and r.text.strip():
                return r.json()
            elif r.status_code in (429, 403):
                wait = 3 ** attempt + random.uniform(1, 2)
                print(f"  [THROTTLE] {r.status_code} — waiting {wait:.1f}s ...")
                time.sleep(wait)
                # Re-warm session on throttle
                session.get(f"{NSE_BASE}/", timeout=15)
                time.sleep(2)
            elif r.status_code == 200 and not r.text.strip():
                print(f"  [WARN] Attempt {attempt}: Empty response body (cookie issue likely)")
                time.sleep(3)
            else:
                print(f"  [WARN] Attempt {attempt}: HTTP {r.status_code}")
                time.sleep(2)
        except requests.exceptions.JSONDecodeError as e:
            print(f"  [WARN] Attempt {attempt}: JSON decode failed — {e}")
            time.sleep(2)
        except Exception as e:
            print(f"  [ERROR] Attempt {attempt}: {e}")
            time.sleep(3)
    return None

# ── PIT Endpoints to try (in order) ──────────────────────────────────────────

def build_endpoints() -> list:
    """Return list of (label, url) to try for bulk PIT data."""
    base_params = f"from_date={FROM_DATE}&to_date={TO_DATE}"
    return [
        ("Bulk equities PIT",
         f"{NSE_API}/corporates-pit?index=equities&{base_params}"),

        ("Bulk equities PIT (no index)",
         f"{NSE_API}/corporates-pit?{base_params}"),

        ("Corporate filings — PIT (all)",
         f"{NSE_API}/corporates-pit?type=insider&index=equities&{base_params}"),

        ("Regulations-based endpoint",
         f"{NSE_BASE}/api/pit-data?from_date={FROM_DATE}&to_date={TO_DATE}"),

        ("Live insider trading feed",
         f"{NSE_API}/live-analysis-insider-trading?from_date={FROM_DATE}&to_date={TO_DATE}"),
    ]

# ── Fetch ─────────────────────────────────────────────────────────────────────

def fetch_pit(session: requests.Session, debug: bool = False) -> list:
    print(f"[Fetch] Period: {FROM_DATE}  ->  {TO_DATE}  (last 10 days)\n")

    for label, url in build_endpoints():
        print(f"[Fetch] Trying: {label}")
        print(f"        {url}\n")
        data = safe_get(session, url, debug=debug)
        if data:
            # NSE may use 'data', 'details', or 'insiderTrades' as key
            for key in ("data", "details", "insiderTrades", "records"):
                records = data.get(key)
                if records and isinstance(records, list) and len(records) > 0:
                    print(f"\n[Fetch] SUCCESS via '{key}' key — {len(records)} records.\n")
                    if debug:
                        print(f"  [DEBUG] Sample record keys: {list(records[0].keys())}")
                        print(f"  [DEBUG] Sample record: {records[0]}\n")
                    return records
            # If data is itself a list
            if isinstance(data, list) and len(data) > 0:
                print(f"\n[Fetch] SUCCESS (root list) — {len(data)} records.\n")
                return data
            print(f"  [WARN] Response received but no usable data key found.")
            if debug:
                print(f"  [DEBUG] Response keys: {list(data.keys()) if isinstance(data, dict) else 'list'}")
        print(f"  [FAIL] No data. Trying next endpoint ...\n")
        time.sleep(2)

    return []

# ── Parse ─────────────────────────────────────────────────────────────────────

def parse_date(raw: str) -> str:
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw[:12].strip(), fmt).strftime("%Y-%m-%d")
        except Exception:
            pass
    return raw[:10] if raw else "N/A"


def parse_records(records: list) -> pd.DataFrame:
    rows = []
    for r in records:
        tx = (r.get("buyOrSell", "") or r.get("tdpTransactionType", "")
              or r.get("transactionType", "")).strip().upper()

        raw_date = (r.get("acqfromDt") or r.get("acqtoDt")
                    or r.get("date") or r.get("dateOfAllotment", ""))
        trade_date = parse_date(str(raw_date))

        sym = (r.get("symbol") or r.get("companyName") or r.get("company", "")).strip()

        try:
            after  = float(str(r.get("afterAcqSharesNo",  0)).replace(",", "") or 0)
            before = float(str(r.get("beforeAcqSharesNo", 0)).replace(",", "") or 0)
            shares = abs(after - before)
            if shares == 0:
                shares = float(str(r.get("secAcq", 0) or r.get("noOfShares", 0)).replace(",", "") or 0)
        except Exception:
            shares = 0.0

        try:
            total_val = float(str(r.get("secVal", 0) or r.get("value", 0)).replace(",", "") or 0)
        except Exception:
            total_val = 0.0

        price   = round(total_val / shares, 2) if shares else 0.0
        insider = (r.get("acqName") or r.get("personName") or r.get("name", "Unknown")).strip()

        rows.append({
            "Ticker":          sym,
            "Insider":         insider,
            "Buy/Sell":        tx or "N/A",
            "Date":            trade_date,
            "Shares":          int(shares),
            "Price (Rs)":      price,
            "Total (Rs Lakh)": round(total_val / 1e5, 2),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values("Date", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df

# ── Alpha Score ───────────────────────────────────────────────────────────────

def cluster_score_per_ticker(df_buy: pd.DataFrame) -> pd.Series:
    result = {}
    for sym, grp in df_buy.groupby("Ticker"):
        grp = grp.copy()
        grp["Date"] = pd.to_datetime(grp["Date"], errors="coerce")
        grp = grp.dropna(subset=["Date"]).sort_values("Date")
        clusters = 0
        for _, row in grp.iterrows():
            window = grp[
                (grp["Date"] >= row["Date"]) &
                (grp["Date"] <= row["Date"] + timedelta(days=14))
            ]
            if window["Insider"].nunique() >= 2:
                clusters += 1
        result[sym] = clusters
    return pd.Series(result)


def minmax(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn) if mx > mn else pd.Series(0.0, index=s.index)


def compute_alpha_scores(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    buy = df[df["Buy/Sell"] == "BUY"]
    if buy.empty:
        return pd.DataFrame()

    freq  = buy.groupby("Ticker").size().rename("freq")
    val   = buy.groupby("Ticker")["Total (Rs Lakh)"].sum().rename("total_val")
    ratio = (buy.groupby("Ticker").size() / df.groupby("Ticker").size()).rename("buy_ratio")
    clust = cluster_score_per_ticker(buy).rename("cluster")

    s = pd.concat([freq, val, ratio, clust], axis=1).fillna(0)
    s["Alpha Score"] = (
        minmax(s["freq"])    * 25 +
        minmax(s["total_val"]) * 30 +
        minmax(s["buy_ratio"]) * 25 +
        minmax(s["cluster"])   * 20
    ).round(1)

    s = s.sort_values("Alpha Score", ascending=False).reset_index()
    out = s[["Ticker", "freq", "total_val", "buy_ratio", "cluster", "Alpha Score"]].copy()
    out.columns = ["Ticker", "Buy Count", "Total Buy (Rs L)", "Buy Ratio", "Clusters", "Alpha Score"]
    out["Buy Ratio"]        = out["Buy Ratio"].map("{:.0%}".format)
    out["Total Buy (Rs L)"] = out["Total Buy (Rs L)"].round(2)
    return out

# ── Display ───────────────────────────────────────────────────────────────────

W = 86

def sec(title):
    pad = (W - 2 - len(title)) // 2
    print(f"\n{'=' * pad}  {title}  {'=' * (W - 2 - pad - len(title))}\n")


def print_summary(df):
    buy  = df[df["Buy/Sell"] == "BUY"]
    sell = df[df["Buy/Sell"] == "SELL"]
    sec("OVERVIEW")
    print(tabulate([
        ["Scan period",           f"{FROM_DATE}  ->  {TO_DATE}  (last 10 days)"],
        ["Total insider trades",  len(df)],
        ["Unique stocks",         df["Ticker"].nunique()],
        ["BUY transactions",      len(buy)],
        ["SELL transactions",     len(sell)],
        ["Total insider buying",  f"Rs {buy['Total (Rs Lakh)'].sum():,.2f} Lakh"],
        ["Total insider selling", f"Rs {sell['Total (Rs Lakh)'].sum():,.2f} Lakh"],
    ], tablefmt="plain"))


def print_alpha(alpha_df):
    sec("ALPHA SCORE RANKING")
    print("  Weights: Buy Frequency 25% | Total Buy Value 30% | Buy Ratio 25% | Cluster Buys 20%\n")
    print(tabulate(alpha_df, headers="keys", tablefmt="pretty", showindex=False))


def print_trades(df, alpha_map):
    df = df.copy()
    df["Alpha"] = df["Ticker"].map(alpha_map).fillna(0).round(1)
    sec("ALL INSIDER TRADES  (newest first)")
    cols = ["Ticker", "Insider", "Buy/Sell", "Date", "Shares", "Price (Rs)", "Total (Rs Lakh)", "Alpha"]
    print(tabulate(df[cols], headers="keys", tablefmt="pretty", showindex=False))


def print_clusters(df):
    buy = df[df["Buy/Sell"] == "BUY"].copy()
    buy["Date"] = pd.to_datetime(buy["Date"], errors="coerce")
    events = []
    for sym, grp in buy.groupby("Ticker"):
        grp = grp.sort_values("Date")
        for _, row in grp.iterrows():
            window = grp[
                (grp["Date"] >= row["Date"]) &
                (grp["Date"] <= row["Date"] + timedelta(days=14))
            ]
            if window["Insider"].nunique() >= 2:
                events.append({
                    "Ticker":       sym,
                    "Window Start": str(row["Date"].date()),
                    "Insiders":     window["Insider"].nunique(),
                    "Trades":       len(window),
                    "Value (Rs L)": round(window["Total (Rs Lakh)"].sum(), 2),
                })
    if not events:
        return
    cdf = (pd.DataFrame(events)
           .drop_duplicates(subset=["Ticker", "Window Start"])
           .sort_values("Value (Rs L)", ascending=False))
    sec("CLUSTER BUY ALERTS  (>=2 insiders within 14 days)")
    print(tabulate(cdf, headers="keys", tablefmt="pretty", showindex=False))


def print_top_value(df):
    buy = df[df["Buy/Sell"] == "BUY"]
    top = (buy.groupby("Ticker")["Total (Rs Lakh)"].sum()
           .sort_values(ascending=False).head(15).reset_index())
    top.columns = ["Ticker", "Total Buy (Rs Lakh)"]
    sec("TOP 15 BY TOTAL INSIDER BUY VALUE")
    print(tabulate(top, headers="keys", tablefmt="pretty", showindex=False))

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true",
                   help="Print raw HTTP response details for diagnosis")
    return p.parse_args()

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    print(f"\n{'=' * W}")
    print("   NSE Insider Trading Scanner  |  Last 10 Days  |  Alpha Score Edition")
    print(f"{'=' * W}\n")

    session = create_session(debug=args.debug)
    records = fetch_pit(session, debug=args.debug)

    if not records:
        print("\n[!] No data returned from any endpoint.")
        print("\n    DIAGNOSIS STEPS:")
        print("    1. Run with --debug flag to see raw HTTP responses:")
        print("       python nse_insider_scanner.py --debug")
        print("    2. Open https://www.nseindia.com/companies-listing/corporate-filings-insider-trading")
        print("       in your browser, open DevTools > Network, filter by 'corporates-pit'")
        print("       and copy the exact URL NSE is using.")
        print("    3. Check if NSE is accessible from your IP / network.")
        sys.exit(0)

    print("[Analyse] Parsing & computing Alpha Scores ...")
    df       = parse_records(records)
    alpha_df = compute_alpha_scores(df)
    alpha_map = dict(zip(alpha_df["Ticker"], alpha_df["Alpha Score"])) if not alpha_df.empty else {}

    print_summary(df)
    if not alpha_df.empty:
        print_alpha(alpha_df)
    print_trades(df, alpha_map)
    print_clusters(df)
    print_top_value(df)

    print(f"\n{'=' * W}")
    print("   Scan complete.")
    print(f"{'=' * W}\n")


if __name__ == "__main__":
    main()