"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  NIFTY 500 — LMSR + Bayesian Signal Screener                               ║
║  Ref: QR-PM-2026-0041 v2.3.1                                               ║
║                                                                              ║
║  Architecture:                                                               ║
║   1. Fetch NIFTY 500 list from NSE archives                                 ║
║   2. LMSR Cost Function → Market Implied Probability (p_market)             ║
║   3. Bayesian Sequential Updating → True Probability Estimate (p_hat)       ║
║   4. EV = p_hat − p_market  (Inefficiency Signal / Entry Condition)         ║
║   5. VTR Stop Loss = Current Price − (2 × ATR-14)                          ║
║                                                                              ║
║  Output columns:                                                             ║
║   Ticker | Current Volume | Volume Spike | RSI | Current Price |            ║
║   Buy Price | Target 10% | VTR Stop Loss                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import io
import math
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import urllib.request
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
# 0.  FETCH NIFTY 500 TICKER LIST
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_nifty500_tickers(url: str) -> list[str]:
    """
    Download NIFTY 500 constituent list from NSE archives and return
    a list of Yahoo Finance-compatible tickers (Symbol + '.NS').
    """
    print(f"[•] Fetching NIFTY 500 list from NSE …")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(content))
        # NSE CSV has a 'Symbol' column
        symbols = df["Symbol"].dropna().str.strip().tolist()
        tickers = [f"{s}.NS" for s in symbols]
        print(f"[✓] {len(tickers)} tickers loaded.")
        return tickers
    except Exception as e:
        print(f"[!] Failed to fetch NSE list: {e}")
        print("[!] Falling back to embedded fallback list …")
        return [f"{s}.NS" for s in FALLBACK_50]


# Small fallback in case NSE URL is unreachable
FALLBACK_50 = [
    "RELIANCE","TCS","HDFCBANK","ICICIBANK","INFY","SBIN","BHARTIARTL",
    "HINDUNILVR","ITC","KOTAKBANK","LT","HCLTECH","AXISBANK","BAJFINANCE",
    "ASIANPAINT","MARUTI","SUNPHARMA","TITAN","ULTRACEMCO","BAJAJFINSV",
    "NTPC","POWERGRID","TECHM","NESTLEIND","WIPRO","ONGC","COALINDIA",
    "ADANIENT","JSWSTEEL","TATAMOTORS","TATASTEEL","HINDALCO","CIPLA",
    "DRREDDY","DIVISLAB","APOLLOHOSP","EICHERMOT","BAJAJ-AUTO","HEROMOTOCO",
    "BPCL","INDUSINDBK","M&M","HDFCLIFE","BRITANNIA","SBILIFE","SHREECEM",
    "GRASIM","ADANIPORTS","TATACONSUM","VEDL",
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  LMSR COST FUNCTION  (Image 1, Eq. 1)
#     C(q) = b · ln( Σ e^(qi / b) )
# ═══════════════════════════════════════════════════════════════════════════════

def lmsr_cost(q: np.ndarray, b: float) -> float:
    """
    LMSR cost function for n mutually exclusive outcomes.
    q : quantity vector  (n,)
    b : liquidity parameter  (b > 0)
    """
    return b * np.log(np.sum(np.exp(q / b)))


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  LMSR PRICE FUNCTION — Softmax  (Image 1, Eq. 3)
#     p_i(q) = e^(qi/b) / Σ e^(qj/b)
# ═══════════════════════════════════════════════════════════════════════════════

def lmsr_price(q: np.ndarray, b: float) -> np.ndarray:
    """
    Instantaneous price vector (= softmax of q/b).
    Returns probabilities that sum to 1.
    """
    shifted = q / b - np.max(q / b)          # numerical stability
    exp_q   = np.exp(shifted)
    return exp_q / exp_q.sum()


def implied_probability_from_ohlcv(
    close: pd.Series,
    volume: pd.Series,
    b_scale: float = 0.1,
) -> float:
    """
    Derive LMSR market-implied probability of an 'UP' move.

    Interpretation:
      q_up   ≈ total volume on days where close > prev_close  (buyers dominate)
      q_down ≈ total volume on days where close < prev_close  (sellers dominate)
      b      = b_scale × total_volume  (liquidity parameter)

    Returns p_market ∈ (0, 1)
    """
    returns    = close.pct_change().dropna()
    vol_recent = volume.iloc[-len(returns):]

    q_up   = float((vol_recent[returns > 0]).sum())
    q_down = float((vol_recent[returns < 0]).sum())
    total  = q_up + q_down

    if total == 0:
        return 0.5

    b   = max(b_scale * total, 1.0)           # avoid b=0
    q   = np.array([q_up, q_down])
    p   = lmsr_price(q, b)
    return float(p[0])                         # probability of UP outcome


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  BAYESIAN SEQUENTIAL UPDATING  (Image 2, Eq. 2 & 3)
#
#     P(H | D1…Dt) ∝ P(H) · Π P(Dk | H)
#
#     In log-space (numerically stable):
#     log P(H|D) = log P(H) + Σ log P(Dk|H) − log Z
# ═══════════════════════════════════════════════════════════════════════════════

def likelihood_rsi(rsi: float, hypothesis: str) -> float:
    """
    P(RSI_signal | H)
    'UP'   hypothesis: RSI 40–70 is supportive; >70 overbought (less bullish)
    'DOWN' hypothesis: RSI <40 is supportive; <30 oversold bounce risk
    """
    if np.isnan(rsi):
        return 0.5
    if hypothesis == "UP":
        if   40 <= rsi <= 60: return 0.65
        elif 60 <  rsi <= 70: return 0.55
        elif rsi > 70:        return 0.35   # overbought → fade
        elif 30 <= rsi <  40: return 0.45
        else:                 return 0.40
    else:  # DOWN
        return 1.0 - likelihood_rsi(rsi, "UP")


def likelihood_vol_spike(spike: float, hypothesis: str) -> float:
    """
    P(VolSpike | H)
    High volume on an up day → bullish confirmation.
    """
    if np.isnan(spike):
        return 0.5
    if hypothesis == "UP":
        if   spike >= 3.0: return 0.75
        elif spike >= 2.0: return 0.65
        elif spike >= 1.5: return 0.58
        elif spike >= 1.0: return 0.50
        else:              return 0.42
    else:
        return 1.0 - likelihood_vol_spike(spike, "UP")


def likelihood_momentum(mom_5d: float, hypothesis: str) -> float:
    """
    P(5-day momentum | H)
    Positive recent momentum → UP confirmation.
    """
    if np.isnan(mom_5d):
        return 0.5
    if hypothesis == "UP":
        if   mom_5d >  3.0: return 0.72
        elif mom_5d >  1.0: return 0.62
        elif mom_5d >  0.0: return 0.54
        elif mom_5d > -1.0: return 0.46
        else:               return 0.36
    else:
        return 1.0 - likelihood_momentum(mom_5d, "UP")


def bayesian_update(
    prior: float,
    rsi: float,
    vol_spike: float,
    mom_5d: float,
) -> float:
    """
    Sequential Bayesian update (log-space, Image 2 Eq. 3).

    Signals D = [rsi_signal, vol_spike_signal, momentum_signal]
    Returns posterior p̂ = P(H=UP | D1, D2, D3)
    """
    log_prior_up   = math.log(prior + 1e-9)
    log_prior_down = math.log(1 - prior + 1e-9)

    signals = [
        (likelihood_rsi,       rsi),
        (likelihood_vol_spike, vol_spike),
        (likelihood_momentum,  mom_5d),
    ]

    log_p_up   = log_prior_up
    log_p_down = log_prior_down

    for lik_fn, obs in signals:
        log_p_up   += math.log(lik_fn(obs, "UP")   + 1e-9)
        log_p_down += math.log(lik_fn(obs, "DOWN") + 1e-9)

    # Normalise (log Z)
    log_Z  = math.log(math.exp(log_p_up) + math.exp(log_p_down) + 1e-9)
    p_hat  = math.exp(log_p_up - log_Z)
    return float(np.clip(p_hat, 1e-6, 1 - 1e-6))


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  EXPECTED VALUE — ENTRY / INEFFICIENCY SIGNAL  (Image 2, Eq. 4)
#     EV = p̂ · (1 − p) − (1 − p̂) · p  =  p̂ − p
# ═══════════════════════════════════════════════════════════════════════════════

def expected_value(p_hat: float, p_market: float) -> float:
    """
    EV = p̂ − p_market
    Positive EV → market underpricing the UP outcome → BUY signal.
    """
    return round(p_hat - p_market, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  TECHNICAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_rsi(close: pd.Series, period: int = 14) -> float:
    """Wilder RSI."""
    delta    = close.diff().dropna()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    rsi      = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2) if not rsi.empty else np.nan


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Average True Range (Wilder)."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(com=period - 1, min_periods=period).mean()
    return float(atr.iloc[-1]) if not atr.empty else np.nan


def vtr_stop_loss(price: float, atr: float, multiplier: float = 2.0) -> float:
    """
    Volatility-Trailing-Range stop loss.
    Stop = Current Price − (multiplier × ATR-14)
    """
    return round(price - multiplier * atr, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN SCREENER
# ═══════════════════════════════════════════════════════════════════════════════

def run_screener(
    nse_url      : str   = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    top_n        : int   = 50,
    min_ev       : float = 0.05,    # minimum EV edge for entry
    min_vol_spike: float = 1.2,     # minimum volume spike filter
    rsi_min      : float = 30.0,
    rsi_max      : float = 75.0,
    atr_mult     : float = 2.0,     # VTR stop multiplier
    lookback_days: int   = 90,      # history to download
    prior        : float = 0.50,    # Bayesian prior (neutral)
) -> pd.DataFrame:

    tickers = fetch_nifty500_tickers(nse_url)

    end_dt   = datetime.today()
    start_dt = end_dt - timedelta(days=lookback_days)

    print(f"[•] Downloading price data ({start_dt.date()} → {end_dt.date()}) …")

    raw = yf.download(
        tickers,
        start    = start_dt.strftime("%Y-%m-%d"),
        end      = end_dt.strftime("%Y-%m-%d"),
        auto_adjust = True,
        progress    = False,
        threads     = True,
        group_by    = "ticker",
    )

    rows = []
    total = len(tickers)

    for idx, ns_tick in enumerate(tickers, 1):
        try:
            # ── Extract per-ticker DataFrame ──────────────────────────────
            if total == 1:
                df = raw.copy()
            else:
                if ns_tick not in raw.columns.get_level_values(0):
                    continue
                df = raw[ns_tick].copy()

            df.dropna(subset=["Close", "Volume"], inplace=True)
            if len(df) < 25:
                continue

            close  = df["Close"]
            high   = df["High"]
            low    = df["Low"]
            volume = df["Volume"]
            label  = ns_tick.replace(".NS", "")

            # ── Basic metrics ─────────────────────────────────────────────
            current_price  = round(float(close.iloc[-1]),  2)
            current_volume = int(volume.iloc[-1])
            avg_vol_20     = float(volume.iloc[-21:-1].mean())
            vol_spike      = round(current_volume / avg_vol_20, 2) if avg_vol_20 > 0 else np.nan
            rsi_val        = compute_rsi(close)
            atr_val        = compute_atr(high, low, close)
            mom_5d         = round(float((close.iloc[-1] / close.iloc[-6] - 1) * 100), 2)

            # ── LMSR implied probability (§1 Image 1) ────────────────────
            p_market = implied_probability_from_ohlcv(close, volume)

            # ── Bayesian posterior p̂  (§2 Image 2) ──────────────────────
            p_hat = bayesian_update(
                prior     = prior,
                rsi       = rsi_val,
                vol_spike = vol_spike,
                mom_5d    = mom_5d,
            )

            # ── EV — inefficiency / entry signal  (§4 Image 2) ───────────
            ev = expected_value(p_hat, p_market)

            # ── Trade levels ──────────────────────────────────────────────
            buy_price  = current_price
            target_10  = round(buy_price * 1.10, 2)
            stop       = vtr_stop_loss(current_price, atr_val, atr_mult)

            # ── Buy / Sell Signal ─────────────────────────────────────────
            if   ev >= 0.12 and 40 <= rsi_val <= 65 and mom_5d > 0:
                signal = "STRONG BUY"
            elif ev >= 0.05 and rsi_val <= 70:
                signal = "BUY"
            elif ev <= -0.05 and rsi_val >= 60:
                signal = "SELL"
            elif ev <= -0.10:
                signal = "STRONG SELL"
            else:
                signal = "NEUTRAL"

            rows.append({
                "Ticker"   : label,
                "Signal"   : signal,
                "Vol (M)"  : round(current_volume / 1_000_000, 2),
                "Spike(x)" : vol_spike,
                "RSI"      : round(rsi_val,   2),
                "p_mkt"    : round(p_market,  4),
                "p_bay"    : round(p_hat,     4),
                "EV"       : round(ev,        4),
                "Price"    : round(current_price, 2),
                "Buy"      : round(buy_price,     2),
                "Target"   : round(target_10,     2),
                "Stop"     : round(stop,           2),
            })

        except Exception:
            continue

    if not rows:
        print("[!] No data could be processed.")
        return pd.DataFrame()

    df_out = pd.DataFrame(rows)

    # ── Apply filters ─────────────────────────────────────────────────────────
    df_out = df_out[
        (df_out["EV"]       >= min_ev)        &
        (df_out["Spike(x)"] >= min_vol_spike) &
        (df_out["RSI"]      >= rsi_min)       &
        (df_out["RSI"]      <= rsi_max)
    ]

    # Sort: highest Volume Spike first
    df_out.sort_values("Spike(x)", ascending=False, inplace=True)
    df_out.reset_index(drop=True, inplace=True)
    df_out.index += 1

    return df_out.head(top_n)


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pd.set_option("display.max_rows",     200)
    pd.set_option("display.max_columns",  20)
    pd.set_option("display.width",        200)
    pd.set_option("display.float_format", "{:,.4f}".format)

    NSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"

    print("=" * 90)
    print("  NIFTY 500 — LMSR Pricing + Bayesian Signal + EV Screener")
    print(f"  Run date : {datetime.today().strftime('%d-%b-%Y  %H:%M IST')}")
    print("  Ref      : QR-PM-2026-0041 v2.3.1")
    print("=" * 90)
    print()
    print("  Formula reference:")
    print("  [1]  LMSR Cost     : C(q) = b · ln( Σ e^(qi/b) )")
    print("  [2]  LMSR Price    : p_i  = e^(qi/b) / Σ e^(qj/b)   [softmax]")
    print("  [3]  Bayesian log  : log P(H|D) = log P(H) + Σ log P(Dk|H) − log Z")
    print("  [4]  EV Signal     : EV = p̂ − p_market")
    print("  [5]  VTR Stop      : Stop = Price − 2 × ATR(14)")
    print("  [!]  NOTE: NEVER full Kelly on short-duration markets (per QR note)")
    print()

    # ── CONFIG — tweak to taste ───────────────────────────────────────────────
    results = run_screener(
        nse_url       = NSE_URL,
        top_n         = 50,
        min_ev        = 0.05,    # only stocks with Bayesian edge ≥ 5%
        min_vol_spike = 1.2,     # volume spike ≥ 1.2×
        rsi_min       = 30.0,
        rsi_max       = 75.0,
        atr_mult      = 2.0,     # VTR stop = price − 2×ATR
        prior         = 0.50,    # neutral Bayesian prior
    )

    if results.empty:
        print("\n[!] No stocks matched all filter criteria.")
        print("    Try lowering min_ev or min_vol_spike.\n")
    else:
        display_cols = [
            "Ticker", "Signal", "Vol (M)", "Spike(x)", "RSI",
            "Price", "Buy", "Target", "Stop",
            "p_mkt", "p_bay", "EV",
        ]

        # Format: 2 dp for price cols, 2 dp for vol/spike/RSI/probs
        fmt = results[display_cols].copy()
        for col in ["Price", "Buy", "Target", "Stop"]:
            fmt[col] = fmt[col].map("{:.2f}".format)
        for col in ["Vol (M)", "Spike(x)", "RSI", "p_mkt", "p_bay", "EV"]:
            fmt[col] = fmt[col].map("{:.2f}".format)

        print(fmt.to_string())
        print()
        print(f"[✓] {len(results)} stocks passed all filters.")
        print(f"    Sorted by Volume Spike (highest first).")

    print()
    print("=" * 90)
    print("  COLUMN GLOSSARY")
    print("=" * 90)
    print("  Ticker    — NSE symbol")
    print("  Signal    — STRONG BUY / BUY / NEUTRAL / SELL / STRONG SELL")
    print("  Vol (M)   — Today's traded volume in Millions")
    print("  Spike(x)  — Today vol ÷ 20-day average volume")
    print("  RSI       — Wilder RSI-14")
    print("  Price     — Latest closing price (₹, 2 dp)")
    print("  Buy       — Entry price = current close (₹, 2 dp)")
    print("  Target    — Buy × 1.10  (₹, 2 dp)")
    print("  Stop      — Current Price − 2×ATR-14  (₹, 2 dp)")
    print("  p_mkt     — LMSR market-implied UP probability")
    print("  p_bay     — Bayesian posterior UP probability")
    print("  EV        — Edge = p_bay − p_mkt  (entry signal)")
    print("=" * 90)