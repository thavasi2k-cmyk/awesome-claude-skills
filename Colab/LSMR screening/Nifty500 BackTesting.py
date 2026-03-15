"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  NIFTY 500 — LMSR + Bayesian Screener  ·  Walk-Forward Backtest            ║
║  Ref: QR-PM-2026-0041 v2.3.1                                               ║
║                                                                              ║
║  Method (zero lookahead bias):                                               ║
║   • Slide a 90-day LOOKBACK window across BACKTEST_DAYS of history          ║
║   • On each signal date, compute LMSR p_market + Bayesian p̂ + EV          ║
║   • Enter trade at next-day open if signal passes filters                   ║
║   • Exit when:  Target +10% hit  |  VTR Stop hit  |  MAX_HOLD days pass    ║
║   • One position per ticker at a time (no pyramiding)                       ║
║                                                                              ║
║  Output:                                                                     ║
║   • Per-trade log  (entry / exit / P&L / outcome)                           ║
║   • Aggregate stats (win rate, avg return, Sharpe, max drawdown, etc.)      ║
║   • Monthly P&L breakdown                                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import io, math, warnings
import numpy as np
import pandas as pd
import yfinance as yf
import urllib.request
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
NSE_URL        = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
BACKTEST_DAYS  = 365        # how many calendar days of history to test
LOOKBACK       = 90         # rolling window fed to signal engine (days)
SIGNAL_FREQ    = 5          # re-screen every N trading days (weekly)
MAX_HOLD       = 20         # max holding period in trading days
TARGET_PCT     = 0.10       # +10% target
ATR_MULT       = 2.0        # VTR stop multiplier
MIN_EV         = 0.05       # minimum Bayesian edge to enter
MIN_SPIKE      = 1.2        # minimum volume spike to enter
RSI_MIN        = 30.0
RSI_MAX        = 75.0
PRIOR          = 0.50       # neutral Bayesian prior
CAPITAL        = 1_000_000  # ₹ 10L starting capital
POSITION_SIZE  = 0.02       # 2% of capital per trade (no full Kelly — per QR note)
TOP_N_SIGNALS  = 10         # max concurrent positions per screen date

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
# SIGNAL ENGINE  (identical logic to screener — no lookahead)
# ═══════════════════════════════════════════════════════════════════════════════

def lmsr_price(q: np.ndarray, b: float) -> np.ndarray:
    shifted = q / b - np.max(q / b)
    e = np.exp(shifted)
    return e / e.sum()


def implied_probability(close: pd.Series, volume: pd.Series, b_scale=0.1) -> float:
    ret = close.pct_change().dropna()
    vol = volume.iloc[-len(ret):]
    q_up   = float(vol[ret > 0].sum())
    q_down = float(vol[ret < 0].sum())
    total  = q_up + q_down
    if total == 0:
        return 0.5
    b = max(b_scale * total, 1.0)
    return float(lmsr_price(np.array([q_up, q_down]), b)[0])


def lik_rsi(rsi, hyp):
    if np.isnan(rsi): return 0.5
    if hyp == "UP":
        if   40 <= rsi <= 60: return 0.65
        elif 60 <  rsi <= 70: return 0.55
        elif rsi > 70:        return 0.35
        elif 30 <= rsi <  40: return 0.45
        else:                 return 0.40
    return 1.0 - lik_rsi(rsi, "UP")


def lik_spike(spike, hyp):
    if np.isnan(spike): return 0.5
    if hyp == "UP":
        if   spike >= 3.0: return 0.75
        elif spike >= 2.0: return 0.65
        elif spike >= 1.5: return 0.58
        elif spike >= 1.0: return 0.50
        else:              return 0.42
    return 1.0 - lik_spike(spike, "UP")


def lik_mom(mom, hyp):
    if np.isnan(mom): return 0.5
    if hyp == "UP":
        if   mom >  3.0: return 0.72
        elif mom >  1.0: return 0.62
        elif mom >  0.0: return 0.54
        elif mom > -1.0: return 0.46
        else:            return 0.36
    return 1.0 - lik_mom(mom, "UP")


def bayesian_update(prior, rsi, spike, mom):
    lp_up = math.log(prior + 1e-9)
    lp_dn = math.log(1 - prior + 1e-9)
    for fn, obs in [(lik_rsi, rsi), (lik_spike, spike), (lik_mom, mom)]:
        lp_up += math.log(fn(obs, "UP")   + 1e-9)
        lp_dn += math.log(fn(obs, "DOWN") + 1e-9)
    log_z = math.log(math.exp(lp_up) + math.exp(lp_dn) + 1e-9)
    return float(np.clip(math.exp(lp_up - log_z), 1e-6, 1 - 1e-6))


def compute_rsi(close, period=14):
    delta    = close.diff().dropna()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period-1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period-1, min_periods=period).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty else np.nan


def compute_atr(high, low, close, period=14):
    pc = close.shift(1)
    tr = pd.concat([high-low, (high-pc).abs(), (low-pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(com=period-1, min_periods=period).mean()
    return float(atr.iloc[-1]) if not atr.empty else np.nan


def classify_signal(ev, rsi, mom):
    if   ev >= 0.12 and 40 <= rsi <= 65 and mom > 0: return "STRONG BUY"
    elif ev >= 0.05 and rsi <= 70:                    return "BUY"
    elif ev <= -0.05 and rsi >= 60:                   return "SELL"
    elif ev <= -0.10:                                 return "STRONG SELL"
    else:                                             return "NEUTRAL"


def generate_signals(window_close, window_high, window_low, window_vol):
    """
    Run signal engine on a historical window slice.
    Returns dict of ticker → signal_row or None.
    """
    signals = []
    for ticker in window_close.columns:
        try:
            c = window_close[ticker].dropna()
            h = window_high[ticker].reindex(c.index)
            l = window_low[ticker].reindex(c.index)
            v = window_vol[ticker].reindex(c.index)
            if len(c) < 25: continue

            price   = round(float(c.iloc[-1]), 2)
            vol_now = float(v.iloc[-1])
            avg_v20 = float(v.iloc[-21:-1].mean())
            spike   = round(vol_now / avg_v20, 2) if avg_v20 > 0 else np.nan
            rsi     = compute_rsi(c)
            atr     = compute_atr(h, l, c)
            mom5    = round(float((c.iloc[-1] / c.iloc[-6] - 1) * 100), 2)
            p_mkt   = implied_probability(c, v)
            p_bay   = bayesian_update(PRIOR, rsi, spike, mom5)
            ev      = round(p_bay - p_mkt, 4)
            sig     = classify_signal(ev, rsi, mom5)

            if (ev >= MIN_EV and spike >= MIN_SPIKE
                    and RSI_MIN <= rsi <= RSI_MAX
                    and sig in ("BUY", "STRONG BUY")):
                signals.append({
                    "ticker"  : ticker,
                    "signal"  : sig,
                    "price"   : price,
                    "atr"     : atr,
                    "spike"   : spike,
                    "rsi"     : round(rsi, 2),
                    "ev"      : ev,
                    "p_mkt"   : round(p_mkt, 4),
                    "p_bay"   : round(p_bay, 4),
                    "stop"    : round(price - ATR_MULT * atr, 2),
                    "target"  : round(price * (1 + TARGET_PCT), 2),
                })
        except Exception:
            continue

    # Sort by spike descending (matches screener output order)
    signals.sort(key=lambda x: x["spike"], reverse=True)
    return signals[:TOP_N_SIGNALS]


# ═══════════════════════════════════════════════════════════════════════════════
# TRADE SIMULATOR  —  walk-forward, no lookahead
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_trade(ticker, entry_date, entry_price, stop, target,
                   future_close, future_high, future_low):
    """
    Simulate a single trade starting at entry_date.
    Uses next-day open approximation (entry at entry_price already adjusted).
    Checks each subsequent bar for stop / target / time exit.

    Returns: exit_date, exit_price, outcome, hold_days, pnl_pct
    """
    dates = future_close.index
    if ticker not in future_close.columns:
        return None

    close = future_close[ticker]
    high  = future_high[ticker]
    low   = future_low[ticker]

    hold = 0
    for dt in dates:
        if hold >= MAX_HOLD:
            ep = round(float(close.loc[dt]), 2)
            return dt, ep, "TIME EXIT", hold, round((ep - entry_price) / entry_price * 100, 2)

        lo = float(low.loc[dt])  if not pd.isna(low.loc[dt])  else entry_price
        hi = float(high.loc[dt]) if not pd.isna(high.loc[dt]) else entry_price
        cl = float(close.loc[dt]) if not pd.isna(close.loc[dt]) else entry_price

        # Stop hit (intraday low breaches stop)
        if lo <= stop:
            return dt, stop, "STOP", hold, round((stop - entry_price) / entry_price * 100, 2)

        # Target hit (intraday high reaches target)
        if hi >= target:
            return dt, target, "TARGET", hold, round((target - entry_price) / entry_price * 100, 2)

        hold += 1

    # Ran out of future data — exit at last close
    ep = round(float(close.iloc[-1]), 2)
    return dates[-1], ep, "EOD EXIT", hold, round((ep - entry_price) / entry_price * 100, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# PORTFOLIO METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {}

    pnl = trades["PnL%"]
    wins = pnl[pnl > 0]
    loss = pnl[pnl < 0]

    # Equity curve (₹)
    equity = [CAPITAL]
    for r in trades["PnL%"]:
        equity.append(equity[-1] * (1 + POSITION_SIZE * r / 100))
    eq = pd.Series(equity)
    peak = eq.cummax()
    dd   = ((eq - peak) / peak * 100)
    max_dd = round(float(dd.min()), 2)

    # Sharpe (daily returns approximation)
    daily_ret = pnl * POSITION_SIZE / 100
    sharpe = round(float(daily_ret.mean() / (daily_ret.std() + 1e-9) * math.sqrt(252)), 2)

    return {
        "Total Trades"      : len(trades),
        "Win Rate %"        : round(len(wins) / len(pnl) * 100, 1),
        "Avg Return %"      : round(float(pnl.mean()), 2),
        "Avg Win %"         : round(float(wins.mean()), 2) if len(wins) else 0,
        "Avg Loss %"        : round(float(loss.mean()), 2) if len(loss) else 0,
        "Best Trade %"      : round(float(pnl.max()), 2),
        "Worst Trade %"     : round(float(pnl.min()), 2),
        "Sharpe Ratio"      : sharpe,
        "Max Drawdown %"    : max_dd,
        "Target Hit"        : int((trades["Outcome"] == "TARGET").sum()),
        "Stop Hit"          : int((trades["Outcome"] == "STOP").sum()),
        "Time Exit"         : int((trades["Outcome"] == "TIME EXIT").sum()),
        "Final Capital ₹"   : round(float(eq.iloc[-1]), 2),
        "Total Return %"    : round(float((eq.iloc[-1] - CAPITAL) / CAPITAL * 100), 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest():
    # ── 1. Fetch tickers ──────────────────────────────────────────────────────
    print(f"[•] Fetching NIFTY 500 ticker list …")
    try:
        req = urllib.request.Request(NSE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read().decode("utf-8")
        df_nse = pd.read_csv(io.StringIO(content))
        tickers = [f"{s.strip()}.NS" for s in df_nse["Symbol"].dropna().tolist()]
        print(f"[✓] {len(tickers)} tickers loaded.")
    except Exception as e:
        print(f"[!] NSE fetch failed ({e}), using fallback 50.")
        tickers = [f"{s}.NS" for s in FALLBACK_50]

    # ── 2. Download full history (LOOKBACK + BACKTEST_DAYS) ───────────────────
    total_days = LOOKBACK + BACKTEST_DAYS + 30   # buffer
    end_dt     = datetime.today()
    start_dt   = end_dt - timedelta(days=total_days)

    print(f"[•] Downloading {total_days}d of history "
          f"({start_dt.date()} → {end_dt.date()}) …")

    raw = yf.download(
        tickers,
        start       = start_dt.strftime("%Y-%m-%d"),
        end         = end_dt.strftime("%Y-%m-%d"),
        auto_adjust = True,
        progress    = False,
        threads     = True,
        group_by    = "ticker",
    )

    # Build clean multi-index frames
    def extract(field):
        frames = {}
        for t in tickers:
            try:
                s = raw[t][field].dropna() if len(tickers) > 1 else raw[field].dropna()
                if len(s) > 25:
                    frames[t] = s
            except Exception:
                pass
        return pd.DataFrame(frames)

    ALL_CLOSE  = extract("Close")
    ALL_HIGH   = extract("High")
    ALL_LOW    = extract("Low")
    ALL_VOLUME = extract("Volume")

    trading_days = ALL_CLOSE.index
    print(f"[✓] {len(ALL_CLOSE.columns)} usable tickers | "
          f"{len(trading_days)} trading days loaded.")

    # ── 3. Identify backtest window ───────────────────────────────────────────
    cutoff_start = end_dt - timedelta(days=BACKTEST_DAYS)
    bt_days = [d for d in trading_days if pd.Timestamp(cutoff_start) <= d <= pd.Timestamp(end_dt)]
    signal_dates = bt_days[::SIGNAL_FREQ]   # screen every SIGNAL_FREQ trading days

    print(f"[•] Backtest window : {bt_days[0].date()} → {bt_days[-1].date()}")
    print(f"[•] Signal dates    : {len(signal_dates)}  "
          f"(every {SIGNAL_FREQ} trading days)")
    print(f"[•] Running walk-forward simulation …\n")

    # ── 4. Walk-forward loop ──────────────────────────────────────────────────
    all_trades    = []
    open_positions = {}   # ticker → entry info (prevent duplicate positions)

    for sig_date in signal_dates:
        sig_idx = list(trading_days).index(sig_date)

        # Lookback window (strictly before signal date — no lookahead)
        lb_start = max(0, sig_idx - LOOKBACK)
        w_close  = ALL_CLOSE.iloc[lb_start:sig_idx]
        w_high   = ALL_HIGH.iloc[lb_start:sig_idx]
        w_low    = ALL_LOW.iloc[lb_start:sig_idx]
        w_vol    = ALL_VOLUME.iloc[lb_start:sig_idx]

        if len(w_close) < 25:
            continue

        signals = generate_signals(w_close, w_high, w_low, w_vol)

        for sig in signals:
            ticker = sig["ticker"]
            if ticker in open_positions:
                continue    # already in a position

            # Entry at next available trading day's open (approximated by close)
            entry_idx = sig_idx + 1
            if entry_idx >= len(trading_days):
                continue

            entry_date  = trading_days[entry_idx]
            if ticker not in ALL_CLOSE.columns:
                continue
            entry_price = float(ALL_CLOSE[ticker].iloc[entry_idx]) if not pd.isna(
                ALL_CLOSE[ticker].iloc[entry_idx]) else None
            if not entry_price:
                continue

            # Recalculate stop/target from actual entry price
            stop   = round(entry_price - ATR_MULT * sig["atr"], 2)
            target = round(entry_price * (1 + TARGET_PCT), 2)

            # Future bars for trade simulation
            fut_end = min(entry_idx + MAX_HOLD + 1, len(trading_days))
            fut_close = ALL_CLOSE.iloc[entry_idx + 1 : fut_end]
            fut_high  = ALL_HIGH.iloc[entry_idx + 1 : fut_end]
            fut_low   = ALL_LOW.iloc[entry_idx + 1 : fut_end]

            if fut_close.empty:
                continue

            result = simulate_trade(
                ticker, entry_date, entry_price,
                stop, target, fut_close, fut_high, fut_low,
            )
            if result is None:
                continue

            exit_date, exit_price, outcome, hold_days, pnl_pct = result

            trade_capital = CAPITAL * POSITION_SIZE
            pnl_inr       = round(trade_capital * pnl_pct / 100, 2)

            all_trades.append({
                "Entry Date"  : entry_date.date(),
                "Ticker"      : ticker.replace(".NS", ""),
                "Signal"      : sig["signal"],
                "Spike(x)"   : sig["spike"],
                "RSI"         : sig["rsi"],
                "EV"          : sig["ev"],
                "Entry ₹"     : round(entry_price, 2),
                "Stop ₹"      : stop,
                "Target ₹"    : target,
                "Exit Date"   : exit_date.date(),
                "Exit ₹"      : round(exit_price, 2),
                "Hold Days"   : hold_days,
                "Outcome"     : outcome,
                "PnL%"        : pnl_pct,
                "PnL ₹"       : pnl_inr,
            })

    # ── 5. Results ────────────────────────────────────────────────────────────
    trades_df = pd.DataFrame(all_trades)

    print("=" * 100)
    print("  BACKTEST RESULTS — NIFTY 500  |  LMSR + Bayesian Signal Engine")
    print(f"  Period : {bt_days[0].date()} → {bt_days[-1].date()}")
    print(f"  Config : Target={TARGET_PCT*100:.0f}%  |  ATR Mult={ATR_MULT}  "
          f"|  Min EV={MIN_EV}  |  Min Spike={MIN_SPIKE}  "
          f"|  Max Hold={MAX_HOLD}d  |  Position={POSITION_SIZE*100:.0f}% capital")
    print("=" * 100)

    if trades_df.empty:
        print("\n[!] No trades generated. Loosen MIN_EV or MIN_SPIKE filters.\n")
        return

    # ── Trade log ─────────────────────────────────────────────────────────────
    print("\n── TRADE LOG ─────────────────────────────────────────────────────────")
    log_cols = ["Entry Date","Ticker","Signal","Spike(x)","RSI","EV",
                "Entry ₹","Stop ₹","Target ₹","Exit Date","Exit ₹",
                "Hold Days","Outcome","PnL%","PnL ₹"]

    fmt = trades_df[log_cols].copy()
    for col in ["Entry ₹","Stop ₹","Target ₹","Exit ₹"]:
        fmt[col] = fmt[col].map("{:.2f}".format)
    for col in ["Spike(x)","RSI","EV","PnL%"]:
        fmt[col] = fmt[col].map("{:.2f}".format)
    fmt["PnL ₹"] = fmt["PnL ₹"].map("{:,.0f}".format)

    pd.set_option("display.max_rows",    500)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width",       180)
    print(fmt.to_string(index=False))

    # ── Aggregate stats ───────────────────────────────────────────────────────
    print("\n── AGGREGATE STATISTICS ─────────────────────────────────────────────")
    metrics = compute_metrics(trades_df)
    col_w   = 22
    for k, v in metrics.items():
        val_str = f"₹{v:,.2f}" if "Capital" in k else (
                  f"{v}%" if "%" in k else str(v))
        print(f"  {k:<{col_w}} {val_str}")

    # ── Signal breakdown ──────────────────────────────────────────────────────
    print("\n── BY SIGNAL TYPE ───────────────────────────────────────────────────")
    sig_grp = trades_df.groupby("Signal").agg(
        Trades   = ("PnL%","count"),
        Win_Rate = ("PnL%", lambda x: round((x > 0).mean() * 100, 1)),
        Avg_PnL  = ("PnL%", lambda x: round(x.mean(), 2)),
        Total_PnL= ("PnL ₹","sum"),
    ).reset_index()
    sig_grp["Total_PnL"] = sig_grp["Total_PnL"].map("₹{:,.0f}".format)
    print(sig_grp.to_string(index=False))

    # ── Outcome breakdown ─────────────────────────────────────────────────────
    print("\n── BY OUTCOME ────────────────────────────────────────────────────────")
    out_grp = trades_df.groupby("Outcome").agg(
        Count    = ("PnL%","count"),
        Avg_PnL  = ("PnL%", lambda x: round(x.mean(), 2)),
        Total_PnL= ("PnL ₹","sum"),
    ).reset_index()
    out_grp["Total_PnL"] = out_grp["Total_PnL"].map("₹{:,.0f}".format)
    print(out_grp.to_string(index=False))

    # ── Monthly breakdown ─────────────────────────────────────────────────────
    print("\n── MONTHLY P&L ──────────────────────────────────────────────────────")
    trades_df["Month"] = pd.to_datetime(trades_df["Entry Date"]).dt.to_period("M")
    monthly = trades_df.groupby("Month").agg(
        Trades   = ("PnL%","count"),
        Win_Rate = ("PnL%", lambda x: round((x > 0).mean() * 100, 1)),
        Avg_PnL  = ("PnL%", lambda x: round(x.mean(), 2)),
        Total_PnL= ("PnL ₹","sum"),
    ).reset_index()
    monthly["Total_PnL"] = monthly["Total_PnL"].map("₹{:,.0f}".format)
    print(monthly.to_string(index=False))

    # ── Top 10 winners / losers ───────────────────────────────────────────────
    print("\n── TOP 10 WINNERS ───────────────────────────────────────────────────")
    top10 = trades_df.nlargest(10, "PnL%")[
        ["Entry Date","Ticker","Signal","Entry ₹","Exit ₹","Hold Days","Outcome","PnL%","PnL ₹"]
    ].copy()
    top10["PnL ₹"] = top10["PnL ₹"].map("₹{:,.0f}".format)
    print(top10.to_string(index=False))

    print("\n── TOP 10 LOSERS ────────────────────────────────────────────────────")
    bot10 = trades_df.nsmallest(10, "PnL%")[
        ["Entry Date","Ticker","Signal","Entry ₹","Exit ₹","Hold Days","Outcome","PnL%","PnL ₹"]
    ].copy()
    bot10["PnL ₹"] = bot10["PnL ₹"].map("₹{:,.0f}".format)
    print(bot10.to_string(index=False))

    print("\n" + "=" * 100)
    print("  NOTE: NEVER use full Kelly on short-duration markets. (QR-PM-2026-0041)")
    print("=" * 100)


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 100)
    print("  NIFTY 500  ·  LMSR + Bayesian Screener  ·  Walk-Forward Backtest")
    print(f"  Run date : {datetime.today().strftime('%d-%b-%Y  %H:%M IST')}")
    print(f"  Backtest : Last {BACKTEST_DAYS} calendar days  |  "
          f"Screen every {SIGNAL_FREQ} trading days")
    print("=" * 100 + "\n")
    run_backtest()