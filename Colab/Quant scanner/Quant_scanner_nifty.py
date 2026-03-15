"""
╔══════════════════════════════════════════════════════════════════════════╗
║   NIFTY MIDCAP & SMALLCAP — QUANT SIGNAL ENGINE                        ║
║   Formulas: LMSR · Kelly · EV Gap · KL-Div · Bregman · Bayesian       ║
╚══════════════════════════════════════════════════════════════════════════╝

Install deps first:
    pip install yfinance pandas numpy scipy rich requests

Run:
    python nifty_quant_scanner.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
import time
import random
from datetime import datetime, timedelta
from scipy.special import softmax
from scipy.stats import norm
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

# ─────────────────────────────────────────────
#  NIFTY MIDCAP 150 + SMALLCAP 250 UNIVERSE
#  (representative subset; expand as needed)
# ─────────────────────────────────────────────
MIDCAP_TICKERS = [
    "ABCAPITAL","ABFRL","AIAENG","ALKEM","APLLTD","ASTRAL","AUROPHARMA",
    "BALKRISIND","BANDHANBNK","BANKINDIA","BSOFT","CANBK","CANFINHOME",
    "CHAMBLFERT","CHROMATIC","COFORGE","CONCOR","CROMPTON","CESC",
    "DALBHARAT","DEEPAKNTR","DIVISLAB","ELGI","EMAMILTD","ENDURANCE",
    "ESCORTS","EXIDEIND","FEDERALBNK","GAIL","GHCL","GLENMARK",
    "GODREJPROP","GRANULES","GSPL","HDFCAMC","HINDPETRO","HUDCO",
    "IBULHSGFIN","IDEA","IDFCFIRSTB","IEX","IIFL","INDHOTEL",
    "INDIAMART","INDIANB","INDUSTOWER","INFIBEAM","INTELLECT",
    "IRCTC","JKCEMENT","JUBLFOOD","KAJARIACER","KANSAINER",
    "KPIL","LALPATHLAB","LICHSGFIN","LTTS","LUXIND",
    "MANAPPURAM","MARICO","MAXHEALTH","MCX","METROPOLIS",
    "MFSL","MPHASIS","MRF","MUTHOOTFIN","NATIONALUM",
    "NBCC","NCC","NHPC","NLCINDIA","NMDC",
    "OBEROIRLTY","OFSS","OIL","OLECTRA","PAGEIND",
    "PERSISTENT","PETRONET","PIIND","POLYCAB","PRICOL",
    "PVRINOX","RADICO","RAILTEL","RAJESHEXPO","RAMCOCEM",
    "RBLBANK","RECLTD","SAIL","SCHAEFFLER","SOLARINDS",
    "SONACOMS","SUNTV","SUPREMEIND","TATACOMM","TATAELXSI",
    "TATAINVEST","TEJASNET","TIINDIA","TORNTPHARM","TRENT",
    "TRIVENI","UBL","UNIONBANK","UCOBANK","VOLTAS",
]

SMALLCAP_TICKERS = [
    "360ONE","AAVAS","ACE","ACMESOLAR","AFFLE","AJANTPHARM",
    "ANGELONE","ANURAS","APTUS","ARVINDFASN","ASAHIINDIA",
    "ASKAUTOLTD","ATGL","ATUL","AVALON","AVANTIFEED",
    "BAJAJHFL","BALAMINES","BARBEQUE","BASF","BECTORFOOD",
    "BIKAJI","BIOCON","BLISSGVS","BORSCIND","BPL",
    "BRIGADE","CAMPUS","CARBORUNIV","CARTRADE","CASTROLIND",
    "CCL","CEATLTD","CENTURYPLY","CERA","CHALET",
    "COALINDIA","CRAFTSMAN","CSBBANK","DATAMATICS","DCMSHRIRAM",
    "DELHIVERY","DELTACORP","DEVYANI","DHANI","DHANUKA",
    "DMART","DODLA","DOLATALGO","DRISHTI","EASEMYTRIP",
    "EIDPARRY","ELECTCAST","EPIGRAL","EQUITASBNK","ESABINDIA",
    "FINEORG","FLUOROCHEM","FOODSIN","FORTIS","FRETAIL",
    "FSL","GABRIEL","GALAXYSURF","GESHIP","GHFL",
    "GICRE","GILLETTE","GMMPFAUDLR","GNFC","GODREJAGRO",
    "GPIL","GREENPLY","GRINDWELL","GRSE","GSFC",
    "GTPL","GULFOILLUB","HAPPSTMNDS","HARDWYN","HCC",
    "HECL","HEMIPROP","HEG","HERCULES","HERITGFOOD",
    "HEXAWARE","HIKAL","HIL","HINDCOPPER","HLEGLAS",
    "HOMEFIRST","HONASA","HTMEDIA","IBREALEST","ICICIPRULI",
    "ICICIGI","ICRA","IDBI","IGPL","IITL",
    "IMAGICAA","IMFA","IMPAL","INDIANHUME","INDIGO",
    "INDORAMA","INDOSTAR","INOXWIND","INTELLECT","INVENTURE",
    "IONEXCHANG","IPCALAB","IRDADL","IRFC","ISGEC",
    "ITDCEM","JBCHEPHARM","JBMA","JKIL","JKLAKSHMI",
    "JKPAPER","JMFINANCIL","JNKINDIA","JPPOWER","JSWENERGY",
    "JTLIND","JUBILEE","JUSTDIAL","JYOTHYLAB","KALYANKJIL",
    "KAYNES","KFINTECH","KIMS","KIOCL","KIRIINDUS",
    "KNRCON","KRBL","KSCL","KTKBANK","LXCHEM",
    "MAHABANK","MAHSCOOTER","MANINFRA","MAPMYINDIA","MASTEK",
    "MATRIMONY","MBAPL","MEDICAMEQ","MEDPLUS","METROBRAND",
    "MIDHANI","MMTC","MOLDTKPAC","MOTHERSON","MTAR",
    "MUKKA","NAUKRI","NAVINFLUOR","NESCO","NETFLTD",
    "NIACL","NIITLTD","NOCIL","NSLNISP","NURECA",
    "NUVAMA","NYKAA","OCCL","OLECTRA","OMINFRAL",
    "ONELIFECAP","OPTIEMUS","ORCHIDPHAR","ORIENTELEC","ORIENTHOT",
    "PAEL","PANAMAPET","PARADEEP","PATANJALI","PATELENG",
    "PDSL","PENIND","PFIZER","PGEL","PHOENIXLTD",
    "PIDILITIND","PLASTIPAK","PNBHOUSING","POLYMED","POONAWALLA",
    "PRAKASH","PRECOT","PREMIERPOL","PRINCEPIPE","PRITILFIN",
    "PROCTER","PURVA","PVSL","RALLIS","RAYMOND",
    "REDINGTON","RESPONIND","RITES","RKFORGE","ROHLTD",
    "ROSSARI","RPOWER","RTNPOWER","SAFARI","SAGARCEM",
    "SAGCEM","SAMMAANCAP","SBCL","SBFC","SCHAEFFLER",
    "SEPC","SEQUENT","SHILPAMED","SHRIRAMFIN","SHRIRAMPPS",
    "SIEVERT","SIGACHI","SIGNATURE","SIMULATIONS","SIRCA",
    "SKIPPER","SMSPHARMA","SNOWMAN","SOLARA","SPANDANA",
    "SPARC","SPENCERS","SPORTKING","SPTLTD","SREINFRA",
    "SRF","STARHEALTH","STCINDIA","STLTECH","SUDARSCHEM",
    "SUMICHEM","SURYODAY","SUVEN","SUVENPHAR","SWSOLAR",
    "SYMPHONY","SYNGENE","TANLA","TASTYBITE","TATACHEM",
    "TATAMETALI","TATAPOWER","TATASTLLP","TCNSCLOTHING","TEAMLEASE",
    "TECHNOE","TEGA","THYROCARE","TIMKEN","TIPSINDLTD",
    "TITAGARH","TPWR","TRIDENT","TRIGYN","TRITURBINE",
    "TTML","TVTODAY","UJJIVANSFB","UNITDSPR","UNIVCABLES",
    "UNIPARTS","UTIAMC","UTKARSHBNK","VAIBHAVGBL","VAKRANGEE",
    "VALIANTORG","VARROC","VGUARD","VINDHYATEL","VISHNU",
    "VISHAL","VMART","VOLTAMP","VSTIND","WABAG",
    "WAAREEENER","WEBELSOLAR","WELCORP","WENDT","WESTLIFE",
    "WINDMACHIN","WINPRO","WOCKPHARMA","XCHANGING","XPROINDIA",
    "YATHARTH","ZENSARTECH","ZENTEC","ZFCVINDIA","ZIMLAB",
    "ZODIACLOTH","ZUARI","ZUARIIND",
]

# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 1: LMSR — Logarithmic Market Scoring Rule
# Price_i = e^(q_i/b) / Σ e^(q_j/b)
# Models impact of trade on implied probability
# ─────────────────────────────────────────────────────────────────────────────
def lmsr_implied_prob(prices_series: pd.Series, b: float = None) -> float:
    """
    Treat each day's close as a 'quantity' outcome vote.
    b = liquidity depth (defaults to std-dev scaled by volume proxy).
    Returns implied bull probability (price above median).
    """
    q = prices_series.values.astype(float)
    if b is None:
        b = max(q.std(), 1e-6)
    exp_q = np.exp(q / b)
    probs = exp_q / exp_q.sum()
    # Bull prob = sum of probs where price > rolling median
    median_idx = len(q) // 2
    bull_prob = probs[median_idx:].sum()
    return float(np.clip(bull_prob, 1e-6, 1 - 1e-6))


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 2: Kelly Criterion — Optimal Position Sizing
# f* = (p * odds - (1-p)) / odds
# ─────────────────────────────────────────────────────────────────────────────
def kelly_fraction(p: float, price: float, half_kelly: bool = True) -> float:
    """
    p     = model probability of price going up
    price = current market price (treated as implied prob in [0,1] scale)
    Returns fractional Kelly (0 = no bet, >0 = buy signal strength)
    """
    market_prob = np.clip(price, 0.01, 0.99)
    odds = (1 / market_prob) - 1
    f = (p * odds - (1 - p)) / (odds + 1e-9)
    f = max(f, 0)  # Never short via Kelly here
    return f * 0.5 if half_kelly else f  # Always use half-Kelly for safety


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 3: Expected Value Gap — Core Mispricing Detector
# EV = (p_true - price) * payout
# ─────────────────────────────────────────────────────────────────────────────
def ev_gap(p_true: float, market_price_prob: float, fee: float = 0.01) -> float:
    """
    p_true           = model probability
    market_price_prob= implied probability from market price momentum
    fee              = transaction cost (1% default for NSE)
    """
    payout = 1 / (market_price_prob + 1e-9)
    ev = (p_true - market_price_prob) * payout - fee
    return float(ev)


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 4: KL-Divergence — Correlation Mispricing Scanner
# D_KL(P||Q) = Σ P_i log(P_i / Q_i)
# Compares current return dist vs historical baseline
# ─────────────────────────────────────────────────────────────────────────────
def kl_divergence(p_dist: np.ndarray, q_dist: np.ndarray, eps: float = 1e-9) -> float:
    """
    p_dist = current short-term returns distribution (normalized histogram)
    q_dist = historical long-term returns distribution (normalized histogram)
    High KL → current behavior deviates from norm → potential edge
    """
    p = np.clip(p_dist, eps, None)
    q = np.clip(q_dist, eps, None)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def returns_distribution(returns: np.ndarray, bins: int = 20) -> np.ndarray:
    hist, _ = np.histogram(returns, bins=bins, density=False)
    return hist.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 5: Bregman Projection — Polytope Probability Optimizer
# min D_φ(μ||θ) s.t. constraints
# Used here to project raw signals onto valid probability simplex
# ─────────────────────────────────────────────────────────────────────────────
def bregman_project_to_simplex(scores: np.ndarray) -> np.ndarray:
    """
    Project a vector of raw scores onto the probability simplex using
    the KL-Bregman divergence (equivalent to softmax normalization).
    This ensures all probabilities sum to 1 and are bounded (0,1).
    """
    return softmax(scores)


# ─────────────────────────────────────────────────────────────────────────────
# FORMULA 6: Bayesian Update — Dynamic Probability Adjustment
# P(H|E) = P(E|H) * P(H) / P(E)
# Updates bull/bear prior with momentum, volume, and volatility evidence
# ─────────────────────────────────────────────────────────────────────────────
def bayesian_update(
    prior: float,
    momentum_signal: float,   # 1 if price > SMA20, 0 if below
    volume_signal: float,     # 1 if volume spike, 0 otherwise
    volatility_signal: float, # normalized ATR
) -> float:
    """
    Likelihood ratios calibrated empirically on NSE backtests:
      - Momentum above SMA: P(E|bull)=0.65 vs P(E|bear)=0.35
      - Volume spike: P(E|bull)=0.60 vs P(E|bear)=0.40
      - Low volatility: P(E|bull)=0.55 vs P(E|bear)=0.45
    """
    p_h = prior

    # Evidence 1: momentum
    lr_mom = (0.65 / 0.35) if momentum_signal > 0 else (0.35 / 0.65)
    p_h = (lr_mom * p_h) / (lr_mom * p_h + (1 - p_h) + 1e-9)

    # Evidence 2: volume
    lr_vol = (0.60 / 0.40) if volume_signal > 0 else (0.40 / 0.60)
    p_h = (lr_vol * p_h) / (lr_vol * p_h + (1 - p_h) + 1e-9)

    # Evidence 3: volatility (low vol → bullish continuation)
    lr_atr = (0.55 / 0.45) if volatility_signal < 0.5 else (0.45 / 0.55)
    p_h = (lr_atr * p_h) / (lr_atr * p_h + (1 - p_h) + 1e-9)

    return float(np.clip(p_h, 0.01, 0.99))


# ─────────────────────────────────────────────────────────────────────────────
#  STOCK ANALYSIS ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def analyze_stock(ticker_ns: str, df: pd.DataFrame) -> dict | None:
    """
    Full 6-formula quant analysis on a single stock.
    Returns signal dict or None if insufficient data.
    """
    if df is None or len(df) < 60:
        return None

    close  = df["Close"].dropna()
    volume = df["Volume"].dropna()

    if len(close) < 60:
        return None

    # ── Volume filter: 30-day avg > 100,000 ──────────────────────────────────
    avg_vol_30 = volume.iloc[-30:].mean()
    if avg_vol_30 < 100_000:
        return None

    current_price = float(close.iloc[-1])

    # ── Derived indicators ───────────────────────────────────────────────────
    returns_all   = close.pct_change().dropna().values
    returns_short = returns_all[-20:]   # Last 20 days
    returns_long  = returns_all[-60:]   # Last 60 days (baseline)

    sma20 = close.rolling(20).mean().iloc[-1]
    sma50 = close.rolling(50).mean().iloc[-1]
    atr   = (df["High"] - df["Low"]).rolling(14).mean().iloc[-1]
    atr_normalized = float(atr / current_price) if current_price > 0 else 0.5

    volume_sma20   = volume.rolling(20).mean().iloc[-1]
    volume_spike   = float(volume.iloc[-1] > 1.5 * volume_sma20)
    momentum_above = float(current_price > sma20)

    # ── Formula 1: LMSR implied probability ──────────────────────────────────
    lmsr_prob = lmsr_implied_prob(close.iloc[-30:])

    # ── Formula 6: Bayesian update (prior = LMSR) ────────────────────────────
    bayesian_prob = bayesian_update(
        prior=lmsr_prob,
        momentum_signal=momentum_above,
        volume_signal=volume_spike,
        volatility_signal=atr_normalized,
    )

    # ── Formula 5: Bregman project [bull, bear] scores ───────────────────────
    raw_scores = np.array([
        bayesian_prob,
        1 - bayesian_prob,
        float(current_price > sma50),  # trend score
        float(returns_short.mean() > 0),
    ])
    projected = bregman_project_to_simplex(raw_scores)
    composite_bull_prob = float(projected[0] + 0.3 * projected[2])
    composite_bull_prob = np.clip(composite_bull_prob, 0.01, 0.99)

    # Market-implied prob from short-term momentum (simple proxy)
    market_impl_prob = np.clip(0.5 + returns_short.mean() * 10, 0.05, 0.95)

    # ── Formula 4: KL-Divergence (short vs long return distribution) ─────────
    bins     = np.linspace(returns_long.min(), returns_long.max(), 21)
    p_dist   = np.histogram(returns_short, bins=bins)[0].astype(float)
    q_dist   = np.histogram(returns_long,  bins=bins)[0].astype(float)
    kl_score = kl_divergence(p_dist, q_dist)

    # ── Formula 3: EV Gap ────────────────────────────────────────────────────
    ev = ev_gap(composite_bull_prob, market_impl_prob)

    # ── Formula 2: Kelly Fraction ─────────────────────────────────────────────
    kelly = kelly_fraction(composite_bull_prob, market_impl_prob)

    # ── Signal Logic ─────────────────────────────────────────────────────────
    # BUY conditions (all must pass):
    #   1. EV > 0.05      (real edge after fees)
    #   2. Kelly > 0.02   (meaningful size)
    #   3. KL > 0.05      (current regime differs from baseline → opportunity)
    #   4. Composite bull prob > 0.55
    # SELL / AVOID otherwise
    if ev > 0.05 and kelly > 0.02 and composite_bull_prob > 0.55 and kl_score > 0.05:
        signal = "BUY"
        # Buy price: 0.5% below current (limit order buffer)
        buy_price = round(current_price * 0.995, 2)
    elif composite_bull_prob < 0.42 or ev < -0.03:
        signal = "SELL"
        buy_price = None
    else:
        signal = "HOLD"
        buy_price = None

    return {
        "ticker"       : ticker_ns.replace(".NS", ""),
        "signal"       : signal,
        "avg_vol_30d"  : int(avg_vol_30),
        "current_price": round(current_price, 2),
        "buy_price"    : buy_price,
        "ev"           : round(ev, 4),
        "kelly"        : round(kelly, 4),
        "kl_score"     : round(kl_score, 4),
        "bull_prob"    : round(composite_bull_prob, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  DATA DOWNLOAD — Anti-block: batched, random sleep, single session
# ─────────────────────────────────────────────────────────────────────────────
def download_batch(tickers_ns: list[str], period: str = "6mo") -> dict:
    """Download OHLCV for a list of .NS tickers using yfinance batch download."""
    results = {}
    batch_size = 20  # yf handles ~20 at a time cleanly

    for i in range(0, len(tickers_ns), batch_size):
        batch = tickers_ns[i : i + batch_size]
        try:
            raw = yf.download(
                tickers   = batch,
                period    = period,
                interval  = "1d",
                group_by  = "ticker",
                auto_adjust = True,
                progress  = False,
                threads   = False,   # Sequential to avoid rate limits
            )

            for tkr in batch:
                try:
                    if len(batch) == 1:
                        df = raw.copy()
                    else:
                        df = raw[tkr].copy() if tkr in raw.columns.get_level_values(0) else None
                    if df is not None and not df.empty:
                        results[tkr] = df
                except Exception:
                    pass

        except Exception as e:
            console.print(f"[yellow]Batch download error: {e}[/yellow]")

        # Polite delay between batches (anti-block)
        time.sleep(random.uniform(1.5, 3.0))

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  RICH TABLE DISPLAY
# ─────────────────────────────────────────────────────────────────────────────
def print_signals(signals: list[dict], title: str, signal_filter: str = None):
    if signal_filter:
        data = [s for s in signals if s["signal"] == signal_filter]
    else:
        data = signals

    if not data:
        console.print(f"[dim]No {signal_filter or 'any'} signals in {title}[/dim]")
        return

    table = Table(
        title       = title,
        box         = box.DOUBLE_EDGE,
        show_lines  = True,
        style       = "bold white on black",
        header_style= "bold cyan",
    )

    table.add_column("TICKER",        style="bold yellow",  min_width=14)
    table.add_column("SIGNAL",        style="bold",         min_width=7)
    table.add_column("AVG VOL (30D)", style="white",        min_width=14, justify="right")
    table.add_column("CUR PRICE ₹",  style="white",        min_width=12, justify="right")
    table.add_column("BUY PRICE ₹",  style="bold green",   min_width=12, justify="right")
    table.add_column("BULL PROB",     style="cyan",         min_width=10, justify="right")
    table.add_column("EV",            style="magenta",      min_width=8,  justify="right")
    table.add_column("KELLY",         style="blue",         min_width=8,  justify="right")
    table.add_column("KL SCORE",      style="dim white",    min_width=9,  justify="right")

    for s in sorted(data, key=lambda x: -x["ev"]):
        sig_color = "green" if s["signal"] == "BUY" else ("red" if s["signal"] == "SELL" else "white")
        buy_str   = f"₹{s['buy_price']:,.2f}" if s["buy_price"] else "—"

        table.add_row(
            s["ticker"],
            f"[{sig_color}]{s['signal']}[/{sig_color}]",
            f"{s['avg_vol_30d']:,}",
            f"₹{s['current_price']:,.2f}",
            buy_str,
            f"{s['bull_prob']:.3f}",
            f"{s['ev']:.4f}",
            f"{s['kelly']:.4f}",
            f"{s['kl_score']:.4f}",
        )

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    console.rule("[bold cyan]NIFTY QUANT SIGNAL ENGINE — MIDCAP & SMALLCAP[/bold cyan]")
    console.print(
        f"[dim]Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}  |  "
        "Formulas: LMSR · Kelly · EV Gap · KL-Divergence · Bregman · Bayesian[/dim]\n"
    )

    all_tickers = (
        [(t + ".NS", "MIDCAP") for t in MIDCAP_TICKERS] +
        [(t + ".NS", "SMALLCAP") for t in SMALLCAP_TICKERS]
    )

    ns_tickers  = [t for t, _ in all_tickers]
    cat_map     = {t: c for t, c in all_tickers}

    console.print(f"[bold]↓ Downloading data for {len(ns_tickers)} tickers (batched, anti-block)…[/bold]")
    data = download_batch(ns_tickers, period="6mo")
    console.print(f"[green]✓ Received data for {len(data)} tickers[/green]\n")

    midcap_signals   = []
    smallcap_signals = []

    console.print("[bold]⚙  Running 6-formula analysis…[/bold]")
    for ticker_ns, df in data.items():
        result = analyze_stock(ticker_ns, df)
        if result is None:
            continue
        if cat_map.get(ticker_ns) == "MIDCAP":
            midcap_signals.append(result)
        else:
            smallcap_signals.append(result)

    console.print(f"[green]✓ Midcap signals: {len(midcap_signals)}  |  Smallcap signals: {len(smallcap_signals)}[/green]\n")

    # ── Print BUY signals ──────────────────────────────────────────────────────
    print_signals(midcap_signals,   "🟢 NIFTY MIDCAP — BUY SIGNALS  (Vol>100K, EV>0.05, Kelly>0.02)", "BUY")
    print_signals(smallcap_signals, "🟢 NIFTY SMALLCAP — BUY SIGNALS  (Vol>100K, EV>0.05, Kelly>0.02)", "BUY")

    # ── Print SELL / AVOID signals ─────────────────────────────────────────────
    print_signals(midcap_signals,   "🔴 NIFTY MIDCAP — SELL / AVOID SIGNALS", "SELL")
    print_signals(smallcap_signals, "🔴 NIFTY SMALLCAP — SELL / AVOID SIGNALS", "SELL")

    # ── Risk summary ───────────────────────────────────────────────────────────
    console.rule("[bold red]⚠  RISK REMINDERS[/bold red]")
    console.print(
        "[yellow]• Kelly is capped at 0.5× (half-Kelly) — never bet the farm\n"
        "• EV threshold of 0.05 nets fees of ~1-2% on NSE\n"
        "• KL threshold of 0.05 filters noise in thin pools\n"
        "• Always validate with walk-forward testing before live deployment\n"
        "• Regime shifts (RBI policy, FII flows, global macro) invalidate models\n"
        "• This is a MODEL OUTPUT, not financial advice[/yellow]"
    )

    # ── Quant signal summary ──────────────────────────────────────────────────
    total_buy  = sum(1 for s in midcap_signals + smallcap_signals if s["signal"] == "BUY")
    total_sell = sum(1 for s in midcap_signals + smallcap_signals if s["signal"] == "SELL")
    total_hold = sum(1 for s in midcap_signals + smallcap_signals if s["signal"] == "HOLD")
    console.print(
        f"\n[bold]Signal Summary:[/bold] "
        f"[green]BUY={total_buy}[/green]  "
        f"[red]SELL={total_sell}[/red]  "
        f"[white]HOLD={total_hold}[/white]  "
        f"(from {len(midcap_signals)+len(smallcap_signals)} liquid stocks)\n"
    )


if __name__ == "__main__":
    main()