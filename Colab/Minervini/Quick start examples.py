"""
QUICK START GUIDE - Mark Minervini SEPA Scanner
================================================

🚀 Get started in 5 minutes!
"""

# =============================================================================
# INSTALLATION
# =============================================================================

"""
Step 1: Install required libraries
-----------------------------------
Run this in your terminal:

    pip install yfinance pandas numpy matplotlib seaborn --break-system-packages

Or use requirements.txt:

    pip install -r requirements.txt --break-system-packages
"""

# =============================================================================
# EXAMPLE 1: Analyze a Single Stock
# =============================================================================

from minervini_sepa_nse_scanner import MinerviniSEPA
import matplotlib.pyplot as plt

# Analyze Reliance Industries
print("Analyzing RELIANCE.NS...")
analyzer = MinerviniSEPA('RELIANCE.NS', period='1y')
fig = analyzer.run_analysis()

if fig:
    plt.savefig('reliance_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Chart saved as 'reliance_analysis.png'")
    plt.show()

# =============================================================================
# EXAMPLE 2: Quick Multi-Stock Scan
# =============================================================================

from minervini_sepa_nse_scanner import scan_nse_stocks

# Top 5 NSE stocks to scan
stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS']

print("\nScanning stocks...")
results = scan_nse_stocks(stocks)

# Display top picks
print("\n" + "="*80)
print("TOP PICKS - RANKED BY SEPA SCORE")
print("="*80)
print(results.head())

# =============================================================================
# EXAMPLE 3: Filter for BUY Signals
# =============================================================================

# Get only BUY and STRONG BUY signals
buy_signals = results[results['Signal'].isin(['BUY', 'STRONG BUY'])]

print("\n" + "="*80)
print("STOCKS WITH BUY SIGNALS")
print("="*80)
print(buy_signals[['Ticker', 'Signal', 'SEPA Score', 'Current Price', 'Stop Loss']])

# =============================================================================
# EXAMPLE 4: Your Custom Watchlist
# =============================================================================

# Create your own watchlist
my_watchlist = [
    'TATAMOTORS.NS',    # Tata Motors
    'WIPRO.NS',         # Wipro
    'SBIN.NS',          # State Bank of India
    'MARUTI.NS',        # Maruti Suzuki
    'ASIANPAINT.NS',    # Asian Paints
    'BAJFINANCE.NS',    # Bajaj Finance
    'TITAN.NS',         # Titan Company
    'SUNPHARMA.NS',     # Sun Pharma
    'ONGC.NS',          # ONGC
    'NTPC.NS'           # NTPC
]

# Scan your watchlist
print("\nScanning custom watchlist...")
my_results = scan_nse_stocks(my_watchlist)

# Save to CSV
my_results.to_csv('my_watchlist_results.csv', index=False)
print("✓ Results saved to 'my_watchlist_results.csv'")

# =============================================================================
# EXAMPLE 5: Detailed Analysis of Top Stock
# =============================================================================

if not results.empty:
    # Get the top-ranked stock
    top_stock_ticker = results.iloc[0]['Ticker']
    top_analyzer = results.iloc[0]['Analyzer']
    
    print(f"\n{'='*80}")
    print(f"DETAILED ANALYSIS: {top_stock_ticker}")
    print(f"{'='*80}\n")
    
    # Get all metrics
    current_price = top_analyzer.data['Close'].iloc[-1]
    stop_loss, atr = top_analyzer.calculate_vtr_stop_loss()
    targets = top_analyzer.calculate_targets()
    
    print(f"Current Price: ₹{current_price:.2f}")
    print(f"VTR Stop Loss: ₹{stop_loss:.2f} ({((current_price-stop_loss)/current_price*100):.1f}% risk)")
    print(f"10% Target:    ₹{targets['10% Target']:.2f} (R:R = {targets['R:R for 10%']:.2f}:1)")
    print(f"15% Target:    ₹{targets['15% Target']:.2f} (R:R = {targets['R:R for 15%']:.2f}:1)")
    print(f"\nSEPA Score: {results.iloc[0]['SEPA Score']:.1f}/100")
    print(f"Signal: {results.iloc[0]['Signal']}")
    print(f"Confidence: {results.iloc[0]['Probability']:.1f}%")
    print(f"RS Rating: {results.iloc[0]['RS Rating']:.1f}/100")
    
    # Generate chart
    fig = top_analyzer.create_visualization()
    plt.savefig(f'top_pick_{top_stock_ticker.replace(".NS", "")}.png', 
                dpi=300, bbox_inches='tight')
    print(f"\n✓ Detailed chart saved")
    plt.show()

# =============================================================================
# EXAMPLE 6: Filter by Criteria
# =============================================================================

print("\n" + "="*80)
print("ADVANCED FILTERING")
print("="*80 + "\n")

# Filter: SEPA Score > 70 AND RS Rating > 70
elite_stocks = results[
    (results['SEPA Score'] > 70) & 
    (results['RS Rating'] > 70)
]

print("Elite Stocks (Score > 70, RS > 70):")
print(elite_stocks[['Ticker', 'Signal', 'SEPA Score', 'RS Rating']])

# Filter: Good risk/reward (Stop < 8% away)
results['Stop %'] = ((results['Current Price'] - results['Stop Loss']) / 
                     results['Current Price'] * 100)

good_risk_reward = results[results['Stop %'] < 8]
print(f"\nStocks with tight stops (<8% risk):")
print(good_risk_reward[['Ticker', 'Signal', 'Current Price', 'Stop Loss', 'Stop %']])

# =============================================================================
# EXAMPLE 7: Paper Trading Setup
# =============================================================================

print("\n" + "="*80)
print("PAPER TRADING SETUP")
print("="*80 + "\n")

# For the top stock, calculate position size
# Risk 1% of capital per trade
capital = 100000  # ₹1,00,000 capital
risk_per_trade = 0.01  # 1% risk

if not results.empty:
    top_stock = results.iloc[0]
    
    entry_price = top_stock['Current Price']
    stop_loss = top_stock['Stop Loss']
    risk_per_share = entry_price - stop_loss
    
    # Calculate position size
    position_size = (capital * risk_per_trade) / risk_per_share
    num_shares = int(position_size / entry_price)
    position_value = num_shares * entry_price
    
    print(f"Stock: {top_stock['Ticker']}")
    print(f"Entry Price: ₹{entry_price:.2f}")
    print(f"Stop Loss: ₹{stop_loss:.2f}")
    print(f"Risk per share: ₹{risk_per_share:.2f}")
    print(f"\nCapital: ₹{capital:,.0f}")
    print(f"Risk per trade: {risk_per_trade*100}% = ₹{capital*risk_per_trade:,.0f}")
    print(f"\nShares to buy: {num_shares}")
    print(f"Position value: ₹{position_value:,.2f}")
    print(f"Actual risk: ₹{num_shares * risk_per_share:.2f}")
    print(f"\nTargets:")
    print(f"  10% Target: ₹{top_stock['10% Target']:.2f} (Profit: ₹{num_shares * (top_stock['10% Target'] - entry_price):.2f})")
    print(f"  15% Target: ₹{top_stock['15% Target']:.2f} (Profit: ₹{num_shares * (top_stock['15% Target'] - entry_price):.2f})")

# =============================================================================
# TIPS & BEST PRACTICES
# =============================================================================

print("\n" + "="*80)
print("💡 TRADING TIPS")
print("="*80 + "\n")

tips = """
1. ✓ Never trade a signal blindly - always verify manually
2. ✓ Wait for a pullback to support before entering
3. ✓ Use the VTR stop loss religiously
4. ✓ Take partial profits at first target
5. ✓ Trail your stop to breakeven after 10% gain
6. ✓ Risk only 1-2% of capital per trade
7. ✓ Scan multiple times per week (Monday, Wednesday, Friday)
8. ✓ Keep a trading journal of all entries and exits
9. ✓ Review what works and what doesn't
10. ✓ Paper trade first until consistently profitable

⚠️  RED FLAGS - Avoid these:
- Low volume (< 50% of average)
- Earnings announcement within 2 days
- Negative news or catalyst
- Market in downtrend
- Too many failed setups recently
"""

print(tips)

print("\n" + "="*80)
print("✅ QUICK START COMPLETE!")
print("="*80)
print("\nYou're ready to start scanning! Happy trading! 📈\n")