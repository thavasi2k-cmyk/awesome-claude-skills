"""
QUICK START GUIDE - 5-Star Trading System
==========================================

This file shows various ways to use the trading system.
"""

from five_star_trading_system import FiveStarTradingSystem

# ========== EXAMPLE 1: Basic Scan of Popular Stocks ==========
def example_basic_scan():
    """Scan a list of popular NSE stocks"""
    print("\n" + "="*80)
    print("EXAMPLE 1: Basic Scan")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    
    # Popular stocks to scan
    stocks = ['RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK']
    
    # Run scan
    results = scanner.scan_stocks(stocks)
    
    # Display and save results
    df = scanner.display_results(results)
    df.to_csv('basic_scan_results.csv', index=False)
    print("\n✅ Results saved to 'basic_scan_results.csv'")


# ========== EXAMPLE 2: Scan Stocks from Images ==========
def example_image_stocks():
    """Scan the specific stocks shown in your images"""
    print("\n" + "="*80)
    print("EXAMPLE 2: Stocks from Your Images")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    
    # Stocks from your uploaded images
    image_stocks = ['HEG', 'NBCC', 'KIRIINDUS', 'VSTIND']
    
    results = scanner.scan_stocks(image_stocks)
    df = scanner.display_results(results)
    df.to_csv('image_stocks_analysis.csv', index=False)
    print("\n✅ Results saved to 'image_stocks_analysis.csv'")


# ========== EXAMPLE 3: Detailed Single Stock Analysis ==========
def example_single_stock():
    """Get detailed analysis of a single stock"""
    print("\n" + "="*80)
    print("EXAMPLE 3: Detailed Single Stock Analysis")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    scanner.fetch_nifty_data()
    
    # Analyze single stock
    stock = 'WHEELS'
    result = scanner.analyze_stock(stock)
    
    if result:
        print(f"\n{'='*60}")
        print(f"DETAILED ANALYSIS: {stock}")
        print(f"{'='*60}")
        print(f"Rating: {result['Rating']}")
        print(f"Score: {result['Score']}/5")
        print(f"Probability: {result['Probability']}")
        print(f"Current Price: ₹{result['Current Price']}")
        print(f"Buy Price: ₹{result['Buy Price']}")
        print(f"Stop Loss: ₹{result['Stop Loss']}")
        print(f"Risk: {result['Risk %']}%")
        print(f"\n{'Star Ratings':-^60}")
        print(f"Star 1 - Trend Alignment: {result['Star1_Trend']}")
        print(f"  Details: {result['Details']['Trend']}")
        print(f"Star 2 - Fundamentals: {result['Star2_Fundamentals']}")
        print(f"  Details: {result['Details']['Fundamentals']}")
        print(f"Star 3 - Structure: {result['Star3_Structure']}")
        print(f"  Details: {result['Details']['Structure']}")
        print(f"Star 4 - Relative Strength: {result['Star4_RS']}")
        print(f"  Details: {result['Details']['RS']}")
        print(f"Star 5 - Volume: {result['Star5_Volume']}")
        print(f"  Details: {result['Details']['Volume']}")
        print(f"Star 6 - Market Direction: {result['Star6_Market']}")
        print(f"  Details: {result['Details']['Market']}")
        print(f"Star 7 - Liquidity: {result['Star7_Liquidity']}")
        print(f"  Details: {result['Details']['Liquidity']}")
        print(f"{'='*60}\n")


# ========== EXAMPLE 4: Filter for Strong Buys Only ==========
def example_strong_buys():
    """Scan and filter for only STRONG BUY opportunities"""
    print("\n" + "="*80)
    print("EXAMPLE 4: Find Strong Buy Opportunities")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    
    # Larger universe of stocks
    stocks = [
        'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK',
        'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
        'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'TITAN',
        'SUNPHARMA', 'ULTRACEMCO', 'BAJFINANCE'
    ]
    
    results = scanner.scan_stocks(stocks)
    df = scanner.display_results(results)
    
    # Filter for strong buys
    strong_buys = df[df['Rating'] == 'STRONG BUY']
    
    if not strong_buys.empty:
        print(f"\n🌟 Found {len(strong_buys)} STRONG BUY opportunities!")
        strong_buys.to_csv('strong_buy_picks.csv', index=False)
        print("✅ Strong buys saved to 'strong_buy_picks.csv'")
    else:
        print("\n❌ No STRONG BUY setups found. Market conditions may not be favorable.")


# ========== EXAMPLE 5: Custom Stock List from File ==========
def example_custom_list():
    """Load and scan stocks from a text file"""
    print("\n" + "="*80)
    print("EXAMPLE 5: Scan Stocks from File")
    print("="*80)
    
    # First, create a sample watchlist file
    watchlist = """RELIANCE
TCS
INFY
HDFCBANK
ICICIBANK
TITAN
ASIANPAINT"""
    
    with open('my_watchlist.txt', 'w') as f:
        f.write(watchlist)
    
    # Read and scan
    with open('my_watchlist.txt', 'r') as f:
        stocks = [line.strip() for line in f.readlines() if line.strip()]
    
    print(f"Loaded {len(stocks)} stocks from watchlist")
    
    scanner = FiveStarTradingSystem()
    results = scanner.scan_stocks(stocks)
    df = scanner.display_results(results)
    df.to_csv('watchlist_analysis.csv', index=False)


# ========== EXAMPLE 6: Sector-Specific Scan ==========
def example_sector_scan():
    """Scan stocks from a specific sector"""
    print("\n" + "="*80)
    print("EXAMPLE 6: IT Sector Scan")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    
    # IT sector stocks
    it_stocks = [
        'TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM',
        'LTI', 'LTTS', 'COFORGE', 'PERSISTENT', 'MPHASIS'
    ]
    
    print(f"Scanning {len(it_stocks)} IT sector stocks...")
    results = scanner.scan_stocks(it_stocks)
    df = scanner.display_results(results)
    df.to_csv('it_sector_analysis.csv', index=False)


# ========== EXAMPLE 7: Custom Liquidity Filter ==========
def example_custom_liquidity():
    """Set custom liquidity requirements"""
    print("\n" + "="*80)
    print("EXAMPLE 7: High Liquidity Stocks Only")
    print("="*80)
    
    scanner = FiveStarTradingSystem()
    
    # Set higher liquidity requirement (5M shares daily)
    scanner.min_liquidity = 1000000
    
    stocks = [
        'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK',
        'ITC', 'SBIN', 'BHARTIARTL'
    ]
    
    print("Scanning for highly liquid stocks (1M+ daily volume)...")
    results = scanner.scan_stocks(stocks)
    df = scanner.display_results(results)


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    print("\n" + "="*80)
    print("5-STAR TRADING SYSTEM - USAGE EXAMPLES")
    print("="*80)
   
    example_basic_scan()
    example_single_stock()
    example_strong_buys()
    example_custom_list()
    example_custom_liquidity()

    
    print("\n" + "="*80)
    print("✅ Example completed!")
    print("="*80)