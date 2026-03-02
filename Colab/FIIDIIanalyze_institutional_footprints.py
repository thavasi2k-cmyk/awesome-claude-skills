import pandas as pd

def analyze_institutional_footprints(file_path):
    # Load the 10-day master file
    df = pd.read_csv(file_path)
    
    # Clean column names and data
    df.columns = [c.strip() for c in df.columns]
    df['Quantity'] = pd.to_numeric(df['Quantity'].astype(str).str.replace(',', ''), errors='coerce')
    df['Price'] = pd.to_numeric(df['Price'].astype(str).str.replace(',', ''), errors='coerce')

    # 1. Identify "Repeat Buyers" (Institutions buying a stock across multiple days)
    # This filters out one-off noise and finds actual accumulation.
    accumulation = df[df['Type'].str.upper() == 'BUY'].groupby(['Symbol', 'Client Name']).agg({
        'Report_Date': 'count',
        'Quantity': 'sum',
        'Price': 'mean'
    }).reset_index()

    # Filter for clients who appeared in the bulk deals for the SAME stock at least twice in 10 days
    conviction_buys = accumulation[accumulation['Report_Date'] >= 2].sort_values(by='Quantity', ascending=False)

    print("\n" + "🚀 STOCKS WITH HIGH INSTITUTIONAL CONVICTION (REPEATED BUYING)")
    print("-" * 80)
    print(conviction_buys.head(10).to_string(index=False))

    # 2. Top "Net Value" Inflow Stocks
    df['Total_Value'] = df['Quantity'] * df['Price']
    inflow = df.groupby('Symbol').apply(lambda x: 
        x[x['Type'] == 'BUY']['Total_Value'].sum() - x[x['Type'] == 'SELL']['Total_Value'].sum()
    ).sort_values(ascending=False)

    print("\n" + "💰 TOP 5 NET INFLOW STOCKS (Last 10 Trading Days)")
    print("-" * 80)
    for stock, val in inflow.head(5).items():
        print(f"{stock: <15} | Net Inflow: ₹{val/10000000:.2f} Crores")

if __name__ == "__main__":
    try:
        analyze_institutional_footprints("master_bulk_deals_10days.csv")
    except FileNotFoundError:
        print("❌ CSV not found. Please wait for the downloader script to finish first.")