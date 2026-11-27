import os
import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_and_engineer_data():
   
    logger.info("Starting ETL: Fetching BTC-USD data...")
    
    # Download last 2 years of daily data
    btc = yf.download("BTC-USD", start="2022-01-01", end=pd.Timestamp.now().strftime("%Y-%m-%d"))
    
    if btc.empty:
        raise ValueError("Failed to fetch data from yfinance.")

    # Flatten multi-index columns if yfinance returns them
    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = btc.columns.get_level_values(0)

    # Feature Engineering
    btc['MA_7'] = btc['Close'].rolling(window=7).mean()
    btc['MA_30'] = btc['Close'].rolling(window=30).mean()
    btc['Volatility'] = btc['Close'].rolling(window=7).std()
    
    # Drop NaN values created by rolling windows
    btc.dropna(inplace=True)

    # Ensure directories exist
    os.makedirs("data", exist_ok=True)
    
    # Save raw and engineered data
    btc.to_csv("data/btc_features.csv")
    logger.info(f"ETL Complete. Saved {len(btc)} rows to data/btc_features.csv")
    return "data/btc_features.csv"

if __name__ == "__main__":
    fetch_and_engineer_data()