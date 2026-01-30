import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import download_data, clean_data

TICKERS = ['TSLA', 'BND', 'SPY']
START = '2015-01-01'
END = '2026-01-15'

if __name__ == "__main__":
    print(f"Fetching data for {TICKERS}...")
    raw_data = download_data(TICKERS, START, END)
    
    print("Cleaning data...")
    cleaned_data = clean_data(raw_data)
    
    output_path = 'data/processed/historical_data.csv'
    cleaned_data.to_csv(output_path)
    print(f"Success! Data saved to {output_path}")