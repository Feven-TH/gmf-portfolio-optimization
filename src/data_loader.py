import yfinance as yf
import pandas as pd

def download_data(tickers, start_date, end_date):
    """Fetches historical data and handles Multi-Index formatting."""
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)
    
    if isinstance(data.columns, pd.MultiIndex):
        data = data['Adj Close']
    else:
        data = data[['Adj Close']]
        
    return data

def clean_data(df):
    """Handles missing values using forward fill."""
    return df.ffill().bfill()