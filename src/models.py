import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, LSTM, Dropout
from sklearn.metrics import mean_absolute_error, mean_squared_error

def train_arima(series, order=(5,1,0)):
    """Trains an ARIMA model with specified order."""
    model = ARIMA(series, order=order)
    return model.fit()

def prepare_lstm_data(data, window_size=60):
    """Scales data and creates sequences for LSTM."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i, 0])
        y.append(scaled_data[i, 0])
        
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    return X, y, scaler


def build_lstm_model(input_shape):
    """Defines the LSTM architecture."""
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=25),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def calculate_metrics(y_true, y_pred):
    """Calculates MAE, RMSE, and MAPE."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

if __name__ == "__main__":
    import os
    data_path = os.path.join('data', 'processed', 'historical_data.csv')
    if not os.path.exists(data_path):
        print("Data file not found. Please run scripts/run_preprocessing.py first.")
    else:
        df = pd.read_csv(data_path, index_col='Date', parse_dates=True)
        tsla = df['TSLA']
        

        train_size = int(len(tsla) * 0.8)
        train_data = tsla[:train_size]
        test_data = tsla[train_size:]
        
        print(f"Training ARIMA on {len(train_data)} samples...")
        # We use a simple (5,1,0) order to start
        arima_model = train_arima(train_data, order=(5,1,0))
        print("ARIMA Training Complete!")
        
        print("\nPreparing LSTM Data...")
        X, y, scaler = prepare_lstm_data(train_data)
        
        print(f"X shape: {X.shape} (Sequences, Time Steps, Features)")
