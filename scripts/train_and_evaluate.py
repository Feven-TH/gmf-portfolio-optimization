import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.models import train_arima, prepare_lstm_data, build_lstm_model, calculate_metrics

# 1. Setup
df = pd.read_csv('data/processed/historical_data.csv', index_col='Date', parse_dates=True)
tsla = df['TSLA']
train_size = int(len(tsla) * 0.8)
train, test = tsla[:train_size], tsla[train_size:]

# --- ARIMA EVALUATION ---
print("Running ARIMA Evaluation...")
arima_model = train_arima(train)
arima_forecast = arima_model.forecast(steps=len(test))
a_mae, a_rmse, a_mape = calculate_metrics(test, arima_forecast)

# --- LSTM EVALUATION ---
print("\nRunning LSTM Training...")
X_train, y_train, scaler = prepare_lstm_data(train)
# Prepare test data using the same scaler
full_data = tsla.values.reshape(-1, 1)
scaled_full = scaler.transform(full_data)
X_test = []
for i in range(len(train), len(scaled_full)):
    X_test.append(scaled_full[i-60:i, 0])
X_test = np.array(X_test).reshape(-1, 60, 1)

lstm_model = build_lstm_model((X_train.shape[1], 1))
lstm_model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0) # Epochs kept low for speed

lstm_pred_scaled = lstm_model.predict(X_test)
lstm_forecast = scaler.inverse_transform(lstm_pred_scaled).flatten()
l_mae, l_rmse, l_mape = calculate_metrics(test, lstm_forecast)

results = pd.DataFrame({
    'Metric': ['MAE', 'RMSE', 'MAPE (%)'],
    'ARIMA': [a_mae, a_rmse, a_mape],
    'LSTM': [l_mae, l_rmse, l_mape]
})
print("\nModel Comparison Table:")
print(results)