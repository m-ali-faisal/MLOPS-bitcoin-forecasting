import os
import json
import pickle
import logging
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def train_and_evaluate():
   
    logger.info("Loading data for training...")
    df = pd.read_csv("data/btc_features.csv", index_col=0, parse_dates=True)
    
    # We only need the 'Close' price for SARIMAX univariate forecasting
    series = df['Close']

    # Train/Test split (last 7 days for testing)
    train_data = series.iloc[:-7]
    test_data = series.iloc[-7:]

    logger.info("Training SARIMAX model (This may take a minute)...")
    # Using fixed parameters to ensure fast training in Airflow
    # order=(1,1,1) and seasonal_order=(1,1,1,7) captures weekly crypto cycles
    model = SARIMAX(
        train_data, 
        order=(1, 1, 1), 
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, 
        enforce_invertibility=False
    )
    
    results = model.fit(disp=False)

    # Forecast the next 7 days
    forecast = results.get_forecast(steps=7)
    predicted_mean = forecast.predicted_mean
    
    # Evaluate
    mae = mean_absolute_error(test_data, predicted_mean)
    rmse = np.sqrt(mean_squared_error(test_data, predicted_mean))
    # MAPE calculation (avoiding division by zero)
    mape = np.mean(np.abs((test_data - predicted_mean) / test_data)) * 100

    logger.info(f"Model Evaluation -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")

    # Save artifacts
    os.makedirs("models", exist_ok=True)
    
    with open("models/sarimax_model.pkl", "wb") as f:
        pickle.dump(results, f)
        
    metrics = {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f)
        
    logger.info("Model and metrics saved to /models directory.")
    return metrics

if __name__ == "__main__":
    train_and_evaluate()