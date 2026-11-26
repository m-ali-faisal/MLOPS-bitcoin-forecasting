import os
import time
import logging
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
import numpy as np
import pandas as pd

# Configure Logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables to hold model state and metrics
MODEL_VERSION = "v1.0.0"
MODEL_LOADED_AT = datetime.now().isoformat()
MODEL_METRICS = {"mae": 0.0, "rmse": 0.0, "mape": 0.0}


class MockBitcoinPredictor:
    """
    Mock predictor class. In Part C, this will be replaced by
    the actual NeuralProphet / SARIMAX model loading logic.
    """

    def __init__(self):
        self.is_loaded = True
        logger.info("Mock Bitcoin Predictor initialized.")

    def predict(self, days=7):
        """Generates dummy predictions for the next N days."""
        last_price = 45000.0  # Dummy base price
        predictions = []
        current_date = datetime.now()

        for i in range(1, days + 1):
            # Add some random walk noise to simulate crypto volatility
            noise = np.random.normal(0, 500)
            last_price = max(10000, last_price + noise)  # Floor at 10k
            pred_date = current_date + timedelta(days=i)
            predictions.append(
                {
                    "date": pred_date.strftime("%Y-%m-%d"),
                    "predicted_close": round(last_price, 2),
                }
            )
        return predictions


# Initialize the mock model
predictor = MockBitcoinPredictor()


@app.route("/health", methods=["GET"])
def health_check():

    return (
        jsonify(
            {
                "status": "ok",
                "uptime": time.time(),
                "model_version": MODEL_VERSION,
                "model_loaded_at": MODEL_LOADED_AT,
            }
        ),
        200,
    )


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # A2: Input Validation
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({"error": "Request payload must be valid JSON"}), 400

        forecast_days = data.get("forecast_days", 7)

        if (
            not isinstance(forecast_days, int)
            or forecast_days <= 0
            or forecast_days > 30
        ):
            return (
                jsonify({"error": "forecast_days must be an integer between 1 and 30"}),
                400,
            )

        # Generate predictions
        predictions = predictor.predict(days=forecast_days)

        return (
            jsonify(
                {
                    "status": "success",
                    "model_version": MODEL_VERSION,
                    "forecast_days": forecast_days,
                    "predictions": predictions,
                }
            ),
            200,
        )

    except Exception as e:
        # A2: Graceful Error Handling
        logger.error(f"Prediction failed: {str(e)}")
        return (
            jsonify(
                {"error": "Internal server error during prediction", "details": str(e)}
            ),
            500,
        )


@app.route("/metrics", methods=["GET"])
def get_metrics():

    return (
        jsonify(
            {
                "model_version": MODEL_VERSION,
                "last_evaluated": MODEL_LOADED_AT,
                "metrics": MODEL_METRICS,
            }
        ),
        200,
    )


@app.route("/reload-model", methods=["POST"])
def reload_model():

    global MODEL_VERSION, MODEL_LOADED_AT
    # In Part C, we will add logic here to load the new .np or .pkl file
    MODEL_VERSION = f"v{datetime.now().strftime('%Y%m%d%H%M%S')}"
    MODEL_LOADED_AT = datetime.now().isoformat()
    logger.info(f"Model reloaded. New version: {MODEL_VERSION}")

    return (
        jsonify({"status": "success", "message": f"Model reloaded to {MODEL_VERSION}"}),
        200,
    )


if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000, debug=True)
