import os
import time
import json
import pickle
import logging
from datetime import datetime
from flask import Flask, request, jsonify
import pandas as pd

# Configure Logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables to hold model state
MODEL_VERSION = "v0.0.0-uninitialized"
MODEL_LOADED_AT = None
MODEL_METRICS = {"mae": 0.0, "rmse": 0.0, "mape": 0.0}
SARIMAX_RESULTS = None


def load_model():
    """Loads the SARIMAX model and metrics from the shared volume."""
    global SARIMAX_RESULTS, MODEL_METRICS, MODEL_VERSION, MODEL_LOADED_AT

    model_path = "/app/models/sarimax_model.pkl"
    metrics_path = "/app/models/metrics.json"

    # Fallback for local testing if files don't exist yet
    if not os.path.exists(model_path):
        model_path = "models/sarimax_model.pkl"
        metrics_path = "models/metrics.json"

    try:
        # 1. Load the trained SARIMAX model
        with open(model_path, "rb") as f:
            SARIMAX_RESULTS = pickle.load(f)

        # 2. Load the evaluation metrics
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                MODEL_METRICS = json.load(f)

        MODEL_VERSION = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        MODEL_LOADED_AT = datetime.now().isoformat()
        logger.info(f"✅ Successfully loaded SARIMAX model. Version: {MODEL_VERSION}")

    except FileNotFoundError:
        logger.warning(
            "⚠️ Model files not found. API will return mock data until Airflow trains the first model."
        )
        SARIMAX_RESULTS = None
    except Exception as e:
        logger.error(f"❌ Failed to load model: {str(e)}")
        SARIMAX_RESULTS = None


# Initialize model on startup
load_model()

# ==========================================
# API ENDPOINTS
# ==========================================


@app.route("/health", methods=["GET"])
def health_check():
    """A1: GET /health - Returns status, uptime, and model version."""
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
    """A1 & A2: POST /predict - Generates real SARIMAX forecasts."""
    try:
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

        # Check if real model is loaded
        if SARIMAX_RESULTS is None:
            return (
                jsonify(
                    {
                        "status": "warning",
                        "message": "Model not yet trained. Returning mock data.",
                        "forecast_days": forecast_days,
                        "predictions": [{"date": "Mock", "predicted_close": 45000.0}]
                        * forecast_days,
                    }
                ),
                200,
            )

        # Generate REAL SARIMAX forecast
        forecast = SARIMAX_RESULTS.get_forecast(steps=forecast_days)
        predicted_mean = forecast.predicted_mean
        predicted_index = predicted_mean.index

        # Format as JSON-friendly list of dicts
        predictions = [
            {
                "date": str(idx.date()),  # Convert Timestamp to string
                "predicted_close": round(float(val), 2),
            }
            for idx, val in zip(predicted_index, predicted_mean)
        ]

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
        logger.error(f"Prediction failed: {str(e)}")
        return (
            jsonify(
                {"error": "Internal server error during prediction", "details": str(e)}
            ),
            500,
        )


@app.route("/metrics", methods=["GET"])
def get_metrics():
    """A1: GET /metrics - Exposes real model performance metrics."""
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

    logger.info("Received reload trigger from Airflow. Reloading model...")
    load_model()

    return (
        jsonify({"status": "success", "message": f"Model reloaded to {MODEL_VERSION}"}),
        200,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
