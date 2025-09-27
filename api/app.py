# api/app.py
import os, json
from flask import Flask, request, jsonify
import numpy as np

# Import tensorflow lazily to avoid import-time crashes when running tests without TF available
try:
    import tensorflow as tf
except Exception:
    tf = None

from data import preprocess, data_loader
from model import predict as predict_util
from joblib import load

app = Flask(__name__)

# Load model and scaler paths from env
MODEL_PATH = os.getenv("MODEL_PATH", "model_latest.h5")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")

# Try to load model and scaler but fail gracefully if not present (useful for local dev/tests)
model = None
scaler = None
if tf is not None:
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"Loaded model from {MODEL_PATH}")
        else:
            print(f"Model file {MODEL_PATH} not found; API will still start but predict calls will fail until a model is available")
    except Exception as e:
        print(f"Warning: failed to load model from {MODEL_PATH}: {e}")

if os.path.exists(SCALER_PATH):
    try:
        scaler = load(SCALER_PATH)
        print(f"Loaded scaler from {SCALER_PATH}")
    except Exception as e:
        print(f"Warning: failed to load scaler from {SCALER_PATH}: {e}")


@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint to predict next 15-min price movement (Up/Down) and confidence.

    Expects JSON: { "ohlcv": [[O,H,L,C,V], ...] } where sequence length matches training window.
    """
    if model is None:
        return jsonify({"error": "Model not loaded on server"}), 500

    data = request.get_json(force=True)
    ohlcv_seq = data.get("ohlcv", None)
    if ohlcv_seq is None:
        return jsonify({"error": "No input data provided"}), 400

    X_input = np.array(ohlcv_seq, dtype=float)
    if X_input.ndim != 2:
        return jsonify({"error": "Input 'ohlcv' must be a 2D list/array of shape [sequence_length, features]"}), 400

    # Optionally scale features if scaler is available
    if scaler is not None:
        try:
            # scaler expects 2D array [n_samples * seq_len, n_features] or similar; apply per-row
            X_scaled = scaler.transform(X_input)
        except Exception:
            # If scaler expects flattened input, try to reshape
            X_scaled = X_input
    else:
        X_scaled = X_input

    X_scaled = X_scaled.reshape(1, X_scaled.shape[0], X_scaled.shape[1])
    pred_class, confidence = predict_util.predict_with_confidence(model, X_scaled, n_samples=50)[0]
    result = {"prediction": pred_class, "confidence": confidence}
    return jsonify(result)


@app.route('/predict/symbol', methods=['POST'])
def predict_symbol():
    """Fetch latest bars from AlphaVantage for a symbol, prepare input and predict.

    JSON body: { "symbol": "XAUUSD", "interval": "5min", "window_size": 12 }
    """
    if model is None:
        return jsonify({"error": "Model not loaded on server"}), 500

    body = request.get_json(force=True)
    symbol = body.get('symbol')
    interval = body.get('interval', '5min')
    window_size = int(body.get('window_size', 12))

    if not symbol:
        return jsonify({"error": "Missing 'symbol' in request body"}), 400

    api_key = os.getenv('ALPHAVANTAGE_KEY')
    if not api_key:
        return jsonify({"error": "AlphaVantage API key not configured on server"}), 500

    try:
        df = data_loader.load_from_alpha_vantage(symbol, api_key, interval=interval, outputsize='compact')
    except Exception as e:
        return jsonify({"error": f"Failed to fetch data from AlphaVantage: {e}"}), 502

    # Expect DataFrame with columns ['Date','Open','High','Low','Close','Volume']
    if len(df) < window_size:
        return jsonify({"error": f"Not enough data returned from AlphaVantage to build a window of size {window_size}"}), 400

    # Use the most recent `window_size` rows as input
    recent = df.tail(window_size).copy()
    feature_cols = ['Open','High','Low','Close','Volume']
    X = recent[feature_cols].values.astype(float)

    if scaler is not None:
        try:
            X = scaler.transform(X)
        except Exception:
            pass

    X = X.reshape(1, X.shape[0], X.shape[1])
    pred_class, confidence = predict_util.predict_with_confidence(model, X, n_samples=50)[0]
    return jsonify({"symbol": symbol, "prediction": pred_class, "confidence": confidence})


if __name__ == "__main__":
    # For local development, run the Flask app
    app.run(host="0.0.0.0", port=5000)
