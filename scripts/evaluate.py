"""scripts/evaluate.py

Run a quick training (if model not present) and evaluate the model on a held-out
test split using your real XAU CSV. Prints classification metrics and saves a
small `predictions.csv` with sample predictions and confidences.

Usage (PowerShell):
  $env:DATA_CSV_PATH = 'C:\Users\Eyosi\OneDrive\Desktop\Crypto\GOLD\XAU_5m_data.csv'
  $env:MODEL_PATH = 'model_latest.h5'
  $env:SCALER_PATH = 'scaler.pkl'
  python .\scripts\evaluate.py

This script expects the same column names as used elsewhere: Date, Open, High,
Low, Close, Volume.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

# Local project imports
from data import data_loader, preprocess
from model import model as model_def
from model import predict as predict_util

try:
    import tensorflow as tf
except Exception:
    tf = None

from joblib import dump, load


DATA_CSV_PATH = os.getenv('DATA_CSV_PATH', 'data/history.csv')
MODEL_PATH = os.getenv('MODEL_PATH', 'model_latest.h5')
SCALER_PATH = os.getenv('SCALER_PATH', 'scaler.pkl')
EPOCHS = int(os.getenv('EPOCHS', '5'))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '32'))
WINDOW_SIZE = int(os.getenv('WINDOW_SIZE', '12'))
HORIZON = int(os.getenv('HORIZON', '3'))


def ensure_model_and_scaler():
    """If model/scaler exist, load and return them. Otherwise run a short training
    (calls model.train.main) to create them, then load."""
    model = None
    scaler = None
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and tf is not None:
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            scaler = load(SCALER_PATH)
            print(f"Loaded model from {MODEL_PATH} and scaler from {SCALER_PATH}")
            return model, scaler
        except Exception as e:
            print(f"Warning: failed to load existing model/scaler: {e}")

    # Fallback: run training script (this will save model and scaler)
    print("Training a fresh model (this may take a few minutes)...")
    from model import train as train_script
    # training script reads DATA_CSV_PATH and environment variables
    train_script.main()

    if tf is None:
        raise RuntimeError("TensorFlow is required to train/load the model. Please install it in your environment.")

    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = load(SCALER_PATH)
    return model, scaler


def build_dataset(df, feature_cols, window_size=WINDOW_SIZE, horizon=HORIZON):
    df_scaled, scaler = preprocess.scale_features(df, feature_cols)
    X, y = preprocess.create_sequences(df_scaled, feature_cols, window_size=window_size, horizon=horizon)
    return X, y, scaler


def main():
    if not os.path.exists(DATA_CSV_PATH):
        raise FileNotFoundError(f"Data CSV not found at {DATA_CSV_PATH}")

    print(f"Loading data from {DATA_CSV_PATH}...")
    df = data_loader.load_csv(DATA_CSV_PATH)
    feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']

    # Prepare sequences
    df_scaled, scaler = preprocess.scale_features(df, feature_cols)
    X, y = preprocess.create_sequences(df_scaled, feature_cols, window_size=WINDOW_SIZE, horizon=HORIZON)
    if len(X) == 0:
        raise RuntimeError('Not enough data to create sequences with current window/horizon settings')

    # Split into train/val like train.py (we'll evaluate on the last 20%)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"Dataset: {len(X)} sequences, train={len(X_train)}, test={len(X_test)}")

    # Ensure model and scaler exist (train if needed)
    model, saved_scaler = ensure_model_and_scaler()

    # Use saved scaler if provided to transform test windows (saved_scaler works row-wise)
    try:
        # apply scaler to each row in X_test
        nsamples, seq_len, nfeat = X_test.shape
        X_test_reshaped = X_test.reshape(-1, nfeat)
        X_test_scaled = saved_scaler.transform(X_test_reshaped)
        X_test_scaled = X_test_scaled.reshape(nsamples, seq_len, nfeat)
    except Exception:
        X_test_scaled = X_test

    # Get MC-dropout predictions
    results = predict_util.predict_with_confidence(model, X_test_scaled, n_samples=50)
    y_pred = [1 if r[0] == 'Up' else 0 for r in results]
    confidences = [r[1] for r in results]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    print(f"Test Accuracy: {acc:.4f}")
    print(report)

    # Save a small predictions CSV with last N entries and metadata
    out_rows = []
    # Map each X_test back to a Date: find the corresponding end-of-window Date in original df
    # The i-th sequence corresponds to row index i in the sequences generation; compute index offset
    # In preprocess.create_sequences, sequence i uses data[i : i+window_size] and label uses index i+window_size-1
    start_index = len(df_scaled) - len(X)  # approximate mapping to original df rows
    for i, (pred, conf) in enumerate(results):
        seq_end_idx = start_index + split_idx + i + WINDOW_SIZE - 1
        if seq_end_idx >= len(df):
            date_val = df['Date'].iloc[-1]
        else:
            date_val = df['Date'].iloc[seq_end_idx]
        out_rows.append({
            'date': date_val,
            'pred_label': 1 if pred[0] == 'Up' else 0,
            'pred_class': pred[0],
            'confidence': conf,
            'true_label': int(y_test[i])
        })

    out_df = pd.DataFrame(out_rows)
    out_path = os.path.join(os.getcwd(), 'predictions.csv')
    out_df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")


if __name__ == '__main__':
    main()
