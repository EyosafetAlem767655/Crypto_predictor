"""scripts/train_baseline.py

Train a scikit-learn baseline classifier on the same sequences produced by
`data.preprocess.create_sequences`. This lets us train & evaluate a model
without TensorFlow (useful when TF isn't importable in the environment).

Saves:
- baseline model -> MODEL_BASELINE_PATH (joblib)
- scaler -> SCALER_PATH (joblib, same as other scripts)
- predictions.csv in the working directory

Usage (PowerShell):
  $env:DATA_CSV_PATH = 'C:\path\to\XAU_5m_data.csv'
  python .\scripts\train_baseline.py
"""
import os
from joblib import dump
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from data import data_loader, preprocess

# Config via env
DATA_CSV_PATH = os.getenv('DATA_CSV_PATH', 'data/history.csv')
MODEL_BASELINE_PATH = os.getenv('MODEL_BASELINE_PATH', 'baseline_model.joblib')
SCALER_PATH = os.getenv('SCALER_PATH', 'scaler.pkl')
WINDOW_SIZE = int(os.getenv('WINDOW_SIZE', '12'))
HORIZON = int(os.getenv('HORIZON', '3'))

FEATURE_COLS = ['Open', 'High', 'Low', 'Close', 'Volume']


def main():
    if not os.path.exists(DATA_CSV_PATH):
        print(f"Data CSV not found at {DATA_CSV_PATH}. Cannot train baseline.")
        return 1

    print(f"Loading data from {DATA_CSV_PATH}...")
    df = data_loader.load_csv(DATA_CSV_PATH)

    print("Scaling features and creating sequences...")
    df_scaled, scaler = preprocess.scale_features(df, FEATURE_COLS)
    X, y = preprocess.create_sequences(df_scaled, FEATURE_COLS, window_size=WINDOW_SIZE, horizon=HORIZON)

    if X.size == 0:
        print("No sequences created — not enough data. Need more historical rows.")
        return 1

    # Flatten sequence windows for scikit-learn models
    n_samples, seq_len, n_features = X.shape
    X_flat = X.reshape(n_samples, seq_len * n_features)

    # Train/test split (chronological: keep order, use last 20% as test)
    split_idx = int(n_samples * 0.8)
    X_train, X_test = X_flat[:split_idx], X_flat[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"Training baseline RandomForest on {len(X_train)} samples, testing on {len(X_test)} samples")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test) if hasattr(clf, 'predict_proba') else None

    acc = accuracy_score(y_test, preds)
    print(f"Baseline accuracy: {acc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, preds))

    # Save artifacts
    try:
        dump(clf, MODEL_BASELINE_PATH)
        print(f"Baseline model saved to {MODEL_BASELINE_PATH}")
    except Exception as e:
        print(f"Warning: failed to save baseline model: {e}")

    try:
        dump(scaler, SCALER_PATH)
        print(f"Scaler saved to {SCALER_PATH}")
    except Exception as e:
        print(f"Warning: failed to save scaler: {e}")

    # Save a small predictions CSV
    out_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': preds,
    })
    if probs is not None:
        # Prob for class '1' (Up)
        out_df['prob_up'] = probs[:, 1]

    out_df.to_csv('predictions_baseline.csv', index=False)
    print('Wrote predictions_baseline.csv')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
