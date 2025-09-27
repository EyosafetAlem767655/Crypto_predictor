import pandas as pd
import numpy as np

from data import preprocess


def test_scale_features_and_create_sequences():
    # build a small DataFrame with known values
    dates = pd.date_range('2025-01-01', periods=20, freq='5T')
    df = pd.DataFrame({
        'Date': dates,
        'Open': np.linspace(1, 2, 20),
        'High': np.linspace(1.1, 2.1, 20),
        'Low': np.linspace(0.9, 1.9, 20),
        'Close': np.linspace(1.05, 2.05, 20),
        'Volume': np.arange(20)
    })

    feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    df_scaled, scaler = preprocess.scale_features(df, feature_cols)

    # scaled columns should be between 0 and 1
    for c in feature_cols:
        assert df_scaled[c].min() >= 0.0
        assert df_scaled[c].max() <= 1.0

    X, y = preprocess.create_sequences(df_scaled, feature_cols, window_size=5, horizon=3)
    # For 20 points, with window 5 and horizon 3, number of sequences = 20 - 5 - 3 + 1 = 13
    assert X.shape[0] == 13
    assert X.shape[1] == 5
    assert X.shape[2] == len(feature_cols)
    assert y.shape[0] == 13


def test_append_new_data():
    from retraining import retrain
    # create full data and new data
    full = pd.DataFrame({
        'Date': pd.to_datetime(['2025-01-01', '2025-01-02']),
        'Open': [1, 2], 'High': [1, 2], 'Low': [1, 2], 'Close': [1, 2], 'Volume': [10, 20]
    })
    new = pd.DataFrame({
        'Date': pd.to_datetime(['2025-01-02', '2025-01-03']),
        'Open': [2, 3], 'High': [2, 3], 'Low': [2, 3], 'Close': [2, 3], 'Volume': [20, 30]
    })

    combined = retrain.append_new_data(full, new)
    # Expect dates 2025-01-01, 2025-01-02, 2025-01-03 with 2025-01-02 coming from `new` (keep='last')
    assert list(combined['Date'].dt.strftime('%Y-%m-%d')) == ['2025-01-01', '2025-01-02', '2025-01-03']
    # check that the last row equals new's last row
    assert combined.iloc[-1]['Close'] == 3
