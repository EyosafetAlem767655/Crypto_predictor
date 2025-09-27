import numpy as np
from sklearn.preprocessing import MinMaxScaler

def scale_features(df, feature_columns):
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_columns] = scaler.fit_transform(df[feature_columns])
    return df_scaled, scaler

def create_sequences(df, feature_columns, window_size=12, horizon=3):
    """
    Convert OHLCV DataFrame into sequences of length `window_size` and binary target labels for future movement.
    Returns X (numpy array of shape [num_sequences, window_size, num_features]) and y (array of labels 0/1).
    """
    data = df[feature_columns].values  # numpy array of shape [N, num_features]
    X, y = [], []
    num_points = len(data)
    for i in range(num_points - window_size - horizon + 1):
        window = data[i : i + window_size]
        # current close = close price at end of this window
        current_close = data[i + window_size - 1][feature_columns.index('Close')]
        # future close = close price horizon steps ahead
        future_close = data[i + window_size - 1 + horizon][feature_columns.index('Close')]
        label = 1 if future_close > current_close else 0
        X.append(window)
        y.append(label)
    X = np.array(X)
    y = np.array(y)
    return X, y
