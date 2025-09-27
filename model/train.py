# model/train.py
import os
import numpy as np
from sklearn.model_selection import train_test_split
from data import data_loader, preprocess
from model import model as model_def
from joblib import dump

# Configuration
DATA_CSV_PATH = os.getenv("DATA_CSV_PATH", "data/history.csv")  # path to historical data CSV
MODEL_PATH = os.getenv("MODEL_PATH", "model_latest.h5")
SCALER_PATH = os.getenv("SCALER_PATH", "scaler.pkl")
EPOCHS = int(os.getenv("EPOCHS", 50))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))

# Feature columns we're using from the data
FEATURE_COLS = ['Open', 'High', 'Low', 'Close', 'Volume']

def main():
    # 1. Load raw data
    df = data_loader.load_csv(DATA_CSV_PATH)
    # 2. Preprocess data (scaling and sequence generation)
    df_scaled, scaler = preprocess.scale_features(df, FEATURE_COLS)
    X, y = preprocess.create_sequences(df_scaled, FEATURE_COLS, window_size=12, horizon=3)
    # 3. Split into training and testing sets for validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=False)
    # 4. Initialize and compile the model
    model = model_def.create_model(sequence_length=X.shape[1], num_features=X.shape[2])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # 5. Train the model
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=EPOCHS, batch_size=BATCH_SIZE)
    # 6. Save the trained model
    model.save(MODEL_PATH)
    # 7. Save the scaler used for preprocessing so inference can use identical scaling
    try:
        dump(scaler, SCALER_PATH)
        print(f"Scaler saved to {SCALER_PATH}")
    except Exception as e:
        print(f"Warning: failed to save scaler to {SCALER_PATH}: {e}")
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
