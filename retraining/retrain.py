
# retraining/retrain.py
import os
import datetime
import pandas as pd
from data import data_loader, preprocess

NEW_DATA_PATH = "data/new_data.csv"  # e.g., new weekly data
ALL_DATA_PATH = "data/history.csv"   # full historical data path

def fetch_new_data():
    """Fetch or load the latest week of data. This could use an API or simply read a new CSV."""
    if not os.path.exists(NEW_DATA_PATH):
        return None
    return data_loader.load_csv(NEW_DATA_PATH)

def append_new_data(full_data_df, new_data_df):
    """Append new data to the full dataset, avoiding duplicates."""
    if new_data_df is None or new_data_df.empty:
        return full_data_df
    # Assuming 'Date' column exists and is the index or sorted
    combined = pd.concat([full_data_df, new_data_df], ignore_index=True)
    combined.sort_values('Date', inplace=True)
    combined.drop_duplicates(subset='Date', keep='last', inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined

def retrain():
    # 1. Load existing full data and new recent data
    full_data = data_loader.load_csv(ALL_DATA_PATH)
    new_data = fetch_new_data()
    updated_data = append_new_data(full_data, new_data)
    # 2. Save updated full data (for future use)
    updated_data.to_csv(ALL_DATA_PATH, index=False)
    # 3. Trigger model training on the updated dataset
    # import train script lazily to avoid importing heavy ML libs during simple imports/tests
    from model import train as train_script
    train_script.main()  # reuse the training script logic to train on ALL_DATA_PATH
    print(f"Retraining completed at {datetime.datetime.utcnow().isoformat()}")

if __name__ == "__main__":
    retrain()
