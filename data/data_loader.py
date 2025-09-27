import pandas as pd
import requests
import time
from typing import Optional
import pandas as pd


def load_csv(filepath: str) -> pd.DataFrame:
    """Load OHLCV CSV from the provided filepath.

    This function is tolerant of common CSV variants:
    - comma or semicolon separators
    - Date column in ISO or 'YYYY.MM.DD HH:MM' style
    Returns a DataFrame with a parsed 'Date' column sorted ascending.
    """
    # First try the default (comma) separator and automatic date parsing
    try:
        df = pd.read_csv(filepath, parse_dates=['Date'])
    except ValueError:
        # Possibly the file uses semicolons as separators or has a non-standard date format
        try:
            df = pd.read_csv(filepath, sep=';', parse_dates=['Date'])
        except ValueError:
            # Last resort: read without parsing dates and try to coerce the Date column
            df = pd.read_csv(filepath, sep=';')
            if 'Date' in df.columns:
                # try parsing common format 'YYYY.MM.DD HH:MM' else fallback to infer
                try:
                    df['Date'] = pd.to_datetime(df['Date'], format='%Y.%m.%d %H:%M')
                except Exception:
                    df['Date'] = pd.to_datetime(df['Date'], infer_datetime_format=True, errors='coerce')
            else:
                # Give a clear error if Date still not present
                raise

    # Ensure Date is datetime
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'], infer_datetime_format=True, errors='coerce')

    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_from_alpha_vantage(symbol: str, api_key: str, interval: str = '5min', outputsize: str = 'compact',
                            retry: int = 3, pause_between_retries: int = 12) -> pd.DataFrame:
    """Fetch intraday OHLCV data from AlphaVantage and return a DataFrame with columns
    ['Date','Open','High','Low','Close','Volume'] sorted ascending by Date.

    Notes:
    - Respects simple retry/backoff for transient failures or rate-limit "Note" messages.
    - Raises RuntimeError on unrecoverable AlphaVantage errors.
    """
    base = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_INTRADAY",
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
        "datatype": "json",
    }

    for attempt in range(1, retry + 1):
        resp = requests.get(base, params=params, timeout=30)
        if resp.status_code != 200:
            if attempt < retry:
                time.sleep(pause_between_retries)
                continue
            resp.raise_for_status()

        data = resp.json()
        # Handle AlphaVantage rate-limit or error messages
        if isinstance(data, dict) and ("Note" in data or "Error Message" in data):
            msg = data.get('Note') or data.get('Error Message')
            if attempt < retry:
                time.sleep(pause_between_retries)
                continue
            raise RuntimeError(f"AlphaVantage error: {msg}")

        # Find the time series key (e.g., 'Time Series (5min)')
        ts_key = None
        if isinstance(data, dict):
            for k in data.keys():
                if k.startswith('Time Series'):
                    ts_key = k
                    break

        if ts_key is None:
            # Unexpected format
            if attempt < retry:
                time.sleep(pause_between_retries)
                continue
            raise RuntimeError('Unexpected AlphaVantage response format')

        timeseries = data[ts_key]
        rows = []
        for ts, values in timeseries.items():
            rows.append({
                'Date': pd.to_datetime(ts),
                'Open': float(values['1. open']),
                'High': float(values['2. high']),
                'Low': float(values['3. low']),
                'Close': float(values['4. close']),
                'Volume': float(values.get('5. volume', 0)),
            })

        df = pd.DataFrame(rows)
        df.sort_values('Date', inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    raise RuntimeError('AlphaVantage fetch failed after retries')
