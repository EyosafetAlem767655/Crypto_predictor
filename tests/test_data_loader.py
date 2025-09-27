import pandas as pd
import json
from unittest.mock import patch, MagicMock

from data import data_loader


def test_load_csv(tmp_path):
    # create a sample csv with unsorted dates
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame({
        'Date': ['2025-01-03', '2025-01-01', '2025-01-02'],
        'Open': [1, 2, 3],
        'High': [1, 2, 3],
        'Low': [1, 2, 3],
        'Close': [1, 2, 3],
        'Volume': [10, 20, 30],
    })
    df.to_csv(csv_path, index=False)

    loaded = data_loader.load_csv(str(csv_path))
    # Dates should be parsed and sorted ascending
    assert pd.api.types.is_datetime64_any_dtype(loaded['Date'])
    assert list(loaded['Date'].dt.strftime('%Y-%m-%d')) == ['2025-01-01', '2025-01-02', '2025-01-03']


def test_load_from_alpha_vantage_parsing():
    # prepare a fake AlphaVantage JSON response
    sample_ts = {
        '2025-09-25 12:00:00': {
            '1. open': '10', '2. high': '11', '3. low': '9', '4. close': '10.5', '5. volume': '100'
        },
        '2025-09-25 12:05:00': {
            '1. open': '10.5', '2. high': '11.5', '3. low': '10', '4. close': '11', '5. volume': '110'
        },
        '2025-09-25 11:55:00': {
            '1. open': '9.5', '2. high': '10', '3. low': '9', '4. close': '9.8', '5. volume': '90'
        }
    }
    fake_response = {
        'Meta Data': {},
        'Time Series (5min)': sample_ts
    }

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = fake_response

    with patch('data.data_loader.requests.get', return_value=mock_resp):
        df = data_loader.load_from_alpha_vantage('FAKESYM', api_key='KEY', interval='5min', outputsize='compact')

    # Expect 3 rows, and that the expected timestamps are present (order should be ascending)
    parsed = list(df['Date'])
    expected = [
        pd.to_datetime('2025-09-25 11:55:00'),
        pd.to_datetime('2025-09-25 12:00:00'),
        pd.to_datetime('2025-09-25 12:05:00'),
    ]
    # All expected timestamps should be in the parsed set
    for t in expected:
        assert t in parsed
    # Ensure DataFrame is sorted ascending
    assert all(parsed[i] <= parsed[i+1] for i in range(len(parsed)-1))
    assert set(df.columns) >= {'Date', 'Open', 'High', 'Low', 'Close', 'Volume'}
