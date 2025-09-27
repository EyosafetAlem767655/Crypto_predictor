import sys
import types
import json
import os
import pandas as pd


def test_api_endpoints_with_mocks():
    # Create a fake model.predict module to avoid importing TensorFlow
    fake_mod = types.ModuleType('model.predict')

    def fake_predict_with_confidence(model, X_input, n_samples=50):
        # Return a deterministic result for any input
        batch_size = X_input.shape[0] if hasattr(X_input, 'shape') else 1
        return [("Up", 0.95) for _ in range(batch_size)]

    fake_mod.predict_with_confidence = fake_predict_with_confidence
    sys.modules['model.predict'] = fake_mod

    # Ensure the AlphaVantage key env var is present so the endpoint doesn't error
    os.environ.setdefault('ALPHAVANTAGE_KEY', 'FAKE_KEY')

    # Now import the app (it will import our fake model.predict)
    from api import app as app_module

    # Ensure there's a dummy model object so predict path can call it
    app_module.model = object()

    # Provide a dummy scaler that simply returns the input unchanged
    class DummyScaler:
        def transform(self, X):
            return X

    app_module.scaler = DummyScaler()

    # Mock AlphaVantage fetch to return a simple DataFrame with required columns
    def fake_load_from_alpha_vantage(symbol, api_key, interval='5min', outputsize='compact'):
        dates = pd.date_range('2025-09-25', periods=12, freq='5T')
        df = pd.DataFrame({
            'Date': dates,
            'Open': [1.0 + i * 0.01 for i in range(12)],
            'High': [1.0 + i * 0.02 for i in range(12)],
            'Low': [1.0 + i * 0.005 for i in range(12)],
            'Close': [1.0 + i * 0.015 for i in range(12)],
            'Volume': [100 + i for i in range(12)],
        })
        return df

    # Patch the data_loader function, but restore it after the test to avoid side-effects
    original_loader = getattr(app_module.data_loader, 'load_from_alpha_vantage', None)
    app_module.data_loader.load_from_alpha_vantage = fake_load_from_alpha_vantage

    client = app_module.app.test_client()

    # Test /predict with a 12x5 OHLCV payload
    sample_ohlcv = [[1,1,1,1,100]] * 12
    resp = client.post('/predict', data=json.dumps({'ohlcv': sample_ohlcv}), content_type='application/json')
    assert resp.status_code == 200, resp.get_data(as_text=True)
    j = resp.get_json()
    assert j['prediction'] == 'Up'
    assert 0.0 <= j['confidence'] <= 1.0

    # Test /predict/symbol
    try:
        resp2 = client.post('/predict/symbol', data=json.dumps({'symbol': 'XAUUSD', 'interval': '5min', 'window_size': 12}), content_type='application/json')
        assert resp2.status_code == 200, resp2.get_data(as_text=True)
        j2 = resp2.get_json()
        assert j2['symbol'] == 'XAUUSD'
        assert j2['prediction'] == 'Up'
        assert 0.0 <= j2['confidence'] <= 1.0
    finally:
        # restore original loader to avoid affecting other tests
        if original_loader is not None:
            app_module.data_loader.load_from_alpha_vantage = original_loader
        else:
            delattr(app_module.data_loader, 'load_from_alpha_vantage')
