# model/model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def create_model(sequence_length=12, num_features=5, lstm_units=50, dropout_rate=0.3):
    """
    Create an LSTM-based binary classification model.
    - sequence_length: number of time steps in input sequence (e.g., 12 for 60 minutes).
    - num_features: number of features (e.g., 5 for OHLCV).
    - lstm_units: number of LSTM cells.
    - dropout_rate: dropout percentage for regularization.
    """
    model = models.Sequential(name="XAUUSD_LSTM_Classifier")
    # LSTM layer (return_sequences=False since only one LSTM layer here)
    model.add(layers.LSTM(lstm_units, input_shape=(sequence_length, num_features)))
    # Dropout layer for regularization (this will also be used for MC Dropout at inference)
    model.add(layers.Dropout(dropout_rate))
    # Output layer: single neuron with sigmoid for binary classification (Up probability)
    model.add(layers.Dense(1, activation='sigmoid'))
    return model

# (Optional) Custom LSTM layer to force dropout at inference for Monte Carlo dropout
class MonteCarloLSTM(layers.LSTM):
    def call(self, inputs, training=None):
        # Always call with training=True to ensure dropout is active even during inference
        return super().call(inputs, training=True)
