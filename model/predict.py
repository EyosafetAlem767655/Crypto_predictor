# model/predict.py
import numpy as np
import tensorflow as tf

def predict_with_confidence(model, X_input, n_samples=50):
    """
    Generate prediction with confidence using Monte Carlo dropout.
    - model: Trained Keras model.
    - X_input: Input sequence(s) of shape (N, sequence_length, num_features).
    - n_samples: How many forward passes to sample.
    Returns: (predicted_class, confidence) for each input in X_input.
    """
    # Ensure X_input is a 3D array (batch_size, seq_len, num_features)
    X_input = tf.convert_to_tensor(X_input, dtype=tf.float32)
    preds = []
    for _ in range(n_samples):
        # Perform a forward pass with dropout enabled
        probs = model(X_input, training=True)  # shape (batch_size, 1)
        preds.append(probs.numpy())
    preds = np.array(preds)  # shape (n_samples, batch_size, 1)
    mean_probs = preds.mean(axis=0)          # average probability for each sample
    # Determine class and confidence
    results = []
    for p in mean_probs:
        prob_up = p[0]
        pred_class = "Up" if prob_up >= 0.5 else "Down"
        confidence = prob_up if pred_class == "Up" else (1 - prob_up)
        results.append((pred_class, float(confidence)))
    return results
