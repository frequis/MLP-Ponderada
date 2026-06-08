import numpy as np


def cross_entropy_loss(y_pred, y_true):
    """
    y_pred : (n_classes, batch_size) — softmax probabilities
    y_true : (n_classes, batch_size) — one-hot encoded labels
    Returns scalar mean loss.
    """
    m = y_true.shape[1]
    y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return -np.sum(y_true * np.log(y_pred_clipped)) / m


def cross_entropy_gradient(y_pred, y_true):
    """
    Combined gradient of softmax + cross-entropy w.r.t. the pre-softmax logits.
    dL/dz = (softmax(z) - y) / m
    """
    m = y_true.shape[1]
    return (y_pred - y_true) / m
