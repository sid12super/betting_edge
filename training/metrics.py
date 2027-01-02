"""Scoring helpers for walk-forward evaluation."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, log_loss


def one_hot(labels: Sequence[int], n_classes: int) -> np.ndarray:
    out = np.zeros((len(labels), n_classes), dtype=float)
    for i, label in enumerate(labels):
        out[i, int(label)] = 1.0
    return out


def multiclass_brier(labels: Sequence[int], probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=float)
    y = one_hot(labels, probs.shape[1])
    return float(np.mean(np.sum((probs - y) ** 2, axis=1)))


def expected_calibration_error(
    labels: Sequence[int],
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Top-label ECE."""
    probs = np.asarray(probabilities, dtype=float)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == np.asarray(labels)).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if not np.any(mask):
            continue
        ece += abs(correct[mask].mean() - conf[mask].mean()) * mask.mean()
    return float(ece)


def summarize_predictions(
    labels: Sequence[int],
    probabilities: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    probs = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    # Clip for log-loss stability
    clipped = np.clip(probs, 1e-6, 1.0)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, clipped.argmax(axis=1))),
        "log_loss": float(log_loss(labels, clipped, labels=list(range(n_classes)))),
        "brier": multiclass_brier(labels, clipped),
        "ece": expected_calibration_error(labels, clipped),
    }


def base_rate_probabilities(train_labels: Sequence[int], n_classes: int, n_rows: int) -> np.ndarray:
    labels = np.asarray(train_labels, dtype=int)
    rates = np.zeros(n_classes, dtype=float)
    if len(labels) == 0:
        rates[:] = 1.0 / n_classes
    else:
        for k in range(n_classes):
            rates[k] = float(np.mean(labels == k))
        if rates.sum() <= 0:
            rates[:] = 1.0 / n_classes
        else:
            rates = rates / rates.sum()
    return np.tile(rates, (n_rows, 1))
