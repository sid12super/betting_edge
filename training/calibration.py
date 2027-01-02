"""Probability calibration helpers (isotonic / Platt)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class MulticlassCalibrator:
    """One-vs-rest calibration followed by renormalization."""

    def __init__(self, method: str = "isotonic"):
        self.method = method
        self.models = []
        self.n_classes = 0

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "MulticlassCalibrator":
        probs = np.asarray(probabilities, dtype=float)
        labels = np.asarray(labels, dtype=int)
        self.n_classes = probs.shape[1]
        self.models = []
        for k in range(self.n_classes):
            y = (labels == k).astype(int)
            x = probs[:, k]
            if self.method == "platt":
                model = LogisticRegression(max_iter=200)
                model.fit(x.reshape(-1, 1), y)
            else:
                model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                model.fit(x, y)
            self.models.append(model)
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probs = np.asarray(probabilities, dtype=float)
        calibrated = np.zeros_like(probs)
        for k, model in enumerate(self.models):
            x = probs[:, k]
            if self.method == "platt":
                calibrated[:, k] = model.predict_proba(x.reshape(-1, 1))[:, 1]
            else:
                calibrated[:, k] = model.predict(x)
        calibrated = np.clip(calibrated, 1e-6, 1.0)
        calibrated = calibrated / calibrated.sum(axis=1, keepdims=True)
        return calibrated


def choose_calibrator(
    raw_probs: np.ndarray,
    labels: np.ndarray,
    raw_log_loss: float,
) -> Optional[MulticlassCalibrator]:
    """Fit isotonic and Platt on a calibration slice; keep the better one if it helps."""
    from training.metrics import summarize_predictions

    if len(labels) < 40:
        return None
    best = None
    best_loss = raw_log_loss
    n_classes = raw_probs.shape[1]
    for method in ("isotonic", "platt"):
        calibrator = MulticlassCalibrator(method=method).fit(raw_probs, labels)
        calibrated = calibrator.transform(raw_probs)
        loss = summarize_predictions(labels, calibrated, n_classes)["log_loss"]
        if loss + 1e-4 < best_loss:
            best = calibrator
            best_loss = loss
    return best
