from __future__ import annotations

from typing import Any

import numpy as np


def classification_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for label in range(num_classes):
        tp = float(((y_true == label) & (y_pred == label)).sum())
        fp = float(((y_true != label) & (y_pred == label)).sum())
        fn = float(((y_true == label) & (y_pred != label)).sum())
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores))


def history_tail(history: Any) -> dict[str, float]:
    if history is None:
        return {}
    if not hasattr(history, "history"):
        return {}
    result: dict[str, float] = {}
    for key, values in history.history.items():
        if values:
            result[key] = float(values[-1])
    return result
