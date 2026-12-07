"""Multi-label metrics and threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)

from ml.config import LABEL_ORDER


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    low: float = 0.05,
    high: float = 0.95,
    step: float = 0.01,
) -> tuple[float, float]:
    """Choose one global decision threshold using validation macro-F1."""
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.arange(low, high + 1e-9, step):
        predictions = probabilities >= threshold
        score = f1_score(y_true, predictions, average="macro", zero_division=0)
        if score > best_score:
            best_threshold, best_score = float(threshold), float(score)
    return round(best_threshold, 2), round(best_score, 4)


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    labels: list[str] | None = None,
) -> dict:
    labels = labels or LABEL_ORDER
    predictions = (probabilities >= threshold).astype(int)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="macro", zero_division=0
    )
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="micro", zero_division=0
    )
    weighted_f1 = f1_score(y_true, predictions, average="weighted", zero_division=0)
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        y_true, predictions, average=None, zero_division=0, labels=range(len(labels))
    )

    per_label = {}
    for index, label in enumerate(labels):
        masked = y_true[:, index]
        # average_precision is threshold-free; guard labels with no positives.
        if masked.sum() > 0:
            ap = float(average_precision_score(masked, probabilities[:, index]))
        else:
            ap = None
        per_label[label] = {
            "support": int(support[index]),
            "precision": round(float(per_p[index]), 4),
            "recall": round(float(per_r[index]), 4),
            "f1": round(float(per_f1[index]), 4),
            "average_precision": round(ap, 4) if ap is not None else None,
            "predicted_positive": int(predictions[:, index].sum()),
        }

    exact_match = float((predictions == y_true).all(axis=1).mean())
    return {
        "threshold": threshold,
        "n_examples": int(len(y_true)),
        "n_true_labels": int(y_true.sum()),
        "n_predicted_labels": int(predictions.sum()),
        "micro": {
            "precision": round(float(micro_p), 4),
            "recall": round(float(micro_r), 4),
            "f1": round(float(micro_f1), 4),
        },
        "macro": {
            "precision": round(float(macro_p), 4),
            "recall": round(float(macro_r), 4),
            "f1": round(float(macro_f1), 4),
        },
        "weighted_f1": round(float(weighted_f1), 4),
        "exact_match": round(exact_match, 4),
        "hamming_loss": round(float(hamming_loss(y_true, predictions)), 4),
        "macro_average_precision": round(
            float(
                np.mean(
                    [
                        score
                        for score in (v["average_precision"] for v in per_label.values())
                        if score is not None
                    ]
                )
            ),
            4,
        ),
        "per_label": per_label,
    }
