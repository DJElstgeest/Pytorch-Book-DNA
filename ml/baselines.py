"""Classical baselines: TF-IDF and embedding-space logistic regression.

The point is not to win, but to answer a real engineering question: does the
PyTorch MLP beat a simpler model on the same task? Hyperparameters and the
decision threshold are selected on the validation split; the test split is only
used to report the final numbers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import LABEL_ORDER
from ml.dataset import load_split_arrays
from ml.metrics import compute_metrics, tune_threshold


def fit_logreg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    c_values: tuple[float, ...],
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[OneVsRestClassifier, dict, dict]:
    """Fit one-vs-rest logistic regression and select C + threshold on val."""
    best = None
    for c in c_values:
        model = OneVsRestClassifier(
            LogisticRegression(
                C=c,
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
            ),
            n_jobs=1,
        )
        model.fit(x_train, y_train)
        val_probabilities = model.predict_proba(x_val)
        threshold, val_score = tune_threshold(y_val, val_probabilities)
        candidate = {
            "c": c,
            "threshold": threshold,
            "val_macro_f1": val_score,
        }
        if best is None or val_score > best[1]["val_macro_f1"]:
            best = (model, candidate, {"y_val": y_val, "probabilities": val_probabilities})
    model, candidate, _ = best
    return model, candidate, compute_metrics(y_val, model.predict_proba(x_val), candidate["threshold"])


def run_tfidf_baseline() -> dict:
    started = time.perf_counter()
    train_books, _, y_train = load_split_arrays("train")
    val_books, _, y_val = load_split_arrays("val")
    test_books, _, y_test = load_split_arrays("test")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=30_000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    x_train = vectorizer.fit_transform([b.description for b in train_books])
    x_val = vectorizer.transform([b.description for b in val_books])
    x_test = vectorizer.transform([b.description for b in test_books])

    model, selected, val_metrics = fit_logreg(
        x_train,
        y_train,
        c_values=(0.5, 1.0, 2.0, 4.0, 8.0),
        x_val=x_val,
        y_val=y_val,
    )
    test_probabilities = model.predict_proba(x_test)
    test_metrics = compute_metrics(y_test, test_probabilities, selected["threshold"])

    return {
        "name": "tfidf_logreg",
        "family": "classical",
        "features": f"TF-IDF word 1-2 grams ({x_train.shape[1]} features)",
        "selected": selected,
        "val": val_metrics,
        "test": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "trainable_parameters": None,
    }


def run_embedding_logreg() -> dict:
    started = time.perf_counter()
    train_books, x_train, y_train = load_split_arrays("train")
    _, x_val, y_val = load_split_arrays("val")
    _, x_test, y_test = load_split_arrays("test")

    model, selected, val_metrics = fit_logreg(
        x_train,
        y_train,
        c_values=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
        x_val=x_val,
        y_val=y_val,
    )
    test_metrics = compute_metrics(y_test, model.predict_proba(x_test), selected["threshold"])

    return {
        "name": "embedding_logreg",
        "family": "classical",
        "features": f"frozen MiniLM embeddings ({x_train.shape[1]} dims)",
        "selected": selected,
        "val": val_metrics,
        "test": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "trainable_parameters": int(model.estimators_[0].coef_.size * len(LABEL_ORDER)),
    }


if __name__ == "__main__":
    import json

    for runner in (run_tfidf_baseline, run_embedding_logreg):
        result = runner()
        print(
            f"{result['name']}: val macro-F1 {result['selected']['val_macro_f1']:.4f} "
            f"| test macro-F1 {result['test']['macro']['f1']:.4f} "
            f"| test micro-F1 {result['test']['micro']['f1']:.4f}"
        )
        print(json.dumps(result["selected"]))
