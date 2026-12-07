"""Evaluate a trained checkpoint and produce tables / figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import ARTIFACTS_DIR, LABELS, REPORTS_DIR
from ml.dataset import load_split_arrays
from ml.metrics import compute_metrics, sigmoid, tune_threshold
from ml.model import count_parameters, load_checkpoint


def predict_probabilities(model, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(features, dtype=torch.float32))
    return sigmoid(logits.numpy())


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    split: str = "test",
    threshold: float | None = None,
) -> dict:
    model, payload = load_checkpoint(checkpoint_path)
    _, x_val, y_val = load_split_arrays("val")
    books, x_eval, y_eval = load_split_arrays(split)

    val_probabilities = predict_probabilities(model, x_val)
    tuned_threshold, _ = tune_threshold(y_val, val_probabilities)
    used_threshold = tuned_threshold if threshold is None else threshold
    probabilities = predict_probabilities(model, x_eval)
    metrics = compute_metrics(y_eval, probabilities, used_threshold)

    return {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "threshold": used_threshold,
        "val_tuned_threshold": tuned_threshold,
        "parameters": count_parameters(model),
        "model_config": payload.get("model_config", {}),
        "encoder_name": payload.get("encoder_name"),
        "metrics": metrics,
        "books": [
            {
                "id": book.id,
                "title": book.title,
                "author": book.author,
                "true_labels": list(book.labels),
                "predicted": {
                    label: float(probabilities[i, j])
                    for j, label in enumerate(payload["label_order"])
                },
            }
            for i, book in enumerate(books)
        ],
    }


def plot_training_curve(history: dict, output: Path) -> None:
    epochs = history["epochs"]
    if not epochs:
        return
    x = [e["epoch"] for e in epochs]
    train_loss = [e["train_loss"] for e in epochs]
    val_loss = [e["val_loss"] for e in epochs]
    val_f1 = [e["val_macro_f1_at_0.5"] for e in epochs]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    left.plot(x, train_loss, label="train", color="#0f766e", linewidth=2)
    left.plot(x, val_loss, label="validation", color="#b45309", linewidth=2)
    left.set_xlabel("epoch")
    left.set_ylabel("BCE loss")
    left.set_title("Loss")
    left.legend(frameon=False)
    left.grid(alpha=0.2)

    right.plot(x, val_f1, color="#7c3aed", linewidth=2)
    if history.get("best_epoch"):
        right.axvline(history["best_epoch"], color="#111827", linestyle="--", linewidth=1)
        right.annotate(
            f"best epoch {history['best_epoch']}",
            xy=(history["best_epoch"], max(val_f1)),
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=9,
        )
    right.set_xlabel("epoch")
    right.set_ylabel("validation macro-F1")
    right.set_title("Validation macro-F1 (threshold 0.5)")
    right.set_ylim(0, 1)
    right.grid(alpha=0.2)

    fig.suptitle(history.get("tag", "training run"), fontsize=13, fontweight="bold")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_per_label_f1(metrics: dict, output: Path, title: str = "Per-label F1") -> None:
    per_label = metrics["per_label"]
    labels = sorted(per_label, key=lambda lab: per_label[lab]["f1"])
    names = [LABELS[lab]["name"] for lab in labels]
    values = [per_label[lab]["f1"] for lab in labels]
    supports = [per_label[lab]["support"] for lab in labels]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    colors = plt.cm.YlGnBu(np.linspace(0.35, 0.85, len(values)))
    bars = ax.barh(names, values, color=colors, edgecolor="#1f2937", linewidth=0.6)
    for bar, value, support in zip(bars, values, supports):
        ax.text(
            min(value + 0.015, 0.98),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}  (n={support})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score on test split")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: list[dict], output: Path) -> None:
    names = [r["name"] for r in results]
    macro = [r["test"]["macro"]["f1"] for r in results]
    micro = [r["test"]["micro"]["f1"] for r in results]
    positions = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.bar(positions - width / 2, macro, width, label="macro-F1", color="#0f766e")
    ax.bar(positions + width / 2, micro, width, label="micro-F1", color="#b45309")
    for pos, value in zip(positions - width / 2, macro):
        ax.text(pos, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
    for pos, value in zip(positions + width / 2, micro):
        ax.text(pos, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("test F1")
    ax.set_title("Model comparison (threshold selected on validation)", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACTS_DIR / "book_dna.pt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--threshold", type=float, help="override the validation-tuned threshold")
    parser.add_argument("--json", type=Path, help="optional path for full JSON output")
    args = parser.parse_args()

    result = evaluate_checkpoint(args.checkpoint, split=args.split, threshold=args.threshold)
    metrics = result["metrics"]
    print(f"checkpoint: {args.checkpoint}")
    print(f"split: {args.split} ({metrics['n_examples']} books, threshold {metrics['threshold']})")
    print(f"macro-F1: {metrics['macro']['f1']:.4f}")
    print(f"micro-F1: {metrics['micro']['f1']:.4f}")
    print(f"macro average precision: {metrics['macro_average_precision']:.4f}")
    print()
    print(f"{'label':16s} {'support':>7s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'AP':>6s}")
    for label, values in metrics["per_label"].items():
        print(
            f"{label:16s} {values['support']:7d} {values['precision']:9.3f} "
            f"{values['recall']:7.3f} {values['f1']:6.3f} "
            f"{(values['average_precision'] or 0):6.3f}"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json}")

    # Keep a default report current.
    plot_per_label_f1(metrics, REPORTS_DIR / "figures" / "per_label_f1.png")


if __name__ == "__main__":
    main()
