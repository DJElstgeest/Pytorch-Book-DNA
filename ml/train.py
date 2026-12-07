"""Train the Book DNA multi-label MLP.

Example:
    python -m ml.train
    python -m ml.train --hidden-dims 256,128 --lr 3e-4 --tag mlp_2layer_lr3e-4
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import (
    DEFAULT_CONFIG,
    ENCODER_NAME,
    LABEL_ORDER,
    MODELS_DIR,
    REPORTS_DIR,
    SEED,
    repo_relative,
)
from ml.dataset import BookDataset, load_split_arrays
from ml.metrics import compute_metrics, sigmoid, tune_threshold
from ml.model import BookDNA, count_parameters, save_checkpoint


@dataclass
class TrainResult:
    model: BookDNA
    history: dict
    val_metrics: dict
    checkpoint_path: Path
    tag: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(dataset: BookDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )


def train_model(
    *,
    hidden_dims: tuple[int, ...] = (256,),
    lr: float = 1e-3,
    dropout: float = 0.3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    max_epochs: int = 150,
    patience: int = 25,
    use_pos_weight: bool = True,
    seed: int = SEED,
    tag: str = "mlp",
    checkpoint_path: Path | None = None,
    save: bool = True,
    verbose: bool = True,
) -> TrainResult:
    set_seed(seed)
    train_books, x_train, y_train = load_split_arrays("train")
    val_books, x_val, y_val = load_split_arrays("val")

    train_ds = BookDataset(x_train, y_train)
    val_ds = BookDataset(x_val, y_val)
    train_loader = make_loader(train_ds, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_ds, batch_size, shuffle=False, seed=seed)

    model = BookDNA(
        input_dim=train_ds.num_features,
        n_labels=train_ds.num_labels,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )

    if use_pos_weight:
        positives = y_train.sum(axis=0)
        negatives = len(y_train) - positives
        pos_weight = torch.tensor(
            np.clip(negatives / np.maximum(positives, 1.0), 1.0, 10.0), dtype=torch.float32
        )
    else:
        pos_weight = None

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    config = {
        "hidden_dims": list(hidden_dims),
        "lr": lr,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "use_pos_weight": use_pos_weight,
        "seed": seed,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
    }

    history = {
        "tag": tag,
        "config": config,
        "parameters": count_parameters(model),
        "train_books": len(train_books),
        "val_books": len(val_books),
        "epochs": [],
        "best_epoch": None,
        "best_val_macro_f1": None,
        "stopped_early": False,
        "runtime_seconds": None,
    }

    best_state = copy.deepcopy(model.state_dict())
    best_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        for features, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(targets)
        train_loss = running_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        val_logits: list[torch.Tensor] = []
        with torch.no_grad():
            for features, targets in val_loader:
                logits = model(features)
                val_loss += criterion(logits, targets).item() * len(targets)
                val_logits.append(logits)
        val_loss /= len(val_ds)
        probabilities = sigmoid(torch.cat(val_logits).numpy())
        val_macro_f1 = float(
            compute_metrics(y_val, probabilities, 0.5)["macro"]["f1"]
        )

        history["epochs"].append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1_at_0.5": round(val_macro_f1, 4),
            }
        )

        improved = val_macro_f1 > best_f1 + 1e-6
        if improved:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (epoch == 1 or epoch % 10 == 0 or improved):
            marker = " *" if improved else ""
            print(
                f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} "
                f"| val macro-F1 {val_macro_f1:.4f}{marker}"
            )

        if epochs_without_improvement >= patience:
            history["stopped_early"] = True
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    runtime = time.perf_counter() - started
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = torch.cat([model(features) for features, _ in val_loader]).numpy()
    val_probabilities = sigmoid(val_logits)
    threshold, _ = tune_threshold(y_val, val_probabilities)
    val_metrics = compute_metrics(y_val, val_probabilities, threshold)

    history.update(
        {
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "best_val_macro_f1": round(best_f1, 4),
            "runtime_seconds": round(runtime, 2),
            "tuned_threshold": threshold,
            "val_metrics_at_tuned_threshold": val_metrics,
        }
    )

    checkpoint_path = checkpoint_path or MODELS_DIR / "runs" / f"{tag}.pt"
    if save:
        save_checkpoint(
            checkpoint_path,
            model,
            label_order=LABEL_ORDER,
            encoder_name=ENCODER_NAME,
            training_config=config,
            metrics=val_metrics,
        )
        history["checkpoint"] = repo_relative(checkpoint_path)
        run_dir = REPORTS_DIR / "runs"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / f"{tag}.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    if verbose:
        print(
            f"\nBest epoch {best_epoch} | val macro-F1 {best_f1:.4f} "
            f"| threshold {threshold} | {runtime:.1f}s | params {count_parameters(model):,}"
        )
        print(json.dumps(val_metrics["per_label"], indent=2))

    return TrainResult(
        model=model,
        history=history,
        val_metrics=val_metrics,
        checkpoint_path=checkpoint_path,
        tag=tag,
    )


def parse_hidden_dims(value: str) -> tuple[int, ...]:
    dims = tuple(int(part) for part in value.replace(" ", "").split(",") if part)
    if not dims:
        raise argparse.ArgumentTypeError("provide at least one hidden dimension, e.g. 256,128")
    return dims


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-dims", type=parse_hidden_dims, default=(256,))
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_CONFIG["weight_decay"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["max_epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"])
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tag", help="name for the run; defaults to a config-derived slug")
    parser.add_argument("--checkpoint", type=Path, help="where to save the .pt file")
    args = parser.parse_args()

    hidden = ",".join(str(d) for d in args.hidden_dims)
    tag = args.tag or f"mlp_{hidden.replace(',', '-')}_lr{args.lr:g}"
    checkpoint = args.checkpoint
    if checkpoint is not None:
        checkpoint = Path(checkpoint)

    train_model(
        hidden_dims=args.hidden_dims,
        lr=args.lr,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        use_pos_weight=not args.no_pos_weight,
        seed=args.seed,
        tag=tag,
        checkpoint_path=checkpoint,
    )


if __name__ == "__main__":
    main()
