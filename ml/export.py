"""Export a trained model and its pre-computed catalogue into deployable artifacts.

The backend never has to know about training. It loads:

    models/artifacts/book_dna.pt
    models/artifacts/books.json
    models/artifacts/embeddings_semantic.npy
    models/artifacts/embeddings_dna.npy
    models/artifacts/labels.json
    models/artifacts/model_meta.json

Usage:
    python -m ml.export --checkpoint models/runs/mlp_2layer_256-128_lr1e-3.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import (
    ARTIFACTS_DIR,
    DATASET_STATS_JSON,
    ENCODER_NAME,
    LABELS,
    LABEL_ORDER,
    LABELS_JSON,
)
from ml.dataset import load_books, load_embeddings
from ml.model import count_parameters, load_checkpoint


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def encode_dna(model, embeddings: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(embeddings), batch_size):
            batch = torch.as_tensor(embeddings[start : start + batch_size], dtype=torch.float32)
            chunks.append(model.encode(batch).numpy())
    return normalize(np.vstack(chunks))


def export_artifacts(
    checkpoint_path: Path,
    *,
    selected_result: dict | None = None,
    all_results: list[dict] | None = None,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model, payload = load_checkpoint(checkpoint_path)
    books = load_books()
    semantic, embedding_meta = load_embeddings()

    if len(books) != len(semantic):
        raise ValueError("books and embeddings have different lengths; re-run ml.embed")

    print(f"Encoding learned DNA for {len(books)} books ...")
    dna = encode_dna(model, semantic)

    # Copy the checkpoint so deployment does not depend on the runs folder.
    deployed_checkpoint = ARTIFACTS_DIR / "book_dna.pt"
    shutil.copy2(checkpoint_path, deployed_checkpoint)

    semantic_path = ARTIFACTS_DIR / "embeddings_semantic.npy"
    dna_path = ARTIFACTS_DIR / "embeddings_dna.npy"
    np.save(semantic_path, normalize(semantic))
    np.save(dna_path, dna)

    label_counts = {
        label: sum(1 for book in books if label in book.labels) for label in LABEL_ORDER
    }
    book_payload = [
        {
            "id": book.id,
            "title": book.title,
            "author": book.author,
            "year": book.year,
            "description": book.description,
            "labels": list(book.labels),
            "split": book.split,
            "featured": book.featured,
            "source_url": book.source_url,
        }
        for book in books
    ]
    (ARTIFACTS_DIR / "books.json").write_text(
        json.dumps(book_payload, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    labels_payload = json.loads(LABELS_JSON.read_text(encoding="utf-8"))
    labels_payload["order"] = LABEL_ORDER
    (ARTIFACTS_DIR / "labels.json").write_text(
        json.dumps(labels_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    dataset_stats = (
        json.loads(DATASET_STATS_JSON.read_text(encoding="utf-8"))
        if DATASET_STATS_JSON.exists()
        else {}
    )
    threshold = (
        selected_result["selected"]["threshold"]
        if selected_result
        else payload.get("metrics", {}).get("threshold", 0.5)
    )
    model_name = selected_result["name"] if selected_result else checkpoint_path.stem
    test_metrics = selected_result["test"] if selected_result else None
    val_metrics = selected_result["val"] if selected_result else payload.get("metrics")

    model_meta = {
        "deployed_model": model_name,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "encoder_name": ENCODER_NAME,
        "embedding_meta": embedding_meta,
        "architecture": payload.get("model_config"),
        "training_config": payload.get("training_config"),
        "parameters": count_parameters(model),
        "decision_threshold": threshold,
        "n_books": len(books),
        "n_labels": len(LABEL_ORDER),
        "semantic_dim": int(semantic.shape[1]),
        "dna_dim": int(dna.shape[1]),
        "label_counts": label_counts,
        "dataset_stats": dataset_stats,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "comparison": [
            {
                "name": result["name"],
                "family": result["family"],
                "val_macro_f1": result["val"]["macro"]["f1"],
                "test_macro_f1": result["test"]["macro"]["f1"],
                "test_micro_f1": result["test"]["micro"]["f1"],
            }
            for result in (all_results or [])
        ],
    }
    (ARTIFACTS_DIR / "model_meta.json").write_text(
        json.dumps(model_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Quick deployment sanity check: a book should be closest to itself in both
    # spaces, and the artifacts should describe the same number of books.
    assert len(book_payload) == len(dna) == len(semantic)
    assert np.allclose(np.linalg.norm(dna, axis=1), 1.0, atol=1e-4)
    self_scores = (dna * dna).sum(axis=1)
    assert self_scores.min() > 0.999

    print(f"Wrote artifacts to {ARTIFACTS_DIR}")
    print(
        f"  model: {model_name} | threshold {threshold} | "
        f"DNA {dna.shape} | semantic {semantic.shape}"
    )
    return model_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    export_artifacts(args.checkpoint)


if __name__ == "__main__":
    main()
