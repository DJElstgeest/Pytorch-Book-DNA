"""Tests for the model, metrics and committed deployment artifacts."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ml.config import (
    ARTIFACTS_DIR,
    BOOKS_CSV,
    EMBEDDINGS_META_JSON,
    EMBEDDINGS_NPY,
    LABEL_ORDER,
    LABELS_JSON,
)
from ml.dataset import BookDataset, books_fingerprint, build_target_matrix, load_books, load_embeddings
from ml.metrics import compute_metrics, sigmoid, tune_threshold
from ml.model import BookDNA, count_parameters, load_checkpoint, save_checkpoint

BOOKS_JSON = ARTIFACTS_DIR / "books.json"
SEMANTIC_NPY = ARTIFACTS_DIR / "embeddings_semantic.npy"
DNA_NPY = ARTIFACTS_DIR / "embeddings_dna.npy"
CHECKPOINT = ARTIFACTS_DIR / "book_dna.pt"
META_JSON = ARTIFACTS_DIR / "model_meta.json"

HAS_LOCAL_PIPELINE = BOOKS_CSV.exists() and EMBEDDINGS_NPY.exists() and EMBEDDINGS_META_JSON.exists()


# --------------------------------------------------------------------- model
def test_model_forward_and_encode_shapes():
    model = BookDNA(input_dim=384, n_labels=8, hidden_dims=(128,), dropout=0.3)
    features = torch.randn(5, 384)

    logits = model(features)
    dna = model.encode(features)

    assert logits.shape == (5, 8)
    assert dna.shape == (5, 128)
    assert model.embedding_dim == 128
    assert model.config() == {
        "input_dim": 384,
        "n_labels": 8,
        "hidden_dims": [128],
        "dropout": 0.3,
    }


def test_model_rejects_empty_hidden_dims():
    with pytest.raises(ValueError):
        BookDNA(input_dim=384, n_labels=8, hidden_dims=())


def test_checkpoint_round_trip(tmp_path):
    model = BookDNA(input_dim=16, n_labels=3, hidden_dims=(8,), dropout=0.0)
    path = tmp_path / "model.pt"
    save_checkpoint(
        path,
        model,
        label_order=["a", "b", "c"],
        encoder_name="fake-encoder",
        training_config={"lr": 1e-3},
        metrics={"threshold": 0.5},
    )

    restored, payload = load_checkpoint(path)
    features = torch.randn(4, 16)
    model.eval()
    restored.eval()
    with torch.no_grad():
        assert torch.allclose(model(features), restored(features))
    assert payload["label_order"] == ["a", "b", "c"]
    assert payload["encoder_name"] == "fake-encoder"
    assert payload["training_config"] == {"lr": 1e-3}


# ------------------------------------------------------------------- metrics
def test_metrics_with_perfect_predictions():
    y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=int)
    probabilities = np.array(
        [[0.9, 0.1], [0.2, 0.8], [0.7, 0.6], [0.1, 0.2]], dtype=float
    )

    metrics = compute_metrics(y_true, probabilities, 0.5, labels=["a", "b"])

    assert metrics["micro"]["f1"] == 1.0
    assert metrics["macro"]["f1"] == 1.0
    assert metrics["exact_match"] == 1.0
    assert metrics["hamming_loss"] == 0.0
    assert metrics["n_true_labels"] == 4
    assert metrics["n_predicted_labels"] == 4
    assert metrics["per_label"]["a"] == {
        "support": 2,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "average_precision": 1.0,
        "predicted_positive": 2,
    }


def test_metrics_threshold_changes_predictions():
    y_true = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], dtype=int)
    probabilities = np.array(
        [[0.9, 0.1], [0.2, 0.8], [0.55, 0.1], [0.1, 0.2]], dtype=float
    )

    low = compute_metrics(y_true, probabilities, 0.5, labels=["a", "b"])
    high = compute_metrics(y_true, probabilities, 0.75, labels=["a", "b"])

    assert low["n_predicted_labels"] == 3
    assert high["n_predicted_labels"] == 2
    # Only the borderline row 3 becomes wrong once the threshold rises.
    assert high["exact_match"] == 0.75
    assert 0.0 < high["micro"]["recall"] < low["micro"]["recall"] <= 1.0


def test_tune_threshold_returns_a_perfect_operating_point():
    y_true = np.array([[1, 0], [0, 1], [1, 1]], dtype=int)
    probabilities = np.array(
        [[0.9, 0.05], [0.1, 0.8], [0.7, 0.6]], dtype=float
    )

    threshold, score = tune_threshold(y_true, probabilities)

    assert 0.05 <= threshold <= 0.95
    assert score == 1.0
    assert (probabilities >= threshold).astype(int).tolist() == y_true.tolist()


def test_sigmoid_is_numeric_and_bounded():
    values = sigmoid(np.array([-2.0, 0.0, 2.0]))
    assert values.shape == (3,)
    assert np.all(values > 0) and np.all(values < 1)
    assert values[1] == 0.5


# --------------------------------------------------------- committed artifacts
def test_deploy_artifacts_are_consistent():
    books = json.loads(BOOKS_JSON.read_text(encoding="utf-8"))
    labels = json.loads((ARTIFACTS_DIR / "labels.json").read_text(encoding="utf-8"))
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    semantic = np.load(SEMANTIC_NPY)
    dna = np.load(DNA_NPY)

    assert len(books) == len(semantic) == len(dna) == meta["n_books"] == 857
    assert semantic.shape == (857, 384)
    assert dna.shape == (857, 128)
    assert labels["order"] == LABEL_ORDER
    assert [item["id"] for item in labels["labels"]] == LABEL_ORDER
    assert len({book["id"] for book in books}) == len(books)

    valid = set(LABEL_ORDER)
    for book in books:
        assert set(book["labels"]) <= valid
        assert book["split"] in {"train", "val", "test"}

    assert np.allclose(np.linalg.norm(semantic, axis=1), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(dna, axis=1), 1.0, atol=1e-4)
    assert meta["decision_threshold"] == 0.58
    assert meta["parameters"] == 50_312
    assert meta["test_metrics"]["macro"]["f1"] == 0.5289


def test_committed_checkpoint_matches_metadata_and_artifacts():
    model, payload = load_checkpoint(CHECKPOINT)
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    semantic = np.load(SEMANTIC_NPY)

    assert payload["label_order"] == LABEL_ORDER
    assert payload["encoder_name"] == meta["encoder_name"]
    assert model.config() == meta["architecture"]
    assert count_parameters(model) == meta["parameters"] == 50_312
    assert payload["metrics"]["threshold"] == meta["decision_threshold"]

    with torch.no_grad():
        logits = model(torch.as_tensor(semantic[:4], dtype=torch.float32))
    probabilities = sigmoid(logits.numpy())
    assert probabilities.shape == (4, 8)
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)


def test_embeddings_file_used_for_training_matches_artifacts():
    if not HAS_LOCAL_PIPELINE:
        pytest.skip("local pipeline outputs are not present; run `python -m ml.prepare_data` and `python -m ml.embed`")

    embeddings, meta = load_embeddings()
    deployed = np.load(SEMANTIC_NPY)

    assert embeddings.shape == deployed.shape == (857, 384)
    # Export L2-normalises the cached embeddings; direction must be unchanged.
    np.testing.assert_allclose(
        embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True),
        deployed,
        atol=1e-5,
    )
    assert meta["dimension"] == 384


@pytest.mark.skipif(not HAS_LOCAL_PIPELINE, reason="local pipeline outputs are not present")
def test_local_dataset_is_reproducible_and_matches_metadata():
    books = load_books()
    embeddings, embedding_meta = load_embeddings()
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))

    assert len(books) == len(embeddings) == 857
    assert embedding_meta["fingerprint"] == books_fingerprint(books)

    targets = build_target_matrix(books)
    assert targets.shape == (857, 8)
    counts = {label: int(targets[:, i].sum()) for i, label in enumerate(LABEL_ORDER)}
    assert counts == meta["label_counts"]

    split_sizes = {
        split: sum(1 for book in books if book.split == split)
        for split in ("train", "val", "test")
    }
    assert split_sizes == {"train": 610, "val": 121, "test": 126}

    dataset = BookDataset(embeddings, targets)
    assert len(dataset) == 857
    assert dataset.num_features == 384
    assert dataset.num_labels == 8
    features, target = dataset[0]
    assert features.shape == (384,)
    assert target.shape == (8,)
    assert len(labels["labels"]) == 8
