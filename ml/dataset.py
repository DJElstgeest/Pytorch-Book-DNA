"""Dataset loading and PyTorch Dataset/DataLoader utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import (
    BOOKS_CSV,
    EMBEDDINGS_META_JSON,
    EMBEDDINGS_NPY,
    LABEL_ORDER,
    SPLIT_ORDER,
)


@dataclass(frozen=True)
class BookRecord:
    id: str
    title: str
    author: str
    year: str
    description: str
    labels: tuple[str, ...]
    split: str
    featured: bool
    source_url: str
    wikipedia_id: str
    freebase_id: str
    freebase_genres: tuple[str, ...]


def load_books(path: Path = BOOKS_CSV) -> list[BookRecord]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run `python -m ml.prepare_data` first."
        )
    books: list[BookRecord] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            books.append(
                BookRecord(
                    id=row["id"],
                    title=row["title"],
                    author=row["author"],
                    year=row["year"],
                    description=row["description"],
                    labels=tuple(x for x in row["labels"].split("|") if x),
                    split=row["split"],
                    featured=row.get("featured", "false").lower() == "true",
                    source_url=row["source_url"],
                    wikipedia_id=row["wikipedia_id"],
                    freebase_id=row["freebase_id"],
                    freebase_genres=tuple(x for x in row["freebase_genres"].split("|") if x),
                )
            )
    return books


def books_fingerprint(books: list[BookRecord]) -> str:
    digest = hashlib.sha1()
    for book in books:
        digest.update(book.id.encode())
        digest.update(b"\x1f")
        digest.update(book.description.encode())
        digest.update(b"\x1e")
    return digest.hexdigest()


def load_embeddings(path: Path = EMBEDDINGS_NPY, meta_path: Path = EMBEDDINGS_META_JSON):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run `python -m ml.embed` first."
        )
    embeddings = np.load(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return embeddings, meta


def build_target_matrix(books: list[BookRecord]) -> np.ndarray:
    index = {label: i for i, label in enumerate(LABEL_ORDER)}
    targets = np.zeros((len(books), len(LABEL_ORDER)), dtype=np.float32)
    for row, book in enumerate(books):
        for label in book.labels:
            if label not in index:
                raise ValueError(f"Unknown label {label!r} in {book.id}")
            targets[row, index[label]] = 1.0
    return targets


def load_split_arrays(
    split: str,
    *,
    embeddings_path: Path = EMBEDDINGS_NPY,
    books_path: Path = BOOKS_CSV,
) -> tuple[list[BookRecord], np.ndarray, np.ndarray]:
    if split not in SPLIT_ORDER:
        raise ValueError(f"split must be one of {SPLIT_ORDER}")
    books = load_books(books_path)
    embeddings, meta = load_embeddings(embeddings_path)
    if len(books) != len(embeddings):
        raise ValueError(f"{len(books)} books but {len(embeddings)} embeddings")
    if meta.get("fingerprint") and meta["fingerprint"] != books_fingerprint(books):
        raise ValueError("Embeddings do not match books.csv. Re-run `python -m ml.embed --force`.")

    mask = np.array([book.split == split for book in books])
    selected = [book for book, keep in zip(books, mask) if keep]
    return selected, embeddings[mask], build_target_matrix(selected)


class BookDataset(Dataset):
    """A tiny dataset of frozen text embeddings and multi-label targets.

    The encoder is not part of this Dataset: embeddings are pre-computed once.
    This keeps each epoch fast and keeps the training loop easy to reason about.
    """

    def __init__(self, embeddings: np.ndarray, targets: np.ndarray):
        if len(embeddings) != len(targets):
            raise ValueError("embeddings and targets must have the same length")
        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.embeddings[index], self.targets[index]

    @property
    def num_features(self) -> int:
        return self.embeddings.shape[1]

    @property
    def num_labels(self) -> int:
        return self.targets.shape[1]
