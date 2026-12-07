"""Load model artifacts once and expose the inference operations the API needs."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch

from backend.config import ARTIFACTS_DIR
from ml.metrics import sigmoid
from ml.model import load_checkpoint

MODES = {
    "hybrid": {
        "name": "Hybrid",
        "description": "75% description meaning + 25% learned book DNA. The default.",
        "weights": {"semantic": 0.75, "dna": 0.25},
    },
    "semantic": {
        "name": "Semantic",
        "description": "Cosine similarity between frozen MiniLM description embeddings.",
        "weights": {"semantic": 1.0, "dna": 0.0},
    },
    "dna": {
        "name": "Learned DNA",
        "description": "Cosine similarity in the 128-d representation learned by the classifier.",
        "weights": {"semantic": 0.0, "dna": 1.0},
    },
}


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class ArtifactStore:
    """In-memory catalogue, embeddings and trained model.

    The catalogue space is tiny (~850 books), so we can pre-compute the full
    similarity matrices at startup. A real catalogue would use an approximate
    nearest-neighbour index (FAISS / pgvector); the interface would not change.
    """

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        required = ["books.json", "labels.json", "model_meta.json", "book_dna.pt"]
        missing = [name for name in required if not (self.artifacts_dir / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing artifacts in {self.artifacts_dir}: {', '.join(missing)}. "
                "Run `python -m ml.experiments` to create them."
            )

        self.books: list[dict] = json.loads(
            (self.artifacts_dir / "books.json").read_text(encoding="utf-8")
        )
        self.labels: list[dict] = json.loads(
            (self.artifacts_dir / "labels.json").read_text(encoding="utf-8")
        )["labels"]
        self.meta: dict = json.loads(
            (self.artifacts_dir / "model_meta.json").read_text(encoding="utf-8")
        )
        self.label_ids = [item["id"] for item in self.labels]
        self.label_by_id = {item["id"]: item for item in self.labels}
        self.label_index = {label: i for i, label in enumerate(self.label_ids)}
        self.book_index = {book["id"]: i for i, book in enumerate(self.books)}

        self.semantic = np.load(self.artifacts_dir / "embeddings_semantic.npy")
        self.dna = np.load(self.artifacts_dir / "embeddings_dna.npy")
        if len(self.semantic) != len(self.books) or len(self.dna) != len(self.books):
            raise ValueError("Embedding row count does not match books.json")

        self.model, self.checkpoint = load_checkpoint(self.artifacts_dir / "book_dna.pt")
        self.threshold = float(self.meta["decision_threshold"])

        with torch.no_grad():
            logits = self.model(torch.as_tensor(self.semantic, dtype=torch.float32))
        self.probabilities = sigmoid(logits.numpy())
        self.predicted = self.probabilities >= self.threshold

        self._semantic_scores = self.semantic @ self.semantic.T
        self._dna_scores = self.dna @ self.dna.T
        self._hybrid_scores = 0.75 * self._semantic_scores + 0.25 * self._dna_scores
        self._score_matrices = {
            "hybrid": self._hybrid_scores,
            "semantic": self._semantic_scores,
            "dna": self._dna_scores,
        }

        self._encoder = None
        self._encoder_lock = threading.Lock()
        self._encoder_error: str | None = None

    # ------------------------------------------------------------------ books
    def _top_labels(self, index: int, limit: int = 3) -> list[dict]:
        probabilities = self.probabilities[index]
        order = np.argsort(-probabilities)
        return [
            {
                "id": self.label_ids[i],
                "name": self.label_by_id[self.label_ids[i]]["name"],
                "probability": round(float(probabilities[i]), 4),
            }
            for i in order
            if probabilities[i] >= self.threshold
        ][:limit]

    def book_summary(self, index: int) -> dict:
        book = self.books[index]
        return {
            "id": book["id"],
            "title": book["title"],
            "author": book["author"],
            "year": book["year"],
            "description": book["description"],
            "labels": book["labels"],
            "featured": book["featured"],
            "source_url": book["source_url"],
            "split": book.get("split"),
            "top_labels": self._top_labels(index),
            "predicted": [label for label in self.label_ids if self.predicted[index, self.label_index[label]]],
        }

    def dna_payload(self, index: int) -> dict:
        probabilities = self.probabilities[index]
        order = np.argsort(-probabilities)
        labels = [
            {
                "id": self.label_ids[i],
                "name": self.label_by_id[self.label_ids[i]]["name"],
                "blurb": self.label_by_id[self.label_ids[i]]["blurb"],
                "probability": round(float(probabilities[i]), 4),
                "predicted": bool(probabilities[i] >= self.threshold),
            }
            for i in order
        ]
        return {
            "threshold": self.threshold,
            "labels": labels,
            "top": [label for label in labels if label["predicted"]][:3],
        }

    def get_book(self, book_id: str) -> dict | None:
        index = self.book_index.get(book_id)
        if index is None:
            return None
        book = self.book_summary(index)
        book["dna"] = self.dna_payload(index)
        book["dataset_labels"] = [
            {
                "id": label,
                "name": self.label_by_id.get(label, {}).get("name", label),
            }
            for label in self.label_ids
            if label in self.books[index]["labels"]
        ]
        return book

    def list_books(
        self,
        *,
        query: str = "",
        label: str | None = None,
        featured: bool | None = None,
        sort: str = "title",
        limit: int = 24,
        offset: int = 0,
    ) -> dict:
        query = query.strip().casefold()
        label = label or None

        matches = []
        for index, book in enumerate(self.books):
            if query and query not in book["title"].casefold() and query not in book["author"].casefold():
                continue
            if label and label not in book["labels"]:
                continue
            if featured is not None and bool(book["featured"]) != featured:
                continue
            matches.append(index)

        if sort == "featured":
            matches.sort(key=lambda i: (not self.books[i]["featured"], self.books[i]["title"].casefold()))
        elif sort == "year":
            matches.sort(key=lambda i: (self.books[i]["year"] or "9999", self.books[i]["title"].casefold()))
        else:
            matches.sort(key=lambda i: self.books[i]["title"].casefold())

        limit = max(1, min(limit, 100))
        offset = max(0, offset)
        page = matches[offset : offset + limit]
        return {
            "total": len(matches),
            "limit": limit,
            "offset": offset,
            "items": [self.book_summary(index) for index in page],
        }

    # --------------------------------------------------------------- similarity
    def _shared_labels(self, a: int, b: int) -> list[str]:
        labels_a = set(self.books[a]["labels"])
        labels_b = set(self.books[b]["labels"])
        return [
            self.label_by_id[label]["name"]
            for label in self.label_ids
            if label in labels_a and label in labels_b
        ]

    def _shared_predictions(self, a: int, b: int) -> list[str]:
        return [
            self.label_by_id[label]["name"]
            for label in self.label_ids
            if self.predicted[a, self.label_index[label]] and self.predicted[b, self.label_index[label]]
        ]

    def similar(self, index: int, *, limit: int = 5, mode: str = "hybrid") -> dict:
        mode = mode if mode in self._score_matrices else "hybrid"
        scores = self._score_matrices[mode][index]
        order = np.argsort(-scores)
        items = []
        for other in order:
            if int(other) == index:
                continue
            shared = self._shared_labels(index, other)
            shared_predictions = self._shared_predictions(index, other)
            score = float(scores[other])
            semantic_score = float(self._semantic_scores[index, other])
            dna_score = float(self._dna_scores[index, other])

            if shared:
                explanation = f"Both carry the catalogue tags {', '.join(shared)}."
            elif shared_predictions:
                explanation = f"The model detects {', '.join(shared_predictions)} in both."
            else:
                explanation = (
                    "No shared top-level tag: a cross-genre match driven by the description."
                )

            items.append(
                {
                    "book": self.book_summary(int(other)),
                    "score": round(score, 4),
                    "semantic_score": round(semantic_score, 4),
                    "dna_score": round(dna_score, 4),
                    "shared_labels": shared,
                    "shared_predictions": shared_predictions,
                    "explanation": explanation,
                }
            )
            if len(items) >= max(1, min(limit, 20)):
                break

        return {
            "book_id": self.books[index]["id"],
            "mode": mode,
            "mode_description": MODES[mode]["description"],
            "threshold": self.threshold,
            "items": items,
        }

    # ------------------------------------------------------------- free text
    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        with self._encoder_lock:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer

                try:
                    self._encoder = SentenceTransformer(
                        self.meta["encoder_name"], device="cpu"
                    )
                except Exception as error:  # pragma: no cover - network dependent
                    self._encoder_error = str(error)
                    raise
        return self._encoder

    @property
    def encoder_loaded(self) -> bool:
        return self._encoder is not None

    def warm_encoder(self) -> None:
        self._get_encoder()

    def analyze_text(self, text: str, *, limit: int = 5) -> dict:
        encoder = self._get_encoder()
        semantic = encoder.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True
        )[0].astype(np.float32)
        with torch.no_grad():
            tensor = torch.as_tensor(semantic[None, :], dtype=torch.float32)
            logits = self.model(tensor)
            dna = self.model.encode(tensor).numpy()[0]
        dna = (dna / max(float(np.linalg.norm(dna)), 1e-9)).astype(np.float32)
        probabilities = sigmoid(logits.numpy())[0]
        predicted = probabilities >= self.threshold

        scores = 0.75 * (self.semantic @ semantic) + 0.25 * (self.dna @ dna)
        order = np.argsort(-scores)
        items = []
        for other in order[: max(1, min(limit, 20))]:
            index = int(other)
            shared = [
                self.label_by_id[label]["name"]
                for label in self.label_ids
                if predicted[self.label_index[label]]
                and self.predicted[index, self.label_index[label]]
            ]
            items.append(
                {
                    "book": self.book_summary(index),
                    "score": round(float(scores[index]), 4),
                    "semantic_score": round(float(self.semantic[index] @ semantic), 4),
                    "dna_score": round(float(self.dna[index] @ dna), 4),
                    "shared_labels": [],
                    "shared_predictions": shared,
                    "explanation": (
                        f"The model detects {', '.join(shared)} in both."
                        if shared
                        else "No shared predicted characteristic; matched by description meaning."
                    ),
                }
            )

        order_labels = np.argsort(-probabilities)
        labels = [
            {
                "id": self.label_ids[i],
                "name": self.label_by_id[self.label_ids[i]]["name"],
                "blurb": self.label_by_id[self.label_ids[i]]["blurb"],
                "probability": round(float(probabilities[i]), 4),
                "predicted": bool(probabilities[i] >= self.threshold),
            }
            for i in order_labels
        ]
        return {
            "threshold": self.threshold,
            "labels": labels,
            "top": [label for label in labels if label["predicted"]][:3],
            "similar": items,
            "encoder_loaded": True,
        }

    # -------------------------------------------------------------------- meta
    def meta_payload(self) -> dict:
        architecture = self.meta.get("architecture") or {}
        hidden = architecture.get("hidden_dims") or []
        layer_sizes = [self.meta.get("semantic_dim", 384), *hidden, self.meta.get("n_labels", 8)]
        test_metrics = self.meta.get("test_metrics") or {}

        return {
            "name": "Book DNA",
            "books": len(self.books),
            "labels": self.labels,
            "label_order": self.label_ids,
            "modes": [
                {"id": mode, "name": value["name"], "description": value["description"]}
                for mode, value in MODES.items()
            ],
            "model": {
                "name": self.meta.get("deployed_model"),
                "architecture": " → ".join(str(size) for size in layer_sizes),
                "parameters": self.meta.get("parameters"),
                "encoder": self.meta.get("encoder_name"),
                "threshold": self.threshold,
                "semantic_dim": self.meta.get("semantic_dim"),
                "dna_dim": self.meta.get("dna_dim"),
                "test_macro_f1": (test_metrics.get("macro") or {}).get("f1"),
                "test_micro_f1": (test_metrics.get("micro") or {}).get("f1"),
                "test_map": test_metrics.get("macro_average_precision"),
                "test_exact_match": test_metrics.get("exact_match"),
                "comparison": self.meta.get("comparison", []),
            },
            "dataset": {
                "name": (self.meta.get("dataset_stats") or {}).get("dataset"),
                "license": (self.meta.get("dataset_stats") or {}).get("license"),
                "featured_books": sum(1 for book in self.books if book["featured"]),
                "label_counts": self.meta.get("label_counts", {}),
            },
        }
