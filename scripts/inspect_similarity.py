"""Manual inspection helper: print nearest neighbours in each embedding space."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import ARTIFACTS_DIR
from ml.dataset import load_books
from ml.model import load_checkpoint


def main() -> None:
    books = load_books()
    semantic = np.load(ARTIFACTS_DIR / "embeddings_semantic.npy")
    dna = np.load(ARTIFACTS_DIR / "embeddings_dna.npy")
    model, payload = load_checkpoint(ARTIFACTS_DIR / "book_dna.pt")
    labels = payload["label_order"]
    threshold = json.loads((ARTIFACTS_DIR / "model_meta.json").read_text())["decision_threshold"]

    with torch.no_grad():
        probabilities = torch.sigmoid(model(torch.as_tensor(semantic))).numpy()

    queries = [
        "Harry Potter and the Philosopher's Stone",
        "Dune",
        "Pride and Prejudice",
        "The Shining",
        "Nineteen Eighty-Four",
    ]

    for query in queries:
        matches = [i for i, book in enumerate(books) if query.lower() in book.title.lower()]
        if not matches:
            print(f"\nNo match for {query!r}")
            continue
        index = matches[0]
        book = books[index]
        predicted = [labels[j] for j in range(len(labels)) if probabilities[index, j] >= threshold]

        print(f"\n=== {book.title} ({book.author}) ===")
        print(f"true labels: {list(book.labels)}")
        print(f"predicted:   {predicted}")

        for mode in ("semantic", "dna", "hybrid"):
            if mode == "semantic":
                scores = semantic @ semantic[index]
            elif mode == "dna":
                scores = dna @ dna[index]
            else:
                scores = 0.5 * (semantic @ semantic[index]) + 0.5 * (dna @ dna[index])

            order = np.argsort(-scores)
            print(f"  {mode:8s}", end=" ")
            shown = 0
            for neighbour in order:
                if neighbour == index:
                    continue
                other = books[neighbour]
                overlap = len(set(book.labels) & set(other.labels))
                print(f"{scores[neighbour]:.2f} {other.title} (+{overlap})", end=" | ")
                shown += 1
                if shown == 4:
                    break
            print()


if __name__ == "__main__":
    main()
