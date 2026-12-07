"""Generate and cache sentence embeddings for every book description.

Run this once after `ml.prepare_data`; `ml.train` and `ml.experiments` reuse the
cached `.npy` file. Embeddings are L2-normalised, so a dot product is exactly
cosine similarity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import EMBEDDINGS_META_JSON, EMBEDDINGS_NPY, ENCODER_NAME, PROCESSED_DIR
from ml.dataset import books_fingerprint, load_books


def load_encoder(name: str = ENCODER_NAME, device: str = "cpu"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


def generate_embeddings(
    *,
    force: bool = False,
    batch_size: int = 32,
    device: str = "cpu",
    name: str = ENCODER_NAME,
) -> tuple[np.ndarray, dict]:
    books = load_books()
    fingerprint = books_fingerprint(books)

    if EMBEDDINGS_NPY.exists() and EMBEDDINGS_META_JSON.exists() and not force:
        meta = json.loads(EMBEDDINGS_META_JSON.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fingerprint and meta.get("encoder") == name:
            print(f"Using cached embeddings: {EMBEDDINGS_NPY} ({meta['shape']})")
            return np.load(EMBEDDINGS_NPY), meta

    print(f"Loading encoder {name} on {device} ...")
    started = time.perf_counter()
    encoder = load_encoder(name, device=device)
    dimension = encoder.get_sentence_embedding_dimension()

    texts = [book.description for book in books]
    print(f"Embedding {len(texts)} descriptions (dim={dimension}) ...")
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_NPY, embeddings)
    meta = {
        "encoder": name,
        "shape": list(embeddings.shape),
        "dimension": dimension,
        "normalized": True,
        "fingerprint": fingerprint,
        "books": len(books),
        "max_description_chars": max(len(t) for t in texts),
        "seconds": round(time.perf_counter() - started, 2),
    }
    EMBEDDINGS_META_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {embeddings.shape} to {EMBEDDINGS_NPY} in {meta['seconds']}s")
    return embeddings, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="ignore the cache")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    generate_embeddings(force=args.force, batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
