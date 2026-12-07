"""Build the Book DNA dataset from the CMU Book Summary Dataset.

The raw dataset is a tab-separated file with one book per row:

    Wikipedia id | Freebase id | title | author | date | genres (dict) | summary

We turn Freebase genres into eight multi-label targets, keep books with a
usable plot summary, sample a balanced-but-realistic subset, and create
train/validation/test splits with iterative stratification.

Usage:
    python ml/prepare_data.py
    python ml/prepare_data.py --force-download
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import sys
import tarfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import (
    BOOKS_CSV,
    DATASET_STATS_JSON,
    FEATURED_TITLES_JSON,
    GENERIC_GENRES,
    LABELS,
    LABEL_ORDER,
    LABELS_JSON,
    MIN_SUMMARY_WORDS,
    NEGATIVES,
    RAW_DIR,
    SEED,
    SPLIT_ORDER,
    SPLIT_RATIOS,
    TARGET_PER_LABEL,
)

DATASET_URL = "http://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz"
DATASET_NAME = "CMU Book Summary Dataset"
DATASET_LICENSE = "Creative Commons Attribution-ShareAlike (Wikipedia text)"


@dataclass
class Book:
    wikipedia_id: str
    freebase_id: str
    title: str
    author: str
    year: str
    genres: list[str]
    summary: str
    labels: list[str] = field(default_factory=list)
    id: str = ""
    description: str = ""
    featured: bool = False


def title_key(value: str) -> str:
    """Normalise a title for matching against the curated featured list."""
    value = value.casefold()
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        value = value.replace(old, new)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^(the|a|an) ", "", value)
    value = value.lstrip("'\"")
    return value


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value[:60] or "book"


def make_id(title: str, author: str, freebase_id: str) -> str:
    digest = hashlib.sha1(f"{title}|{author}|{freebase_id}".encode()).hexdigest()[:8]
    return f"{slugify(title)}-{digest}"


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def truncate_description(text: str, max_chars: int) -> str:
    """Cut at a sentence boundary so the encoder sees coherent text."""
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
    if cut < max_chars * 0.55:
        cut = window.rfind(" ")
    return window[: cut + 1].strip()


def download_dataset(force: bool = False) -> Path:
    raw_dir = RAW_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "booksummaries.tar.gz"
    extracted = raw_dir / "booksummaries" / "booksummaries.txt"

    if force or not archive.exists():
        print(f"Downloading {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, archive)
        print(f"Saved {archive.stat().st_size / 1e6:.1f} MB")

    if force or not extracted.exists():
        print("Extracting ...")
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(raw_dir, filter="data")

    if not extracted.exists():
        raise FileNotFoundError(f"Expected {extracted}; check the archive layout.")
    return extracted


def parse_rows(path: Path) -> list[Book]:
    books: list[Book] = []
    skipped = Counter()

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 7:
                skipped["malformed"] += 1
                continue
            wikipedia_id, freebase_id, title, author, date, genres_raw, summary = parts

            try:
                genre_dict = ast.literal_eval(genres_raw) if genres_raw.strip() else {}
                genres = [str(g) for g in genre_dict.values()]
            except (ValueError, SyntaxError):
                skipped["bad_genres"] += 1
                continue

            title = normalize_whitespace(title)
            summary = normalize_whitespace(summary)
            if not title or not summary:
                skipped["empty"] += 1
                continue
            if "(disambiguation)" in title.lower() or re.search(
                r"\b(may|can) refer to\b", summary[:300], flags=re.I
            ):
                skipped["disambiguation"] += 1
                continue
            if len(summary.split()) < MIN_SUMMARY_WORDS:
                skipped["short_summary"] += 1
                continue

            year_match = re.match(r"(\d{4})", date or "")
            books.append(
                Book(
                    wikipedia_id=wikipedia_id,
                    freebase_id=freebase_id,
                    title=title,
                    author=normalize_whitespace(author),
                    year=year_match.group(1) if year_match else "",
                    genres=genres,
                    summary=summary,
                )
            )

    print(f"Parsed {len(books):,} usable summaries (skipped: {dict(skipped)})")
    return books


def assign_labels(books: list[Book]) -> None:
    """Map Freebase genre names onto our eight labels and de-duplicate books."""
    genre_to_labels: dict[str, list[str]] = defaultdict(list)
    for label, meta in LABELS.items():
        for genre in meta["genres"]:
            genre_to_labels[genre].append(label)

    seen: dict[tuple[str, str], Book] = {}
    for book in books:
        labels = sorted({lab for g in book.genres for lab in genre_to_labels.get(g, [])})
        book.labels = labels
        book.id = make_id(book.title, book.author, book.freebase_id)
        book.description = truncate_description(book.summary, 1_200)

        key = (book.title.lower(), book.author.lower())
        existing = seen.get(key)
        if existing is None or len(book.summary) > len(existing.summary):
            seen[key] = book

    books[:] = list(seen.values())
    labelled = sum(1 for b in books if b.labels)
    print(f"After de-duplication: {len(books):,} books; {labelled:,} have at least one label")


def sample_books(books: list[Book], seed: int = SEED) -> list[Book]:
    """Oversample rare labels, then add unlabelled books as hard negatives."""
    rng = random.Random(seed)
    by_label: dict[str, list[Book]] = defaultdict(list)
    for book in books:
        for label in book.labels:
            by_label[label].append(book)

    selected: dict[str, Book] = {}
    for label in LABEL_ORDER:
        candidates = by_label.get(label, [])[:]
        rng.shuffle(candidates)
        if len(candidates) < TARGET_PER_LABEL:
            print(f"  note: only {len(candidates)} candidates for '{label}'")
        for book in candidates[:TARGET_PER_LABEL]:
            selected[book.id] = book

    # Books with no mapped label are useful negatives: the model should learn
    # to predict an empty label set for them.
    negatives = [b for b in books if not b.labels]
    rng.shuffle(negatives)
    for book in negatives[:NEGATIVES]:
        selected[book.id] = book

    # Add a small random slice so the sample is not purely label-driven.
    extras = [b for b in books if b.id not in selected and b.labels]
    rng.shuffle(extras)
    for book in extras[:40]:
        selected[book.id] = book

    result = list(selected.values())
    rng.shuffle(result)
    print(f"Sampled {len(result)} books ({len(negatives[:NEGATIVES])} all-negative)")
    return result


def load_featured_titles() -> list[str]:
    if not FEATURED_TITLES_JSON.exists():
        return []
    return json.loads(FEATURED_TITLES_JSON.read_text(encoding="utf-8"))


def add_featured_books(pool: list[Book], selected: list[Book]) -> list[Book]:
    """Guarantee a recognisable demo shelf without hand-labelling anything.

    The curated list only changes *which* books are in the catalogue; labels
    still come from the same Freebase genre mapping. One book is chosen per
    curated title (most labels, then longest summary) to avoid duplicates.
    """
    wanted = {title_key(title) for title in load_featured_titles()}
    if not wanted:
        return selected

    def is_featured_key(key: str) -> bool:
        return key in wanted or any(key.startswith(f"{wanted_key}:") for wanted_key in wanted)

    for book in selected:
        if is_featured_key(title_key(book.title)):
            book.featured = True

    selected_ids = {book.id for book in selected}
    by_key: dict[str, list[Book]] = defaultdict(list)
    for book in pool:
        if book.labels:
            by_key[title_key(book.title)].append(book)

    added = 0
    for candidate in sorted(wanted):
        already = any(
            title_key(book.title) == candidate
            or title_key(book.title).startswith(candidate + ":")
            for book in selected
        )
        if already:
            continue
        matches = by_key.get(candidate, [])
        if not matches:
            matches = [
                book
                for key, values in by_key.items()
                if key.startswith(candidate + ":")
                for book in values
            ]
        if not matches:
            continue
        best = max(matches, key=lambda book: (len(book.labels), len(book.summary)))
        if best.id in selected_ids:
            continue
        best.featured = True
        selected.append(best)
        selected_ids.add(best.id)
        added += 1

    featured_count = sum(1 for book in selected if book.featured)
    print(f"Added {added} curated books; {featured_count} featured titles in catalogue")
    return selected


def iterative_split(books: list[Book], seed: int = SEED) -> dict[str, str]:
    """Multi-label stratified split (iterative stratification).

    Rare labels are assigned first so that every split gets a fair share of
    them, which matters for macro-F1 on small datasets.
    """
    rng = random.Random(seed)
    id_to_book = {b.id: b for b in books}
    remaining = set(id_to_book)
    label_to_ids: dict[str, set[str]] = defaultdict(set)
    for book in books:
        for label in book.labels:
            label_to_ids[label].add(book.id)

    counts = {split: Counter() for split in SPLIT_ORDER}
    total = {split: SPLIT_RATIOS[split] * len(books) for split in SPLIT_ORDER}
    assignment: dict[str, str] = {}

    while remaining:
        active = [(lab, len(ids & remaining)) for lab, ids in label_to_ids.items() if ids & remaining]
        if active:
            label = min(active, key=lambda item: item[1])[0]
            candidates = sorted(label_to_ids[label] & remaining)
        else:
            candidates = sorted(remaining)

        rng.shuffle(candidates)
        for book_id in candidates:
            if book_id not in remaining:
                continue
            # Pick the split that is furthest below its target for this label.
            split = min(
                SPLIT_ORDER,
                key=lambda s: (counts[s][label] + 1) / max(total[s], 1e-9)
                if label
                else abs(counts[s].total() - total[s]),
            )
            assignment[book_id] = split
            book = id_to_book[book_id]
            for lab in book.labels:
                counts[split][lab] += 1
            counts[split]["__books__"] += 1
            remaining.remove(book_id)

    return assignment


def build_stats(books: list[Book], splits: dict[str, str], parsed_rows: int) -> dict:
    per_split = {split: {"books": 0, "labels": Counter()} for split in SPLIT_ORDER}
    for book in books:
        split = splits[book.id]
        per_split[split]["books"] += 1
        for label in book.labels:
            per_split[split]["labels"][label] += 1

    word_counts = sorted(len(b.description.split()) for b in books)
    return {
        "dataset": DATASET_NAME,
        "license": DATASET_LICENSE,
        "raw_rows": parsed_rows,
        "books": len(books),
        "labelled_books": sum(1 for b in books if b.labels),
        "unlabelled_books": sum(1 for b in books if not b.labels),
        "featured_books": sum(1 for b in books if b.featured),
        "avg_labels_per_book": round(sum(len(b.labels) for b in books) / len(books), 3),
        "label_counts": dict(Counter(label for b in books for label in b.labels)),
        "splits": {
            split: {
                "books": per_split[split]["books"],
                "label_counts": dict(per_split[split]["labels"]),
            }
            for split in SPLIT_ORDER
        },
        "description_words": {
            "median": word_counts[len(word_counts) // 2],
            "p90": word_counts[int(len(word_counts) * 0.9)],
            "max": word_counts[-1],
        },
        "max_description_chars": 1_200,
    }


def write_books(books: list[Book], splits: dict[str, str]) -> None:
    BOOKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "title",
        "author",
        "year",
        "description",
        "labels",
        "split",
        "featured",
        "source_url",
        "wikipedia_id",
        "freebase_id",
        "freebase_genres",
    ]
    with BOOKS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for book in sorted(books, key=lambda b: b.title.lower()):
            writer.writerow(
                {
                    "id": book.id,
                    "title": book.title,
                    "author": book.author,
                    "year": book.year,
                    "description": book.description,
                    "labels": "|".join(book.labels),
                    "split": splits[book.id],
                    "featured": "true" if book.featured else "false",
                    "source_url": f"https://en.wikipedia.org/?curid={book.wikipedia_id}",
                    "wikipedia_id": book.wikipedia_id,
                    "freebase_id": book.freebase_id,
                    "freebase_genres": "|".join(book.genres),
                }
            )


def write_label_metadata(books: list[Book]) -> None:
    counts = Counter(label for b in books for label in b.labels)
    payload = {
        "labels": [
            {
                "id": label,
                "name": LABELS[label]["name"],
                "blurb": LABELS[label]["blurb"],
                "source_genres": LABELS[label]["genres"],
                "count": counts.get(label, 0),
            }
            for label in LABEL_ORDER
        ],
        "note": (
            "Labels are derived from Freebase genres in the CMU Book Summary Dataset. "
            "They describe genre-level DNA, not fine-grained themes such as 'found family'. "
            "See docs/label-audit.md."
        ),
    }
    LABELS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_audit_sample(books: list[Book], seed: int = SEED, n_per_label: int = 3) -> None:
    """Write a stratified sample for manual label verification."""
    rng = random.Random(seed)
    picked: dict[str, Book] = {}
    for label in LABEL_ORDER:
        candidates = [b for b in books if label in b.labels]
        rng.shuffle(candidates)
        for book in candidates[:n_per_label]:
            picked[book.id] = book

    path = BOOKS_CSV.parent / "label_audit_sample.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "title", "author", "assigned_labels", "freebase_genres", "description_excerpt"],
            lineterminator="\n",
        )
        writer.writeheader()
        for book in sorted(picked.values(), key=lambda b: b.title.lower()):
            writer.writerow(
                {
                    "id": book.id,
                    "title": book.title,
                    "author": book.author,
                    "assigned_labels": "|".join(book.labels),
                    "freebase_genres": "|".join(book.genres),
                    "description_excerpt": book.description[:600],
                }
            )
    print(f"Wrote manual audit sample ({len(picked)} books) to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-download", action="store_true", help="re-download and re-extract")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    raw_path = download_dataset(force=args.force_download)
    books = parse_rows(raw_path)
    parsed_rows = len(books)
    assign_labels(books)
    pool = books
    selected = sample_books(pool, seed=args.seed)
    books = add_featured_books(pool, selected)
    splits = iterative_split(books, seed=args.seed)
    stats = build_stats(books, splits, parsed_rows)

    write_books(books, splits)
    write_label_metadata(books)
    write_audit_sample(books, seed=args.seed)
    DATASET_STATS_JSON.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {len(books)} books to {BOOKS_CSV}")
    print("Split sizes:", {s: stats["splits"][s]["books"] for s in SPLIT_ORDER})
    print("Label counts:", stats["label_counts"])
    print("Per-split label counts:")
    for split in SPLIT_ORDER:
        print(f"  {split:5s}", stats["splits"][split]["label_counts"])


if __name__ == "__main__":
    main()
