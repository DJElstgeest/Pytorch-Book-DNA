"""Check which curated titles exist in the prepared pool, with their labels."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.prepare_data import assign_labels, parse_rows
from ml.config import RAW_DIR


def title_key(value: str) -> str:
    value = value.casefold()
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        value = value.replace(old, new)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"^(the|a|an) ", "", value)
    return value


def main() -> None:
    raw = RAW_DIR / "booksummaries" / "booksummaries.txt"
    books = parse_rows(raw)
    assign_labels(books)
    by_key: dict[str, list] = {}
    for book in books:
        by_key.setdefault(title_key(book.title), []).append(book)

    candidates = json.loads(Path("data/featured_titles.json").read_text(encoding="utf-8"))
    seen = set()
    found = 0
    for candidate in candidates:
        key = title_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        matches = by_key.get(key, [])
        if not matches:
            matches = [
                book
                for other_key, values in by_key.items()
                if other_key.startswith(key + ":")
                for book in values
            ]
        matches = [b for b in matches if b.labels]
        if not matches:
            print(f"MISSING  {candidate}")
            continue
        found += 1
        for b in matches[:3]:
            print(f"OK       {candidate:48s} -> {b.title} / {b.author or '?'} | {', '.join(b.labels)}")
    print(f"\nFound {found}/{len(seen)} curated titles with labels")


if __name__ == "__main__":
    main()
