"""Central configuration for Book DNA.

Every path is resolved from the repository root so that every script can be run
from anywhere (``python ml/train.py`` or ``python -m ml.train``).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
DOCS_DIR = ROOT / "docs"
REPORTS_DIR = ROOT / "reports"

BOOKS_CSV = DATA_DIR / "books.csv"
LABELS_JSON = DATA_DIR / "labels.json"
DATASET_STATS_JSON = DATA_DIR / "dataset_stats.json"
FEATURED_TITLES_JSON = DATA_DIR / "featured_titles.json"

EMBEDDINGS_NPY = PROCESSED_DIR / "embeddings_minilm.npy"
EMBEDDINGS_META_JSON = PROCESSED_DIR / "embeddings_meta.json"

# The encoder is deliberately a small, fast sentence transformer so the whole
# pipeline runs on a laptop CPU.
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Maximum number of characters fed to the encoder. all-MiniLM-L6-v2 has a
# 256-token limit; ~1,200 characters is a deliberate, documented truncation.
MAX_DESCRIPTION_CHARS = 1_200
MIN_SUMMARY_WORDS = 100
TARGET_PER_LABEL = 80
NEGATIVES = 90
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_ORDER = ("train", "val", "test")
SEED = 42

# Human-readable label definitions. The source genres are Freebase genre names
# shipped with the CMU Book Summary Dataset. Multi-label: a book can have any
# number of these labels.
LABELS: dict[str, dict[str, object]] = {
    "fantasy": {
        "name": "Fantasy",
        "blurb": "Magic, imagined worlds, mythic quests and the supernatural.",
        "genres": [
            "Fantasy",
            "High fantasy",
            "Dark fantasy",
            "Urban fantasy",
            "Comic fantasy",
            "Contemporary fantasy",
            "Heroic fantasy",
            "Historical fantasy",
            "Juvenile fantasy",
            "Low fantasy",
            "Fairytale fantasy",
            "Sword and sorcery",
            "Fantasy of manners",
            "Science fantasy",
            "Bangsian fantasy",
        ],
    },
    "science_fiction": {
        "name": "Science fiction",
        "blurb": "Futures, technology, space and speculative science.",
        "genres": [
            "Science Fiction",
            "Hard science fiction",
            "Soft science fiction",
            "Military science fiction",
            "Space opera",
            "Cyberpunk",
            "Postcyberpunk",
            "Biopunk",
            "Scientific romance",
            "Feminist science fiction",
            "Comic science fiction",
            "Science fantasy",
            "Steampunk",
        ],
    },
    "romance": {
        "name": "Romance",
        "blurb": "Love, courtship and emotionally driven relationships.",
        "genres": [
            "Romance novel",
            "Paranormal romance",
            "Historical romance",
            "Regency romance",
            "Romantic comedy",
            "Colonial United States romance",
            "Georgian romance",
        ],
    },
    "mystery_crime": {
        "name": "Mystery & crime",
        "blurb": "Detection, secrets, investigation and criminal worlds.",
        "genres": [
            "Mystery",
            "Crime Fiction",
            "Detective fiction",
            "Whodunit",
            "Cozy",
            "Hardboiled",
            "Police procedural",
            "Locked room mystery",
        ],
    },
    "horror": {
        "name": "Horror",
        "blurb": "Dread, monsters, gothic atmosphere and the uncanny.",
        "genres": [
            "Horror",
            "Gothic fiction",
            "Ghost story",
            "Vampire fiction",
            "Supernatural",
            "Zombie",
            "Zombies in popular culture",
            "American Gothic Fiction",
        ],
    },
    "historical": {
        "name": "Historical",
        "blurb": "Stories anchored in a specific past era or real events.",
        "genres": [
            "Historical novel",
            "Historical fiction",
            "Alternate history",
            "Historical fantasy",
            "Historical romance",
        ],
    },
    "dystopian": {
        "name": "Dystopian",
        "blurb": "Oppressive societies, collapse and survival after the end.",
        "genres": [
            "Dystopia",
            "Utopian and dystopian fiction",
            "Apocalyptic and post-apocalyptic fiction",
            "Post-holocaust",
        ],
    },
    "adventure": {
        "name": "Adventure",
        "blurb": "Journeys, danger, exploration and physical stakes.",
        "genres": [
            "Adventure novel",
            "Adventure",
            "Sea story",
            "Naval adventure",
            "Lost World",
            "Robinsonade",
            "Picaresque novel",
        ],
    },
}

LABEL_ORDER = list(LABELS)


def repo_relative(path: Path) -> str:
    """Return a forward-slash path relative to the repository root when possible.

    Reports are committed to the repository, so they must never leak the
    absolute directory of whoever generated them.
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()

# Genre names that are too generic to be useful as targets.
GENERIC_GENRES = {"Fiction", "Speculative fiction", "Novel", "Children's literature", "Young adult literature"}

# Default training hyperparameters. Overridden by CLI flags / experiment grids.
DEFAULT_CONFIG = {
    "hidden_dims": [256],
    "dropout": 0.3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "max_epochs": 150,
    "patience": 25,
    "use_pos_weight": True,
    "seed": SEED,
}
