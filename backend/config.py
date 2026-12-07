"""Backend configuration."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = Path(os.environ.get("BOOK_DNA_ARTIFACTS", ROOT / "models" / "artifacts"))
FRONTEND_DIST = Path(os.environ.get("BOOK_DNA_FRONTEND", ROOT / "frontend" / "dist"))

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
