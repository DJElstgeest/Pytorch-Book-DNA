"""Shared FastAPI dependencies."""

from __future__ import annotations

from functools import lru_cache

from backend.services.store import ArtifactStore


@lru_cache(maxsize=1)
def get_store() -> ArtifactStore:
    return ArtifactStore()
