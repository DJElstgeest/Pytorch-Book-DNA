"""Analyse an arbitrary description and find similar catalogue books."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.deps import get_store
from backend.schemas import AnalyzeRequest
from backend.services.store import ArtifactStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analysis"])


@router.post("/analyze")
def analyze(request: AnalyzeRequest, store: ArtifactStore = Depends(get_store)) -> dict:
    """Predict book DNA for free text.

    The sentence encoder is loaded lazily so the catalogue and similarity
    endpoints stay fast (and work offline) until this feature is used.
    """
    try:
        result = store.analyze_text(request.description, limit=request.limit)
    except Exception as error:  # pragma: no cover - depends on local model cache
        logger.exception("Text analysis failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "The text encoder could not be loaded. Run the ML pipeline once so "
                "all-MiniLM-L6-v2 is cached locally, then try again."
            ),
        ) from error

    return {
        "query": request.description,
        "encoder": store.meta.get("encoder_name"),
        **result,
    }
