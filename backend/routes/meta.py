"""Metadata and health endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.deps import get_store
from backend.schemas import HealthResponse
from backend.services.store import ArtifactStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["meta"])


@router.get("/meta")
def get_meta(store: ArtifactStore = Depends(get_store)) -> dict:
    return store.meta_payload()


@router.get("/health", response_model=HealthResponse)
def health(store: ArtifactStore = Depends(get_store)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        books=len(store.books),
        encoder_loaded=store.encoder_loaded,
    )


@router.get("/model")
def get_model_card(store: ArtifactStore = Depends(get_store)) -> dict:
    meta = store.meta
    return {
        "deployed_model": meta.get("deployed_model"),
        "architecture": meta.get("architecture"),
        "parameters": meta.get("parameters"),
        "training_config": meta.get("training_config"),
        "decision_threshold": meta.get("decision_threshold"),
        "encoder": meta.get("encoder_name"),
        "test_metrics": meta.get("test_metrics"),
        "comparison": meta.get("comparison", []),
    }


@router.get("/labels")
def get_labels(store: ArtifactStore = Depends(get_store)) -> dict:
    return {"labels": store.labels, "order": store.label_ids}


@router.get("/debug/encoder")
def warm_encoder(store: ArtifactStore = Depends(get_store)) -> dict:
    """Optional warm-up endpoint; the UI calls /analyze directly."""
    try:
        store.warm_encoder()
    except Exception as error:  # pragma: no cover - network dependent
        logger.exception("Could not load sentence encoder")
        raise HTTPException(
            status_code=503,
            detail=f"Encoder unavailable: {error}",
        ) from error
    return {"status": "ok", "encoder_loaded": store.encoder_loaded}
