"""Book catalogue and similarity endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.deps import get_store
from backend.services.store import ArtifactStore

router = APIRouter(prefix="/books", tags=["books"])


@router.get("")
def list_books(
    query: str = "",
    label: str | None = None,
    featured: bool | None = None,
    sort: str = Query("title", pattern="^(title|featured|year)$"),
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    """Search and page through the catalogue."""
    if label is not None and label not in store.label_ids:
        raise HTTPException(status_code=400, detail=f"Unknown label: {label}")
    return store.list_books(
        query=query,
        label=label,
        featured=featured,
        sort=sort,
        limit=limit,
        offset=offset,
    )


@router.get("/{book_id}")
def get_book(book_id: str, store: ArtifactStore = Depends(get_store)) -> dict:
    book = store.get_book(book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return book


@router.get("/{book_id}/dna")
def get_book_dna(book_id: str, store: ArtifactStore = Depends(get_store)) -> dict:
    index = store.book_index.get(book_id)
    if index is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return {
        "book_id": book_id,
        "title": store.books[index]["title"],
        "threshold": store.threshold,
        **store.dna_payload(index),
    }


@router.get("/{book_id}/similar")
def get_similar_books(
    book_id: str,
    limit: int = Query(5, ge=1, le=20),
    mode: str = Query("hybrid", pattern="^(hybrid|semantic|dna)$"),
    store: ArtifactStore = Depends(get_store),
) -> dict:
    index = store.book_index.get(book_id)
    if index is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return store.similar(index, limit=limit, mode=mode)
