"""Book DNA FastAPI application."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import ARTIFACTS_DIR, CORS_ORIGINS, FRONTEND_DIST
from backend.deps import get_store
from backend.routes import analyze, books, meta
from backend.schemas import HealthResponse

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("bookdna")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = get_store()
    logger.info(
        "Loaded %s books, model %s, threshold %.2f",
        len(store.books),
        store.meta.get("deployed_model"),
        store.threshold,
    )
    yield


app = FastAPI(
    title="Book DNA API",
    description=(
        "Content-based book similarity and multi-label book DNA prediction. "
        "The recommendations come from a model trained in this repository, not an external API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meta.router, prefix="/api")
app.include_router(books.router, prefix="/api")
app.include_router(analyze.router, prefix="/api")


if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")


@app.get("/api/health", response_model=HealthResponse, include_in_schema=False)
def health_alias():
    # Kept for convenience; the router exposes the documented version.
    store = get_store()
    return HealthResponse(status="ok", books=len(store.books), encoder_loaded=store.encoder_loaded)


@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str, request: Request):
    """Serve the built React app, with an SPA fallback for client-side routes."""
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="Not found")

    if FRONTEND_DIST.exists():
        root = FRONTEND_DIST.resolve()
        candidate = (root / full_path).resolve()
        if candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        index = root / "index.html"
        if index.exists():
            return FileResponse(index)

    return JSONResponse(
        {
            "name": "Book DNA API",
            "status": "running",
            "docs": str(request.base_url) + "docs",
            "frontend": "not built — run `npm install && npm run build` in frontend/",
        }
    )
