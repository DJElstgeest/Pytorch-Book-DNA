# Architecture

Book DNA is a small, self-contained content-based discovery system. It has two
phases: an offline ML pipeline that produces deployable artifacts, and an online
read-only API/UI that consumes them.

## 1. System overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ Offline (run once, or when the data/model changes)                          │
│                                                                             │
│  CMU summaries ──► ml/prepare_data ──► data/books.csv                       │
│                                             │                               │
│                                             ▼                               │
│                                    ml/embed (MiniLM, frozen)                │
│                                             │                               │
│                                             ▼                               │
│                          ml/train / ml/experiments (PyTorch MLP)            │
│                                             │                               │
│                                             ▼                               │
│                                    ml/export ──► models/artifacts/          │
└─────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Online (FastAPI + React)                                                    │
│                                                                             │
│  browser ──► React SPA ──► /api/* ──► ArtifactStore ──► JSON responses      │
│                                      (in-memory catalogue, embeddings,      │
│                                       model, similarity matrices)           │
└─────────────────────────────────────────────────────────────────────────────┘
```

There is no database, task queue, or external inference service. The catalogue is
857 books and every artifact is read-only, so an in-memory store is simpler and
faster than a database for this scope.

## 2. Offline ML pipeline

### 2.1 Data preparation (`ml/prepare_data.py`)

1. Download and extract the CMU Book Summary Dataset (idempotent; `--force-download` to refresh).
2. Parse the tab-separated file, drop malformed/disambiguation/short rows, normalise whitespace.
3. Map Freebase genre names to eight labels via the explicit genre lists in `ml/config.py`.
4. De-duplicate by `(title, author)`, keeping the longest summary.
5. Sample up to 80 books per label, add 90 all-negative books as hard negatives, and add a small random slice.
6. Add curated featured titles from `data/featured_titles.json`. This only changes catalogue membership; labels still come from Freebase.
7. Create iterative multi-label stratified splits (`train 610 / val 121 / test 126`).
8. Write `data/books.csv`, `data/labels.json`, `data/dataset_stats.json`, and `data/label_audit_sample.csv`.

The prepared catalogue is committed. Raw and intermediate data are ignored to keep the repository small and reproducible from the public source.

### 2.2 Embedding (`ml/embed.py`)

- Encoder: `sentence-transformers/all-MiniLM-L6-v2`, frozen, CPU.
- Input: the first 1,200 characters of each description, cut at a sentence boundary.
- Output: `float32` matrix of shape `(857, 384)`, L2-normalised.
- Cache: `data/processed/embeddings_minilm.npy` plus a fingerprint of the catalogue. `ml.embed` refuses to reuse a cache whose fingerprint does not match `books.csv`.

The encoder is only used offline for the catalogue, and lazily online for free-text analysis.

### 2.3 Training (`ml/train.py`, `ml/experiments.py`)

`BookDNA` is a multi-label MLP:

```
384 → Linear → ReLU → Dropout(0.3) → 128 → Linear → 8 logits
```

- Loss: `BCEWithLogitsLoss` with positive weights `clip(negatives / positives, 1, 10)`.
- Optimiser: Adam, `lr=1e-3`, `weight_decay=1e-4`, batch size 32.
- Early stopping: validation macro-F1, patience 25, max 150 epochs.
- The penultimate activation (128-d) is the learned DNA representation.
- One global threshold is selected on validation macro-F1. The test split is not used for selection.

`ml/experiments.py` runs two classical baselines and a small MLP grid, selects the deployed MLP by validation macro-F1, writes reports/figures, and calls `ml/export`.

### 2.4 Export (`ml/export.py`)

Writes the deployment bundle:

| File | Contents |
|---|---|
| `book_dna.pt` | Model state dict, model config, label order, encoder name, metrics |
| `books.json` | Catalogue without training-only fields |
| `labels.json` | Label definitions, source genres, counts, order |
| `model_meta.json` | Metrics, threshold, architecture, comparison, dataset stats |
| `embeddings_semantic.npy` | `(857, 384)` normalised MiniLM vectors |
| `embeddings_dna.npy` | `(857, 128)` normalised learned representations |

The export asserts that all three row counts agree and that the DNA vectors are normalised.

## 3. Online serving

### 3.1 Artifact store (`backend/services/store.py`)

`ArtifactStore` is constructed once per process (cached by `get_store`) and:

1. Loads the six artifacts and validates row counts.
2. Rebuilds the `BookDNA` model from the checkpoint and runs it over all catalogue embeddings once.
3. Caches per-book probabilities and thresholded predictions.
4. Pre-computes three `857 × 857` cosine-similarity matrices:
   - semantic = `S @ S.T`
   - DNA = `D @ D.T`
   - hybrid = `0.75 × semantic + 0.25 × DNA`
5. Leaves the sentence encoder unloaded until `/api/analyze` or `/api/debug/encoder` is called.

This makes catalogue browsing and similarity effectively constant-time per request (a row lookup and an argsort over 857 values).

### 3.2 Request paths

**List books**

```
GET /api/books?query=&label=&featured=&sort=&limit=&offset=
  → filter in Python over 857 rows
  → sort by title / featured-first / year
  → page
  → add top predicted labels and predicted label IDs to each summary
```

**Book detail**

```
GET /api/books/{id}
  → catalogue row
  → model DNA payload (8 probabilities, predictions, threshold)
  → dataset labels resolved to display names
```

**Similarity**

```
GET /api/books/{id}/similar?mode=hybrid&limit=5
  → pick the pre-computed score matrix for the mode
  → argsort the query row, skipping the book itself
  → attach semantic and DNA component scores, shared catalogue tags,
    shared predictions and a one-line explanation
```

**Free-text analysis**

```
POST /api/analyze { description, limit }
  → lazily load MiniLM (thread-safe, once)
  → encode + normalise the text
  → classifier logits → sigmoid probabilities
  → penultimate activation → normalised 128-d DNA
  → hybrid score against the catalogue
  → return DNA + retrieved books
```

If the encoder cannot be loaded (for example, no local cache and no network on the first run), the route returns **503** with an actionable message. Catalogue and similarity endpoints keep working.

### 3.3 API surface

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | Also exposed as a root alias for convenience |
| GET | `/api/meta` | Everything the home/library pages need in one request |
| GET | `/api/model` | Model card subset |
| GET | `/api/labels` | Definitions and order |
| GET | `/api/books` | Filter/search/page |
| GET | `/api/books/{book_id}` | 404 for unknown IDs |
| GET | `/api/books/{book_id}/dna` | Per-label readout |
| GET | `/api/books/{book_id}/similar` | `hybrid`, `semantic`, `dna`; limit 1–20 |
| POST | `/api/analyze` | 20–5,000 characters; limit 1–10 |
| GET | `/api/debug/encoder` | Optional warm-up; not used by the UI |

FastAPI validates query/body parameters and returns 422 for invalid input. Unknown labels in `/api/books` return 400.

### 3.4 Frontend

React 19 + TypeScript + Vite, with no UI framework and no external fonts/images.

| Route | Page | Data |
|---|---|---|
| `/` | Home | `/api/meta`, featured books, one specimen detail |
| `/library` | Catalogue | `/api/books`, `/api/meta` |
| `/book/:id` | Detail | `/api/books/{id}`, `/api/books/{id}/similar` |
| `/analyze` | Free-text analyser | `POST /api/analyze` |
| `*` | Not found | — |

The frontend uses relative `/api` URLs. In development, Vite proxies `/api` to `127.0.0.1:8000`; in production, FastAPI serves the built SPA and falls back to `index.html` for client-side routes.

The UI deliberately separates:

- **Catalogue labels** — derived from the dataset, shown on detail pages as ground-truth-ish tags.
- **Model DNA** — sigmoid confidences from the trained classifier, shown as bars with a threshold marker.
- **Similarity scores** — cosine values, labelled as scores rather than probabilities.

### 3.5 Cross-cutting concerns

- **CORS** allows the local Vite dev origins and the API origin.
- **GZip** compresses responses over 1 KB (the book list and meta payloads benefit most).
- **SPA fallback** serves `index.html` for unknown non-API paths when `frontend/dist` exists.
- **No authentication or persistence**: the API is read-only and does not store user text.
- **Thread safety**: encoder loading is guarded by a lock; model inference is read-only.

## 4. Deployment shape

The intended local/demo deployment is one Python process plus static files:

```
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

This serves both the API and `frontend/dist`. It does not require Docker, a database, or a GPU.

A production deployment would add:

- a reverse proxy/TLS terminator,
- a process manager or container,
- a real vector index (FAISS, pgvector) once the catalogue outgrows in-memory matrices,
- a persistent catalogue store and cache for free-text embeddings,
- metrics/tracing and rate limiting for `/api/analyze`.

None of those change the API contract.

## 5. Scaling path

| Current | Next step | Why |
|---|---|---|
| Python list filtering over 857 rows | SQLite FTS or Postgres `tsvector` | Catalogue search and pagination |
| Pre-computed 857×857 matrices | FAISS / pgvector approximate nearest neighbours | Memory and latency at 100k+ books |
| Model loaded in the API process | Separate inference service or batch job | Independent scaling and safer deploys |
| Lazy encoder per worker | Shared embedding cache / dedicated service | Avoid duplicate model loads |
| Single global threshold | Per-label calibration with a larger validation set | Better precision/recall balance |
| No relevance labels | Human judgements + offline ranking metrics | Evaluate retrieval honestly |

## 6. Testing strategy

- **Unit tests** for the model, metrics, checkpoint round-trip, and artifact consistency.
- **API tests** with `fastapi.testclient.TestClient` against the real committed artifacts.
- A deterministic `FakeEncoder` is injected for `/api/analyze`, so tests are offline and fast.
- Pipeline/data tests are skipped automatically when raw or processed data is absent, which keeps a fresh clone testable.
- Manual browser checks cover the home page, catalogue filters/pagination, detail mode switching, free-text analysis, unknown books, and the 404 route.

## 7. Key files

| File | Responsibility |
|---|---|
| `ml/config.py` | Labels, paths, encoder name, split/hyperparameter defaults |
| `ml/prepare_data.py` | Dataset download, parsing, labelling, sampling, splits |
| `ml/embed.py` | Frozen MiniLM embeddings with fingerprint validation |
| `ml/model.py` | `BookDNA`, checkpoint save/load, parameter count |
| `ml/train.py` | Training loop, early stopping, threshold tuning |
| `ml/metrics.py` | Multi-label metrics and threshold search |
| `ml/baselines.py` | TF-IDF and embedding logistic regression |
| `ml/experiments.py` | Experiment matrix, selection, reports, export |
| `ml/export.py` | Deployment artifact builder |
| `backend/services/store.py` | In-memory inference and retrieval |
| `backend/routes/` | Meta, catalogue and analysis endpoints |
| `frontend/src/` | React pages, components, API client, design system |
