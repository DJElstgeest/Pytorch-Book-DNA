# Book DNA

**Content-based book discovery with a small model trained in this repository.**

Book DNA reads a plot summary, predicts eight genre-level characteristics, and finds catalogue books that share its "DNA". It uses a frozen sentence encoder, a 50k-parameter PyTorch multi-label classifier, and cosine similarity. There is no hosted LLM API, no collaborative filtering, and no user-behaviour data.

The project is deliberately end-to-end: data preparation, training, baseline comparison, evaluation, artifact export, a FastAPI backend, a React/TypeScript frontend, tests, and an honest write-up of what worked and what did not.

![Model comparison](reports/figures/model_comparison.png)

---

## What it does

- **Browse** 857 books with model-predicted characteristics. Catalogue tags from the source data are shown separately on each detail page.
- **Read a book's DNA** as a ranked bar chart of eight characteristics: fantasy, science fiction, romance, mystery & crime, horror, historical, dystopian, and adventure.
- **Find similar books** with three switchable views:
  - `hybrid` — 75% description semantics + 25% learned DNA (default)
  - `semantic` — cosine similarity between frozen MiniLM embeddings
  - `dna` — cosine similarity in the classifier's learned 128-d layer
- **Analyse free text** — paste a plot summary or blurb; the API encodes it, predicts its DNA, and retrieves the closest catalogue books.

The UI distinguishes **catalogue labels** (derived from the dataset) from **model predictions**, and labels similarity scores as cosine values, not probabilities.

### Screenshots

| Home | Book detail | Free-text analysis |
|---|---|---|
| ![Home](docs/screenshots/home.png) | ![Book detail](docs/screenshots/book-detail.png) | ![Free-text analysis](docs/screenshots/analyze.png) |

---

## Results

The test split is touched once, after model selection. Thresholds and hyperparameters are chosen on a separate validation split. Full tables and training curves are in [`reports/experiments.md`](reports/experiments.md).

| Model | Val macro-F1 | Test macro-F1 | Test micro-F1 | Test mAP | Threshold | Params |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.548 | 0.525 | 0.540 | 0.548 | 0.41 | — |
| Embedding + logistic regression | **0.551** | **0.558** | **0.575** | **0.590** | 0.55 | 3,072 |
| **Deployed MLP** (`384 → 128 → 8`) | 0.548 | 0.529 | 0.545 | 0.572 | 0.58 | 50,312 |
| MLP `384 → 256 → 128 → 8` | 0.531 | 0.530 | 0.537 | 0.569 | 0.57 | 132,488 |

**The inconvenient result:** the simpler embedding + logistic-regression baseline is slightly better on test macro-F1 (0.558 vs 0.529). The MLP ships anyway because its penultimate layer provides the 128-d representation used by the DNA similarity mode, and because the project is about demonstrating a complete representation-learning pipeline. The comparison is documented rather than hidden. See [`docs/model-card.md`](docs/model-card.md) for a full discussion.

The deployed MLP scores **0.545 micro-F1**, **0.572 mAP**, and **0.206 exact-match** label sets on 126 held-out books. For context, the test set contains 179 true labels across 8 classes, so exact match is a harsh metric for a multi-label problem with noisy genre targets.

### Retrieval proxy

For every labelled test book, retrieve the top-5 catalogue neighbours and measure whether they share at least one dataset label. This is a proxy, not ground truth, because the labels are coarse.

| Representation | Top-5 label agreement | Top-5 mean Jaccard |
|---|---:|---:|
| Semantic (MiniLM) | 0.560 | 0.368 |
| Learned DNA (128-d) | 0.554 | 0.359 |
| Hybrid 50/50 | 0.603 | 0.409 |
| **Hybrid 75/25 (deployed)** | **0.586** | **0.393** |
| Hybrid with centred DNA | 0.610 | 0.413 |

The deployed 75/25 blend beats either space alone. Two unshipped variants score higher on this proxy, but the gaps are within sampling noise on 126 test books and the deployed weighting was fixed before this comparison. They are documented alternatives; see [`reports/retrieval.md`](reports/retrieval.md). Reproduce with `python scripts/compare_retrieval.py`.

---

## Dataset and labels

Source: **CMU Book Summary Dataset** (16,559 Wikipedia plot summaries with Freebase metadata, CC BY-SA). The pipeline parses **13,345** summaries that pass quality filters, de-duplicates them, and builds a **857-book** catalogue with **121 curated well-known titles** for demo quality.

Labels are derived mechanically from Freebase genres, not hand-written. The eight labels and their catalogue counts:

| Label | Books | Example source genres |
|---|---:|---|
| Fantasy | 235 | Fantasy, High fantasy, Dark fantasy, Sword and sorcery |
| Science fiction | 249 | Science Fiction, Space opera, Cyberpunk, Steampunk |
| Romance | 114 | Romance novel, Historical romance, Regency romance |
| Mystery & crime | 146 | Mystery, Crime Fiction, Detective fiction, Whodunit |
| Horror | 121 | Horror, Gothic fiction, Ghost story, Vampire fiction |
| Historical | 142 | Historical novel, Historical fiction, Alternate history |
| Dystopian | 94 | Dystopia, Apocalyptic and post-apocalyptic fiction |
| Adventure | 105 | Adventure novel, Sea story, Lost World, Robinsonade |

The average book has **1.407** labels. Splits are multi-label stratified: **train 610 / val 121 / test 126**. 90 books have no mapped label and act as hard negatives.

Label noise is real and documented in [`docs/label-audit.md`](docs/label-audit.md). Examples: *Alice Adams* is tagged `fantasy` because the source lists "Fantasy"; *The Hunger Games* receives `historical` through "Alternate history"; *Wuthering Heights* receives `horror` through "Gothic fiction". These are source-data problems, not model errors.

---

## How it works

```
CMU summaries ──► prepare_data ──► data/books.csv (857 books, 8 labels)
                                       │
                                       ▼
                              all-MiniLM-L6-v2 (frozen)
                                       │ 384-d normalised embeddings
                                       ▼
                    ┌──────────────────┴──────────────────┐
                    │                                     │
          TF-IDF / logistic baselines            PyTorch MLP 384→128→8
                    │                                     │
                    └──────────────► evaluate ◄───────────┘
                                       │
                                       ▼
                         models/artifacts/ (deployable)
                                       │
                                       ▼
                     FastAPI  ──►  React + TypeScript
```

**The model.** `BookDNA` is a small MLP: `Linear(384→128) → ReLU → Dropout(0.3) → Linear(128→8)`. It is trained with `BCEWithLogitsLoss` and capped positive weights, Adam (`lr=1e-3`, `weight_decay=1e-4`), batch size 32, early stopping on validation macro-F1. Best epoch was 15; training stopped at epoch 40. One global decision threshold (**0.58**) is tuned on validation macro-F1. The model has **50,312** trainable parameters.

**The similarity.** All catalogue embeddings are L2-normalised, so cosine similarity is a dot product. The hybrid score is `0.75 × semantic + 0.25 × dna`. Scores are similarity values in `[-1, 1]`, not calibrated probabilities.

**Why no database?** The catalogue is small and read-only. Six files are loaded into memory at startup and the full 857×857 similarity matrices are pre-computed. This removes an entire deployment dependency and makes the demo start instantly. A larger catalogue would use FAISS or pgvector behind the same API; see [`docs/architecture.md`](docs/architecture.md).

---

## Quickstart

### Prerequisites

- Python 3.11+ (tested with 3.15.2)
- Node.js 20+ (tested with 26.14.0) for the frontend build
- ~2 GB of free disk space for the Python environment and encoder cache

### 1. Backend

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
# Optional: install the CPU wheel first on Linux to avoid a CUDA download.
# pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The deployment artifacts are committed, so the API works without retraining:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and the API docs at <http://127.0.0.1:8000/docs>.

### 2. Frontend

The backend serves `frontend/dist` when it exists. Build it once:

```bash
cd frontend
npm install
npm run build
cd ..
```

Then restart or reload <http://127.0.0.1:8000>. For frontend development with hot reload:

```bash
# terminal 1, repository root
uvicorn backend.main:app --reload

# terminal 2
cd frontend
npm run dev
```

Vite proxies `/api` to `127.0.0.1:8000`.

> The first free-text analysis downloads `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) from Hugging Face and caches it locally. Every later request is offline. Catalogue browsing and similarity do not need the encoder at all.

---

## Reproduce the ML pipeline

The committed artifacts are enough to run the app. To rebuild everything from the public dataset:

```bash
python -m ml.prepare_data          # download, parse, label, split → data/books.csv
python -m ml.embed                 # frozen MiniLM embeddings → data/processed/
python -m ml.experiments           # baselines + MLP grid, reports, export
python -m ml.evaluate --checkpoint models/artifacts/book_dna.pt
python scripts/compare_retrieval.py
```

Useful commands:

```bash
python -m ml.train --hidden-dims 256,128 --lr 3e-4 --tag experiment
python -m ml.export --checkpoint models/artifacts/book_dna.pt
python scripts/inspect_similarity.py
```

Outputs:

- `reports/experiments.md` and `.json` — every configuration, selected on validation
- `reports/runs/*.json` — per-run histories
- `reports/figures/*.png` — training curves, per-label F1, model comparison
- `models/artifacts/` — deployable checkpoint, catalogue, labels, embeddings, metadata

`data/raw/` and `data/processed/` are intentionally git-ignored; the prepared catalogue and deployment artifacts are committed.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

**28 tests** cover:

- `BookDNA` forward/encode shapes, configuration, save/load round-trip
- metric computation, threshold tuning, and threshold effects
- consistency of the committed checkpoint, embeddings, labels, and metadata
- API health/meta/books/detail/DNA/similarity/analyze validation and 404/503 paths
- optional checks of the local pipeline outputs when raw/processed data is present

The API tests inject a deterministic fake encoder, so `pytest` does not need network access or the Hugging Face cache.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Service status, book count, encoder cache state |
| GET | `/api/meta` | Catalogue counts, labels, modes, model metrics |
| GET | `/api/model` | Model card data: architecture, config, metrics, comparison |
| GET | `/api/labels` | Label definitions and order |
| GET | `/api/books` | Search/filter/page: `query`, `label`, `featured`, `sort`, `limit`, `offset` |
| GET | `/api/books/{id}` | Full book detail, DNA readout, dataset labels |
| GET | `/api/books/{id}/dna` | Per-label probabilities and predictions |
| GET | `/api/books/{id}/similar` | Neighbours: `mode=hybrid\|semantic\|dna`, `limit` |
| POST | `/api/analyze` | `{ "description": "...", "limit": 5 }` → DNA + neighbours |
| GET | `/docs` | Interactive OpenAPI documentation |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"description":"A locked-room mystery in a snowbound monastery, where a novice monk investigates impossible deaths and a library that may be a labyrinth.","limit":5}'
```

---

## Project structure

```
Book DNA/
├── ml/                     # data prep, encoder, model, training, metrics, experiments, export
├── backend/                # FastAPI app, routes, artifact store
├── frontend/               # React 19 + TypeScript + Vite
├── data/                   # prepared catalogue + labels + audit sample (raw data ignored)
├── models/artifacts/       # committed deployment artifacts
├── reports/                # generated metrics, run histories, figures
├── scripts/                # retrieval comparison and inspection helpers
├── tests/                  # pytest suite
├── docs/                   # architecture, model card, label audit
├── requirements.txt
└── requirements-dev.txt
```

---

## Design decisions and trade-offs

- **Frozen encoder, tiny classifier.** Fine-tuning MiniLM on 610 training books would overfit and make CPU training slow. Freezing it keeps the experiment reproducible and isolates the value of the learned layer.
- **One global threshold.** Per-label thresholds would improve some labels but overfit a 121-book validation split. The single threshold is reported explicitly.
- **Artifacts over a database.** 857 rows do not justify SQLite/Postgres in the demo. The store is a narrow interface; swapping in a real database or vector index does not change the API.
- **Hybrid retrieval on by default.** It gives the best retrieval proxy among the shipped modes, while still exposing semantic and DNA-only modes so the difference is visible.
- **No external LLM.** The only external model download is the public MiniLM sentence encoder. All prediction, ranking, and evaluation run locally.
- **Honest baseline.** The logistic-regression baseline is kept in the UI and README. The deployed MLP is not claimed to be the most accurate model.

## Limitations

- 857 books is enough to demonstrate the pipeline, not to claim state-of-the-art.
- Genre labels from Freebase are noisy; see the audit. The taxonomy is genre-level, not themes such as "found family".
- Descriptions are truncated to 1,200 characters, so the encoder sees the opening of each summary.
- The catalogue skews toward older English-language/Western canon and is not representative of contemporary publishing.
- Similarity scores are not quality judgements. A close neighbour can be a bad recommendation.
- The MLP is slightly worse than logistic regression on test macro-F1.
- Subgroup fairness is not evaluated; the dataset has no reliable author demographics.
- There are no user accounts, ratings, or personalization, by design.

## What I would do next

- Grow the catalogue and replace pre-computed matrices with FAISS/pgvector.
- Collect human relevance judgements instead of relying on noisy genre labels for retrieval evaluation.
- Add per-label calibration and confidence intervals (bootstrap over books).
- Evaluate a learning-to-rank layer only if real interaction data exists.
- Add a proper dataset-license/attribution page and a larger human-labelled audit.

## Data and license

- Dataset: [CMU Book Summary Dataset](http://www.cs.cmu.edu/~dbamman/data/booksummaries.tar.gz), released under a **Creative Commons Attribution-ShareAlike** license. Plot summaries are Wikipedia text; derived catalogue rows keep the same attribution.
- Code in this repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). The dataset text retains its CC BY-SA terms.
- No API keys, user data, or third-party inference services are required.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — system design, request paths, scaling
- [`docs/model-card.md`](docs/model-card.md) — intended use, metrics, failure modes, ethics
- [`docs/label-audit.md`](docs/label-audit.md) — how labels were checked and where they fail
- [`reports/experiments.md`](reports/experiments.md) — generated experiment report
