"""API tests using FastAPI's TestClient.

The text encoder is replaced with a deterministic fake so these tests never
touch the network or the Hugging Face cache.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.deps import get_store
from backend.main import app
from ml.config import LABEL_ORDER

BOOK_ID = "a-game-of-thrones-d299542e"


class FakeEncoder:
    """Minimal stand-in for SentenceTransformer.encode."""

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        vector = np.linspace(0.01, 0.02, 384, dtype=np.float32)
        vector /= np.linalg.norm(vector)
        return np.tile(vector, (len(texts), 1)).astype(np.float32)


class BrokenEncoder:
    def encode(self, *_args, **_kwargs):
        raise RuntimeError("encoder is not available")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# ---------------------------------------------------------------------- meta
def test_health(client):
    payload = client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert payload["books"] == 857
    assert payload["encoder_loaded"] is False


def test_meta_exposes_real_model_and_dataset_numbers(client):
    payload = client.get("/api/meta").json()

    assert payload["books"] == 857
    assert [label["id"] for label in payload["labels"]] == LABEL_ORDER
    assert len(payload["modes"]) == 3
    assert {mode["id"] for mode in payload["modes"]} == {"hybrid", "semantic", "dna"}

    model = payload["model"]
    assert model["name"] == "mlp_1layer_128_lr1e-3"
    assert model["architecture"] == "384 → 128 → 8"
    assert model["parameters"] == 50_312
    assert model["semantic_dim"] == 384
    assert model["dna_dim"] == 128
    assert model["threshold"] == 0.58
    assert model["test_macro_f1"] == 0.5289
    assert model["test_micro_f1"] == 0.5455
    assert len(model["comparison"]) == 6

    assert payload["dataset"]["featured_books"] == 121
    assert payload["dataset"]["label_counts"]["fantasy"] == 235


def test_labels_and_model_card_endpoints(client):
    labels = client.get("/api/labels").json()
    assert labels["order"] == LABEL_ORDER
    assert len(labels["labels"]) == 8

    card = client.get("/api/model").json()
    assert card["deployed_model"] == "mlp_1layer_128_lr1e-3"
    assert card["decision_threshold"] == 0.58
    assert card["test_metrics"]["macro"]["f1"] == 0.5289


# --------------------------------------------------------------------- books
def test_list_books_paginates_and_sorts(client):
    payload = client.get("/api/books", params={"limit": 5}).json()

    assert payload["total"] == 857
    assert payload["limit"] == 5
    assert payload["offset"] == 0
    assert len(payload["items"]) == 5
    titles = [item["title"].casefold() for item in payload["items"]]
    assert titles == sorted(titles)

    page = client.get("/api/books", params={"limit": 10, "offset": 850}).json()
    assert page["total"] == 857
    assert len(page["items"]) == 7


def test_list_books_search_and_filters(client):
    dune = client.get("/api/books", params={"query": "dune", "limit": 20}).json()
    assert dune["total"] >= 2
    assert all(
        "dune" in item["title"].casefold() or "dune" in item["author"].casefold()
        for item in dune["items"]
    )

    fantasy = client.get("/api/books", params={"label": "fantasy", "limit": 10}).json()
    assert fantasy["total"] == 235
    assert all("fantasy" in item["labels"] for item in fantasy["items"])

    featured = client.get("/api/books", params={"featured": "true", "limit": 1}).json()
    assert featured["total"] == 121
    assert featured["items"][0]["featured"] is True


def test_list_books_validation(client):
    assert client.get("/api/books", params={"label": "not_a_label"}).status_code == 400
    assert client.get("/api/books", params={"sort": "price"}).status_code == 422
    assert client.get("/api/books", params={"limit": 0}).status_code == 422
    assert client.get("/api/books", params={"limit": 101}).status_code == 422


def test_book_detail_contains_dataset_labels_and_dna(client):
    payload = client.get(f"/api/books/{BOOK_ID}").json()

    assert payload["id"] == BOOK_ID
    assert payload["title"] == "A Game of Thrones"
    assert payload["featured"] is True
    assert payload["dataset_labels"]
    assert len(payload["dna"]["labels"]) == 8
    assert payload["dna"]["threshold"] == 0.58
    probabilities = [label["probability"] for label in payload["dna"]["labels"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(label["predicted"] == (label["probability"] >= 0.58) for label in payload["dna"]["labels"])

    dna = client.get(f"/api/books/{BOOK_ID}/dna").json()
    assert dna["book_id"] == BOOK_ID
    assert dna["title"] == "A Game of Thrones"
    assert len(dna["labels"]) == 8


def test_unknown_book_returns_404(client):
    assert client.get("/api/books/does-not-exist").status_code == 404
    assert client.get("/api/books/does-not-exist/dna").status_code == 404
    assert client.get("/api/books/does-not-exist/similar").status_code == 404


# ---------------------------------------------------------------- similarity
@pytest.mark.parametrize("mode", ["hybrid", "semantic", "dna"])
def test_similarity_modes(client, mode):
    payload = client.get(
        f"/api/books/{BOOK_ID}/similar", params={"mode": mode, "limit": 4}
    ).json()

    assert payload["book_id"] == BOOK_ID
    assert payload["mode"] == mode
    assert payload["mode_description"]
    assert len(payload["items"]) == 4
    assert all(item["book"]["id"] != BOOK_ID for item in payload["items"])

    scores = [item["score"] for item in payload["items"]]
    assert scores == sorted(scores, reverse=True)
    for item in payload["items"]:
        assert -1.001 <= item["score"] <= 1.001
        assert -1.001 <= item["semantic_score"] <= 1.001
        assert -1.001 <= item["dna_score"] <= 1.001
        assert item["book"]["id"]
        assert item["explanation"]


def test_hybrid_score_is_weighted_combination(client):
    payload = client.get(
        f"/api/books/{BOOK_ID}/similar", params={"mode": "hybrid", "limit": 2}
    ).json()

    for item in payload["items"]:
        expected = 0.75 * item["semantic_score"] + 0.25 * item["dna_score"]
        assert abs(item["score"] - expected) <= 0.001


def test_similarity_validation(client):
    assert (
        client.get(f"/api/books/{BOOK_ID}/similar", params={"mode": "vibes"}).status_code
        == 422
    )
    assert (
        client.get(f"/api/books/{BOOK_ID}/similar", params={"limit": 21}).status_code
        == 422
    )


# ------------------------------------------------------------------- analyze
def test_analyze_uses_injected_encoder(client, monkeypatch):
    store = get_store()
    monkeypatch.setattr(store, "_encoder", FakeEncoder(), raising=False)

    description = (
        "A locked-room mystery in a snowbound monastery, where a novice monk "
        "investigates impossible deaths and a library that may be a labyrinth."
    )
    payload = client.post(
        "/api/analyze", json={"description": description, "limit": 3}
    ).json()

    assert payload["query"] == description
    assert payload["encoder"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert payload["encoder_loaded"] is True
    assert payload["threshold"] == 0.58
    assert len(payload["labels"]) == 8
    assert len(payload["similar"]) == 3

    probabilities = [label["probability"] for label in payload["labels"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0.0 <= value <= 1.0 for value in probabilities)
    assert all(
        label["predicted"] == (label["probability"] >= 0.58)
        for label in payload["labels"]
    )
    scores = [item["score"] for item in payload["similar"]]
    assert scores == sorted(scores, reverse=True)
    assert all(item["book"]["id"] for item in payload["similar"])


def test_analyze_validation(client):
    assert client.post("/api/analyze", json={"description": "too short"}).status_code == 422
    assert (
        client.post(
            "/api/analyze",
            json={"description": "A sufficiently long description " * 3, "limit": 11},
        ).status_code
        == 422
    )
    assert client.post("/api/analyze", json={}).status_code == 422


def test_analyze_returns_503_when_encoder_fails(client, monkeypatch):
    store = get_store()
    monkeypatch.setattr(store, "_encoder", BrokenEncoder(), raising=False)

    response = client.post(
        "/api/analyze",
        json={"description": "A sufficiently long description about a haunted house."},
    )
    assert response.status_code == 503
    assert "encoder could not be loaded" in response.json()["detail"].lower()


# ---------------------------------------------------------------- SPA fallback
def test_unknown_api_route_is_json_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
