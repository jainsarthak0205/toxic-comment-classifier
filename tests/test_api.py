"""FastAPI tests for toxic-comment-classifier."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from toxic_classifier import api as api_module
from toxic_classifier.dataset import LABELS


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api_module, "_predictor", None)
    monkeypatch.setattr(api_module, "_DEFAULT_MODEL_PATH", str(tmp_path / "m.pkl"))
    return TestClient(api_module.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_before_training(client):
    body = client.get("/info").json()
    assert body["loaded"] is False
    assert body["labels"] == list(LABELS)


def test_predict_without_model_returns_409(client):
    r = client.post("/predict", json={"text": "hello"})
    assert r.status_code == 409


def test_train_then_predict(client):
    r = client.post("/train", json={"test_size": 0.25, "seed": 0})
    assert r.status_code == 200
    body = r.json()
    assert "thresholds" in body
    assert "mean_pr_auc" in body

    r = client.post("/predict", json={"text": "you absolute idiot shut up already"})
    assert r.status_code == 200
    payload = r.json()
    assert payload["any_flag"] is True
    assert payload["labels"]["toxic"] is True


def test_batch_predict(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post(
        "/predict/batch",
        json={"texts": ["thanks for the helpful article", "shut up you idiot"]},
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 2
    assert results[0]["any_flag"] is False
    assert results[1]["any_flag"] is True


def test_thresholds_override(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post("/thresholds", json={"thresholds": {"toxic": 0.99}})
    assert r.status_code == 200
    body = r.json()
    assert body["thresholds"]["toxic"] == 0.99

    # at threshold 0.99 even toxic content slips below most of the time
    r = client.post("/predict", json={"text": "you absolute idiot"})
    assert r.status_code == 200


def test_thresholds_unknown_label_returns_400(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post("/thresholds", json={"thresholds": {"not_a_label": 0.5}})
    assert r.status_code == 400


def test_thresholds_out_of_range_returns_400(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post("/thresholds", json={"thresholds": {"toxic": 1.5}})
    assert r.status_code == 400


def test_info_after_train(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    body = client.get("/info").json()
    assert body["loaded"] is True
    assert "thresholds" in body
    assert len(body["thresholds"]) == len(LABELS)
