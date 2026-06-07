"""FastAPI service for toxic-comment-classifier.

Endpoints:
- ``GET  /health``                  — liveness probe
- ``GET  /info``                    — labels and active thresholds
- ``POST /train``                   — train (or re-train) on the bundled corpus
- ``POST /predict``                 — classify a single comment
- ``POST /predict/batch``           — classify a batch of comments
- ``POST /thresholds``              — override per-label thresholds at runtime

Run::

    uvicorn toxic_classifier.api:app --host 0.0.0.0 --port 8000

Environment variables:
- ``TOXIC_MODEL_PATH``  — path to a pickled classifier (default ``toxic.pkl``);
  loaded on startup if it exists.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import LABELS, load_bundled_corpus
from .model import ClassifierConfig, ToxicClassifier
from .predict import ToxicPredictor
from .training import train


_DEFAULT_MODEL_PATH = os.environ.get("TOXIC_MODEL_PATH", "toxic.pkl")

app = FastAPI(
    title="toxic-comment-classifier",
    version="0.1.0",
    description="Multi-label toxic comment classification (TF-IDF + OvR logistic).",
)

_predictor: Optional[ToxicPredictor] = None


def _get_predictor() -> ToxicPredictor:
    global _predictor
    if _predictor is None:
        path = Path(_DEFAULT_MODEL_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Model not found at {path}. Call POST /train first or set "
                    "TOXIC_MODEL_PATH and mount the model into the container."
                ),
            )
        _predictor = ToxicPredictor.load(path)
    return _predictor


class TrainRequest(BaseModel):
    test_size: float = Field(default=0.25, ge=0.05, le=0.5)
    seed: int = Field(default=0)
    C: float = Field(default=4.0, gt=0)
    save_to: Optional[str] = Field(
        default=None, description="path to persist the trained model"
    )


class LabelScores(BaseModel):
    text: str
    labels: dict[str, bool]
    scores: dict[str, float]
    any_flag: bool


class PredictRequest(BaseModel):
    text: str = Field(..., description="the comment to classify")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=512)


class ThresholdRequest(BaseModel):
    thresholds: dict[str, float] = Field(
        ..., description="map of label -> threshold in [0, 1]"
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    path = Path(_DEFAULT_MODEL_PATH)
    if not path.exists():
        return {"loaded": False, "labels": list(LABELS), "model_path": str(path)}
    predictor = _get_predictor()
    return {
        "loaded": True,
        "labels": predictor.labels,
        "thresholds": predictor.thresholds,
        "model_path": str(path),
    }


@app.post("/train")
def train_endpoint(body: TrainRequest) -> dict[str, object]:
    global _predictor
    data = load_bundled_corpus()
    config = ClassifierConfig(C=body.C, random_state=body.seed)
    classifier, result = train(
        data, test_size=body.test_size, random_state=body.seed, config=config
    )
    saved_to: Optional[str] = None
    if body.save_to:
        path = Path(body.save_to)
    else:
        path = Path(_DEFAULT_MODEL_PATH)
    classifier.save(path)
    saved_to = str(path)
    _predictor = ToxicPredictor(classifier=classifier)
    return {
        "saved_to": saved_to,
        "mean_pr_auc": result.mean_pr_auc,
        "per_label_pr_auc": result.test_pr_auc,
        "thresholds": dict(zip(classifier.labels, classifier.thresholds)),
        "per_label_f1": result.per_label_f1,
    }


@app.post("/predict", response_model=LabelScores)
def predict(body: PredictRequest) -> LabelScores:
    predictor = _get_predictor()
    payload = predictor.predict(body.text)
    return LabelScores(
        text=body.text,
        labels=payload["is"],
        scores=payload["scores"],
        any_flag=payload["any"],
    )


@app.post("/predict/batch")
def predict_batch(body: BatchPredictRequest) -> dict[str, list[LabelScores]]:
    predictor = _get_predictor()
    rows = predictor.predict(body.texts)
    results = [
        LabelScores(
            text=t,
            labels=row["is"],
            scores=row["scores"],
            any_flag=row["any"],
        )
        for t, row in zip(body.texts, rows)
    ]
    return {"results": results}


@app.post("/thresholds")
def set_thresholds(body: ThresholdRequest) -> dict[str, object]:
    predictor = _get_predictor()
    new = list(predictor.thresholds)
    for label, value in body.thresholds.items():
        if label not in predictor.labels:
            raise HTTPException(status_code=400, detail=f"unknown label: {label}")
        if not (0.0 <= value <= 1.0):
            raise HTTPException(status_code=400, detail=f"threshold for {label} out of [0, 1]")
        new[predictor.labels.index(label)] = float(value)
    predictor.classifier.thresholds = new
    return {"thresholds": dict(zip(predictor.labels, predictor.thresholds))}
