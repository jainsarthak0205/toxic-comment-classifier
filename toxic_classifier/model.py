"""Multi-label TF-IDF + one-vs-rest logistic regression."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from .dataset import LABELS


@dataclass
class ClassifierConfig:
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    max_features: int | None = 50_000
    C: float = 4.0
    random_state: int = 0


class ToxicClassifier:
    """A reusable wrapper around an sklearn TF-IDF + OvR-logistic pipeline."""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self.config = config or ClassifierConfig()
        self.pipeline: Pipeline = self._build()
        self.labels: list[str] = list(LABELS)
        # default threshold is 0.5 for every label until tuned
        self.thresholds: list[float] = [0.5] * len(self.labels)

    def _build(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=self.config.ngram_range,
                        min_df=self.config.min_df,
                        max_features=self.config.max_features,
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "clf",
                    OneVsRestClassifier(
                        LogisticRegression(
                            C=self.config.C,
                            max_iter=2000,
                            random_state=self.config.random_state,
                            class_weight="balanced",
                        ),
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[list[int]]) -> "ToxicClassifier":
        y = np.asarray(labels, dtype=int)
        if y.ndim != 2 or y.shape[1] != len(self.labels):
            raise ValueError(
                f"labels must be (n, {len(self.labels)}); got shape {y.shape}"
            )
        self.pipeline.fit(list(texts), y)
        return self

    def predict_proba(self, texts: str | Iterable[str]) -> np.ndarray:
        items = [texts] if isinstance(texts, str) else list(texts)
        return np.asarray(self.pipeline.predict_proba(items), dtype=float)

    def predict_labels(
        self, texts: str | Iterable[str], *, thresholds: list[float] | None = None
    ) -> list[dict[str, bool]]:
        probs = self.predict_proba(texts)
        thr = thresholds if thresholds is not None else self.thresholds
        out: list[dict[str, bool]] = []
        for row in probs:
            out.append({label: bool(row[i] >= thr[i]) for i, label in enumerate(self.labels)})
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "config": self.config.__dict__,
                    "labels": self.labels,
                    "thresholds": list(self.thresholds),
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ToxicClassifier":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        config = ClassifierConfig(**payload["config"])
        model = cls(config)
        model.pipeline = payload["pipeline"]
        model.labels = list(payload["labels"])
        model.thresholds = [float(t) for t in payload["thresholds"]]
        return model
