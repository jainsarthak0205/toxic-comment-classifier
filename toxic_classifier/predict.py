"""Persistable, threshold-aware predictor wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import ToxicClassifier


@dataclass
class ToxicPredictor:
    classifier: ToxicClassifier

    @property
    def labels(self) -> list[str]:
        return list(self.classifier.labels)

    @property
    def thresholds(self) -> list[float]:
        return list(self.classifier.thresholds)

    def predict_proba(self, texts) -> np.ndarray:
        return self.classifier.predict_proba(texts)

    def predict(self, texts):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        probs = self.predict_proba(items)
        out = []
        for i, _ in enumerate(items):
            row = probs[i]
            flags = {name: bool(row[j] >= self.thresholds[j]) for j, name in enumerate(self.labels)}
            scores = {name: float(row[j]) for j, name in enumerate(self.labels)}
            out.append({"is": flags, "scores": scores, "any": bool(any(flags.values()))})
        return out[0] if single else out

    def save(self, path: str | Path) -> Path:
        return self.classifier.save(path)

    @classmethod
    def load(cls, path: str | Path) -> "ToxicPredictor":
        return cls(classifier=ToxicClassifier.load(path))
