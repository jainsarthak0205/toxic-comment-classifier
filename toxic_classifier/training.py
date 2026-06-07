"""Training, evaluation, and per-label threshold tuning."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split

from .dataset import LABELS, ToxicDataset
from .model import ClassifierConfig, ToxicClassifier


@dataclass
class TrainResult:
    test_pr_auc: dict[str, float] = field(default_factory=dict)
    mean_pr_auc: float = float("nan")
    thresholds: list[float] = field(default_factory=list)
    per_label_f1: dict[str, float] = field(default_factory=dict)
    classification_report: str = ""


def tune_thresholds(
    y_true: np.ndarray, probs: np.ndarray
) -> tuple[list[float], list[float]]:
    """Return ``(thresholds, f1s)`` — one entry per label, F1-optimized."""
    if y_true.shape != probs.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape} probs={probs.shape}")
    thresholds: list[float] = []
    f1s: list[float] = []
    for j in range(y_true.shape[1]):
        labels = y_true[:, j].astype(int)
        scores = probs[:, j]
        # Avoid pathological cases where one class is missing.
        if labels.sum() == 0 or labels.sum() == len(labels):
            thresholds.append(0.5)
            f1s.append(0.0)
            continue
        precisions, recalls, t = precision_recall_curve(labels, scores)
        f1_arr = np.zeros_like(t)
        for i, _ in enumerate(t):
            p, r = precisions[i], recalls[i]
            f1_arr[i] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if len(f1_arr) == 0:
            thresholds.append(0.5)
            f1s.append(0.0)
            continue
        best = int(np.argmax(f1_arr))
        thresholds.append(float(t[best]))
        f1s.append(float(f1_arr[best]))
    return thresholds, f1s


def evaluate(
    classifier: ToxicClassifier,
    texts: list[str],
    labels: list[list[int]],
) -> TrainResult:
    y_true = np.asarray(labels, dtype=int)
    probs = classifier.predict_proba(texts)
    pr_per_label: dict[str, float] = {}
    for j, name in enumerate(classifier.labels):
        # average_precision_score requires both classes present
        if y_true[:, j].sum() == 0 or y_true[:, j].sum() == len(y_true):
            pr_per_label[name] = float("nan")
        else:
            pr_per_label[name] = float(average_precision_score(y_true[:, j], probs[:, j]))
    finite = [v for v in pr_per_label.values() if not np.isnan(v)]
    mean_pr = float(np.mean(finite)) if finite else float("nan")

    thresholds, f1s = tune_thresholds(y_true, probs)
    classifier.thresholds = thresholds
    per_label_f1 = {name: float(f1) for name, f1 in zip(classifier.labels, f1s)}

    preds = np.zeros_like(probs, dtype=int)
    for j, t in enumerate(thresholds):
        preds[:, j] = (probs[:, j] >= t).astype(int)
    report = classification_report(
        y_true,
        preds,
        target_names=classifier.labels,
        digits=3,
        zero_division=0,
    )
    return TrainResult(
        test_pr_auc=pr_per_label,
        mean_pr_auc=mean_pr,
        thresholds=thresholds,
        per_label_f1=per_label_f1,
        classification_report=report,
    )


def train(
    data: ToxicDataset,
    *,
    test_size: float = 0.25,
    random_state: int = 0,
    config: ClassifierConfig | None = None,
    verbose: bool = False,
) -> tuple[ToxicClassifier, TrainResult]:
    """Fit a fresh classifier and return ``(classifier, eval_on_test)``."""
    config = config or ClassifierConfig(random_state=random_state)
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts, data.labels, test_size=test_size, random_state=random_state
    )
    classifier = ToxicClassifier(config).fit(X_tr, y_tr)
    result = evaluate(classifier, X_te, y_te)
    if verbose:
        print(f"mean PR-AUC: {result.mean_pr_auc:.4f}")
        for name in LABELS:
            pr = result.test_pr_auc.get(name, float("nan"))
            f1 = result.per_label_f1.get(name, 0.0)
            t = classifier.thresholds[classifier.labels.index(name)]
            print(f"  {name:14s} PR-AUC={pr:.3f}  best F1={f1:.3f}  thr={t:.3f}")
        print("\n" + result.classification_report)
    return classifier, result
