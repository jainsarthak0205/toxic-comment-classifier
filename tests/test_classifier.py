"""Tests for the dataset, classifier, training, threshold tuning, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from toxic_classifier import (
    LABELS,
    ToxicClassifier,
    ToxicPredictor,
    load_bundled_corpus,
    train,
    tune_thresholds,
)
from toxic_classifier.cli import main as cli_main


@pytest.fixture(scope="module")
def data():
    return load_bundled_corpus()


def test_dataset_loads_with_balanced_corpus(data):
    assert len(data) >= 90
    pos = data.positive_counts()
    # all five labels should have at least a handful of positive examples
    for name in LABELS:
        assert pos[name] > 4, f"{name} has too few positives: {pos[name]}"


def test_classifier_train_predict_shapes(data):
    clf = ToxicClassifier().fit(data.texts, data.labels)
    probs = clf.predict_proba(["this is a friendly note"])
    assert probs.shape == (1, len(LABELS))
    assert (probs >= 0).all() and (probs <= 1).all()


def test_classifier_classifies_clean_low_and_toxic_high(data):
    clf = ToxicClassifier().fit(data.texts, data.labels)
    clean_probs = clf.predict_proba(["thanks for the lovely write up"])[0]
    toxic_probs = clf.predict_proba(["you are a complete idiot shut up"])[0]
    toxic_idx = LABELS.index("toxic")
    assert clean_probs[toxic_idx] < 0.5
    assert toxic_probs[toxic_idx] > 0.5


def test_tune_thresholds_returns_per_label():
    y_true = np.array([
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0],
        [0, 1],
        [1, 1],
    ])
    probs = np.array([
        [0.1, 0.2],
        [0.2, 0.7],
        [0.8, 0.9],
        [0.7, 0.3],
        [0.3, 0.8],
        [0.9, 0.95],
    ])
    thresholds, f1s = tune_thresholds(y_true, probs)
    assert len(thresholds) == 2
    assert all(0.0 <= t <= 1.0 for t in thresholds)
    assert all(0.0 <= f <= 1.0 for f in f1s)
    # both labels are clearly separable so both F1s should be high
    assert min(f1s) > 0.7


def test_train_beats_majority_baseline(data):
    classifier, result = train(data, test_size=0.25, random_state=0)
    finite = [v for v in result.test_pr_auc.values() if not np.isnan(v)]
    # majority class PR-AUC is roughly positive_rate; we should clearly beat that
    assert np.mean(finite) > 0.55


def test_save_load_roundtrip(tmp_path: Path, data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    path = classifier.save(tmp_path / "m.pkl")
    reloaded = ToxicClassifier.load(path)
    txt = "your code is broken but at least it shows youre stupid"
    a = classifier.predict_proba([txt])
    b = reloaded.predict_proba([txt])
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert reloaded.thresholds == classifier.thresholds


def test_predictor_returns_per_label_flags(data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    predictor = ToxicPredictor(classifier=classifier)
    result = predictor.predict("nobody asked for your opinion idiot just shut up already")
    assert "is" in result and "scores" in result
    assert result["is"]["toxic"] is True
    assert result["any"] is True


def test_predictor_clean_text_no_flags(data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    predictor = ToxicPredictor(classifier=classifier)
    result = predictor.predict("thanks for the helpful suggestion i will try it")
    assert result["any"] is False


def test_predictor_load_thresholds_applied(tmp_path: Path, data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    classifier.thresholds = [0.95] * len(LABELS)
    path = classifier.save(tmp_path / "m.pkl")
    predictor = ToxicPredictor.load(path)
    assert predictor.thresholds == [0.95] * len(LABELS)
    # at threshold 0.95, even toxic comments are mostly under threshold
    result = predictor.predict("you are a complete idiot")
    assert result["any"] is False


def test_cli_train_then_predict(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--out", str(model_path), "--seed", "0"])
    assert rc == 0
    capsys.readouterr()

    rc = cli_main(
        [
            "predict",
            "--model",
            str(model_path),
            "--json",
            "thanks for the great article",
            "you absolute idiot shut up already",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in out]
    assert len(payloads) == 2
    # toxic comment should have any=True
    assert payloads[1]["any"] is True
