"""toxic_classifier — multi-label toxic comment classification with per-label thresholds."""

from .dataset import load_bundled_corpus, ToxicDataset, LABELS
from .model import ToxicClassifier, ClassifierConfig
from .training import train, evaluate, tune_thresholds, TrainResult
from .predict import ToxicPredictor

__all__ = [
    "load_bundled_corpus",
    "ToxicDataset",
    "LABELS",
    "ToxicClassifier",
    "ClassifierConfig",
    "train",
    "evaluate",
    "tune_thresholds",
    "TrainResult",
    "ToxicPredictor",
]
__version__ = "0.1.0"
