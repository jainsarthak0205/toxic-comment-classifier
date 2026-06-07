"""Bundled labeled-comments dataset loader."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources

LABELS = ["toxic", "obscene", "threat", "insult", "identity_hate"]


@dataclass
class ToxicDataset:
    texts: list[str]
    labels: list[list[int]]  # one row per text, one column per LABEL in LABELS order

    def __len__(self) -> int:
        return len(self.texts)

    def positive_counts(self) -> dict[str, int]:
        out = {name: 0 for name in LABELS}
        for row in self.labels:
            for name, value in zip(LABELS, row):
                if value:
                    out[name] += 1
        return out


def load_bundled_corpus() -> ToxicDataset:
    """Load the bundled labeled comments TSV."""
    texts: list[str] = []
    labels: list[list[int]] = []
    with resources.files("toxic_classifier.data").joinpath("comments.tsv").open(
        "r", encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            texts.append(row["text"].strip())
            labels.append([int(row[name]) for name in LABELS])
    return ToxicDataset(texts=texts, labels=labels)
