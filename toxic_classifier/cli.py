"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import LABELS, load_bundled_corpus
from .model import ClassifierConfig
from .predict import ToxicPredictor
from .training import train


def _cmd_train(args: argparse.Namespace) -> int:
    data = load_bundled_corpus()
    print(f"dataset: {len(data)} comments  positives: {data.positive_counts()}")
    config = ClassifierConfig(C=args.C, min_df=args.min_df, random_state=args.seed)
    classifier, result = train(
        data,
        test_size=args.test_size,
        random_state=args.seed,
        config=config,
        verbose=True,
    )
    out = Path(args.out)
    classifier.save(out)
    print(f"\nsaved classifier to {out}  (mean PR-AUC={result.mean_pr_auc:.4f})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    predictor = ToxicPredictor.load(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        print("provide one or more comments (args or stdin)", file=sys.stderr)
        return 2
    out = predictor.predict(texts)
    if isinstance(out, dict):
        out = [out]
    for text, payload in zip(texts, out):
        if args.json:
            print(json.dumps({"text": text, **payload}))
        else:
            tags = sorted(name for name, v in payload["is"].items() if v) or ["clean"]
            print(f"[{'|'.join(tags):28s}] {text}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    predictor = ToxicPredictor.load(args.model)
    print(f"model:      {args.model}")
    print(f"labels:     {predictor.labels}")
    print(f"thresholds: {[round(t, 4) for t in predictor.thresholds]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toxic-classifier",
        description="Multi-label toxic comment classification (TF-IDF + OvR logistic).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="train on the bundled corpus and save")
    p_tr.add_argument("--out", default="toxic.pkl")
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--C", type=float, default=4.0)
    p_tr.add_argument("--min-df", type=int, default=1)
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="classify one or more comments")
    p_pr.add_argument("--model", default="toxic.pkl")
    p_pr.add_argument("--json", action="store_true")
    p_pr.add_argument("text", nargs="*")
    p_pr.set_defaults(func=_cmd_predict)

    p_in = sub.add_parser("info", help="describe a saved model")
    p_in.add_argument("--model", default="toxic.pkl")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
