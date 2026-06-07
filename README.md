# toxic-comment-classifier

> **A comment can be both _toxic_ and a _threat_ at the same time.**

Multi-label comment classification across five categories — `toxic`,
`obscene`, `threat`, `insult`, `identity_hate` — using TF-IDF features
and a one-vs-rest logistic regression. Per-label F1-tuned decision
thresholds so each category can be tuned independently for precision
or recall. Ships with a CLI, a FastAPI service, and a Dockerfile that
pre-trains the model into the image for a zero-warmup container.

## Why multi-label is different

Standard classification puts every sample in exactly one bucket
("either toxic OR clean"). Real moderation problems aren't shaped that
way — a single comment can carry insult + identity_hate, or
toxic + threat. Treating it as multi-label means:

- **One independent binary head per label**, so labels don't fight for
  probability mass.
- **One threshold per label**, F1-tuned on the validation split.
  `threat` often needs a higher threshold than `toxic` because the
  positive class is much rarer.
- **PR-AUC per label** instead of accuracy, because the class
  imbalance varies wildly across labels.

## Install

```bash
pip install -r requirements.txt        # sklearn + numpy + fastapi + uvicorn
pip install -r requirements-dev.txt    # + pytest + httpx
```

## CLI

Train on the bundled corpus and save the model:

```bash
python -m toxic_classifier train --out toxic.pkl
```

```
dataset: 100 comments  positives: {'toxic': 47, 'obscene': 9, 'threat': 12, 'insult': 44, 'identity_hate': 14}
mean PR-AUC: 0.83
  toxic          PR-AUC=0.99  best F1=0.96  thr=0.51
  obscene        PR-AUC=0.74  best F1=0.67  thr=0.43
  threat         PR-AUC=0.81  best F1=0.71  thr=0.28
  insult         PR-AUC=0.97  best F1=0.95  thr=0.50
  identity_hate  PR-AUC=0.62  best F1=0.62  thr=0.32
```

(your numbers will vary slightly with the seed)

Classify some comments:

```bash
python -m toxic_classifier predict --model toxic.pkl \
  "thanks for the great write up" \
  "you absolute idiot shut up already"
# [clean                        ] thanks for the great write up
# [insult|toxic                 ] you absolute idiot shut up already
```

Pipe lines from stdin, JSON output:

```bash
cat comments.txt | python -m toxic_classifier predict --model toxic.pkl --json
```

## Python API

```python
from toxic_classifier import LABELS, load_bundled_corpus, train, ToxicPredictor

data = load_bundled_corpus()
classifier, result = train(data, verbose=True)
print("mean PR-AUC:", result.mean_pr_auc)

predictor = ToxicPredictor(classifier=classifier)
payload = predictor.predict("nobody asked for your opinion idiot just shut up already")
print(payload["is"])      # {"toxic": True, "obscene": True, "threat": False, ...}
print(payload["scores"])  # {"toxic": 0.93, "obscene": 0.51, ...}
print(payload["any"])     # True
```

## HTTP API

```bash
uvicorn toxic_classifier.api:app --host 0.0.0.0 --port 8000
```

| Endpoint              | Method | What it does                                            |
| --------------------- | ------ | ------------------------------------------------------- |
| `/health`             | GET    | Liveness probe                                          |
| `/info`               | GET    | Labels, active thresholds, model path                   |
| `/train`              | POST   | Train (or retrain) on the bundled corpus and persist    |
| `/predict`            | POST   | Classify a single comment                               |
| `/predict/batch`      | POST   | Classify up to 512 comments in one call                 |
| `/thresholds`         | POST   | Override per-label thresholds at runtime                |

```bash
# train, then classify
curl -s -X POST http://localhost:8000/train \
  -H 'content-type: application/json' \
  -d '{"test_size": 0.25, "seed": 0}'
curl -s -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "you absolute idiot shut up already"}' | jq

# tighten the threat threshold (e.g. only flag very high confidence)
curl -s -X POST http://localhost:8000/thresholds \
  -H 'content-type: application/json' \
  -d '{"thresholds": {"threat": 0.9}}'
```

Environment variables:

| Variable               | Default       | Meaning                                       |
| ---------------------- | ------------- | --------------------------------------------- |
| `TOXIC_MODEL_PATH`     | `toxic.pkl`   | Loaded on first prediction if it exists       |

## Deploy

A `Dockerfile` is included that trains the bundled model at image
build time, so the container starts immediately serving on port 8000.

```bash
docker build -t toxic-comment-classifier .

docker run --rm -p 8000:8000 \
  -v "$PWD/data:/data" \
  toxic-comment-classifier

# Hit it
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "i hope you lose your job for writing this trash"}'
```

For a quick deploy: drop the `Dockerfile` into a Hugging Face Space
(SDK = Docker), push to Render / Railway / Fly / Cloud Run, or stick
it behind any Kubernetes ingress. The contract is "expose port 8000,
mount a writable `/data` if you want the model to survive restarts."

## Bundled dataset

[`toxic_classifier/data/comments.tsv`](toxic_classifier/data/comments.tsv)
has 100 short comments — about half clean, the other half toxic, with
overlapping labels designed so the multi-label setup actually has
something to learn. Substantially larger labeled corpora exist
(Jigsaw, OLID, HateXplain) — point `ToxicClassifier.fit` at any of
them and the rest of the pipeline works unchanged.

## Tests

```bash
pytest
```

19 tests across two suites:

- **Library (10)** — dataset balance, classifier shape and clean-vs-toxic
  scoring, `tune_thresholds` correctness on a hand-built example,
  PR-AUC clears chance, save/load roundtrip preserves probabilities and
  thresholds, predictor flags / no-flags semantics, threshold-override
  silences predictions, CLI train+predict.
- **HTTP API (9)** — `/health`, `/info` before/after training, `/predict`
  pre-train returns 409, train→predict, batch predict, threshold override,
  invalid threshold returns 400, unknown-label threshold returns 400.

## License

MIT — see [LICENSE](LICENSE).
