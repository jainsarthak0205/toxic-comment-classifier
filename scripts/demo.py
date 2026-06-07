"""Train on the bundled corpus and show predictions for a sample of comments."""

from __future__ import annotations

from toxic_classifier import LABELS, ToxicPredictor, load_bundled_corpus, train


SAMPLES = [
    "thanks for the helpful suggestion i will try it",
    "your sketches really make the concept click",
    "you absolute idiot stop polluting this site with your garbage",
    "nobody asked for your opinion idiot just shut up already",
    "i will find you and make you regret writing this",
    "go back to where you came from we dont want your kind here",
]


def main() -> None:
    data = load_bundled_corpus()
    classifier, result = train(data, test_size=0.25, random_state=0, verbose=True)
    predictor = ToxicPredictor(classifier=classifier)

    print("\n=== Sample predictions ===")
    for text in SAMPLES:
        payload = predictor.predict(text)
        tags = sorted(name for name, flag in payload["is"].items() if flag) or ["clean"]
        print(f"[{'|'.join(tags):28s}] {text}")


if __name__ == "__main__":
    main()
