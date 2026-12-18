"""Classify one ticket from the command line.

    python scripts/predict.py "I was charged twice for order 88213"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib

from ticket_nlp.config import DISPLAY_NAME, MODELS_DIR


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('usage: python scripts/predict.py "ticket text"')

    text = " ".join(sys.argv[1:]).strip()
    model_path = MODELS_DIR / "baseline_tfidf_logreg.joblib"
    if not model_path.exists():
        raise SystemExit("model not found -- run python scripts/train_evaluate.py first")

    pipeline = joblib.load(model_path)
    probabilities = pipeline.predict_proba([text])[0]
    classes = list(pipeline.named_steps["clf"].classes_)
    ranked = sorted(zip(classes, probabilities), key=lambda pair: pair[1], reverse=True)

    print(f"\nticket: {text}\n")
    for label, probability in ranked:
        bar = "#" * int(round(probability * 30))
        print(f"  {DISPLAY_NAME[label]:<20} {probability:6.1%}  {bar}")
    print(f"\nrouted to: {DISPLAY_NAME[ranked[0][0]]}")


if __name__ == "__main__":
    main()
