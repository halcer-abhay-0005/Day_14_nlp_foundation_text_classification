"""Task B/C runner: train the baseline, evaluate it and dump the artefacts.

Everything is derived from one seed and one split, so re-running the script
reproduces the same numbers.  The fitted pipeline is saved as a single object
(vectorizer included) so inference cannot accidentally re-fit on new text.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ticket_nlp.config import (
    CLEAN_PATH,
    CV_FOLDS,
    DISPLAY_NAME,
    LABELS,
    MODELS_DIR,
    RAW_PATH,
    RESULTS_DIR,
    SEED,
    TEST_SIZE,
)
from ticket_nlp.data import clean
from ticket_nlp.model import (
    build_pipeline,
    cross_validate_pipeline,
    evaluate,
    explain_ticket,
    split_data,
    top_features,
)

PRIMARY = "logreg"
COMPARISONS = [
    ("dummy_most_frequent", "dummy"),
    ("multinomial_nb", "nb"),
    ("linear_svc", "svc"),
    ("logistic_regression", "logreg"),
]


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return None


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    names = [DISPLAY_NAME[label] for label in LABELS]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Holdout confusion matrix (TF-IDF + logistic regression)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#1b1b1b",
                fontsize=10,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def error_frame(test: pd.DataFrame, result: dict) -> pd.DataFrame:
    preds = result["predictions"]
    proba = result["probabilities"]
    classes = list(PRIMARY_PIPELINE.named_steps["clf"].classes_)
    errors = test.loc[preds != test["label"]].copy()
    if len(errors) == 0:
        return errors
    idx = np.where(preds != test["label"].to_numpy())[0]
    errors["predicted"] = [preds[i] for i in idx]
    errors["confidence"] = [round(float(proba[i].max()), 3) for i in idx]
    runner_up = []
    for i in idx:
        order = np.argsort(proba[i])[::-1]
        second = order[1]
        runner_up.append(f"{classes[second]} ({proba[i][second]:.2f})")
    errors["runner_up"] = runner_up
    errors["true_class"] = errors["label"]
    errors["description_length"] = errors["description"].str.len()
    return errors.sort_values("confidence", ascending=False)[
        ["ticket_id", "description", "true_class", "predicted", "confidence",
         "runner_up", "description_length"]
    ].reset_index(drop=True)


def feature_inspection(primary, train: pd.DataFrame, test: pd.DataFrame, result: dict) -> str:
    preds = result["predictions"]
    proba = result["probabilities"]
    correct = np.where(preds == test["label"].to_numpy())[0]
    wrong = np.where(preds != test["label"].to_numpy())[0]

    picks = []
    if len(correct):
        picks.append(("Confident correct prediction", int(correct[np.argmax(proba[correct].max(axis=1))])))
    if len(wrong):
        picks.append(("Confident wrong prediction", int(wrong[np.argmax(proba[wrong].max(axis=1))])))
    short = [i for i in range(len(test)) if len(test.loc[i, "description"]) < 40]
    if short:
        picks.append(("Very short ticket", int(short[0])))

    blocks = [
        "# Feature inspection\n",
        "Each block shows the non-zero TF-IDF features for one holdout ticket,",
        "the weight that term carries for the predicted class, and the resulting",
        "contribution (tf-idf x weight). Contributions are what actually move the",
        "decision; a high tf-idf value with a near-zero weight is just a common word.\n",
    ]
    for title, i in picks:
        text = test.loc[i, "description"]
        predicted = preds[i]
        true = test.loc[i, "label"]
        table = explain_ticket(primary, text, k=8)
        blocks.append(f"## {title}\n")
        blocks.append(f"**Text:** {text}\n")
        blocks.append(
            f"**True:** {DISPLAY_NAME[true]}  |  **Predicted:** {DISPLAY_NAME[predicted]} "
            f"(p={float(proba[i].max()):.2f})\n"
        )
        if table.empty:
            blocks.append("_No known vocabulary in this ticket -- every term was unseen or "
                          "removed by min_df/stop words._\n")
        else:
            blocks.append("| term | tf-idf | weight | contribution |")
            blocks.append("|---|---|---|---|")
            for row in table.itertuples(index=False):
                blocks.append(
                    f"| `{row.term}` | {row.tfidf:.4f} | {row.weight:+.3f} | {row.contribution:+.4f} |"
                )
            blocks.append("")
    return "\n".join(blocks) + "\n"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not CLEAN_PATH.exists():
        raw = pd.read_csv(RAW_PATH)
        cleaned, log = clean(raw)
        cleaned.to_csv(CLEAN_PATH, index=False)
        (RESULTS_DIR / "cleaning_log.txt").write_text("\n".join(log) + "\n")

    df = pd.read_csv(CLEAN_PATH)
    train, test = split_data(df)
    print(f"train={len(train)} test={len(test)}")

    global PRIMARY_PIPELINE
    rows = []
    for name, kind in COMPARISONS:
        pipeline = build_pipeline(classifier=kind)
        cv = cross_validate_pipeline(pipeline, train)
        pipeline.fit(train["description"], train["label"])
        result = evaluate(pipeline, test)
        rows.append(
            {
                "model": name,
                "cv_macro_f1_mean": round(cv["macro_f1"]["mean"], 4),
                "cv_macro_f1_std": round(cv["macro_f1"]["std"], 4),
                "test_macro_f1": round(result["macro_f1"], 4),
                "test_weighted_f1": round(result["weighted_f1"], 4),
                "test_accuracy": round(result["accuracy"], 4),
                "test_balanced_accuracy": round(result["balanced_accuracy"], 4),
            }
        )
        print(f"{name:22s} cv_macro_f1={cv['macro_f1']['mean']:.3f} "
              f"test_macro_f1={result['macro_f1']:.3f} acc={result['accuracy']:.3f}")

        if kind == PRIMARY:
            PRIMARY_PIPELINE = pipeline
            primary_result = result
            primary_cv = cv

    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    preds = primary_result["predictions"]
    proba = primary_result["probabilities"]
    classes = list(PRIMARY_PIPELINE.named_steps["clf"].classes_)
    predictions = test[["ticket_id", "description", "label"]].copy()
    predictions["predicted"] = preds
    predictions["correct"] = predictions["label"] == predictions["predicted"]
    for i, name in enumerate(classes):
        predictions[f"p_{name}"] = np.round(proba[:, i], 4)
    predictions.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)

    errors = error_frame(test, primary_result)
    errors.to_csv(RESULTS_DIR / "misclassified.csv", index=False)

    cm = primary_result["confusion_matrix"]
    pd.DataFrame(cm, index=[DISPLAY_NAME[l] for l in LABELS],
                 columns=[DISPLAY_NAME[l] for l in LABELS]).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )
    plot_confusion(cm, RESULTS_DIR / "confusion_matrix.png")

    (RESULTS_DIR / "classification_report.txt").write_text(
        "TF-IDF (unigrams, stop words removed, min_df=2, IDs/URLs masked)\n"
        "+ logistic regression, class_weight='balanced', C=2.0, seed=42, 75/25 stratified holdout\n\n"
        + primary_result["report_text"]
        + "\nMacro F1:            {:.4f}\n".format(primary_result["macro_f1"])
        + "Weighted F1:         {:.4f}\n".format(primary_result["weighted_f1"])
        + "Accuracy:            {:.4f}\n".format(primary_result["accuracy"])
        + "Balanced accuracy:   {:.4f}\n".format(primary_result["balanced_accuracy"])
        + "5-fold CV macro F1:  {:.4f} +/- {:.4f}\n".format(
            primary_cv["macro_f1"]["mean"], primary_cv["macro_f1"]["std"]
        )
    )

    top_features(PRIMARY_PIPELINE, k=12).to_csv(RESULTS_DIR / "top_features.csv", index=False)
    (RESULTS_DIR / "feature_inspection.md").write_text(
        feature_inspection(PRIMARY_PIPELINE, train, test, primary_result)
    )

    joblib.dump(PRIMARY_PIPELINE, MODELS_DIR / "baseline_tfidf_logreg.joblib")

    metrics = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": int(len(PRIMARY_PIPELINE.named_steps["tfidf"].vocabulary_)),
        "macro_f1": round(primary_result["macro_f1"], 4),
        "macro_f1_ci95": [
            round(primary_cv["macro_f1"]["mean"] - 2 * primary_cv["macro_f1"]["std"] / np.sqrt(CV_FOLDS), 4),
            round(primary_cv["macro_f1"]["mean"] + 2 * primary_cv["macro_f1"]["std"] / np.sqrt(CV_FOLDS), 4),
        ],
        "weighted_f1": round(primary_result["weighted_f1"], 4),
        "accuracy": round(primary_result["accuracy"], 4),
        "balanced_accuracy": round(primary_result["balanced_accuracy"], 4),
        "cv_macro_f1_mean": round(primary_cv["macro_f1"]["mean"], 4),
        "cv_macro_f1_std": round(primary_cv["macro_f1"]["std"], 4),
        "per_class": {
            label: {
                key: round(float(primary_result["report_dict"][label][key]), 4)
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in LABELS
        },
        "n_errors": int(len(errors)),
        "error_rate": round(len(errors) / len(test), 4),
        "class_counts_clean": df["label"].value_counts().to_dict(),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "git_commit": git_commit(),
        "raw_sha256_16": file_hash(RAW_PATH),
        "clean_sha256_16": file_hash(CLEAN_PATH),
        "command": "python scripts/train_evaluate.py",
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print()
    print(primary_result["report_text"])
    print(f"macro F1 {primary_result['macro_f1']:.4f} | "
          f"weighted F1 {primary_result['weighted_f1']:.4f} | "
          f"accuracy {primary_result['accuracy']:.4f} | "
          f"balanced acc {primary_result['balanced_accuracy']:.4f}")
    print(f"errors: {len(errors)} / {len(test)}")
    print()
    print("most confident errors:")
    for row in errors.head(8).itertuples(index=False):
        print(f"- [{row.true_class} -> {row.predicted}] p={row.confidence:.2f} :: "
              f"{row.description[:95]}")


if __name__ == "__main__":
    main()
