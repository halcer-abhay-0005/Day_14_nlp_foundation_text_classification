"""Task B/C helpers: preprocessing, pipeline construction and evaluation."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import CV_FOLDS, DISPLAY_NAME, LABELS, SEED, TEST_SIZE

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
LONG_NUMBER_RE = re.compile(r"\b\d{4,}\b")
TICKET_RE = re.compile(r"\b(?:tck|inc|case)[-_ ]?\d+\b", re.IGNORECASE)


def normalize_text(text: object) -> str:
    """Light, loss-aware normalisation.

    We mask things that are unique per ticket (URLs, emails, order numbers)
    because they cannot generalise, but we deliberately keep currency amounts,
    product words and negations.  We do not stem or lemmatise: error codes and
    product names ("headphones", "export", "invoice") are exactly the signal a
    stemmer tends to flatten.

    Lowercasing and accent stripping happen here on purpose.  Passing a custom
    ``preprocessor`` replaces scikit-learn's default one, so ``lowercase=True``
    and ``strip_accents`` would otherwise be silently ignored -- which is how
    ``The`` ended up in the vocabulary next to ``the``.
    """
    text = "" if text is None else str(text)
    text = TICKET_RE.sub(" <ticket> ", text)
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    text = LONG_NUMBER_RE.sub(" <num> ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().lower()


def make_vectorizer(
    ngram_range: tuple[int, int] = (1, 2),
    stop_words: str | None = "english",
    min_df: int = 2,
    preprocessor=None,
    analyzer: str = "word",
) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        preprocessor=preprocessor,
        ngram_range=ngram_range,
        stop_words=stop_words,
        min_df=min_df,
        sublinear_tf=True,
        analyzer=analyzer,
    )


def make_classifier(kind: str = "logreg"):
    if kind == "logreg":
        return LogisticRegression(
            C=2.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
        )
    if kind == "nb":
        return MultinomialNB(alpha=0.3)
    if kind == "svc":
        return LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)
    if kind == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"unknown classifier: {kind}")


def build_pipeline(
    classifier: str = "logreg",
    ngram_range: tuple[int, int] = (1, 1),
    stop_words: str | None = "english",
    min_df: int = 2,
    use_normalizer: bool = True,
    analyzer: str = "word",
) -> Pipeline:
    """Vectorizer + classifier as one object.

    Keeping them in one pipeline is what guarantees the vectorizer is fitted on
    training folds only -- fitting TF-IDF on the full corpus would leak
    vocabulary and IDF weights from the test set.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                make_vectorizer(
                    ngram_range=ngram_range,
                    stop_words=stop_words,
                    min_df=min_df,
                    preprocessor=normalize_text if use_normalizer else None,
                    analyzer=analyzer,
                ),
            ),
            ("clf", make_classifier(classifier)),
        ]
    )


def split_data(df: pd.DataFrame):
    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df["label"],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def cross_validate_pipeline(pipeline: Pipeline, train: pd.DataFrame) -> dict:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = cross_validate(
        pipeline,
        train["description"],
        train["label"],
        cv=cv,
        scoring={"macro_f1": "f1_macro", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
        n_jobs=1,
        return_train_score=False,
    )
    out = {}
    for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
        values = scores[f"test_{metric}"]
        out[metric] = {"mean": float(values.mean()), "std": float(values.std())}
        out[f"{metric}_folds"] = [float(v) for v in values]
    return out


def evaluate(pipeline: Pipeline, test: pd.DataFrame) -> dict:
    """Fit is *not* done here on purpose -- callers fit on train first."""
    preds = pipeline.predict(test["description"])
    proba = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(test["description"])

    report_dict = classification_report(
        test["label"], preds, labels=list(LABELS), output_dict=True, zero_division=0
    )
    report_text = classification_report(
        test["label"], preds, labels=list(LABELS), zero_division=0, digits=3
    )
    cm = confusion_matrix(test["label"], preds, labels=list(LABELS))

    return {
        "predictions": preds,
        "probabilities": proba,
        "report_dict": report_dict,
        "report_text": report_text,
        "confusion_matrix": cm,
        "macro_f1": float(f1_score(test["label"], preds, average="macro")),
        "weighted_f1": float(f1_score(test["label"], preds, average="weighted")),
        "accuracy": float(accuracy_score(test["label"], preds)),
        "balanced_accuracy": float(balanced_accuracy_score(test["label"], preds)),
    }


def top_features(pipeline: Pipeline, k: int = 12) -> pd.DataFrame:
    """Highest-weight terms per class.  Works for linear classifiers only."""
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        raise TypeError("top_features needs a linear model with coef_")
    names = vec.get_feature_names_out()
    rows = []
    for class_index, class_name in enumerate(clf.classes_):
        weights = clf.coef_[class_index]
        order = np.argsort(weights)[::-1][:k]
        rows.append(
            {
                "class": class_name,
                "top_terms": ", ".join(f"{names[i]} ({weights[i]:+.2f})" for i in order),
            }
        )
    return pd.DataFrame(rows)


def explain_ticket(pipeline: Pipeline, text: str, k: int = 10) -> pd.DataFrame:
    """Show the non-zero TF-IDF features for one ticket and their class weights."""
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    matrix = vec.transform([text])
    names = vec.get_feature_names_out()
    predicted = pipeline.predict([text])[0]
    class_index = list(clf.classes_).index(predicted)
    coef = clf.coef_[class_index]

    nz = matrix.nonzero()[1]
    if len(nz) == 0:
        return pd.DataFrame(columns=["term", "tfidf", "weight", "contribution"])
    values = matrix[0, nz].toarray().ravel()
    contributions = values * coef[nz]
    order = np.argsort(contributions)[::-1]
    display = DISPLAY_NAME.get(predicted, predicted)
    return pd.DataFrame(
        {
            "term": [names[nz[i]] for i in order],
            "tfidf": [round(float(values[i]), 4) for i in order],
            "weight": [round(float(coef[nz[i]]), 3) for i in order],
            "contribution": [round(float(contributions[i]), 4) for i in order],
            "class": display,
        }
    ).head(k)


def class_names(display: bool = True) -> list[str]:
    return [DISPLAY_NAME[label] if display else label for label in LABELS]
