"""Task B/C invariants: leakage, reproducibility, sanity of the baseline."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score

from ticket_nlp.config import LABELS, MODELS_DIR, SEED
from ticket_nlp.model import (
    build_pipeline,
    explain_ticket,
    normalize_text,
    split_data,
)


def test_split_is_disjoint_and_stratified(clean_df):
    train, test = split_data(clean_df)
    assert len(train) + len(test) == len(clean_df)
    assert set(train["ticket_id"]).isdisjoint(set(test["ticket_id"]))
    assert set(test["label"].unique()) == set(LABELS)

    overall = clean_df["label"].value_counts(normalize=True)
    in_test = test["label"].value_counts(normalize=True)
    assert (in_test - overall).abs().max() < 0.05


def test_split_is_reproducible(clean_df):
    a_train, a_test = split_data(clean_df)
    b_train, b_test = split_data(clean_df)
    assert a_train["ticket_id"].tolist() == b_train["ticket_id"].tolist()
    assert a_test["ticket_id"].tolist() == b_test["ticket_id"].tolist()


def test_normalisation_lowercases_and_masks_identifiers():
    text = "Order 88213 for MAYA@Example.com see https://example.com/t/9 TCK-4471"
    out = normalize_text(text)
    assert out == out.lower()
    assert "<num>" in out and "<email>" in out and "<url>" in out and "<ticket>" in out
    assert "88213" not in out and "example.com" not in out


def test_normalisation_keeps_amounts_and_negations():
    assert "$49.00" in normalize_text("Charged $49.00 twice")
    assert "not" in normalize_text("The package did not arrive")


def test_vectorizer_never_sees_test_vocabulary(fitted):
    """The leakage test: a token that exists only in the test split must be OOV."""
    pipeline, train, test = fitted
    vectorizer = pipeline.named_steps["tfidf"]
    assert "zorblatron" not in vectorizer.vocabulary_
    assert vectorizer.transform(["zorblatron"]).nnz == 0

    modified = test["description"].tolist()
    modified[0] = modified[0] + " zorblatron zorblatron"
    matrix = vectorizer.transform(modified)
    assert matrix.shape == (len(modified), len(vectorizer.vocabulary_))
    assert set(pipeline.predict(modified)) <= set(LABELS)


def test_vocabulary_is_lowercase(fitted):
    """Regression test: a custom preprocessor silently disabled lowercasing."""
    vocabulary = fitted[0].named_steps["tfidf"].vocabulary_
    assert all(term == term.lower() for term in vocabulary)
    assert "The" not in vocabulary


def test_pipeline_handles_unseen_text(fitted):
    pipeline = fitted[0]
    for text in ["zzz qqq", "", "2FA", "a" * 500]:
        assert pipeline.predict([text])[0] in LABELS


def test_probabilities_are_valid(fitted):
    pipeline, _, test = fitted
    proba = pipeline.predict_proba(test["description"])
    assert proba.shape == (len(test), len(LABELS))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_baseline_beats_the_dummy(fitted):
    pipeline, train, test = fitted
    preds = pipeline.predict(test["description"])
    baseline_f1 = f1_score(test["label"], preds, average="macro")

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train["description"], train["label"])
    dummy_f1 = f1_score(test["label"], dummy.predict(test["description"]), average="macro")

    assert dummy_f1 < 0.2, "the dummy should only get one class right"
    assert baseline_f1 > 0.85, f"baseline macro F1 regressed to {baseline_f1:.3f}"
    assert baseline_f1 > dummy_f1 + 0.5


def test_every_class_is_recovered(fitted):
    pipeline, _, test = fitted
    preds = pipeline.predict(test["description"])
    per_class = f1_score(test["label"], preds, average=None, labels=list(LABELS))
    assert (per_class > 0.75).all(), dict(zip(LABELS, np.round(per_class, 3)))


def test_fit_is_deterministic(clean_df):
    train, test = split_data(clean_df)
    a = build_pipeline()
    b = build_pipeline()
    a.fit(train["description"], train["label"])
    b.fit(train["description"], train["label"])
    assert a.predict(test["description"]).tolist() == b.predict(test["description"]).tolist()
    assert list(a.named_steps["tfidf"].vocabulary_) == list(b.named_steps["tfidf"].vocabulary_)


def test_feature_explanation_is_sorted_and_grounded(fitted):
    pipeline, _, test = fitted
    sample = test["description"].iloc[0]
    table = explain_ticket(pipeline, sample, k=10)
    assert not table.empty
    assert (table["tfidf"] > 0).all()
    assert table["contribution"].is_monotonic_decreasing


def test_model_artifact_loads_and_matches_predictions(fitted):
    path = MODELS_DIR / "baseline_tfidf_logreg.joblib"
    if not path.exists():
        pytest.skip("run scripts/train_evaluate.py to create the artefact")
    pipeline, _, test = fitted
    saved = joblib.load(path)
    assert saved.predict(test["description"]).tolist() == pipeline.predict(test["description"]).tolist()


def test_seed_is_fixed():
    assert SEED == 42
