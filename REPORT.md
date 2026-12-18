# Day 14 — Daily report - NLP Foundation Text Classification

- **Developer:** Abhay Gour
- **Assignment:** Day 13 daily report - ann project pretraining transfer learning
- **Date:** 2026-12-18
- **Repository URL:** https://github.com/halcer-abhay-0005/Day_14_nlp_foundation_text_classification.git
- **Latest commit hash:** `842579d`
- **Pull Request:** N/A — no pull request created

## Topics learned

- What text normalisation actually changes, and where each change can bite:
  lowercasing, accent stripping, stop words, stemming, and masking IDs.
- Sparse representations: bag of words, n-grams, TF-IDF weighting, `min_df`,
  sublinear term frequency, and what a feature vector really contains.
- Why vectorisation belongs inside a cross-validated pipeline, and how leakage
  sneaks in through IDF weights.
- Choosing metrics when classes are close to balanced but not identical, and why
  macro F1 is still the number to quote.
- Error analysis as a measurement tool: separating label noise, multi-intent
  tickets, and vocabulary gaps instead of treating every mistake as a model bug.

## What I can explain without notes

- TF-IDF as term frequency times inverse document frequency, and why a term that
  is frequent in one ticket but rare across the corpus gets the highest weight.
- The leakage argument for `Pipeline`: fitting the vectorizer on train only, and
  refitting it inside every CV fold.
- Why accuracy is not automatically the wrong metric on a 1.1:1 split, and why
  macro F1 is still the safer headline.
- How label noise caps measured performance and makes confident mistakes look
  like model failures when they are annotation failures.
- Why the custom `preprocessor` disabled scikit-learn's lowercasing, and how the
  duplicate `The`/`the` features gave it away.

## Implementation completed

- `data/tickets_raw.csv`: 624 synthetic support tickets across five departments,
  deliberately messy (label spelling variants, blanks, duplicates, contradictions,
  short tickets, ~4% confused labels).
- Task A: audit (`results/audit_report.md`) and cleaning log; 594 rows retained.
- Task B: TF-IDF (unigrams, stop words removed, IDs/URLs masked) + logistic
  regression with balanced class weights, wrapped in one pipeline.
- Task C: per-class metrics, confusion matrix, per-ticket probabilities, and a
  written review of all nine holdout errors.
- Extras: preprocessing ablation over eight variants, a `predict.py` CLI, 47
  tests, pinned dependencies, run metadata with hashes.

## Tests and experiment results

- `python -m pytest`: **47 passed** (label normalisation, blank/duplicate
  handling, split stratification, leakage, determinism, probability sanity,
  per-class floors, saved-artefact consistency).
- Holdout (149 tickets): macro F1 **0.939**, accuracy **0.940**, balanced
  accuracy **0.940**, 9 errors.
- 5-fold CV on train: macro F1 **0.939 ± 0.012**.
- Dummy baseline: 0.208 accuracy, 0.069 macro F1.
- Naive Bayes 0.933, linear SVC 0.939. The representation is doing the work, not
  the classifier.
- Ablation: all variants between 0.932 and 0.944 CV macro F1, i.e. within one or
  two tickets. Bigrams were the weakest relative to their cost.

## One bug and its root cause

**Symptom.** The feature inspection showed `The` with a weight of +1.27 for
Shipping, sitting next to `the` in the vocabulary. Stop-word removal had clearly
not applied to it.

**Root cause.** `TfidfVectorizer(lowercase=True)` implements lowercasing inside
its default preprocessor. Passing `preprocessor=normalize_text` replaces that
default function, so `lowercase=True` and `strip_accents` were silently ignored.
Every capitalised sentence opener became its own feature, and the English
stop-word list (which is lowercase) missed them.

**Fix.** `normalize_text` now lowercases and strips accents itself, after masking
IDs. A regression test asserts that every vocabulary term is lowercase and that
`The` is absent. This is also a reminder that `Pipeline` protects against
train/test leakage, not against misconfigured steps inside it.

## One design decision and why

I shipped unigrams with stop words removed even though Porter stemming scored
0.944 against 0.939. The difference is one or two tickets and well inside the
±0.012 fold spread, while stemming turns `charging` into `charg` across 448
features. Since the deliverable is an interpretable baseline whose main job is
error analysis, readable features are worth more than a noise-level score gain.
The choice is recorded in `results/ablation.md` so it can be revisited with more
data.

## Blocker and what I tried

The blocker was the error ceiling: after 0.94, further tuning moved nothing. I
tried bigrams, keeping stop words, stemming, character n-grams, Naive Bayes and
an SVC. All of it landed within about a point, and inspection showed why: five of the
nine holdout errors are tickets whose gold label contradicts the text. That is a
measurement problem, not a modelling problem, so I stopped tuning and wrote the
error analysis instead. I did not relabel the holdout, because that would turn an
honest 0.94 into a meaningless 0.97.

## Tomorrow's plan

- Move from sparse TF-IDF to dense representations (word vectors or a small
  transformer) and compare on exactly this split, so the difference is meaningful.
- Carve out a validation split for the abstain threshold; the current holdout
  must stay untouched until the final comparison.
- Get a second pair of eyes on 50 tickets to estimate label noise properly, and
  decide whether multi-intent tickets need a multi-label head.

---

# Technical viva

## 1. Why can aggressive text normalisation hurt?

Because normalisation deletes distinctions, and some of those distinctions are
the label. Removing stop words deletes `not`, `no` and `never`, so "the package
did not arrive" and "the package did arrive" become nearly the same vector.
Stemming merges words that mean different things (`universe` and `university` both
become `univers`). Lowercasing merges case-sensitive identifiers, and masking all
digits removes amounts, error codes and versions. Each merge shrinks the vocabulary and
increases collisions between classes, which can look like a simpler model but
shows up as lower precision on the classes that were separated by the removed
detail. In this project I still remove stop words because the data tolerates it
(0.939 vs 0.932), but that is a measured property of this dataset, not a general
rule.

## 2. What does TF-IDF emphasize?

Terms that are frequent in the current document but rare in the corpus. TF alone
favours any repeated word, including "the"; IDF divides by how many documents
contain the term, so ubiquitous words collapse toward zero. The product gives
high weight to discriminative vocabulary: in this model `cancel` carries +4.3 for
Cancellation, while `reply` carries +0.33. `sublinear_tf` damps repetition so a
word repeated ten times is not ten times as important, and the L2 norm stops long
tickets from dominating by sheer length. It emphasizes salience, not meaning: it
has no idea that "cancel" and "stop" are related.

## 3. Why use a pipeline for vectorization and classification?

Three reasons. First, leakage: `fit` on a pipeline fits the vectorizer on the
training fold only, so vocabulary and IDF weights never see validation or test
text. Doing it by hand is where people accidentally fit TF-IDF on the full corpus
before splitting. Second, consistency: the same object applies the same
normalisation, vocabulary and weighting at inference, so training and serving
cannot drift apart. Third, composability: cross-validation and grid search treat
the whole thing as one estimator, and `predict_proba` returns probabilities in
the classifier's class order with no manual reindexing. A pipeline does not
protect you from a bad step configuration, as the lowercasing bug showed, but it
removes a whole class of split-related mistakes.

## 4. How does label noise affect evaluation?

Metrics score agreement with the labels, not with the truth, so noise puts a
ceiling on every number. A model can be penalised for being right (five of the
nine holdout errors here), and a genuinely better model can look equal to a worse
one because both are wrong on the same mislabelled rows. Noise in training
teaches the model the wrong boundary; noise in the test set makes the estimate
unstable and pessimistic; macro F1 punishes minority-class noise hardest. The
practical responses are measuring inter-annotator agreement, auditing a sample of
labels, preferring metrics that are robust to noise, and reporting an estimate of
the label-noise ceiling next to the score. Here the honest statement is: 0.939
measured, roughly 0.97 if the five suspect labels were corrected.

---

# Acceptance criteria

- [x] **Preprocessing is fit only within the training workflow.** Vectorizer and
      classifier are one `Pipeline`; CV refits per fold. The leakage test asserts
      that an invented token absent from training is out-of-vocabulary and
      contributes no features.
- [x] **Metrics are appropriate for class distribution.** 116–122 tickets per
      class, so accuracy is meaningful; macro F1 and balanced accuracy are
      reported alongside it, plus per-class precision/recall/F1 and the full
      confusion matrix.
- [x] **Misclassified examples are inspected.** All nine holdout errors are
      listed with text, gold label, prediction, confidence and a written verdict
      in `results/error_analysis.md`; raw rows are in `results/misclassified.csv`.
- [x] **Baseline is reproducible.** Seed 42, one stratified split, pinned
      dependencies, SHA-256 hashes and library versions in
      `results/run_metadata.json`, and a determinism test.
- [x] **Limitations are explicit.** Eight limitations in the README, including
      label noise, negation removal, vocabulary drift, uncalibrated confidence
      and the missing abstain path.

# Submission checklist

- [x] Source committed to Git with a meaningful commit message.
- [x] Tests and experiment outputs saved: `results/` plus console logs in
      `results/run_log.txt` and `results/test_output.txt`.
- [x] README covers setup, assumptions and limitations.
- [x] Confusion matrix image, audit report and ablation table included as
      verifiable evidence.
- [x] The implementation can be explained without reading it line by line: the
      pipeline is four steps (normalise, vectorise, weight, classify) and the
      report above explains each one.
