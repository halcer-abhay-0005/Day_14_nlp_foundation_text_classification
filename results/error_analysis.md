# Task C — Evaluation and error analysis

Holdout: 149 tickets (25%), never used for fitting or for choosing the
configuration. Primary model: TF-IDF unigrams (stop words removed, IDs/URLs
masked) + logistic regression with balanced class weights.

## Headline numbers

| Metric | Value |
|---|---|
| Macro F1 | **0.939** |
| Weighted F1 | 0.939 |
| Accuracy | 0.940 |
| Balanced accuracy | 0.940 |
| 5-fold CV macro F1 (train only) | 0.939 ± 0.012 |
| Errors | 9 / 149 (6.0%) |

The classes are close to balanced (116–122 tickets each in the cleaned file), so
accuracy and macro F1 mean nearly the same thing here. Macro F1 is still the
number I quote: all five classes carry equal weight, and a single collapsed
class cannot hide behind four healthy ones.

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Account Access | 0.935 | 0.967 | 0.951 | 30 |
| Billing | 0.966 | 0.903 | 0.933 | 31 |
| Cancellation | 0.929 | 0.897 | 0.912 | 29 |
| Shipping & Delivery | 0.906 | 1.000 | 0.951 | 29 |
| Technical | 0.966 | 0.933 | 0.949 | 30 |

Billing and Cancellation are the weak pair, in both directions. Shipping has
perfect recall but the lowest precision: it pulls in tickets that talk about
orders even when the real complaint is about money or a cancellation. That is
the expected shape for a bag-of-words model — `order`, `charged` and `cancel`
co-occur constantly in real tickets.

## Confusion matrix

Rows are actual, columns are predicted. Rendered version: `confusion_matrix.png`.

|  | Account | Billing | Cancel | Shipping | Technical |
|---|---|---|---|---|---|
| **Account** | 29 | 0 | 0 | 0 | 1 |
| **Billing** | 1 | 28 | 1 | 1 | 0 |
| **Cancellation** | 0 | 1 | 26 | 2 | 0 |
| **Shipping** | 0 | 0 | 0 | 29 | 0 |
| **Technical** | 1 | 0 | 1 | 0 | 28 |

## The nine errors, inspected one by one

| # | Ticket (shortened) | Gold | Predicted | p | What I think is happening |
|---|---|---|---|---|---|
| 1 | “locked out of the admin console after changing my password” | Technical | Account Access | 0.91 | Reads like account access; the gold label says technical. Either a label error or “admin console” was meant as a product bug. Genuinely arguable. |
| 2 | “The courier marked my order as refused but I never spoke to anyone” | Cancellation | Shipping | 0.87 | No cancellation language at all. Most likely a mislabel; the model's answer is the sensible one. |
| 3 | “Sync is stuck at uploading… happens for every user” | Account Access | Technical | 0.85 | Clearly a sync bug. Almost certainly a mislabel in the export. |
| 4 | “My October subscription box never arrived” | Cancellation | Shipping | 0.83 | A delivery failure on a subscription product. Both labels are defensible; this is a taxonomy problem, not a model problem. |
| 5 | “charged for 15 seats but our team only has 6” | Cancellation | Billing | 0.81 | Pure billing complaint. The model is right, the gold label is not. |
| 6 | “Cancel the renewal and refund the unused months” | Billing | Cancellation | 0.79 | Pure cancellation request that mentions a refund. The word `cancel` dominates, correctly. |
| 7 | “double charged for the same order and now the courier says it is lost” | Billing | Shipping | 0.60 | Two issues in one ticket. The model picked the second half; the gold picked the first. No single label is fully right. |
| 8 | “My invoice and my login are both broken, who do I talk to?” | Billing | Account Access | 0.47 | Two issues again, and the model is almost split (0.47 vs 0.24 for billing). Low confidence is the correct behaviour here. |
| 9 | “The page refreshes itself every few seconds while I am typing” | Technical | Cancellation | 0.25 | Vocabulary gap: none of the strong technical terms (`app`, `error`, `sync`, `crash`) appear, and the closing line “I would appreciate a quick reply” is shared by every class. All-zero-ish evidence, near-uniform probabilities. |

Six of the nine mistakes are made with > 0.75 confidence, and five of those six
read like gold-label errors on inspection. That pattern matters more than the
headline score: a model that is confidently wrong on text a human would label
differently is usually fighting the labels, not the language. I cannot prove it
without re-labelling the holdout, and I deliberately did not “fix” the test set —
that would turn an honest 0.94 into a fake 0.97.

If those five were corrected, accuracy on this holdout would be around 0.97. Treat
that as an estimate of the ceiling, not a result.

## The three failure types worth naming

**1. Label noise (5 of 9).** The export contains tickets whose gold label does not
match their content. This is the dominant error source, and it caps every metric
in this report. The fix is process, not modelling: a second reviewer on a sample,
a written definition of each category, and an “other / needs triage” bucket for
tickets that fit none of the five.

**2. Multi-intent tickets (2 of 9).** Tickets 7 and 8 contain two unrelated
problems. Forcing them into one label throws information away and makes the
“error” partly artificial. If the routing decision really needs both, this should
be multi-label (one-vs-rest with a threshold per class) or split into two tickets
at intake.

**3. Vocabulary gap (1 of 9).** Ticket 9 shares no distinctive term with the
training data. With only 8.4 non-zero features per ticket on average, a sentence
made of generic words becomes a near-zero vector and the prediction is decided by
the intercept. Six percent of holdout tokens are outside the 459-term vocabulary;
most are product names and typos, and that is the price of a `min_df=2` cut-off.

## What I would change next

- Review the suspect labels with a second annotator before touching the model.
  Five tickets is 3.4% of the holdout, which is bigger than any modelling gain
  available in this exercise.
- Add an “abstain” path for low confidence. Ticket 9 at p=0.25 should go to a
  human; the threshold has to be picked on a validation split, not on this
  holdout, and it trades coverage for precision.
- Support multi-label routing, or at least flag tickets containing `and` plus two
  class keyword groups.
- Revisit bigrams only after the dataset is ten times larger. The ablation shows
  they hurt at 445 training rows.

## Reproducing this

```bash
python scripts/run_audit.py
python scripts/train_evaluate.py
python scripts/run_ablation.py
```

Seed 42, one stratified 75/25 split, one model. `results/predictions_test.csv`
contains every holdout prediction with per-class probabilities, so any row above
can be traced back to the model output rather than to this write-up.
