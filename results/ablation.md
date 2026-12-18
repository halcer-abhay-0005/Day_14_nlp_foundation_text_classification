# Preprocessing / representation ablation

5-fold stratified CV on the 445 training tickets, then one scoring pass on the 149 holdout tickets. Seed 42, 25% holdout, logistic regression with balanced class weights.

| Variant | What changed | CV macro F1 | Holdout macro F1 | Features |
|---|---|---|---|---|
| `word_1gram_raw` | lowercase only, no stop words, min_df=1 | 0.941 +/- 0.011 | 0.946 | 709 |
| `word_1gram_stop` | adds stop-word removal and min_df=2 | 0.942 +/- 0.009 | 0.940 | 459 |
| `word_1gram_nostop_norm` | chosen minus stop-word removal | 0.932 +/- 0.020 | 0.946 | 579 |
| `word_1gram_stop_norm` | chosen: unigrams + stop words + masked ids/urls | 0.939 +/- 0.011 | 0.939 | 459 |
| `word_12gram_stop_norm` | adds bigrams | 0.932 +/- 0.010 | 0.933 | 1129 |
| `word_12gram_nostop_norm` | keeps stop words (negations, 'not', 'after') | 0.935 +/- 0.013 | 0.939 | 1834 |
| `word_1gram_stem_norm` | Porter stemming instead of the stop-word list | 0.944 +/- 0.006 | 0.946 | 448 |
| `char_wb_3_5` | character 3-5 grams (robust to typos, loses word meaning) | 0.943 +/- 0.017 | 0.946 | 5573 |

Read this table as a tie-break, not a leaderboard: every word variant lands
between 0.93 and 0.95 CV macro F1 with a spread of about +/-0.01, which is
one or two tickets. Nothing here is a statistically clean win, and picking
the top row would be picking noise. The choice below is made on cost and
readability instead.

- Stemming (0.944) and character n-grams (0.943) are the top two rows, but
  stemming turns `charging` into `charg` and character n-grams need 5,573
  features with no readable terms. Both make the error analysis worse, which
  is the main thing a Day 14 baseline is for.
- Bigrams add roughly 670 features and land at the bottom of the range. With
  445 training tickets, most bigrams in the holdout were never seen in
  training. They are worth revisiting with an order of magnitude more data.
- Stop-word removal is neutral on score and cuts the vocabulary from 579 to
  459 features. It is kept for cost, with a known downside: scikit-learn's
  English list contains `not`, `no` and `never`, so negation is thrown away.
  On this dataset that costs nothing measurable; on sentiment data it would
  be a bug. The limitation is recorded in the README.

The shipped baseline is unigrams + stop words + masked IDs/URLs: 459
features, CV macro F1 0.939 +/- 0.011. The ID masking adds no measurable
accuracy, but it is the one change that matters in production -- it stops
the model from learning order numbers that will never appear again.
