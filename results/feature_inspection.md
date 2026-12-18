# Feature inspection

Each block shows the non-zero TF-IDF features for one holdout ticket,
the weight that term carries for the predicted class, and the resulting
contribution (tf-idf x weight). Contributions are what actually move the
decision; a high tf-idf value with a near-zero weight is just a common word.

## Confident correct prediction

**Text:** We are moving to another vendor, please cancel our annual contract. This should take effect at the end of the current period. Thanks.

**True:** Cancellation  |  **Predicted:** Cancellation (p=0.93)

| term | tf-idf | weight | contribution |
|---|---|---|---|
| `cancel` | 0.2219 | +4.343 | +0.9636 |
| `contract` | 0.3232 | +1.478 | +0.4777 |
| `period` | 0.3232 | +1.147 | +0.3706 |
| `effect` | 0.3232 | +1.049 | +0.3391 |
| `current` | 0.3232 | +1.049 | +0.3391 |
| `end` | 0.1992 | +1.530 | +0.3048 |
| `annual` | 0.3382 | +0.546 | +0.1848 |
| `thanks` | 0.2281 | +0.676 | +0.1541 |

## Confident wrong prediction

**Text:** I am locked out of the admin console after changing my password. I have attached a screenshot of the error. Sent from my iPhone

**True:** Technical  |  **Predicted:** Account Access (p=0.91)

| term | tf-idf | weight | contribution |
|---|---|---|---|
| `password` | 0.3445 | +1.864 | +0.6422 |
| `admin` | 0.3502 | +1.631 | +0.5713 |
| `screenshot` | 0.3445 | +1.545 | +0.5322 |
| `locked` | 0.3502 | +1.199 | +0.4200 |
| `changing` | 0.3877 | +0.747 | +0.2898 |
| `error` | 0.2695 | +0.653 | +0.1760 |
| `iphone` | 0.2389 | +0.610 | +0.1456 |
| `attached` | 0.2760 | +0.478 | +0.1318 |

## Very short ticket

**Text:** 2FA

**True:** Account Access  |  **Predicted:** Account Access (p=0.68)

| term | tf-idf | weight | contribution |
|---|---|---|---|
| `2fa` | 1.0000 | +1.596 | +1.5959 |

