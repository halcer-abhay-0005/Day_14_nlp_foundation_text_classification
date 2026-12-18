# Task A — Label and text audit

Generated from `data/tickets_raw.csv` before any cleaning.

## Snapshot

- Rows: **624**, columns: **5**
- Canonical classes after normalising spellings: **5**
- Unknown label spellings: **0**
- Blank or placeholder descriptions: **4**
- Exact duplicate rows (`description` + `label`): **14**
- Repeated descriptions with a different label: **6**

## Class counts (canonical)

| Class | Tickets |
|---|---|
| Account Access | 126 |
| Billing | 130 |
| Cancellation | 118 |
| Shipping & Delivery | 121 |
| Technical | 129 |

Largest / smallest = **130 / 118**
(ratio 1.1:1). That is close to balanced, so accuracy is
not misleading on this dataset. Macro F1 is still the headline number: it weighs
all five classes equally and will not let one weak class hide behind four strong
ones, which is what matters once this model meets a real queue.

## Label spellings in the raw export

| Raw value | Rows |
|---|---|
| ` billing` | 29 |
| `Account Access` | 30 |
| `Account access ` | 24 |
| `BILLING` | 20 |
| `Billing` | 30 |
| `Billing ` | 26 |
| `Cancellation` | 31 |
| `Cancellations` | 22 |
| `Shipping` | 24 |
| `Shipping & Delivery` | 27 |
| `TECHNICAL` | 35 |
| `Technical` | 31 |
| `Technical ` | 35 |
| `account access` | 34 |
| `account_access` | 38 |
| `billing` | 25 |
| `cancellation` | 28 |
| `cancellation ` | 37 |
| `shipping ` | 32 |
| `shipping_delivery` | 38 |
| `technical` | 28 |

The export mixes case, trailing spaces and "Shipping" vs "Shipping & Delivery".
If these are left alone, the model learns 21 labels instead of 5, per-class
metrics are split across spellings, and "Shipping" and "Shipping & Delivery"
count as different answers. Canonicalising first is what makes the label set
match the business taxonomy.

## Empty descriptions

Tickets: TCK-0102, TCK-0245, TCK-0534, TCK-0587

They carry no text, so they cannot be classified from content. Dropping them is
the only honest option; imputing a label would leak the answer key into training.

## Duplicates and conflicting labels

| Description (truncated) | Canonical labels | Tickets |
|---|---|---|
| After the update the login screen is blank on my iPhone. Thanks. | account_access, billing | TCK-0431, TCK-0502 |
| Bulk delete removed the files but the storage counter did not update. The browse | account_access, technical | TCK-0443, TCK-0604 |
| Filtering by tag returns results from other tags as well. Please advise. | account_access, technical | TCK-0179, TCK-0191 |
| Password | account_access, billing | TCK-0095, TCK-0608 |
| Please stop the recurring payment on the card ending 7291. Please refund the dif | billing, shipping_delivery | TCK-0015, TCK-0066 |
| The courier says they attempted delivery but nobody rang the bell. Sent from my  | shipping_delivery, technical | TCK-0034, TCK-0343 |

Exact duplicates are safe to drop. Conflicting duplicates are not: the same
sentence with two different labels is either a data-entry error or a genuinely
ambiguous ticket, and either way it puts a ceiling on achievable accuracy. They
are resolved by majority vote, and ties are dropped rather than guessed. In this
export every conflict was a two-row tie, which is why the log below drops them in
pairs instead of picking a side.

## Description length

| min | p10 | median | p90 | max |
|---|---|---|---|---|
| 0 | 61 | 101 | 139 | 189 |

11 tickets are shorter than 25 characters, e.g. “asdfasdf”, “doesn't work”, “Password”, “Ok”, “help”, “Cancel”.
Short tickets are where a bag-of-words model has almost nothing to work with.

## Cleaning log

```
rows in: 624
label spellings canonicalised to: account_access, billing, cancellation, shipping_delivery, technical
dropped 4 blank/placeholder descriptions: ['TCK-0102', 'TCK-0245', 'TCK-0534', 'TCK-0587']
dropped 14 exact duplicate tickets
conflicting duplicate dropped entirely (tie): 'After the update the login screen is blank on my iPhone. Thanks.'
conflicting duplicate dropped entirely (tie): 'Bulk delete removed the files but the storage counter did not update. '
conflicting duplicate dropped entirely (tie): 'Filtering by tag returns results from other tags as well. Please advis'
conflicting duplicate dropped entirely (tie): 'Password'
conflicting duplicate dropped entirely (tie): 'Please stop the recurring payment on the card ending 7291. Please refu'
conflicting duplicate dropped entirely (tie): 'The courier says they attempted delivery but nobody rang the bell. Sen'
dropped 12 rows while resolving conflicting duplicates
rows out: 594
```

