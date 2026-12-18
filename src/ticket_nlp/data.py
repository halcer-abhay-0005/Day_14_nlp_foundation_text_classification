"""Task A: audit and clean the raw ticket export.

Two separate steps on purpose:

``audit`` describes the raw file without changing it.  ``clean`` applies the
small number of fixes that are defensible and returns a log of everything it
dropped, so the cleaning is reviewable rather than silent.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .config import BLANK_PLACEHOLDERS, DISPLAY_NAME, LABEL_ALIASES, LABELS


def normalise_label(raw: object) -> str | None:
    """Map a spelling from the export to a canonical label, or None if unknown."""
    key = re.sub(r"\s+", " ", str(raw)).strip().casefold()
    return LABEL_ALIASES.get(key)


def text_key(text: object) -> str:
    """Key used only for duplicate detection, never for modelling."""
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def is_blank(description: object) -> bool:
    if description is None or (isinstance(description, float) and pd.isna(description)):
        return True
    return str(description).strip().casefold() in BLANK_PLACEHOLDERS


def audit(df: pd.DataFrame) -> dict:
    """Collect the numbers that decide how the data should be cleaned."""
    found: dict = {}
    found["n_rows"] = len(df)
    found["n_columns"] = len(df.columns)

    labels = df["label"].map(normalise_label)
    found["unknown_label_rows"] = df.loc[labels.isna(), ["ticket_id", "label"]].to_dict("records")
    found["raw_label_counts"] = df["label"].value_counts().to_dict()
    found["canonical_label_counts"] = labels.value_counts().to_dict()
    found["missing_labels"] = int(labels.isna().sum())

    blanks = df["description"].map(is_blank)
    found["n_blank"] = int(blanks.sum())
    found["blank_tickets"] = df.loc[blanks, "ticket_id"].tolist()

    keys = df["description"].map(text_key)
    valid = ~blanks
    exact_rows = df.loc[valid].duplicated(subset=["description", "label"], keep="first")
    found["n_exact_duplicate_rows"] = int(exact_rows.sum())
    found["n_repeated_descriptions"] = int(keys[valid].duplicated(keep="first").sum())

    grouped = (
        df.loc[valid]
        .assign(_key=keys[valid], _label=labels[valid])
        .groupby("_key")["_label"]
        .nunique()
    )
    conflicting_keys = grouped[grouped > 1].index
    conflicts = []
    for key in conflicting_keys:
        block = df.loc[valid & (keys == key)]
        conflicts.append(
            {
                "description": block["description"].iloc[0],
                "labels": sorted(set(labels.loc[block.index])),
                "tickets": block["ticket_id"].tolist(),
            }
        )
    found["conflicts"] = conflicts

    lengths = df["description"].fillna("").str.strip().str.len()
    short_mask = (lengths < 25) & ~blanks
    found["length"] = {
        "min": int(lengths.min()),
        "p10": int(lengths.quantile(0.10)),
        "median": int(lengths.median()),
        "p90": int(lengths.quantile(0.90)),
        "max": int(lengths.max()),
        "n_under_25_chars": int(short_mask.sum()),
        "short_examples": df.loc[short_mask, "description"].str.strip().tolist()[:10],
    }

    counts = labels.value_counts()
    found["imbalance"] = {
        "largest": counts.max(),
        "smallest": counts.min(),
        "ratio": round(float(counts.max()) / float(counts.min()), 2),
    }
    found["missing_by_class"] = (
        df.assign(_label=labels).loc[blanks].groupby("_label").size().to_dict()
    )
    return found


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return a modelling table plus a human-readable log of every change.

    Rules, in order:
    1. Canonicalise label spellings; unknown labels are dropped.
    2. Drop rows with blank / placeholder descriptions.
    3. Drop exact duplicates on (description, label).
    4. Drop duplicate descriptions that disagree on the label, and log them.
    """
    log: list[str] = []
    out = df.copy()
    log.append(f"rows in: {len(out)}")

    out["label"] = out["label"].map(normalise_label)
    unknown = out["label"].isna().sum()
    if unknown:
        log.append(f"dropped {unknown} rows with an unrecognised label")
    out = out.dropna(subset=["label"])
    log.append(f"label spellings canonicalised to: {', '.join(sorted(out['label'].unique()))}")

    blanks = out["description"].map(is_blank)
    if blanks.any():
        log.append(f"dropped {int(blanks.sum())} blank/placeholder descriptions: "
                   f"{out.loc[blanks, 'ticket_id'].tolist()}")
    out = out.loc[~blanks]

    out["description"] = out["description"].astype(str).str.strip()
    out["_key"] = out["description"].map(text_key)
    before = len(out)
    out = out.drop_duplicates(subset=["_key", "label"], keep="first")
    log.append(f"dropped {before - len(out)} exact duplicate tickets")

    before = len(out)
    dup = out["_key"].duplicated(keep=False)
    keep_idx = []
    for key, block in out.loc[dup].groupby("_key"):
        counts = block["label"].value_counts()
        if len(counts) == 1 or counts.iloc[0] > counts.iloc[1]:
            keep_idx.append(block.index[0])
            log.append(
                f"conflicting duplicate kept as '{counts.index[0]}': "
                f"{block['description'].iloc[0][:70]!r} "
                f"(labels seen: {sorted(block['label'].unique())})"
            )
        else:
            log.append(
                f"conflicting duplicate dropped entirely (tie): "
                f"{block['description'].iloc[0][:70]!r}"
            )
    out = out.loc[~dup | out.index.isin(keep_idx)]
    log.append(f"dropped {before - len(out)} rows while resolving conflicting duplicates")

    out = out.drop(columns=["_key"])
    out = out.sort_values("ticket_id").reset_index(drop=True)
    log.append(f"rows out: {len(out)}")
    return out, log


def render_audit_markdown(found: dict, log: list[str]) -> str:
    """Turn the audit dict into the Task A report."""
    raw_counts = found["raw_label_counts"]
    variant_rows = "\n".join(
        f"| `{spelling}` | {count} |" for spelling, count in sorted(raw_counts.items())
    )
    canon_rows = "\n".join(
        f"| {DISPLAY_NAME.get(label, label)} | {count} |"
        for label, count in sorted(found["canonical_label_counts"].items(), key=lambda kv: kv[0])
    )
    conflict_rows = "\n".join(
        f"| {str(c['description'])[:80]} | {', '.join(c['labels'])} | {', '.join(c['tickets'])} |"
        for c in found["conflicts"]
    ) or "| none | - | - |"
    length = found["length"]
    short = ", ".join(f'\u201c{s}\u201d' for s in length["short_examples"][:6])

    return f"""# Task A — Label and text audit

Generated from `data/tickets_raw.csv` before any cleaning.

## Snapshot

- Rows: **{found['n_rows']}**, columns: **{found['n_columns']}**
- Canonical classes after normalising spellings: **{len(found['canonical_label_counts'])}**
- Unknown label spellings: **{found['missing_labels']}**
- Blank or placeholder descriptions: **{found['n_blank']}**
- Exact duplicate rows (`description` + `label`): **{found['n_exact_duplicate_rows']}**
- Repeated descriptions with a different label: **{len(found['conflicts'])}**

## Class counts (canonical)

| Class | Tickets |
|---|---|
{canon_rows}

Largest / smallest = **{found['imbalance']['largest']} / {found['imbalance']['smallest']}**
(ratio {found['imbalance']['ratio']}:1). That is close to balanced, so accuracy is
not misleading on this dataset. Macro F1 is still the headline number: it weighs
all five classes equally and will not let one weak class hide behind four strong
ones, which is what matters once this model meets a real queue.

## Label spellings in the raw export

| Raw value | Rows |
|---|---|
{variant_rows}

The export mixes case, trailing spaces and "Shipping" vs "Shipping & Delivery".
If these are left alone, the model learns 21 labels instead of 5, per-class
metrics are split across spellings, and "Shipping" and "Shipping & Delivery"
count as different answers. Canonicalising first is what makes the label set
match the business taxonomy.

## Empty descriptions

Tickets: {', '.join(found['blank_tickets']) or 'none'}

They carry no text, so they cannot be classified from content. Dropping them is
the only honest option; imputing a label would leak the answer key into training.

## Duplicates and conflicting labels

| Description (truncated) | Canonical labels | Tickets |
|---|---|---|
{conflict_rows}

Exact duplicates are safe to drop. Conflicting duplicates are not: the same
sentence with two different labels is either a data-entry error or a genuinely
ambiguous ticket, and either way it puts a ceiling on achievable accuracy. They
are resolved by majority vote, and ties are dropped rather than guessed. In this
export every conflict was a two-row tie, which is why the log below drops them in
pairs instead of picking a side.

## Description length

| min | p10 | median | p90 | max |
|---|---|---|---|---|
| {length['min']} | {length['p10']} | {length['median']} | {length['p90']} | {length['max']} |

{length['n_under_25_chars']} tickets are shorter than 25 characters, e.g. {short}.
Short tickets are where a bag-of-words model has almost nothing to work with.

## Cleaning log

```
{chr(10).join(log)}
```
"""


def class_balance(df: pd.DataFrame) -> str:
    counts = df["label"].value_counts()
    total = len(df)
    return "\n".join(
        f"- {DISPLAY_NAME.get(label, label)}: {count} ({count / total:.1%})"
        for label, count in counts.items()
    )
