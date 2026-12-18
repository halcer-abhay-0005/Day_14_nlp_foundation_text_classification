"""Task A runner: audit the raw export and write the cleaned modelling table."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from ticket_nlp.config import CLEAN_PATH, RAW_PATH, RESULTS_DIR
from ticket_nlp.data import audit, clean, render_audit_markdown


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_PATH)
    found = audit(raw)
    cleaned, log = clean(raw)

    cleaned.to_csv(CLEAN_PATH, index=False)
    (RESULTS_DIR / "audit_report.md").write_text(render_audit_markdown(found, log) + "\n")
    (RESULTS_DIR / "cleaning_log.txt").write_text("\n".join(log) + "\n")

    print(f"raw rows:            {len(raw)}")
    print(f"blank descriptions:  {found['n_blank']}")
    print(f"exact duplicates:    {found['n_exact_duplicate_rows']}")
    print(f"conflicting labels:  {len(found['conflicts'])}")
    print(f"class counts:        {found['canonical_label_counts']}")
    print(f"clean rows:          {len(cleaned)}")
    print(f"clean class counts:  {cleaned['label'].value_counts().to_dict()}")
    print(f"wrote {CLEAN_PATH}")
    print(f"wrote {RESULTS_DIR / 'audit_report.md'}")


if __name__ == "__main__":
    main()
