# -*- coding: utf-8 -*-
"""Promote the reviewed annotator-A sheet to the canonical annotation files.

After annotator A has reviewed the full sheet (every `annotator_label` filled),
this script copies the labels into the two files the protocol reads:

- ``data/annotation/{arm}_full_sheet.csv``        (read by merge_labels.py)
- ``data/annotation/{arm}_annotator_A_sheet.csv`` (read by compute_agreement.py)

Copying rather than renaming keeps the row set of the A-subset sheet identical
to annotator B's sheet, which compute_agreement.py requires.

Usage (repo root, venv active):
    python -u src/annotation/promote_a_sheet.py --arm expansion
    python -u src/annotation/promote_a_sheet.py --arm cove
    python -u src/annotation/promote_a_sheet.py --arm rag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotation"


def read_sheet(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["expansion", "cove", "rag"], required=True)
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    reviewed_path = ANNOTATION_DIR / f"{args.arm}_full_sheet_annotatorA.csv"
    reviewed = read_sheet(reviewed_path)
    empty = int((reviewed["annotator_label"] == "").sum())
    if empty:
        raise SystemExit(f"{empty} rows of the reviewed A sheet are still empty; finish the review first.")

    labels = dict(zip(reviewed["sample_id"], reviewed["annotator_label"]))
    notes = dict(zip(reviewed["sample_id"], reviewed["annotator_notes"]))

    full_path = ANNOTATION_DIR / f"{args.arm}_full_sheet.csv"
    full = read_sheet(full_path)
    for idx, sid in full["sample_id"].items():
        full.at[idx, "annotator_label"] = labels[sid]
        full.at[idx, "annotator_notes"] = notes[sid]
    full.to_csv(full_path, index=False, encoding="utf-8", lineterminator="\n")

    subset_path = ANNOTATION_DIR / f"{args.arm}_annotator_A_sheet.csv"
    subset = read_sheet(subset_path)
    missing = [sid for sid in subset["sample_id"] if sid not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} subset rows are absent from the full sheet (first: {missing[0]}).")
    for idx, sid in subset["sample_id"].items():
        subset.at[idx, "annotator_label"] = labels[sid]
        subset.at[idx, "annotator_notes"] = notes[sid]
    subset.to_csv(subset_path, index=False, encoding="utf-8", lineterminator="\n")

    print(
        f"{args.arm}: full sheet {int((full['annotator_label'] != '').sum())}/{len(full)} labeled, "
        f"A subset {int((subset['annotator_label'] != '').sum())}/{len(subset)} labeled"
    )


if __name__ == "__main__":
    main()
