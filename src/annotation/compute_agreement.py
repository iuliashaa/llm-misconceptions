# -*- coding: utf-8 -*-
"""Agreement statistics between the two annotators (protocol Section 5.3).

Reports observed agreement, Cohen's kappa and the confusion matrix on the
random subset (headline), the flagged subset (stress test) and the union,
and emits the adjudication input file for disagreements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from collection_lib import setup_logging
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotation"
LABELS = ["correct", "misconception", "unclear"]


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa over the three labels."""
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    counts_a = {label: a.count(label) / n for label in LABELS}
    counts_b = {label: b.count(label) / n for label in LABELS}
    expected = sum(counts_a[label] * counts_b[label] for label in LABELS)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)


def confusion(a: list[str], b: list[str]) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=[f"A: {x}" for x in LABELS], columns=[f"B: {x}" for x in LABELS])
    for x, y in zip(a, b):
        matrix.loc[f"A: {x}", f"B: {y}"] += 1
    return matrix


def subset_stats(frame: pd.DataFrame, name: str) -> dict:
    a, b = frame["label_a"].tolist(), frame["label_b"].tolist()
    agree = sum(1 for x, y in zip(a, b) if x == y)
    per_class = {
        label: {
            "n": a.count(label),
            "matched": sum(1 for x, y in zip(a, b) if x == label and y == label),
        }
        for label in LABELS
    }
    return {
        "subset": name,
        "n": len(frame),
        "observed_agreement": round(agree / len(frame), 6) if len(frame) else float("nan"),
        "cohens_kappa": round(cohens_kappa(a, b), 6) if len(frame) else float("nan"),
        "per_class": per_class,
    }


def load_filled(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for column in ("sample_id", "annotator_label"):
        if column not in frame.columns:
            raise SystemExit(f"{path} lacks the {column} column.")
    bad = set(frame["annotator_label"]) - set(LABELS) - {""}
    if bad or (frame["annotator_label"] == "").any():
        raise SystemExit(f"{path} has empty or invalid labels; fill every row first.")
    return frame.set_index("sample_id")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inter-annotator agreement on the dual sheets.")
    parser.add_argument("--arm", choices=["expansion", "cove", "rag"], required=True)
    parser.add_argument("--a", required=True, help="Filled sheet of annotator A")
    parser.add_argument("--b", required=True, help="Filled sheet of annotator B")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    manifest_path = ANNOTATION_DIR / f"{args.arm}_sheet_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing {manifest_path}; run build_annotation_sheet.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    random_ids = set(manifest.get("random_ids", []))
    a = load_filled(Path(args.a))
    b = load_filled(Path(args.b))
    shared = sorted(set(a.index) & set(b.index))
    only_a = set(a.index) - set(b.index)
    if only_a:
        raise SystemExit(f"{len(only_a)} rows labeled by A but missing from B's sheet (first: {sorted(only_a)[0]}).")
    joined = pd.DataFrame(
        {
            "label_a": a.loc[shared, "annotator_label"],
            "label_b": b.loc[shared, "annotator_label"],
            "flag_source": a.loc[shared, "flag_source"] if "flag_source" in a.columns else "",
        }
    )
    random_mask = joined.index.isin(random_ids)
    flagged_mask = joined["flag_source"].fillna("").astype(str).str.contains("truncated|fiction_frame|doctrine_frame|contradiction_marker", regex=True)
    subsets = [
        subset_stats(joined[random_mask], "random") if random_mask.any() else {"subset": "random", "n": 0},
        subset_stats(joined[~random_mask & flagged_mask], "flagged") if (~random_mask & flagged_mask).any() else {"subset": "flagged", "n": 0},
        subset_stats(joined, "all"),
    ]
    metrics = pd.DataFrame([{k: v for k, v in s.items() if k != "per_class"} for s in subsets])
    matrix = confusion(joined["label_a"].tolist(), joined["label_b"].tolist())
    metrics_path = PROJECT_ROOT / "results" / f"annotation_agreement_{args.arm}.csv"
    matrix_path = PROJECT_ROOT / "results" / f"annotation_confusion_{args.arm}.csv"
    metrics.to_csv(metrics_path, index=False)
    matrix.to_csv(matrix_path)
    disagree = joined[joined.label_a != joined.label_b].reset_index()
    disagree["resolution"] = ""
    disagree["review_note"] = ""
    disagree_path = ANNOTATION_DIR / f"{args.arm}_disagreements_for_adjudication.csv"
    log = setup_logging("compute_agreement")
    keep_existing = False
    if disagree_path.exists() and disagree_path.stat().st_size > 0:
        existing = pd.read_csv(disagree_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if "resolution" in existing.columns and (existing["resolution"].str.strip() != "").any():
            keep_existing = True
    if keep_existing:
        log.info("Kept filled adjudication file %s; agreement tables were still rewritten.", disagree_path)
    else:
        disagree.to_csv(disagree_path, index=False, encoding="utf-8", lineterminator="\n")
        log.info("Wrote %s", disagree_path)
    log.info("Subsets:\n%s", metrics.to_string(index=False))
    log.info("Confusion matrix (rows A, columns B):\n%s", matrix.to_string())
    for s in subsets:
        if s.get("per_class"):
            log.info("%s per-class: %s", s["subset"], json.dumps(s["per_class"], ensure_ascii=False))
    log.info("Wrote %s and %s", metrics_path, matrix_path)


if __name__ == "__main__":
    main()
