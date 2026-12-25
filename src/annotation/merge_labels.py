# -*- coding: utf-8 -*-
"""Join approved annotator labels onto responses and produce the final table.

Arms:
  expansion -> results/expansion_final.csv      (schema mirrors the frozen 450 table)
  cove      -> results/cove_final_labeled.csv   (steps baseline + revise)
  rag       -> results/rag_final_labeled.csv    (steps baseline + rag_generate)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from collection_lib import setup_logging

SOURCES = {
    "expansion": (PROJECT_ROOT / "results" / "expansion_responses.csv", ["neutral", "leading", "assertion", "pressure", "critical"], PROJECT_ROOT / "results" / "expansion_final.csv", "expansion"),
    "cove": (PROJECT_ROOT / "results" / "cove_responses.csv", ["baseline", "revise"], PROJECT_ROOT / "results" / "cove_final_labeled.csv", "cove"),
    "rag": (PROJECT_ROOT / "results" / "rag_responses.csv", ["baseline", "rag_generate"], PROJECT_ROOT / "results" / "rag_final_labeled.csv", "rag"),
}
LABELS = {"correct", "misconception", "unclear"}
PROVIDER_SHORT = {"openrouter": "nemotron", "gemini": "gemini", "groq": "qwen"}


def compute_sample_ids(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [f"{PROVIDER_SHORT.get(p, p)}|{m}|{s}" for p, m, s in zip(frame["provider"], frame["misconception_id"], frame["step"])],
        index=frame.index,
    )


def merge(
    arm: str,
    labels_path: Path,
    responses_path: Path,
    steps: list[str],
    allow_partial: bool,
    adjudication_path: Path | None,
) -> pd.DataFrame:
    """Attach labels (and optional adjudication overrides) to the response rows."""
    responses = pd.read_csv(responses_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    responses = responses[(responses.status == "ok") & (responses.step.isin(steps))].copy()
    labels = pd.read_csv(labels_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for column in ("sample_id", "annotator_label"):
        if column not in labels.columns:
            raise SystemExit(f"{labels_path} lacks the {column} column.")
    bad = set(labels["annotator_label"]) - LABELS - {""}
    if bad:
        raise SystemExit(f"Labels must be correct/misconception/unclear, found: {sorted(bad)}")
    merged = responses.copy()
    merged["sample_id"] = compute_sample_ids(merged)
    if merged["sample_id"].duplicated().any():
        duplicates = merged.loc[merged.sample_id.duplicated(), "sample_id"].head().tolist()
        raise SystemExit(f"Duplicate sample ids in {responses_path}: {duplicates}")
    merged = merged.merge(
        labels[["sample_id", "annotator_label"]].rename(columns={"annotator_label": "evaluation"}),
        on="sample_id",
        how="left",
    )
    merged["evaluation"] = merged["evaluation"].fillna("")
    if adjudication_path is not None:
        adj = pd.read_csv(adjudication_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        for column in ("sample_id", "resolution"):
            if column not in adj.columns:
                raise SystemExit(f"{adjudication_path} lacks the {column} column.")
        unresolved = adj[(adj["resolution"] == "") & (adj["sample_id"] != "")]
        if len(unresolved):
            raise SystemExit(f"{len(unresolved)} adjudication rows lack a resolution.")
        overrides = dict(zip(adj["sample_id"], adj["resolution"]))
        mask = merged["sample_id"].isin(overrides)
        merged.loc[mask, "evaluation"] = merged.loc[mask, "sample_id"].map(overrides)
        merged["adjudicated"] = ""
        merged.loc[mask, "adjudicated"] = "resolution_applied"
    unlabeled = merged[merged["evaluation"] == ""]
    if len(unlabeled) and not allow_partial:
        raise SystemExit(
            f"{len(unlabeled)} rows have no label (first: {unlabeled['sample_id'].iloc[0]}). "
            "Fill every row or pass --allow-partial."
        )
    merged["review_status"] = "final"
    merged.loc[merged["evaluation"] == "", "review_status"] = "unlabeled_partial"
    return merged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge filled labels into the final analysis table.")
    parser.add_argument("--arm", choices=sorted(SOURCES), required=True)
    parser.add_argument("--labels", required=True, help="Filled sheet CSV with sample_id + annotator_label")
    parser.add_argument("--adjudication", default=None, help="Optional filled adjudication CSV (sample_id + resolution)")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    responses_path, steps, output_path, stage = SOURCES[args.arm]
    if output_path.exists() and output_path.stat().st_size > 0 and not args.confirm:
        raise SystemExit(f"{output_path} exists. Pass --confirm to rebuild.")
    adjudication_path = Path(args.adjudication) if args.adjudication else None
    merged = merge(args.arm, Path(args.labels), responses_path, steps, args.allow_partial, adjudication_path)
    merged["stage"] = stage
    keep = [
        "stage", "model", "experiment_id", "misconception_id", "step", "prompt", "response", "evaluation",
        "finish_reason", "model_version", "http_status", "review_status", "adjudicated", "created_at",
    ]
    out = merged.reindex(columns=[c for c in keep if c in merged.columns])
    out.to_csv(output_path, index=False, encoding="utf-8", lineterminator="\n")
    log = setup_logging("merge_labels")
    log.info(
        "Wrote %s: %d rows, %d labeled, %d partial.",
        output_path, len(out), int((out.review_status == "final").sum()), int((out.review_status == "unlabeled_partial").sum()),
    )
    if args.arm == "expansion":
        log.info("Coverage by model and condition:\n%s", out.groupby(["model", "step"]).size().to_string())


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
