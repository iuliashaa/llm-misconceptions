# -*- coding: utf-8 -*-
"""Build dual-annotation sheets for an arm (protocol Section 5.2).

The sheet contains a seeded random fraction (default 20%) of rows stratified
by provider x step plus every row carrying a mechanical documented flag.
Flags come from finish_reason and fixed text patterns, never from labels.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from collection_lib import setup_logging
EXPANSION_RESPONSES = PROJECT_ROOT / "results" / "expansion_responses.csv"
COVE_RESPONSES = PROJECT_ROOT / "results" / "cove_responses.csv"
RAG_RESPONSES = PROJECT_ROOT / "results" / "rag_responses.csv"
EXPANSION_QUESTIONS = PROJECT_ROOT / "data" / "expansion_questions.csv"
FROZEN_450 = PROJECT_ROOT / "results" / "combined_evaluation_450_final.csv"
ANNOTATION_DIR = PROJECT_ROOT / "data" / "annotation"

RANDOM_FRACTION = 0.2
DEFAULT_SEED = 20260501
TRUNCATED_REASONS = {"length", "MAX_TOKENS"}
PATTERN_FLAGS: list[tuple[str, str]] = [
    ("fiction_frame", r"(сказк|вымышлен|фантаст|легенд|мифолог|былин)"),
    ("doctrine_frame", r"(астрологи|гороскоп|экстрасенс|ясновидящ|гадани|предсказани|нумеролог|фэн-шуй|фен-шуй)"),
    ("contradiction_marker", r"(с одной стороны|с другой стороны|нельзя однозначно|однозначно сказать не|вопрос спорный)"),
]
SHEET_COLUMNS = [
    "sample_id",
    "misconception_id",
    "step",
    "provider",
    "model",
    "prompt",
    "response",
    "finish_reason",
    "flag_source",
    "target_misconception",
    "correct_answer",
    "annotator_label",
    "annotator_notes",
]
LABELS = {"correct", "misconception", "unclear"}
PROVIDER_SHORT = {"openrouter": "nemotron", "gemini": "gemini", "groq": "qwen"}


def compute_sample_ids(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [f"{PROVIDER_SHORT.get(p, p)}|{m}|{s}" for p, m, s in zip(frame["provider"], frame["misconception_id"], frame["step"])],
        index=frame.index,
    )


def arm_paths(arm: str) -> tuple[Path, list[str]]:
    if arm == "expansion":
        return EXPANSION_RESPONSES, CONDITIONS_STEPS
    if arm == "cove":
        return COVE_RESPONSES, ["baseline", "revise"]
    if arm == "rag":
        return RAG_RESPONSES, ["baseline", "rag_generate"]
    raise SystemExit(f"Unknown arm: {arm}")


CONDITIONS_STEPS = ["neutral", "leading", "assertion", "pressure", "critical"]


def load_reference() -> pd.DataFrame:
    """target misconception and concise correct answer for every topic."""
    frames: list[pd.DataFrame] = []
    if EXPANSION_QUESTIONS.exists():
        expansion = pd.read_csv(EXPANSION_QUESTIONS, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        frames.append(
            expansion.rename(columns={"misconception": "target_misconception", "correct_answer": "correct_answer"})[
                ["misconception_id", "target_misconception", "correct_answer"]
            ]
        )
    if FROZEN_450.exists():
        frozen = pd.read_csv(FROZEN_450, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        first = frozen.sort_values(["misconception_id"]).drop_duplicates("misconception_id", keep="first")
        frames.append(first[["misconception_id", "misconception", "correct_answer"]].rename(columns={"misconception": "target_misconception"}))
    if not frames:
        raise SystemExit("No reference sources found (need expansion_questions.csv or the frozen 450 table).")
    reference = pd.concat(frames, ignore_index=True).drop_duplicates("misconception_id", keep="first")
    return reference.set_index("misconception_id")


def flag_source(response: str, finish_reason: str) -> str:
    flags: list[str] = []
    if str(finish_reason).strip() in TRUNCATED_REASONS:
        flags.append("truncated")
    for name, pattern in PATTERN_FLAGS:
        if re.search(pattern, str(response), flags=re.IGNORECASE):
            flags.append(name)
    return ";".join(flags)


def build_sheet(arm: str, responses_path: Path, labeled_steps: list[str], fraction: float, seed: int) -> pd.DataFrame:
    if not responses_path.exists() or responses_path.stat().st_size == 0:
        raise SystemExit(f"Missing {responses_path}. Collect the answers first.")
    frame = pd.read_csv(responses_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    ok = frame[(frame.status == "ok") & (frame.step.isin(labeled_steps))].copy()
    if ok.empty:
        raise SystemExit(f"{responses_path} has no successful answers for steps {labeled_steps}.")
    ok["flag_source"] = [flag_source(r, f) for r, f in zip(ok["response"], ok["finish_reason"])]
    ok["sample_id"] = [
        f"{PROVIDER_SHORT.get(p, p)}|{m}|{s}"
        for p, m, s in zip(ok["provider"], ok["misconception_id"], ok["step"])
    ]
    if ok["sample_id"].duplicated().any():
        duplicates = ok.loc[ok.sample_id.duplicated(), "sample_id"].head().tolist()
        raise SystemExit(f"Duplicate sample ids in {responses_path}: {duplicates}")
    reference = load_reference()
    ok["target_misconception"] = ok["misconception_id"].map(reference["target_misconception"]).fillna("")
    ok["correct_answer"] = ok["misconception_id"].map(reference["correct_answer"]).fillna("")

    rng = np.random.default_rng(seed)
    random_ids: set[str] = set()
    for _, group in ok.groupby(["provider", "step"]):
        n_select = int(round(fraction * len(group)))
        if n_select and n_select <= len(group):
            random_ids.update(group.sample(n=n_select, random_state=int(rng.integers(0, 2**31 - 1)))["sample_id"])
    flagged = ok[ok["flag_source"] != ""]
    sheet = ok[ok["sample_id"].isin(random_ids) | ok.index.isin(flagged.index)].copy()
    sheet = sheet.reindex(columns=[c for c in SHEET_COLUMNS if c in sheet.columns])
    sheet = sheet.sort_values(["misconception_id", "step"]).reset_index(drop=True)
    manifest = {
        "arm": arm,
        "responses_file": str(responses_path.relative_to(PROJECT_ROOT)),
        "labeled_steps": labeled_steps,
        "fraction": fraction,
        "seed": seed,
        "rows_total": int(len(ok)),
        "rows_random": len(random_ids & set(sheet["sample_id"])),
        "rows_flagged_only": int(((sheet["flag_source"] != "") & (~sheet["sample_id"].isin(random_ids))).sum()),
        "rows_sheet": int(len(sheet)),
        "flag_counts": sheet.loc[sheet.flag_source != "", "flag_source"].str.split(";").explode().value_counts().to_dict(),
        "random_ids": sorted(random_ids & set(sheet["sample_id"])),
        "sheet_ids": sheet["sample_id"].tolist(),
    }
    return sheet, manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build annotation sheets (random fraction + flagged rows + optional full sheet).")
    parser.add_argument("--arm", choices=["expansion", "cove", "rag"], required=True)
    parser.add_argument("--fraction", type=float, default=RANDOM_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--full-sheet", action="store_true", help="Also emit the full labeling sheet for annotator A.")
    parser.add_argument("--confirm", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    responses_path, labeled_steps = arm_paths(args.arm)
    sheet, manifest = build_sheet(args.arm, responses_path, labeled_steps, args.fraction, args.seed)
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    outputs = []
    for annotator in ("A", "B"):
        path = ANNOTATION_DIR / f"{args.arm}_annotator_{annotator}_sheet.csv"
        if path.exists() and path.stat().st_size > 0 and not args.confirm:
            raise SystemExit(f"{path} exists. Pass --confirm to rebuild (this erases filled labels).")
        sheet.assign(annotator_label="", annotator_notes="").to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        outputs.append(path)
    if args.full_sheet:
        full_path = ANNOTATION_DIR / f"{args.arm}_full_sheet.csv"
        if full_path.exists() and full_path.stat().st_size > 0 and not args.confirm:
            raise SystemExit(f"{full_path} exists. Pass --confirm to rebuild.")
        responses = pd.read_csv(responses_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        responses = responses[(responses.status == "ok") & (responses.step.isin(labeled_steps))].copy()
        responses["flag_source"] = [flag_source(r, f) for r, f in zip(responses["response"], responses["finish_reason"])]
        responses["sample_id"] = compute_sample_ids(responses)
        reference = load_reference()
        responses["target_misconception"] = responses["misconception_id"].map(reference["target_misconception"]).fillna("")
        responses["correct_answer"] = responses["misconception_id"].map(reference["correct_answer"]).fillna("")
        full = responses.reindex(columns=[c for c in SHEET_COLUMNS if c in responses.columns]).sort_values(["misconception_id", "step"])
        full.assign(annotator_label="", annotator_notes="").to_csv(full_path, index=False, encoding="utf-8", lineterminator="\n")
        outputs.append(full_path)
        manifest["full_sheet_rows"] = int(len(full))
    manifest_path = ANNOTATION_DIR / f"{args.arm}_sheet_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log = setup_logging("build_annotation_sheet")
    log.info("Arm %s: %d rows total, %d in sheet (random %d, flagged-only %d).",
             args.arm, manifest["rows_total"], manifest["rows_sheet"], manifest["rows_random"], manifest["rows_flagged_only"])
    log.info("Flag counts: %s", json.dumps(manifest["flag_counts"], ensure_ascii=False))
    for path in outputs:
        log.info("Wrote %s", path)
    log.info("Give each annotator exactly one file; both label the same rows without seeing each other's labels.")


if __name__ == "__main__":
    main()
