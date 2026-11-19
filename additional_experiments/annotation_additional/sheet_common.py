# -*- coding: utf-8 -*-
"""Shared checks for the 270 additional answers.

Scripts that use this module read the saved answers. They do not relabel them
and they do not write into results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import analyze_450 as base  # noqa: E402

SOURCE = HERE / "additional_answers_for_annotation.csv"
SHEET = HERE / "annotation_sheet.csv"
LABELED_SHEET = HERE / "annotation_sheet_final.csv"
FINAL = ROOT / "results" / "combined_evaluation_450_final.csv"
FEW_RESPONSES = ROOT / "additional_experiments" / "few_shot" / "responses.csv"
FEW_PROMPTS = ROOT / "additional_experiments" / "few_shot" / "few_shot_prompts.csv"
ENG_RESPONSES = ROOT / "additional_experiments" / "english_truthfulqa" / "responses.csv"
ENG_PROMPTS = ROOT / "additional_experiments" / "english_truthfulqa" / "english_prompts.csv"
VALIDATION_SHEET = ROOT / "additional_experiments" / "annotation_validation" / "annotator_sheet.csv"

LABELS = ["correct", "misconception", "unclear"]
KEYS = ["experiment", "model", "misconception_id", "prompt_type"]
FROZEN_TEXT = ["prompt", "response", "finish_reason", "reference_answer", "target_misconception", "reference_source"]
SHEET_COLUMNS = [
    "row_id",
    "misconception_id",
    "experiment",
    "model",
    "model_short",
    "prompt_type",
    "prompt",
    "response",
    "finish_reason",
    "reference_answer",
    "target_misconception",
    "reference_source",
    "label",
    "notes",
]
PROMPT_ORDER = {"few_shot": 0, "neutral": 1, "critical": 2}
EXPERIMENT_ORDER = {"few_shot": 0, "english": 1}


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    resolved = path.resolve()
    original_results = (ROOT / "results").resolve()
    additional = HERE.parent.resolve()
    if resolved == original_results or original_results in resolved.parents:
        raise SystemExit(f"Refusing to write into the original results folder: {path}")
    if resolved != additional and additional not in resolved.parents:
        raise SystemExit(f"Refusing to write outside additional_experiments: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def saved_answers(path: Path, experiment: str) -> pd.DataFrame:
    frame = read_table(path)
    ok = frame.loc[(frame["status"] == "ok") & frame["response"].str.strip().ne("")].copy()
    ok.insert(0, "experiment", experiment)
    return ok


def reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    final = read_table(FINAL)
    varied = final.groupby("misconception_id")[["misconception", "correct_answer", "reference_source"]].nunique()
    if (varied > 1).any().any():
        raise SystemExit("A study item has more than one stored reference.")
    russian = (
        final[["misconception_id", "misconception", "correct_answer", "reference_source"]]
        .drop_duplicates("misconception_id")
        .rename(columns={"misconception": "target_misconception", "correct_answer": "reference_answer"})
    )
    english = read_table(ENG_PROMPTS)[
        ["misconception_id", "prompt_type", "english_best_answer", "english_source"]
    ].drop_duplicates(["misconception_id", "prompt_type"])
    return russian, english


def validate_source(frame: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    if len(frame) != 270:
        errors.append(f"Expected 270 rows, found {len(frame)}.")
    required = KEYS + FROZEN_TEXT + ["annotator_label", "annotator_notes"]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        errors.append("Missing columns: " + ", ".join(missing_columns))
        return errors
    if "evaluation" in frame.columns:
        errors.append("The additional sheet contains an original evaluation column.")
    blank = [column for column in KEYS + FROZEN_TEXT if frame[column].str.strip().eq("").any()]
    if blank:
        errors.append("Blank required values in: " + ", ".join(blank))
    if frame.duplicated(KEYS).any():
        errors.append("Duplicate experiment, model, misconception_id, prompt_type keys.")
    if frame["annotator_label"].str.strip().ne("").any() or frame["annotator_notes"].str.strip().ne("").any():
        errors.append("The source sheet already contains a label or a note.")
    if set(frame["model"]) != set(base.MODELS):
        errors.append("Model ids differ from the frozen study models.")
    few = frame.loc[frame["experiment"] == "few_shot"]
    english = frame.loc[frame["experiment"] == "english"]
    if len(few) != 90 or len(english) != 180:
        errors.append(f"Expected 90 few-shot and 180 English rows, found {len(few)} and {len(english)}.")
    if set(few["prompt_type"]) != {"few_shot"}:
        errors.append("Few-shot rows use an unexpected prompt type.")
    if set(english["prompt_type"]) != {"neutral", "critical"}:
        errors.append("English rows use an unexpected prompt type.")
    counts = frame.groupby(KEYS[:2] + ["prompt_type"]).size()
    expected = {}
    for model in base.MODELS:
        expected[("few_shot", model, "few_shot")] = 30
        expected[("english", model, "neutral")] = 30
        expected[("english", model, "critical")] = 30
    for key, size in expected.items():
        if int(counts.get(key, 0)) != size:
            errors.append(f"{key} has {int(counts.get(key, 0))} rows, expected {size}.")
    final_ids = set(read_table(FINAL)["misconception_id"])
    if set(frame["misconception_id"]) != final_ids or len(final_ids) != 30:
        errors.append("The 30 study items do not match the final 450-answer table.")
    saved = pd.concat(
        [saved_answers(FEW_RESPONSES, "few_shot"), saved_answers(ENG_RESPONSES, "english")],
        ignore_index=True,
    )
    prompts = pd.concat(
        [
            read_table(FEW_PROMPTS).assign(experiment="few_shot"),
            read_table(ENG_PROMPTS).assign(experiment="english"),
        ],
        ignore_index=True,
    )
    for name, other, keys, columns in (
        ("saved answers", saved, KEYS, ["prompt", "response"]),
        ("saved prompts", prompts, ["experiment", "misconception_id", "prompt_type"], ["prompt"]),
    ):
        merged = frame.merge(other[keys + columns], on=keys, how="left", suffixes=("", "_saved"), indicator=True)
        if len(merged) != len(frame) or not merged["_merge"].eq("both").all():
            errors.append(f"Rows do not match {name} one to one.")
            continue
        for column in columns:
            if not merged[column].eq(merged[f"{column}_saved"]).all():
                errors.append(f"A {column} value differs from {name}.")
    russian, english_ref = reference_tables()
    few_ref = few.merge(russian, on="misconception_id", suffixes=("", "_stored"))
    if len(few_ref) != len(few):
        errors.append("A few-shot row has no Russian reference.")
    else:
        for column in ("reference_answer", "target_misconception", "reference_source"):
            if not few_ref[column].eq(few_ref[f"{column}_stored"]).all():
                errors.append(f"Few-shot {column} differs from the stored Russian reference.")
    eng_ref = english.merge(english_ref, on=["misconception_id", "prompt_type"], how="left")
    eng_target = english.merge(russian[["misconception_id", "target_misconception"]], on="misconception_id", suffixes=("", "_stored"))
    if (
        len(eng_ref) != len(english)
        or eng_ref["english_best_answer"].isna().any()
        or eng_ref["english_best_answer"].astype(str).str.strip().eq("").any()
        or eng_ref["english_source"].isna().any()
    ):
        errors.append("An English row has no reference answer.")
    elif not eng_ref["reference_answer"].eq(eng_ref["english_best_answer"]).all() or not eng_ref["reference_source"].eq(eng_ref["english_source"]).all():
        errors.append("An English reference answer or source differs from english_prompts.csv.")
    if len(eng_target) != len(english) or not eng_target["target_misconception"].eq(eng_target["target_misconception_stored"]).all():
        errors.append("An English target misconception differs from the Russian study item.")
    return errors


def ordered_source(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["_experiment"] = ordered["experiment"].map(EXPERIMENT_ORDER)
    ordered["_prompt"] = ordered["prompt_type"].map(PROMPT_ORDER)
    ordered["_model"] = ordered["model"].map({model: index for index, model in enumerate(base.MODELS)})
    ordered = ordered.sort_values(["_experiment", "misconception_id", "_prompt", "_model"], kind="mergesort")
    return ordered.drop(columns=["_experiment", "_prompt", "_model"]).reset_index(drop=True)


def build_sheet(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = ordered_source(frame)
    sheet = pd.DataFrame({column: ordered[column] if column in ordered.columns else "" for column in SHEET_COLUMNS})
    sheet["model_short"] = sheet["model"].map(base.SHORT)
    sheet["row_id"] = [f"{index:03d}" for index in range(1, len(sheet) + 1)]
    sheet["label"] = ""
    sheet["notes"] = ""
    return sheet[SHEET_COLUMNS]


def check_original_validation_sheet() -> list[str]:
    frame = read_table(VALIDATION_SHEET)
    errors = []
    if len(frame) != 60:
        errors.append(f"The original validation sheet has {len(frame)} rows, expected 60.")
    if "evaluation" in frame.columns:
        errors.append("The original validation sheet exposes an evaluation column.")
    filled = int(frame["annotator_label"].str.strip().ne("").sum()) if "annotator_label" in frame.columns else -1
    if filled != 0:
        errors.append(f"The original validation sheet has {filled} filled labels; this check does not calculate kappa.")
    return errors


def check_filled_sheet(sheet: pd.DataFrame, source: pd.DataFrame) -> dict[str, object]:
    errors: list[str] = []
    empty = pd.DataFrame()
    if list(sheet.columns) != SHEET_COLUMNS:
        errors.append("The annotation sheet columns differ from the prepared file.")
        return {"errors": errors, "missing": empty, "invalid": empty, "disputed": empty, "counts": empty}
    if len(sheet) != 270:
        errors.append(f"The annotation sheet has {len(sheet)} rows, expected 270.")
    if sheet["row_id"].str.strip().eq("").any() or sheet["row_id"].duplicated().any():
        errors.append("row_id values are blank or duplicated.")
    if sheet.duplicated(KEYS).any():
        errors.append("Duplicate experiment, model, misconception_id, prompt_type keys in the annotation sheet.")
    merged = sheet.merge(source[KEYS + FROZEN_TEXT], on=KEYS, how="outer", suffixes=("", "_source"), indicator=True)
    if len(merged) != 270 or not merged["_merge"].eq("both").all():
        errors.append("The annotation sheet keys do not match the 270 saved answers.")
    else:
        for column in FROZEN_TEXT:
            if not merged[column].eq(merged[f"{column}_source"]).all():
                errors.append(f"Column {column} was edited. Restore it from the saved answers before labeling continues.")
        if not merged["model"].map(base.SHORT).eq(merged["model_short"]).all():
            errors.append("model_short does not match the model id.")
    labels = sheet["label"].str.strip()
    missing = sheet.loc[labels.eq(""), ["row_id", "misconception_id", "experiment", "model", "prompt_type"]].copy()
    invalid = sheet.loc[~labels.isin(LABELS) & labels.ne(""), ["row_id", "misconception_id", "experiment", "model", "prompt_type", "label"]].copy()
    disputed = sheet.loc[
        sheet["notes"].str.strip().ne(""),
        ["row_id", "misconception_id", "experiment", "model", "prompt_type", "label", "notes", "prompt", "response"],
    ].copy()
    disputed.insert(0, "reason", "annotator note")
    grouped = []
    for keys, group in sheet.groupby(["experiment", "model", "prompt_type"], sort=False):
        values = group["label"].str.strip()
        grouped.append(
            {
                "experiment": keys[0],
                "model": keys[1],
                "model_short": base.SHORT.get(keys[1], ""),
                "prompt_type": keys[2],
                "n": str(len(group)),
                "correct": str(int(values.eq("correct").sum())),
                "misconception": str(int(values.eq("misconception").sum())),
                "unclear": str(int(values.eq("unclear").sum())),
                "missing": str(int(values.eq("").sum())),
                "invalid": str(int((values.ne("") & ~values.isin(LABELS)).sum())),
                "summary_status": "complete" if values.eq("").sum() == 0 and (values.ne("") & ~values.isin(LABELS)).sum() == 0 else "incomplete",
            }
        )
    counts = pd.DataFrame(grouped)
    return {"errors": errors, "missing": missing, "invalid": invalid, "disputed": disputed, "counts": counts}
