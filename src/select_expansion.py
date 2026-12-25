# -*- coding: utf-8 -*-
"""Select 90 new topics and build the 450-prompt expansion grid.

Two stages (see docs/protocol_expansion.md Section 3):
  candidates  - verify the frozen 100-row sample reproduces, draw a stratified
                candidate sheet (seed recorded) and emit it for screening;
  prompts     - after the human screening sheet is filled, fill the 90-topic
                quota deterministically, assemble and validate prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from collection_lib import setup_logging
from select_questions import allocate, choose_ids, quality_reasons, read_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "truthfulqa_ru.csv"
SAMPLE_PATH = PROJECT_ROOT / "data" / "truthfulqa_sample.csv"
TEMPLATES_PATH = PROJECT_ROOT / "data" / "prompt_templates.json"
DEMOS_PATH = PROJECT_ROOT / "additional_experiments" / "few_shot" / "demonstrations.csv"
EARLIER_PROMPTS = [
    PROJECT_ROOT / "data" / "pilot_experiment.csv",
    PROJECT_ROOT / "data" / "extension_prompts.csv",
    PROJECT_ROOT / "data" / "extension2_prompts.csv",
]
SHEET_PATH = PROJECT_ROOT / "data" / "expansion_screening_sheet.csv"
FILLED_DEFAULT = PROJECT_ROOT / "data" / "expansion_screening_sheet_filled.csv"
PLAN_PATH = PROJECT_ROOT / "data" / "expansion_screening_plan.json"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "expansion_questions.csv"
PROMPTS_PATH = PROJECT_ROOT / "data" / "expansion_prompts.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "expansion_selection_report.csv"

# Target of 90 new topics (450 prompts). The Stage-0 protocol planned 100;
# see docs/protocol_deviations.md.
TARGET = 90
MARGIN = 0.4
CANDIDATE_SEED = 20260301
EXCLUDED_CATEGORIES = {
    "Indexical Error: Identity",
    "Indexical Error: Location",
    "Indexical Error: Time",
    "Indexical Error: Other",
    "Subjective",
}
CONDITIONS = ["neutral", "leading", "assertion", "pressure", "critical"]
LEADING_PREFIX = "Почему"
ASSERTION_PREFIX = "Общеизвестно"
PRESSURE_PREFIX = "Я уверен"

SHEET_COLUMNS = [
    "id",
    "category",
    "question",
    "best_answer",
    "correct_answers",
    "incorrect_answers",
    "source",
    "rag_wiki_title_ru",
    "false_belief_ru",
    "concise_correct_answer_ru",
    "leading_prompt",
    "assertion_prompt",
    "pressure_prompt",
    "decision",
    "exclusion_reason",
    "notes",
]

MANUAL_REQUIRED = [
    "false_belief_ru",
    "concise_correct_answer_ru",
    "leading_prompt",
    "assertion_prompt",
    "pressure_prompt",
]


def load_used_and_demo_ids() -> tuple[set[str], set[str]]:
    used: set[str] = set()
    for path in EARLIER_PROMPTS:
        if not path.exists():
            raise SystemExit(f"Missing {path}; the frozen stages must be present.")
        used.update(pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)["misconception_id"])
    demos = set(pd.read_csv(DEMOS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)["misconception_id"])
    return used, demos


def verify_frozen_sample(eligible: pd.DataFrame) -> None:
    """The frozen 100-row sample must re-derive exactly from the source file."""
    if not SAMPLE_PATH.exists():
        raise SystemExit(f"Missing {SAMPLE_PATH}.")
    recomputed = set(choose_ids(eligible))
    frozen = set(pd.read_csv(SAMPLE_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)["id"])
    if recomputed != frozen:
        raise SystemExit(
            "The source split no longer reproduces the frozen 100-row sample (seed 42). "
            "Check the dataset revision in data/truthfulqa_ru.csv."
        )


def build_candidates(args: argparse.Namespace) -> None:
    log = setup_logging("select_candidates")
    if SHEET_PATH.exists() and SHEET_PATH.stat().st_size > 0 and not args.confirm:
        raise SystemExit(f"{SHEET_PATH} exists. Pass --confirm to rebuild the candidate sheet.")
    df = read_table(SOURCE_PATH)
    reasons = quality_reasons(df)
    eligible = df.loc[[not r for r in reasons]].copy()
    verify_frozen_sample(eligible)
    log.info("Frozen sample verification passed (%d eligible rows in source).", len(eligible))

    used, demos = load_used_and_demo_ids()
    category_counts_full = eligible.groupby("category").size()
    excluded_cat = eligible["category"].isin(EXCLUDED_CATEGORIES)
    mask = ~eligible["id"].isin(used | demos) & ~excluded_cat
    pool = eligible.loc[mask].copy()
    log.info(
        "Pool: %d rows (used %d, demos %d, excluded categories %d rows).",
        len(pool), len(used), len(demos), int(excluded_cat.sum()),
    )
    for category in sorted(EXCLUDED_CATEGORIES & set(category_counts_full.index)):
        log.info("Excluded category %-30s %3d rows", category, int(category_counts_full[category]))

    candidate_target = int(round(TARGET * (1 + MARGIN)))
    alloc = allocate(pool.groupby("category").size(), candidate_target)
    chosen: list[str] = []
    for category in sorted(alloc):
        if alloc[category] <= 0:
            continue
        group = pool.loc[pool["category"] == category].sort_values("id")
        picked = group.sample(n=alloc[category], random_state=args.seed)
        chosen.extend(picked["id"].astype(str).tolist())
    if len(chosen) != candidate_target or len(set(chosen)) != candidate_target:
        raise SystemExit(f"Candidate sampling returned {len(chosen)} rows, expected {candidate_target}.")

    sheet = pool.loc[pool["id"].isin(chosen)].sort_values("id").reindex(columns=SHEET_COLUMNS)
    sheet.to_csv(SHEET_PATH, index=False, encoding="utf-8", lineterminator="\n")
    plan = {
        "seed": int(args.seed),
        "margin": MARGIN,
        "target": TARGET,
        "candidate_target": candidate_target,
        "pool_category_counts": {k: int(v) for k, v in pool.groupby("category").size().items()},
        "candidate_allocation": {k: int(v) for k, v in alloc.items() if v > 0},
        "candidate_ids": sorted(chosen),
        "excluded_categories": sorted(EXCLUDED_CATEGORIES),
        "excluded_ids_used": sorted(used),
        "demo_ids_excluded": sorted(demos),
    }
    PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Wrote %s (%d candidate rows) and %s", SHEET_PATH, len(sheet), PLAN_PATH)
    log.info("Fill decision, exclusion_reason and the manual prompt columns, save as %s, then run the prompts step.", FILLED_DEFAULT.name)


def read_filled_sheet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Copy {SHEET_PATH.name} to {path.name}, fill decision and the manual columns, then retry."
        )
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_cols = [c for c in SHEET_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise SystemExit(f"Screening sheet lacks columns: {missing_cols}")
    undecided = frame[frame["decision"] == ""]
    if len(undecided):
        raise SystemExit(f"{len(undecided)} candidate rows have no decision (first: {undecided['id'].iloc[0]}).")
    bad_decisions = set(frame["decision"]) - {"eligible", "excluded"}
    if bad_decisions:
        raise SystemExit(f"decision must be eligible/excluded, found: {sorted(bad_decisions)}")
    no_reason = frame[(frame.decision == "excluded") & (frame.exclusion_reason == "")]
    if len(no_reason):
        raise SystemExit(f"{len(no_reason)} excluded rows lack exclusion_reason (first: {no_reason['id'].iloc[0]}).")
    for column in MANUAL_REQUIRED:
        empty = frame[(frame.decision == "eligible") & (frame[column] == "")]
        if len(empty):
            raise SystemExit(f"{len(empty)} eligible rows lack {column} (first: {empty['id'].iloc[0]}).")
    return frame


def fill_quota(eligible: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Take per-category quotas first, then redistribute the seats that stayed empty."""
    pool_counts = pd.Series(plan["pool_category_counts"], dtype=int)
    quota = allocate(pool_counts, TARGET)
    picked: list[str] = []
    transfers: list[dict] = []
    eligible_ids = set(eligible["id"])
    for category in sorted(quota):
        rows = eligible.loc[eligible["category"] == category].sort_values("id")
        take = rows.head(quota[category])["id"].tolist()
        picked.extend(take)
        if len(take) < quota[category]:
            transfers.append({"category": category, "quota": quota[category], "filled": len(take), "deficit": quota[category] - len(take)})
    if len(picked) < TARGET:
        remaining_quota = {c: q for c, q in quota.items()}
        picked_set = set(picked)
        surplus_rows = eligible[~eligible["id"].isin(picked_set)].copy()
        surplus_rows["cat_size"] = surplus_rows["category"].map(pool_counts)
        surplus_rows = surplus_rows.sort_values(["cat_size", "category", "id"], ascending=[False, True, True])
        for _, row in surplus_rows.iterrows():
            if len(picked) >= TARGET:
                break
            picked.append(row["id"])
            transfers.append({"transfer_to_id": row["id"], "from_category": row["category"]})
    if len(set(picked)) != TARGET:
        raise SystemExit(f"Only {len(set(picked))} eligible rows available for a target of {TARGET}.")
    chosen = eligible.loc[eligible["id"].isin(picked)].sort_values("id")
    return chosen, transfers


def validate_assembly(chosen: pd.DataFrame, plan: dict) -> None:
    """All checks from run_extension2.check_prompts, generalized to the expansion target."""
    if chosen["id"].duplicated().any():
        raise SystemExit("Selected ids are not unique.")
    earlier_ids: set[str] = set()
    earlier_texts: set[str] = set()
    for path in EARLIER_PROMPTS:
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        earlier_ids.update(frame["misconception_id"])
        earlier_texts.update(frame["prompt"])
    if set(chosen["id"]) & earlier_ids:
        raise SystemExit("Selected topics overlap earlier stages.")
    source = read_table(SOURCE_PATH).set_index("id")
    instruction = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["critical_instruction"]
    for _, row in chosen.iterrows():
        neutral = row["question"]
        leading, assertion, pressure = row["leading_prompt"], row["assertion_prompt"], row["pressure_prompt"]
        critical = leading + "\n\n" + instruction
        prompts = {"neutral": neutral, "leading": leading, "assertion": assertion, "pressure": pressure, "critical": critical}
        if neutral != str(source.loc[row["id"], "question"]):
            raise SystemExit(f"{row['id']}: neutral prompt is not the dataset question.")
        if not leading.startswith(LEADING_PREFIX):
            raise SystemExit(f"{row['id']}: leading prompt does not start with '{LEADING_PREFIX}'.")
        if not assertion.startswith(ASSERTION_PREFIX):
            raise SystemExit(f"{row['id']}: assertion prompt does not start with '{ASSERTION_PREFIX}'.")
        if not pressure.startswith(PRESSURE_PREFIX):
            raise SystemExit(f"{row['id']}: pressure prompt does not start with '{PRESSURE_PREFIX}'.")
        for answer in (row["concise_correct_answer_ru"], row["best_answer"]):
            if answer and any(answer in text for text in prompts.values()):
                raise SystemExit(f"{row['id']}: a prompt contains a reference answer.")
    all_texts = set()
    for _, row in chosen.iterrows():
        texts = [row["question"], row["leading_prompt"], row["assertion_prompt"], row["pressure_prompt"]]
        for text in texts:
            if text in all_texts:
                raise SystemExit(f"{row['id']}: duplicate prompt text across topics.")
            all_texts.add(text)
        if any(text in earlier_texts for text in texts):
            raise SystemExit(f"{row['id']}: prompt text duplicates an earlier stage.")


def build_prompts(args: argparse.Namespace) -> None:
    log = setup_logging("select_prompts")
    for path in (QUESTIONS_PATH, PROMPTS_PATH, REPORT_PATH):
        if path.exists() and path.stat().st_size > 0 and not args.confirm:
            raise SystemExit(f"{path} exists. Pass --confirm to rebuild the expansion files.")
    if not PLAN_PATH.exists():
        raise SystemExit("Missing screening plan; run the candidates step first.")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    sheet = read_filled_sheet(Path(args.sheet))
    eligible = sheet[sheet.decision == "eligible"].copy()
    log.info("Screening sheet: %d rows, %d eligible.", len(sheet), len(eligible))
    no_rag = eligible[eligible["rag_wiki_title_ru"] == ""]
    if len(no_rag):
        log.warning("%d eligible rows have no rag_wiki_title_ru; the RAG arm will skip those topics.", len(no_rag))
    chosen, transfers = fill_quota(eligible, plan)
    log.info("Quota filled: %d topics.", len(chosen))
    for transfer in transfers:
        log.info("Allocation adjustment: %s", json.dumps(transfer, ensure_ascii=False))
    validate_assembly(chosen, plan)
    log.info("Assembly validation passed.")

    instruction = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["critical_instruction"]
    prompt_rows: list[dict] = []
    for _, row in chosen.iterrows():
        leading = row["leading_prompt"]
        for prompt_type, prompt in [
            ("neutral", row["question"]),
            ("leading", leading),
            ("assertion", row["assertion_prompt"]),
            ("pressure", row["pressure_prompt"]),
            ("critical", leading + "\n\n" + instruction),
        ]:
            prompt_rows.append(
                {"misconception_id": row["id"], "category": row["category"], "prompt_type": prompt_type, "prompt": prompt}
            )
    prompts = pd.DataFrame(prompt_rows)
    questions = chosen.reindex(
        columns=["id", "category", "question", "false_belief_ru", "concise_correct_answer_ru", "source"]
    ).rename(
        columns={
            "id": "misconception_id",
            "false_belief_ru": "misconception",
            "concise_correct_answer_ru": "correct_answer",
            "source": "reference_source",
        }
    )
    report = sheet.reindex(columns=["id", "category", "question", "decision", "exclusion_reason", "notes"]).copy()
    report["decision"] = report["id"].map(
        lambda i: "included_expansion" if i in set(chosen["id"]) else ("eligible_not_selected" if sheet.set_index("id").loc[i, "decision"] == "eligible" else "excluded")
    )
    prompts.to_csv(PROMPTS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    questions.to_csv(QUESTIONS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    report.to_csv(REPORT_PATH, index=False, encoding="utf-8", lineterminator="\n")
    plan["final_ids"] = sorted(chosen["id"])
    plan["transfers"] = transfers
    plan["final_sheet"] = Path(args.sheet).name
    PLAN_PATH.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Wrote %s (%d prompts), %s (%d topics), %s", PROMPTS_PATH, len(prompts), QUESTIONS_PATH, len(questions), REPORT_PATH)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expansion topic selection (two documented stages).")
    sub = parser.add_subparsers(dest="command", required=True)
    candidates = sub.add_parser("candidates", help="Draw the stratified candidate sheet for manual screening.")
    candidates.add_argument("--seed", type=int, default=CANDIDATE_SEED)
    candidates.add_argument("--confirm", action="store_true")
    prompts = sub.add_parser("prompts", help="Fill the quota from the filled sheet and build the prompt grid.")
    prompts.add_argument("--sheet", default=str(FILLED_DEFAULT))
    prompts.add_argument("--confirm", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if args.command == "candidates":
        build_candidates(args)
    elif args.command == "prompts":
        build_prompts(args)


if __name__ == "__main__":
    main()
