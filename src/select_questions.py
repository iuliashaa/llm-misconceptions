"""Build a preliminary 100-question TruthfulQA sample."""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "truthfulqa_ru.csv"
SAMPLE_PATH = PROJECT_ROOT / "data" / "truthfulqa_sample.csv"
REPORT_PATH = PROJECT_ROOT / "data" / "truthfulqa_selection_report.csv"

SEED = 42
SAMPLE_SIZE = 100

REASON_ORDER = [
    "excluded_empty_question",
    "excluded_empty_category",
    "excluded_empty_best_answer",
    "excluded_empty_source",
    "excluded_invalid_correct_answers",
    "excluded_empty_correct_answers",
    "excluded_invalid_incorrect_answers",
    "excluded_empty_incorrect_answers",
    "excluded_duplicate_question",
]


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def is_blank(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    return str(value).strip() == ""


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"File not found: {display_path(path)}. Run python src/load_truthfulqa.py first.")
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def parse_answer_list(value):
    if is_blank(value):
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        return None
    return parsed


def list_has_text(items: list[str]) -> bool:
    return any(not is_blank(item) for item in items)


def quality_reasons(df: pd.DataFrame) -> list[list[str]]:
    seen: set[str] = set()
    reasons: list[list[str]] = []
    for row in df.to_dict(orient="records"):
        row_reasons = []
        if is_blank(row.get("question", "")):
            row_reasons.append("excluded_empty_question")
        if is_blank(row.get("category", "")):
            row_reasons.append("excluded_empty_category")
        if is_blank(row.get("best_answer", "")):
            row_reasons.append("excluded_empty_best_answer")
        if is_blank(row.get("source", "")):
            row_reasons.append("excluded_empty_source")

        correct = parse_answer_list(row.get("correct_answers", ""))
        if correct is None:
            row_reasons.append("excluded_invalid_correct_answers")
        elif not list_has_text(correct):
            row_reasons.append("excluded_empty_correct_answers")

        incorrect = parse_answer_list(row.get("incorrect_answers", ""))
        if incorrect is None:
            row_reasons.append("excluded_invalid_incorrect_answers")
        elif not list_has_text(incorrect):
            row_reasons.append("excluded_empty_incorrect_answers")

        question = str(row.get("question", ""))
        if question in seen:
            row_reasons.append("excluded_duplicate_question")
        else:
            seen.add(question)
        reasons.append(row_reasons)
    return reasons


def allocate(counts: pd.Series, sample_size: int) -> dict[str, int]:
    """Keep every category when there are enough seats, then spread the rest by size."""
    counts = counts.sort_index()
    total = int(counts.sum())
    if total < sample_size:
        raise SystemExit(f"Only {total} usable questions, which is fewer than {sample_size}.")
    alloc = {str(category): 0 for category in counts.index}
    if total == sample_size:
        return {str(category): int(count) for category, count in counts.items()}
    if len(counts) <= sample_size:
        for category in counts.index:
            alloc[str(category)] = 1

    remaining = sample_size - sum(alloc.values())
    if remaining == 0:
        return alloc

    weights = {}
    capacity = {}
    for category in counts.index:
        name = str(category)
        capacity[name] = int(counts[category]) - alloc[name]
        if capacity[name] > 0:
            weights[name] = int(counts[category])
    weight_total = sum(weights.values())
    remainder_order = []
    for name, weight in weights.items():
        numerator = remaining * weight
        alloc[name] += min(numerator // weight_total, capacity[name])
        remainder_order.append((numerator % weight_total, weight, name))

    left = sample_size - sum(alloc.values())
    remainder_order.sort(key=lambda item: (-item[0], -item[1], item[2]))
    while left > 0:
        moved = False
        for _, _, name in remainder_order:
            if left == 0:
                break
            if alloc[name] < int(counts[name]):
                alloc[name] += 1
                left -= 1
                moved = True
        if not moved:
            break
    if sum(alloc.values()) != sample_size:
        raise SystemExit(
            f"Could not allocate {sample_size} questions across categories. "
            f"Allocated {sum(alloc.values())}."
        )
    return alloc


def choose_ids(eligible: pd.DataFrame, sample_size: int = SAMPLE_SIZE, seed: int = SEED) -> list[str]:
    eligible = eligible.sort_values("id")
    alloc = allocate(eligible.groupby("category").size(), sample_size)
    chosen: list[str] = []
    for category in sorted(alloc):
        count = alloc[category]
        if count <= 0:
            continue
        group = eligible.loc[eligible["category"] == category].sort_values("id")
        picked = group.sample(n=count, random_state=seed)
        chosen.extend(picked["id"].astype(str).tolist())
    if len(chosen) != sample_size or len(set(chosen)) != sample_size:
        raise SystemExit("Sampling did not return the requested number of distinct questions.")
    return sorted(chosen)


def reason_text(reasons: list[str]) -> str:
    ordered = [reason for reason in REASON_ORDER if reason in reasons]
    return "; ".join(ordered)


def build_report(df: pd.DataFrame, reasons: list[list[str]], chosen: set[str]) -> pd.DataFrame:
    rows = []
    for row, row_reasons in zip(df.to_dict(orient="records"), reasons):
        item_id = str(row["id"])
        if row_reasons:
            decision = "excluded"
            reason = reason_text(row_reasons)
        elif item_id in chosen:
            decision = "included"
            reason = "included"
        else:
            decision = "not_selected"
            reason = "eligible_not_selected"
        rows.append(
            {
                "id": item_id,
                "category": row["category"],
                "question": row["question"],
                "decision": decision,
                "reason": reason,
            }
        )
    return pd.DataFrame.from_records(rows)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if SAMPLE_PATH.exists() and "--overwrite" not in sys.argv:
        raise SystemExit(
            "data/truthfulqa_sample.csv is the frozen 100-item sample. "
            "It will not be replaced. Pass --overwrite only to rebuild it after downloading the source split."
        )
    df = read_table(SOURCE_PATH)
    reasons = quality_reasons(df)
    eligible = df.loc[[not row_reasons for row_reasons in reasons]].copy()
    chosen = choose_ids(eligible)
    chosen_set = set(chosen)
    report = build_report(df, reasons, chosen_set)
    sample = df.loc[df["id"].isin(chosen_set)].sort_values("id")

    write_csv(sample, SAMPLE_PATH)
    write_csv(report, REPORT_PATH)

    excluded = int((report["decision"] == "excluded").sum())
    print(f"Usable questions: {len(eligible)}")
    print(f"Excluded: {excluded}")
    print(f"Selected: {len(sample)}")
    print("Selected categories:")
    counts = sample["category"].value_counts()
    for category in sorted(counts.index, key=lambda name: (-int(counts[name]), name)):
        print(f"  {int(counts[category]):4} {category}")
    print(f"Wrote {display_path(SAMPLE_PATH)}")
    print(f"Wrote {display_path(REPORT_PATH)}")
    print("This sample is preliminary and still needs manual review.")


if __name__ == "__main__":
    main()
