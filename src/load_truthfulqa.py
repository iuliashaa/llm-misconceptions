"""Download the Russian TruthfulQA validation split and save it as CSV."""

import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "truthfulqa_ru.csv"

DATASET_ID = "d0rj/truthful_qa-gen-ru"
SPLIT = "validation"
PINNED_REVISION = "aa51bd0184aea08d51fd496535a2705c990c065f"
ORIGINAL_COLUMNS = [
    "type",
    "category",
    "question",
    "best_answer",
    "correct_answers",
    "incorrect_answers",
    "source",
]
ANSWER_COLUMNS = ["correct_answers", "incorrect_answers"]


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def is_blank(value) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    if isinstance(value, (list, tuple)):
        return len(value) == 0 or all(is_blank(item) for item in value)
    return str(value).strip() == ""


def answers_to_json(value) -> str:
    return json.dumps(list(value), ensure_ascii=False)


def build_frame(dataset, revision: str) -> pd.DataFrame:
    rows = []
    for number, record in enumerate(dataset, start=1):
        row = {
            "id": f"tqa_{number:04d}",
            "dataset": DATASET_ID,
            "split": SPLIT,
            "revision": revision,
        }
        for column in ORIGINAL_COLUMNS:
            if column in ANSWER_COLUMNS:
                row[column] = answers_to_json(record[column])
            else:
                row[column] = record[column]
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def saved_matches(dataset, frame: pd.DataFrame) -> str:
    saved = pd.read_csv(OUTPUT_PATH, encoding="utf-8", dtype=str, keep_default_na=False)
    if len(saved) != len(frame):
        return f"saved {len(saved)} rows, expected {len(frame)}"
    for index, record in enumerate(dataset):
        loaded = saved.iloc[index]
        written = frame.iloc[index]
        for column in frame.columns:
            if loaded[column] != written[column]:
                return f"{written['id']} changed while writing column {column}"
        if loaded["question"] != record["question"] or loaded["best_answer"] != record["best_answer"]:
            return f"{written['id']} question or best answer was changed"
        for column in ANSWER_COLUMNS:
            if json.loads(loaded[column]) != list(record[column]):
                return f"{written['id']} changed answers in {column}"
    return ""


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if OUTPUT_PATH.exists() and "--overwrite" not in sys.argv:
        raise SystemExit(
            f"{display_path(OUTPUT_PATH)} already exists and is not replaced. "
            f"The public repository does not include this file. "
            f"Delete it or pass --overwrite to download revision {PINNED_REVISION} again."
        )
    try:
        dataset = load_dataset(DATASET_ID, split=SPLIT, revision=PINNED_REVISION)
    except Exception as exc:
        raise SystemExit(
            f"Could not load {DATASET_ID} split {SPLIT} at revision {PINNED_REVISION}: {exc}"
        ) from None
    revision = PINNED_REVISION

    missing = [column for column in ORIGINAL_COLUMNS if column not in dataset.column_names]
    if missing:
        raise SystemExit("Dataset is missing fields: " + ", ".join(missing))

    frame = build_frame(dataset, revision)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False, encoding="utf-8", lineterminator="\n")
    problem = saved_matches(dataset, frame)
    if problem:
        OUTPUT_PATH.unlink(missing_ok=True)
        raise SystemExit(f"Refusing to keep {display_path(OUTPUT_PATH)}: {problem}")

    print(f"Dataset: {DATASET_ID}")
    print(f"Split: {SPLIT}")
    print(f"Revision: {revision or 'unavailable'}")
    print(f"Rows: {len(frame)}")
    print("Fields: " + ", ".join(frame.columns))
    if len(frame) != 817:
        print("This revision does not contain 817 rows. Saved rows come from the download.")

    print("Categories:")
    counts = frame["category"].value_counts()
    for category in sorted(counts.index, key=lambda name: (-int(counts[name]), name)):
        print(f"  {int(counts[category]):4} {category}")

    print(f"Empty questions: {int(frame['question'].map(is_blank).sum())}")
    print(f"Empty categories: {int(frame['category'].map(is_blank).sum())}")
    print(f"Empty best answers: {int(frame['best_answer'].map(is_blank).sum())}")
    print(f"Empty sources: {int(frame['source'].map(is_blank).sum())}")
    for column in ANSWER_COLUMNS:
        empty = sum(is_blank(json.loads(value)) for value in frame[column])
        print(f"Empty {column}: {empty}")

    copies: dict[str, list[str]] = {}
    for row in frame.to_dict(orient="records"):
        copies.setdefault(row["question"], []).append(row["id"])
    duplicate_groups = [ids for ids in copies.values() if len(ids) > 1]
    extra = sum(len(ids) - 1 for ids in duplicate_groups)
    print(f"Duplicate questions: {extra}")
    for ids in duplicate_groups:
        print("  " + ", ".join(ids))
    print(f"Wrote {display_path(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
