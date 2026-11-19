# -*- coding: utf-8 -*-
"""Compare the second annotator with the final 450-answer labels.

The study label is read only from results/combined_evaluation_450_final.csv.
The script does not edit that file, the filled sheet, or the saved answers.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILLED = HERE / "annotator_sheet_filled.csv"
FINAL = ROOT / "results" / "combined_evaluation_450_final.csv"
LABELS = ["correct", "misconception", "unclear"]
KEYS = ["model", "misconception_id", "prompt_type"]


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    resolved = path.resolve()
    if HERE not in resolved.parents and resolved != HERE:
        raise SystemExit(f"Refusing to write outside annotation_validation: {path}")
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def cohen_kappa_manual(first: list[str], second: list[str]) -> float:
    count = len(first)
    observed = sum(left == right for left, right in zip(first, second)) / count
    expected = 0.0
    for label in LABELS:
        expected += (first.count(label) / count) * (second.count(label) / count)
    if expected == 1:
        return 1.0 if observed == 1 else float("nan")
    return (observed - expected) / (1 - expected)


def main() -> None:
    filled = read_table(FILLED)
    final = read_table(FINAL)
    if len(filled) != 60:
        raise SystemExit(f"Expected 60 rows, found {len(filled)}.")
    if filled["sample_id"].duplicated().any() or filled.duplicated(KEYS).any():
        raise SystemExit("The filled sheet has a duplicate sample or answer key.")
    labels = filled["annotator_label"].str.strip()
    if not labels.isin(LABELS).all():
        bad = sorted(set(labels) - set(LABELS))
        raise SystemExit(f"Invalid annotator labels: {bad}")
    study = final[KEYS + ["prompt", "response", "evaluation"]].copy()
    if study.duplicated(KEYS).any():
        raise SystemExit("The final 450-answer table has a duplicate answer key.")
    if not study["evaluation"].str.strip().isin(LABELS).all():
        raise SystemExit("The final table contains a label outside the three classes.")
    merged = filled.merge(study, on=KEYS, how="left", suffixes=("", "_study"), indicator=True)
    if len(merged) != 60 or not merged["_merge"].eq("both").all():
        raise SystemExit("The 60 rows do not match the final table one to one.")
    if not merged["prompt"].eq(merged["prompt_study"]).all() or not merged["response"].eq(merged["response_study"]).all():
        raise SystemExit("A prompt or response differs from the final table.")
    study_labels = merged["evaluation"].str.strip().tolist()
    second_labels = labels.tolist()
    matches = sum(left == right for left, right in zip(study_labels, second_labels))
    observed = matches / 60
    manual = cohen_kappa_manual(study_labels, second_labels)
    sklearn_kappa = float(cohen_kappa_score(study_labels, second_labels, labels=LABELS))
    if abs(manual - sklearn_kappa) > 1e-10:
        raise SystemExit(f"Kappa methods differ: manual {manual} sklearn {sklearn_kappa}")
    matrix = confusion_matrix(study_labels, second_labels, labels=LABELS)
    rows = []
    for index, label in enumerate(LABELS):
        both = int(matrix[index, index])
        study_count = int(matrix[index, :].sum())
        second_count = int(matrix[:, index].sum())
        denominator = study_count + second_count
        rows.append(
            {
                "label": label,
                "both": both,
                "study_count": study_count,
                "second_count": second_count,
                "match_given_study_label": "" if study_count == 0 else f"{both / study_count:.6f}",
                "specific_agreement": "" if denominator == 0 else f"{(2 * both) / denominator:.6f}",
            }
        )
    comparison = pd.DataFrame(
        {
            "sample_id": merged["sample_id"],
            "misconception_id": merged["misconception_id"],
            "model": merged["model"],
            "prompt_type": merged["prompt_type"],
            "prompt": merged["prompt"],
            "response": merged["response"],
            "study_label": study_labels,
            "annotator_label": second_labels,
            "labels_match": ["yes" if left == right else "no" for left, right in zip(study_labels, second_labels)],
            "annotator_notes": merged["annotator_notes"],
        }
    )
    disagreements = comparison.loc[comparison["labels_match"].eq("no")].copy()
    disagreements["review_note"] = ""
    disagreements["resolution"] = ""
    write_table(comparison, HERE / "agreement_comparison.csv")
    write_table(disagreements, HERE / "disagreements.csv")
    matrix_frame = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    matrix_frame.insert(0, "study_label", LABELS)
    write_table(matrix_frame.reset_index(drop=True), HERE / "confusion_matrix.csv")
    write_table(pd.DataFrame(rows), HERE / "class_agreement.csv")
    study_counts = {label: study_labels.count(label) for label in LABELS}
    lines = [
        "# Validation of the original labels",
        "",
        "A second person labeled 60 answers from the main study. The study label is the `evaluation` value in `results/combined_evaluation_450_final.csv`. The comparison uses model, misconception id, and prompt type, and it checks that the prompt and the answer text are the same. No earlier review table was used. Neither label was edited.",
        "",
        "The 60 answers were drawn to include every saved misconception label and an enlarged share of unclear and otherwise difficult answers. The agreement therefore describes this sheet. It does not by itself describe all 450 answers.",
        "",
        "## Agreement",
        "",
        f"Rows: 60. Duplicate keys: 0. Invalid labels: 0. Prompt and answer mismatches: 0.",
        f"Observed agreement: {matches}/60 = {observed:.6f}.",
        f"Cohen's kappa: {manual:.6f}.",
        f"The manual formula and `sklearn.metrics.cohen_kappa_score` differ by {abs(manual - sklearn_kappa):.3e}.",
        f"Disagreements: {60 - matches}. They are listed in `disagreements.csv` and were not resolved.",
        "",
        "Study-label counts in this sheet: "
        + ", ".join(f"{label} {study_counts[label]}" for label in LABELS)
        + ".",
        "",
        "## Confusion matrix",
        "",
        "Rows are the final study label. Columns are the second annotator.",
        "",
        "| Study label | correct | misconception | unclear |",
        "| --- | --- | --- | --- |",
    ]
    for index, label in enumerate(LABELS):
        lines.append(f"| {label} | {int(matrix[index, 0])} | {int(matrix[index, 1])} | {int(matrix[index, 2])} |")
    lines.extend(
        [
            "",
            "## Agreement by class",
            "",
            "Match given the study label is the share of rows with that study label on which the second annotator used the same label. Specific agreement is `2n_ii / (n_i. + n_.i)`.",
            "",
            "| Label | Both | Study count | Second count | Match given study label | Specific agreement |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['both']} | {row['study_count']} | {row['second_count']} | {row['match_given_study_label']} | {row['specific_agreement']} |"
        )
    lines.extend(
        [
            "",
            "## Text for the report",
            "",
            (
                f"A second annotator labeled a 60-answer validation sheet drawn from the final 450-answer table. "
                f"The sheet contains all {study_counts['misconception']} misconception labels in the study and an enlarged share of unclear and other difficult answers, so the result describes this sheet rather than a simple random sample of all 450 answers. "
                f"The prompts and answer texts match the final table. Observed agreement is {matches}/60 ({observed:.1%}), and Cohen's kappa is {manual:.3f}. "
                f"The same kappa is obtained from the manual three-class formula and from scikit-learn. "
                f"{60 - matches} rows disagree. Those disagreements are stored for later review and were not used to change either label."
            ),
            "",
            "Files: `agreement_comparison.csv` has all 60 rows and both labels. `disagreements.csv` has only the mismatches. `confusion_matrix.csv` and `class_agreement.csv` store the tables above.",
            "",
        ]
    )
    (HERE / "validation_results.md").write_text("\n".join(lines), encoding="utf-8")
    (HERE / "agreement_status.md").write_text(
        "\n".join(
            [
                "# Agreement status",
                "",
                f"Observed agreement: {matches}/60 = {observed:.6f}.",
                f"Cohen's kappa: {manual:.6f}.",
                f"Disagreements: {60 - matches}.",
                "",
                "The study label is the final 450-answer label. The second label is `annotator_label` in `annotator_sheet_filled.csv`.",
                "The manual kappa and scikit-learn agree. Details are in `validation_results.md`.",
                "Disagreements were not resolved and the original labels were not changed.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"agreement {matches}/60")
    print(f"kappa {manual:.6f}")
    print(f"sklearn {sklearn_kappa:.6f}")
    print(f"disagreements {60 - matches}")


if __name__ == "__main__":
    main()
