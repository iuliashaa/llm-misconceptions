# -*- coding: utf-8 -*-
"""Check a filled annotation sheet without editing the saved answers."""

from pathlib import Path

from sheet_common import HERE, LABELED_SHEET, SOURCE, check_filled_sheet, read_table, validate_source, write_table

CHECK = HERE / "check"


def main() -> None:
    source = read_table(SOURCE)
    source_errors = validate_source(source)
    sheet = read_table(LABELED_SHEET)
    result = check_filled_sheet(sheet, source)
    errors = source_errors + list(result["errors"])
    missing = result["missing"]
    invalid = result["invalid"]
    disputed = result["disputed"]
    counts = result["counts"]
    CHECK.mkdir(parents=True, exist_ok=True)
    write_table(missing, CHECK / "missing_labels.csv")
    write_table(invalid, CHECK / "invalid_labels.csv")
    write_table(disputed, CHECK / "disputed_cases.csv")
    if not counts.empty:
        write_table(counts, CHECK / "label_counts.csv")
    valid = 0 if counts.empty else int(counts["correct"].astype(int).sum() + counts["misconception"].astype(int).sum() + counts["unclear"].astype(int).sum())
    lines = [
        "# Annotation check",
        "",
        "This check reads the annotation sheet and the saved answers. It does not edit either file.",
        "",
        f"Valid labels: {valid} of 270.",
        f"Missing labels: {len(missing)}.",
        f"Invalid labels: {len(invalid)}.",
        f"Rows with an annotator note: {len(disputed)}.",
        "",
    ]
    if errors:
        lines.append("## Errors")
        lines.append("")
        lines.extend(f"- {error}" for error in errors)
        lines.append("")
    lines.extend(
        [
            "## Class counts",
            "",
            "Counts below describe only the cells that currently contain a valid label.",
            "A zero in `correct`, `misconception`, or `unclear` means that no row in that group has that label yet.",
            "It is not a rate and it is not a study result.",
            "Rates, Wilson intervals, and paired tests are calculated by `analyze_additional.py` only after all 270 labels are valid.",
            "",
            "`disputed_cases.csv` lists rows whose `notes` cell is not empty.",
            "An `unclear` label without a note is not copied into that list: `unclear` is one of the three valid classes.",
            "",
            "The separate 60-answer sheet in `annotation_validation/` is not read here.",
            "Agreement on the separate 60-answer sample is calculated by `annotation_validation/compute_validation.py`. This check does not read those labels.",
            "",
        ]
    )
    (CHECK / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"valid {valid}")
    print(f"missing {len(missing)}")
    print(f"invalid {len(invalid)}")
    print(f"disputed {len(disputed)}")
    print(f"errors {len(errors)}")
    if errors or len(invalid):
        raise SystemExit("The annotation sheet has errors or invalid labels.")


if __name__ == "__main__":
    main()
