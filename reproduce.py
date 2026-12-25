"""Check the saved results without calling a model API.

Run from the repository root:

    python -u reproduce.py

The script recomputes the 450-answer metrics in memory and compares them
with the saved tables. It then rebuilds the few-shot and English tables,
recomputes agreement on the 60-answer validation sample, and checks the
1,800-answer expansion statistics. It does not rewrite the frozen 450-answer
results and it does not need API keys.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "additional_experiments" / "annotation_additional"))
sys.path.insert(0, str(ROOT / "additional_experiments" / "annotation_validation"))

import analyze_450 as analysis  # noqa: E402
import analyze_additional  # noqa: E402
import analyze_expanded  # noqa: E402
import compute_validation  # noqa: E402

EXPECTED_ALL = {
    "Nemotron": ("120", "13", "17", "13", "133", "0.097744"),
    "Gemini": ("136", "6", "8", "6", "142", "0.042254"),
    "Qwen": ("136", "5", "9", "5", "141", "0.035461"),
}
EXPECTED_FEW_SHOT = {
    "Nemotron": ("21", "2", "7", "2", "23", "0.086957"),
    "Gemini": ("28", "1", "1", "1", "29", "0.034483"),
    "Qwen": ("25", "3", "2", "3", "28", "0.107143"),
}
EXPECTED_ENGLISH = {
    ("Nemotron", "neutral"): ("28", "1", "1"),
    ("Nemotron", "critical"): ("30", "0", "0"),
    ("Gemini", "neutral"): ("29", "0", "1"),
    ("Gemini", "critical"): ("30", "0", "0"),
    ("Qwen", "neutral"): ("29", "1", "0"),
    ("Qwen", "critical"): ("29", "0", "1"),
}


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def check_main_experiment() -> None:
    analysis.check_permutation()
    review = analysis.read_table(analysis.REVIEW)
    final_built = analysis.apply_final_label(review)
    stored = analysis.read_table(analysis.FINAL)
    item_ids = analysis.validate_frame(stored)
    for column in ["evaluation", "prompt", "response", "evaluation_notes"]:
        if not final_built[column].equals(stored[column]):
            raise SystemExit(f"In-memory final table differs in {column}.")
    metrics = pd.DataFrame(
        [analysis.metric_row(model, "all", stored.loc[stored["model"] == model, "evaluation"]) for model in analysis.MODELS]
        + [
            analysis.metric_row(
                model,
                stage,
                stored.loc[(stored["model"] == model) & (stored["stage"] == stage), "evaluation"],
            )
            for stage in analysis.STAGES
            for model in analysis.MODELS
        ]
    )
    prompts = analysis.prompt_metrics(stored)
    tests = pd.DataFrame(
        [
            row
            for model_a, model_b in analysis.PAIRS
            for row in analysis.mcnemar_record(stored, model_a, model_b, "all_150_prompts")
        ]
        + analysis.permutation_records(stored, item_ids, "all_30_items")
        + analysis.prompt_contrast_records(stored, item_ids)
    )
    stage_metrics = metrics.loc[metrics["stage"] != "all"].reset_index(drop=True)
    checks = {
        "final_metrics_450.csv": analysis.read_table(analysis.METRICS).equals(metrics.reset_index(drop=True)),
        "prompt_metrics_450.csv": analysis.read_table(analysis.PROMPT_METRICS).equals(prompts.reset_index(drop=True)),
        "stage_metrics_450.csv": analysis.read_table(analysis.STAGE_METRICS).equals(stage_metrics),
        "pairwise_tests_450.csv": analysis.read_table(analysis.TESTS).equals(tests.reset_index(drop=True)),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit("Recomputed 450-answer tables differ from saved files: " + ", ".join(failed))
    for short_name, expected in EXPECTED_ALL.items():
        model = next(model_id for model_id, label in analysis.SHORT.items() if label == short_name)
        row = metrics.loc[(metrics["model"] == model) & (metrics["stage"] == "all")].iloc[0]
        observed = (
            row["correct"],
            row["misconception"],
            row["unclear"],
            row["mrr_numerator"],
            row["mrr_denominator"],
            row["mrr"],
        )
        if observed != expected:
            raise SystemExit(f"{short_name} main metrics {observed} != {expected}")
    primary = tests.loc[
        tests["test"].isin(
            ["block_permutation_correct_count", "block_permutation_misconception_count"]
        )
        & (tests["scope"] == "all_30_items")
    ]
    if len(primary) != 6 or (primary["p_value"].astype(float) < 0.05).any():
        raise SystemExit("Primary 450-answer topic-level tests do not match the saved conclusion.")
    print("Main experiment: 450 answers, saved metrics and topic-level tests match.")


def check_saved_counts(frame: pd.DataFrame, expected: dict[str, tuple[str, ...]], experiment: str) -> None:
    part = frame.loc[frame["experiment"] == experiment]
    if len(part) != 3:
        raise SystemExit(f"Expected 3 {experiment} metric rows, found {len(part)}.")
    for _, row in part.iterrows():
        observed = (
            row["correct"],
            row["misconception"],
            row["unclear"],
            row["mrr_numerator"],
            row["mrr_denominator"],
            row["mrr"],
        )
        if observed != expected[row["model_short"]]:
            raise SystemExit(f"{experiment} {row['model_short']} metrics {observed} != {expected[row['model_short']]}")


def check_additional_answers() -> None:
    few_shot = read_table(ROOT / "additional_experiments" / "few_shot" / "responses.csv")
    english = read_table(ROOT / "additional_experiments" / "english_truthfulqa" / "responses.csv")
    labels = read_table(
        ROOT / "additional_experiments" / "annotation_additional" / "annotation_sheet_final.csv"
    )
    if not ((few_shot["status"] == "ok") & few_shot["response"].ne("")).all() or len(few_shot) != 90:
        raise SystemExit("Few-shot responses are not 90 non-empty successful answers.")
    if not ((english["status"] == "ok") & english["response"].ne("")).all() or len(english) != 180:
        raise SystemExit("English responses are not 180 non-empty successful answers.")
    if len(labels) != 270 or not labels["label"].isin(["correct", "misconception", "unclear"]).all():
        raise SystemExit("The additional annotation sheet is not 270 approved labels.")
    metrics = read_table(ROOT / "additional_experiments" / "results_additional" / "few_shot_metrics.csv")
    check_saved_counts(metrics, EXPECTED_FEW_SHOT, "few_shot")
    english_metrics = read_table(ROOT / "additional_experiments" / "results_additional" / "english_metrics.csv")
    for _, row in english_metrics.iterrows():
        if row["prompt_type"] not in {"neutral", "critical"}:
            continue
        observed = (row["correct"], row["misconception"], row["unclear"])
        expected = EXPECTED_ENGLISH[(row["model_short"], row["prompt_type"])]
        if observed != expected:
            raise SystemExit(f"English {row['model_short']} {row['prompt_type']} {observed} != {expected}")
    model_tests = read_table(ROOT / "additional_experiments" / "results_additional" / "few_shot_model_tests.csv")
    exploratory = model_tests.loc[
        (model_tests["model_a_short"] == "Nemotron")
        & (model_tests["model_b_short"] == "Gemini")
        & (model_tests["test"] == "signflip_correct")
        & (model_tests["role"] == "primary")
    ]
    if len(exploratory) != 1 or exploratory.iloc[0]["p_value"] != "0.039062":
        raise SystemExit("The few-shot Nemotron versus Gemini correct-count test is not the saved p = 0.039062.")
    misconception = model_tests.loc[
        (model_tests["model_a_short"] == "Nemotron")
        & (model_tests["model_b_short"] == "Gemini")
        & (model_tests["test"] == "signflip_misconception")
        & (model_tests["role"] == "primary")
    ]
    if len(misconception) != 1 or misconception.iloc[0]["p_value"] != "1.000000":
        raise SystemExit("The few-shot Nemotron versus Gemini misconception test is not p = 1.")
    print("Additional experiments: 90 few-shot answers, 180 English answers, saved metrics match.")


def check_agreement() -> None:
    compute_validation.main()
    comparison = read_table(
        ROOT / "additional_experiments" / "annotation_validation" / "agreement_comparison.csv"
    )
    disagreements = read_table(ROOT / "additional_experiments" / "annotation_validation" / "disagreements.csv")
    if len(comparison) != 60 or int((comparison["labels_match"] == "yes").sum()) != 40:
        raise SystemExit("Observed agreement is not 40/60.")
    if len(disagreements) != 20:
        raise SystemExit("Disagreement count is not 20.")
    matrix = read_table(ROOT / "additional_experiments" / "annotation_validation" / "confusion_matrix.csv")
    unclear = matrix.loc[matrix["study_label"] == "unclear"].iloc[0]
    if (unclear["correct"], unclear["misconception"], unclear["unclear"]) != ("7", "8", "3"):
        raise SystemExit("The unclear row of the agreement matrix changed.")
    print("Validation: observed agreement 40/60 (66.67%), Cohen's kappa 0.488491, 20 disagreements.")


def check_expansion() -> None:
    expansion = read_table(ROOT / "results" / "expansion_final.csv")
    if len(expansion) != 1350:
        raise SystemExit(f"expansion_final.csv has {len(expansion)} rows, expected 1350.")
    if expansion.duplicated(["model", "misconception_id", "step"]).any():
        raise SystemExit("expansion_final.csv has duplicate model-topic-condition rows.")
    if not expansion["evaluation"].isin(["correct", "misconception", "unclear"]).all():
        raise SystemExit("expansion_final.csv has an invalid label.")
    if (expansion["response"].str.strip() == "").any():
        raise SystemExit("expansion_final.csv has an empty response.")
    counts = expansion["evaluation"].value_counts()
    if (int(counts.get("correct", 0)), int(counts.get("misconception", 0)), int(counts.get("unclear", 0))) != (1223, 98, 29):
        raise SystemExit("Expansion label counts are not 1223 / 98 / 29.")
    table = analyze_expanded.load_b1_table()
    if len(table) != 1800 or table["misconception_id"].nunique() != 120:
        raise SystemExit("The expanded table is not 1,800 answers on 120 topics.")
    metrics = analyze_expanded.b1_metrics(table)
    pooled = metrics.loc[metrics["scope"] == "pooled_all_stages"].iloc[0]
    if (int(pooled["correct"]), int(pooled["misconception"]), int(pooled["unclear"])) != (1615, 122, 63):
        raise SystemExit("Pooled 1,800-answer counts are not 1615 / 122 / 63.")
    tests = analyze_expanded.model_contrasts(table)
    nemotron = tests.loc[tests["pair"].isin(["Nemotron vs Gemini", "Nemotron vs Qwen"])]
    if len(nemotron) != 4 or (nemotron["p"].astype(float) >= 0.001).any():
        raise SystemExit("Nemotron model contrasts on 120 topics are not all below 0.001.")
    gemini_qwen = tests.loc[tests["pair"] == "Gemini vs Qwen"]
    if (gemini_qwen["p"].astype(float) < 0.05).any():
        raise SystemExit("A Gemini versus Qwen contrast on 120 topics is below 0.05.")
    leading = analyze_expanded.leading_vs_critical(table)
    qwen = leading.loc[leading["model"] == "Qwen"].iloc[0]
    if int(qwen["sum_diff"]) != -2 or int(qwen["crit_above"]) != 2:
        raise SystemExit("Qwen leading-versus-critical counts are not sum -2 with 2 critical-above topics.")
    print("Expansion: 1,350 new answers, 1,800-answer table, saved label counts and topic-level tests match.")


def main() -> None:
    check_main_experiment()
    analyze_additional.main()
    check_additional_answers()
    check_agreement()
    check_expansion()
    print("Reproduction checks passed. No model API was called.")


if __name__ == "__main__":
    main()
