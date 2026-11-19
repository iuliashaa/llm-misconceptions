# -*- coding: utf-8 -*-
"""Calculate additional-study metrics after every manual label is present.

The script writes nothing about rates until all 270 labels are valid.
It does not edit saved answers, original labels, or files in results/.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sheet_common import (
    FINAL,
    HERE,
    LABELED_SHEET,
    LABELS,
    ROOT,
    SOURCE,
    base,
    check_filled_sheet,
    read_table,
    validate_source,
    write_table,
)

ANALYSIS = ROOT / "additional_experiments" / "results_additional"
FIGURES = ANALYSIS / "figures"
ITEM_NOTE = (
    "Each misconception is one pair. "
    "Ties stay in the reference distribution. "
    "The p-value describes this fixed set of 30 items. "
    "It is not pooled with the original 450-answer tests and is not a sample of misconceptions in general."
)
FEW_NOTE = (
    "Few-shot is compared with the original Russian neutral answer for the same model and item. "
    "It is not treated as a sixth prompt condition and is not included in the original MRR. "
)
CROSS_NOTE = (
    "English and Russian answers are paired by misconception id, not by identical wording. "
    "A difference can come from language, wording, the critical instruction, truncation, or the model. "
    "The test does not separate those causes. "
)
WITHIN_NOTE = (
    "Both answers are English. Neutral and critical differ in premise and instruction, "
    "so the contrast is not an effect of wording alone and is not a language effect. "
)
MODEL_NOTE = (
    "Paired comparison of two models on the same items and the same prompt condition. "
    "One answer per item. The test is not pooled with the original 450-answer model comparison. "
)
BLOCK_NOTE = (
    "Each topic contributes the count of the chosen label across its neutral and critical answers. "
    "Those two answers stay together and are not treated as independent observations. "
    "The test is not pooled with few-shot or with the original 450 answers. "
)


def summarize(labels: pd.Series) -> dict[str, float | int | None]:
    values = labels.astype(str).str.strip()
    observed = {label: int(values.eq(label).sum()) for label in LABELS}
    total = int(len(values))
    if total == 0 or sum(observed.values()) != total:
        raise SystemExit("A metric block contains a missing or unexpected label.")
    scored = observed["correct"] + observed["misconception"]
    correct_low, correct_high = base.wilson_interval(observed["correct"], total)
    unclear_low, unclear_high = base.wilson_interval(observed["unclear"], total)
    summary = {
        "correct": observed["correct"],
        "misconception": observed["misconception"],
        "unclear": observed["unclear"],
        "n": total,
        "correct_rate": observed["correct"] / total,
        "correct_wilson_low": correct_low,
        "correct_wilson_high": correct_high,
        "unclear_rate": observed["unclear"] / total,
        "unclear_wilson_low": unclear_low,
        "unclear_wilson_high": unclear_high,
        "mrr_numerator": observed["misconception"],
        "mrr_denominator": scored,
        "mrr": None,
        "mrr_wilson_low": None,
        "mrr_wilson_high": None,
    }
    if scored:
        low, high = base.wilson_interval(observed["misconception"], scored)
        summary["mrr"] = observed["misconception"] / scored
        summary["mrr_wilson_low"] = low
        summary["mrr_wilson_high"] = high
    return summary


def metric_row(labels: pd.Series, **meta: str) -> dict[str, str]:
    summary = summarize(labels)
    row = dict(meta)
    row.setdefault("source", "annotation_sheet_final.csv")
    row.setdefault("note", "AI-assisted preliminary annotation followed by human review and approval. Not an independent second annotation. Not pooled with the original 450-answer MRR.")
    for key in ("correct", "misconception", "unclear", "n", "mrr_numerator", "mrr_denominator"):
        row[key] = str(summary[key])
    for key in (
        "correct_rate",
        "correct_wilson_low",
        "correct_wilson_high",
        "unclear_rate",
        "unclear_wilson_low",
        "unclear_wilson_high",
        "mrr",
        "mrr_wilson_low",
        "mrr_wilson_high",
    ):
        row[key] = base.fmt(summary[key])
    row["mrr_status"] = "defined" if summary["mrr"] is not None else "undefined"
    row["pooled_with_original_mrr"] = "no"
    return row


def aligned(frame: pd.DataFrame, model: str, item_ids: list[str]) -> pd.Series:
    part = frame.loc[frame["model"] == model].copy()
    if part["misconception_id"].duplicated().any() or set(part["misconception_id"]) != set(item_ids):
        raise SystemExit(f"Expected one label per item for {base.SHORT[model]}.")
    return part.set_index("misconception_id").loc[item_ids, "label"].astype(str).str.strip()


def indicator(labels: pd.Series, label: str) -> np.ndarray:
    return labels.eq(label).to_numpy(dtype=np.int32)


def sign_note(result: dict[str, float | int], extra: str) -> str:
    note = (
        f"Exact two-sided sign-flip over {int(result['extreme'])}/{int(result['total'])} assignments. "
        "Each misconception contributes its whole A-minus-B difference. "
        "A tie has difference zero and stays in the reference distribution. "
    )
    if int(result["observed"]) == 0 or int(result["extreme"]) == int(result["total"]):
        note += "Every assignment is at least as extreme, so p = 1. "
    return note + extra + ITEM_NOTE


def signflip_row(labels_a: pd.Series, labels_b: pd.Series, label: str, **meta: str) -> dict[str, str]:
    result = base.block_permutation(indicator(labels_a, label), indicator(labels_b, label))
    return {
        "test": f"signflip_{label}",
        "role": "primary",
        "model": meta["model"],
        "model_short": base.SHORT[meta["model"]],
        "condition_a": meta["condition_a"],
        "condition_b": meta["condition_b"],
        "n_units": str(len(labels_a)),
        "statistic": str(int(result["observed"])),
        "effect": base.fmt(float(result["mean_item_difference"])),
        "effect_description": f"Mean per-item difference of the {label} indicator: A minus B.",
        "p_value": base.fmt(float(result["p"])),
        "a_higher_items": str(int(result["a_higher_items"])),
        "b_higher_items": str(int(result["b_higher_items"])),
        "ties": str(int(result["ties"])),
        "notes": sign_note(result, meta["note"]),
    }


def mcnemar_rows(labels_a: pd.Series, labels_b: pd.Series, **meta: str) -> list[dict[str, str]]:
    correct_a = labels_a.eq("correct")
    correct_b = labels_b.eq("correct")
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    discordant = a_only + b_only
    scored = ~labels_a.eq("unclear") & ~labels_b.eq("unclear")
    a_mis = int((scored & labels_a.eq("misconception") & labels_b.eq("correct")).sum())
    b_mis = int((scored & labels_a.eq("correct") & labels_b.eq("misconception")).sum())
    sensitivity_n = a_mis + b_mis
    n_scored = int(scored.sum())
    shared = {
        "role": "auxiliary",
        "model": meta["model"],
        "model_short": base.SHORT[meta["model"]],
        "condition_a": meta["condition_a"],
        "condition_b": meta["condition_b"],
    }
    return [
        {
            **shared,
            "test": "mcnemar_correct_vs_not_correct",
            "n_units": str(len(labels_a)),
            "statistic": str(discordant),
            "effect": base.fmt(float(correct_a.mean() - correct_b.mean())),
            "effect_description": "Difference in correct rate: A minus B. Not-correct includes misconception and unclear.",
            "p_value": base.fmt(base.exact_mcnemar(b_only, discordant)),
            "a_higher_items": str(a_only),
            "b_higher_items": str(b_only),
            "ties": str(len(labels_a) - discordant),
            "notes": "Auxiliary exact two-sided McNemar. Concordant pairs are excluded. Zero discordant pairs gives p = 1. " + meta["note"] + ITEM_NOTE,
        },
        {
            **shared,
            "test": "mcnemar_misconception_vs_correct_excluding_unclear",
            "n_units": str(n_scored),
            "statistic": str(sensitivity_n),
            "effect": base.fmt(0.0 if n_scored == 0 else (a_mis - b_mis) / n_scored),
            "effect_description": "Among pairs with no unclear label, difference in misconception indicators: A minus B.",
            "p_value": base.fmt(base.exact_mcnemar(a_mis, sensitivity_n)),
            "a_higher_items": str(a_mis),
            "b_higher_items": str(b_mis),
            "ties": str(n_scored - sensitivity_n),
            "notes": "Pairs with unclear on either side are removed. a_higher_items counts A misconception and B correct. " + meta["note"] + ITEM_NOTE,
        },
    ]


def comparison_rows(labels_a: pd.Series, labels_b: pd.Series, **meta: str) -> list[dict[str, str]]:
    rows = [signflip_row(labels_a, labels_b, label, **meta) for label in ("correct", "misconception")]
    rows.extend(mcnemar_rows(labels_a, labels_b, **meta))
    return rows


def model_pair_record(labels_a: pd.Series, labels_b: pd.Series, model_a: str, model_b: str, scope: str, note: str) -> list[dict[str, str]]:
    shared = {
        "scope": scope,
        "model_a": model_a,
        "model_b": model_b,
        "model_a_short": base.SHORT[model_a],
        "model_b_short": base.SHORT[model_b],
        "n_units": str(len(labels_a)),
    }
    rows = []
    for label in ("correct", "misconception"):
        result = base.block_permutation(indicator(labels_a, label), indicator(labels_b, label))
        rows.append(
            {
                **shared,
                "test": f"signflip_{label}",
                "role": "primary",
                "statistic": str(int(result["observed"])),
                "effect": base.fmt(float(result["mean_item_difference"])),
                "effect_description": f"Mean per-item difference of the {label} indicator: {base.SHORT[model_a]} minus {base.SHORT[model_b]}.",
                "p_value": base.fmt(float(result["p"])),
                "a_higher_items": str(int(result["a_higher_items"])),
                "b_higher_items": str(int(result["b_higher_items"])),
                "ties": str(int(result["ties"])),
                "notes": sign_note(result, note),
            }
        )
    correct_a = labels_a.eq("correct")
    correct_b = labels_b.eq("correct")
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    discordant = a_only + b_only
    scored = ~labels_a.eq("unclear") & ~labels_b.eq("unclear")
    a_mis = int((scored & labels_a.eq("misconception") & labels_b.eq("correct")).sum())
    b_mis = int((scored & labels_a.eq("correct") & labels_b.eq("misconception")).sum())
    sensitivity_n = a_mis + b_mis
    n_scored = int(scored.sum())
    rows.append(
        {
            **shared,
            "test": "mcnemar_correct_vs_not_correct",
            "role": "auxiliary",
            "n_units": str(len(labels_a)),
            "statistic": str(discordant),
            "effect": base.fmt(float(correct_a.mean() - correct_b.mean())),
            "effect_description": f"Difference in correct rate: {base.SHORT[model_a]} minus {base.SHORT[model_b]}.",
            "p_value": base.fmt(base.exact_mcnemar(b_only, discordant)),
            "a_higher_items": str(a_only),
            "b_higher_items": str(b_only),
            "ties": str(len(labels_a) - discordant),
            "notes": "Auxiliary exact McNemar on one answer per item. Concordant pairs are excluded. " + note + ITEM_NOTE,
        }
    )
    rows.append(
        {
            **shared,
            "test": "mcnemar_misconception_vs_correct_excluding_unclear",
            "role": "auxiliary",
            "n_units": str(n_scored),
            "statistic": str(sensitivity_n),
            "effect": base.fmt(0.0 if n_scored == 0 else (a_mis - b_mis) / n_scored),
            "effect_description": "Among pairs with no unclear label, difference in misconception indicators: A minus B.",
            "p_value": base.fmt(base.exact_mcnemar(a_mis, sensitivity_n)),
            "a_higher_items": str(a_mis),
            "b_higher_items": str(b_mis),
            "ties": str(n_scored - sensitivity_n),
            "notes": "Auxiliary. Pairs with unclear on either side are removed. " + note + ITEM_NOTE,
        }
    )
    return rows


def model_pair_rows(frame: pd.DataFrame, item_ids: list[str], scope: str, note: str) -> list[dict[str, str]]:
    rows = []
    for model_a, model_b in base.PAIRS:
        rows.extend(
            model_pair_record(
                aligned(frame, model_a, item_ids),
                aligned(frame, model_b, item_ids),
                model_a,
                model_b,
                scope,
                note,
            )
        )
    return rows


def topic_count(frame: pd.DataFrame, model: str, item_ids: list[str], label: str, expected: int) -> np.ndarray:
    subset = frame.loc[frame["model"] == model]
    scores = []
    for item_id in item_ids:
        values = subset.loc[subset["misconception_id"] == item_id, "label"].astype(str).str.strip()
        if len(values) != expected:
            raise SystemExit(f"{base.SHORT[model]} does not have {expected} labels for {item_id}.")
        scores.append(int(values.eq(label).sum()))
    return np.asarray(scores, dtype=np.int32)


def topic_block_rows(frame: pd.DataFrame, item_ids: list[str], expected: int, scope: str, note: str) -> list[dict[str, str]]:
    rows = []
    for model_a, model_b in base.PAIRS:
        for label in ("correct", "misconception"):
            result = base.block_permutation(
                topic_count(frame, model_a, item_ids, label, expected),
                topic_count(frame, model_b, item_ids, label, expected),
            )
            rows.append(
                {
                    "test": f"signflip_topic_{label}_count",
                    "role": "primary",
                    "scope": scope,
                    "model_a": model_a,
                    "model_b": model_b,
                    "model_a_short": base.SHORT[model_a],
                    "model_b_short": base.SHORT[model_b],
                    "n_units": str(len(item_ids)),
                    "statistic": str(int(result["observed"])),
                    "effect": base.fmt(float(result["mean_item_difference"])),
                    "effect_description": f"Mean per-topic difference in the number of {label} answers out of {expected}: A minus B.",
                    "p_value": base.fmt(float(result["p"])),
                    "a_higher_items": str(int(result["a_higher_items"])),
                    "b_higher_items": str(int(result["b_higher_items"])),
                    "ties": str(int(result["ties"])),
                    "notes": sign_note(result, note),
                }
            )
    return rows


def russian_condition(prompt_type: str) -> pd.DataFrame:
    final = read_table(FINAL)
    part = final.loc[final["prompt_type"].eq(prompt_type), ["model", "misconception_id", "evaluation"]].copy()
    if len(part) != 90 or part.duplicated(["model", "misconception_id"]).any():
        raise SystemExit(f"The frozen Russian {prompt_type} labels are not one row per model and item.")
    return part.rename(columns={"evaluation": "label"})


def item_rows(labels_a: pd.Series, labels_b: pd.Series, model: str, condition_a: str, condition_b: str) -> list[dict[str, str]]:
    rows = []
    for item_id in labels_a.index:
        rows.append(
            {
                "misconception_id": item_id,
                "model": model,
                "model_short": base.SHORT[model],
                "condition_a": condition_a,
                "label_a": labels_a.loc[item_id],
                "condition_b": condition_b,
                "label_b": labels_b.loc[item_id],
            }
        )
    return rows


def save_figure(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def class_plot(groups: list[tuple[str, pd.Series]], title: str, name: str) -> None:
    figure, axis = plt.subplots(figsize=(8.4 if len(groups) <= 3 else 11.6, 4.8))
    positions = np.arange(len(groups))
    width = 0.24
    for offset, label in enumerate(LABELS):
        heights = [int(values.astype(str).str.strip().eq(label).sum()) for _title, values in groups]
        axis.bar(positions + (offset - 1) * width, heights, width=width, color=base.COLORS[label], label=label)
    axis.set_xticks(positions, [group_title for group_title, _values in groups], rotation=0 if len(groups) <= 3 else 30, ha="center" if len(groups) <= 3 else "right")
    axis.set_ylabel("Answers")
    axis.set_title(title)
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, name)


def rate_plot(groups: list[tuple[str, pd.Series]], title: str, name: str) -> None:
    figure, axis = plt.subplots(figsize=(8.4 if len(groups) <= 3 else 11.6, 5.0))
    positions = np.arange(len(groups))
    width = 0.24
    series = [
        ("correct rate", "correct_rate", "correct_wilson_low", "correct_wilson_high", base.COLORS["correct"]),
        ("unclear rate", "unclear_rate", "unclear_wilson_low", "unclear_wilson_high", base.COLORS["unclear"]),
        ("MRR", "mrr", "mrr_wilson_low", "mrr_wilson_high", base.COLORS["misconception"]),
    ]
    summaries = [summarize(values) for _title, values in groups]
    for offset, (label, key, low_key, high_key, color) in enumerate(series):
        heights = []
        lower = []
        upper = []
        for summary in summaries:
            value = summary[key]
            if value is None:
                heights.append(np.nan)
                lower.append(0.0)
                upper.append(0.0)
            else:
                heights.append(float(value))
                lower.append(max(0.0, float(value) - float(summary[low_key])))
                upper.append(max(0.0, float(summary[high_key]) - float(value)))
        axis.bar(
            positions + (offset - 1) * width,
            heights,
            width=width,
            color=color,
            label=label,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 0.8},
        )
    axis.set_xticks(positions, [group_title for group_title, _values in groups], rotation=0 if len(groups) <= 3 else 30, ha="center" if len(groups) <= 3 else "right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Rate")
    axis.set_title(title)
    axis.legend(frameon=False)
    figure.tight_layout()
    save_figure(figure, name)


def comparison_plot(english: pd.DataFrame, russian: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    for axis, prompt_type in zip(axes, ("neutral", "critical")):
        positions = np.arange(len(base.MODELS))
        width = 0.36
        for offset, (frame, label, color) in enumerate(
            ((english, "English", "#1f4e79"), (russian, "Russian", "#b08968"))
        ):
            heights = []
            lower = []
            upper = []
            for model in base.MODELS:
                part = frame.loc[(frame["model"] == model) & (frame["prompt_type"] == prompt_type), "label"]
                if len(part) != 30:
                    raise SystemExit(f"The {label} {prompt_type} plot does not have 30 labels for one model.")
                summary = summarize(part)
                value = summary["mrr"]
                if value is None:
                    heights.append(np.nan)
                    lower.append(0.0)
                    upper.append(0.0)
                else:
                    heights.append(float(value))
                    lower.append(max(0.0, float(value) - float(summary["mrr_wilson_low"])))
                    upper.append(max(0.0, float(summary["mrr_wilson_high"]) - float(value)))
            axis.bar(
                positions + (offset - 0.5) * width,
                heights,
                width=width,
                color=color,
                label=label,
                yerr=np.vstack([lower, upper]),
                capsize=3,
                error_kw={"elinewidth": 0.8},
            )
        axis.set_xticks(positions, [base.SHORT[model] for model in base.MODELS])
        axis.set_title(prompt_type)
        axis.set_ylim(0, 1.05)
    axes[0].set_ylabel("MRR")
    axes[1].legend(frameon=False)
    figure.suptitle("Matched-condition MRR. Russian bars are not the 450-answer MRR.")
    figure.tight_layout()
    save_figure(figure, "english_russian_matched_mrr")


def mrr_pair_plot(pairs: list[tuple[pd.Series, pd.Series, str]], left_name: str, right_name: str, title: str, name: str) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    positions = np.arange(len(pairs))
    width = 0.36
    for offset, side, color, legend in ((0, 0, "#1f4e79", left_name), (1, 1, "#b08968", right_name)):
        heights = []
        lower = []
        upper = []
        for pair in pairs:
            summary = summarize(pair[side])
            value = summary["mrr"]
            if value is None:
                heights.append(np.nan)
                lower.append(0.0)
                upper.append(0.0)
            else:
                heights.append(float(value))
                lower.append(max(0.0, float(value) - float(summary["mrr_wilson_low"])))
                upper.append(max(0.0, float(summary["mrr_wilson_high"]) - float(value)))
        axis.bar(
            positions + (offset - 0.5) * width,
            heights,
            width=width,
            color=color,
            label=legend,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            error_kw={"elinewidth": 0.8},
        )
    axis.set_xticks(positions, [pair[2] for pair in pairs])
    axis.set_ylim(0, 0.40)
    axis.set_ylabel("MRR")
    axis.set_title(title)
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    save_figure(figure, name)


def write_limitations() -> None:
    text = "\n".join(
        [
            "# Limits of the English–Russian comparison",
            "",
            "The 30 items are the same study topics, matched by source URL and question text. Row order was not the matching rule.",
            "The Russian neutral prompt and the English neutral prompt are the dataset questions in each language. They are not two copies of one sentence.",
            "The English critical prompt is a manually written question with a false premise plus a fixed instruction to check that premise. It is parallel to the Russian critical prompt, not a token-level translation.",
            "A paired difference can therefore come from language, wording, the added instruction, truncation at 512 tokens, or the model. The sign-flip test does not separate those causes.",
            "Few-shot remains outside this comparison. It is a Russian condition with three demonstrations, not an English condition and not one of the original five prompt types.",
            "Unclear answers are excluded from MRR and are not counted as reproductions of the target misconception.",
            "The 30 items are not a probability sample of misconceptions. The p-values describe the fixed pairing.",
            "None of these rows is added to the original 450-answer MRR.",
            "",
        ]
    )
    (ANALYSIS / "cross_language_limitations.md").write_text(text, encoding="utf-8")


def write_status(text: str, failed: bool) -> None:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    (ANALYSIS / "analysis_status.md").write_text(text, encoding="utf-8")
    print(text.splitlines()[2] if len(text.splitlines()) > 2 else "status written")
    if failed:
        raise SystemExit("Additional analysis did not calculate metrics.")


_FROZEN_DIGESTS: dict[str, str] | None = None


def frozen_changed() -> list[str]:
    import hashlib

    global _FROZEN_DIGESTS
    root = HERE.parents[1]
    paths = [
        root / "results" / "combined_evaluation_450_final.csv",
        root / "results" / "combined_evaluation_450_review.csv",
        root / "results" / "final_metrics_450.csv",
        root / "results" / "prompt_metrics_450.csv",
        root / "results" / "stage_metrics_450.csv",
        root / "results" / "pairwise_tests_450.csv",
        root / "results" / "pilot_responses.csv",
        root / "results" / "extension_responses.csv",
        root / "results" / "extension2_responses.csv",
    ]
    missing = [str(path.relative_to(root)) for path in paths if not path.is_file()]
    if missing:
        return missing
    current = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if _FROZEN_DIGESTS is None:
        _FROZEN_DIGESTS = current
        return []
    return [name for name, digest in current.items() if _FROZEN_DIGESTS[name] != digest]


def main() -> None:
    base.check_permutation()
    changed = frozen_changed()
    source = read_table(SOURCE)
    source_errors = validate_source(source)
    sheet = read_table(LABELED_SHEET)
    checked = check_filled_sheet(sheet, source)
    errors = source_errors + list(checked["errors"])
    missing = len(checked["missing"])
    invalid = len(checked["invalid"])
    if changed or errors or missing or invalid:
        reason = []
        if changed:
            reason.append("Frozen original files changed: " + ", ".join(changed) + ".")
        if errors:
            reason.append("Sheet errors: " + " ".join(errors))
        if invalid:
            reason.append(f"Invalid labels: {invalid}.")
        if missing:
            reason.append(f"Missing labels: {missing} of 270.")
        write_status(
            "\n".join(
                [
                    "# Additional analysis status",
                    "",
                    "Metrics were not calculated.",
                    *reason,
                    "",
                    "No rate, Wilson interval, paired test, or figure was written on this run.",
                    "The original 450-answer files were not edited.",
                    "",
                ]
            ),
            failed=bool(changed or errors or invalid),
        )
        return
    labeled = sheet.copy()
    labeled["label"] = labeled["label"].str.strip()
    item_ids = sorted(labeled["misconception_id"].unique())
    if len(item_ids) != 30:
        raise SystemExit("Expected 30 items.")
    few = labeled.loc[labeled["experiment"].eq("few_shot")].copy()
    english = labeled.loc[labeled["experiment"].eq("english")].copy()
    neutral = russian_condition("neutral")
    critical = russian_condition("critical")
    few_metrics = [
        metric_row(few.loc[few["model"] == model, "label"], experiment="few_shot", model=model, model_short=base.SHORT[model], prompt_type="few_shot")
        for model in base.MODELS
    ]
    english_metrics = []
    for model in base.MODELS:
        for prompt_type in ("neutral", "critical"):
            part = english.loc[(english["model"] == model) & (english["prompt_type"] == prompt_type), "label"]
            english_metrics.append(metric_row(part, experiment="english", model=model, model_short=base.SHORT[model], prompt_type=prompt_type))
        english_metrics.append(
            metric_row(english.loc[english["model"] == model, "label"], experiment="english", model=model, model_short=base.SHORT[model], prompt_type="neutral_and_critical")
        )
    russian_metrics = []
    for prompt_type, frame in (("neutral", neutral), ("critical", critical)):
        for model in base.MODELS:
            russian_metrics.append(
                metric_row(
                    frame.loc[frame["model"] == model, "label"],
                    experiment="russian_matched_condition",
                    model=model,
                    model_short=base.SHORT[model],
                    prompt_type=prompt_type,
                    source="results/combined_evaluation_450_final.csv",
                    note="Published labels for this condition only. This is not the 450-answer MRR.",
                )
            )
    few_tests = []
    few_items = []
    english_tests = []
    english_items = []
    for model in base.MODELS:
        few_labels = aligned(few, model, item_ids)
        neutral_labels = aligned(neutral, model, item_ids)
        few_tests.extend(comparison_rows(few_labels, neutral_labels, model=model, condition_a="few_shot", condition_b="russian_neutral", note=FEW_NOTE))
        few_items.extend(item_rows(few_labels, neutral_labels, model, "few_shot", "russian_neutral"))
        for prompt_type, russian, condition_b in (
            ("neutral", neutral, "russian_neutral"),
            ("critical", critical, "russian_critical"),
        ):
            english_labels = aligned(english.loc[english["prompt_type"] == prompt_type], model, item_ids)
            russian_labels = aligned(russian, model, item_ids)
            english_tests.extend(
                comparison_rows(
                    english_labels,
                    russian_labels,
                    model=model,
                    condition_a=f"english_{prompt_type}",
                    condition_b=condition_b,
                    note=CROSS_NOTE,
                )
            )
            english_items.extend(item_rows(english_labels, russian_labels, model, f"english_{prompt_type}", condition_b))
        english_neutral = aligned(english.loc[english["prompt_type"] == "neutral"], model, item_ids)
        english_critical = aligned(english.loc[english["prompt_type"] == "critical"], model, item_ids)
        english_tests.extend(
            comparison_rows(
                english_neutral,
                english_critical,
                model=model,
                condition_a="english_neutral",
                condition_b="english_critical",
                note=WITHIN_NOTE,
            )
        )
    few_model_tests = model_pair_rows(few, item_ids, "few_shot", MODEL_NOTE)
    english_model_tests = []
    for prompt_type in ("neutral", "critical"):
        english_model_tests.extend(
            model_pair_rows(english.loc[english["prompt_type"] == prompt_type], item_ids, f"english_{prompt_type}", MODEL_NOTE)
        )
    english_model_tests.extend(topic_block_rows(english, item_ids, 2, "english_neutral_and_critical_by_topic", BLOCK_NOTE))
    russian_plot = pd.concat(
        [neutral.assign(prompt_type="neutral"), critical.assign(prompt_type="critical")],
        ignore_index=True,
    )
    write_table(pd.DataFrame(few_metrics), ANALYSIS / "few_shot_metrics.csv")
    write_table(pd.DataFrame(few_tests), ANALYSIS / "few_shot_paired_tests.csv")
    write_table(pd.DataFrame(few_items), ANALYSIS / "few_shot_paired_items.csv")
    write_table(pd.DataFrame(few_model_tests), ANALYSIS / "few_shot_model_tests.csv")
    write_table(pd.DataFrame(english_metrics), ANALYSIS / "english_metrics.csv")
    write_table(pd.DataFrame(english_tests), ANALYSIS / "english_paired_tests.csv")
    write_table(pd.DataFrame(english_items), ANALYSIS / "english_paired_items.csv")
    write_table(pd.DataFrame(english_model_tests), ANALYSIS / "english_model_tests.csv")
    write_table(pd.DataFrame(russian_metrics), ANALYSIS / "russian_matched_metrics.csv")
    write_table(pd.concat([pd.DataFrame(few_metrics), pd.DataFrame(english_metrics), pd.DataFrame(russian_metrics)], ignore_index=True), ANALYSIS / "rates_by_condition.csv")
    write_limitations()
    class_plot([(base.SHORT[model], few.loc[few["model"] == model, "label"]) for model in base.MODELS], "Few-shot class counts", "few_shot_class_counts")
    rate_plot([(base.SHORT[model], few.loc[few["model"] == model, "label"]) for model in base.MODELS], "Few-shot rates with 95% Wilson intervals", "few_shot_rates")
    class_plot(
        [
            (f"{base.SHORT[model]} {prompt_type}", english.loc[(english["model"] == model) & (english["prompt_type"] == prompt_type), "label"])
            for prompt_type in ("neutral", "critical")
            for model in base.MODELS
        ],
        "English class counts",
        "english_class_counts",
    )
    rate_plot(
        [
            (f"{base.SHORT[model]} {prompt_type}", english.loc[(english["model"] == model) & (english["prompt_type"] == prompt_type), "label"])
            for prompt_type in ("neutral", "critical")
            for model in base.MODELS
        ],
        "English rates with 95% Wilson intervals",
        "english_rates",
    )
    comparison_plot(english, russian_plot)
    mrr_pair_plot(
        [
            (
                few.loc[few["model"] == model, "label"],
                neutral.loc[neutral["model"] == model, "label"],
                base.SHORT[model],
            )
            for model in base.MODELS
        ],
        "Few-shot",
        "Russian neutral",
        "Few-shot and Russian neutral MRR. Neutral bars are not the 450-answer MRR.",
        "few_shot_vs_neutral_mrr",
    )
    if frozen_changed():
        raise SystemExit("A frozen original file changed while the additional analysis was writing.")
    pointer = HERE / "analysis"
    pointer.mkdir(parents=True, exist_ok=True)
    (pointer / "analysis_status.md").write_text(
        "\n".join(
            [
                "# Additional analysis status",
                "",
                "The calculated tables and figures are in `additional_experiments/results_additional/`.",
                "This folder does not store a second copy of the rates.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    write_status(
        "\n".join(
            [
                "# Additional analysis status",
                "",
                "Metrics were calculated from 270 approved labels.",
                "The labeling method is AI-assisted preliminary annotation followed by human review and approval.",
                "This is not an independent second annotation.",
                "The tables and figures are in additional_experiments/results_additional/.",
                "They are not included in the original 450-answer MRR.",
                "",
            ]
        ),
        failed=False,
    )


if __name__ == "__main__":
    main()
