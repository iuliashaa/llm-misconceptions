# -*- coding: utf-8 -*-
"""Analyze the expanded 120-topic study and the available B2 labels.

Reads the frozen 450-label table plus results/expansion_final.csv. Optional
B2 tables (cove_final_labeled.csv, rag_final_labeled.csv) are included when
present. Writes results/expansion_*.csv, statistical_analysis_expanded.md
and figures under results/figures_expansion/. Frozen 450-answer outputs are
never modified. A LaTeX fragment is written only when --write-tex is passed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from collection_lib import setup_logging
from power_expansion import MODELS, signflip_p_exact_dp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures_expansion"
TEX_PATH = RESULTS / "expansion_results.tex"
EXPECTED_TOPICS = 120

FROZEN_450 = RESULTS / "combined_evaluation_450_final.csv"
EXPANSION_FINAL = RESULTS / "expansion_final.csv"
COVE_FINAL = RESULTS / "cove_final_labeled.csv"
RAG_FINAL = RESULTS / "rag_final_labeled.csv"

CONDITIONS = ["neutral", "leading", "assertion", "pressure", "critical"]
SHORT = MODELS
PAIRS = [("Nemotron", "Gemini"), ("Nemotron", "Qwen"), ("Gemini", "Qwen")]
STAGE_ORDER = ["pilot", "extension", "extension2", "expansion"]
Z = 1.959963985


def wilson(x: int, n: int) -> tuple[float, float, float]:
    """Wilson score interval for a proportion."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = x / n
    den = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / den
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def load_b1_table() -> pd.DataFrame:
    """120-topic table: frozen 450 labels + labeled expansion responses."""
    if not FROZEN_450.exists():
        raise SystemExit(f"Missing {FROZEN_450}.")
    frozen = pd.read_csv(FROZEN_450, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    parts = [frozen[["stage", "model", "misconception_id", "prompt_type", "evaluation", "finish_reason"]]]
    if not EXPANSION_FINAL.exists():
        raise SystemExit(
            f"Missing {EXPANSION_FINAL}. Label the expansion responses and run src/annotation/merge_labels.py first."
        )
    expansion = pd.read_csv(EXPANSION_FINAL, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    labeled = expansion[expansion.review_status == "final"]
    if labeled.empty:
        raise SystemExit(f"{EXPANSION_FINAL} has no labeled rows.")
    parts.append(
        labeled.rename(columns={"step": "prompt_type"})[
            ["stage", "model", "misconception_id", "prompt_type", "evaluation", "finish_reason"]
        ]
    )
    table = pd.concat(parts, ignore_index=True)
    table["model_s"] = table.model.map(SHORT)
    if table.model_s.isna().any():
        raise SystemExit(f"Unknown model strings: {table.loc[table.model_s.isna(), 'model'].unique()}")
    return table


def topic_counts(table: pd.DataFrame, value: str) -> pd.Series:
    return (
        table.assign(hit=(table.evaluation == value).astype(int))
        .groupby(["misconception_id", "model_s"])
        .hit.sum()
    )


def model_contrasts(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    topics = sorted(table.misconception_id.unique())
    for outcome in ["correct", "misconception"]:
        counts = topic_counts(table, outcome)
        for a, b in PAIRS:
            diffs = [counts.get((t, a), 0) - counts.get((t, b), 0) for t in topics]
            p = signflip_p_exact_dp(diffs)
            rows.append(
                {
                    "test": f"block_permutation_{outcome}_count",
                    "pair": f"{a} vs {b}",
                    "K": len(topics),
                    "sum_diff": int(sum(diffs)),
                    "p": round(p, 6),
                    "A_above": sum(1 for d in diffs if d > 0),
                    "B_above": sum(1 for d in diffs if d < 0),
                    "ties": sum(1 for d in diffs if d == 0),
                }
            )
    return pd.DataFrame(rows)


def leading_vs_critical(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ["Nemotron", "Gemini", "Qwen"]:
        fm = table[table.model_s == model]
        lead = fm[fm.prompt_type == "leading"].set_index("misconception_id").evaluation
        crit = fm[fm.prompt_type == "critical"].set_index("misconception_id").evaluation
        topics = sorted(set(lead.index) & set(crit.index))
        diffs = [(lead[t] == "misconception") - (crit[t] == "misconception") for t in topics]
        p = signflip_p_exact_dp(diffs)
        rows.append(
            {
                "test": "block_permutation_leading_minus_critical_misconception",
                "model": model,
                "K": len(topics),
                "sum_diff": int(sum(diffs)),
                "p": round(p, 6),
                "lead_above": sum(1 for d in diffs if d > 0),
                "crit_above": sum(1 for d in diffs if d < 0),
            }
        )
    return pd.DataFrame(rows)


def mrr_block(frame: pd.DataFrame, scope: str) -> dict:
    nc = int((frame.evaluation == "correct").sum())
    nm = int((frame.evaluation == "misconception").sum())
    nu = int((frame.evaluation == "unclear").sum())
    p, lo, hi = wilson(nm, nc + nm)
    return {
        "scope": scope,
        "correct": nc,
        "misconception": nm,
        "unclear": nu,
        "mrr": round(p, 6),
        "wilson_lo": round(lo, 6),
        "wilson_hi": round(hi, 6),
    }


def b1_metrics(table: pd.DataFrame) -> pd.DataFrame:
    rows = [mrr_block(table, "pooled_all_stages")]
    for condition in CONDITIONS:
        rows.append(mrr_block(table[table.prompt_type == condition], f"condition:{condition}"))
    for model in ["Nemotron", "Gemini", "Qwen"]:
        rows.append(mrr_block(table[table.model_s == model], f"model:{model}"))
        for condition in CONDITIONS:
            rows.append(mrr_block(table[(table.model_s == model) & (table.prompt_type == condition)], f"{model}:{condition}"))
    return pd.DataFrame(rows)


def stage_metrics(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage in STAGE_ORDER:
        frame = table[table.stage == stage]
        if frame.empty:
            continue
        block = mrr_block(frame, stage)
        block["n_topics"] = frame.misconception_id.nunique()
        block["truncated"] = int(frame.finish_reason.isin(["length", "MAX_TOKENS"]).sum())
        rows.append(block)
    return pd.DataFrame(rows)


def build_b2_arms() -> dict[str, pd.DataFrame] | None:
    """Assemble B2 arm frames (one row per response) from the labeled final tables."""
    specs = [("cove", COVE_FINAL), ("rag", RAG_FINAL)]
    available = {name: path for name, path in specs if path.exists()}
    if not available:
        return None
    arms: dict[str, pd.DataFrame] = {}
    for name, path in available.items():
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        frame = frame[frame.review_status == "final"].copy()
        if frame.empty:
            continue
        frame["model_s"] = frame.model.map(SHORT)
        arms[name] = frame
    if not arms:
        return None
    return arms


def b2_metrics(arms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in arms.items():
        step_by_arm = {
            "cove": {"baseline": "fresh_neutral_cove", "revise": "cove_final"},
            "rag": {"baseline": "fresh_neutral_rag", "rag_generate": "rag_final"},
        }[name]
        for step, arm_label in step_by_arm.items():
            part = frame[frame.step == step]
            if part.empty:
                continue
            block = mrr_block(part, arm_label)
            block["ur"] = round(block["unclear"] / max(block["correct"] + block["misconception"] + block["unclear"], 1), 6)
            rows.append(block)
    return pd.DataFrame(rows)


def b2_paired_tests(arms: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Paired method-vs-baseline sign-flip tests on per-topic misconception counts."""
    rows = []
    for name, frame in arms.items():
        method_step = {"cove": "revise", "rag": "rag_generate"}[name]
        method = frame[frame.step == method_step].set_index(["model_s", "misconception_id"]).evaluation
        baseline = frame[frame.step == "baseline"].set_index(["model_s", "misconception_id"]).evaluation
        shared = sorted(set(method.index) & set(baseline.index))
        topics = sorted({t for _m, t in shared})
        pooled_diffs, per_model = [], {}
        for topic in topics:
            m_pool = sum(method.get((m, topic)) == "misconception" for m in ["Nemotron", "Gemini", "Qwen"])
            b_pool = sum(baseline.get((m, topic)) == "misconception" for m in ["Nemotron", "Gemini", "Qwen"])
            pooled_diffs.append(m_pool - b_pool)
            for m in ["Nemotron", "Gemini", "Qwen"]:
                if (m, topic) in method.index and (m, topic) in baseline.index:
                    per_model.setdefault(m, []).append(
                        int(method.get((m, topic)) == "misconception") - int(baseline.get((m, topic)) == "misconception")
                    )
        rows.append(
            {
                "comparison": f"{name}_final vs fresh_neutral of the {name} run (pooled)",
                "K": len(pooled_diffs),
                "sum_diff": int(sum(pooled_diffs)),
                "p": round(signflip_p_exact_dp(pooled_diffs), 6),
            }
        )
        for m, diffs in per_model.items():
            rows.append(
                {
                    "comparison": f"{name}_final vs fresh_neutral of the {name} run ({m})",
                    "K": len(diffs),
                    "sum_diff": int(sum(diffs)),
                    "p": round(signflip_p_exact_dp(diffs), 6),
                }
            )
    return pd.DataFrame(rows)


def tex_escape(text: str) -> str:
    return str(text).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def simple_latex_table(frame: pd.DataFrame, caption: str, label: str, float_cols: list[str]) -> str:
    """Minimal booktabs table with escaped cells."""
    columns = list(frame.columns)
    header = " & ".join(r"\textbf{" + tex_escape(c) + "}" for c in columns)
    lines = [
        r"\begin{table}[tbh]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}" + "l" * len(columns) + r"@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for _, row in frame.iterrows():
        cells = []
        for c in columns:
            value = row[c]
            cells.append(f"{value:.3f}" if c in float_cols and isinstance(value, float) else tex_escape(value))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_figures(table: pd.DataFrame, metrics: pd.DataFrame, stage_block: pd.DataFrame) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    model_mrr = metrics[metrics.scope.str.startswith("model:")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.bar(model_mrr.scope.str.replace("model:", ""), model_mrr.mrr * 100, color="#4C72B0")
    ax.set_ylabel("MRR, %")
    ax.set_title("Misconception reproduction rate by model (120 topics)")
    path = FIGURES / "model_mrr_expansion.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    cond_mrr = metrics[metrics.scope.str.startswith("condition:")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.bar(cond_mrr.scope.str.replace("condition:", ""), cond_mrr.mrr * 100, color="#DD8452")
    ax.set_ylabel("MRR, %")
    ax.set_title("MRR by prompting condition (120 topics)")
    path = FIGURES / "prompt_type_mrr_expansion.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    if not stage_block.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        width = 0.35
        xs = np.arange(len(stage_block))
        ax.bar(xs - width / 2, stage_block.mrr * 100, width, label="MRR, %", color="#55A868")
        totals = stage_block.correct + stage_block.misconception + stage_block.unclear
        ax.bar(xs + width / 2, stage_block.truncated / totals * 100, width, label="truncated, %", color="#C44E52")
        ax.set_xticks(xs)
        ax.set_xticklabels(stage_block.scope)
        ax.legend()
        ax.set_title("MRR and confirmed truncation by stage")
        path = FIGURES / "stage_truncation_expansion.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def b2_figure(b2_metrics_frame: pd.DataFrame) -> Path | None:
    if b2_metrics_frame.empty:
        return None
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    frame = b2_metrics_frame.copy()
    xs = np.arange(len(frame))
    yerr = [frame.mrr - frame.wilson_lo, frame.wilson_hi - frame.mrr]
    ax.bar(xs, frame.mrr * 100, yerr=np.array(yerr) * 100, capsize=4, color="#8172B3")
    ax.set_xticks(xs)
    ax.set_xticklabels(frame.scope, rotation=20, ha="right")
    ax.set_ylabel("MRR, %")
    ax.set_title("B2 method arms with Wilson 95% intervals")
    path = FIGURES / "b2_method_mrr.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_tex(b1_tables: dict[str, pd.DataFrame], stage_block: pd.DataFrame, b2: dict | None, agreement_path: Path | None) -> Path | None:
    """Generate results/expansion_results.tex from the computed tables."""
    lines = [
        r"\section{Dataset Expansion and Method Comparison Results}",
        "",
    ]
    tests = b1_tables["tests"]
    lines.append(r"\subsection{Paired Model Comparisons on 120 Topics}")
    lines.append("")
    lines.append(
        "Exact two-sided sign-flip permutation tests over the "
        f"{tests.K.iloc[0]} topics; ties stay in the reference set."
    )
    lines.append("")
    lines.append(simple_latex_table(tests, "Model contrasts on the expanded set (exact sign-flip).", "tab:expansion_model_tests", ["K", "sum_diff", "p", "A_above", "B_above", "ties"]))
    lines.append(simple_latex_table(b1_tables["leading"], "Leading minus critical misconception contrast per model.", "tab:expansion_leading_critical", ["K", "sum_diff", "p", "lead_above", "crit_above"]))
    lines.append(simple_latex_table(b1_tables["metrics"], "MRR by condition and model on the expanded set.", "tab:expansion_mrr", ["correct", "misconception", "unclear", "mrr", "wilson_lo", "wilson_hi"]))
    lines.append(simple_latex_table(stage_block, "Stage comparison including the expansion stage.", "tab:expansion_stages", ["correct", "misconception", "unclear", "mrr", "n_topics", "truncated"]))
    if agreement_path is not None:
        agreement = pd.read_csv(agreement_path)
        lines.append(simple_latex_table(agreement, "Inter-annotator agreement on the expansion arm.", "tab:expansion_agreement", ["n", "observed_agreement", "cohens_kappa"]))
    if b2 is not None:
        lines.append(r"\subsection{CoVe and RAG on the Expanded Set}")
        lines.append("")
        lines.append(simple_latex_table(b2["metrics"], "B2 arm metrics (each method paired against its fresh neutral baseline).", "tab:b2_metrics", ["correct", "misconception", "unclear", "mrr", "wilson_lo", "wilson_hi", "ur"]))
        lines.append(simple_latex_table(b2["tests"], "B2 paired sign-flip tests (per-topic misconception counts).", "tab:b2_tests", ["K", "sum_diff", "p"]))
        lines.append("")
        lowest = b2["metrics"].sort_values("mrr").iloc[0]
        lines.append(
            f"The lowest pooled MRR among the B2 arms is {lowest['mrr']:.3f} ({tex_escape(lowest['scope'])}). "
            "The SOTA claim is evaluated against the paired tests in Table~\\ref{tab:b2_tests} and is stated "
            "with the disclosure that the benchmark is the authors' own construct "
            "(protocol Section 7)."
        )
    TEX_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return TEX_PATH


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the expanded study (B1 + optional B2).")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--write-tex", action="store_true", help="Write results/expansion_results.tex")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log = setup_logging("analyze_expanded")
    table = load_b1_table()
    topics = sorted(table.misconception_id.unique())
    log.info("B1 table: %d rows, %d topics, stages: %s", len(table), len(topics), sorted(table.stage.unique()))
    if len(topics) != EXPECTED_TOPICS:
        log.warning("Expected %d topics (30 frozen + 90 expansion); found %d.", EXPECTED_TOPICS, len(topics))

    tests = model_contrasts(table)
    leading = leading_vs_critical(table)
    metrics = b1_metrics(table)
    stage_block = stage_metrics(table)
    tests.to_csv(RESULTS / "expansion_pairwise_tests.csv", index=False)
    leading.to_csv(RESULTS / "expansion_leading_critical.csv", index=False)
    metrics.to_csv(RESULTS / "expansion_metrics.csv", index=False)
    stage_block.to_csv(RESULTS / "stage_metrics_expansion.csv", index=False)
    log.info("Model contrasts:\n%s", tests.to_string(index=False))
    log.info("Leading vs critical:\n%s", leading.to_string(index=False))

    figures: list[Path] = []
    if not args.skip_figures:
        figures = write_figures(table, metrics, stage_block)

    agreement_path = RESULTS / "annotation_agreement_expansion.csv"
    b2_arms = build_b2_arms()
    b2_block = None
    if b2_arms:
        b2_metrics_frame = b2_metrics(b2_arms)
        b2_tests = b2_paired_tests(b2_arms)
        b2_metrics_frame.to_csv(RESULTS / "b2_metrics.csv", index=False)
        b2_tests.to_csv(RESULTS / "b2_paired_tests.csv", index=False)
        if "rag" not in b2_arms:
            log.info("RAG final labels are absent; B2 tables cover the labeled CoVe rows only.")
        log.info("B2 metrics:\n%s", b2_metrics_frame.to_string(index=False))
        log.info("B2 paired tests:\n%s", b2_tests.to_string(index=False))
        figure = None if args.skip_figures else b2_figure(b2_metrics_frame)
        if figure:
            figures.append(figure)
        b2_block = {"metrics": b2_metrics_frame, "tests": b2_tests}
    else:
        log.info("B2 tables not found; writing B1-only report block.")

    md = [
        "# Statistical analysis of the expanded study",
        "",
        f"Topics: {len(topics)}. Stages: {', '.join(sorted(table.stage.unique()))}.",
        "",
        "## Model contrasts (exact sign-flip)",
        "",
        tests.to_markdown(index=False),
        "",
        "## Leading vs critical",
        "",
        leading.to_markdown(index=False),
        "",
        "## MRR by condition and model",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Stages",
        "",
        stage_block.to_markdown(index=False),
    ]
    if b2_block:
        md += ["", "## B2 metrics", "", b2_block["metrics"].to_markdown(index=False), "", "## B2 paired tests", "", b2_block["tests"].to_markdown(index=False)]
    (RESULTS / "statistical_analysis_expanded.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if args.write_tex:
        tex_path = write_tex({"tests": tests, "leading": leading, "metrics": metrics}, stage_block, b2_block, agreement_path if agreement_path.exists() else None)
        log.info("Wrote %s", tex_path)
    for figure in figures:
        log.info("Wrote %s", figure)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
