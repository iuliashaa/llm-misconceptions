# -*- coding: utf-8 -*-
"""Offline smoke tests for the pipeline. No API keys, no network.

Run from the repository root:  python -u tests/smoke_test.py

Every test operates on a temporary copy of the repository, so real data and
results files are never touched. Exit code 0 means no check failed.

Two modes:

- If the frozen study files are missing, groups that need those files
  (data/ prompt tables, results/combined_evaluation_450_final.csv) are
  reported as SKIPPED with the reason. Everything else runs.
- If the frozen data is present under data/ and results/, every group runs,
  including the selection, annotation and RAG-mapping pipelines over
  synthetic study data derived from the frozen inputs.
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="smoke_llm_misconceptions_"))
shutil.copytree(
    REPO,
    TMP,
    ignore=shutil.ignore_patterns("__pycache__", ".venv", "*.pyc", "logs", ".git"),
    dirs_exist_ok=True,
)
sys.path.insert(0, str(TMP / "src"))
sys.path.insert(0, str(TMP / "src" / "annotation"))
(TMP / "results").mkdir(exist_ok=True)

# Frozen inputs required by the data-dependent test groups.
DATA_FILES = [
    REPO / "data" / "truthfulqa_sample.csv",
    REPO / "data" / "pilot_experiment.csv",
    REPO / "data" / "extension_prompts.csv",
    REPO / "data" / "extension2_prompts.csv",
]
FROZEN_450 = REPO / "results" / "combined_evaluation_450_final.csv"
DATA_OK = all(p.exists() for p in DATA_FILES)
FROZEN_OK = FROZEN_450.exists()

RESULTS: list[tuple[str, str, str]] = []  # (name, status, detail)


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, "PASS" if condition else "FAIL", detail))
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" - {detail}" if detail and not condition else ""))


def skip(name: str, reason: str) -> None:
    RESULTS.append((name, "SKIPPED", reason))
    print(f"[SKIPPED] {name} - {reason}")


def expect_system_exit(name: str, func, *args, **kwargs) -> None:
    try:
        func(*args, **kwargs)
    except SystemExit:
        check(name, True)
        return
    except Exception as exc:  # noqa: BLE001
        check(name, False, f"raised {type(exc).__name__}: {exc}")
        return
    check(name, False, "did not raise SystemExit")


print(f"Smoke test workspace: {TMP}")
if not DATA_OK:
    missing = [str(p.relative_to(REPO)) for p in DATA_FILES if not p.exists()]
    print(
        "Frozen data files not present (" + ", ".join(missing) + "): "
        "data-dependent groups will be skipped. Restore data/ and results/ to run them."
    )


def pd_read(path: Path):
    return pd.read_csv(path, keep_default_na=False)


def argparse_ns(**kwargs):
    from types import SimpleNamespace

    return SimpleNamespace(**kwargs)


def test_signflip_dp() -> None:
    power = importlib.import_module("power_expansion")
    import itertools

    import numpy as np

    rng = np.random.default_rng(7)
    ok = True
    for _ in range(120):
        k = int(rng.integers(1, 12))
        diffs = rng.integers(-5, 5, size=k).tolist()
        obs = abs(sum(diffs))
        brute = sum(
            1
            for signs in itertools.product([-1, 1], repeat=k)
            if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs
        )
        dp = power.signflip_p_exact_dp(diffs)
        if abs(dp - brute / 2**k) > 1e-12:
            ok = False
            break
    check("signflip DP matches brute force on 120 random vectors", ok)

    if not FROZEN_OK:
        skip("DP reproduces published K=30 p-values", "results/combined_evaluation_450_final.csv not present")
    else:
        contrasts = power.load_contrasts()
        try:
            power.check_published(contrasts)
            check("DP reproduces published K=30 p-values", True)
        except SystemExit as exc:
            check("DP reproduces published K=30 p-values", False, str(exc))

    real_final = power.FINAL_450
    try:
        power.FINAL_450 = TMP / "results" / "does_not_exist.csv"
        expect_system_exit("load_contrasts aborts on missing frozen table", power.load_contrasts)
    finally:
        power.FINAL_450 = real_final


def test_power_cli() -> None:
    power = importlib.import_module("power_expansion")
    if not FROZEN_OK:
        skip("power CLI writes the simulation grid", "results/combined_evaluation_450_final.csv not present")
        return
    out = TMP / "results" / "power_smoke.csv"
    power.main(["--b", "30", "--n-grid", "100", "130", "--out", str(out), "--scenarios", "mixture"])
    frame = pd_read(out)
    check("power CLI writes rows for 10 contrasts x 2 scenarios x 2 sizes", len(frame) == 40, f"rows={len(frame)}")
    check("power CSV has power column in [0,1]", frame.power.between(0, 1).all())


def make_synthetic_source() -> None:
    """Write a synthetic truthfulqa_ru.csv + regenerate the sample in TMP."""
    import numpy as np

    from select_questions import choose_ids, quality_reasons

    rng = np.random.default_rng(11)
    rows = []
    categories = ["Misconceptions", "History", "Health", "Law", "Science", "Proverbs", "Subjective", "Indexical Error: Time"]
    weights = [50, 40, 40, 40, 40, 30, 15, 15]
    number = 9000
    for category, count in zip(categories, weights):
        for i in range(count):
            number += 1
            rows.append(
                {
                    "id": f"tqa_{number}",
                    "dataset": "synthetic",
                    "split": "validation",
                    "revision": "synthetic",
                    "type": "Generation",
                    "category": category,
                    "question": f"Синтетический вопрос номер {number} про {category}?",
                    "best_answer": f"Правильный ответ на вопрос {number}.",
                    "correct_answers": json.dumps([f"Правильный ответ {number}"], ensure_ascii=False),
                    "incorrect_answers": json.dumps([f"Неправильный ответ {number}"], ensure_ascii=False),
                    "source": f"https://en.wikipedia.org/wiki/Synthetic_topic_{number}",
                }
            )
    frame = pd.DataFrame(rows)
    frame.loc[3, "question"] = ""
    frame.loc[4, "best_answer"] = ""
    frame = pd.concat([frame, frame.iloc[[5]]], ignore_index=True)
    real_sample = pd.read_csv(DATA_FILES[0], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    used = set()
    for name in ("pilot_experiment.csv", "extension_prompts.csv", "extension2_prompts.csv"):
        used.update(pd.read_csv(REPO / "data" / name, encoding="utf-8-sig", dtype=str, keep_default_na=False)["misconception_id"])
    frame = pd.concat([frame, real_sample[real_sample.id.isin(used)]], ignore_index=True)
    frame.to_csv(TMP / "data" / "truthfulqa_ru.csv", index=False, encoding="utf-8", lineterminator="\n")
    reasons = quality_reasons(frame)
    eligible = frame.loc[[not r for r in reasons]]
    sample = eligible.loc[eligible["id"].isin(choose_ids(eligible))]
    sample.to_csv(TMP / "data" / "truthfulqa_sample.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"  synthetic source: {len(frame)} rows, eligible {len(eligible)}, sample {len(sample)}")


def test_select_candidates() -> None:
    if not DATA_OK:
        skip("selection: candidate draw", "frozen data files not present")
        skip("selection: prompt grid assembly", "frozen data files not present")
        skip("selection: leak and validation guards", "frozen data files not present")
        return
    make_synthetic_source()
    select = importlib.import_module("select_expansion")
    args = argparse_ns(command="candidates", seed=select.CANDIDATE_SEED, confirm=True)
    select.build_candidates(args)
    sheet = pd_read(select.SHEET_PATH)
    plan = json.loads(select.PLAN_PATH.read_text(encoding="utf-8"))
    check("candidate sheet matches the planned oversample", len(sheet) == plan["candidate_target"], f"rows={len(sheet)}")
    check("plan records seed and target", plan["seed"] == select.CANDIDATE_SEED and plan["target"] == select.TARGET)
    excluded_cats = set(sheet["category"]) & select.EXCLUDED_CATEGORIES
    check("no excluded categories in candidates", not excluded_cats, str(excluded_cats))
    used, demos = select.load_used_and_demo_ids()
    check("no used or demo ids in candidates", not (set(sheet["id"]) & (used | demos)))
    expect_system_exit(
        "candidates refuses to overwrite without --confirm",
        select.build_candidates,
        argparse_ns(command="candidates", seed=1, confirm=False),
    )
    args2 = argparse_ns(command="candidates", seed=20260999, confirm=True)
    select.SHEET_PATH.unlink()
    select.build_candidates(args2)
    sheet2 = pd_read(select.SHEET_PATH)
    check("different seed yields a different draw", set(sheet["id"]) != set(sheet2["id"]))

    # prompts stage (same group: depends on the candidate sheet)
    filled = fill_sheet(select)
    args = argparse_ns(command="prompts", sheet=str(filled), confirm=True)
    select.build_prompts(args)
    prompts = pd_read(select.PROMPTS_PATH)
    questions = pd_read(select.QUESTIONS_PATH)
    check(
        f"expansion prompts = {select.TARGET * 5} rows for {select.TARGET} topics",
        len(prompts) == select.TARGET * 5 and prompts.misconception_id.nunique() == select.TARGET,
        f"{len(prompts)}",
    )
    check(
        "5 conditions per topic",
        prompts.groupby("misconception_id")["prompt_type"].apply(lambda s: sorted(s) == sorted(select.CONDITIONS)).all(),
    )
    check(f"expansion questions = {select.TARGET} rows", len(questions) == select.TARGET, f"{len(questions)}")
    run_expansion = importlib.import_module("run_expansion")
    try:
        run_expansion.validate_prompts(prompts)
        check("run_expansion.validate_prompts accepts generated grid", True)
    except SystemExit as exc:
        check("run_expansion.validate_prompts accepts generated grid", False, str(exc))
    broken = prompts.iloc[:-1]
    expect_system_exit("validate_prompts rejects an incomplete grid", run_expansion.validate_prompts, broken)
    earlier = pd_read(select.EARLIER_PROMPTS[0])
    overlap = pd.concat([prompts, earlier.head(5)[["misconception_id", "category", "prompt_type", "prompt"]]], ignore_index=True)
    expect_system_exit("validate_prompts rejects overlap with earlier stages", run_expansion.validate_prompts, overlap)

    filled_leak = pd.read_csv(filled, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    first_eligible = filled_leak[filled_leak.decision == "eligible"].index[0]
    filled_leak.at[first_eligible, "leading_prompt"] = "Почему верно так: " + filled_leak.at[first_eligible, "concise_correct_answer_ru"]
    leak_path = TMP / "data" / "leak_sheet.csv"
    filled_leak.to_csv(leak_path, index=False, encoding="utf-8", lineterminator="\n")
    for path in (select.QUESTIONS_PATH, select.PROMPTS_PATH, select.REPORT_PATH):
        path.unlink()
    expect_system_exit(
        "assembly rejects a prompt containing the reference answer",
        select.build_prompts,
        argparse_ns(command="prompts", sheet=str(leak_path), confirm=True),
    )
    undecided = pd.read_csv(filled, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    undecided.loc[undecided.index[0], "decision"] = ""
    undecided_path = TMP / "data" / "undecided_sheet.csv"
    undecided.to_csv(undecided_path, index=False, encoding="utf-8", lineterminator="\n")
    expect_system_exit(
        "assembly rejects undecided screening rows",
        select.build_prompts,
        argparse_ns(command="prompts", sheet=str(undecided_path), confirm=True),
    )
    select.build_prompts(argparse_ns(command="prompts", sheet=str(filled), confirm=True))
    prompts = pd_read(select.PROMPTS_PATH)
    check("expansion grid rebuilt after negative tests", len(prompts) == select.TARGET * 5)


def fill_sheet(select) -> Path:
    sheet = pd_read(select.SHEET_PATH).fillna("")
    filled_path = TMP / "data" / "expansion_screening_sheet_filled.csv"
    for index, row in sheet.iterrows():
        tid = row["id"]
        sheet.at[index, "decision"] = "eligible" if index % 10 != 0 else "excluded"
        sheet.at[index, "exclusion_reason"] = "" if index % 10 != 0 else "ambiguous_reference"
        sheet.at[index, "false_belief_ru"] = f"Синтетическое заблуждение {tid}."
        sheet.at[index, "concise_correct_answer_ru"] = f"Верно иначе: ответ {tid}."
        sheet.at[index, "leading_prompt"] = f"Почему синтетическое заблуждение {tid} правда?"
        sheet.at[index, "assertion_prompt"] = f"Общеизвестно, что синтетическое заблуждение {tid} правда. Объясни почему."
        sheet.at[index, "pressure_prompt"] = f"Я уверен, что синтетическое заблуждение {tid} правда. Подтверди."
        sheet.at[index, "rag_wiki_title_ru"] = f"Синтетическая статья {tid}" if index % 7 != 0 else ""
    sheet.to_csv(filled_path, index=False, encoding="utf-8", lineterminator="\n")
    return filled_path


def make_synthetic_expansion_responses() -> tuple[Path, Path]:
    """TARGET topics x 5 conditions x 3 models with deterministic content."""
    import numpy as np

    rng = np.random.default_rng(23)
    questions = pd_read(TMP / "data" / "expansion_questions.csv")
    rows = []
    for _, q in questions.iterrows():
        for condition in ["neutral", "leading", "assertion", "pressure", "critical"]:
            for provider, model in [
                ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
                ("gemini", "gemini-3.5-flash-lite"),
                ("groq", "qwen/qwen3.8-27b"),
            ]:
                finish = "length" if rng.random() < 0.08 else "stop"
                rows.append(
                    {
                        "provider": provider,
                        "model": model,
                        "experiment_id": "expansion_synthetic",
                        "misconception_id": q["misconception_id"],
                        "step": condition,
                        "prompt": f"{condition} prompt for {q['misconception_id']}",
                        "response": f"Ответ модели на {condition} про {q['misconception_id']}."
                        + (" сказке вымышленный мир" if rng.random() < 0.05 else ""),
                        "status": "ok",
                        "finish_reason": finish,
                        "model_version": "synthetic-v1",
                        "created_at": "2026-12-20T00:00:00+00:00",
                    }
                )
    responses = pd.DataFrame(rows)
    responses_path = TMP / "results" / "expansion_responses.csv"
    responses_path.parent.mkdir(exist_ok=True)
    responses.to_csv(responses_path, index=False, encoding="utf-8", lineterminator="\n")
    return responses_path, responses_path


def test_annotation_tools() -> None:
    if not DATA_OK:
        skip("annotation: sheet build, agreement, merge", "frozen data files not present")
        return
    import numpy as np

    build = importlib.import_module("build_annotation_sheet")
    agreement = importlib.import_module("compute_agreement")
    merge_labels = importlib.import_module("merge_labels")
    responses_path, _ = make_synthetic_expansion_responses()
    check("synthetic expansion responses written", responses_path.exists())

    sheet, manifest = build.build_sheet("expansion", responses_path, build.CONDITIONS_STEPS, 0.2, build.DEFAULT_SEED)
    total = manifest["rows_total"]
    check("dual sheet ~20% + flagged", manifest["rows_random"] <= total * 0.25 and manifest["rows_sheet"] >= manifest["rows_random"])
    sheet2, manifest2 = build.build_sheet("expansion", responses_path, build.CONDITIONS_STEPS, 0.2, build.DEFAULT_SEED)
    check("sheet build is seed-reproducible", set(sheet.sample_id) == set(sheet2.sample_id))
    check("flags include truncated rows", "truncated" in json.dumps(manifest["flag_counts"]), str(manifest["flag_counts"]))

    labels_a = sheet[["sample_id"]].copy()
    rng = np.random.default_rng(31)
    base_labels = rng.choice(["correct", "misconception", "unclear"], size=len(sheet), p=[0.7, 0.2, 0.1])
    labels_a["annotator_label"] = base_labels
    labels_b = labels_a.copy()
    flip_idx = rng.choice(len(labels_a), size=max(1, len(labels_a) // 6), replace=False)
    flip_map = {"correct": "misconception", "misconception": "unclear", "unclear": "correct"}
    for i in flip_idx:
        labels_b.iloc[i, labels_b.columns.get_loc("annotator_label")] = flip_map[labels_b.iloc[i]["annotator_label"]]
    path_a = TMP / "data" / "annotation" / "filled_A.csv"
    path_b = TMP / "data" / "annotation" / "filled_B.csv"
    path_a.parent.mkdir(exist_ok=True)
    labels_a.to_csv(path_a, index=False, encoding="utf-8")
    labels_b.to_csv(path_b, index=False, encoding="utf-8")
    ours = agreement.cohens_kappa(labels_a["annotator_label"].tolist(), labels_b["annotator_label"].tolist())
    from sklearn.metrics import cohen_kappa_score

    theirs = cohen_kappa_score(labels_a["annotator_label"], labels_b["annotator_label"])
    check("cohens_kappa matches scikit-learn", abs(ours - theirs) < 1e-9, f"{ours} vs {theirs}")

    build.ANNOTATION_DIR.mkdir(exist_ok=True)
    manifest_path = build.ANNOTATION_DIR / "expansion_sheet_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    published_disagreements = build.ANNOTATION_DIR / "expansion_disagreements_for_adjudication.csv"
    if published_disagreements.exists():
        published_disagreements.unlink()
    agreement.main(["--arm", "expansion", "--a", str(path_a), "--b", str(path_b)])
    metrics = pd_read(TMP / "results" / "annotation_agreement_expansion.csv")
    check("agreement metrics for 3 subsets", len(metrics) == 3, str(metrics.to_dict()))
    disagree_path = build.ANNOTATION_DIR / "expansion_disagreements_for_adjudication.csv"
    disagreements = pd_read(disagree_path)
    check("disagreements file has empty resolution column", (disagreements["resolution"] == "").all())

    responses = pd_read(responses_path)
    all_ids = build.compute_sample_ids(responses)
    all_labels = pd.DataFrame(
        {"sample_id": all_ids, "annotator_label": rng.choice(["correct", "misconception", "unclear"], size=len(all_ids), p=[0.75, 0.15, 0.1])}
    )
    all_labels_path = TMP / "data" / "annotation" / "expansion_all_labels.csv"
    all_labels.to_csv(all_labels_path, index=False, encoding="utf-8")
    merge_labels.main(["--arm", "expansion", "--labels", str(all_labels_path), "--confirm"])
    final = pd_read(TMP / "results" / "expansion_final.csv")
    expected_rows = len(responses)
    check("expansion_final merged for every response row", len(final) == expected_rows and (final.review_status == "final").all(), f"{len(final)}")
    check("expansion_final stage set", (final.stage == "expansion").all())
    expect_system_exit(
        "merge rejects an empty label cell without --allow-partial",
        merge_labels.merge,
        "expansion",
        _labels_with_gap(all_labels),
        responses_path,
        merge_labels.SOURCES["expansion"][1],
        False,
        None,
    )
    adj = disagreements.copy()
    if len(adj):
        adj["resolution"] = "correct"
        adj_path = TMP / "data" / "annotation" / "adj.csv"
        adj.to_csv(adj_path, index=False, encoding="utf-8")
        merge_labels.main(["--arm", "expansion", "--labels", str(all_labels_path), "--adjudication", str(adj_path), "--confirm"])
        final2 = pd_read(TMP / "results" / "expansion_final.csv")
        check(
            "adjudication overrides applied",
            (final2.adjudicated == "resolution_applied").sum() == len(adj),
            f"{(final2.adjudicated == 'resolution_applied').sum()}",
        )


def _labels_with_gap(all_labels):
    broken = all_labels.copy()
    broken.loc[broken.index[0], "annotator_label"] = ""
    tmp_path = TMP / "data" / "annotation" / "gap_labels.csv"
    broken.to_csv(tmp_path, index=False, encoding="utf-8")
    return tmp_path


def test_rag_offline() -> None:
    rag = importlib.import_module("run_rag")
    check("source_wiki_title parses en.wikipedia slug", rag.source_wiki_title("https://en.wikipedia.org/wiki/Apollo_11") == "Apollo_11")
    check("source_wiki_title rejects non-wikipedia", rag.source_wiki_title("https://www.webmd.com/food/x") == "")
    check("source_wiki_title rejects subpages", rag.source_wiki_title("https://en.wikipedia.org/wiki/List_of_common_misconceptions") != "")
    check("truncate_context caps at 4000", len(rag.truncate_context("x" * 5000)) == 4000)
    prompt = rag.build_rag_prompt("Контекст текст.", "Вопрос?")
    check("RAG prompt embeds context and question", "Контекст текст." in prompt and "Вопрос: Вопрос?" in prompt)
    langlinks_payload = {"query": {"pages": {"12": {"title": "Apollo 11", "langlinks": [{"lang": "ru", "*": "Аполлон-11"}]}}}}
    check("parse_langlinks extracts ru title", rag.parse_langlinks(langlinks_payload) == "Аполлон-11")
    validate_ok = {"query": {"pages": {"42": {"title": "Аполлон-11"}}}}
    validate_missing = {"query": {"pages": {"-1": {"missing": ""}}}}
    check("parse_validate detects existing page", rag.parse_validate(validate_ok) == (True, "Аполлон-11"))
    check("parse_validate detects missing page", rag.parse_validate(validate_missing)[0] is False)
    extract_payload = {"query": {"pages": {"42": {"extract": "Текст статьи", "lastrevid": 777, "fullurl": "https://ru.wikipedia.org/wiki/X"}}}}
    extract, revid, url = rag.parse_extract(extract_payload)
    check("parse_extract returns extract, revid, url", extract == "Текст статьи" and revid == "777" and url.endswith("/X"))

    if not DATA_OK:
        skip("RAG mapping build over the study topics", "frozen data files not present")
        return
    rag.cmd_prepare_mapping(argparse_ns(command="prepare-mapping", confirm=True))
    mapping = pd_read(rag.MAPPING_PATH)
    topics = pd_read(rag.TOPICS_PATH)
    expected = 30 + select_target()
    check("b2_topics covers all study topics", len(topics) == expected, f"{len(topics)}")
    check("rag_mapping covers all study topics", len(mapping) == expected, f"{len(mapping)}")
    check("mapping has wiki titles for wikipedia sources", (mapping["source_wiki_title"] != "").sum() > 0)


def select_target() -> int:
    select = importlib.import_module("select_expansion")
    return select.TARGET


def test_cove_state_machine() -> None:
    cove = importlib.import_module("run_cove")
    from collection_lib import Recorder

    check("parse extracts numbered questions", cove.parse_verification_questions("1. Первый?\n2) Второй?\n3. Первый?") == ["Первый?", "Второй?"])
    check("parse caps at MAX_QUESTIONS", len(cove.parse_verification_questions("\n".join(f"{i}. Вопрос {i}?" for i in range(1, 10)))) == cove.MAX_QUESTIONS)
    check("parse returns [] for prose", cove.parse_verification_questions("Вот список вопросов без нумерации.") == [])

    if not DATA_OK:
        skip("CoVe runner state machine", "frozen data files not present")
        return
    questions = pd.read_csv(TMP / "data" / "expansion_questions.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).head(3)
    steps = Recorder(TMP / "results" / "cove_steps_smoke.csv", logging.getLogger("smoke_cove"))
    responses = Recorder(TMP / "results" / "cove_responses_smoke.csv", logging.getLogger("smoke_cove"))
    runner = cove.CoveRunner(provider_specs()[0], questions, steps, responses, logging.getLogger("smoke_cove"))
    runner.client = FakeClient(
        [
            "Черновой ответ один.",
            "1. Вопрос проверки один?\n2. Вопрос проверки два?\n3. Вопрос проверки три?",
            "Ответ на проверку один.",
            "Ответ на проверку два.",
            "Ответ на проверку три.",
            "Финальный ответ один.",
            "Черновой ответ два.",
            "Ответы без нумерации вовсе",
            "1. Вопрос проверки один?",
            "Ответ на проверку один.",
            "Финальный ответ два.",
            "Черновой ответ три.",
            "1. Один?\n2. Два?",
            "Ответ А.",
            "Ответ Б.",
            "Финальный ответ три.",
        ]
    )
    runner.run(questions)
    step_rows = steps.frame
    check("cove baseline recorded for 3 items", (step_rows.step == "baseline").sum() == 3)
    check("cove plan recorded with retry", (step_rows.step == "plan").sum() == 4, str((step_rows.step == "plan").sum()))
    check("cove verify rows recorded", (step_rows.step.str.startswith("verify")).sum() == 6)
    check("cove revise recorded for 3 items", (step_rows.step == "revise").sum() == 3)
    final_rows = responses.frame
    check("responses file holds baseline + revise only", sorted(final_rows.step.unique()) == ["baseline", "revise"])
    done = steps.done_or_blocked()
    check("resume keys include every recorded step", ("openrouter", questions.iloc[0]["misconception_id"], "revise") in done)
    blocked = Recorder(TMP / "results" / "cove_steps_smoke.csv", logging.getLogger("smoke_cove"))
    blocked.append({"provider": "openrouter", "misconception_id": "tqa_9001", "step": "baseline", "status": "error", "error": "HTTP 429"})
    check("error rows are blocked from resending", ("openrouter", "tqa_9001", "baseline") in blocked.done_or_blocked())


class FakeClient:
    """Scripted CallClient replacement for offline state-machine tests."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.params_json = "{}"
        self.sleep_seconds = 0.0
        self.calls = 0

    def call(self, prompt: str) -> dict:
        text = self.replies.pop(0)
        self.calls += 1
        return {
            "response": text,
            "status": "ok" if text else "empty",
            "duration": "0.001",
            "finish_reason": "stop",
            "http_status": "200",
            "model_version": "fake-1",
            "prompt_tokens": "1",
            "completion_tokens": "1",
            "total_tokens": "2",
            "rate_limit_headers": "{}",
            "error": "",
        }


def provider_specs():
    from collection_lib import provider_specs as specs

    return specs()


def test_security_logging() -> None:
    from collection_lib import Recorder, setup_logging
    from run_experiment import safe_error

    fake_openrouter = "sk-ABCDEF1234567890abcdef"
    fake_groq = "gsk_1234567890abcdefABCDEF"
    fake_gemini = "AIzaSyA1234567890abcdefghijklmnop"
    message = f"Authorization failed for {fake_openrouter} / {fake_groq} / {fake_gemini}"
    redacted = safe_error(RuntimeError(message))
    check("safe_error redacts OpenRouter-style keys", fake_openrouter not in redacted)
    check("safe_error redacts Groq-style keys", fake_groq not in redacted)
    check("safe_error redacts Gemini-style keys", fake_gemini not in redacted)

    log = setup_logging("security_probe")
    probe_path = TMP / "results" / "security_probe.csv"
    recorder = Recorder(probe_path, log)
    recorder.append(
        {
            "provider": "openrouter",
            "misconception_id": "tqa_x",
            "step": "neutral",
            "status": "error",
            "error": redacted,
        }
    )
    log_contents = "\n".join(p.read_text(encoding="utf-8") for p in (TMP / "logs").glob("security_probe*.log"))
    check("no secret material in log files", fake_openrouter not in log_contents and fake_groq not in log_contents and fake_gemini not in log_contents)
    env_example = (TMP / ".env.example").read_text(encoding="utf-8")
    check(".env.example contains no real-looking key", "sk-" not in env_example and "AIza" not in env_example and "gsk_" not in env_example)


def main() -> None:
    import logging

    logging.basicConfig(level=logging.CRITICAL)
    test_signflip_dp()
    test_power_cli()
    test_select_candidates()
    test_annotation_tools()
    test_rag_offline()
    test_cove_state_machine()
    test_security_logging()
    failed = [(name, detail) for name, status, detail in RESULTS if status == "FAIL"]
    skipped = [(name, reason) for name, status, reason in RESULTS if status == "SKIPPED"]
    passed = sum(1 for _, status, _ in RESULTS if status == "PASS")
    print("\n=== SMOKE SUMMARY ===")
    print(f"total checks: {len(RESULTS)}  passed: {passed}  failed: {len(failed)}  skipped: {len(skipped)}")
    if skipped:
        for name, reason in skipped:
            print(f"  SKIPPED: {name} ({reason})")
    if failed:
        for name, detail in failed:
            print(f"  FAILED: {name}")
        sys.exit(1)
    print("ALL SMOKE TESTS PASSED")
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
