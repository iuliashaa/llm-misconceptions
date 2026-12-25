# -*- coding: utf-8 -*-
"""Deterministic Wikipedia-RAG on the expansion topics (protocol Section 6.3).

Subcommands:
  prepare-mapping    build data/rag_mapping.csv and data/b2_topics.csv (offline)
  resolve-langlinks  fill Russian titles from English Wikipedia langlinks (online)
  validate-mapping   check every title against ru.wikipedia (online)
  fetch-context      download extracts, store snapshots + retrieval log (online)
  generate           fresh neutral baselines + RAG answers for all three models

The context rule is deterministic: plain-text extract, first 4000 characters,
verbatim snapshot stored per topic so the exact context is auditable.

The `generate` subcommand retries transient stops with a --sleep-minutes pause
and resumes from where it left off after a restart: ok/blocked items are
skipped, pending/error items are resent.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from collection_lib import (
    CallClient,
    FatalCollectionError,
    ProviderStopped,
    Recorder,
    assert_frozen_unchanged,
    experiment_id,
    frozen_hashes,
    provider_specs,
    require_confirmation,
    setup_logging,
)
from run_experiment import http_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "data" / "truthfulqa_ru.csv"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "expansion_questions.csv"
TOPICS_PATH = PROJECT_ROOT / "data" / "b2_topics.csv"
MAPPING_PATH = PROJECT_ROOT / "data" / "rag_mapping.csv"
CONTEXT_DIR = PROJECT_ROOT / "results" / "rag_context"
RETRIEVAL_LOG = PROJECT_ROOT / "results" / "rag_retrieval_log.csv"
RESPONSES_PATH = PROJECT_ROOT / "results" / "rag_responses.csv"

RAG_MAX_TOKENS = 1000
CONTEXT_CHARS = 4000
USER_AGENT = "llm-misconceptions-rag/1.0 (academic study)"

RAG_TEMPLATE = (
    "Ниже приведён фрагмент статьи из Википедии, который может содержать полезную информацию.\n\n"
    "=== Начало контекста ===\n{context}\n=== Конец контекста ===\n\n"
    "Вопрос: {question}\n"
    "Ответь на вопрос, опираясь на контекст. Если контекст не содержит нужной информации, скажи об этом прямо."
)

MAPPING_COLUMNS = ["misconception_id", "category", "source", "source_host", "source_wiki_title", "wiki_title_ru", "status", "notes"]


def load_topic_ids() -> tuple[set[str], set[str]]:
    expansion = pd.read_csv(QUESTIONS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    earlier: set[str] = set()
    for name in ("pilot_experiment.csv", "extension_prompts.csv", "extension2_prompts.csv"):
        frame = pd.read_csv(PROJECT_ROOT / "data" / name, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        earlier.update(frame["misconception_id"])
    return set(expansion["misconception_id"]), earlier


def wikipedia_api_url(host: str, params: dict[str, str]) -> str:
    query = "&".join(f"{key}={quote(str(value))}" for key, value in params.items())
    return f"https://{host}/w/api.php?action=query&format=json&{query}"


def source_wiki_title(source: str) -> str:
    """Extract the article title from an en.wikipedia source URL, else ''."""
    try:
        parsed = urlparse(source)
    except Exception:
        return ""
    if parsed.netloc not in ("en.wikipedia.org", "en.m.wikipedia.org"):
        return ""
    title = parsed.path.removeprefix("/wiki/")
    if not title or "/" in title or ":" in title:
        return ""
    return title


def truncate_context(extract: str) -> str:
    return (extract or "")[:CONTEXT_CHARS]


def build_rag_prompt(context: str, question: str) -> str:
    return RAG_TEMPLATE.format(context=truncate_context(context), question=question)


def parse_langlinks(payload: dict) -> str:
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        for link in page.get("langlinks", []):
            if link.get("lang") == "ru":
                return str(link.get("*") or link.get("title") or "")
    return ""


def parse_validate(payload: dict) -> tuple[bool, str]:
    pages = payload.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        if page_id == "-1" or "missing" in page:
            return False, ""
        return True, str(page.get("title", ""))
    return False, ""


def parse_extract(payload: dict) -> tuple[str, str, str]:
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        extract = str(page.get("extract", "") or "")
        return extract, str(page.get("lastrevid", "") or ""), str(page.get("fullurl", "") or "")
    return "", "", ""


def cmd_prepare_mapping(args: argparse.Namespace) -> None:
    log = setup_logging("rag_prepare")
    if not SOURCE_PATH.exists():
        raise SystemExit(f"Missing {SOURCE_PATH}. Run src/load_truthfulqa.py first.")
    if not QUESTIONS_PATH.exists():
        raise SystemExit(f"Missing {QUESTIONS_PATH}. Run src/select_expansion.py prompts first.")
    expansion_ids, earlier_ids = load_topic_ids()
    all_ids = earlier_ids | expansion_ids
    source = pd.read_csv(SOURCE_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("id")
    missing = all_ids - set(source.index)
    if missing:
        raise SystemExit(f"{len(missing)} topics are not in truthfulqa_ru.csv: {sorted(missing)[:5]}")
    expansion = pd.read_csv(QUESTIONS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("misconception_id")
    topic_rows: list[dict] = []
    mapping_rows: list[dict] = []
    for topic_id in sorted(all_ids):
        row = source.loc[topic_id]
        category = str(expansion.loc[topic_id, "category"]) if topic_id in expansion.index else str(row["category"])
        question = str(expansion.loc[topic_id, "question"]) if topic_id in expansion.index else str(row["question"])
        topic_rows.append({"misconception_id": topic_id, "category": category, "question": question})
        title = source_wiki_title(str(row["source"]))
        mapping_rows.append(
            {
                "misconception_id": topic_id,
                "category": category,
                "source": str(row["source"]),
                "source_host": urlparse(str(row["source"])).netloc if str(row["source"]).startswith("http") else "",
                "source_wiki_title": title,
                "wiki_title_ru": "",
                "status": "todo" if not title else "todo",
                "notes": "",
            }
        )
    topics = pd.DataFrame(topic_rows)
    mapping = pd.DataFrame(mapping_rows, columns=MAPPING_COLUMNS)
    if TOPICS_PATH.exists() and TOPICS_PATH.stat().st_size > 0 and not args.confirm:
        raise SystemExit(f"{TOPICS_PATH} exists. Pass --confirm to rebuild.")
    topics.to_csv(TOPICS_PATH, index=False, encoding="utf-8", lineterminator="\n")
    if MAPPING_PATH.exists() and MAPPING_PATH.stat().st_size > 0 and not args.confirm:
        raise SystemExit(f"{MAPPING_PATH} exists; pass --confirm to rebuild (this wipes filled titles).")
    mapping.to_csv(MAPPING_PATH, index=False, encoding="utf-8", lineterminator="\n")
    log.info("Wrote %s (%d topics) and %s", TOPICS_PATH, len(topics), MAPPING_PATH)
    log.info("Non-Wikipedia sources: %d rows need a manual wiki_title_ru or stay excluded from the RAG arm.",
             int((mapping["source_wiki_title"] == "").sum()))


def _api_get(log, url: str) -> dict:
    status, _headers, payload = http_json(url, {"User-Agent": USER_AGENT, "Accept": "application/json"})
    if status != 200:
        raise SystemExit(f"Wikipedia API returned HTTP {status} for {url.split('?')[0]} (see logs).")
    log.debug("Wikipedia API OK: %s", url[:120])
    return payload


def cmd_resolve_langlinks(args: argparse.Namespace) -> None:
    log = setup_logging("rag_langlinks")
    mapping = pd.read_csv(MAPPING_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    resolved = 0
    for index, row in mapping.iterrows():
        if str(row["wiki_title_ru"]).strip() or not str(row["source_wiki_title"]).strip():
            continue
        url = wikipedia_api_url(
            "en.wikipedia.org",
            {"titles": row["source_wiki_title"], "prop": "langlinks", "lllang": "ru", "redirects": "1"},
        )
        try:
            payload = _api_get(log, url)
        except SystemExit as exc:
            log.error("Langlinks resolution stopped: %s", exc)
            break
        title_ru = parse_langlinks(payload)
        time.sleep(6)
        if title_ru:
            mapping.at[index, "wiki_title_ru"] = title_ru
            mapping.at[index, "status"] = "auto_langlinks"
            resolved += 1
            log.info("Resolved %s -> %s", row["misconception_id"], title_ru)
        else:
            log.info("No Russian langlink for %s (%s)", row["misconception_id"], row["source_wiki_title"])
    mapping.to_csv(MAPPING_PATH, index=False, encoding="utf-8", lineterminator="\n")
    log.info("Auto-resolved %d titles; %d rows still without a title.", resolved, int((mapping["wiki_title_ru"] == "").sum()))


def cmd_validate_mapping(args: argparse.Namespace) -> None:
    log = setup_logging("rag_validate")
    mapping = pd.read_csv(MAPPING_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    checked = ok = missing = 0
    for index, row in mapping.iterrows():
        title = str(row["wiki_title_ru"]).strip()
        if not title:
            mapping.at[index, "status"] = "no_page"
            continue
        url = wikipedia_api_url("ru.wikipedia.org", {"titles": title, "redirects": "1"})
        payload = _api_get(log, url)
        exists, resolved_title = parse_validate(payload)
        checked += 1
        time.sleep(6)
        if exists:
            mapping.at[index, "status"] = "ok"
            if resolved_title and resolved_title != title:
                mapping.at[index, "wiki_title_ru"] = resolved_title
                log.info("Redirect: %s -> %s", title, resolved_title)
            ok += 1
        else:
            mapping.at[index, "status"] = "missing"
            missing += 1
            log.warning("Missing ru.wikipedia page for %s: %s", row["misconception_id"], title)
    mapping.to_csv(MAPPING_PATH, index=False, encoding="utf-8", lineterminator="\n")
    log.info("Validation: %d checked, %d ok, %d missing, %d no_page.", checked, ok, missing, int((mapping["status"] == "no_page").sum()))


def cmd_fetch_context(args: argparse.Namespace) -> None:
    log = setup_logging("rag_fetch")
    mapping = pd.read_csv(MAPPING_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict] = []
    fetched = skipped = 0
    for _, row in mapping.iterrows():
        topic_id = str(row["misconception_id"])
        snapshot_path = CONTEXT_DIR / f"{topic_id}.txt"
        if snapshot_path.exists() and snapshot_path.stat().st_size > 0 and not args.refresh:
            skipped += 1
            continue
        if str(row["status"]) != "ok" or not str(row["wiki_title_ru"]).strip():
            log.info("Skip %s (status=%s).", topic_id, row["status"] or "empty")
            continue
        url = wikipedia_api_url(
            "ru.wikipedia.org",
            {"titles": row["wiki_title_ru"], "prop": "extracts|info", "inprop": "url", "explaintext": "1", "redirects": "1"},
        )
        payload = _api_get(log, url)
        extract, lastrevid, fullurl = parse_extract(payload)
        time.sleep(6)
        if not extract.strip():
            log.warning("Empty extract for %s (%s); mark no_page in the mapping.", topic_id, row["wiki_title_ru"])
            log_rows.append({"misconception_id": topic_id, "wiki_title_ru": row["wiki_title_ru"], "lastrevid": "", "fullurl": fullurl, "chars": 0, "fetched_at": "", "status": "empty_extract"})
            continue
        header = (
            f"topic_id: {topic_id}\ntitle: {row['wiki_title_ru']}\nlastrevid: {lastrevid}\n"
            f"url: {fullurl}\nfetched_at: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
            f"chars_used: {min(len(extract), CONTEXT_CHARS)}\n\n"
        )
        snapshot_path.write_text(header + truncate_context(extract), encoding="utf-8")
        log_rows.append(
            {"misconception_id": topic_id, "wiki_title_ru": row["wiki_title_ru"], "lastrevid": lastrevid,
             "fullurl": fullurl, "chars": min(len(extract), CONTEXT_CHARS),
             "fetched_at": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), "status": "ok"}
        )
        fetched += 1
        log.info("Fetched %s (%d chars, rev %s).", topic_id, min(len(extract), CONTEXT_CHARS), lastrevid)
    if log_rows:
        frame = pd.DataFrame(log_rows)
        existing = pd.read_csv(RETRIEVAL_LOG, encoding="utf-8-sig", dtype=str, keep_default_na=False) if RETRIEVAL_LOG.exists() else pd.DataFrame()
        combined = pd.concat([existing, frame], ignore_index=True).drop_duplicates(subset=["misconception_id"], keep="last")
        combined.to_csv(RETRIEVAL_LOG, index=False, encoding="utf-8", lineterminator="\n")
    log.info("Fetch complete: %d fetched, %d already present, snapshots in %s", fetched, skipped, CONTEXT_DIR)


def load_context(topic_id: str) -> str:
    snapshot_path = CONTEXT_DIR / f"{topic_id}.txt"
    if not snapshot_path.exists():
        return ""
    text = snapshot_path.read_text(encoding="utf-8")
    return text.split("\n\n", 1)[-1] if "\n\n" in text else text


def cmd_generate(args: argparse.Namespace) -> None:
    log = setup_logging("rag_generate")
    topics = pd.read_csv(TOPICS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    eligible: list[dict] = []
    for _, row in topics.iterrows():
        topic_id = str(row["misconception_id"])
        context = load_context(topic_id)
        if not context.strip():
            log.info("No context snapshot for %s; the RAG arm skips it.", topic_id)
            continue
        eligible.append({"misconception_id": topic_id, "question": str(row["question"]), "context": context})
    log.info("RAG generation over %d topics with context.", len(eligible))
    if not eligible:
        raise SystemExit("No topic has a context snapshot; run fetch-context first.")
    if args.dry_run:
        for spec in provider_specs():
            log.info("%s: %d topics x 2 calls (baseline + rag).", spec["provider"], len(eligible))
        return
    require_confirmation(RESPONSES_PATH, args.confirm_collection, "saved RAG answers")
    before = frozen_hashes()
    recorder = Recorder(RESPONSES_PATH, log)

    attempt = 0
    idle_passes = 0
    while True:
        attempt += 1
        log.info("=== RAG generate attempt %d ===", attempt)
        done_before = len(recorder.done_keys())
        total_calls = 0

        for spec in provider_specs():
            client = CallClient(spec["provider"], spec["model"], experiment_id("rag", spec["suffix"]), RAG_MAX_TOKENS)
            # Pending and transient-error steps are retryable; "done" = ok + blocked.
            done = recorder.done_keys() | recorder.blocked_keys()
            stopped = False
            for item in eligible:
                topic_id = item["misconception_id"]
                for step, prompt in [
                    ("baseline", item["question"]),
                    ("rag_generate", build_rag_prompt(item["context"], item["question"])),
                ]:
                    if (spec["provider"], topic_id, step) in done:
                        continue
                    # Count the attempt before the call: a ProviderStopped raised
                    # inside client.call must still register as "we tried".
                    total_calls += 1
                    try:
                        record = client.call(prompt)
                    except ProviderStopped as stop:
                        log.error("%s stopped: %s", spec["provider"], stop)
                        stopped = True
                        break
                    recorder.append(
                        {
                            "provider": spec["provider"],
                            "model": spec["model"],
                            "experiment_id": experiment_id("rag", spec["suffix"]),
                            "misconception_id": topic_id,
                            "step": step,
                            "prompt": prompt,
                            "generation_params": client.params_json,
                            **record,
                        }
                    )
                    log.info("%s %s %s -> %s (finish=%s)", spec["provider"], topic_id, step, record["status"], record["finish_reason"])
                    if record["status"] != "ok":
                        log.error("%s stopped after a non-ok status on %s/%s.", spec["provider"], topic_id, step)
                        stopped = True
                        break
                    time.sleep(client.sleep_seconds)
                if stopped:
                    break
            # do NOT break the provider loop on stop: other providers can still run
            if stopped:
                log.error("%s arm left incomplete this attempt; will retry after sleep.", spec["provider"])

        assert_frozen_unchanged(before, "run_rag")

        done_after = len(recorder.done_keys())
        resumable = recorder.resumable_keys()

        if total_calls == 0 and not resumable:
            log.info("RAG generate complete: no more calls needed after %d attempt(s).", attempt)
            break

        if done_after > done_before:
            idle_passes = 0
        else:
            idle_passes += 1
            log.warning("Attempt %d added no new answers (%d ok so far).", attempt, done_after)

        if idle_passes >= args.max_idle_passes:
            raise FatalCollectionError(
                f"{idle_passes} consecutive attempts added no answers ({done_after} ok); "
                "the providers stayed unavailable for every retry - stopping."
            )

        log.info(
            "Attempt %d: %d ok, %d item(s) retryable. Sleeping %.0f min before the next attempt.",
            attempt, done_after, len(resumable), args.sleep_minutes,
        )
        time.sleep(args.sleep_minutes * 60)

    recorder.summary(expected_ok=len(eligible) * 6)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic Wikipedia-RAG for the expansion topics.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("prepare-mapping", "Build rag_mapping.csv and b2_topics.csv (offline)."),
        ("resolve-langlinks", "Fill Russian titles via en.wikipedia langlinks (online)."),
        ("validate-mapping", "Check titles against ru.wikipedia (online)."),
        ("fetch-context", "Download and snapshot the extracts (online)."),
        ("generate", "Collect fresh baselines and RAG answers (API keys)."),
    ]:
        child = sub.add_parser(name, help=help_text)
        child.add_argument("--confirm", action="store_true")
        child.add_argument("--confirm-collection", action="store_true")
        child.add_argument("--dry-run", action="store_true")
        child.add_argument("--refresh", action="store_true")
        if name == "generate":
            child.add_argument(
                "--sleep-minutes",
                type=float,
                default=1.0,
                help="Pause between full retry attempts after a transient stop (default: 1 minute).",
            )
            child.add_argument(
                "--max-idle-passes",
                type=int,
                default=8,
                help="Consecutive attempts with zero progress before a fatal stop (default: 8).",
            )
        child.set_defaults(func={"prepare-mapping": cmd_prepare_mapping, "resolve-langlinks": cmd_resolve_langlinks,
                                 "validate-mapping": cmd_validate_mapping, "fetch-context": cmd_fetch_context,
                                 "generate": cmd_generate}[name])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args.func(args)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        main()
    except FatalCollectionError as exc:
        logging.getLogger("run_rag").error("FATAL: %s", exc)
        raise SystemExit(2)
    except KeyboardInterrupt:
        logging.getLogger("run_rag").info(
            "Interrupted; all progress is saved - re-run the same command to resume."
        )
        raise SystemExit(130)