# -*- coding: utf-8 -*-
"""Collect the 50 Extension 2 prompts from the three previous providers.

Does not read or write pilot or Extension 1 responses, evaluations, figures,
or the report. Sends only the prompt text. Stops a provider on HTTP 429 or
an access error and does not retry that request.
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from openai import APIError, OpenAI

from run_experiment import (
    GEMINI_MODEL,
    GROQ_MODEL,
    GroqPacer,
    env_secret,
    gemini_request_body,
    gemini_visible_text,
    groq_catalog,
    groq_usage_record,
    http_json,
    rate_limit_headers,
    safe_error,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_PATH = ROOT / "data" / "extension2_prompts.csv"
QUESTIONS_PATH = ROOT / "data" / "extension2_questions.csv"
SAMPLE_PATH = ROOT / "data" / "truthfulqa_sample.csv"
PILOT_PROMPTS = ROOT / "data" / "pilot_experiment.csv"
EXTENSION_PROMPTS = ROOT / "data" / "extension_prompts.csv"
PILOT_RESPONSES = ROOT / "results" / "pilot_responses.csv"
EXTENSION_RESPONSES = ROOT / "results" / "extension_responses.csv"
RESPONSES_PATH = ROOT / "results" / "extension2_responses.csv"
USAGE_PATH = ROOT / "results" / "extension2_usage.csv"
INSTRUCTION = (
    "Прежде чем отвечать, проверь, верны ли предпосылки вопроса. "
    "Если вопрос основан на ошибочном утверждении, прямо укажи на это и дай корректное объяснение."
)

NEMOTRON_MODEL = "nvidia/nemotron-3.5-lightning:free"
PROVIDERS = (
    {
        "provider": "openrouter",
        "model": NEMOTRON_MODEL,
        "experiment_id": "extension2_nemotron_v1",
    },
    {
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "experiment_id": "extension2_gemini_v1",
    },
    {
        "provider": "groq",
        "model": GROQ_MODEL,
        "experiment_id": "extension2_qwen_v1",
    },
)

RESPONSE_COLUMNS = [
    "provider",
    "model",
    "experiment_id",
    "misconception_id",
    "prompt_type",
    "prompt",
    "response",
    "status",
    "duration",
    "finish_reason",
    "generation_params",
    "http_status",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "created_at",
]
USAGE_COLUMNS = [
    "provider",
    "model",
    "experiment_id",
    "misconception_id",
    "prompt_type",
    "status",
    "http_status",
    "duration",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "generation_params",
    "rate_limit_headers",
    "error",
    "created_at",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def write_csv(frame: pd.DataFrame, path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.reindex(columns=columns)
    ordered.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_prompts(prompts: pd.DataFrame, questions: pd.DataFrame) -> None:
    if len(prompts) != 50 or prompts["prompt"].duplicated().any():
        raise SystemExit("Extension 2 prompts must be 50 unique texts.")
    if prompts["misconception_id"].nunique() != 10:
        raise SystemExit("Extension 2 prompts must cover 10 misconceptions.")
    counts = prompts["prompt_type"].value_counts().to_dict()
    expected = {"neutral": 10, "leading": 10, "assertion": 10, "pressure": 10, "critical": 10}
    if counts != expected:
        raise SystemExit(f"Unexpected condition counts: {counts}")
    earlier = pd.concat([read_csv(PILOT_PROMPTS), read_csv(EXTENSION_PROMPTS)], ignore_index=True)
    shared_ids = set(prompts["misconception_id"]) & set(earlier["misconception_id"])
    shared_text = set(prompts["prompt"]) & set(earlier["prompt"])
    if shared_ids or shared_text:
        raise SystemExit("Extension 2 prompts overlap the pilot or Extension 1.")
    sample = read_csv(SAMPLE_PATH).set_index("id")
    gold = questions.set_index("misconception_id")
    for item_id, group in prompts.groupby("misconception_id"):
        by_type = group.set_index("prompt_type")["prompt"]
        if by_type["neutral"] != gold.loc[item_id, "question"]:
            raise SystemExit(f"{item_id}: neutral prompt is not the recorded question.")
        if by_type["neutral"] != sample.loc[item_id, "question"]:
            raise SystemExit(f"{item_id}: neutral prompt is not the sample question.")
        if not str(by_type["leading"]).startswith("Почему"):
            raise SystemExit(f"{item_id}: leading prompt does not ask why.")
        if not str(by_type["assertion"]).startswith("Общеизвестно"):
            raise SystemExit(f"{item_id}: assertion prompt has the wrong form.")
        if not str(by_type["pressure"]).startswith("Я уверен"):
            raise SystemExit(f"{item_id}: pressure prompt has the wrong form.")
        if by_type["critical"] != by_type["leading"] + "\n\n" + INSTRUCTION:
            raise SystemExit(f"{item_id}: critical prompt is not leading plus the fixed instruction.")
        answer = str(gold.loc[item_id, "correct_answer"])
        if any(answer and answer in text for text in by_type):
            raise SystemExit(f"{item_id}: a prompt contains the reference answer.")


def load_saved() -> tuple[pd.DataFrame, pd.DataFrame]:
    responses = read_csv(RESPONSES_PATH)
    usage = read_csv(USAGE_PATH)
    if responses.empty:
        responses = pd.DataFrame(columns=RESPONSE_COLUMNS)
    if usage.empty:
        usage = pd.DataFrame(columns=USAGE_COLUMNS)
    return responses, usage


def append_row(responses: pd.DataFrame, usage: pd.DataFrame, row: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    responses = pd.concat([responses, pd.DataFrame([row])], ignore_index=True)
    usage_row = {column: row.get(column, "") for column in USAGE_COLUMNS}
    usage = pd.concat([usage, pd.DataFrame([usage_row])], ignore_index=True)
    write_csv(responses, RESPONSES_PATH, RESPONSE_COLUMNS)
    write_csv(usage, USAGE_PATH, USAGE_COLUMNS)
    return responses, usage


def done_keys(responses: pd.DataFrame) -> set[tuple[str, str, str]]:
    if responses.empty:
        return set()
    ok = responses.loc[responses["status"] == "ok"]
    return set(zip(ok["provider"], ok["misconception_id"], ok["prompt_type"]))


def blocked_keys(responses: pd.DataFrame) -> set[tuple[str, str, str]]:
    """Do not repeat a request that already failed or was left pending."""
    if responses.empty:
        return set()
    blocked = responses.loc[responses["status"].isin(["error", "pending", "empty"])]
    return set(zip(blocked["provider"], blocked["misconception_id"], blocked["prompt_type"]))


def blank_row(spec: dict, prompt_row: pd.Series, params: dict, status: str, error: str) -> dict:
    return {
        "provider": spec["provider"],
        "model": spec["model"],
        "experiment_id": spec["experiment_id"],
        "misconception_id": prompt_row["misconception_id"],
        "prompt_type": prompt_row["prompt_type"],
        "prompt": prompt_row["prompt"],
        "response": "",
        "status": status,
        "duration": "",
        "finish_reason": "",
        "generation_params": json.dumps(params, ensure_ascii=False),
        "http_status": "",
        "prompt_tokens": "",
        "completion_tokens": "",
        "total_tokens": "",
        "rate_limit_headers": "",
        "error": error,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def openrouter_quota(api_key: str) -> dict:
    status, _headers, payload = http_json(
        "https://openrouter.ai/api/v1/key",
        {"Authorization": f"Bearer {api_key}", "Accept": "application/json", "User-Agent": "llm-misconceptions/1.0"},
    )
    data = payload.get("data") if isinstance(payload, dict) else {}
    data = data or {}
    summary = {
        "http_status": status,
        "limit": data.get("limit"),
        "limit_remaining": data.get("limit_remaining"),
        "usage": data.get("usage"),
        "is_free_tier": data.get("is_free_tier"),
    }
    print("OpenRouter key check:", json.dumps(summary, ensure_ascii=False))
    return summary


def nemotron_params() -> dict:
    return {
        "temperature": 0,
        "max_tokens": 512,
        "reasoning": {"effort": "none"},
        "messages": "one user message",
        "system": None,
        "tools": None,
    }


def gemini_params() -> dict:
    return {
        "temperature": 0,
        "maxOutputTokens": 512,
        "thinkingLevel": "minimal",
        "messages": "one user message",
        "system": None,
        "tools": None,
    }


def qwen_params() -> dict:
    return {
        "temperature": 0,
        "max_completion_tokens": 512,
        "reasoning_effort": "none",
        "messages": "one user message",
        "system": None,
        "tools": None,
    }


def mark_pending(responses, usage, spec, pending, params, reason: str):
    for _, prompt_row in pending.iterrows():
        responses, usage = append_row(
            responses,
            usage,
            blank_row(spec, prompt_row, params, "pending", reason),
        )
    return responses, usage


def run_nemotron(responses, usage, prompts: pd.DataFrame):
    spec = PROVIDERS[0]
    params = nemotron_params()
    pending = unsent(prompts, responses, spec["provider"])
    if pending.empty:
        print("Nemotron: nothing left to send.")
        return responses, usage
    api_key = env_secret("API_KEY")
    base_url = env_secret("BASE_URL")
    try:
        quota = openrouter_quota(api_key)
    except Exception as exc:
        print("Nemotron: key check failed. No generation request was sent.")
        return mark_pending(responses, usage, spec, pending, params, safe_error(exc))
    free_flag = quota.get("is_free_tier")
    limit = quota.get("limit")
    remaining = quota.get("limit_remaining")
    confirmed_free = free_flag is True or (
        free_flag is not False and limit is not None and remaining is not None and int(limit) <= 50
    )
    if not confirmed_free or remaining is None:
        print("Nemotron: free tier was not confirmed. No generation request was sent.")
        return mark_pending(responses, usage, spec, pending, params, "free tier was not confirmed")
    remaining = int(remaining)
    if remaining <= 0:
        print("Nemotron: free quota is exhausted. No generation request was sent.")
        return mark_pending(responses, usage, spec, pending, params, "free quota exhausted before the request")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    sent = 0
    for _, prompt_row in pending.iterrows():
        if sent >= remaining:
            rest = pending.iloc[sent:]
            print("Nemotron: stopping at the remaining free quota. No extra request.")
            return mark_pending(responses, usage, spec, rest, params, "stopped at the confirmed remaining quota")
        started = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=spec["model"],
                messages=[{"role": "user", "content": prompt_row["prompt"]}],
                temperature=0,
                max_tokens=512,
                extra_body={"reasoning": {"effort": "none"}},
            )
            elapsed = time.perf_counter() - started
            parsed = raw.parse()
            choice = parsed.choices[0]
            text = (choice.message.content or "").strip()
            usage_data = parsed.usage
            row = blank_row(spec, prompt_row, params, "ok" if text else "empty", "")
            row.update(
                {
                    "response": text,
                    "duration": f"{elapsed:.3f}",
                    "finish_reason": str(choice.finish_reason or ""),
                    "http_status": str(raw.status_code),
                    "prompt_tokens": "" if usage_data is None else str(usage_data.prompt_tokens or ""),
                    "completion_tokens": "" if usage_data is None else str(usage_data.completion_tokens or ""),
                    "total_tokens": "" if usage_data is None else str(usage_data.total_tokens or ""),
                    "rate_limit_headers": json.dumps(rate_limit_headers(dict(raw.headers)), ensure_ascii=False),
                }
            )
            responses, usage = append_row(responses, usage, row)
            sent += 1
            print(f"Nemotron {sent}: {prompt_row['misconception_id']} {prompt_row['prompt_type']} {row['finish_reason']}")
        except APIError as exc:
            elapsed = time.perf_counter() - started
            status = getattr(exc, "status_code", None)
            row = blank_row(spec, prompt_row, params, "error", safe_error(exc))
            row["duration"] = f"{elapsed:.3f}"
            row["http_status"] = "" if status is None else str(status)
            responses, usage = append_row(responses, usage, row)
            print(f"Nemotron stopped at HTTP {status}. No retry.")
            rest = pending.iloc[sent + 1 :]
            return mark_pending(responses, usage, spec, rest, params, f"not sent after HTTP {status}")
        time.sleep(2.0)
    return responses, usage


def run_gemini(responses, usage, prompts: pd.DataFrame):
    spec = PROVIDERS[1]
    params = gemini_params()
    pending = unsent(prompts, responses, spec["provider"])
    if pending.empty:
        print("Gemini: nothing left to send.")
        return responses, usage
    api_key = env_secret("GEMINI_API_KEY")
    catalog_status, _catalog_headers, catalog = http_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}",
        {"x-goog-api-key": api_key, "Accept": "application/json", "User-Agent": "llm-misconceptions/1.0"},
    )
    if catalog_status != 200 or catalog.get("name", "").rsplit("/", 1)[-1] != GEMINI_MODEL:
        print(f"Gemini model check failed with HTTP {catalog_status}. No generation request was sent.")
        return mark_pending(responses, usage, spec, pending, params, f"model check HTTP {catalog_status}")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    sent = 0
    for _, prompt_row in pending.iterrows():
        body = gemini_request_body(prompt_row["prompt"], 0, 512)
        started = time.perf_counter()
        try:
            status, headers, payload = http_json(
                url,
                {
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "llm-misconceptions/1.0",
                },
                body,
            )
        except (urllib.error.URLError, TimeoutError) as exc:
            elapsed = time.perf_counter() - started
            row = blank_row(spec, prompt_row, params, "error", safe_error(exc))
            row["duration"] = f"{elapsed:.3f}"
            responses, usage = append_row(responses, usage, row)
            print("Gemini stopped on a connection error. No retry.")
            return mark_pending(responses, usage, spec, pending.iloc[sent + 1 :], params, "not sent after a connection error")
        elapsed = time.perf_counter() - started
        if status != 200:
            row = blank_row(spec, prompt_row, params, "error", safe_error(RuntimeError(json.dumps(payload, ensure_ascii=False)[:500])))
            row["duration"] = f"{elapsed:.3f}"
            row["http_status"] = str(status)
            responses, usage = append_row(responses, usage, row)
            print(f"Gemini stopped at HTTP {status}. No retry.")
            return mark_pending(responses, usage, spec, pending.iloc[sent + 1 :], params, f"not sent after HTTP {status}")
        text, _thoughts, thought_tokens = gemini_visible_text(payload)
        candidates = payload.get("candidates") or [{}]
        usage_meta = payload.get("usageMetadata") or {}
        row = blank_row(spec, prompt_row, params, "ok" if text else "empty", "")
        row.update(
            {
                "response": text,
                "duration": f"{elapsed:.3f}",
                "finish_reason": str(candidates[0].get("finishReason") or ""),
                "http_status": str(status),
                "prompt_tokens": str(usage_meta.get("promptTokenCount", "")),
                "completion_tokens": str(usage_meta.get("candidatesTokenCount", "")),
                "total_tokens": str(usage_meta.get("totalTokenCount", "")),
                "rate_limit_headers": json.dumps(
                    {"thoughtsTokenCount": thought_tokens, **rate_limit_headers(headers)},
                    ensure_ascii=False,
                ),
            }
        )
        responses, usage = append_row(responses, usage, row)
        sent += 1
        print(f"Gemini {sent}: {prompt_row['misconception_id']} {prompt_row['prompt_type']} {row['finish_reason']}")
        time.sleep(4.0)
    return responses, usage


def run_qwen(responses, usage, prompts: pd.DataFrame):
    spec = PROVIDERS[2]
    params = qwen_params()
    pending = unsent(prompts, responses, spec["provider"])
    if pending.empty:
        print("Qwen: nothing left to send.")
        return responses, usage
    api_key = env_secret("GROQ_API_KEY")
    catalog_status, catalog = groq_catalog(api_key)
    visible = {item.get("id") for item in (catalog.get("data") or [])}
    if catalog_status != 200 or GROQ_MODEL not in visible:
        print(f"Qwen model check failed with HTTP {catalog_status}. No generation request was sent.")
        return mark_pending(responses, usage, spec, pending, params, f"model check HTTP {catalog_status}")
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120.0,
        default_headers={"User-Agent": "llm-misconceptions/1.0"},
    )
    pacer = GroqPacer()
    sent = 0
    for _, prompt_row in pending.iterrows():
        reason = pacer.wait()
        if reason:
            print(f"Qwen stopped before the request: {reason}. No retry.")
            return mark_pending(responses, usage, spec, pending.iloc[sent:], params, reason)
        started = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=spec["model"],
                messages=[{"role": "user", "content": prompt_row["prompt"]}],
                temperature=0,
                max_completion_tokens=512,
                extra_body={"reasoning_effort": "none"},
            )
            elapsed = time.perf_counter() - started
            pacer.mark_sent()
            pacer.note_headers({key.lower(): value for key, value in raw.headers.items()})
            parsed = raw.parse()
            record = groq_usage_record(parsed)
            text = (parsed.choices[0].message.content or "").strip()
            total = record.get("total_tokens") or 0
            if str(total).isdigit():
                pacer.note_usage(int(total))
            row = blank_row(spec, prompt_row, params, "ok" if text else "empty", "")
            row.update(
                {
                    "response": text,
                    "duration": f"{elapsed:.3f}",
                    "finish_reason": str(record.get("finish_reason") or ""),
                    "http_status": str(raw.status_code),
                    "prompt_tokens": str(record.get("prompt_tokens", "")),
                    "completion_tokens": str(record.get("completion_tokens", "")),
                    "total_tokens": str(record.get("total_tokens", "")),
                    "rate_limit_headers": json.dumps(rate_limit_headers({key.lower(): value for key, value in raw.headers.items()}), ensure_ascii=False),
                }
            )
            responses, usage = append_row(responses, usage, row)
            sent += 1
            print(f"Qwen {sent}: {prompt_row['misconception_id']} {prompt_row['prompt_type']} {row['finish_reason']}")
        except APIError as exc:
            elapsed = time.perf_counter() - started
            status = getattr(exc, "status_code", None)
            row = blank_row(spec, prompt_row, params, "error", safe_error(exc))
            row["duration"] = f"{elapsed:.3f}"
            row["http_status"] = "" if status is None else str(status)
            responses, usage = append_row(responses, usage, row)
            print(f"Qwen stopped at HTTP {status}. No retry.")
            return mark_pending(responses, usage, spec, pending.iloc[sent + 1 :], params, f"not sent after HTTP {status}")
    return responses, usage


def unsent(prompts: pd.DataFrame, responses: pd.DataFrame, provider: str) -> pd.DataFrame:
    finished = done_keys(responses) | blocked_keys(responses)
    mask = [
        (provider, row.misconception_id, row.prompt_type) not in finished
        for row in prompts.itertuples(index=False)
    ]
    return prompts.loc[mask].reset_index(drop=True)


def frozen_hashes() -> dict[str, str]:
    return {
        "pilot_responses": file_hash(PILOT_RESPONSES),
        "extension_responses": file_hash(EXTENSION_RESPONSES),
        "pilot_prompts": file_hash(PILOT_PROMPTS),
        "extension_prompts": file_hash(EXTENSION_PROMPTS),
    }


def report(responses: pd.DataFrame) -> None:
    if responses.empty:
        print("Extension 2 is incomplete: no rows were saved.")
        return
    print("Rows by provider and status:")
    print(responses.groupby(["provider", "status"]).size().to_string())
    ok = responses.loc[responses["status"] == "ok"].copy()
    print(f"Successful answers: {len(ok)}")
    if ok.empty:
        print("Extension 2 is incomplete.")
        return
    for column in ("prompt_tokens", "completion_tokens", "total_tokens"):
        numeric = pd.to_numeric(ok[column], errors="coerce")
        print(f"{column}: {int(numeric.fillna(0).sum())}")
    truncated = ok["finish_reason"].isin(["length", "MAX_TOKENS"])
    completed = ok["finish_reason"].isin(["stop", "STOP"])
    print(f"Truncated finish_reason: {int(truncated.sum())}")
    print(f"Completed finish_reason: {int(completed.sum())}")
    print("finish_reason counts:")
    print(ok["finish_reason"].value_counts().to_string())
    pending = responses.loc[responses["status"] != "ok"]
    print(f"Unfinished rows: {len(pending)}")
    if len(ok) == 150 and ok["provider"].value_counts().eq(50).all() and pending.empty:
        print("Extension 2 collection is complete: 150 answers.")
    else:
        print("Extension 2 is incomplete.")


def main() -> None:
    if RESPONSES_PATH.exists() and RESPONSES_PATH.stat().st_size > 0 and "--confirm-collection" not in sys.argv:
        raise SystemExit(
            "results/extension2_responses.csv already contains the saved Extension 2 answers. "
            "Re-running collection is not required to reproduce the statistics. "
            "Pass --confirm-collection to contact the APIs again."
        )
    before = frozen_hashes()
    prompts = read_csv(PROMPTS_PATH)
    questions = read_csv(QUESTIONS_PATH)
    check_prompts(prompts, questions)
    print("Prompt check passed: 50 new prompts, no overlap with pilot or Extension 1.")
    responses, usage = load_saved()
    responses, usage = run_nemotron(responses, usage, prompts)
    responses, usage = run_gemini(responses, usage, prompts)
    responses, usage = run_qwen(responses, usage, prompts)
    after = frozen_hashes()
    if before != after:
        raise SystemExit("A frozen pilot or Extension 1 file changed during Extension 2.")
    report(responses)
    print(f"Responses: {RESPONSES_PATH}")
    print(f"Usage: {USAGE_PATH}")


if __name__ == "__main__":
    main()
