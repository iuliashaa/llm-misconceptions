# -*- coding: utf-8 -*-
"""Shared collection machinery: provider calls, CSV recorder, frozen guard.

Secrets never appear in logs: error strings pass through run_experiment.safe_error,
quota summaries log only limit counters, and .env values are read via env_secret.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import APIError, OpenAI

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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

LOGGER = logging.getLogger("collection")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# OpenRouter catalog slug; valid only for direct openrouter.ai runs.
NEMOTRON_OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"
# Proxy (OpenRouter-compatible gateway) model id: the same base
# name with the nvidia/ prefix; the OpenRouter-only ":free" suffix does not exist there.
NEMOTRON_PROXY_MODEL = "nvidia/nemotron-3.5-lightning"
# Legacy alias for older imports.
NEMOTRON_MODEL = NEMOTRON_OPENROUTER_MODEL

RESPONSE_COLUMNS = [
    "provider",
    "model",
    "experiment_id",
    "misconception_id",
    "step",
    "prompt",
    "response",
    "status",
    "duration",
    "finish_reason",
    "generation_params",
    "http_status",
    "model_version",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "rate_limit_headers",
    "error",
    "created_at",
]
USAGE_COLUMNS = [c for c in RESPONSE_COLUMNS if c not in ("prompt", "response")]

FROZEN_FILES = [
    "data/pilot_experiment.csv",
    "data/extension_prompts.csv",
    "data/extension2_prompts.csv",
    "results/pilot_responses.csv",
    "results/extension_responses.csv",
    "results/extension2_responses.csv",
    "results/combined_evaluation_450_final.csv",
]

PROVIDER_SLEEP = {"openrouter": 2.0, "gemini": 4.0, "groq": 0.0}
UNKNOWN_QUOTA_SENTINEL = 10**9


class ProviderStopped(Exception):
    """Raised before a request when the provider cannot accept more calls."""


class FatalCollectionError(RuntimeError):
    """Raised by the full-run retry loop when completion is impossible."""


# HTTP statuses worth another full-run attempt: the provider itself asked to
# come back later or had a server-side hiccup (rate limits, outages, gateways).
# Any other status on an error row (hard 4xx such as 400/401/402/403/404/405/422)
# no retry can fix, and an empty HTTP status means the request never got an
# answer (connection error, timeout) - also worth another try.
TRANSIENT_HTTP_STATUSES = frozenset(
    {"408", "409", "425", "429", "500", "502", "503", "504", "521", "522", "523", "524", "529"}
)


def is_transient_error_row(row) -> bool:
    """True when an `error` row should be sent again on a later full run.

    Works on a dict or a pandas Series with the RESPONSE_COLUMNS fields.
    Non-error rows (ok/pending/empty) are never transient.
    """
    if row.get("status") != "error":
        return False
    http_status = str(row.get("http_status") or "").strip()
    if not http_status:
        return True
    return http_status in TRANSIENT_HTTP_STATUSES


def setup_logging(name: str, results_dir: Path | None = None) -> logging.Logger:
    """Console INFO plus a DEBUG log file under logs/ (never contains secrets)."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(log_dir / f"{name}_{stamp}.log", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes() -> dict[str, str]:
    return {rel: file_hash(PROJECT_ROOT / rel) for rel in FROZEN_FILES if (PROJECT_ROOT / rel).exists()}


def assert_frozen_unchanged(before: dict[str, str], stage: str) -> None:
    after = frozen_hashes()
    changed = [rel for rel in before if before.get(rel) != after.get(rel)]
    if changed:
        raise SystemExit(f"{stage}: frozen files changed during the run: {changed}. New outputs are NOT trusted.")


def is_openrouter_base(base_url: str) -> bool:
    """True when BASE_URL targets openrouter.ai directly (strict free-tier gate applies)."""
    return base_url.strip().rstrip("/").lower() == OPENROUTER_BASE_URL


def nemotron_model() -> str:
    """Model id for the Nemotron arm.

    Direct openrouter.ai runs keep the OpenRouter slug; any other BASE_URL is a
    OpenRouter-compatible proxy and uses the proxy id (same base name, nvidia/ prefix, no
    ":free" suffix). NEMOTRON_MODEL in .env overrides both.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    override = os.getenv("NEMOTRON_MODEL", "").strip()
    if override:
        return override
    base_url = os.getenv("BASE_URL", "").strip()
    if base_url and not is_openrouter_base(base_url):
        return NEMOTRON_PROXY_MODEL
    return NEMOTRON_OPENROUTER_MODEL


def normalize_proxy_base(base_url: str) -> str:
    """Modern OpenAI-compatible gateways serve /v1/chat/completions: append /v1 when the path lacks a version segment."""
    base = base_url.strip().rstrip("/")
    if not re.fullmatch(r"v\d+", base.rsplit("/", 1)[-1].lower()):
        return base + "/v1"
    return base


def api_error_message(payload: object, limit: int = 200) -> str:
    """Best-effort extract of the provider's own error text (does not contain key values)."""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = err.get("message") or err.get("status")
            if message:
                return str(message)[:limit]
        for key in ("message", "error"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value[:limit]
    return ""


def generation_params(provider: str, max_tokens: int) -> dict:
    base = {"temperature": 0, "messages": "one user message", "system": None, "tools": None}
    if provider == "openrouter":
        return {**base, "max_tokens": max_tokens, "reasoning": {"effort": "none"}}
    if provider == "gemini":
        return {**base, "maxOutputTokens": max_tokens, "thinkingLevel": "minimal"}
    return {**base, "max_completion_tokens": max_tokens, "reasoning_effort": "none"}


class CallClient:
    """Single-call client for one provider with first-use checks and no retries."""

    def __init__(self, provider: str, model: str, experiment_id: str, max_tokens: int) -> None:
        self.provider = provider
        self.model = model
        self.experiment_id = experiment_id
        self.max_tokens = max_tokens
        self.params_json = json.dumps(generation_params(provider, max_tokens), ensure_ascii=False)
        self._client: OpenAI | None = None
        self._pacer: GroqPacer | None = None
        self._checks_done = False
        self.sleep_seconds = PROVIDER_SLEEP.get(provider, 2.0)

    def _first_use_checks(self) -> None:
        if self._checks_done:
            return
        if self.provider == "openrouter":
            base_url = env_secret("BASE_URL")
            if is_openrouter_base(base_url):
                self._client = OpenAI(api_key=env_secret("API_KEY"), base_url=OPENROUTER_BASE_URL, timeout=120.0)
                self._openrouter_quota_guard()
            else:
                proxy_base = normalize_proxy_base(base_url)
                if self.model == NEMOTRON_OPENROUTER_MODEL:
                    LOGGER.warning(
                        "OpenRouter ':free' slug is not valid on a proxy; using %s instead.",
                        NEMOTRON_PROXY_MODEL,
                    )
                    self.model = NEMOTRON_PROXY_MODEL
                LOGGER.info("Proxy mode (Nemotron arm): base URL %s, model %s.", proxy_base, self.model)
                self._client = OpenAI(api_key=env_secret("API_KEY"), base_url=proxy_base, timeout=120.0)
                self._proxy_precheck(proxy_base)
                self._openrouter_remaining = UNKNOWN_QUOTA_SENTINEL
        elif self.provider == "gemini":
            self._gemini_model_check()
        elif self.provider == "groq":
            self._client = OpenAI(
                api_key=env_secret("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
                timeout=120.0,
                default_headers={"User-Agent": "llm-misconceptions/1.0"},
            )
            self._groq_model_check()
        else:
            raise SystemExit(f"Unknown provider: {self.provider}")
        self._checks_done = True

    def _openrouter_quota_guard(self) -> None:
        """Strict OpenRouter free-tier gate; only reached for direct openrouter.ai runs.

        Proxies never see this gate: for a custom BASE_URL the proxy is
        the quota authority and _proxy_precheck replaces this check (DEV-001).
        """
        headers = {
            "Authorization": f"Bearer {env_secret('API_KEY')}",
            "Accept": "application/json",
            "User-Agent": "llm-misconceptions/1.0",
        }
        status, _headers, payload = http_json(OPENROUTER_BASE_URL + "/key", headers)
        data = (payload.get("data") or {}) if isinstance(payload, dict) else {}
        summary = {
            "origin": "openrouter",
            "http_status": status,
            "limit": data.get("limit"),
            "limit_remaining": data.get("limit_remaining"),
            "usage": data.get("usage"),
            "is_free_tier": data.get("is_free_tier"),
        }
        LOGGER.info("OpenRouter key check: %s", json.dumps(summary, ensure_ascii=False))
        if status != 200:
            raise ProviderStopped(
                f"openrouter key check failed with HTTP {status}. Fix API_KEY, or, if the Nemotron arm must run "
                "through an OpenRouter-compatible proxy, set BASE_URL to the proxy URL; "
                "with ALLOW_CUSTOM_PROXY=1 the proxy catalog check replaces the OpenRouter free-tier gate."
            )
        self._apply_openrouter_key_summary(payload if isinstance(payload, dict) else {})

    def _apply_openrouter_key_summary(self, payload: dict) -> None:
        data = payload.get("data") or {}
        limit, remaining = data.get("limit"), data.get("limit_remaining")
        free_flag = data.get("is_free_tier")
        confirmed_free = free_flag is True or (
            free_flag is not False and limit is not None and remaining is not None and int(limit) <= 50
        )
        if not confirmed_free or remaining is None:
            raise ProviderStopped(
                "openrouter free tier was not confirmed. If the Nemotron arm must run through an OpenRouter-compatible proxy, "
                "set BASE_URL to the proxy URL; ALLOW_CUSTOM_PROXY=1 "
                "replaces the OpenRouter free-tier gate with the proxy catalog check."
            )
        if int(remaining) <= 0:
            raise ProviderStopped("openrouter free quota is exhausted before the first request")
        self._openrouter_remaining = int(remaining)

    def _proxy_precheck(self, proxy_base: str) -> None:
        """Modern OpenAI-compatible precheck: GET {base}/models before the first completion.

        The proxy is the quota authority: OpenRouter free-tier rules are never
        applied to a proxy answer. Without ALLOW_CUSTOM_PROXY=1 the check is
        strict (the catalog must be reachable and must list the model); with the
        flag every catalog problem only logs a warning and the run continues.
        """
        headers = {
            "Authorization": f"Bearer {env_secret('API_KEY')}",
            "Accept": "application/json",
            "User-Agent": "llm-misconceptions/1.0",
        }
        status, _headers, payload = http_json(proxy_base + "/models", headers)
        LOGGER.info("Proxy catalog check: GET %s/models -> HTTP %s", proxy_base, status)
        ids: list[str] = []
        if isinstance(payload, dict):
            ids = [str(item.get("id")) for item in (payload.get("data") or []) if isinstance(item, dict) and item.get("id")]
        if status == 200 and ids:
            if self.model in ids:
                LOGGER.info("Proxy model check OK: %s is listed in the catalog (%d ids).", self.model, len(ids))
                return
            closest = [i for i in ids if "nemotron" in i.lower() or "lightning" in i.lower()][:5]
            listed = closest or ids[:5]
            if os.getenv("ALLOW_CUSTOM_PROXY", "").strip() == "1":
                LOGGER.warning(
                    "Proxy catalog does not list model %s (close ids: %s); ALLOW_CUSTOM_PROXY=1: continuing. "
                    "Set NEMOTRON_MODEL=<proxy id> in .env if this id is wrong.",
                    self.model,
                    listed,
                )
                return
            raise ProviderStopped(
                f"proxy catalog does not list model {self.model} (close ids: {listed}); "
                "set NEMOTRON_MODEL=<proxy id> in .env and re-run, or use ALLOW_CUSTOM_PROXY=1 to continue"
            )
        if status == 200 and not ids:
            LOGGER.warning("Proxy catalog answered without model ids; the configured id %s is used as is.", self.model)
            return
        if os.getenv("ALLOW_CUSTOM_PROXY", "").strip() == "1":
            LOGGER.warning(
                "Proxy catalog check failed with HTTP %s (%s); ALLOW_CUSTOM_PROXY=1: continuing without a catalog check.",
                status,
                api_error_message(payload) or "no error details",
            )
            return
        raise ProviderStopped(
            f"proxy model check failed with HTTP {status} ({api_error_message(payload) or 'no error details'}). "
            "Fix BASE_URL/API_KEY, or re-run with ALLOW_CUSTOM_PROXY=1 to skip the catalog check."
        )

    def _gemini_model_check(self) -> None:
        api_key = env_secret("GEMINI_API_KEY")
        status, _headers, payload = http_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}",
            {"x-goog-api-key": api_key, "Accept": "application/json", "User-Agent": "llm-misconceptions/1.0"},
        )
        name = payload.get("name", "").rsplit("/", 1)[-1] if isinstance(payload, dict) else ""
        if status != 200 or name != GEMINI_MODEL:
            detail = api_error_message(payload) or (
                f"unexpected model name {name!r}" if status == 200 else "no error details in the response"
            )
            raise ProviderStopped(f"gemini model check failed with HTTP {status}: {detail}")
        LOGGER.info("Gemini model check OK: %s", GEMINI_MODEL)

    def _groq_model_check(self) -> None:
        status, catalog = groq_catalog(env_secret("GROQ_API_KEY"))
        visible = {item.get("id") for item in (catalog.get("data") or [])}
        if status != 200:
            detail = api_error_message(catalog) or "no error details in the response"
            raise ProviderStopped(f"groq model check failed with HTTP {status}: {detail}")
        if GROQ_MODEL not in visible:
            sample = sorted(str(v) for v in visible if v)[:5]
            raise ProviderStopped(f"groq model check failed: {GROQ_MODEL} is not in the catalog (first ids: {sample})")
        self._pacer = GroqPacer()
        LOGGER.info("Groq model check OK: %s", GROQ_MODEL)

    def call(self, prompt: str) -> dict:
        """One request; returns a response record with status ok/empty/error."""
        self._first_use_checks()
        started = time.perf_counter()
        if self.provider == "openrouter":
            return self._call_openrouter(prompt, started)
        if self.provider == "gemini":
            return self._call_gemini(prompt, started)
        return self._call_groq(prompt, started)

    def _call_openrouter(self, prompt: str, started: float) -> dict:
        assert self._client is not None
        if self._openrouter_remaining <= 0:
            raise ProviderStopped("openrouter free quota exhausted mid-run")
        try:
            raw = self._client.chat.completions.with_raw_response.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=self.max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
            )
        except APIError as exc:
            LOGGER.warning("OpenRouter APIError (HTTP %s): %s", getattr(exc, "status_code", None), safe_error(exc))
            return self._error_record(exc, started)
        parsed = raw.parse()
        choice = parsed.choices[0]
        self._openrouter_remaining -= 1
        usage = parsed.usage
        text = (choice.message.content or "").strip()
        return {
            "response": text,
            "status": "ok" if text else "empty",
            "duration": f"{time.perf_counter() - started:.3f}",
            "finish_reason": str(choice.finish_reason or ""),
            "http_status": str(raw.status_code),
            "model_version": str(getattr(parsed, "model", "") or ""),
            "prompt_tokens": "" if usage is None else str(usage.prompt_tokens or ""),
            "completion_tokens": "" if usage is None else str(usage.completion_tokens or ""),
            "total_tokens": "" if usage is None else str(usage.total_tokens or ""),
            "rate_limit_headers": json.dumps(rate_limit_headers(dict(raw.headers)), ensure_ascii=False),
            "error": "",
        }

    def _call_gemini(self, prompt: str, started: float) -> dict:
        api_key = env_secret("GEMINI_API_KEY")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        body = gemini_request_body(prompt, 0, self.max_tokens)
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
        except (ConnectionError, TimeoutError) as exc:
            LOGGER.warning("Gemini connection error: %s", safe_error(exc))
            return self._error_record(exc, started)
        if status != 200:
            LOGGER.warning("Gemini HTTP %s: %s", status, safe_error(RuntimeError(json.dumps(payload, ensure_ascii=False)[:500])))
            return self._error_record(RuntimeError(f"HTTP {status}"), started, http_status=str(status))
        text, _thoughts, thought_tokens = gemini_visible_text(payload)
        candidates = payload.get("candidates") or [{}]
        usage_meta = payload.get("usageMetadata") or {}
        return {
            "response": text,
            "status": "ok" if text else "empty",
            "duration": f"{time.perf_counter() - started:.3f}",
            "finish_reason": str(candidates[0].get("finishReason") or ""),
            "http_status": str(status),
            "model_version": str(payload.get("modelVersion") or ""),
            "prompt_tokens": str(usage_meta.get("promptTokenCount", "")),
            "completion_tokens": str(usage_meta.get("candidatesTokenCount", "")),
            "total_tokens": str(usage_meta.get("totalTokenCount", "")),
            "rate_limit_headers": json.dumps(
                {"thoughtsTokenCount": thought_tokens, **rate_limit_headers(headers)}, ensure_ascii=False
            ),
            "error": "",
        }

    def _call_groq(self, prompt: str, started: float) -> dict:
        assert self._client is not None and self._pacer is not None
        reason = self._pacer.wait()
        if reason:
            raise ProviderStopped(f"groq pacer stop before request: {reason}")
        try:
            raw = self._client.chat.completions.with_raw_response.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=self.max_tokens,
                extra_body={"reasoning_effort": "none"},
            )
        except APIError as exc:
            LOGGER.warning("Groq APIError (HTTP %s): %s", getattr(exc, "status_code", None), safe_error(exc))
            return self._error_record(exc, started)
        parsed = raw.parse()
        record = groq_usage_record(parsed)
        self._pacer.mark_sent()
        self._pacer.note_headers({k.lower(): v for k, v in raw.headers.items()})
        total = record.get("total_tokens") or 0
        if str(total).isdigit():
            self._pacer.note_usage(int(total))
        text = (parsed.choices[0].message.content or "").strip()
        return {
            "response": text,
            "status": "ok" if text else "empty",
            "duration": f"{time.perf_counter() - started:.3f}",
            "finish_reason": str(record.get("finish_reason") or ""),
            "http_status": str(raw.status_code),
            "model_version": str(record.get("response_model") or ""),
            "prompt_tokens": str(record.get("prompt_tokens", "")),
            "completion_tokens": str(record.get("completion_tokens", "")),
            "total_tokens": str(record.get("total_tokens", "")),
            "rate_limit_headers": json.dumps(
                rate_limit_headers({k.lower(): v for k, v in raw.headers.items()}), ensure_ascii=False
            ),
            "error": "",
        }

    def _error_record(self, exc: BaseException, started: float, http_status: str = "") -> dict:
        status = http_status or str(getattr(exc, "status_code", "") or "")
        return {
            "response": "",
            "status": "error",
            "duration": f"{time.perf_counter() - started:.3f}",
            "finish_reason": "",
            "http_status": status,
            "model_version": "",
            "prompt_tokens": "",
            "completion_tokens": "",
            "total_tokens": "",
            "rate_limit_headers": "",
            "error": safe_error(exc),
        }


class Recorder:
    """Append-only CSV store with atomic writes and resume bookkeeping."""

    def __init__(self, responses_path: Path, logger: logging.Logger) -> None:
        self.responses_path = responses_path
        stem = responses_path.stem
        usage_stem = stem.replace("_responses", "_usage") if "_responses" in stem else f"{stem}_usage"
        self.usage_path = responses_path.with_name(f"{usage_stem}.csv")
        if self.usage_path == self.responses_path:
            raise SystemExit(f"Usage path collides with responses path: {responses_path}")
        self.logger = logger
        if responses_path.exists() and responses_path.stat().st_size > 0:
            self.frame = pd.read_csv(responses_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            missing = [c for c in RESPONSE_COLUMNS if c not in self.frame.columns]
            if missing:
                raise SystemExit(f"{responses_path} lacks expected columns: {missing}")
        else:
            self.frame = pd.DataFrame(columns=RESPONSE_COLUMNS)
        self.calls = 0

    def done_or_blocked(self) -> set[tuple[str, str, str]]:
        """Keys already answered or permanently blocked (error/empty are never resent).

        `pending` keys are NOT blocked: those items were never sent (they are
        marked before the first request or after a stop), so the next run sends
        them again. This is what makes a stopped run resumable.

        Legacy semantics kept for run_rag/run_cove. The expansion retry loop
        uses the finer-grained methods below (done_keys/blocked_keys/
        resumable_keys), which classify each key by its LATEST row only.
        """
        if self.frame.empty:
            return set()
        sent_or_failed = self.frame[self.frame.status != "pending"]
        return set(zip(sent_or_failed["provider"], sent_or_failed["misconception_id"], sent_or_failed["step"]))

    def latest_rows(self) -> pd.DataFrame:
        """One row per (provider, misconception_id, step): the most recent.

        Rows are append-ordered, so `keep="last"` is the newest record.
        Resumed runs leave several rows per key (pending marks, resent items);
        only the latest row decides the state of a key.
        """
        if self.frame.empty:
            return self.frame
        keys = ["provider", "misconception_id", "step"]
        return self.frame.drop_duplicates(subset=keys, keep="last")

    def _as_keys(self, frame: pd.DataFrame) -> set[tuple[str, str, str]]:
        return set(zip(frame["provider"], frame["misconception_id"], frame["step"]))

    def done_keys(self) -> set[tuple[str, str, str]]:
        """Keys whose latest row is a successful answer (never resent)."""
        latest = self.latest_rows()
        if latest.empty:
            return set()
        return self._as_keys(latest[latest["status"] == "ok"])

    def blocked_keys(self) -> set[tuple[str, str, str]]:
        """Keys whose latest row is empty or a permanent error (never resent)."""
        latest = self.latest_rows()
        if latest.empty:
            return set()
        is_error = latest["status"] == "error"
        transient = latest.apply(is_transient_error_row, axis=1)
        return self._as_keys(latest[(latest["status"] == "empty") | (is_error & ~transient)])

    def resumable_keys(self) -> set[tuple[str, str, str]]:
        """Keys worth sending on the next run: pending marks and transient errors."""
        latest = self.latest_rows()
        if latest.empty:
            return set()
        resumable = latest[(latest["status"] == "pending") | latest.apply(is_transient_error_row, axis=1)]
        return self._as_keys(resumable)

    def fatal_error_rows(self) -> pd.DataFrame:
        """Latest error rows that no retry can fix (hard HTTP statuses)."""
        latest = self.latest_rows()
        if latest.empty:
            return latest
        is_error = latest["status"] == "error"
        return latest[is_error & ~latest.apply(is_transient_error_row, axis=1)]

    def append(self, row: dict) -> None:
        full = {c: "" for c in RESPONSE_COLUMNS}
        full.update({k: v for k, v in row.items() if k in RESPONSE_COLUMNS})
        full["generation_params"] = full.get("generation_params") or ""
        full["created_at"] = full.get("created_at") or utc_now()
        self.frame = pd.concat([self.frame, pd.DataFrame([full])], ignore_index=True)
        self._write()
        self.calls += 1

    def mark_pending(self, items: list[tuple[str, str]], provider: str, model: str, experiment_id: str, reason: str) -> None:
        for misconception_id, step in items:
            self.append(
                {
                    "provider": provider,
                    "model": model,
                    "experiment_id": experiment_id,
                    "misconception_id": misconception_id,
                    "step": step,
                    "status": "pending",
                    "generation_params": "",
                    "error": reason,
                }
            )

    def _write(self) -> None:
        tmp = self.responses_path.with_suffix(".csv.tmp")
        self.frame.reindex(columns=RESPONSE_COLUMNS).to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
        tmp.replace(self.responses_path)
        usage_tmp = self.usage_path.with_suffix(".csv.tmp")
        self.frame.reindex(columns=USAGE_COLUMNS).to_csv(usage_tmp, index=False, encoding="utf-8", lineterminator="\n")
        usage_tmp.replace(self.usage_path)

    def summary(self, expected_ok: int | None = None) -> None:
        ok = self.frame[self.frame.status == "ok"]
        self.logger.info("Rows by provider and status:\n%s", self.frame.groupby(["provider", "status"]).size().to_string())
        if ok.empty:
            self.logger.warning("No successful answers recorded.")
            return
        truncated = ok["finish_reason"].isin(["length", "MAX_TOKENS"]).sum()
        completed = ok["finish_reason"].isin(["stop", "STOP"]).sum()
        self.logger.info("Successful: %d | truncated: %d | completed: %d", len(ok), truncated, completed)
        for column in ("prompt_tokens", "completion_tokens", "total_tokens"):
            numeric = pd.to_numeric(ok[column], errors="coerce").fillna(0)
            if numeric.sum():
                self.logger.info("%s total: %d", column, int(numeric.sum()))
        if expected_ok is not None:
            if len(ok) == expected_ok:
                self.logger.info("Collection complete: %d answers.", expected_ok)
            else:
                self.logger.warning("Collection incomplete: %d of %d expected answers.", len(ok), expected_ok)


def require_confirmation(path: Path, flag: bool, what: str) -> None:
    if path.exists() and path.stat().st_size > 0 and not flag:
        raise SystemExit(f"{path} already exists ({what}). Pass --confirm-collection to contact the APIs again.")


def provider_specs() -> list[dict[str, str]]:
    return [
        {"provider": "openrouter", "model": nemotron_model(), "suffix": "nemotron"},
        {"provider": "gemini", "model": GEMINI_MODEL, "suffix": "gemini"},
        {"provider": "groq", "model": GROQ_MODEL, "suffix": "qwen"},
    ]


def experiment_id(base: str, suffix: str) -> str:
    return f"{base}_{suffix}_v1"
