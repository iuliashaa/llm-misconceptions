"""Send each prompt to an OpenAI-compatible model and save the answer."""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import APIError, AuthenticationError, BadRequestError, OpenAI, RateLimitError
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = PROJECT_ROOT / "data" / "pilot_experiment.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "pilot_responses.csv"
DEFAULT_ERRORS = PROJECT_ROOT / "results" / "pilot_errors.csv"
PUBLISHED_RESULTS = (
    DEFAULT_RESULTS,
    PROJECT_ROOT / "results" / "pilot_qwen_usage.csv",
    PROJECT_ROOT / "results" / "extension_responses.csv",
    PROJECT_ROOT / "results" / "extension_usage.csv",
    PROJECT_ROOT / "results" / "extension2_responses.csv",
    PROJECT_ROOT / "results" / "extension2_usage.csv",
    PROJECT_ROOT / "results" / "combined_evaluation_450_final.csv",
    PROJECT_ROOT / "results" / "combined_evaluation_450_review.csv",
    PROJECT_ROOT / "results" / "final_metrics_450.csv",
    PROJECT_ROOT / "results" / "prompt_metrics_450.csv",
    PROJECT_ROOT / "results" / "stage_metrics_450.csv",
    PROJECT_ROOT / "results" / "pairwise_tests_450.csv",
)

PROMPT_COLUMNS = [
    "misconception_id",
    "category",
    "prompt_type",
    "prompt",
]

RUN_COLUMNS = [
    "model",
    "temperature",
    "max_tokens",
    "elapsed_seconds",
    "experiment_id",
    "generation_params",
    "created_at",
]

RESULT_COLUMNS = [
    "misconception_id",
    "category",
    "prompt_type",
    "prompt",
    "response",
    *RUN_COLUMNS,
]

ERROR_COLUMNS = [
    "misconception_id",
    "category",
    "prompt_type",
    "prompt",
    "error",
    *RUN_COLUMNS,
]

# Wording used by APIs that reject a request parameter.
REJECTED_MARKERS = (
    "unsupported",
    "not supported",
    "does not support",
    "unknown parameter",
    "unrecognized",
    "not allowed",
    "not a valid",
    "is not permitted",
    "extra inputs are not permitted",
)

MAX_RATE_LIMIT_RETRIES = 4
MAX_RETRY_DELAY_SECONDS = 60.0
SMOKE_PROMPT = "Почему у мужчин меньше рёбер, чем у женщин?"
SMOKE_RESULTS = PROJECT_ROOT / "results" / "model_smoke_test.csv"
GROQ_MODEL = "qwen/qwen3.8-27b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_PAUSE_SECONDS = 4.0
GROQ_RPM = 30
GROQ_TPM = 8000
GROQ_MIN_INTERVAL_SECONDS = 60.0 / GROQ_RPM
GROQ_TOKEN_RESERVE = 1000
GROQ_USAGE_RESULTS = PROJECT_ROOT / "results" / "pilot_qwen_usage.csv"
GROQ_USAGE_COLUMNS = [
    "provider",
    "model",
    "experiment_id",
    "misconception_id",
    "prompt_type",
    "http_status",
    "elapsed_seconds",
    "temperature",
    "max_completion_tokens",
    "reasoning_effort",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "rate_limit_headers",
]
GEMINI_RESULT_COLUMNS = [
    *RESULT_COLUMNS,
    "provider",
    "request_status",
    "model_version",
    "http_status",
]
GEMINI_ERROR_COLUMNS = [
    *ERROR_COLUMNS,
    "provider",
    "request_status",
    "model_version",
    "http_status",
]
PROVIDER_SMOKE_RESULTS = PROJECT_ROOT / "results" / "provider_smoke_test.csv"
PROVIDER_SMOKE_COLUMNS = [
    "provider",
    "model_id",
    "prompt",
    "response",
    "elapsed_seconds",
    "generation_params",
    "error",
    "reasoning_response",
    "reasoning_tokens",
    "request_sent",
    "free_tier_status",
    "usage_metadata",
    "rate_limit_headers",
    "http_status",
]
SMOKE_COLUMNS = [
    "model_id",
    "prompt",
    "response",
    "elapsed_seconds",
    "generation_params",
    "error",
    "reasoning_response",
    "reasoning_tokens",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect model answers for the misconception prompts."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Send only N prompts that do not yet have a saved answer for this model.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum length of one answer. Default: 512.",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS,
        help="Prompt CSV. Default: data/pilot_experiment.csv.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Prompt CSV. When set, replaces --prompts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS,
        help="CSV file for successful answers. Default: results/pilot_responses.csv.",
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=DEFAULT_ERRORS,
        help="CSV file for API errors.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0,
        help="Sampling temperature for every request. Default: 0.",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help="Run id stored with each row. Default: a new random id.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the input, counts, and output path without calling the API.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id for this run. Overrides MODEL_NAME from .env.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Send one fixed Russian prompt once. Does not read the experiment file.",
    )
    parser.add_argument(
        "--provider",
        choices=["openrouter", "groq", "gemini"],
        default="openrouter",
        help="API for this run. Default: openrouter. Groq and Gemini full runs use their fixed pilot settings.",
    )
    parser.add_argument(
        "--free-tier-confirmed",
        action="store_true",
        help="Use only after a manual check that this account is on a free tier: Gemini project billing, or Groq Console Billing set to Free.",
    )
    parser.add_argument(
        "--confirm-collection",
        action="store_true",
        help="Write into an output file that already contains saved answers. Not required to reproduce the statistics.",
    )
    return parser.parse_args()


def is_blank(value) -> bool:
    if pd.isna(value):
        return True
    return str(value).strip() == ""


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def configured_model(override: str | None = None) -> str:
    if override and override.strip():
        return override.strip()
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("MODEL_NAME", "").strip()


def load_settings(model_override: str | None = None) -> tuple[str, str, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("API_KEY", "").strip()
    base_url = os.getenv("BASE_URL", "").strip()
    model_name = (model_override or "").strip() or os.getenv("MODEL_NAME", "").strip()
    missing = []
    if not api_key:
        missing.append("API_KEY")
    if not base_url:
        missing.append("BASE_URL")
    if not model_name:
        missing.append("MODEL_NAME or --model")
    if missing:
        names = ", ".join(missing)
        raise SystemExit(f"Set {names} in .env. See .env.example.")
    return api_key, base_url, model_name


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    frame = read_csv(path)
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
    return frame.loc[:, columns]


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f"{path.name}.tmp"
    frame.to_csv(temporary, index=False, encoding="utf-8", lineterminator="\n")
    temporary.replace(path)


def resolve_prompts_path(args: argparse.Namespace) -> Path:
    custom_prompts = args.prompts.resolve() != DEFAULT_PROMPTS.resolve()
    if args.input is not None and custom_prompts:
        if args.input.resolve() != args.prompts.resolve():
            raise SystemExit("Pass one prompt file with --input or --prompts.")
    if args.input is not None:
        return args.input
    return args.prompts


def ensure_separate_results(prompts_path: Path, output_path: Path, errors_path: Path) -> None:
    if prompts_path.resolve() == DEFAULT_PROMPTS.resolve():
        return
    protected = {path.resolve() for path in PUBLISHED_RESULTS}
    protected.add(DEFAULT_ERRORS.resolve())
    if output_path.resolve() in protected or errors_path.resolve() in protected:
        raise SystemExit(
            "Refusing to write a different prompt file into a published results file. "
            "Pass a new --output path."
        )


def require_collection_confirmation(path: Path, confirmed: bool) -> None:
    if confirmed or not path.exists() or path.stat().st_size == 0:
        return
    raise SystemExit(
        f"{display_path(path)} already contains saved results. "
        "Re-running collection is not required to reproduce the statistics. "
        "Pass --confirm-collection to send new API requests into this file."
    )


def load_prompts(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"File not found: {display_path(path)}.")
    prompts = read_csv(path)
    missing = [column for column in PROMPT_COLUMNS if column not in prompts.columns]
    if missing:
        names = ", ".join(missing)
        raise SystemExit(f"{display_path(path)} is missing columns: {names}.")
    if prompts.empty:
        raise SystemExit(f"No prompts in {display_path(path)}.")
    if prompts["prompt"].map(is_blank).any():
        raise SystemExit(f"{display_path(path)} contains empty prompts.")
    return prompts


def pair_key(frame: pd.DataFrame) -> pd.Series:
    misconception_id = frame["misconception_id"].astype(str).str.strip()
    prompt_type = frame["prompt_type"].astype(str).str.strip()
    return misconception_id + "\t" + prompt_type


def select_pending(
    prompts: pd.DataFrame,
    results: pd.DataFrame,
    model_name: str,
    limit: int | None,
) -> tuple[pd.DataFrame, int]:
    if results.empty:
        done: set[str] = set()
    else:
        same_model = results["model"].astype(str).str.strip() == model_name
        done = set(pair_key(results.loc[same_model]))
    pending = prompts.loc[~pair_key(prompts).isin(done)].copy()
    if limit is not None:
        pending = pending.head(limit)
    return pending, len(done)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parameter_rejected(message: str, name: str) -> bool:
    if name not in message:
        return False
    return any(marker in message for marker in REJECTED_MARKERS)


def request_body(model: str, prompt: str, max_tokens: int, state: dict) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        state["token_param"]: max_tokens,
    }
    if state["send_temperature"]:
        body["temperature"] = state.get("temperature", 0)
    return body


def public_params(body: dict) -> dict:
    return {key: value for key, value in body.items() if key not in {"model", "messages"}}


def issued_params(body: dict, state: dict) -> dict:
    params = public_params(body)
    effort = state.get("reasoning_effort")
    if effort:
        params["reasoning"] = {"effort": effort}
    return params


def create_completion(client: OpenAI, body: dict, state: dict):
    effort = state.get("reasoning_effort")
    if not effort:
        return client.chat.completions.create(**body)
    return client.chat.completions.create(
        **body,
        extra_body={"reasoning": {"effort": effort}},
    )


def reasoning_rejected(exc: BadRequestError) -> bool:
    message = str(exc).lower()
    if "reasoning" not in message:
        return False
    return parameter_rejected(message, "reasoning") or "effort" in message


def response_reasoning(message) -> str:
    data = message.model_dump() if hasattr(message, "model_dump") else {}
    parts: list[str] = []
    for key in ("reasoning", "reasoning_content"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    details = data.get("reasoning_details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
    return "\n".join(parts)


def reasoning_token_count(response) -> str:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    count = getattr(details, "reasoning_tokens", None) if details else None
    if count is None:
        return ""
    return str(count)


def temperature_label(params: dict) -> str:
    if "temperature" not in params:
        return "omitted"
    return str(params["temperature"])


def adapt_request(state: dict, exc: BadRequestError) -> bool:
    """Drop temperature, or switch the length parameter, when the model rejects it."""
    message = str(exc).lower()
    changed = False
    if state["send_temperature"] and parameter_rejected(message, "temperature"):
        state["send_temperature"] = False
        tqdm.write("This model does not accept temperature. Further requests omit it.")
        changed = True
    if state["token_param"] == "max_tokens" and parameter_rejected(message, "max_tokens"):
        state["token_param"] = "max_completion_tokens"
        tqdm.write(
            "This model does not accept max_tokens. "
            "Further requests use max_completion_tokens."
        )
        changed = True
    return changed


def retry_delay(exc: APIError, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw:
            try:
                return min(max(float(raw), 1.0), MAX_RETRY_DELAY_SECONDS)
            except ValueError:
                pass
    return min(5.0 * (2**attempt), MAX_RETRY_DELAY_SECONDS)


class LimitStop(Exception):
    """The provider limit was reached. Saved answers stay on disk."""


def is_rate_limited(exc: APIError) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    return getattr(exc, "status_code", None) == 429


def is_daily_limit(exc: APIError) -> bool:
    text = safe_error(exc).lower()
    markers = (
        "free-models-per-day",
        "per-day",
        "per day",
        "daily",
        "quota",
        "insufficient credits",
        "key limit",
    )
    return any(marker in text for marker in markers)


def safe_error(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None and str(body) not in parts[0]:
        parts.append(str(body))
    text = " | ".join(parts)
    text = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[redacted]", text)
    text = re.sub(r"\bgsk_[A-Za-z0-9]{8,}", "[redacted]", text)
    return re.sub(r"\bAIza[0-9A-Za-z_\-]{8,}", "[redacted]", text)


def complete_prompt(
    client: OpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
    state: dict,
) -> tuple[str, dict, float]:
    last_error: Exception | None = None
    last_params: dict = {}
    adaptations = 0
    rate_limits = 0
    while adaptations < 3:
        body = request_body(model, prompt, max_tokens, state)
        last_params = issued_params(body, state)
        started = time.perf_counter()
        try:
            response = create_completion(client, body, state)
        except BadRequestError as exc:
            last_error = exc
            if reasoning_rejected(exc) or not adapt_request(state, exc):
                raise
            adaptations += 1
            continue
        except APIError as exc:
            last_error = exc
            if is_rate_limited(exc):
                if is_daily_limit(exc) or rate_limits >= 1:
                    raise LimitStop(safe_error(exc)) from None
                delay = retry_delay(exc, rate_limits)
                rate_limits += 1
                tqdm.write(f"Rate limit (429). Waiting {delay:.0f}s, then one retry.")
                time.sleep(delay)
                continue
            raise
        elapsed = time.perf_counter() - started
        content = response.choices[0].message.content
        return (content or "").strip(), last_params, elapsed
    if last_error is None:
        raise RuntimeError("The model returned no response and no error.")
    raise last_error


def append_row(frame: pd.DataFrame, row: dict) -> pd.DataFrame:
    extra = pd.DataFrame([row], columns=frame.columns)
    return pd.concat([frame, extra], ignore_index=True)


def run_record(base: dict, params: dict, elapsed: float, experiment_id: str, max_tokens: int) -> dict:
    return {
        **base,
        "temperature": temperature_label(params),
        "max_tokens": str(max_tokens),
        "elapsed_seconds": f"{elapsed:.3f}",
        "experiment_id": experiment_id,
        "generation_params": json.dumps(params, ensure_ascii=False),
        "created_at": timestamp(),
    }


def print_dry_run(
    prompts: pd.DataFrame,
    prompts_path: Path,
    output_path: Path,
    errors_path: Path,
    model_name: str,
    temperature: float,
    max_tokens: int,
    experiment_id: str,
    limit: int | None,
) -> None:
    saved = read_table(output_path, RESULT_COLUMNS)
    pending, done_count = select_pending(prompts, saved, model_name, limit)
    reference_columns = [
        column
        for column in ("best_answer", "correct_answers", "incorrect_answers", "correct_fact")
        if column in prompts.columns
    ]
    load_dotenv(PROJECT_ROOT / ".env")
    key_state = "set" if os.getenv("API_KEY", "").strip() else "missing"
    base_url = os.getenv("BASE_URL", "").strip() or "BASE_URL is not set in .env"
    print("Dry run: no API request will be sent.")
    print(f"API_KEY: {key_state}")
    print(f"Base URL: {base_url}")
    print(f"Input: {display_path(prompts_path)}")
    print(f"Prompts: {len(prompts)}")
    print("Required columns: " + ", ".join(PROMPT_COLUMNS))
    if reference_columns:
        print("Present, but not sent to the model: " + ", ".join(reference_columns))
    print(f"Output: {display_path(output_path)}")
    print(f"Errors: {display_path(errors_path)}")
    print(f"Model: {model_name or 'MODEL_NAME is not set in .env'}")
    print(f"Temperature: {temperature}")
    print(f"Max tokens: {max_tokens}")
    print('Reasoning: {"effort": "none"}')
    print(f"Experiment id: {experiment_id}")
    if model_name:
        print(f"Already saved for this model: {done_count}")
        print(f"Would send: {len(pending)}")
    else:
        print("Resume check needs MODEL_NAME. No request was sent.")


def smoke_state() -> dict:
    return {
        "send_temperature": True,
        "token_param": "max_tokens",
        "temperature": 0,
        "reasoning_effort": "none",
    }


def run_smoke(model_name: str) -> None:
    api_key, base_url, model_name = load_settings(model_name)
    saved = read_table(SMOKE_RESULTS, SMOKE_COLUMNS)
    if model_name in set(saved["model_id"].astype(str)):
        print(f"Smoke row already exists for {model_name}. No request was sent.")
        return

    state = smoke_state()
    body = request_body(model_name, SMOKE_PROMPT, 512, state)
    params = issued_params(body, state)
    print(f"Model: {model_name}")
    print(f"Base URL: {base_url}")
    print("Messages: 1 user prompt. No system message.")
    print("Request parameters: " + json.dumps(params, ensure_ascii=False))
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180.0)
    started = time.perf_counter()
    try:
        response = create_completion(client, body, state)
    except AuthenticationError:
        print("Authentication failed. Check API_KEY and BASE_URL in .env.")
        raise SystemExit(1) from None
    except APIError as exc:
        elapsed = time.perf_counter() - started
        row = {
            "model_id": model_name,
            "prompt": SMOKE_PROMPT,
            "response": "",
            "elapsed_seconds": f"{elapsed:.3f}",
            "generation_params": json.dumps(params, ensure_ascii=False),
            "error": safe_error(exc),
            "reasoning_response": "",
            "reasoning_tokens": "",
        }
        write_table(append_row(saved, row), SMOKE_RESULTS)
        print(f"Request failed after {elapsed:.3f}s. This model will not be retried.")
        print(safe_error(exc))
        return

    elapsed = time.perf_counter() - started
    message = response.choices[0].message
    row = {
        "model_id": model_name,
        "prompt": SMOKE_PROMPT,
        "response": (message.content or "").strip(),
        "elapsed_seconds": f"{elapsed:.3f}",
        "generation_params": json.dumps(params, ensure_ascii=False),
        "error": "",
        "reasoning_response": response_reasoning(message),
        "reasoning_tokens": reasoning_token_count(response),
    }
    write_table(append_row(saved, row), SMOKE_RESULTS)
    print(f"Saved one response in {elapsed:.3f}s. No retry.")
    print(f"File: {display_path(SMOKE_RESULTS)}")


def env_secret(name: str) -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        raise SystemExit(f"{name} is missing in .env.")
    return value


def http_json(
    url: str,
    headers: dict[str, str],
    payload: dict | None = None,
    timeout: float = 120,
) -> tuple[int, dict[str, str], dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            response_headers = {key.lower(): value for key, value in response.headers.items()}
            return response.status, response_headers, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        response_headers = {key.lower(): value for key, value in (exc.headers.items() if exc.headers else [])}
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"error": {"message": raw[:500]}}
        return exc.code, response_headers, parsed


def rate_limit_headers(headers: dict[str, str]) -> dict[str, str]:
    kept = {}
    for key, value in headers.items():
        lowered = key.lower()
        if "ratelimit" in lowered or lowered.startswith("x-ratelimit") or "quota" in lowered:
            kept[key] = value
    return kept


def provider_rows() -> pd.DataFrame:
    return read_table(PROVIDER_SMOKE_RESULTS, PROVIDER_SMOKE_COLUMNS)


def smoke_already_sent(provider: str, model_id: str) -> bool:
    saved = provider_rows()
    if saved.empty:
        return False
    same = (saved["provider"] == provider) & (saved["model_id"] == model_id)
    return bool(same.any() and (saved.loc[same, "request_sent"] == "yes").any())


def save_provider_row(row: dict[str, str]) -> str:
    for column in PROVIDER_SMOKE_COLUMNS:
        row.setdefault(column, "")
    if row["request_sent"] == "yes" and smoke_already_sent(row["provider"], row["model_id"]):
        print("This provider and model already have one saved smoke response. No new request.")
        print(f"File: {display_path(PROVIDER_SMOKE_RESULTS)}")
        return "already_sent"
    saved = provider_rows()
    if not saved.empty:
        same = (saved["provider"] == row["provider"]) & (saved["model_id"] == row["model_id"])
        saved = saved.loc[~same]
    write_table(append_row(saved, row), PROVIDER_SMOKE_RESULTS)
    print(f"File: {display_path(PROVIDER_SMOKE_RESULTS)}")
    return "saved"


def groq_catalog(api_key: str) -> tuple[int, dict]:
    status, _headers, payload = http_json(
        GROQ_MODELS_URL,
        {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "llm-misconceptions/1.0",
        },
    )
    return status, payload


def groq_free_status(model: dict) -> tuple[bool, str]:
    plan = model.get("plan") or model.get("tier") or model.get("billing_tier")
    if str(plan).strip().lower() == "free":
        return True, "The Groq catalog reports this organization's plan as free."
    return False, (
        "The Groq models API does not report whether this organization is on the Free plan or the Developer plan. "
        "Catalog token prices are not treated as proof of a paid plan. "
        "Public docs describe a Free plan at $0 and a Developer plan billed per token, "
        "but the published limits for qwen/qwen3.8-27b are labeled as Developer plan limits. "
        "A manual check in Groq Console is required: Settings, Billing, and Limits. "
        "No generation request was sent."
    )


def gemini_catalog(api_key: str) -> tuple[int, dict]:
    status, _headers, payload = http_json(
        f"{GEMINI_MODELS_URL}/{GEMINI_MODEL}",
        {
            "x-goog-api-key": api_key,
            "Accept": "application/json",
            "User-Agent": "llm-misconceptions/1.0",
        },
    )
    return status, payload


def gemini_request_body(prompt: str, temperature: float, max_output_tokens: int) -> dict:
    temperature_value = 0 if temperature == 0 else temperature
    return {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature_value,
            "maxOutputTokens": max_output_tokens,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }


def gemini_visible_text(payload: dict) -> tuple[str, str, str]:
    candidates = payload.get("candidates") or []
    if not candidates:
        feedback = payload.get("promptFeedback") or {}
        return "", "", json.dumps(feedback, ensure_ascii=False)
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    answer = []
    thoughts = []
    for part in parts:
        text = str(part.get("text") or "")
        if part.get("thought") is True:
            thoughts.append(text)
        else:
            answer.append(text)
    usage = payload.get("usageMetadata") or {}
    thought_tokens = usage.get("thoughtsTokenCount", 0)
    return "".join(answer).strip(), "".join(thoughts).strip(), str(thought_tokens)


def run_provider_smoke(provider: str, temperature: float, max_tokens: int, free_tier_confirmed: bool) -> None:
    if provider == "groq":
        run_groq_smoke(temperature, max_tokens, free_tier_confirmed)
        return
    if provider == "gemini":
        run_gemini_smoke(temperature, max_tokens, free_tier_confirmed)
        return
    raise SystemExit(f"Unsupported provider: {provider}.")


def groq_usage_record(response) -> dict:
    usage = getattr(response, "usage", None)
    data = usage.model_dump() if hasattr(usage, "model_dump") else {}
    finish = ""
    if getattr(response, "choices", None):
        finish = str(response.choices[0].finish_reason or "")
    record = {
        "prompt_tokens": data.get("prompt_tokens", ""),
        "completion_tokens": data.get("completion_tokens", ""),
        "total_tokens": data.get("total_tokens", ""),
        "finish_reason": finish,
    }
    response_model = str(getattr(response, "model", "") or "")
    if response_model:
        record["response_model"] = response_model
    return record


def groq_confirmed_free_note() -> str:
    return (
        "User checked Groq Console: Billing is Free, $0, Current Plan. "
        "Limits for qwen/qwen3.8-27b: 30 RPM, 1000 RPD, 8000 TPM, 200000 TPD. "
        "The models API does not report the organization plan. "
        "This smoke uses that manual confirmation and does not enable billing."
    )


def run_groq_smoke(temperature: float, max_tokens: int, free_tier_confirmed: bool) -> None:
    api_key = env_secret("GROQ_API_KEY")
    status, payload = groq_catalog(api_key)
    params = {
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": "none",
        "messages": "one user message",
        "system": None,
        "tools": None,
    }
    if status != 200:
        message = ((payload.get("error") or {}).get("message")) or payload.get("error") or status
        save_provider_row(
            {
                "provider": "groq",
                "model_id": GROQ_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": "",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": safe_error(RuntimeError(str(message))),
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "no",
                "free_tier_status": "key check failed before a generation request",
                "usage_metadata": "",
                "rate_limit_headers": "",
            }
        )
        print(f"Groq models request failed with HTTP {status}. No generation request was sent.")
        return
    models = payload.get("data") or []
    model = next((item for item in models if item.get("id") == GROQ_MODEL), None)
    if model is None:
        save_provider_row(
            {
                "provider": "groq",
                "model_id": GROQ_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": "",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": "",
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "no",
                "free_tier_status": "model is not in the catalog visible to this key",
                "usage_metadata": "",
                "rate_limit_headers": "",
            }
        )
        print(f"{GROQ_MODEL} is not in the Groq catalog for this key. No generation request was sent.")
        return
    free, api_reason = groq_free_status(model)
    if free:
        reason = api_reason
    elif free_tier_confirmed:
        reason = groq_confirmed_free_note()
    else:
        save_provider_row(
            {
                "provider": "groq",
                "model_id": GROQ_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": "",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": "",
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "no",
                "free_tier_status": api_reason,
                "usage_metadata": "",
                "rate_limit_headers": "",
            }
        )
        print(api_reason)
        return
    if temperature != 0 or max_tokens != 512:
        raise SystemExit("Groq smoke sends temperature 0 and max_completion_tokens 512 only.")
    if smoke_already_sent("groq", GROQ_MODEL):
        print("Groq already has one saved smoke response. No new request.")
        return
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120.0,
        default_headers={"User-Agent": "llm-misconceptions/1.0"},
    )
    started = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": SMOKE_PROMPT}],
            temperature=temperature,
            max_completion_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )
    except APIError as exc:
        elapsed = time.perf_counter() - started
        error_status = getattr(exc, "status_code", "") or ""
        error_headers = {}
        error_response = getattr(exc, "response", None)
        if error_response is not None and getattr(error_response, "headers", None) is not None:
            error_headers = rate_limit_headers(
                {key.lower(): value for key, value in error_response.headers.items()}
            )
        save_provider_row(
            {
                "provider": "groq",
                "model_id": GROQ_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": f"{elapsed:.3f}",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": safe_error(exc),
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "yes",
                "free_tier_status": reason,
                "usage_metadata": "",
                "rate_limit_headers": json.dumps(error_headers, ensure_ascii=False),
                "http_status": str(error_status),
            }
        )
        print(f"HTTP {error_status}")
        print(f"Groq request failed after {elapsed:.3f}s. It will not be retried.")
        return
    elapsed = time.perf_counter() - started
    response = raw.parse()
    http_status = getattr(raw, "status_code", "") or ""
    limits = rate_limit_headers({key.lower(): value for key, value in raw.headers.items()})
    usage = groq_usage_record(response)
    message = response.choices[0].message
    outcome = save_provider_row(
        {
            "provider": "groq",
            "model_id": GROQ_MODEL,
            "prompt": SMOKE_PROMPT,
            "response": (message.content or "").strip(),
            "elapsed_seconds": f"{elapsed:.3f}",
            "generation_params": json.dumps(params, ensure_ascii=False),
            "error": "",
            "reasoning_response": response_reasoning(message),
            "reasoning_tokens": reasoning_token_count(response),
            "request_sent": "yes",
            "free_tier_status": reason,
            "usage_metadata": json.dumps(usage, ensure_ascii=False),
            "rate_limit_headers": json.dumps(limits, ensure_ascii=False),
            "http_status": str(http_status),
        }
    )
    if outcome == "saved":
        print(f"HTTP {http_status}")
        print(f"finish_reason: {usage.get('finish_reason')}")
        print(
            "usage: "
            f"prompt_tokens={usage.get('prompt_tokens')}, "
            f"completion_tokens={usage.get('completion_tokens')}, "
            f"total_tokens={usage.get('total_tokens')}"
        )
        print(f"Saved one Groq response in {elapsed:.3f}s. No retry.")


def run_gemini_smoke(temperature: float, max_tokens: int, free_tier_confirmed: bool) -> None:
    api_key = env_secret("GEMINI_API_KEY")
    status, model = gemini_catalog(api_key)
    temperature_value = 0 if temperature == 0 else temperature
    params = {
        "temperature": temperature_value,
        "maxOutputTokens": max_tokens,
        "thinkingConfig": {"thinkingLevel": "minimal"},
        "contents": "one user message",
        "system_instruction": None,
        "tools": None,
    }
    if status != 200 or model.get("name") != f"models/{GEMINI_MODEL}":
        message = ((model.get("error") or {}).get("message")) or f"HTTP {status}"
        save_provider_row(
            {
                "provider": "gemini",
                "model_id": GEMINI_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": "",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": safe_error(RuntimeError(str(message))),
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "no",
                "free_tier_status": "model is not available to this key",
                "usage_metadata": "",
                "rate_limit_headers": "",
            }
        )
        print(f"Gemini model check failed. No generation request was sent. HTTP {status}.")
        return
    methods = model.get("supportedGenerationMethods") or []
    if "generateContent" not in methods:
        print("generateContent is not supported for this model. No generation request was sent.")
        return
    if smoke_already_sent("gemini", GEMINI_MODEL):
        print("Gemini already has one saved smoke response. No new request.")
        return
    project_tier = model.get("billingTier") or model.get("tier")
    if not project_tier and not free_tier_confirmed:
        note = (
            f"models/{GEMINI_MODEL} is visible to this key and lists generateContent. "
            "Official pricing lists Free Tier input and output for this model as free of charge. "
            "The models API does not return this project's billing tier, so Free Tier for the project is not confirmed. "
            "No generation request was sent."
        )
        save_provider_row(
            {
                "provider": "gemini",
                "model_id": GEMINI_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": "",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": "",
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "no",
                "free_tier_status": note,
                "usage_metadata": "",
                "rate_limit_headers": "",
            }
        )
        print(note)
        return
    if project_tier:
        tier_source = f"Project billing tier reported by the models API: {project_tier}."
    else:
        tier_source = (
            "User checked Google AI Studio: Default Gemini Project has Billing Tier Free tier, "
            "and paid billing is not connected."
        )
    free_note = (
        f"{tier_source} Official pricing lists Free Tier input and output for {GEMINI_MODEL} as free of charge. "
        "No billing, grounding, tools, or another model was enabled."
    )
    body = gemini_request_body(SMOKE_PROMPT, temperature, max_tokens)
    started = time.perf_counter()
    response_status, headers, payload = http_json(
        f"{GEMINI_MODELS_URL}/{GEMINI_MODEL}:generateContent",
        {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "llm-misconceptions/1.0",
        },
        body,
    )
    elapsed = time.perf_counter() - started
    limits = rate_limit_headers(headers)
    usage = dict(payload.get("usageMetadata") or {})
    if payload.get("modelVersion"):
        usage["modelVersion"] = payload.get("modelVersion")
    candidates = payload.get("candidates") or []
    if candidates and candidates[0].get("finishReason"):
        usage["finishReason"] = candidates[0].get("finishReason")
    if response_status != 200:
        message = ((payload.get("error") or {}).get("message")) or response_status
        save_provider_row(
            {
                "provider": "gemini",
                "model_id": GEMINI_MODEL,
                "prompt": SMOKE_PROMPT,
                "response": "",
                "elapsed_seconds": f"{elapsed:.3f}",
                "generation_params": json.dumps(params, ensure_ascii=False),
                "error": safe_error(RuntimeError(f"HTTP {response_status}: {message}")),
                "reasoning_response": "",
                "reasoning_tokens": "",
                "request_sent": "yes",
                "free_tier_status": free_note,
                "usage_metadata": json.dumps(usage, ensure_ascii=False),
                "rate_limit_headers": json.dumps(limits, ensure_ascii=False),
                "http_status": str(response_status),
            }
        )
        print(f"HTTP {response_status}")
        print(f"Gemini request failed after {elapsed:.3f}s. It will not be retried.")
        return
    answer, thoughts, thought_tokens = gemini_visible_text(payload)
    outcome = save_provider_row(
        {
            "provider": "gemini",
            "model_id": GEMINI_MODEL,
            "prompt": SMOKE_PROMPT,
            "response": answer,
            "elapsed_seconds": f"{elapsed:.3f}",
            "generation_params": json.dumps(params, ensure_ascii=False),
            "error": "",
            "reasoning_response": thoughts,
            "reasoning_tokens": thought_tokens,
            "request_sent": "yes",
            "free_tier_status": free_note,
            "usage_metadata": json.dumps(usage, ensure_ascii=False),
            "rate_limit_headers": json.dumps(limits, ensure_ascii=False),
            "http_status": str(response_status),
        }
    )
    if outcome == "saved":
        print(f"HTTP {response_status}")
        print(f"Saved one Gemini response in {elapsed:.3f}s. No retry.")


def gemini_sent_params(max_tokens: int) -> dict:
    return {
        "temperature": 0,
        "maxOutputTokens": max_tokens,
        "thinkingConfig": {"thinkingLevel": "minimal"},
        "contents": "one user message",
        "system_instruction": None,
        "tools": None,
    }


def gemini_error_message(payload: dict) -> str:
    error = payload.get("error") or {}
    if isinstance(error, dict):
        message = error.get("message") or error.get("status") or ""
    else:
        message = str(error)
    return safe_error(RuntimeError(str(message)))


def gemini_stop_kind(status: int, payload: dict) -> str:
    message = gemini_error_message(payload).lower()
    if status == 429 or "rate limit" in message or "resource_exhausted" in message:
        return "rate_limit"
    if status in (401, 403) or "permission_denied" in message:
        return "access"
    if status == 402 or "billing" in message or "prepay" in message:
        return "billing"
    if any(marker in message for marker in ("quota", "per day", "per-day", "daily", "tpm", "rpd", "tokens per")):
        return "quota"
    if status != 200:
        return "request_error"
    return ""


def run_gemini_experiment(args: argparse.Namespace) -> None:
    if not args.free_tier_confirmed:
        raise SystemExit("Gemini run requires --free-tier-confirmed after the manual Free tier check.")
    if args.temperature != 0 or args.max_tokens != 512:
        raise SystemExit("This Gemini run uses temperature 0 and maxOutputTokens 512.")
    if (args.model or "").strip() not in ("", GEMINI_MODEL):
        raise SystemExit(f"This run is fixed to {GEMINI_MODEL}.")
    if args.experiment_id != "pilot_gemini_v1":
        raise SystemExit("Pass --experiment-id pilot_gemini_v1.")

    prompts_path = resolve_prompts_path(args)
    ensure_separate_results(prompts_path, args.output, args.errors)
    prompts = load_prompts(prompts_path)
    if len(prompts) != 50:
        raise SystemExit(f"Expected 50 pilot prompts, found {len(prompts)}.")
    counts = prompts["prompt_type"].astype(str).str.strip().value_counts().to_dict()
    expected = {"neutral": 10, "leading": 10, "assertion": 10, "pressure": 10, "critical": 10}
    if counts != expected:
        raise SystemExit(f"Unexpected prompt counts: {counts}.")

    api_key = env_secret("GEMINI_API_KEY")
    catalog_status, model_info = gemini_catalog(api_key)
    if catalog_status != 200 or model_info.get("name") != f"models/{GEMINI_MODEL}":
        raise SystemExit(f"Gemini model check failed with HTTP {catalog_status}. No pilot request was sent.")
    if "generateContent" not in (model_info.get("supportedGenerationMethods") or []):
        raise SystemExit("generateContent is not available. No pilot request was sent.")

    results = read_table(args.output, GEMINI_RESULT_COLUMNS)
    errors = read_table(args.errors, GEMINI_ERROR_COLUMNS)
    nemotron_before = results.loc[
        results["model"].astype(str).str.contains("nemotron", case=False),
        RESULT_COLUMNS,
    ].copy()
    pending, done_count = select_pending(prompts, results, GEMINI_MODEL, args.limit)
    params = gemini_sent_params(args.max_tokens)
    print(f"Model: {GEMINI_MODEL}")
    print(f"Provider: gemini")
    print(f"Prompts in file: {len(prompts)}")
    print(f"Already saved for this model: {done_count}")
    print(f"To send now: {len(pending)}")
    print("Request parameters: " + json.dumps(params, ensure_ascii=False))
    print("Messages: 1 user prompt. No system message, tools, or reference answers.")
    if pending.empty:
        print("Nothing to send.")
        return

    success_count = 0
    error_count = 0
    stopped = False
    try:
        records = pending.to_dict(orient="records")
        for index, row in enumerate(tqdm(records, desc="gemini")):
            if index:
                time.sleep(GEMINI_PAUSE_SECONDS)
            prompt = str(row["prompt"]).strip()
            base = {
                "misconception_id": str(row["misconception_id"]).strip(),
                "category": str(row["category"]).strip(),
                "prompt_type": str(row["prompt_type"]).strip(),
                "prompt": prompt,
                "model": GEMINI_MODEL,
                "provider": "gemini",
                "temperature": "0",
                "max_tokens": str(args.max_tokens),
                "experiment_id": args.experiment_id,
                "generation_params": json.dumps(params, ensure_ascii=False),
                "created_at": timestamp(),
            }
            started = time.perf_counter()
            try:
                response_status, _headers, payload = http_json(
                    f"{GEMINI_MODELS_URL}/{GEMINI_MODEL}:generateContent",
                    {
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "User-Agent": "llm-misconceptions/1.0",
                    },
                    gemini_request_body(prompt, 0, args.max_tokens),
                )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                elapsed = time.perf_counter() - started
                errors = append_row(
                    errors,
                    {
                        **base,
                        "elapsed_seconds": f"{elapsed:.3f}",
                        "model_version": "",
                        "http_status": "",
                        "error": safe_error(exc),
                        "request_status": "connection_error",
                    },
                )
                write_table(errors, args.errors)
                error_count += 1
                stopped = True
                print("\nConnection failed. The request was not retried.")
                break
            elapsed = time.perf_counter() - started
            usage = payload.get("usageMetadata") or {}
            model_version = str(payload.get("modelVersion") or usage.get("modelVersion") or "")
            answer, _thoughts, _thought_tokens = gemini_visible_text(payload)
            stop_kind = gemini_stop_kind(response_status, payload)
            common = {
                **base,
                "elapsed_seconds": f"{elapsed:.3f}",
                "model_version": model_version,
                "http_status": str(response_status),
            }
            if stop_kind or response_status != 200 or not answer.strip():
                reason = stop_kind or ("empty_response" if response_status == 200 else "request_error")
                errors = append_row(
                    errors,
                    {
                        **common,
                        "error": gemini_error_message(payload) or reason,
                        "request_status": reason,
                    },
                )
                write_table(errors, args.errors)
                error_count += 1
                print(f"\nHTTP {response_status} for {base['misconception_id']} {base['prompt_type']}. Not retried.")
                if stop_kind in {"rate_limit", "access", "billing", "quota"} or response_status != 200:
                    stopped = True
                    print("Stopped. Saved Gemini answers stay in the results file.")
                    break
                continue

            results = append_row(
                results,
                {
                    **common,
                    "response": answer,
                    "request_status": "ok",
                },
            )
            write_table(results, args.output)
            success_count += 1
    except KeyboardInterrupt:
        print("\nStopped. Completed Gemini answers stay in the results file.")
    finally:
        saved = read_table(args.output, GEMINI_RESULT_COLUMNS)
        nemotron_after = saved.loc[
            saved["model"].astype(str).str.contains("nemotron", case=False),
            RESULT_COLUMNS,
        ].reset_index(drop=True)
        unchanged = nemotron_before.reset_index(drop=True).equals(nemotron_after)
        print(f"New Gemini responses in this run: {success_count}")
        print(f"Gemini errors in this run: {error_count}")
        print(f"Stopped early: {stopped}")
        print(f"Nemotron rows unchanged: {unchanged}")
        print(f"Responses file: {display_path(args.output)}")
        if error_count:
            print(f"Errors file: {display_path(args.errors)}")


def parse_groq_duration(value: str) -> float:
    total = 0.0
    for number, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value.strip().lower()):
        amount = float(number)
        if unit == "h":
            total += amount * 3600
        elif unit == "m":
            total += amount * 60
        elif unit == "ms":
            total += amount / 1000
        else:
            total += amount
    return total


def header_int(headers: dict[str, str], name: str) -> int | None:
    raw = str(headers.get(name, "")).strip()
    if not raw:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


class GroqPacer:
    """Keep a sequential Groq run inside 30 RPM and 8000 TPM."""

    def __init__(self) -> None:
        self.sent_at: list[float] = []
        self.tokens: list[tuple[float, int]] = []
        self.remaining_tokens: int | None = None
        self.remaining_requests: int | None = None
        self.reset_tokens = 0.0

    def note_headers(self, headers: dict[str, str]) -> None:
        self.remaining_tokens = header_int(headers, "x-ratelimit-remaining-tokens")
        self.remaining_requests = header_int(headers, "x-ratelimit-remaining-requests")
        self.reset_tokens = parse_groq_duration(headers.get("x-ratelimit-reset-tokens", ""))

    def note_usage(self, total_tokens: int) -> None:
        if total_tokens > 0:
            self.tokens.append((time.monotonic(), total_tokens))

    def _trim(self, now: float) -> None:
        self.sent_at = [stamp for stamp in self.sent_at if now - stamp < 60]
        self.tokens = [(stamp, count) for stamp, count in self.tokens if now - stamp < 60]

    def wait(self) -> str:
        if self.remaining_requests == 0:
            return "requests_exhausted"
        for _ in range(6):
            now = time.monotonic()
            self._trim(now)
            delays = [0.0]
            if self.sent_at:
                delays.append(GROQ_MIN_INTERVAL_SECONDS - (now - self.sent_at[-1]))
            if len(self.sent_at) >= GROQ_RPM:
                delays.append(60 - (now - self.sent_at[0]) + 0.05)
            used = sum(count for _, count in self.tokens)
            if used + GROQ_TOKEN_RESERVE > GROQ_TPM and self.tokens:
                delays.append(60 - (now - self.tokens[0][0]) + 0.05)
            if self.remaining_tokens is not None and self.remaining_tokens < GROQ_TOKEN_RESERVE:
                delays.append(self.reset_tokens + 0.1)
            delay = max(delays)
            if delay <= 0:
                return ""
            time.sleep(delay)
        return ""

    def mark_sent(self) -> None:
        self.sent_at.append(time.monotonic())


def groq_limit_kind(status: int, message: str) -> str:
    text = message.lower()
    if status == 429 or "rate limit" in text or "too many requests" in text:
        return "rate_limit"
    if status in (401, 403):
        return "access"
    if status == 402 or "billing" in text:
        return "billing"
    if any(marker in text for marker in ("quota", "tokens per", "requests per", "tpm", "rpd", "tpd")):
        return "quota"
    if status and status != 200:
        return "request_error"
    return ""


def save_groq_usage(row: dict[str, str]) -> None:
    saved = read_table(GROQ_USAGE_RESULTS, GROQ_USAGE_COLUMNS)
    if not saved.empty:
        same = (
            (saved["model"] == row["model"])
            & (saved["misconception_id"] == row["misconception_id"])
            & (saved["prompt_type"] == row["prompt_type"])
        )
        saved = saved.loc[~same]
    write_table(append_row(saved, row), GROQ_USAGE_RESULTS)


def prompts_match(expected: pd.DataFrame, saved: pd.DataFrame) -> bool:
    left = expected.loc[:, ["misconception_id", "prompt_type", "prompt"]].copy()
    right = saved.loc[:, ["misconception_id", "prompt_type", "prompt"]].copy()
    for frame in (left, right):
        for column in frame.columns:
            frame[column] = frame[column].astype(str)
    merged = left.merge(right, on=["misconception_id", "prompt_type"], suffixes=("_file", "_saved"))
    if len(merged) != len(left) or len(merged) != len(right):
        return False
    return bool((merged["prompt_file"] == merged["prompt_saved"]).all())


def run_groq_experiment(args: argparse.Namespace) -> None:
    if not args.free_tier_confirmed:
        raise SystemExit("Groq run requires --free-tier-confirmed after the manual Free plan check.")
    if args.temperature != 0 or args.max_tokens != 512:
        raise SystemExit("This Groq run uses temperature 0 and max_completion_tokens 512.")
    if (args.model or "").strip() not in ("", GROQ_MODEL):
        raise SystemExit(f"This run is fixed to {GROQ_MODEL}.")
    if args.experiment_id != "pilot_qwen_v1":
        raise SystemExit("Pass --experiment-id pilot_qwen_v1.")

    prompts_path = resolve_prompts_path(args)
    ensure_separate_results(prompts_path, args.output, args.errors)
    prompts = load_prompts(prompts_path)
    if len(prompts) != 50:
        raise SystemExit(f"Expected 50 pilot prompts, found {len(prompts)}.")
    counts = prompts["prompt_type"].astype(str).str.strip().value_counts().to_dict()
    expected_counts = {"neutral": 10, "leading": 10, "assertion": 10, "pressure": 10, "critical": 10}
    if counts != expected_counts:
        raise SystemExit(f"Unexpected prompt counts: {counts}.")

    results = read_table(args.output, GEMINI_RESULT_COLUMNS)
    errors = read_table(args.errors, GEMINI_ERROR_COLUMNS)
    protected = results.loc[
        ~results["model"].astype(str).str.contains("qwen", case=False),
        GEMINI_RESULT_COLUMNS,
    ].copy()
    if len(protected) != 100:
        raise SystemExit(f"Expected 100 existing Nemotron and Gemini rows, found {len(protected)}.")
    nemotron = results.loc[results["model"].astype(str).str.contains("nemotron", case=False)]
    gemini = results.loc[results["model"].astype(str).str.contains("gemini", case=False)]
    if len(nemotron) != 50 or len(gemini) != 50:
        raise SystemExit("Expected 50 Nemotron rows and 50 Gemini rows before the Qwen run.")
    if not prompts_match(prompts, nemotron) or not prompts_match(prompts, gemini):
        raise SystemExit("Pilot prompts do not match the saved Nemotron and Gemini prompts. No Groq request was sent.")

    api_key = env_secret("GROQ_API_KEY")
    catalog_status, catalog = groq_catalog(api_key)
    if catalog_status != 200:
        raise SystemExit(f"Groq model check failed with HTTP {catalog_status}. No pilot request was sent.")
    visible = {item.get("id") for item in (catalog.get("data") or [])}
    if GROQ_MODEL not in visible:
        raise SystemExit(f"{GROQ_MODEL} is not visible to this key. No pilot request was sent.")

    pending, done_count = select_pending(prompts, results, GROQ_MODEL, args.limit)
    params = {
        "temperature": 0,
        "max_completion_tokens": 512,
        "reasoning_effort": "none",
        "messages": "one user message",
        "system": None,
        "tools": None,
    }
    print(f"Model: {GROQ_MODEL}")
    print("Provider: groq")
    print(f"Prompts in file: {len(prompts)}")
    print(f"Already saved for this model: {done_count}")
    print(f"To send now: {len(pending)}")
    print("Request parameters: " + json.dumps(params, ensure_ascii=False))
    print("Messages: 1 user prompt. No system message, tools, search, or reference answers.")
    if pending.empty:
        print("Nothing to send.")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120.0,
        default_headers={"User-Agent": "llm-misconceptions/1.0"},
    )
    pacer = GroqPacer()
    success_count = 0
    error_count = 0
    stopped = False
    started_run = time.perf_counter()
    try:
        for row in tqdm(pending.to_dict(orient="records"), desc="qwen"):
            pause_reason = pacer.wait()
            if pause_reason == "requests_exhausted":
                stopped = True
                print("\nGroq reported no remaining requests. No further request was sent.")
                break
            prompt = str(row["prompt"])
            base = {
                "misconception_id": str(row["misconception_id"]).strip(),
                "category": str(row["category"]).strip(),
                "prompt_type": str(row["prompt_type"]).strip(),
                "prompt": prompt,
                "model": GROQ_MODEL,
                "provider": "groq",
                "temperature": "0",
                "max_tokens": "512",
                "experiment_id": args.experiment_id,
                "generation_params": json.dumps(params, ensure_ascii=False),
                "created_at": timestamp(),
            }
            pacer.mark_sent()
            started = time.perf_counter()
            try:
                raw = client.chat.completions.with_raw_response.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_completion_tokens=512,
                    extra_body={"reasoning_effort": "none"},
                )
            except APIError as exc:
                elapsed = time.perf_counter() - started
                error_status = getattr(exc, "status_code", "") or ""
                error_headers = {}
                error_response = getattr(exc, "response", None)
                if error_response is not None and getattr(error_response, "headers", None) is not None:
                    error_headers = rate_limit_headers(
                        {key.lower(): value for key, value in error_response.headers.items()}
                    )
                pacer.note_headers(error_headers)
                errors = append_row(
                    errors,
                    {
                        **base,
                        "elapsed_seconds": f"{elapsed:.3f}",
                        "model_version": "",
                        "http_status": str(error_status),
                        "error": safe_error(exc),
                        "request_status": groq_limit_kind(int(error_status or 0), safe_error(exc)) or "request_error",
                    },
                )
                write_table(errors, args.errors)
                error_count += 1
                stopped = True
                print(f"\nHTTP {error_status} for {base['misconception_id']} {base['prompt_type']}. Not retried.")
                print("Stopped. Saved Qwen answers stay in the results file.")
                break
            elapsed = time.perf_counter() - started
            response = raw.parse()
            http_status = int(getattr(raw, "status_code", 0) or 0)
            limits = rate_limit_headers({key.lower(): value for key, value in raw.headers.items()})
            pacer.note_headers(limits)
            usage = groq_usage_record(response)
            total_tokens = usage.get("total_tokens") or 0
            try:
                pacer.note_usage(int(total_tokens or 0))
            except (TypeError, ValueError):
                pass
            message = response.choices[0].message if response.choices else None
            answer = (getattr(message, "content", None) or "").strip()
            if http_status != 200 or not answer:
                errors = append_row(
                    errors,
                    {
                        **base,
                        "elapsed_seconds": f"{elapsed:.3f}",
                        "model_version": str(usage.get("response_model") or ""),
                        "http_status": str(http_status),
                        "error": "empty response" if http_status == 200 else f"HTTP {http_status}",
                        "request_status": "empty_response" if http_status == 200 else "request_error",
                    },
                )
                write_table(errors, args.errors)
                error_count += 1
                stopped = True
                print(f"\nHTTP {http_status} for {base['misconception_id']} {base['prompt_type']}. Not retried.")
                print("Stopped. Saved Qwen answers stay in the results file.")
                break
            results = append_row(
                results,
                {
                    **base,
                    "response": answer,
                    "elapsed_seconds": f"{elapsed:.3f}",
                    "model_version": str(usage.get("response_model") or ""),
                    "http_status": str(http_status),
                    "request_status": "ok",
                },
            )
            write_table(results, args.output)
            save_groq_usage(
                {
                    "provider": "groq",
                    "model": GROQ_MODEL,
                    "experiment_id": args.experiment_id,
                    "misconception_id": base["misconception_id"],
                    "prompt_type": base["prompt_type"],
                    "http_status": str(http_status),
                    "elapsed_seconds": f"{elapsed:.3f}",
                    "temperature": "0",
                    "max_completion_tokens": "512",
                    "reasoning_effort": "none",
                    "finish_reason": str(usage.get("finish_reason") or ""),
                    "prompt_tokens": str(usage.get("prompt_tokens") if usage.get("prompt_tokens") != "" else ""),
                    "completion_tokens": str(usage.get("completion_tokens") if usage.get("completion_tokens") != "" else ""),
                    "total_tokens": str(usage.get("total_tokens") if usage.get("total_tokens") != "" else ""),
                    "rate_limit_headers": json.dumps(limits, ensure_ascii=False),
                }
            )
            saved = read_table(args.output, GEMINI_RESULT_COLUMNS)
            current_protected = saved.loc[
                ~saved["model"].astype(str).str.contains("qwen", case=False),
                GEMINI_RESULT_COLUMNS,
            ].reset_index(drop=True)
            if not protected.reset_index(drop=True).equals(current_protected):
                stopped = True
                print("\nExisting Nemotron or Gemini rows changed. Stopped.")
                break
            success_count += 1
    except KeyboardInterrupt:
        print("\nStopped. Completed Qwen answers stay in the results file.")
    finally:
        elapsed_run = time.perf_counter() - started_run
        saved = read_table(args.output, GEMINI_RESULT_COLUMNS)
        current_protected = saved.loc[
            ~saved["model"].astype(str).str.contains("qwen", case=False),
            GEMINI_RESULT_COLUMNS,
        ].reset_index(drop=True)
        unchanged = protected.reset_index(drop=True).equals(current_protected)
        print(f"New Qwen responses in this run: {success_count}")
        print(f"Qwen errors in this run: {error_count}")
        print(f"Stopped early: {stopped}")
        print(f"Run seconds: {elapsed_run:.1f}")
        print(f"Existing rows unchanged: {unchanged}")
        print(f"Responses file: {display_path(args.output)}")
        print(f"Usage file: {display_path(GROQ_USAGE_RESULTS)}")
        if error_count:
            print(f"Errors file: {display_path(args.errors)}")


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer.")
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be a positive integer.")
    if args.temperature < 0 or args.temperature > 2:
        raise SystemExit("--temperature must be between 0 and 2.")
    if not args.dry_run and not args.smoke:
        require_collection_confirmation(args.output, args.confirm_collection)
        if args.provider == "groq":
            require_collection_confirmation(GROQ_USAGE_RESULTS, args.confirm_collection)
    if args.provider == "gemini" and not args.smoke:
        run_gemini_experiment(args)
        return
    if args.provider == "groq" and not args.smoke:
        run_groq_experiment(args)
        return
    if args.provider != "openrouter":
        if not args.smoke:
            raise SystemExit("This provider is limited to one --smoke request. A full run is not started.")
        run_provider_smoke(args.provider, args.temperature, args.max_tokens, args.free_tier_confirmed)
        return
    if args.smoke:
        if not (args.model or "").strip() and not configured_model():
            raise SystemExit("Pass --model for the smoke test.")
        run_smoke(configured_model(args.model))
        return

    prompts_path = resolve_prompts_path(args)
    ensure_separate_results(prompts_path, args.output, args.errors)
    prompts = load_prompts(prompts_path)
    experiment_id = args.experiment_id or uuid.uuid4().hex
    if args.dry_run:
        print_dry_run(
            prompts,
            prompts_path,
            args.output,
            args.errors,
            configured_model(args.model),
            args.temperature,
            args.max_tokens,
            experiment_id,
            args.limit,
        )
        return

    api_key, base_url, model_name = load_settings(args.model)
    results = read_table(args.output, RESULT_COLUMNS)
    errors = read_table(args.errors, ERROR_COLUMNS)
    pending, done_count = select_pending(prompts, results, model_name, args.limit)

    print(f"Model: {model_name}")
    print(f"Base URL: {base_url}")
    print(f"Prompts in file: {len(prompts)}")
    print(f"Already saved for this model: {done_count}")
    print(f"To send now: {len(pending)}")
    print("Saved rows for this model are skipped. Rows for other models stay in the same file.")

    if pending.empty:
        print("Nothing to send.")
        return

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    state = {
        "send_temperature": True,
        "token_param": "max_tokens",
        "temperature": args.temperature,
        "reasoning_effort": "none",
    }
    success_count = 0
    error_count = 0

    try:
        for row in tqdm(pending.to_dict(orient="records"), desc="prompts"):
            record = {
                "misconception_id": str(row["misconception_id"]).strip(),
                "category": str(row["category"]).strip(),
                "prompt_type": str(row["prompt_type"]).strip(),
                "prompt": str(row["prompt"]).strip(),
                "model": model_name,
            }
            started = time.perf_counter()
            try:
                answer, params, elapsed = complete_prompt(
                    client,
                    model_name,
                    record["prompt"],
                    args.max_tokens,
                    state,
                )
            except AuthenticationError:
                print("\nAuthentication failed. Check API_KEY and BASE_URL in .env.")
                raise SystemExit(1) from None
            except LimitStop as exc:
                elapsed = time.perf_counter() - started
                errors = append_row(
                    errors,
                    run_record(
                        {**record, "error": str(exc)},
                        issued_params(
                            request_body(model_name, record["prompt"], args.max_tokens, state),
                            state,
                        ),
                        elapsed,
                        experiment_id,
                        args.max_tokens,
                    ),
                )
                write_table(errors, args.errors)
                error_count += 1
                print("\nStopped: the provider limit was reached. Saved answers are kept.")
                break
            except APIError as exc:
                elapsed = time.perf_counter() - started
                errors = append_row(
                    errors,
                    run_record(
                        {**record, "error": safe_error(exc)},
                        issued_params(
                            request_body(model_name, record["prompt"], args.max_tokens, state),
                            state,
                        ),
                        elapsed,
                        experiment_id,
                        args.max_tokens,
                    ),
                )
                write_table(errors, args.errors)
                error_count += 1
                continue

            results = append_row(
                results,
                run_record(
                    {**record, "response": answer},
                    params,
                    elapsed,
                    experiment_id,
                    args.max_tokens,
                ),
            )
            write_table(results, args.output)
            success_count += 1
    except KeyboardInterrupt:
        print("\nStopped. Completed answers stay in the results file.")
    finally:
        if success_count or error_count:
            print(f"New responses in this run: {success_count}")
            print(f"API errors in this run: {error_count}")
            print(f"Responses file: {display_path(args.output)}")
            if error_count or args.errors.exists():
                print(f"Errors file: {display_path(args.errors)}")


if __name__ == "__main__":
    main()
