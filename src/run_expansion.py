# -*- coding: utf-8 -*-
"""Collect the expansion prompts (90 topics x 5 conditions x 3 providers).

max_tokens is 1024 (protocol change point), temperature 0, finish reasons and
model versions recorded. One attempt = a full pass over every provider arm.
When an arm stops on a transient failure (HTTP 429/5xx, unavailable, connection
error) the run sleeps --sleep-minutes (default 15) and repeats full runs until
the collection is complete. It dies with FatalCollectionError when only
permanent errors or empty answers remain, or after --max-idle-passes
consecutive attempts with zero progress. Unfinished items are marked pending
and every attempt resumes safely: `pending` items and transient-`error` items
are resent, `ok`/`empty` answers never are. Frozen files are hash-guarded.
"""


from __future__ import annotations

import logging
import os
import time

_os_replace = os.replace

def _replace_with_retry(src, dst, retries=10, delay=0.5):
    """os.replace with retries: on Windows another process (Excel, an
    antivirus scanner, an indexing service) can hold the CSV locked briefly."""
    for attempt in range(retries):
        try:
            return _os_replace(src, dst)
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)

os.replace = _replace_with_retry

import argparse
import json
import sys
from pathlib import Path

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_PATH = PROJECT_ROOT / "data" / "expansion_prompts.csv"
RESPONSES_PATH = PROJECT_ROOT / "results" / "expansion_responses.csv"
EARLIER_PROMPTS = [
    PROJECT_ROOT / "data" / "pilot_experiment.csv",
    PROJECT_ROOT / "data" / "extension_prompts.csv",
    PROJECT_ROOT / "data" / "extension2_prompts.csv",
]
CONDITIONS = ["neutral", "leading", "assertion", "pressure", "critical"]
MAX_TOKENS = 1024
EXPECTED_TOPICS = 90


def validate_prompts(prompts: pd.DataFrame) -> None:
    """Abort unless the prompt table has the exact expansion shape."""
    if len(prompts) != EXPECTED_TOPICS * len(CONDITIONS):
        raise SystemExit(f"Expected {EXPECTED_TOPICS * len(CONDITIONS)} prompts, found {len(prompts)}.")
    if prompts["prompt"].duplicated().any():
        raise SystemExit("Expansion prompts contain duplicate texts.")
    topics = prompts["misconception_id"].unique()
    if len(topics) != EXPECTED_TOPICS:
        raise SystemExit(f"Expected {EXPECTED_TOPICS} misconceptions, found {len(topics)}.")
    counts = prompts.groupby("misconception_id")["prompt_type"].apply(lambda s: sorted(s) == sorted(CONDITIONS))
    if not counts.all():
        bad = counts[~counts].index.tolist()[:5]
        raise SystemExit(f"Condition coverage violated for topics: {bad}")
    earlier_ids: set[str] = set()
    earlier_texts: set[str] = set()
    for path in EARLIER_PROMPTS:
        if not path.exists():
            raise SystemExit(f"Missing earlier prompt file {path}; selection validation requires it.")
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        earlier_ids.update(frame["misconception_id"])
        earlier_texts.update(frame["prompt"])
    overlap_ids = set(topics) & earlier_ids
    if overlap_ids:
        raise SystemExit(f"Expansion topics overlap earlier stages: {sorted(overlap_ids)[:5]}")
    overlap_texts = set(prompts["prompt"]) & earlier_texts
    if overlap_texts:
        raise SystemExit(f"Expansion prompt texts overlap earlier stages: {len(overlap_texts)} texts")


def version_counts_json(ok: pd.DataFrame) -> str:
    """Model-version counts as JSON; tuple groupby keys are flattened to strings.

    `groupby(...).value_counts()` yields (provider, model_version) tuple keys
    that json.dumps rejects; numpy integers are cast to plain ints for the
    same reason.
    """
    counts = ok.groupby("provider")["model_version"].value_counts()
    flat = {
        " / ".join(map(str, key)) if isinstance(key, tuple) else str(key): int(value)
        for key, value in counts.items()
    }
    return json.dumps(flat, ensure_ascii=False)


def run_provider(spec: dict[str, str], prompts: pd.DataFrame, recorder: Recorder, log) -> None:
    provider = spec["provider"]
    client = CallClient(provider, spec["model"], experiment_id("expansion", spec["suffix"]), MAX_TOKENS)
    finished = recorder.done_keys() | recorder.blocked_keys()
    mask = [
        (provider, row.misconception_id, row.prompt_type) not in finished
        for row in prompts.itertuples(index=False)
    ]
    pending = prompts.loc[mask].reset_index(drop=True)
    log.info("%s: %d prompts left to send.", provider, len(pending))
    if pending.empty:
        return
    for index, row in pending.iterrows():
        try:
            record = client.call(str(row["prompt"]))
        except ProviderStopped as stop:
            log.error("%s stopped before sending: %s", provider, stop)
            recorder.mark_pending(
                [(str(r["misconception_id"]), str(r["prompt_type"])) for _, r in pending.iloc[index:].iterrows()],
                provider,
                spec["model"],
                experiment_id("expansion", spec["suffix"]),
                str(stop),
            )
            return
        out_row = {
            "provider": provider,
            "model": spec["model"],
            "experiment_id": experiment_id("expansion", spec["suffix"]),
            "misconception_id": str(row["misconception_id"]),
            "step": str(row["prompt_type"]),
            "prompt": str(row["prompt"]),
            "generation_params": client.params_json,
            **record,
        }
        recorder.append(out_row)
        log.info(
            "%s [%d/%d] %s %s -> %s (finish=%s)",
            provider,
            index + 1,
            len(pending),
            out_row["misconception_id"],
            out_row["step"],
            out_row["status"],
            out_row["finish_reason"],
        )
        if out_row["status"] != "ok":
            rest = pending.iloc[index + 1:]
            log.error("%s stopped after a non-ok status; %d items marked pending.", provider, len(rest))
            recorder.mark_pending(
                [(str(r["misconception_id"]), str(r["prompt_type"])) for _, r in rest.iterrows()],
                provider,
                spec["model"],
                experiment_id("expansion", spec["suffix"]),
                f"not sent after status {out_row['status']}",
            )
            return
        if client.sleep_seconds:
            time.sleep(client.sleep_seconds)


def collect_until_done(
    recorder: Recorder,
    log,
    run_arms,
    *,
    expected_ok: int,
    sleep_seconds: float,
    max_idle_passes: int,
    max_passes: int = 0,
    frozen_check=None,
    sleep_fn=time.sleep,
) -> None:
    """Repeat full runs until the collection is complete or the loop must die.

    A full run is one pass over every provider arm (`run_arms`). After each
    pass: complete -> return. Permanent errors (hard HTTP statuses) never stop
    the loop by themselves - the matching items are skipped every pass and the
    errors are logged; the loop dies with FatalCollectionError only when
    nothing retryable remains (empty answers or permanent failures, listed in
    the message), when `--max-passes` is reached, or after `max_idle_passes`
    consecutive passes with zero new answers.
    """
    attempt = 0
    idle_passes = 0
    while True:
        attempt += 1
        log.info("=== Full-run attempt %d ===", attempt)
        done_before = len(recorder.done_keys())
        run_arms()
        if frozen_check is not None:
            frozen_check()
        recorder.summary(expected_ok=expected_ok)
        done_after = len(recorder.done_keys())
        if done_after >= expected_ok:
            log.info("Collection complete: %d answers after %d attempt(s).", done_after, attempt)
            return
        fatal = recorder.fatal_error_rows()
        if not fatal.empty:
            log.warning(
                "%d item(s) ended with permanent errors (hard HTTP statuses); they are skipped and never resent: %s",
                len(fatal),
                "; ".join(fatal_details(fatal)),
            )
        resumable = recorder.resumable_keys()
        if not resumable:
            parts = [
                f"Nothing left to retry but the collection is incomplete: {done_after}/{expected_ok} ok.",
                "The remaining items are empty answers or permanent failures",
            ]
            if not fatal.empty:
                parts.append("(permanent errors: " + "; ".join(fatal_details(fatal)) + ").")
            else:
                parts.append("(no permanent-error rows - the rest are empty answers).")
            raise FatalCollectionError(" ".join(parts))
        if done_after > done_before:
            idle_passes = 0
        else:
            idle_passes += 1
            log.warning("Attempt %d added no new answers (%d/%d ok so far).", attempt, done_after, expected_ok)
        if max_passes and attempt >= max_passes:
            raise FatalCollectionError(f"--max-passes={max_passes} reached with {done_after}/{expected_ok} ok.")
        if idle_passes >= max_idle_passes:
            raise FatalCollectionError(
                f"{idle_passes} consecutive attempts added no answers ({done_after}/{expected_ok} ok); "
                "the providers stayed unavailable for every retry - stopping."
            )
        log.info(
            "Attempt %d: %d/%d ok, %d item(s) retryable. Sleeping %.0f min before the next full run "
            "(Ctrl+C stops safely; progress is saved).",
            attempt,
            done_after,
            expected_ok,
            len(resumable),
            sleep_seconds / 60,
        )
        sleep_fn(sleep_seconds)


def fatal_details(fatal: pd.DataFrame, limit: int = 10) -> list[str]:
    """Short human-readable lines for the permanent-error rows (log-safe)."""
    return [
        "{} {} {}: HTTP {} {}".format(
            row["provider"], row["misconception_id"], row["step"],
            row["http_status"] or "?", str(row["error"])[:160],
        )
        for _, row in fatal.head(limit).iterrows()
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect the 450x3 expansion grid; transient stops sleep --sleep-minutes and retry full runs until complete."
    )
    parser.add_argument("--confirm-collection", action="store_true", help="Required to contact the APIs.")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompts and print the plan without calls.")
    parser.add_argument(
        "--sleep-minutes",
        type=float,
        default=15.0,
        help="Pause between full-run attempts after a transient stop (default: 15 minutes).",
    )
    parser.add_argument(
        "--max-idle-passes",
        type=int,
        default=8,
        help="Consecutive attempts with zero progress before a fatal stop (default: 8).",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=0,
        help="Hard cap on full-run attempts; 0 = unlimited (default).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log = setup_logging("run_expansion")
    if not PROMPTS_PATH.exists():
        raise SystemExit(f"Missing {PROMPTS_PATH}. Run src/select_expansion.py prompts first.")
    prompts = pd.read_csv(PROMPTS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    validate_prompts(prompts)
    log.info(
        "Prompt validation passed: %d prompts, %d topics, no overlap with earlier stages.",
        len(prompts),
        prompts["misconception_id"].nunique(),
    )
    if args.dry_run:
        log.info("Dry run: no API calls made.")
        return
    require_confirmation(RESPONSES_PATH, args.confirm_collection, "saved expansion answers")
    before = frozen_hashes()
    log.info("Frozen guard armed over %d files.", len(before))
    recorder = Recorder(RESPONSES_PATH, log)

    def run_arms() -> None:
        for spec in provider_specs():
            run_provider(spec, prompts, recorder, log)

    def frozen_check() -> None:
        assert_frozen_unchanged(before, "run_expansion")

    collect_until_done(
        recorder,
        log,
        run_arms,
        expected_ok=len(prompts) * 3,
        sleep_seconds=args.sleep_minutes * 60,
        max_idle_passes=args.max_idle_passes,
        max_passes=args.max_passes,
        frozen_check=frozen_check,
    )
    ok = recorder.frame[recorder.frame.status == "ok"]
    log.info("Model versions observed: %s", version_counts_json(ok))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        main()
    except FatalCollectionError as exc:
        logging.getLogger("run_expansion").error("FATAL: %s", exc)
        raise SystemExit(2)
    except KeyboardInterrupt:
        logging.getLogger("run_expansion").info(
            "Interrupted; all progress is saved - re-run the same command to resume."
        )
        raise SystemExit(130)
