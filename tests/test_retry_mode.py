# -*- coding: utf-8 -*-
"""Offline tests for the full-run retry mode. No API keys, no network.

Run from the repository root:  python -u tests/test_retry_mode.py
Covers: the "Model versions observed" crash fix (tuple keys), the
transient/permanent error classification, the latest-row resume semantics of
the Recorder, and every stop condition of collect_until_done (complete,
transient stop then recovery, permanent errors skipped until nothing is left,
empty answers only, idle guard, --max-passes). The retry loop is driven with a
scripted fake arm runner and an injected sleep function; the recorder works on
temporary CSVs. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="retry_mode_"))
shutil.copytree(REPO, TMP, ignore=shutil.ignore_patterns("__pycache__", ".venv", "*.pyc", "logs", ".git"), dirs_exist_ok=True)
sys.path.insert(0, str(TMP / "src"))

import collection_lib  # noqa: E402
import run_expansion  # noqa: E402
from collection_lib import FatalCollectionError, Recorder, is_transient_error_row  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" - {detail}" if detail and not condition else ""))


def expect_fatal(name: str, func, *args, **kwargs) -> str:
    try:
        func(*args, **kwargs)
    except FatalCollectionError as exc:
        check(name, True)
        return str(exc)
    except Exception as exc:  # noqa: BLE001
        check(name, False, f"unexpected {type(exc).__name__}: {exc}")
        return ""
    check(name, False, "no FatalCollectionError raised")
    return ""


logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="%(levelname)s %(message)s")
LOG = logging.getLogger("retry_mode_tests")


def row(provider: str, mid: str, step: str, status: str, http_status: str = "", error: str = "") -> dict:
    base = {
        "provider": provider,
        "model": f"model-{provider}",
        "experiment_id": "exp",
        "misconception_id": mid,
        "step": step,
        "prompt": "p",
        "response": "answer" if status == "ok" else "",
        "status": status,
        "duration": "0.1",
        "finish_reason": "stop" if status == "ok" else "",
        "generation_params": "",
        "http_status": http_status,
        "model_version": f"ver-{provider}",
        "prompt_tokens": "10" if status == "ok" else "",
        "completion_tokens": "20" if status == "ok" else "",
        "total_tokens": "30" if status == "ok" else "",
        "rate_limit_headers": "",
        "error": error,
        "created_at": "2026-12-23T00:00:00+00:00",
    }
    return base


def append_rows(recorder: Recorder, rows: list[dict]) -> None:
    for item in rows:
        recorder.append(item)


# ---------------------------------------------------------------- 1. crash fix
print("== 1. version_counts_json (the TypeError crash fix) ==")
ok_frame = pd.DataFrame(
    [row("gemini", "t1", "neutral", "ok"), row("gemini", "t2", "neutral", "ok"), row("groq", "t1", "neutral", "ok")]
)
payload = run_expansion.version_counts_json(ok_frame)
check("version_counts_json returns a str", isinstance(payload, str))
try:
    parsed = json.loads(payload)
    check("version_counts_json output parses as JSON", isinstance(parsed, dict))
except Exception as exc:  # noqa: BLE001
    parsed = {}
    check("version_counts_json output parses as JSON", False, str(exc))
check(
    "tuple keys flattened to 'provider / version'",
    parsed == {"gemini / ver-gemini": 2, "groq / ver-groq": 1},
    payload,
)
check("values are plain ints (json-serializable)", all(isinstance(v, int) for v in parsed.values()), payload)

multi = pd.DataFrame([row("gemini", "t1", "neutral", "ok"), row("groq", "t1", "neutral", "ok")])
multi.loc[multi.provider == "groq", "model_version"] = "other-version"
parsed_multi = json.loads(run_expansion.version_counts_json(multi))
check("two (provider, version) pairs -> two keys", len(parsed_multi) == 2, str(parsed_multi))

# ---------------------------------------------------------- 2. transient rows
print("== 2. is_transient_error_row classification ==")
transient_cases = {
    "429": True, "500": True, "502": True, "503": True, "504": True,
    "408": True, "521": True, "524": True, "": True,
    "400": False, "401": False, "402": False, "403": False, "404": False, "422": False,
}
for http_status, expected in transient_cases.items():
    got = is_transient_error_row({"status": "error", "http_status": http_status, "error": "x"})
    check(f"error/http {http_status or '(empty)'} -> {expected}", got == expected)
for status in ("ok", "pending", "empty"):
    got = is_transient_error_row({"status": status, "http_status": "503", "error": ""})
    check(f"status={status} -> not transient", got is False)

# ------------------------------------------------------- 3. Recorder key states
print("== 3. Recorder latest-row resume semantics ==")
rec_path = TMP / "results" / "retry_states.csv"
rec_path.parent.mkdir(exist_ok=True)
if rec_path.exists():
    rec_path.unlink()
rec = Recorder(rec_path, LOG)
append_rows(
    rec,
    [
        row("gemini", "A", "neutral", "ok"),                        # done
        row("gemini", "B", "neutral", "error", "503", "HTTP 503"),  # transient -> resumable
        row("gemini", "C", "neutral", "error", "401", "bad key"),   # permanent -> blocked + fatal
        row("gemini", "D", "neutral", "pending"),                   # pending -> resumable
        row("gemini", "E", "neutral", "empty", "200"),              # empty -> blocked, not fatal
        row("groq", "F", "neutral", "pending"),                     # then ok: latest wins -> done
        row("groq", "F", "neutral", "ok"),
        row("groq", "G", "neutral", "error", "429", "limit"),       # then pending: latest wins -> resumable
        row("groq", "G", "neutral", "pending"),
        row("groq", "H", "neutral", "error", "503", "HTTP 503"),    # two transient errors in history
        row("groq", "H", "neutral", "error", "500", "HTTP 500"),
    ],
)
check("done_keys = latest ok", rec.done_keys() == {("gemini", "A", "neutral"), ("groq", "F", "neutral")}, str(rec.done_keys()))
check(
    "resumable_keys = pending + transient-error latest",
    rec.resumable_keys()
    == {("gemini", "B", "neutral"), ("gemini", "D", "neutral"), ("groq", "G", "neutral"), ("groq", "H", "neutral")},
    str(rec.resumable_keys()),
)
check(
    "blocked_keys = empty + permanent-error latest",
    rec.blocked_keys() == {("gemini", "C", "neutral"), ("gemini", "E", "neutral")},
    str(rec.blocked_keys()),
)
fatal = rec.fatal_error_rows()
check("fatal_error_rows = only the 401 row", len(fatal) == 1 and fatal.iloc[0]["http_status"] == "401", str(fatal[["provider", "http_status"]].to_dict()))
check(
    "done | blocked | resumable partition all keys",
    not (rec.done_keys() & rec.resumable_keys())
    and not (rec.done_keys() & rec.blocked_keys())
    and not (rec.resumable_keys() & rec.blocked_keys()),
)
reloaded = Recorder(rec_path, LOG)
check(
    "classification survives reload from disk",
    reloaded.done_keys() == rec.done_keys() and reloaded.resumable_keys() == rec.resumable_keys(),
)
check("legacy done_or_blocked still blocks every non-pending row", ("gemini", "B", "neutral") in reloaded.done_or_blocked())
empty_rec = Recorder(TMP / "results" / "retry_empty.csv", LOG)
check(
    "empty recorder: all key sets empty",
    not empty_rec.done_keys() and not empty_rec.resumable_keys() and not empty_rec.blocked_keys() and empty_rec.fatal_error_rows().empty,
)

# ------------------------------------------------- 4. collect_until_done loops
print("== 4. collect_until_done stop conditions ==")


class LoopCase:
    """Drives collect_until_done with a scripted fake arm runner.

    The script simulates what run_provider guarantees: after every pass every
    expected key has at least one row (unsent items are marked pending).
    """

    def __init__(self, name: str, script, expected_ok: int, **kwargs):
        self.name = name
        self.script = script  # callable(attempt, recorder) -> None
        self.expected_ok = expected_ok
        self.attempts = 0
        self.sleeps: list[float] = []
        self.loop_path = TMP / "results" / "loop_case.csv"
        if self.loop_path.exists():
            self.loop_path.unlink()
        self.recorder = Recorder(self.loop_path, LOG)
        self.kwargs = kwargs

    def run(self) -> None:
        def arms() -> None:
            self.attempts += 1
            self.script(self.attempts, self.recorder)

        run_expansion.collect_until_done(
            self.recorder,
            LOG,
            arms,
            expected_ok=self.expected_ok,
            sleep_seconds=self.kwargs.pop("sleep_seconds", 900.0),
            max_idle_passes=self.kwargs.pop("max_idle_passes", 8),
            sleep_fn=self.sleeps.append,
            **self.kwargs,
        )


def complete_all(attempt: int, recorder: Recorder) -> None:
    append_rows(recorder, [row("gemini", "t1", "neutral", "ok"), row("groq", "t1", "neutral", "ok")])


case = LoopCase("complete on first attempt", complete_all, expected_ok=2)
case.run()
check("complete: returns with no sleep", case.attempts == 1 and not case.sleeps, f"attempts={case.attempts} sleeps={case.sleeps}")


def transient_then_recover(attempt: int, recorder: Recorder) -> None:
    if attempt == 1:
        append_rows(recorder, [row("gemini", "t1", "neutral", "ok")])
        append_rows(recorder, [row("groq", "t1", "neutral", "error", "503", "HTTP 503")])
        recorder.mark_pending([("t2", "neutral")], "groq", "m", "exp", "not sent after status error")
    else:
        append_rows(recorder, [row("groq", "t1", "neutral", "ok"), row("groq", "t2", "neutral", "ok")])


case = LoopCase("transient stop then recovery", transient_then_recover, expected_ok=3)
case.run()
check("recovery: finished after 2 attempts", case.attempts == 2, f"attempts={case.attempts}")
check("recovery: slept exactly once between attempts", case.sleeps == [900.0], str(case.sleeps))


def permanent_error(attempt: int, recorder: Recorder) -> None:
    """A 401 item is skipped (never resent); the rest still gets collected."""
    if attempt == 1:
        append_rows(recorder, [row("gemini", "t1", "neutral", "error", "401", "invalid key")])
        append_rows(recorder, [row("groq", "t1", "neutral", "ok")])
        recorder.mark_pending([("t2", "neutral")], "groq", "m", "exp", "not sent")
    else:
        append_rows(recorder, [row("groq", "t2", "neutral", "ok")])


case = LoopCase("permanent error skipped, then die when nothing is left", permanent_error, expected_ok=3)
message = expect_fatal("permanent error -> loop keeps collecting, dies at the end", case.run)
check("fatal message reports incomplete state", "Nothing left to retry" in message and "2/3 ok" in message, message[:160])
check("fatal message lists the 401 item", "401" in message and "gemini" in message, message[:160])
check("fatal: retried the resumable item before dying", case.attempts == 2, f"attempts={case.attempts}")


def only_empties(attempt: int, recorder: Recorder) -> None:
    if attempt == 1:
        append_rows(recorder, [row("gemini", "t1", "neutral", "empty", "200"), row("groq", "t1", "neutral", "ok")])
        recorder.mark_pending([("t2", "neutral")], "gemini", "m", "exp", "not sent")
    else:
        append_rows(recorder, [row("gemini", "t2", "neutral", "ok")])


case = LoopCase("empty answers never retried", only_empties, expected_ok=3)
message = expect_fatal("empties-only leftover -> FatalCollectionError", case.run)
check("fatal message reports incomplete with empties", "Nothing left to retry" in message and "2/3 ok" in message, message[:160])
check("empties: exactly one extra attempt was made", case.attempts == 2, f"attempts={case.attempts}")


def never_progress(attempt: int, recorder: Recorder) -> None:
    recorder.mark_pending([("t1", "neutral")], "gemini", "m", "exp", "stopped before sending")


case = LoopCase("idle guard", never_progress, expected_ok=2, max_idle_passes=3)
message = expect_fatal("idle guard -> FatalCollectionError", case.run)
check("idle message counts consecutive attempts", "3 consecutive attempts" in message, message[:120])
check("idle: slept between the no-progress attempts", len(case.sleeps) == 2, str(case.sleeps))


def never_progress_two(attempt: int, recorder: Recorder) -> None:
    recorder.mark_pending([("t1", "neutral")], "gemini", "m", "exp", "stopped")


case = LoopCase("max-passes cap", never_progress_two, expected_ok=2, max_passes=2)
message = expect_fatal("--max-passes cap -> FatalCollectionError", case.run)
check("max-passes message reports the cap", "--max-passes=2" in message, message[:120])
check("max-passes: exactly 2 attempts", case.attempts == 2, f"attempts={case.attempts}")


def progress_but_slow(attempt: int, recorder: Recorder) -> None:
    append_rows(recorder, [row("gemini", f"t{attempt}", "neutral", "ok")])
    recorder.mark_pending([("t1", "neutral")], "groq", "m", "exp", "stopped")


case = LoopCase("idle guard ignores progress", progress_but_slow, expected_ok=10, max_idle_passes=3, max_passes=4)
message = expect_fatal("progress resets the idle counter", case.run)
check("progress kept the loop alive until --max-passes", "--max-passes=4" in message and case.attempts == 4, message[:120])
check("progress: slept between every pair of attempts", len(case.sleeps) == 3, str(case.sleeps))

# frozen_check failure must propagate as SystemExit (guard behavior unchanged)
print("== 5. frozen guard wiring ==")
guard_calls = []


def bad_guard() -> None:
    guard_calls.append(1)
    raise SystemExit("frozen files changed during the run")


loop_path = TMP / "results" / "loop_guard.csv"
recorder = Recorder(loop_path, LOG)
try:
    run_expansion.collect_until_done(
        recorder,
        LOG,
        lambda: append_rows(recorder, [row("gemini", "t1", "neutral", "ok")]),
        expected_ok=2,
        sleep_seconds=1.0,
        max_idle_passes=8,
        frozen_check=bad_guard,
        sleep_fn=lambda s: None,
    )
    check("frozen guard raises through the loop", False, "no SystemExit")
except SystemExit as exc:
    check("frozen guard raises through the loop", "frozen files changed" in str(exc) and len(guard_calls) == 1, str(exc))

# CLI surface
print("== 6. CLI arguments ==")
args = run_expansion.parse_args([])
check(
    "defaults: sleep 15 min, idle 8, passes unlimited",
    args.sleep_minutes == 15.0 and args.max_idle_passes == 8 and args.max_passes == 0,
    str(args),
)
args = run_expansion.parse_args(["--sleep-minutes", "5", "--max-idle-passes", "3", "--max-passes", "10", "--confirm-collection"])
check("flags parse", args.sleep_minutes == 5.0 and args.max_idle_passes == 3 and args.max_passes == 10 and args.confirm_collection)

passed = sum(1 for _, ok, _ in RESULTS if ok)
failed = [(n, d) for n, ok, d in RESULTS if not ok]
print(f"\n{passed}/{len(RESULTS)} checks passed.")
if failed:
    print("FAILED:")
    for name, detail in failed:
        print(f"  - {name}: {detail}")
    sys.exit(1)
print("ALL RETRY-MODE TESTS PASSED")
