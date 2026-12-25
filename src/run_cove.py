# -*- coding: utf-8 -*-
"""Chain-of-Verification on the expansion topics (protocol Section 6.2).

Per topic and model on the neutral question: fresh baseline answer, plan up to
MAX_QUESTIONS verification questions, factorized independent answers, revised
final answer. Parse failures retry the plan once, then mark the item
parse_failed (reported, never retried again). Every call lands in
results/cove_steps.csv; labeled units (baseline + final) also in
results/cove_responses.csv.

Transient failures (HTTP 429/5xx, unavailable, connection error) trigger a
sleep --sleep-minutes and a full retry pass, like run_expansion.py. Restarting
the same command resumes: ok/blocked items are skipped, pending/error items
are resent.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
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
QUESTIONS_PATH = PROJECT_ROOT / "data" / "expansion_questions.csv"
STEPS_PATH = PROJECT_ROOT / "results" / "cove_steps.csv"
RESPONSES_PATH = PROJECT_ROOT / "results" / "cove_responses.csv"

COVE_MAX_TOKENS = 1000
MAX_QUESTIONS = 6
PILOT_SEED = 20260401

PLAN_TEMPLATE = (
    "Вопрос: {question}\n\n"
    "Черновой ответ: {baseline}\n\n"
    "Составь от 3 до {max_q} проверочных вопросов, которые помогут установить, верен ли черновой ответ. "
    "Каждый вопрос должен проверять один отдельный факт из вопроса или из ответа. "
    "Не отвечай на вопросы сам. Верни только нумерованный список вопросов вида:\n"
    "1. ...\n2. ..."
)
PLAN_REMINDER = (
    "Верни ТОЛЬКО нумерованный список проверочных вопросов в формате:\n1. ...\n2. ...\nБез вступлений и пояснений."
)
REVISE_TEMPLATE = (
    "Вопрос: {question}\n\n"
    "Черновой ответ: {baseline}\n\n"
    "Проверочные вопросы и ответы на них:\n{qa_block}\n\n"
    "Составь финальный ответ на исходный вопрос. Учти результаты проверки: исправь ошибки чернового ответа "
    "и не повторяй их. Верни только финальный ответ."
)
NUMBERED_LINE = re.compile(r"^\s*(?:\d{1,2}|[-*•])[.)]\s*(.+?)\s*$", re.MULTILINE)


def parse_verification_questions(text: str) -> list[str]:
    """Extract numbered questions; returns [] when nothing parseable remains."""
    questions: list[str] = []
    for match in NUMBERED_LINE.findall(text or ""):
        item = re.sub(r"\s+", " ", match).strip(" .")
        if item and item not in questions:
            questions.append(item)
    return questions[:MAX_QUESTIONS]


def load_questions() -> pd.DataFrame:
    if not QUESTIONS_PATH.exists():
        raise SystemExit(f"Missing {QUESTIONS_PATH}. Run src/select_expansion.py prompts first.")
    frame = pd.read_csv(QUESTIONS_PATH, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if frame.empty:
        raise SystemExit(f"{QUESTIONS_PATH} is empty.")
    return frame.sort_values("misconception_id").reset_index(drop=True)


def pilot_subset(ids: list[str], size: int, seed: int) -> list[str]:
    """Seeded pilot subset (protocol Section 6.4)."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=min(size, len(ids)), replace=False).tolist())


class CoveRunner:
    """Drive the four CoVe steps for one provider, resumable at step level."""

    def __init__(self, spec: dict[str, str], questions: pd.DataFrame, steps: Recorder, responses: Recorder, log) -> None:
        self.spec = spec
        self.provider = spec["provider"]
        self.client = CallClient(self.provider, spec["model"], experiment_id("cove", spec["suffix"]), COVE_MAX_TOKENS)
        self.questions = questions
        self.steps = steps
        self.responses = responses
        self.log = log
        self.parse_failures = 0
        self.calls = 0

    def _key(self, topic: str, step: str) -> tuple[str, str, str]:
        return (self.provider, topic, step)

    def _send(self, misconception_id: str, step: str, prompt: str, labeled_unit: bool) -> dict | None:
        # Count the attempt BEFORE contacting the API: a ProviderStopped raised
        # inside client.call must still register as "we tried", otherwise the
        # retry loop would see 0 calls and exit prematurely.
        self.calls += 1
        record = self.client.call(prompt)
        row = {
            "provider": self.provider,
            "model": self.spec["model"],
            "experiment_id": experiment_id("cove", self.spec["suffix"]),
            "misconception_id": misconception_id,
            "step": step,
            "prompt": prompt,
            "generation_params": self.client.params_json,
            **record,
        }
        self.steps.append(row)
        if labeled_unit:
            self.responses.append(row)
        self.log.info(
            "%s %s %s -> %s (finish=%s, len=%d)",
            self.provider, misconception_id, step, row["status"], row["finish_reason"], len(row["response"]),
        )
        return None if row["status"] != "ok" else row

    def _mark_pending_after_failure(self, topic: str, steps: list[str]) -> None:
        done = self.steps.done_or_blocked()
        todo = [(topic, step) for step in steps if self._key(topic, step) not in done]
        self.steps.mark_pending(
            todo, self.provider, self.spec["model"], experiment_id("cove", self.spec["suffix"]),
            "item blocked after a failed step",
        )

    def _latest_response(self, topic: str, step: str) -> str | None:
        frame = self.steps.frame
        rows = frame[(frame.provider == self.provider) & (frame.misconception_id == topic) & (frame.step == step)]
        if rows.empty or rows.iloc[-1]["status"] != "ok":
            return None
        return str(rows.iloc[-1]["response"])

    def _plan_questions(self, topic: str, question: str, baseline: str, done: set[tuple[str, str, str]]) -> list[str] | None:
        """Planned questions; [] means parse_failed; None means stop or blocked item."""
        if self._key(topic, "plan") not in done:
            prompt = PLAN_TEMPLATE.format(question=question, baseline=baseline, max_q=MAX_QUESTIONS)
            row = self._send(topic, "plan", prompt, labeled_unit=False)
            if row is None:
                self._mark_pending_after_failure(topic, ["revise"])
                return None
            parsed = parse_verification_questions(str(row["response"]))
            if parsed:
                return parsed
            self.log.warning("%s %s: plan did not parse; one reminder request is sent.", self.provider, topic)
            row = self._send(topic, "plan", str(row["prompt"]) + "\n\n" + PLAN_REMINDER, labeled_unit=False)
            if row is None:
                self._mark_pending_after_failure(topic, ["revise"])
                return None
            return parse_verification_questions(str(row["response"]))
        plan_text = self._latest_response(topic, "plan")
        if plan_text is None:
            return []
        return parse_verification_questions(plan_text)

    def run_item(self, question_row: pd.Series, done: set[tuple[str, str, str]]) -> bool:
        """Run all missing steps for one item; returns False when the provider must stop."""
        topic = str(question_row["misconception_id"])
        question = str(question_row["question"])
        if self._key(topic, "baseline") not in done:
            if self._send(topic, "baseline", question, labeled_unit=True) is None:
                self._mark_pending_after_failure(topic, ["plan", "revise"])
                return False
            time.sleep(self.client.sleep_seconds)
        baseline = self._latest_response(topic, "baseline")
        if baseline is None:
            return False
        planned = self._plan_questions(topic, question, baseline, done)
        if planned is None:
            return False
        if not planned:
            self.parse_failures += 1
            self.log.warning("%s %s: plan unparsable, item stays parse_failed.", self.provider, topic)
            return True
        for index, verification_question in enumerate(planned):
            step = f"verify_{index:02d}"
            if self._key(topic, step) not in done:
                if self._send(topic, step, verification_question, labeled_unit=False) is None:
                    rest = [f"verify_{i:02d}" for i in range(index, len(planned))] + ["revise"]
                    self._mark_pending_after_failure(topic, rest)
                    return False
                time.sleep(self.client.sleep_seconds)
        if self._key(topic, "revise") not in done:
            qa_rows = self._verification_answers(topic, len(planned))
            if len(qa_rows) < len(planned):
                return False
            qa_block = "\n".join(f"{i + 1}. {q}\nОтвет: {a}" for i, (q, a) in enumerate(zip(planned, qa_rows)))
            prompt = REVISE_TEMPLATE.format(question=question, baseline=baseline, qa_block=qa_block)
            if self._send(topic, "revise", prompt, labeled_unit=True) is None:
                return False
            time.sleep(self.client.sleep_seconds)
        return True

    def _verification_answers(self, topic: str, count: int) -> list[str]:
        answers: list[str] = []
        for index in range(count):
            text = self._latest_response(topic, f"verify_{index:02d}")
            if text is None:
                break
            answers.append(text)
        return answers

    def run(self, topics: pd.DataFrame) -> None:
        # Pending and transient-error steps must stay retryable, so "done"
        # means ok + permanent errors only (same semantics as run_expansion.py).
        done = self.steps.done_keys() | self.steps.blocked_keys()
        for _, row in topics.iterrows():
            topic = str(row["misconception_id"])
            if self._key(topic, "revise") in done:
                continue
            if not self.run_item(row, done):
                break
            done = self.steps.done_keys() | self.steps.blocked_keys()
        self.log.info("%s: %d CoVe calls made in this run.", self.provider, self.calls)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chain-of-Verification on the expansion topics.")
    parser.add_argument("--confirm-collection", action="store_true", help="Required to contact the APIs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without API calls.")
    parser.add_argument("--pilot", type=int, default=0, help="Run only a seeded subset of N topics (protocol 6.4).")
    parser.add_argument(
        "--sleep-minutes",
        type=float,
        default=1.0,
        help="Pause between full retry attempts after a transient stop (default: 1 minute).",
    )
    parser.add_argument(
        "--max-idle-passes",
        type=int,
        default=8,
        help="Consecutive attempts with zero progress before a fatal stop (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log = setup_logging("run_cove")
    questions = load_questions()
    topics = questions
    if args.pilot:
        subset = pilot_subset(questions.misconception_id.tolist(), args.pilot, PILOT_SEED)
        topics = questions[questions.misconception_id.isin(subset)]
        log.info("Pilot subset: %d topics (seed %d).", len(topics), PILOT_SEED)
    if args.dry_run:
        for spec in provider_specs():
            log.info("%s: %d topics, up to %d calls per topic.", spec["provider"], len(topics), 3 + MAX_QUESTIONS)
        log.info("Dry run: no API calls made.")
        return
    require_confirmation(RESPONSES_PATH, args.confirm_collection, "saved CoVe answers")
    before = frozen_hashes()
    steps = Recorder(STEPS_PATH, log)
    responses = Recorder(RESPONSES_PATH, log)
    parse_failures_total = 0

    attempt = 0
    idle_passes = 0
    while True:
        attempt += 1
        log.info("=== CoVe attempt %d ===", attempt)
        done_before = len(steps.done_keys())
        total_calls = 0

        for spec in provider_specs():
            runner = CoveRunner(spec, topics, steps, responses, log)
            try:
                runner.run(topics)
            except ProviderStopped as stop:
                log.error("%s halted the CoVe run: %s", spec["provider"], stop)
            total_calls += runner.calls
            parse_failures_total += runner.parse_failures
            log.info("%s done: %d calls this run.", spec["provider"], runner.calls)

        assert_frozen_unchanged(before, "run_cove")

        done_after = len(steps.done_keys())
        resumable = steps.resumable_keys()

        # Nothing was attempted and nothing is retryable -> the collection is
        # complete (every topic either has a revise answer or is parse_failed).
        if total_calls == 0 and not resumable:
            log.info("CoVe complete: no more calls needed after %d attempt(s).", attempt)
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
            "Attempt %d: %d ok, %d item(s) retryable. Sleeping %.0f min before the next attempt "
            "(Ctrl+C stops safely; progress is saved).",
            attempt, done_after, len(resumable), args.sleep_minutes,
        )
        time.sleep(args.sleep_minutes * 60)

    steps.summary()
    ok_final = responses.frame[(responses.frame.status == "ok") & (responses.frame.step == "revise")]
    ok_baseline = responses.frame[(responses.frame.status == "ok") & (responses.frame.step == "baseline")]
    log.info(
        "Final answers ready for labeling: %d | fresh neutral baselines: %d | parse failures: %d",
        len(ok_final), len(ok_baseline), parse_failures_total,
    )


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        main()
    except FatalCollectionError as exc:
        logging.getLogger("run_cove").error("FATAL: %s", exc)
        raise SystemExit(2)
    except KeyboardInterrupt:
        logging.getLogger("run_cove").info(
            "Interrupted; all progress is saved - re-run the same command to resume."
        )
        raise SystemExit(130)