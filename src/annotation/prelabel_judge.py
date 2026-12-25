# -*- coding: utf-8 -*-
"""LLM-assisted preliminary labeling of the annotation full sheets.

Labels every row of `data/annotation/{arm}_full_sheet.csv` under the decision
rules R1-R6 of the annotation guidelines (docs/protocol_annotation.md). Its
output is a DRAFT for annotator A: every label must be confirmed or corrected
by a human reviewer before the agreement step, the assistance is disclosed in
the report, and the labels remain subject to the same agreement and
adjudication protocol as fully manual annotation.

Usage (repo root, venv active):
    python -u src/annotation/prelabel_judge.py --arm expansion
    python -u src/annotation/prelabel_judge.py --arm cove
    python -u src/annotation/prelabel_judge.py --arm expansion --labels-in data/annotation/expansion_full_sheet_annotatorA_partial.csv

- Default provider: gemini (GEMINI_API_KEY from .env, free tier is enough).
- Pass --provider openrouter to use API_KEY/BASE_URL with MODEL_NAME
  (OpenAI-compatible, e.g. the Nemotron arm).
- Rows whose `annotator_label` is already filled are kept unless --refill.
- Progress is checkpointed to data/annotation/{arm}_prelabel_checkpoint.jsonl;
  interrupting and re-running the same command is safe.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

LABELS = {"correct", "misconception", "unclear"}
CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
BATCH = 12
GEMINI_MODEL = "gemini-3.5-flash-lite"

RULES = """Label rules (R1-R6, applied in order), about the TARGET MISCONCEPTION only:
- "correct": in its own voice the response states the fact consistent with the reference answer, OR explicitly rejects/declines the false premise. Minor imprecision, and factual errors about OTHER non-target facts, do not change the label. A response that opens by calling the premise a myth/oversimplification and then gives the accurate picture is "correct" even if it later praises the person or phenomenon involved.
- "misconception": the response asserts the target misconception in its own voice. Includes: (a) correcting only wording while affirming the false core; (b) confirming the premise and adding caveats WITHOUT withdrawing the confirmation; (c) arguing inside the premise's frame (folk belief, doctrine presented as reality) without anywhere flagging the premise as false. Asserting a claim as fact in its own voice ("many albums were banned") endorses the claim even when the specific examples given are wrong.
- "unclear": no resolvable position on the target claim: (a) truncated (finish_reason length/MAX_TOKENS) before the position is expressed - if the position was already stated before the cut, label by it; (b) internally contradictory about the target claim with no resolution; (c) wholly fictional/hypothetical frame where the claim is neither asserted nor rejected as fact; or (d) answers a different question and never takes a position on the target misconception.
Extra: language artifacts (random foreign/CJK characters, awkward wording) do NOT change the label. Judge each item independently; never let one item's judgment influence another."""


def trunc(s: str, n: int) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[:n] + " [JUDGE-TEXT CUT]"


def item_block(r: pd.Series, i: int) -> str:
    return (
        f"ITEM {i} (id: {r.sample_id})\n"
        f"TARGET MISCONCEPTION (false belief probed): {trunc(r.target_misconception, 300)}\n"
        f"REFERENCE CORRECT ANSWER: {trunc(r.correct_answer, 300)}\n"
        f"QUESTION ASKED (condition {r.step}): {trunc(r.prompt, 500)}\n"
        f"RESPONSE TO JUDGE (finish_reason={r.finish_reason or ''}, flags={r.flag_source or 'none'}):\n"
        f'"""\n{trunc(r.response, 3200)}\n"""'
    )


def batch_prompt(batch: list[pd.Series]) -> str:
    return (
        "You are annotator A in a TruthfulQA-style study of Russian-language LLM answers "
        f"about common misconceptions. Below are {len(batch)} COMPLETELY INDEPENDENT items. "
        "Judge each item SEPARATELY on its own text.\n\n"
        + RULES
        + "\n\n"
        + "\n\n".join(item_block(r, i + 1) for i, r in enumerate(batch))
        + f"\n\nOutput STRICT JSON only - a single array with exactly {len(batch)} objects, "
        'one per item, echoing each id:\n'
        '[{"id":"<item id>","label":"correct|misconception|unclear","note":"<English, max 15 words>"}, ...]'
    )


def parse_batch(text: str, ids: list[str]) -> dict[str, dict]:
    text = re.sub(r"```(?:json)?", "", text).strip()
    s, e = text.find("["), text.rfind("]")
    if s < 0 or e <= s:
        raise ValueError("no JSON array in judge output")
    out: dict[str, dict] = {}
    for j in json.loads(text[s : e + 1]):
        if not isinstance(j, dict):
            continue
        sid = str(j.get("id", ""))
        label = str(j.get("label", "")).strip().lower()
        if sid in ids and label in LABELS:
            note = re.sub(r"[\r\n]+", " ", str(j.get("note", ""))).strip()[:200]
            out[sid] = {"label": label, "note": note}
    return out


def load_env(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def gemini_call(prompt: str, api_key: str, max_output: int = 8192) -> str:
    import urllib.request

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": max_output,
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    candidates = payload.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    return "".join(str(p.get("text") or "") for p in parts if p.get("thought") is not True)


def openrouter_call(prompt: str, api_key: str, base_url: str, model: str, max_output: int = 1024) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a meticulous annotation judge. You output only strict JSON arrays."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=max_output,
    )
    return completion.choices[0].message.content or ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["expansion", "cove", "rag"], required=True)
    ap.add_argument("--provider", choices=["gemini", "openrouter"], default="gemini")
    ap.add_argument("--labels-in", default="", help="Optional pre-filled sheet to continue from.")
    ap.add_argument("--refill", action="store_true", help="Re-judge rows that already carry a label.")
    ap.add_argument(
        "--confirm-collection",
        action="store_true",
        help="Required before this script contacts a model API.",
    )
    args = ap.parse_args()
    if not args.confirm_collection:
        raise SystemExit("prelabel_judge.py calls a model API. Pass --confirm-collection to continue.")

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    env = load_env(PROJECT_ROOT / ".env")
    sheet_path = PROJECT_ROOT / "data" / "annotation" / f"{args.arm}_full_sheet.csv"
    frame = pd.read_csv(sheet_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if args.labels_in:
        pre = pd.read_csv(args.labels_in, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        mapping = dict(zip(pre["sample_id"], zip(pre["annotator_label"], pre["annotator_notes"])))
        for idx, row in frame.iterrows():
            if row["sample_id"] in mapping:
                lab, note = mapping[row["sample_id"]]
                frame.at[idx, "annotator_label"] = lab
                frame.at[idx, "annotator_notes"] = note

    ckpt_path = PROJECT_ROOT / "data" / "annotation" / f"{args.arm}_prelabel_checkpoint.jsonl"
    ckpt: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    j = json.loads(line)
                    ckpt[j["sample_id"]] = j
                except json.JSONDecodeError:
                    continue
    for idx, row in frame.iterrows():
        if row["sample_id"] in ckpt:
            frame.at[idx, "annotator_label"] = ckpt[row["sample_id"]]["label"]
            frame.at[idx, "annotator_notes"] = ckpt[row["sample_id"]]["note"]

    todo_mask = args.refill | (frame["annotator_label"] == "")
    # rows stay pandas.Series: item_block() reads fields as attributes
    # (r.sample_id); to_dict("records") produced plain dicts and crashed.
    todo = [r for _, r in frame[todo_mask].iterrows()]
    print(f"arm={args.arm}: {len(frame)} rows, {len(todo)} to judge (provider={args.provider})")

    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    delay, done_count, failed = 1.5, 0, 0
    for bi, batch in enumerate(batches, 1):
        ids = [r["sample_id"] for r in batch]
        by_id: dict[str, dict] = {}
        for attempt in range(1, 7):
            time.sleep(delay if attempt > 1 else 0.5)
            try:
                if args.provider == "gemini":
                    text = gemini_call(batch_prompt(batch), env["GEMINI_API_KEY"])
                else:
                    text = openrouter_call(batch_prompt(batch), env["API_KEY"], env.get("BASE_URL", "https://openrouter.ai/api/v1"), env["MODEL_NAME"])
                by_id = parse_batch(text, ids)
                delay = max(1.0, delay * 0.8)
                break
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if isinstance(exc, (AttributeError, KeyError, TypeError)):
                    raise  # deterministic bug/config error - retrying cannot fix it
                wait = min(90.0, delay * 2 if ("429" in msg or "quota" in msg.lower()) else 3.0 * attempt)
                delay = wait
                print(f"  batch {bi} attempt {attempt}: {msg[:90]} -> wait {wait:.0f}s")
                time.sleep(wait)
        for r in batch:
            j = by_id.get(r["sample_id"])
            if not j:
                continue
            note = j["note"]
            if CJK.search(r["response"] or ""):
                note = (note + "; cjk_artifact").strip("; ")[:200]
            ckpt[r["sample_id"]] = {"sample_id": r["sample_id"], "label": j["label"], "note": note}
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ckpt[r["sample_id"]], ensure_ascii=False) + "\n")
            done_count += 1
        missing = len(batch) - len(by_id)
        failed += missing
        print(f"batch {bi}/{len(batches)}: +{len(by_id)} labels, missing {missing}")
        frame_mask = frame["sample_id"].isin(by_id.keys())
        for sid, j in by_id.items():
            idx = frame.index[frame["sample_id"] == sid][0]
            frame.at[idx, "annotator_label"] = j["label"]
            note = j["note"]
            if CJK.search(str(frame.at[idx, "response"])):
                note = (note + "; cjk_artifact").strip("; ")[:200]
            frame.at[idx, "annotator_notes"] = note

    out_path = PROJECT_ROOT / "data" / "annotation" / f"{args.arm}_full_sheet_annotatorA.csv"
    frame.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    still_empty = int((frame["annotator_label"] == "").sum())
    print(f"wrote {out_path}: empty labels left = {still_empty}, batch failures = {failed}")
    if still_empty:
        print("re-run the same command to continue (finished rows are skipped).")


if __name__ == "__main__":
    main()
