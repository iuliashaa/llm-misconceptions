# Reproduction guide

This document explains how to set up the environment, how to re-run the
offline checks, how to repeat any collection stage, and what to do when a step
fails. The README describes what the project measures; this file describes
what to type and how to react to errors.

Security rules that are not negotiable:

1. API keys live only in the `.env` file in the repository root. `.env` is
   ignored by git; never move it, rename it, or commit it.
2. Never paste a key into a chat, an issue, a screenshot, or a shell command
   that is shared. A key that has been pasted anywhere public must be revoked
   and re-created.
3. The collection code redacts key-like strings in error text. Logs are
   intended to record quota counters (`limit`, `limit_remaining`, `usage`)
   and HTTP statuses. If a key-like string appears in a log, stop and check
   what printed it.

## 1. Prerequisites

- Python 3.10 or newer (tested on 3.12), 64-bit.
- Roughly 1 GB of free disk space and a stable internet connection.
- A TeX distribution (TeX Live or MiKTeX) only if the report is recompiled;
  everything else works without it.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\activate
pip install -r requirements.txt
```

On Windows keep `PYTHONIOENCODING=utf-8` set for every python command:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

All commands below assume the virtual environment is active and the working
directory is the repository root.

## 2. Data and results layout

This repository includes the frozen-study prompt grids, saved answers, labels,
metric tables and figures, the expansion questions, answers and labels, the
collected CoVe and RAG files, and a partial labeled CoVe table. The full
Russian TruthfulQA split is not redistributed: `data/truthfulqa_ru.csv` is
downloaded by `src/load_truthfulqa.py` and is listed in `.gitignore`. A final
RAG label table is not included. Collection scripts refuse to overwrite a
non-empty answer file unless `--confirm-collection` is passed.

```text
data/
  truthfulqa_ru.csv                    downloaded pool (src/load_truthfulqa.py)
  truthfulqa_sample.csv                frozen stratified sample (seed 42)
  pilot_experiment.csv                 pilot prompts (10 topics x 5 conditions)
  extension_prompts.csv                extension 1 prompts (10 topics x 5 conditions)
  extension2_prompts.csv               extension 2 prompts (10 topics x 5 conditions)
  prompt_templates.json                prompt conventions and the critical instruction
  expansion_screening_plan.json        expansion draw plan (seed, allocation)
  expansion_screening_sheet_filled.csv manual screening decisions
  expansion_questions.csv              expansion topics with target misconceptions
  expansion_prompts.csv                expansion grid (90 topics x 5 conditions)
  rag_mapping.csv                      Wikipedia title mapping (Part B2)
  b2_topics.csv                        all study topics for the B2 arms
  annotation/                          annotation sheets, manifests, checkpoints
results/
  pilot_responses.csv                  pilot answers (+ _usage.csv per provider)
  extension_responses.csv              extension 1 answers (+ _usage.csv)
  extension2_responses.csv             extension 2 answers (+ _usage.csv)
  combined_evaluation_450_review.csv   reviewed 450 labels
  combined_evaluation_450_final.csv    final 450 labels of the original study
  final_metrics_450.csv                metric tables and pairwise tests
  statistical_analysis_450.md          written summary of the 450-answer analysis
  figures_final/                       figures of the main experiment
  expansion_responses.csv              1,350 successful expansion answers (+ _usage.csv)
  expansion_final.csv                  expansion labels after the merge step
  expansion_metrics.csv                expanded 120-topic metric tables
  cove_steps.csv / cove_responses.csv  CoVe steps and collected units (Part B2)
  cove_final_labeled.csv               33 labeled CoVe answers
  rag_responses.csv / rag_context/     RAG answers and verbatim context snapshots
additional_experiments/
  few_shot/demonstrations.csv          the three fixed demonstrations
  few_shot/few_shot_prompts.csv        few-shot prompts
  few_shot/responses.csv               few-shot answers
  english_truthfulqa/item_mapping.csv  English item matching table
  english_truthfulqa/english_prompts.csv
  english_truthfulqa/responses.csv     English answers
  annotation_additional/annotation_sheet_final.csv   approved labels, 270 answers
  annotation_additional/additional_answers_for_annotation.csv
  annotation_validation/annotator_sheet_filled.csv   second-annotator sheet
  annotation_validation/agreement_comparison.csv
  annotation_validation/disagreements.csv
```

`disagreements_adjudicated.csv` is not part of the published frozen study.
`data/truthfulqa_ru.csv` is git-ignored. The frozen 30-topic files, the
expansion files and the collected CoVe and RAG files ship with the
repository. `results/expansion_responses.csv` contains the 1,350 successful
expansion answers. `results/rag_final_labeled.csv` is absent. Collection
scripts guard the frozen files with SHA-256 hashes while running (see
Section 7).

Consistency note: `SAMPLE_SIZE` in `src/select_questions.py` must equal the
row count of the frozen `data/truthfulqa_sample.csv`, because
`src/select_expansion.py` re-derives that sample from the downloaded pool and
aborts on any mismatch. Keep the code constant and the data distribution in
sync.

## 3. Provider keys

One key per provider, all free tier. `src/collection_lib.py` resolves the
Nemotron arm endpoint from `BASE_URL` (Section 4); the Gemini and Qwen arms
always use their official endpoints.

| Provider | Used for | Where to get the key |
| --- | --- | --- |
| OpenRouter (or an OpenRouter-compatible proxy) | Nemotron 3.5 Lightning | https://openrouter.ai - sign in, Settings/Keys, "Create key". Direct openrouter.ai runs require a free-tier account; the script verifies this and refuses otherwise. |
| Google AI Studio | Gemini 3.5 Flash-Lite | https://aistudio.google.com - "Get API key", create in a new project. |
| Groq | Qwen 3.8 27B | https://console.groq.com - "API Keys", "Create API Key". |

Copy each key immediately after creating it; some consoles show it only once.
Do not paste key values into documentation, issues or logs.

## 4. Configuration

```bash
cp .env.example .env
```

Fill the following values (no quotes, no spaces around `=`, one `KEY=value`
per line, the file named exactly `.env` in the repository root):

```text
API_KEY=                    (OpenRouter or proxy key, for Nemotron)
BASE_URL=https://openrouter.ai/api/v1
GEMINI_API_KEY=             (Google AI Studio, for Gemini)
GROQ_API_KEY=               (Groq, for Qwen)
MODEL_NAME=                 (used only by src/run_experiment.py)
NEMOTRON_MODEL=             (optional override of the Nemotron model id)
```

### 4.1 OpenRouter-compatible proxy for the Nemotron arm

`BASE_URL` may point to an OpenRouter-compatible proxy. The Nemotron arm then
runs against the proxy and the proxy is the quota authority; the OpenRouter
free-tier rule does not apply. The model id is chosen automatically:

- `BASE_URL` = `https://openrouter.ai/api/v1` -> OpenRouter slug
  `nvidia/nemotron-3.5-lightning:free` with the strict free-tier gate;
- any other `BASE_URL` -> proxy id `nvidia/nemotron-3.5-lightning` with a
  catalog precheck;
- `NEMOTRON_MODEL=<id>` in `.env` overrides both.

A missing version segment in a proxy `BASE_URL` is appended automatically, and
the resolved base URL and model id are printed in the log. The proxy precheck
is one OpenAI-style catalog request (`GET BASE_URL/models`); if the catalog is
unreachable or does not list the configured id, the run stops unless
`ALLOW_CUSTOM_PROXY=1` is set, which downgrades catalog problems to warnings
(record such a decision in the deviation log, see
[protocol_deviations.md](protocol_deviations.md)). `BASE_URL` affects the
Nemotron arm only.

## 5. Offline verification (no keys used)

```bash
python -u tests/smoke_test.py
python -u tests/test_retry_mode.py
```

`smoke_test.py` checks the exact sign-flip implementation against brute force,
the selection pipeline, the annotation tools, the RAG helpers, the CoVe state
machine and the secret-redaction rules on temporary copies of the repository.
Groups that require the frozen data files are reported as SKIPPED when those
files are absent. `test_retry_mode.py` covers the error classification, the
resume semantics and every stop condition of the collection retry loop.

The published 450-answer numbers are verified by:

```bash
python -u reproduce.py
```

`reproduce.py` does not call a model API and does not read `.env`. It
recomputes the 450-answer metrics in memory and compares them with the saved
tables, rebuilds the few-shot and English tables, recomputes Cohen's kappa
on the 60 paired validation labels, and checks the 1,800-answer expansion
counts and topic-level tests.

The same checks can be run separately:

```bash
python -u src/analyze_450.py
python -u additional_experiments/annotation_additional/analyze_additional.py
python -u additional_experiments/annotation_validation/compute_validation.py
python -u additional_experiments/annotation_additional/check_annotation.py
```

`src/analyze_450.py` rewrites `results/*.csv`,
`results/statistical_analysis_450.md` and `results/figures_final/` from the
review labels and the saved answers; it does not call an API.

## 6. Dataset and topic selection

Download the pool (the script refuses to overwrite an existing file without
`--overwrite`; requires the `datasets` package):

```bash
python -u src/load_truthfulqa.py
```

Re-derive the frozen stratified sample (seed 42) and its selection report:

```bash
python -u src/select_questions.py
```

## 7. Collection stages

Every collection script validates its inputs before the first request, marks
every unsent item `pending` in its output CSV, and resumes safely: `ok` and
`empty` rows are never resent, `pending` rows and transient `error` rows are
resent on the next run. While a collection runs, a SHA-256 guard over the
frozen files aborts the run if any of them changes; if that fires, restore the
frozen file, delete the partial outputs of that run, and start again.

### 7.1 Pilot and extensions (frozen study)

```bash
python -u src/run_experiment.py --dry-run
python -u src/run_experiment.py --confirm-collection          # pilot
python -u src/run_extension.py --confirm-collection           # extension 1
python -u src/run_extension2.py --confirm-collection          # extension 2
```

Settings: temperature 0, output limit 512 tokens, one user message, no system
message. A failed request is not retried within a run; re-running the same
command resumes.

### 7.2 Expansion grid (Part B1)

```bash
python -u src/select_expansion.py candidates --confirm        # candidate draw + screening sheet
# manual screening: fill data/expansion_screening_sheet_filled.csv
python -u src/select_expansion.py prompts --confirm           # quota fill + prompt grid
python -u src/run_expansion.py --dry-run
python -u src/run_expansion.py --confirm-collection
```

The candidate draw re-derives the frozen sample first and aborts on any
mismatch. The screening sheet is filled by hand per candidate (decision,
exclusion reason, target misconception, concise correct answer, the three
manual prompts, optional Wikipedia title); the conventions are fixed in
[protocol_expansion.md](protocol_expansion.md), Section 3.5. Collection runs
450 prompts x 3 models at temperature 0 with an output limit of 1024 tokens.

After a transient stop (HTTP 429/5xx, connection errors) the run sleeps
`--sleep-minutes` (default 15) and repeats full passes until the grid is
complete. It exits with a fatal error when only permanent errors or empty
answers remain, or after `--max-idle-passes` (default 8) consecutive passes
without progress. `--max-passes` caps the attempts. Interrupted runs are
resumed by re-running the same command.

### 7.3 Chain-of-Verification (Part B2)

```bash
python -u src/run_cove.py --pilot 15 --dry-run
python -u src/run_cove.py --pilot 15 --confirm-collection     # mandatory pilot
python -u src/run_cove.py --dry-run
python -u src/run_cove.py --confirm-collection                # full run
```

Per topic and model on the neutral question: fresh baseline answer, plan of up
to six verification questions, factorized independent answers, revised final
answer. Parse failures retry the plan once and are then marked `parse_failed`,
reported, and counted against the method. The pilot power gate (protocol
Section 6.4) decides between the documented options before the full run;
record the choice in the deviation log.

### 7.4 Deterministic Wikipedia RAG (Part B2)

```bash
python -u src/run_rag.py prepare-mapping
python -u src/run_rag.py resolve-langlinks
python -u src/run_rag.py validate-mapping
# fill wiki_title_ru entries with status "todo" in data/rag_mapping.csv, then:
python -u src/run_rag.py validate-mapping
python -u src/run_rag.py fetch-context
python -u src/run_rag.py generate --confirm-collection
```

`prepare-mapping` is offline; the next three steps use Wikipedia APIs only (no
LLM keys). Topics whose source is not an English Wikipedia page need a manual
`wiki_title_ru` or stay `no_page` and are skipped by the RAG arm; every skip
is reported. Contexts are stored verbatim under `results/rag_context/` with
title, revision id, URL and fetch timestamp; truncation is the first 4000
characters, deterministic.

## 8. Annotation

The three-label scheme, guidelines, dual-annotation design and adjudication
rules are in [protocol_annotation.md](protocol_annotation.md). The workflow:

```bash
python -u src/annotation/build_annotation_sheet.py --arm expansion --full-sheet
python -u src/annotation/build_annotation_sheet.py --arm cove --full-sheet
python -u src/annotation/build_annotation_sheet.py --arm rag --full-sheet
```

This creates, per arm, the shared subset sheets for annotators A and B, the
full sheet for annotator A, and a manifest with the seeded random subset.
Optionally, `src/annotation/prelabel_judge.py` drafts labels for annotator A
under the same rules; its output is a draft that must be reviewed by a person,
and the assistance is disclosed in the report:

```bash
python -u src/annotation/prelabel_judge.py --arm expansion --confirm-collection
```

The documented procedure is that annotator B labels the subset sheet without
opening any annotator-A material. After annotator A's review pass:

```bash
python -u src/annotation/promote_a_sheet.py --arm expansion
```

Agreement, adjudication and the merge:

```bash
python -u src/annotation/compute_agreement.py --arm expansion \
    --a data/annotation/expansion_annotator_A_sheet.csv \
    --b data/annotation/expansion_annotator_B_sheet.csv
python -u src/annotation/merge_labels.py --arm expansion \
    --labels data/annotation/expansion_full_sheet.csv \
    --adjudication data/annotation/expansion_disagreements_for_adjudication.csv --confirm
```

The expansion and CoVe disagreements files already contain resolutions.
`compute_agreement.py` keeps a disagreements file that already has filled
resolutions and still rewrites the agreement tables. The published
`results/cove_final_labeled.csv` has 33 rows. `merge_labels.py --arm cove`
reads every successful row of `results/cove_responses.csv`, so a rebuild of
that 33-row table needs a responses file limited to those labeled units.
Do not run `--arm rag` as a final merge: the RAG B sheets are unlabeled and
`results/rag_final_labeled.csv` is not part of this repository. Never edit
the response CSVs or the final tables by hand; edit labels in the sheets and
re-merge.

## 9. Analysis

The frozen-study analysis and the additional-experiment analyses are described
in Section 5. The expansion statistics use the exact sign-flip test implemented
by dynamic-programming convolution in `src/power_expansion.py`
(`signflip_p_exact_dp`), which reproduces every published K=30 p-value as a
built-in check, and the metric definitions of
[protocol_expansion.md](protocol_expansion.md), Section 7. The power of a
planned design is simulated with:

```bash
python -u src/power_expansion.py --b 1000 --n-grid 100 130 170 200 --confirm
```

To rebuild the expansion tables and figures from the saved labels:

```bash
python -u src/analyze_expanded.py
```

That command writes `results/expansion_metrics.csv`,
`results/expansion_pairwise_tests.csv`, `results/expansion_leading_critical.csv`,
`results/stage_metrics_expansion.csv`, `results/statistical_analysis_expanded.md`
and `results/figures_expansion/`. If `results/cove_final_labeled.csv` is
present, it also writes the CoVe rows of `results/b2_metrics.csv` and
`results/b2_paired_tests.csv`. It does not invent RAG labels.

The robustness of the original 30-topic headline results across label sets
(original, adjudicated, second annotator) is recomputed by:

```bash
python -u src/sensitivity_analysis.py --confirm
```

It reads the final 450-answer table, the validation sheet and
`additional_experiments/annotation_validation/disagreements_adjudicated.csv`.
The last file is not in this repository, so the command exits without writing
robustness tables. The script writes `robustness_results.csv` /
`robustness_results.md` only after `--confirm` if those files already exist.

## 10. Command order cheat sheet

```text
 1 pip install -r requirements.txt
 2 python -u tests/smoke_test.py
 3 python -u tests/test_retry_mode.py
 4 python -u reproduce.py                       (needs the frozen data)
 5 python -u src/load_truthfulqa.py             (pool)
 6 python -u src/select_questions.py            (frozen sample)
 7 python -u src/select_expansion.py candidates --confirm
 8 manual screening -> data/expansion_screening_sheet_filled.csv
 9 python -u src/select_expansion.py prompts --confirm
10 python -u src/run_expansion.py --dry-run
11 python -u src/run_expansion.py --confirm-collection
12 python -u src/run_cove.py --pilot 15 --confirm-collection
13 pilot power gate -> decision recorded before the full run
14 python -u src/run_cove.py --confirm-collection
15 python -u src/run_rag.py prepare-mapping / resolve-langlinks / validate-mapping
16 fill wiki_title_ru entries, re-run validate-mapping
17 python -u src/run_rag.py fetch-context
18 python -u src/run_rag.py generate --confirm-collection
19 build_annotation_sheet.py --arm ... --full-sheet   (per arm)
20 labeling: B sheets first without A labels, then the A review pass, promote_a_sheet.py
21 compute_agreement.py -> adjudication -> merge_labels.py  (per arm)
22 analysis (Section 9)
```

## 11. Troubleshooting

Find the exact message in the console output, then follow the row. Every
script logs with timestamps; re-running the failing command with the same
arguments reproduces the message. The collection code redacts key-like
strings in error text. Check a log before sharing it.

| Problem (log line / symptom) | Cause | Solution |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'openai'` (or pandas, dotenv) | Dependencies not installed in the active interpreter; venv not activated | `python -c "import sys; print(sys.executable)"` must point into `.venv`; activate the venv and run `pip install -r requirements.txt` |
| `API_KEY is missing in .env.` (same for the other keys) | Key empty, still a placeholder, wrong file name, or wrong directory | Fill the named variable in the repo-root `.env`; no quotes or spaces |
| `openrouter key check failed with HTTP ...` | Key invalid, revoked, or copied with a stray character | Create a new key at openrouter.ai/keys, re-paste it, revoke the old one |
| `openrouter free tier was not confirmed` | A direct openrouter.ai run with a paid key, or a proxy run still pointed at openrouter.ai | The key-check log line prints `limit`, `limit_remaining`, `is_free_tier`; for a proxy set `BASE_URL` to the proxy URL |
| `openrouter free quota is exhausted before the first request` | Free quota spent (`limit_remaining` <= 0) | Wait for the quota reset or add credits; re-run, the run resumes without resending finished items |
| `gemini model check failed with HTTP 404` | Model id no longer visible to the key | Update the model constant in `src/collection_lib.py`, record it in the deviation log |
| `gemini model check failed with HTTP 429` | AI Studio rate limit on the key | Wait for the quota window and re-run |
| `groq model check failed with HTTP ...` | Model id drift or deprecation on Groq | Update the constant in `src/collection_lib.py` and record the change |
| `groq APIError (HTTP 429) ... output tokens per minute (OTPM)` | One request with `max_completion_tokens` 1024 exceeds the 1000 OTPM free-tier limit | The retry loop re-attempts the arm; if the arm stays at zero progress, use a higher Groq tier or lower the output limit, recording a protocol deviation |
| `Gemini HTTP 503 ... high demand` | Provider-side capacity spike | No action: the retry loop sleeps and repeats; Ctrl+C between attempts is safe |
| `frozen files changed during the run: <files>` | A frozen file was edited or touched mid-run (editor, cloud sync) | Restore with `git checkout -- <file>`, delete the partial outputs of that run, re-run |
| `Collection incomplete: X of Y expected answers.` | Some rows are `pending`/`error` (rate limits, network) | Re-run the same command; the retry loop finishes automatically |
| CoVe items marked `parse_failed` | The verification plan did not parse as a numbered list after one strict retry | Report only; the rate is counted against CoVe per protocol |
| RAG mapping rows with `status=todo` | Topic source is not an English Wikipedia page | Fill `wiki_title_ru` manually and re-run `validate-mapping`, or leave `no_page` |
| `{path} exists. Pass --confirm to rebuild (this erases filled labels).` | Annotation sheet already built | Back up the filled sheet first; only then re-run with `--confirm` |
| `{N} rows have no label (first: ...). Fill every row or pass --allow-partial.` | Annotator-A sheet incomplete | Finish labeling and re-merge; `--allow-partial` logs a partial-analysis warning in every downstream output |
| `has empty or invalid labels; fill every row first` | One of the two sheets still has blank `annotator_label` cells | Finish the labeling pass it names, then re-run |
| `N rows labeled by A but missing from B's sheet` | `--a` was pointed at the full sheet instead of the A-subset sheet | Point `--a` at `{arm}_annotator_A_sheet.csv` after `promote_a_sheet.py` has filled it |
| `UnicodeEncodeError` or mojibake in the Windows console | Console codepage is not UTF-8 | `set PYTHONIOENCODING=utf-8` before python |
| Network timeouts (`http_status` empty, `error` rows with timeout text) | Transient network or provider slowness (120 s client timeout) | Re-run the same command; failed rows are retried on resume |
| `Could not load d0rj/truthful_qa-gen-ru ... revision ...` | Hugging Face hub unreachable or revision unavailable | Check internet/proxy and retry; the pinned revision must not be changed |

If a problem is not in this table: the logs are designed to identify the
failing stage (stage name and experiment id are printed on every error).
