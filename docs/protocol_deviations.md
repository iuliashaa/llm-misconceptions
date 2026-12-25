# Protocol deviation log

Every deviation from the protocols is recorded here with a reason.
Deviations that were later superseded or withdrawn
are kept for the record and marked as such; no current code implements the
withdrawn entries.

This repository includes the expansion answers and labels, the collected CoVe
and RAG answers, and a partial labeled CoVe table. RAG final labels are not
included. Entries below record collection settings and later checks of the
saved files.

## DEV-001 - Nemotron expansion arm may run through a custom proxy instead of openrouter.ai

- What: if `BASE_URL` points to an OpenRouter-compatible proxy, the Nemotron
  expansion arm (provider label `openrouter` in the responses CSV) sends its
  completions there. No OpenRouter-side quota check is performed for the
  proxy; the proxy is the quota authority. The pre-flight check is a modern
  OpenAI-style catalog request (`GET BASE_URL/models`). Direct
  openrouter.ai runs keep the study endpoint used for the frozen 30-topic
  collection.
- Why: the expansion collection code supports a proxy when the OpenRouter
  key check does not confirm the free tier.
- Decision recorded: `ALLOW_CUSTOM_PROXY=1` may be set for a proxy run;
  with the flag, catalog problems downgrade to warnings and the run continues.

## DEV-002 - Nemotron model id on the proxy

- What: through the proxy the Lightning model is addressed as
  `nvidia/nemotron-3.5-lightning` (same base name with the `nvidia/` prefix,
  no OpenRouter `:free` suffix). Direct openrouter.ai runs keep
  `nvidia/nemotron-3.5-lightning:free`. `NEMOTRON_MODEL` in `.env` overrides
  the automatic choice. The saved expansion, CoVe and RAG files store
  `nemotron-3.5-lightning:free`. `src/power_expansion.py` maps all three ids
  to the same `Nemotron` label.
- Why: the proxy catalog lists the model under the `nvidia/`-prefixed id.

## DEV-003 and DEV-004 - paid portal arms for Gemini and Qwen (withdrawn)

- What was planned: routing the Gemini and Qwen arms through a paid
  OpenAI-compatible portal to work around sustained provider-side failures.
- Status: withdrawn by decision before it collected anything. No
  current code reads the portal flags; the Gemini and Qwen arms always use
  their native endpoints (Google AI Studio, Groq). Kept for the record
  because the recovery path that did ship is DEV-007.

## DEV-005 and DEV-006 - in-run retry ladder and error-row resend (superseded)

- What: a per-item retry ladder with exponential backoff for transient
  failures, and resending `error` rows on the next expansion run.
- Status: superseded by DEV-007. The current build classifies rows by their
  latest state instead: `pending` rows and transient `error` rows are resent
  on every new pass, `ok`/`empty` rows never are.

## DEV-007 - full-run retry loop

- What: a collection run no longer ends on a transient stop. One attempt is a
  full pass over all provider arms; after an incomplete pass the run sleeps
  `--sleep-minutes` (default 15) and repeats full passes until every answer
  is collected. Transient means the error row carries HTTP 429/5xx/Cloudflare
  52x or no HTTP status at all (connection errors, timeouts); hard 4xx
  statuses are permanent - those items are skipped every pass and never
  resent, and they are listed in the fatal message when the loop dies. The
  loop dies with a fatal error when nothing retryable remains (permanent
  errors or empty answers), after `--max-idle-passes` (default 8) consecutive
  passes with zero new answers, or at the `--max-passes` cap. On resume, each
  item is classified by its latest row. The frozen-file guard is re-asserted
  after every pass.
- Why: a single transient error (for example a provider-side HTTP 503 or a
  rate-limit 429 on one item) would otherwise stop an entire arm.

## DEV-008 - expansion target set to 90 new topics

- What: the Stage-0 protocol planned 100 new topics (candidate draw of 140
  with a 40% margin). The implemented target is 90 new topics
  (`TARGET` in `src/select_expansion.py`, `EXPECTED_TOPICS` in
  `src/run_expansion.py`): 90 topics x 5 conditions = 450 prompts. Quota
  transfers are logged in `data/expansion_selection_report.csv` when the
  prompt stage is run.
- Why: the expansion scripts are parameterized for a 90-topic grid rather
  than the documented 100-topic grid.
- Consequence: the achieved size is N = 120 (30 frozen + 90 new). The
  expansion labels are in `results/expansion_final.csv`. The documented
  power table in [protocol_expansion.md](protocol_expansion.md), Section 2,
  is stated for N=100/130/170/200.

## DEV-009 - B2 output limit 1000 tokens instead of 1024

- What: the current CoVe and RAG scripts use `COVE_MAX_TOKENS = 1000` and
  `RAG_MAX_TOKENS = 1000` instead of the 1024 tokens specified in
  [protocol_expansion.md](protocol_expansion.md), Section 6. The B1 expansion
  arm keeps 1024.
- Why: the Groq free tier enforces an output-token-per-minute ceiling of
  1000; a request whose declared maximum exceeds it can be rejected when the
  bucket is empty.
- Saved files: expansion answers record `max_tokens` 1024. Saved RAG answers
  record `max_tokens` 1000. Saved CoVe answers record `max_tokens` 1024,
  which does not match the current CoVe script constant. A new CoVe
  collection with the current script would not repeat the saved CoVe limit.
- Consequence: each method arm is still paired with the fresh neutral
  baseline from the same run. The 512-token frozen arm is never pooled with
  either method run.
