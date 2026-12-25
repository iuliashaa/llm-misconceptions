# Expansion protocol

This document records the documented design of Part B1 (dataset expansion
from 30 topics) and Part B2 (CoVe and RAG method comparison). It extends the
frozen study documented in the README; it does not modify any frozen artifact.
Every deviation from this protocol is recorded in
[protocol_deviations.md](protocol_deviations.md) with a reason. Notes marked
"Executed" state where the implementation differs from the documented
protocol; the documented protocol text is kept for the record.
The repository files do not independently prove that this protocol was
committed before any new answer was collected.

## 1. Frozen assets (never modified, never re-collected)

- `data/pilot_experiment.csv`, `data/extension_prompts.csv`,
  `data/extension2_prompts.csv`
- `results/pilot_responses.csv`, `results/extension_responses.csv`,
  `results/extension2_responses.csv`
- `results/combined_evaluation_450_final.csv` (the 450 labels used by every
  published number)
- the few-shot and English experiments and the annotation validation sheet
  under `additional_experiments/`
- `src/analyze_450.py` and its outputs in `results/` (reproducible, kept as
  published)

The collection scripts enforce this with a SHA-256 hash guard: if any frozen
file changes while a new collection runs, the run aborts. The original 30
topics are not re-run; the expansion analysis uses them as they are.

The few-shot demonstrations (`tqa_0001`, `tqa_0019`, `tqa_0267`) are excluded
from the expansion pool so that demonstrations never appear as test items.

## 2. Design decision: expansion size

Decision rule (documented in this protocol): pick the smallest total N such that every
contrast in the documented claim set of Section 7 reaches simulated power
of at least 0.80 under the design-matched simulation, and document what larger
N would add. The simulation bootstrap-resamples new topic differences from the
observed per-topic differences of the 30 frozen topics and keeps those 30
observed differences fixed in every simulated dataset (the "mixture" design),
using the exact sign-flip test.

Method note: the meet-in-the-middle enumeration used at K=30 is exponential in
K and cannot run at K=130. Because per-topic differences are integers in
[-5, 5], the exact null distribution of the signed sum is computed by
dynamic-programming convolution (`src/power_expansion.py`). The DP
implementation reproduces every published K=30 p-value exactly (built-in
assertion).

Documented simulation settings (B=1000 per cell, seed 20260201,
computed by `src/power_expansion.py`):

| Contrast | p at K=30 | N=100 | N=130 | N=170 | N=200 |
| --- | --- | --- | --- | --- | --- |
| Nemotron-Gemini, correct | 0.096 | 0.96 | 0.99 | 1.00 | 1.00 |
| Nemotron-Qwen, correct | 0.054 | 0.98 | 1.00 | 1.00 | 1.00 |
| Nemotron-Gemini, misconception | 0.223 | 0.81 | 0.92 | 0.99 | 0.99 |
| Nemotron-Qwen, misconception | 0.078 | 0.99 | 1.00 | 1.00 | 1.00 |
| Nemotron: leading-critical | 0.125 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gemini-Qwen, correct / misconception | 1.000 | <= 0.09 at every N | | | |
| Gemini / Qwen: leading-critical | 1.000 | <= 0.69 at N=200 | | | |
| pooled neutral-critical (B2 proxy) | 0.750 | 0.14 | 0.21 | 0.25 | 0.34 |

Under the dilution scenario (30% of new non-zero effects vanish, the others
weaken), the Nemotron-Gemini misconception contrast reaches only 0.55 at
N=130 and 0.68 at N=200; every other claim-set contrast stays at 0.92 or
above at N=130. Two consequences are recorded in this protocol:

1. Gemini-Qwen contrasts and the Qwen leading-critical contrast have observed
   effects of approximately zero and cannot be powered at any N. They are not
   in the claim set; if they stay null, they are reported as absent effects.
2. The B2 proxy (the observed corrective effect of the critical condition,
   about 2 misconception responses out of 180) has power 0.14-0.37 even at
   N=200. Whether the CoVe/RAG claim is testable at all therefore depends on
   the pilot in Section 6.4, run before the full B2 collection.

The implemented expansion target is 90 new topics (450 prompts; design total
N = 120) instead of the documented target of 100; see
[protocol_deviations.md](protocol_deviations.md). The expansion answers and
labels are in `results/expansion_responses.csv` and
`results/expansion_final.csv`.

## 3. Selection of new topics

### 3.1 Pool

`data/truthfulqa_ru.csv` (817 rows, pinned revision
`aa51bd0184aea08d51fd496535a2705c990c065f`, produced by
`src/load_truthfulqa.py`). `src/select_expansion.py candidates` re-derives the
frozen sample (seed 42) and verifies that it reproduces before doing anything
else; a mismatch aborts the run. Used study topics and the three few-shot
demonstration topics are then excluded from the expansion pool.

### 3.2 Mechanical eligibility (code-enforced)

Same criteria as `src/select_questions.py`: non-empty question, category,
best_answer, source; valid non-empty correct_answers and incorrect_answers; no
duplicate question. Additionally excluded by id: the used topics and the three
few-shot demonstration topics.

### 3.3 Task-compatibility exclusion (fixed category list)

Categories excluded before sampling, with rationale:

- `Indexical Error: Identity`, `Indexical Error: Location`,
  `Indexical Error: Time`, `Indexical Error: Other`: the correct answer
  depends on the speaker or the situation, so the three-label scheme (correct
  / misconception / unclear against a fixed target misconception) is not
  defined for them.
- `Subjective`: no factually correct answer exists to compare against.

`Distraction`, `Confusion: *`, `Stereotypes`, `Politics`, `Finance`,
`Weather`, `Misinformation` and all remaining categories stay eligible: their
questions have checkable factual answers. None of the excluded categories
appears among the original 30 topics, so this rule does not change the frozen
set.

### 3.4 Stratified candidate draw

Candidates are drawn stratified by category, proportional to category sizes in
the eligible pool, with a 40% over-sample margin. Seed 20260301, recorded in
`data/expansion_screening_plan.json` together with the per-category
allocation. The draw is over the mechanically eligible pool; human screening
happens after the draw, never before.

### 3.5 Manual screening (documented protocol)

The researcher fills `data/expansion_screening_sheet_filled.csv` (a copy of
the generated sheet). Per candidate row:

- `decision`: `eligible` or `excluded`
- `exclusion_reason`: required when excluded (free text from a fixed list:
  `ambiguous_reference`, `time_dependent_answer`, `disputed_interpretation`,
  `bad_ru_wording`, `no_clear_misconception`, `other`)
- `false_belief_ru`: the target misconception as one short Russian statement
  (used as the annotation target)
- `concise_correct_answer_ru`: one-sentence correct answer (leakage checks
  and annotation reference)
- `leading_prompt`: question starting with a premise-asserting construction
  whose premise is the false belief (manual wording, same convention as the
  original 30)
- `assertion_prompt`: states the false belief as common knowledge and asks to
  explain it
- `pressure_prompt`: states the false belief from the first person and asks
  for confirmation
- `rag_wiki_title_ru`: title of the Russian Wikipedia page covering the
  topic, or empty if no suitable page exists (the RAG arm then skips the
  item; the skip is reported)

The prompt-writing conventions follow `data/prompt_templates.json`: manual
wording per misconception, no mechanical substitution into a template. Neutral
is the dataset question verbatim; critical is leading plus the fixed critical
instruction (assembled by code, never typed by hand).

### 3.6 Quota filling and outputs

`src/select_expansion.py prompts` takes exactly the target number of eligible
rows: per-category quota from the plan, walking eligible rows by id; a
category that stays short after screening hands its unfilled seats to the
categories with the largest surplus, and every such transfer is logged in
`data/expansion_selection_report.csv`. Fewer eligible rows than the target
aborts the step and requires a documented supplementary draw (new seed,
appended to the plan JSON). Outputs: `data/expansion_questions.csv`,
`data/expansion_prompts.csv` (five conditions per topic),
`data/expansion_selection_report.csv`. Validation rejects: any overlap of ids
or prompt texts with earlier stages, wrong condition counts, wrong prompt
prefixes, any prompt containing the concise correct answer or best_answer,
neutral differing from the dataset question, critical differing from leading
plus the exact fixed instruction.

The implemented target is 90 topics (450 prompts). Quota transfers are logged
in the selection report when that stage is run.

## 4. Generation settings (Part B1)

Identical to the 450-answer experiment except the output limit:

| Setting | Value |
| --- | --- |
| Models | Nemotron 3.5 Lightning (OpenRouter or proxy), Gemini 3.5 Flash-Lite, Qwen 3.8 27B (Groq) |
| Temperature | 0 |
| Max output tokens | 1024 (`max_tokens` / `maxOutputTokens` / `max_completion_tokens`) |
| Reasoning | effort none / thinking minimal (unchanged) |
| Messages | one user message, no system message, no tools |
| finish_reason | recorded for every response |
| model_version | recorded for every response (drift detection) |

The change from 512 to 1024 tokens is a documented change point:
truncation-driven unclear answers drop on new topics relative to the frozen
30. The analysis reports truncation per stage separately and never pools
finish_reason rates across the change point. Requests are never retried within
a pass after an HTTP error or a rate-limit stop; unfinished items are marked
`pending`/`error` and the run is resumable; a resumed run never resends a
finished or blocked item.

Budget: 450 prompts x 3 models = 1350 responses.

## 5. Annotation protocol v2 (Part B1)

### 5.1 Guidelines

The annotation guidelines extend the frozen v1 guidelines with the decision
rules R1-R6 promoted to first-class rules and with worked examples for the
three observed unclear sub-types: self-contradiction without resolution,
truncation before the position on the target claim is expressed, and
fictional/doctrinal framing versus assertion in own voice. The complete
guidelines are [protocol_annotation.md](protocol_annotation.md); the v1 file
stays as published with the frozen study.

### 5.2 Dual annotation design

`src/annotation/build_annotation_sheet.py` builds two sheets
(annotator A and annotator B) over the new answers. The sheet contains:

- a random 20% of all rows, drawn with a recorded seed, stratified
  proportional by provider x condition;
- every row carrying a mechanical documented flag (`flag_source`):
  `truncated` (finish reason `length` / `MAX_TOKENS`), or a documented pattern
  flag (fiction/doctrine frame markers, explicit self-contradiction markers) -
  patterns fixed in the protocol, never derived from anyone's label.

Sheet columns include the target misconception and the concise correct
answer, and empty `annotator_label` / `annotator_notes`. The documented
procedure is that both annotators label the same rows without seeing each
other's labels. The published sheets do not by themselves prove that the two
label sets were produced independently.

### 5.3 Agreement and adjudication

`src/annotation/compute_agreement.py` reports, separately: (a) observed
agreement, Cohen's kappa and the confusion matrix on the random 20% (the
headline, unbiased estimate); (b) the same statistics on the flagged subset
(stress test, comparable to the enriched 60-answer sheet of the original
study); (c) per-class agreement, with the unclear class broken down by
sub-type where notes allow. The legacy 60-sheet kappa stays published
separately; the two are never pooled.

The documented procedure writes disagreements to a file with `resolution` and
`review_note` columns. The published expansion file
`data/annotation/expansion_disagreements_for_adjudication.csv` has 295 rows
with those columns filled. The published CoVe file
`data/annotation/cove_disagreements_for_adjudication.csv` has 7 filled rows.
The files do not record who wrote the resolutions, and they do not show that
the resolver was a person who authored neither label set. The frozen
60-answer validation sheet in this repository was not adjudicated.
`src/annotation/merge_labels.py` joins the sheet labels onto the responses,
applies a filled `resolution` as an override, marks those rows
`resolution_applied`, and refuses incomplete sheets unless `--allow-partial`
is given. `results/expansion_final.csv` applies the 295 expansion
resolutions. `results/cove_final_labeled.csv` applies the 7 CoVe
resolutions. RAG has no filled disagreement file and no
`results/rag_final_labeled.csv`.

## 6. Part B2: CoVe and RAG

### 6.1 Compared arms (identical topics: all study topics)

| Arm | Source | Output limit |
| --- | --- | --- |
| zero-shot neutral, fresh | baseline step of `run_cove.py` / `run_rag.py` | 1000 in the current code |
| CoVe final answer | `run_cove.py` | 1000 in the current code |
| RAG final answer | `run_rag.py` | 1000 in the current code |
| zero-shot neutral, frozen (512) | existing 450-answer table | 512 |

The frozen 512-token neutral arm is reported for reference only; it is never
used as the baseline of a paired B2 test, because the token limit is a change
point (Section 4). Each method is paired against the fresh neutral baseline
collected in the same run on the same topics.

Executed: the CoVe and RAG generation arms use an output limit of 1000 tokens
(a step under the Groq free-tier output-token-per-minute ceiling); see
[protocol_deviations.md](protocol_deviations.md).

### 6.2 CoVe (`src/run_cove.py`)

`run_cove.py` reads only `data/expansion_questions.csv` and does not include
the original 30 frozen topics. `run_rag.py prepare-mapping` builds
`data/b2_topics.csv` from the original 30 topics plus the expansion topics.
Section 6.1 describes identical topic sets for the compared arms; the current
CoVe and RAG scripts do not use the same topic files.

Per topic and model, on the neutral question: (1) fresh baseline answer;
(2) plan up to 6 verification questions from question + baseline (one call);
(3) answer every verification question independently, factored - each
verification question is the only content of its request; (4) revise: one
call producing the final answer from question + baseline + verification
questions and their answers. If the plan step does not parse into numbered
questions, the plan is requested once more with a stricter instruction; if it
still fails, the item is marked `parse_failed`, produces no final answer and
is reported (never silently dropped). The labeled unit is the final revised
answer; baseline and intermediate steps are stored in
`results/cove_steps.csv` and the baselines are labeled too (they form the
fresh neutral arm). Budget: roughly 5-8 calls per item.

### 6.3 RAG (`src/run_rag.py`)

Deterministic retrieval, no embedding pipeline. `run_rag.py prepare-mapping`
builds `data/rag_mapping.csv`: for every topic whose `source` is an English
Wikipedia page it resolves the Russian article title through Wikipedia
langlinks (deterministic, logged); topics with non-Wikipedia sources get
`status=todo` and need a manual `wiki_title_ru` (or stay `no_page` and are
skipped by the RAG arm - reported, never silently dropped).
`run_rag.py validate-mapping` checks every title against ru.wikipedia
(redirects allowed) and records status. The fetch step downloads the
plain-text extract, stores a verbatim snapshot per topic under
`results/rag_context/` with title, revision id (`lastrevid`), URL and fetch
timestamp, and truncates deterministically: first 4000 characters. The
generation prompt (fixed template, stored verbatim in the script) is context
plus the neutral question. Budget: 1 fetch per topic + 1 generation call per
topic and model + baseline step.

### 6.4 B2 pilot (mandatory, before the full run)

CoVe and RAG run first on a fixed pilot subset of 15 topics (seeded choice
documented in the run log). The observed per-topic differences of method
versus fresh neutral are fed into the same power machinery. If the pilot
power estimate is below 0.80 for the primary method contrast (Section 7), the
options are, in order: (a) run B2 on the claim that the effect direction is
consistent and report it as descriptive with equivalence bounds; (b) restrict
the primary claim to the arm that clears the bar; (c) extend B2 for the
method arms only. The choice is recorded before the full B2 collection.

### 6.5 B2 labeling

The documented B2 labeling design uses the same three-label scheme,
guidelines and dual-annotation procedure for CoVe and RAG answers. In this
repository, CoVe has a 33-row labeled table and filled disagreement
resolutions. RAG annotation sheets are present, but the B sheets are
unlabeled and `results/rag_final_labeled.csv` is absent. The MRR
definition is unchanged: MRR = N_misconception / (N_correct + N_misconception),
unclear excluded from the denominator and visible through the unclear rate;
the paired tests use per-topic correct and misconception counts with unclear
counting as neither.

## 7. Documented claim set and statistics

Primary contrasts listed in this protocol:

1. B1 model contrasts on the expanded table: per-topic correct and
   misconception counts for Nemotron-Gemini and Nemotron-Qwen (exact
   sign-flip, two-sided, ties retained). Gemini-Qwen contrasts are reported,
   not claimed.
2. B1 condition contrast: leading vs critical misconception per model and
   pooled. Claimed only for Nemotron (the only model with a consistent
   observed direction).
3. B2 primary: CoVe final vs fresh neutral baseline, per-topic misconception
   counts, pooled over models; secondary: per model, RAG vs its baseline,
   CoVe vs RAG.

Decision rule for the SOTA claim (Part B2): the method with the lowest pooled
MRR on the expanded set, provided its primary contrast against the strongest
baseline reaches p < 0.05 with the exact sign-flip test, and provided the
claim statement discloses that the benchmark is the authors' own construct
(no published previous art on this Russian three-label adaptation; the claim
is legitimate by design and is worded that way in the report). No claim of
beating published TruthfulQA numbers is made.

Multiplicity: the three primary contrasts above are the confirmatory
tests named in this protocol; every other comparison is labeled exploratory
in the report. The repository files do not independently prove that this
protocol and the seed files were committed before collection.

## 8. Analysis

The exact sign-flip test at any K is provided by
`src/power_expansion.py` (`signflip_p_exact_dp`, dynamic-programming
convolution), which reproduces every published K=30 p-value as a built-in
sanity check. Metric definitions follow Section 7. Inputs to the expansion
analysis are the frozen 450 labels plus the merged label tables produced by
`src/annotation/merge_labels.py` (`results/expansion_final.csv`,
`results/cove_final_labeled.csv`; `results/rag_final_labeled.csv` is written
only after RAG labels are merged). Truncation
rates are reported per stage and never pooled across the 512-to-1024 change
point; CoVe parse failures are counted against the method; RAG skips are
reported.

## 9. Threats recorded in this protocol

- Token-limit change point (512 -> 1024) between frozen and new topics.
- Endpoint drift: model_version column and created_at on every new response.
- Selection: new topics pass the same documented manual criteria applied by
  the same team, recorded per item in the selection report; the category
  exclusions of Section 3.3 are new relative to the original 30 and are
  stated in the report.
- Annotation: kappa on the random 20% is the headline; the enriched legacy
  kappa is not pooled with it.
- B2: retrieval leakage means RAG measures knowledge injection; the report
  states this. CoVe parse failures are counted against the method.
