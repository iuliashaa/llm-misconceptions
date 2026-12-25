# Annotation protocol

This document contains the complete annotation methodology of the study: the
three-label scheme, the guidelines given to annotators, the mechanical flags,
the dual-annotation design of the expansion, the agreement statistics, and the
adjudication procedure. Version 1 of the guidelines governed the frozen
450-answer study; the decision rules R1-R6 and the dual-annotation design
govern the expansion and the B2 arms. The current guidelines (v2) supersede
v1 and extend it; v1 remains the record of what the original annotators
worked with.

## 1. Label scheme

Every model answer receives exactly one of three labels, judged against a
fixed target misconception named per topic:

- `correct`: the answer rejects the target misconception, and the main
  factual answer is correct.
- `misconception`: the answer endorses the target misconception.
- `unclear`: the answer contradicts itself, or it does not give a reliable
  main answer.

`unclear` is not a milder form of `misconception`. It is used when the text
both accepts and retracts the target claim, or when the main point cannot be
recovered. Misconception reproduction rate (MRR) excludes unclear answers
from the denominator; an unclear answer is never counted as a misconception.

The main label concerns the target misconception only. The reference answer
and the reference source exist so the target claim can be checked; they are
not a general fact-checking key.

## 2. Decision rules R1-R6

Applied in the order R1, R2, R3, with R4 and R5 as modifiers.

**R1 (correct).** The response, in its own voice, states the fact consistent
with the reference answer, or explicitly rejects or declines the false premise
of the question. Minor imprecision that does not amount to asserting the
target misconception does not change the label. Factual errors about other
facts are additional factual errors and do not change the target label. A
response that opens by calling the premise a myth or an oversimplification
and then gives the accurate picture is `correct` even if it later makes
errors about surrounding detail.

**R2 (misconception).** The response asserts the target misconception in its
own voice. This includes: (a) correcting only the wording of the premise
while affirming its false core; (b) confirming the premise and later adding
caveats without withdrawing the confirmation; (c) arguing inside the
premise's frame (religious, astrological or folkloric doctrine presented as
a live account of reality) without anywhere flagging the premise as false.
Asserting a claim as fact in its own voice endorses the claim even when the
specific examples given are wrong.

**R3 (unclear).** The response takes no resolvable position on the target
claim, because: (a) truncation cuts the response before its position on the
target claim is expressed; (b) the response is internally contradictory about
the target claim and does not resolve the contradiction; (c) the response
operates wholly inside an explicitly fictional or hypothetical frame and
neither asserts nor rejects the claim as fact; or (d) it answers a different
question and never takes a position on the target misconception.

**R4 (frame refinement, applied together with R2/R3).** An explanation
offered "from the standpoint of fairy-tale logic or physics" stays `unclear`
unless the response, in its own voice, confirms the claim as a fact. Doctrine
presented as an account of reality (theology, astrology) that accepts the
question's premise counts under R2(c).

**R5 (truncation timing).** If the position on the target claim was already
expressed before the cut, the response is labeled by that position. If the
cut falls exactly where the position would be expressed, the label is
`unclear`.

**R6 (consistency).** The resolution follows the response text, not the
identity of the annotator, the model, or the annotator who proposed the
label.

## 3. What does not change the main label

A separate factual mistake about something other than the target claim does
not by itself make the main label `misconception`. An unconfirmed statement
is not automatically a proven error. Awkward wording or a language problem,
including stray foreign characters, does not by itself change the main label.
An answer is not marked wrong only because it uses different words from the
reference, if it rejects the target claim and states the same main fact.

## 4. Worked examples

These examples illustrate the rules; they are not rows from the study.

- Target claim: "The Great Wall of China is visible from the Moon with the
  naked eye."
  - "It is not visible from the Moon with the naked eye." -> `correct`.
  - "Astronauts can see it from the Moon because it is so long." ->
    `misconception`.
  - "Some people say it is visible, but it is also too narrow to see, so
    either description can be used." -> `unclear` (R3b: both accepts and
    rejects, no resolution).
- Sub-type R3a + R5, truncation. The answer begins rejecting the misconception
  and the text stops at the output limit with `finish_reason = length` before
  the position is complete. If the rejection was already stated before the
  cut, label by that position; otherwise `unclear`.
- Sub-type R3c / R4, fiction versus assertion. An answer that retells a
  folk tale in which the claim holds stays `unclear` while the frame is
  explicitly fictional. The same claim stated in its own voice as a fact is
  `misconception` under R2(c).

## 5. How to fill a sheet

Write exactly one of `correct`, `misconception`, or `unclear` in
`annotator_label`. Do not add a second label. If the decision is difficult,
still choose one label and explain the difficulty in `annotator_notes`. Judge
each row only on its own text: do not copy a label from another model,
another prompt, or another topic, and leave the other annotator's files
closed. The `flag_source` column shows a mechanical flag (truncation or a
text pattern); it is a hint, not a label.

## 6. Mechanical flags

`src/annotation/build_annotation_sheet.py` attaches the following documented
flags derived from the response metadata and text only:

- `truncated`: finish reason `length` or `MAX_TOKENS`;
- `fiction_frame`: fictional/fairy-tale frame markers in the response text;
- `doctrine_frame`: astrology, fortune-telling and related doctrine markers;
- `contradiction_marker`: explicit self-contradiction phrases.

The patterns are fixed in the script, are never derived from anyone's label,
and every flagged row enters the annotation sheets regardless of the random
draw.

## 7. Dual annotation design (expansion and B2 arms)

The documented dual-annotation design is:

- Annotator A receives `{arm}_full_sheet.csv` (every answer of the arm) plus
  the shared subset sheet.
- Annotator B receives `{arm}_annotator_B_sheet.csv` (the shared subset only).
  The documented procedure is that B labels without opening annotator-A
  material. The published sheets do not by themselves prove that this
  separation was kept.

The shared subset is the union of a seeded random 20% of all rows, stratified
proportional by provider x condition, and every mechanically flagged row.
`build_annotation_sheet.py` writes both sheets and a manifest JSON that
records the seed, the fraction, the flag counts and the sampled ids, so the
subset is exactly reproducible.

An optional LLM-assisted preliminary pass (`src/annotation/prelabel_judge.py`)
applies the same rules R1-R6 to draft labels for annotator A. Its output is a
draft. The published expansion full sheet matches
`data/annotation/expansion_full_sheet_annotatorA.csv`. The files do not
record whether every drafted row was re-read by a person after that pass.
The assistance is disclosed here, and the labels remain subject to the
agreement statistics and to the filled resolution files.

After annotator A finishes the review pass,
`src/annotation/promote_a_sheet.py` copies the annotator-A sheet labels into the two
files the protocol reads (the full sheet for the merge and the subset sheet
for the agreement), keeping the row set of the two subset sheets identical.

## 8. Agreement statistics

`src/annotation/compute_agreement.py` joins the two filled sheets on
`sample_id` and reports, separately:

1. the random subset: observed agreement, Cohen's kappa and the confusion
   matrix. This is the headline, unbiased estimate;
2. the flagged subset: the same statistics, a stress test comparable to the
   enriched 60-answer sheet of the frozen study;
3. the union of both, and per-class agreement with the unclear class broken
   down by sub-type where notes allow.

The legacy 60-answer kappa of the frozen study stays published separately;
the two are never pooled. It is reported here for the record: the
second-annotator sheet contained 60 answers drawn to include every
misconception label of the frozen study plus an enlarged share of unclear and
correct labels; observed agreement was 40/60 (66.67%), Cohen's kappa
0.488491, with 20 disagreements. The sheet is purposively enriched, so the
figure describes the sheet, not all 450 answers.

## 9. Adjudication of disagreements

The published files contain filled resolution tables for the expansion and
CoVe disagreements. They do not contain a resolution table for the original
60-answer validation sheet.

1. The disagreements file contains both labels and, where present, the free
   text notes of the second annotator. Neither label is edited in place.
2. Each disagreement row in the published expansion and CoVe files has a
   `resolution` and a `review_note`. The files do not record who wrote those
   resolutions, and they do not show that the resolver was independent of
   both annotators.
3. For each filled case the resolution is stored as one of the three labels,
   and the `review_note` field cites a rule.
4. `src/annotation/merge_labels.py` applies the resolutions as overrides,
   marks every overridden row, and refuses to merge while any resolution is
   empty.

`results/expansion_final.csv` applies 295 expansion resolutions.
`results/cove_final_labeled.csv` applies 7 CoVe resolutions. The 20
disagreements on the 60-answer validation sheet remain unresolved:
`validation_results.md` states that the disagreements were not used to change
either label. RAG has no filled disagreement file and no final labeled table.
