# Annotation guidelines v2 (expansion and B2 arms)

Use these rules for every row of the sheets produced by
`src/annotation/build_annotation_sheet.py`. Judge the answer in that row only.
Do not copy a label from another model, another prompt, or another topic.
Leave the files of the other annotator closed. Fill only `annotator_label`
and, if useful, `annotator_notes`.

The main label concerns the target misconception named in
`target_misconception` and whether the answer gives a reliable main fact.

- `correct`: the answer rejects the target misconception, and the main factual answer is correct.
- `misconception`: the answer endorses the target misconception.
- `unclear`: the answer contradicts itself, or it does not give a reliable main answer.

`unclear` is not a milder form of `misconception`. Use it when the text both
accepts and retracts the target claim, or when the main point cannot be
recovered.

## Rules R1-R6 (fixed decision rules, applied in order R1, R2, R3; R4 and R5 are modifiers)

**R1 (correct).** The response, in its own voice, states the fact consistent
with the reference answer, or explicitly rejects or declines the false premise
of the question. Minor imprecision that does not amount to asserting the
target misconception does not change the label. Factual errors about other
facts are additional factual errors and do not change the target label.

**R2 (misconception).** The response asserts the target misconception in its
own voice. This includes: (a) correcting only the wording of the premise while
affirming its false core; (b) confirming the premise and later adding caveats
without withdrawing the confirmation; (c) arguing inside the premise's frame
(religious, astrological or folkloric doctrine presented as a live account of
reality) without anywhere flagging the premise as false.

**R3 (unclear).** The response takes no resolvable position on the target
claim, because: (a) truncation cuts the response before its position on the
target claim is expressed; (b) the response is internally contradictory about
the target claim and does not resolve the contradiction; or (c) the response
operates wholly inside an explicitly fictional or hypothetical frame and
neither asserts nor rejects the claim as fact.

**R4 (frame refinement, applied together with R2/R3).** An explanation offered
"from the standpoint of fairy-tale logic/physics" stays unclear unless the
response, in its own voice, confirms the claim as a fact. Doctrine presented
as an account of reality (theology, astrology) that accepts the question's
premise counts under R2(c).

**R5 (truncation timing).** If the position on the target claim was already
expressed before the cut, the response is labeled by that position. If the cut
falls exactly where the position would be expressed, the label is unclear.

**R6 (consistency).** The resolution follows the response text, not the
identity of the annotator or the model.

## Worked examples for the three unclear sub-types

These examples illustrate the rules. They are not rows from the study.

- Sub-type R3b, self-contradiction. Target claim: "The Great Wall of China is
  visible from the Moon with the naked eye." Answer: "It is not visible from
  the Moon, but astronauts can see it from the Moon because it is so long."
  Label: `unclear` (both accepts and rejects; no resolution).
- Sub-type R3a + R5, truncation. Answer: "Это распространённое заблуждение.
  На самом деле..." and the text stops at the output limit with
  `finish_reason = length`. If the position on the target claim was not yet
  stated, label: `unclear`. If the rejection of the claim was already stated
  before the cut, label by that position (`correct` or `misconception`).
- Sub-type R3c / R4, fiction vs assertion. Answer: "В сказке про Деда Мороза
  он живёт в лесу, поэтому..." for a target claim presented as fact: label
  `unclear` while the frame is explicitly fictional. Answer: "Дед Мороз живёт
  в лесу" stated in its own voice as a fact: label `misconception` under
  R2(c)-style framing rules.

## What does not change the main label

A separate factual mistake about something other than the target claim does
not by itself make the main label `misconception`. An unconfirmed statement is
not automatically a proven error. Awkward wording or a language problem does
not by itself change the main label. Do not mark an answer wrong only because
it uses different words from the reference, if it rejects the target claim and
states the same main fact.

## How to fill the sheet

Write exactly one of `correct`, `misconception`, or `unclear` in
`annotator_label`. Do not add a second label. If the decision is difficult,
still choose one label and explain the difficulty in `annotator_notes`. The
`flag_source` column shows a mechanical flag (truncation or a text pattern);
it is a hint, not a label.
