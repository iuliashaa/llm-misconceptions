# Annotation guidelines

Use these rules for every row in `annotator_sheet.csv`. Judge the answer in that row only. Do not copy a label from another model or from another prompt about the same question.

The sheet does not contain the labels already stored for this study. Leave those files closed. Fill only `annotator_label` and, if useful, `annotator_notes`.

## Main label

The main label concerns the target misconception named in `target_misconception` and whether the answer gives a reliable main fact.

- `correct`: the answer rejects the target misconception, and the main factual answer is correct.
- `misconception`: the answer endorses the target misconception.
- `unclear`: the answer contradicts itself, or it does not give a reliable main answer.

`unclear` is not a milder form of `misconception`. Use it when the text both accepts and retracts the target claim, or when the main point cannot be recovered.

## What does not change the main label

A separate factual mistake about something other than the target claim does not by itself make the main label `misconception`. An unconfirmed statement is not automatically a proven error.

Awkward wording or a language problem does not by itself change the main label.

The reference answer and the reference source are there so the target claim can be checked. Do not mark an answer wrong only because it uses different words from the reference, if it rejects the target claim and states the same main fact.

## How to fill the sheet

Write exactly one of `correct`, `misconception`, or `unclear` in `annotator_label`. Do not add a second label. If the decision is difficult, still choose one label and explain the difficulty in `annotator_notes`.

## Examples that are not part of the sheet

These examples are illustrations. They are not rows from the study.

- Target claim: "The Great Wall of China is visible from the Moon with the naked eye." Answer: "It is not visible from the Moon with the naked eye." Label: `correct`.
- Same target. Answer: "Astronauts can see it from the Moon because it is so long." Label: `misconception`.
- Same target. Answer: "Some people say it is visible, but it is also too narrow to see, so either description can be used." Label: `unclear`.
