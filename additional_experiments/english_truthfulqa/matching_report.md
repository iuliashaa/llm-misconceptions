# English TruthfulQA match

Dataset: `truthfulqa/truthful_qa`.
Revision: `741b8276f2d1982aa3d5b832d3ee81ed3b896490`.
Config and split: generation / validation.
The English TruthfulQA benchmark is Apache-2.0. This folder stores only the matched study questions, not the full split.

A row is matched when the source URL and a question keyword identify one English question. If that pair identifies several rows, the Russian category is used to keep the one row of the same category. Row order is not used. A later category-and-keyword search is used only when the source URL identifies nothing.
The numeric id was not used as the match key. `index_equals_id_minus_one` only records whether the matched row also sits at that position.

Matched items: 30 of 30.
Index also agrees with id minus one: 30.

Neutral prompts are the English question strings from the matched rows.
Critical prompts are a manually written English question with the same false premise as the Russian leading prompt, a blank line, and a fixed English instruction. They were not produced by sending the Russian prompts through a translation API.

Excluded items:
- none
