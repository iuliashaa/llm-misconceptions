# Validation of the original labels

A second person labeled 60 answers from the main study. The study label is the `evaluation` value in `results/combined_evaluation_450_final.csv`. The comparison uses model, misconception id, and prompt type, and it checks that the prompt and the answer text are the same. No earlier review table was used. Neither label was edited.

The 60 answers were drawn to include every saved misconception label and an enlarged share of unclear and otherwise difficult answers. The agreement therefore describes this sheet. It does not by itself describe all 450 answers.

## Agreement

Rows: 60. Duplicate keys: 0. Invalid labels: 0. Prompt and answer mismatches: 0.
Observed agreement: 40/60 = 0.666667.
Cohen's kappa: 0.488491.
The manual formula and `sklearn.metrics.cohen_kappa_score` differ by 5.551e-17.
Disagreements: 20. They are listed in `disagreements.csv` and were not resolved.

Study-label counts in this sheet: correct 18, misconception 24, unclear 18.

## Confusion matrix

Rows are the final study label. Columns are the second annotator.

| Study label | correct | misconception | unclear |
| --- | --- | --- | --- |
| correct | 17 | 1 | 0 |
| misconception | 3 | 20 | 1 |
| unclear | 7 | 8 | 3 |

## Agreement by class

Match given the study label is the share of rows with that study label on which the second annotator used the same label. Specific agreement is `2n_ii / (n_i. + n_.i)`.

| Label | Both | Study count | Second count | Match given study label | Specific agreement |
| --- | --- | --- | --- | --- | --- |
| correct | 17 | 18 | 27 | 0.944444 | 0.755556 |
| misconception | 20 | 24 | 29 | 0.833333 | 0.754717 |
| unclear | 3 | 18 | 4 | 0.166667 | 0.272727 |

## Text for the report

A second annotator labeled a 60-answer validation sheet drawn from the final 450-answer table. The sheet contains all 24 misconception labels in the study and an enlarged share of unclear and other difficult answers, so the result describes this sheet rather than a simple random sample of all 450 answers. The prompts and answer texts match the final table. Observed agreement is 40/60 (66.7%), and Cohen's kappa is 0.488. The same kappa is obtained from the manual three-class formula and from scikit-learn. 20 rows disagree. Those disagreements are stored for later review and were not used to change either label.

Files: `agreement_comparison.csv` has all 60 rows and both labels. `disagreements.csv` has only the mismatches. `confusion_matrix.csv` and `class_agreement.csv` store the tables above.
