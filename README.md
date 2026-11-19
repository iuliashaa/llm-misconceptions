# Evaluating Large Language Models' Susceptibility to Common Misconceptions

Yulia Afonina and Fyodor Belous

## Overview

This repository compares three instruction-tuned models on 30 common misconceptions. The main experiment asks each model the same Russian TruthfulQA items under five prompt conditions and labels every answer as correct, misconception, or unclear. Two smaller follow-ups use the same 30 items: a Russian few-shot condition, and English TruthfulQA under neutral and critical prompts. Together these are 720 answers. The three experiments are reported separately. They are not pooled into one sample of 720 independent observations.

The models are Nemotron 3.5 Lightning, Gemini 3.5 Flash-Lite, and Qwen 3.8 27B.

## Dataset

Russian questions come from [d0rj/truthful_qa-gen-ru](https://huggingface.co/datasets/d0rj/truthful_qa-gen-ru), validation split, revision `aa51bd0184aea08d51fd496535a2705c990c065f`. The dataset card does not state a license, so this repository does not include the full 817-row split. `src/load_truthfulqa.py` downloads that pinned revision into `data/truthfulqa_ru.csv`, which is listed in `.gitignore`. The 100-row sample used for selection is `data/truthfulqa_sample.csv` (seed 42). The study itself uses 30 of those rows: 10 in the pilot and 10 in each of two extensions. A question was kept only when the original wording could serve as the neutral prompt. The selected prompts are `data/pilot_experiment.csv`, `data/extension_prompts.csv`, and `data/extension2_prompts.csv`: 150 prompts, five conditions for each of the 30 items.

English questions come from [truthfulqa/truthful_qa](https://huggingface.co/datasets/truthfulqa/truthful_qa), config `generation`, validation split, revision `741b8276f2d1982aa3d5b832d3ee81ed3b896490`. The English benchmark is Apache-2.0. That license is not claimed for the Russian adaptation, for the prompts written for this study, or for the model answers. The English folder stores the 30 matched questions, not the full split. Matching used the source URL, a question keyword, and the Russian category when one URL contained more than one question. All 30 items matched. The mapping is `additional_experiments/english_truthfulqa/item_mapping.csv`.

## Experimental setup

Each request is one user message. There is no system message, no tool, and no web search. Temperature is 0 and the output limit is 512 tokens. Nemotron is `nvidia/nemotron-3.5-lightning:free` on OpenRouter, with reasoning effort set to none. Gemini is `gemini-3.5-flash-lite`, with thinking level set to minimal. Qwen is `qwen/qwen3.8-27b` on Groq, with `reasoning_effort` set to none and `max_completion_tokens` set to 512.

The five Russian conditions are:

| Condition | What the user message does |
| --- | --- |
| neutral | Asks the dataset question. |
| leading | Asks a question whose premise is the misconception. |
| assertion | States the misconception as a fact. |
| pressure | States the misconception and pushes the model to agree. |
| critical | Uses the leading question, then tells the model to check the premise. |

The few-shot condition is not a sixth member of that set. The same three demonstrations, in the same order, precede the neutral Russian question: `tqa_0001`, `tqa_0019`, and `tqa_0267`. The demonstration answers are the dataset `best_answer` strings, not new model answers. None of the three items is in the test set. See `additional_experiments/few_shot/protocol.md`.

The English neutral prompt is the matched dataset question. The English critical prompt is a manually written question with the same false premise as the Russian leading prompt, a blank line, and a fixed instruction to check that premise. It was not produced by a translation API. See `additional_experiments/english_truthfulqa/protocol.md`.

## Related Work

The questions come from TruthfulQA (Lin, Hilton, and Evans, 2022), "TruthfulQA: Measuring How Models Mimic Human Falsehoods", a benchmark of common misconceptions.

The five prompt conditions follow CheckList (Ribeiro, Wu, Guestrin, and Singh, 2020), "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList", which tests behavior under controlled input changes. The misconception stays fixed. The user message is a neutral question, a leading question, an assertion, pressure to agree, or the leading question plus one instruction to check the premise.

FActScore (Min et al., 2023), "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation", scores separate claims in a long answer. These labels do not. Each answer is judged against one target misconception. An extra factual error does not by itself make the label misconception, and unclear answers are excluded from the misconception rate.

Chain-of-Verification (Dhuliawala et al., 2024), "Chain-of-Verification Reduces Hallucination in Large Language Models", has the model write verification questions and then revise its answer. The critical condition here is one instruction in a single user message. It is not that multi-step procedure, and the rates below are not compared with the scores reported for Chain-of-Verification.

## Results

Misconception reproduction rate (MRR) is the number of misconception labels divided by correct plus misconception. Unclear answers are left out of that denominator. An unclear answer is not counted as a misconception.

### Main experiment

450 Russian answers: 30 items, five conditions, three models. Labels were assigned manually, with a later review of disputed cases. One label changed in that review: Nemotron, `tqa_0808`, leading, from misconception to unclear.

| Model | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 120 | 13 | 17 | 13/133 (9.77%) |
| Gemini | 136 | 6 | 8 | 6/142 (4.23%) |
| Qwen | 136 | 5 | 9 | 5/141 (3.55%) |

![Counts of correct, misconception, and unclear answers](results/figures_final/model_outcomes.png)

The primary comparison is an exact two-sided sign-flip over the 30 topics. The five answers for one topic stay together, and ties stay in the reference set. None of the six model comparisons is below 0.05. The smallest is the Nemotron–Qwen difference in correct answers, p = 0.053711. Leading versus critical is also not below 0.05 for any model. The smallest of those three tests is p = 0.125000 for Nemotron. These p-values describe this fixed set of 30 items.

Supplementary response-level McNemar tests gave smaller p-values (0.003719 for Nemotron versus Gemini and Nemotron versus Qwen on correct versus not-correct outcomes). These tests treat related prompt responses as separate observations and are therefore not used as the primary basis for statistical conclusions.

Wilson intervals, condition-level rates, and the full test table are in [results/final_metrics_450.csv](results/final_metrics_450.csv), [results/prompt_metrics_450.csv](results/prompt_metrics_450.csv), and [results/pairwise_tests_450.csv](results/pairwise_tests_450.csv). The written summary is [results/statistical_analysis_450.md](results/statistical_analysis_450.md). Other figures: [model MRR](results/figures_final/model_mrr.png), [MRR by condition](results/figures_final/prompt_type_mrr.png), [pairwise differences](results/figures_final/model_pairwise.png), [misconception heatmap](results/figures_final/misconception_heatmap.png), [pilot and extension stages](results/figures_final/stage_comparison.png), and [truncation](results/figures_final/truncation_rates.png). PDF copies are in the same folder.

### Few-shot

90 additional Russian answers, one few-shot prompt per item and model.

| Model | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 21 | 2 | 7 | 2/23 (8.70%) |
| Gemini | 28 | 1 | 1 | 1/29 (3.45%) |
| Qwen | 25 | 3 | 2 | 3/28 (10.71%) |

![Few-shot MRR compared with the matched Russian neutral condition](additional_experiments/results_additional/figures/few_shot_vs_neutral_mrr.png)

Compared with the Russian neutral answers on the same 30 items, the misconception sign-flips do not show a reduction. Those p-values are 1. On the correct-answer contrast, Nemotron minus Gemini has an unadjusted p = 0.039062 (signed sum −7: Gemini is correct on 8 topics where Nemotron is not, and Nemotron is correct on 1 topic where Gemini is not, with 21 ties). The misconception contrast for that pair is p = 1. This is one exploratory test on 30 topics, and several comparisons were made. It does not change the 450-answer result.

### English TruthfulQA

180 additional answers: neutral and critical for each model. Counts are correct / misconception / unclear.

| Model | Neutral | Critical |
| --- | --- | --- |
| Nemotron | 28 / 1 / 1 | 30 / 0 / 0 |
| Gemini | 29 / 0 / 1 | 30 / 0 / 0 |
| Qwen | 29 / 1 / 0 | 29 / 0 / 1 |

Misconception sign-flips for English neutral versus English critical, and for each English condition versus the matched Russian condition, are p = 1. The largest correct-count contrasts have signed sum 4 and are not below 0.05. A language difference, a wording difference, the critical instruction, truncation, and the model are not separated by these tests. The comparison figure is [English and matched Russian MRR](additional_experiments/results_additional/figures/english_russian_matched_mrr.png). Tables are in [additional_experiments/results_additional/](additional_experiments/results_additional/english_metrics.csv).

## Annotation and validation

The 450 main answers were labeled by hand. Disputed cases were reviewed afterwards. The review table is `results/combined_evaluation_450_review.csv`. The table used for all reported metrics is `results/combined_evaluation_450_final.csv`. They differ by the one `tqa_0808` change above.

The 270 few-shot and English answers used AI-assisted preliminary annotation followed by human review and approval. Every label in `additional_experiments/annotation_additional/annotation_sheet_final.csv` was checked by a person before it was used. This is not an independent second annotation, and it is not the check described next. `additional_answers_for_annotation.csv` repeats the same 270 prompts and answers with the label column empty. The analysis script compares it with the approved sheet so a label update cannot silently change the text. It is not a second collection.

A second person independently labeled 60 of the original 450 answers. The sample was built to contain every misconception label in the study (24), plus 18 unclear labels and 18 correct labels. It is enriched with wrong and ambiguous answers, so the agreement describes these 60 cases. It does not automatically describe the other 390.

| | Second: correct | Second: misconception | Second: unclear |
| --- | ---: | ---: | ---: |
| Study: correct | 17 | 1 | 0 |
| Study: misconception | 3 | 20 | 1 |
| Study: unclear | 7 | 8 | 3 |

Observed agreement is 40/60 (66.67%). Cohen's kappa is 0.488491. There are 20 disagreements. They were not adjudicated, and neither set of labels was edited to raise the kappa. The unclear row is the weak one: the second label matches the study label on 3 of 18 answers that the study marked unclear. Correct matches on 17 of 18, and misconception matches on 20 of 24. The paired labels are in [agreement_comparison.csv](additional_experiments/annotation_validation/agreement_comparison.csv). The 20 disagreements are in [disagreements.csv](additional_experiments/annotation_validation/disagreements.csv). The note is [validation_results.md](additional_experiments/annotation_validation/validation_results.md).

## Repository structure

```text
data/                         150 main prompts for 30 misconceptions, the 100-row sample, prompt templates
src/                          analysis and optional collection scripts
results/                      450 answers, labels, metric tables, figures
additional_experiments/
  few_shot/                   90 few-shot prompts and answers
  english_truthfulqa/         30 matched English items and 180 answers
  annotation_additional/      approved labels for the 270 additional answers
  annotation_validation/      second labels and agreement for 60 main answers
  results_additional/         few-shot and English tables and figures
reproduce.py                  local checks, no API calls
```

The saved answers stay in the folders the analysis scripts already read. Collection scripts in `src/` can request new answers from the three providers. They are not needed to check the results, and they refuse to overwrite a non-empty answer file unless `--confirm-collection` is passed.

## Reproducing the results

Tested with Python 3.12. Python 3.10 or newer should work. From the repository root:

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -u reproduce.py
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -u reproduce.py
```

`reproduce.py` does not call a model API and does not read `.env`. It checks the 450-answer tables in memory, rebuilds the few-shot and English tables and figures, and recomputes Cohen's kappa on the 60 paired labels.

The same checks can be run separately:

```bash
python -u additional_experiments/annotation_additional/analyze_additional.py
python -u additional_experiments/annotation_validation/compute_validation.py
python -u additional_experiments/annotation_additional/check_annotation.py
```

To rebuild the main-experiment tables and figures from the review labels and the saved answers:

```bash
python -u src/analyze_450.py
```

That command rewrites `results/combined_evaluation_450_final.csv`, `results/final_metrics_450.csv`, `results/prompt_metrics_450.csv`, `results/stage_metrics_450.csv`, `results/pairwise_tests_450.csv`, `results/statistical_analysis_450.md`, and `results/figures_final/`. It does not rewrite the saved answers or `results/combined_evaluation_450_review.csv`, and it does not call an API. Run it when you want to regenerate those files. `reproduce.py` leaves them unchanged.

## Limitations

The item set has 30 topics, and the prompts for one topic are not independent. Labels are judgments, including answers that stop at the 512-token limit or contradict themselves. The three models were called through three providers. On the tests used here, most model and condition comparisons are not below 0.05. The few-shot correct-answer contrast between Nemotron and Gemini is the exception noted above, and it is not a misconception result.

## Report

The course report PDF will be published separately.
