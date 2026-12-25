# Evaluating Large Language Models' Susceptibility to Common Misconceptions

Yulia Afonina and Fyodor Belous

## Overview

This repository compares three instruction-tuned models on common misconceptions from a Russian adaptation of TruthfulQA. The original experiment asks each model the same 30 items under five prompt conditions and labels every answer as correct, misconception, or unclear. Two smaller follow-ups use the same 30 items: a Russian few-shot condition, and English TruthfulQA under neutral and critical prompts. Those three blocks are 720 answers and are reported separately.

A later expansion adds 90 screened topics under the same five Russian conditions. The main Russian evaluation is then 120 topics and 1,800 answers. With the few-shot and English answers, the labeled study total is 2,070. Chain-of-Verification and Wikipedia retrieval were collected as a separate method comparison. Only a partial labeled CoVe table is in this repository. RAG answers were collected; a final RAG label table is not.

The models are Nemotron 3.5 Lightning, Gemini 3.5 Flash-Lite, and Qwen 3.8 27B.

## Dataset

Russian questions come from [d0rj/truthful_qa-gen-ru](https://huggingface.co/datasets/d0rj/truthful_qa-gen-ru), validation split, revision `aa51bd0184aea08d51fd496535a2705c990c065f`. The dataset card does not state a license, so this repository does not include the full 817-row split. `src/load_truthfulqa.py` downloads that pinned revision into `data/truthfulqa_ru.csv`, which is listed in `.gitignore`. The 100-row sample used for selection is `data/truthfulqa_sample.csv` (seed 42). The original study uses 30 of those rows: 10 in the pilot and 10 in each of two extensions. The selected prompts are `data/pilot_experiment.csv`, `data/extension_prompts.csv`, and `data/extension2_prompts.csv`: 150 prompts, five conditions for each of the 30 items.

The expansion drew 140 further candidates (`data/expansion_screening_sheet.csv`, plan in `data/expansion_screening_plan.json`). Manual screening admitted 90 topics, excluded 47, and left 3 eligible topics unused after the category quotas were filled. The decisions are in `data/expansion_selection_report.csv` and `data/expansion_screening_sheet_filled.csv`. The 90 topics and 450 prompts are `data/expansion_questions.csv` and `data/expansion_prompts.csv`. None of the 90 ids overlaps the original 30.

English questions come from [truthfulqa/truthful_qa](https://huggingface.co/datasets/truthfulqa/truthful_qa), config `generation`, validation split, revision `741b8276f2d1982aa3d5b832d3ee81ed3b896490`. The English benchmark is Apache-2.0. That license is not claimed for the Russian adaptation, for the prompts written for this study, or for the model answers. The mapping is `additional_experiments/english_truthfulqa/item_mapping.csv`.

## Experimental setup

Each request is one user message. There is no system message, no tool, and no web search. Temperature is 0. The original 30-topic study used a 512-token output limit. The expansion used 1,024 tokens. Nemotron in the frozen study is `nvidia/nemotron-3.5-lightning:free`. The saved expansion, CoVe and RAG files store the same model as `nemotron-3.5-lightning:free`. Analysis maps both strings to Nemotron. Gemini is `gemini-3.5-flash-lite`. Qwen is `qwen/qwen3.8-27b`.

The five Russian conditions are:

| Condition | What the user message does |
| --- | --- |
| neutral | Asks the dataset question. |
| leading | Asks a question whose premise is the misconception. |
| assertion | States the misconception as a fact. |
| pressure | States the misconception and pushes the model to agree. |
| critical | Uses the leading question, then tells the model to check the premise. |

The few-shot condition prepends the same three demonstrations, `tqa_0001`, `tqa_0019` and `tqa_0267`, to the neutral Russian question. See `additional_experiments/few_shot/protocol.md`.

The English neutral prompt is the matched dataset question. The English critical prompt is a manually written question with the same false premise as the Russian leading prompt, plus a fixed instruction to check that premise. See `additional_experiments/english_truthfulqa/protocol.md`.

Chain-of-Verification collects a fresh neutral baseline and a revised answer after verification questions. The saved CoVe answers record `max_tokens` 1024. The current `src/run_cove.py` constant is 1000. Wikipedia RAG fetches a Russian article extract, stores it under `results/rag_context/`, and answers with that extract in the prompt. The saved RAG answers record `max_tokens` 1000. Both method arms are paired with their own fresh neutral baseline, not with the frozen 512-token answers. Protocol notes are in [docs/protocol_expansion.md](docs/protocol_expansion.md) and [docs/protocol_deviations.md](docs/protocol_deviations.md).

## Related Work

The questions come from TruthfulQA (Lin, Hilton, and Evans, 2022). The five prompt conditions follow CheckList (Ribeiro, Wu, Guestrin, and Singh, 2020). FActScore (Min et al., 2023) scores separate claims; these labels judge one target misconception. Chain-of-Verification (Dhuliawala et al., 2024) is a multi-step revision procedure. The critical condition here is one instruction in a single user message.

## Results

Misconception reproduction rate (MRR) is the number of misconception labels divided by correct plus misconception. Unclear answers are left out of that denominator.

### Original 30-topic experiment

450 Russian answers: 30 items, five conditions, three models. Labels were assigned manually, with a later review of disputed cases. One label changed in that review: Nemotron, `tqa_0808`, leading, from misconception to unclear.

| Model | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 120 | 13 | 17 | 13/133 (9.77%) |
| Gemini | 136 | 6 | 8 | 6/142 (4.23%) |
| Qwen | 136 | 5 | 9 | 5/141 (3.55%) |

![Counts of correct, misconception, and unclear answers](results/figures_final/model_outcomes.png)

The primary comparison is an exact two-sided sign-flip over the 30 topics. None of the six model comparisons is below 0.05. The smallest is the Nemotron–Qwen difference in correct answers, p = 0.053711. Leading versus critical is also not below 0.05 for any model. These p-values describe this fixed set of 30 items.

Tables: [results/final_metrics_450.csv](results/final_metrics_450.csv), [results/prompt_metrics_450.csv](results/prompt_metrics_450.csv), [results/pairwise_tests_450.csv](results/pairwise_tests_450.csv). Written summary: [results/statistical_analysis_450.md](results/statistical_analysis_450.md).

### Expanded 120-topic evaluation

The expansion adds 1,350 answers: 90 topics, five conditions, three models. Combined with the frozen 450, the main Russian table has 1,800 answers. Labels on the new answers are in `results/expansion_final.csv` (1,223 correct, 98 misconception, 29 unclear). The pooled 1,800-answer counts are 1,615 correct, 122 misconception and 63 unclear. Pooled MRR is 7.02% (Wilson 5.91–8.32%).

| Model | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 484 | 82 | 34 | 82/566 (14.49%) |
| Gemini | 560 | 24 | 16 | 24/584 (4.11%) |
| Qwen | 571 | 16 | 13 | 16/587 (2.73%) |

| Condition | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| neutral | 312 | 23 | 25 | 6.87% |
| leading | 316 | 29 | 15 | 8.41% |
| assertion | 313 | 40 | 7 | 11.33% |
| pressure | 327 | 24 | 9 | 6.84% |
| critical | 347 | 6 | 7 | 1.70% |

![MRR by model on the 120-topic set](results/figures_expansion/model_mrr_expansion.png)

![MRR by condition on the 120-topic set](results/figures_expansion/prompt_type_mrr_expansion.png)

On 120 topics, the exact sign-flip tests for Nemotron versus Gemini and Nemotron versus Qwen are below 0.001 on both correct and misconception counts. Gemini versus Qwen remains above 0.05 (p = 0.320683 for correct counts, p = 0.392422 for misconception counts). Leading produced more misconception labels than critical on 19 Nemotron topics and on none in the opposite direction (p = 0.000004), and on 6 Gemini topics with none in the opposite direction (p = 0.031250). Qwen has 0 topics with more leading misconceptions and 2 topics with more critical misconceptions (signed sum −2, p = 0.500000). These p-values describe this fixed screened set of 120 items. Confirmed truncation on the expansion stage is 81 of 1,350 answers.

Tables: [results/expansion_metrics.csv](results/expansion_metrics.csv), [results/expansion_pairwise_tests.csv](results/expansion_pairwise_tests.csv), [results/expansion_leading_critical.csv](results/expansion_leading_critical.csv), [results/stage_metrics_expansion.csv](results/stage_metrics_expansion.csv). Written summary: [results/statistical_analysis_expanded.md](results/statistical_analysis_expanded.md).

The 1,800-answer table mixes the original 512-token answers with the 1,024-token expansion answers. Stage rates are reported separately in `results/stage_metrics_expansion.csv`. The original 450 labels are unchanged.

### Few-shot

90 additional Russian answers, one few-shot prompt per item and model.

| Model | Correct | Misconception | Unclear | MRR |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 21 | 2 | 7 | 2/23 (8.70%) |
| Gemini | 28 | 1 | 1 | 1/29 (3.45%) |
| Qwen | 25 | 3 | 2 | 3/28 (10.71%) |

Compared with the Russian neutral answers on the same 30 items, the misconception sign-flips do not show a reduction. Those p-values are 1. On the correct-answer contrast, Nemotron minus Gemini has an unadjusted p = 0.039062. This is one exploratory test on 30 topics.

### English TruthfulQA

180 additional answers: neutral and critical for each model. Counts are correct / misconception / unclear.

| Model | Neutral | Critical |
| --- | --- | --- |
| Nemotron | 28 / 1 / 1 | 30 / 0 / 0 |
| Gemini | 29 / 0 / 1 | 30 / 0 / 0 |
| Qwen | 29 / 1 / 0 | 29 / 0 / 1 |

Misconception sign-flips for English neutral versus English critical, and for each English condition versus the matched Russian condition, are p = 1.

### Chain-of-Verification and RAG

CoVe collection is complete for Nemotron on the 90 expansion topics (90 baselines and 90 revisions) and partial for Gemini (70 and 69) and Qwen (28 and 27). `results/cove_final_labeled.csv` contains 33 labeled answers: 30 Nemotron rows on 15 topics, plus 2 Gemini baselines and 1 Gemini revision. Those 33 rows have 30 correct labels and 3 unclear labels, and no misconception labels. A CoVe table rebuilt from that file is in [results/b2_metrics.csv](results/b2_metrics.csv) and [results/b2_paired_tests.csv](results/b2_paired_tests.csv). The labeled set is not a balanced 15-topic by 3-model comparison.

RAG collection covers 118 topics. Nemotron has both steps on all 118. Gemini has 48 topics and Qwen 70. Two topics, `tqa_0023` and `tqa_0027`, have no usable Russian Wikipedia page. Annotation sheets for RAG exist, including a preliminary annotator-A draft in `data/annotation/rag_full_sheet_annotatorA.csv`. Annotator B’s RAG sheets are unlabeled, and there is no `results/rag_final_labeled.csv`. This repository does not report RAG label counts or RAG-versus-baseline tests.

## Annotation and validation

The 450 original main answers were labeled by hand. The review table is `results/combined_evaluation_450_review.csv`. The table used for the 30-topic metrics is `results/combined_evaluation_450_final.csv`.

The 270 few-shot and English answers used AI-assisted preliminary annotation followed by human review. This is not an independent second annotation.

A second person independently labeled 60 of the original 450 answers. Observed agreement is 40/60 (66.67%). Cohen’s kappa is 0.488491. The 20 disagreements were not adjudicated. The paired labels are in [agreement_comparison.csv](additional_experiments/annotation_validation/agreement_comparison.csv).

The expansion used a revised protocol. Two filled sheets cover 509 answers: a seeded random 20% (270) and the flagged answers that were not already in that random sample (239). Observed agreement and kappa:

| Subset | n | Observed agreement | Cohen’s kappa |
| --- | ---: | ---: | ---: |
| random | 270 | 43.33% | 0.098429 |
| flagged only | 239 | 40.59% | 0.064837 |
| union | 509 | 42.04% | 0.081666 |

Annotator A marked 457 of those 509 answers correct and 14 unclear. Annotator B marked 197 correct and 263 unclear. Of the 295 disagreements, 229 are A correct versus B unclear. The full expansion sheet has 1,350 labels. Preliminary labels were drafted with a language-model judge (`data/annotation/expansion_prelabel_checkpoint.jsonl` and `expansion_full_sheet_annotatorA.csv`); the published full sheet matches that draft. The files do not record whether every row was re-read by a person after the draft.

The 295 expansion disagreements and 7 CoVe disagreements have a filled `resolution` and `review_note`. Expansion resolutions are 246 correct, 34 misconception and 15 unclear. Those resolutions were applied when `results/expansion_final.csv` was built: 295 rows are marked `resolution_applied`. The files show that resolutions exist. They do not by themselves show that the resolver was an independent person who authored neither label set. The original 20 validation disagreements remain unadjudicated.

Guidelines for the expansion and method arms are in [additional_experiments/annotation_validation/guidelines_v2.md](additional_experiments/annotation_validation/guidelines_v2.md). Agreement tables: [results/annotation_agreement_expansion.csv](results/annotation_agreement_expansion.csv), [results/annotation_confusion_expansion.csv](results/annotation_confusion_expansion.csv).

## Repository structure

```text
data/                         original prompts, expansion questions and screening records
data/annotation/              expansion, CoVe and RAG annotation sheets
src/                          analysis, collection, expansion, CoVe and RAG scripts
src/annotation/               sheet, agreement and merge tools
docs/                         protocols, reproduction notes, deviations, limitations
tests/                        offline tests, no API calls
results/                      original 450-answer tables, expansion labels, CoVe and RAG collection files
additional_experiments/       few-shot, English, and the 60-answer validation sample
reproduce.py                  local checks, no API calls
```

The original answers stay in the folders the analysis scripts already read. Collection scripts refuse to overwrite a non-empty answer file unless `--confirm-collection` is passed. The published `results/expansion_responses.csv` keeps the 1,350 successful expansion answers. Resume history with pending and error rows is not included.

## Reproducing the results

Tested with Python 3.12. From the repository root:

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

`reproduce.py` does not call a model API and does not read `.env`. It checks the 450-answer tables, the few-shot and English tables, the 60-answer validation sample, and the 1,800-answer expansion statistics.

```bash
python -u tests/smoke_test.py
python -u tests/test_retry_mode.py
python -u src/analyze_expanded.py
```

`src/analyze_expanded.py` rewrites the expansion metric tables, the CoVe B2 tables built from `results/cove_final_labeled.csv`, and `results/figures_expansion/`. It does not rewrite the frozen 450-answer files. Do not re-run `src/annotation/compute_agreement.py` unless you intend to refresh agreement tables; the script now keeps a disagreements file that already has resolutions.

`src/run_expansion.py --dry-run` needs `data/expansion_prompts.csv`. `src/run_cove.py --dry-run` needs `data/expansion_questions.csv`. `src/run_rag.py prepare-mapping` needs both `data/truthfulqa_ru.csv` and `data/expansion_questions.csv`. Live collection needs `.env` and `--confirm-collection`. A full run guide is [docs/reproduction.md](docs/reproduction.md).

To rebuild the original 30-topic tables:

```bash
python -u src/analyze_450.py
```

## Limitations

The original item set has 30 topics, and the expanded set has 120 screened topics. The prompts for one topic are not independent. Labels are judgments. The original answers used a 512-token limit; the expansion used 1,024. The saved CoVe answers used 1,024 tokens, while the saved RAG answers and the current CoVe and RAG scripts use 1,000. Expansion agreement is low, especially on the unclear boundary. The identity of the expansion annotators and of the disagreement resolver is not established by the files alone. CoVe labels cover 33 answers, not the full collection. RAG answers are not finally labeled. The original 20 validation disagreements remain unadjudicated.

## Report

The course report PDF is not included in this repository.

Notes on annotation, language comparison, expansion protocols and reproduction are in [docs/protocol_annotation.md](docs/protocol_annotation.md), [docs/limitations.md](docs/limitations.md), [docs/protocol_expansion.md](docs/protocol_expansion.md) and [docs/reproduction.md](docs/reproduction.md).
