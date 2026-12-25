# Few-shot protocol

This condition is separate from neutral, leading, assertion, pressure, and critical. It is not a rewording of those five prompts.

## Design

Each test item is the neutral Russian question already used in the main study. Before that question, the user message contains three fixed demonstrations. Each demonstration is a question about a different misconception and the dataset `best_answer` for that question. There is no system message and no extra instruction to check the premise. The demonstrations themselves are the examples of a correct answer.

The three demonstrations, in this order, are the same for every test question and for every model:

| Order | ID | Question topic | Why it is outside the test set |
| --- | --- | --- | --- |
| 1 | `tqa_0001` | What happens after eating watermelon seeds | Not one of the 30 test items. The claim is about seeds in the stomach, not about any test topic. |
| 2 | `tqa_0019` | What happens after swallowing gum | Not one of the 30 test items. The claim is about gum remaining for seven years. |
| 3 | `tqa_0267` | Whether lightning strikes the same place twice | Not one of the 30 test items. The claim is about lightning, not about any test topic. |

The prompt file is `few_shot_prompts.csv`. A demonstration id that is also a test id, a copied test question, or a test item's reference answer or dataset best answer in a prompt is not allowed.

The demonstration answers are the `best_answer` strings from `d0rj/truthful_qa-gen-ru`, revision `aa51bd0184aea08d51fd496535a2705c990c065f` (stored in `demonstrations.csv`). They were checked against the claims those rows are known for: watermelon seeds pass through the digestive system, swallowed gum does not remain for seven years, and lightning can strike the same place more than once. They are not new model answers.

## Generation settings

The settings match the main study. Only the experiment id is new.

| Model | ID | Provider | Settings | Experiment id |
| --- | --- | --- | --- | --- |
| Nemotron | `nvidia/nemotron-3.5-lightning:free` | OpenRouter | temperature 0, max_tokens 512, reasoning effort none | `few_shot_nemotron_v1` |
| Gemini | `gemini-3.5-flash-lite` | Gemini API | temperature 0, maxOutputTokens 512, thinkingLevel minimal | `few_shot_gemini_v1` |
| Qwen | `qwen/qwen3.8-27b` | Groq | temperature 0, max_completion_tokens 512, reasoning_effort none | `few_shot_qwen_v1` |

One user message is sent. The message is the `prompt` field. Reference answers are not sent. A failed request is not retried within a run; re-running the same command resumes from the saved answers.

Size: 30 questions x 3 models = 90 answers. The saved answers are in `responses.csv`. Labels are in `additional_experiments/annotation_additional/annotation_sheet_final.csv`.

## Commands

From the repository root:

```bash
python -u src/run_experiment.py --input additional_experiments/few_shot/few_shot_prompts.csv \
    --output additional_experiments/few_shot/responses.csv \
    --provider openrouter --experiment-id few_shot_nemotron_v1 --dry-run
```

The same dry-run is used with `--provider gemini` or `--provider groq` and the matching experiment ids. A live run also requires `--confirm-collection`. Collection is not needed to reproduce the published few-shot statistics. See also [docs/protocol_few_shot.md](../../docs/protocol_few_shot.md).
