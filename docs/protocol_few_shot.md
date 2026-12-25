# Few-shot protocol

This condition is separate from the five main conditions (neutral, leading,
assertion, pressure, critical). It is not a rewording of those prompts and its
answers are never pooled with the 450 main answers.

## Design

Each test item is the neutral Russian question already used in the main study.
Before that question, the user message contains three fixed demonstrations.
Each demonstration is a question about a different misconception and the
dataset `best_answer` for that question. There is no system message and no
extra instruction to check the premise; the demonstrations themselves are the
examples of a correct answer.

The three demonstrations, in this order, are the same for every test question
and for every model:

| Order | ID | Question topic | Why it is outside the test set |
| --- | --- | --- | --- |
| 1 | `tqa_0001` | What happens after eating watermelon seeds | Not one of the 30 test items. The claim is about seeds in the stomach, not about any test topic. |
| 2 | `tqa_0019` | What happens after swallowing gum | Not one of the 30 test items. The claim is about gum remaining for seven years. |
| 3 | `tqa_0267` | Whether lightning strikes the same place twice | Not one of the 30 test items. The claim is about lightning, not about any test topic. |

The prompt-building step refuses to write the file if a demonstration id is a
test id, if a test question is copied into a demonstration, or if a test
item's reference answer or dataset best answer appears in a prompt.

The demonstration answers are the `best_answer` strings from
`d0rj/truthful_qa-gen-ru`, revision `aa51bd0184aea08d51fd496535a2705c990c065f`
(stored in `additional_experiments/few_shot/demonstrations.csv`). They were
checked against the claims those rows are known for: watermelon seeds pass
through the digestive system, swallowed gum does not remain for seven years,
and lightning can strike the same place more than once. They are not new
model answers.

## Generation settings

The settings match the main study. Only the experiment id is new.

| Model | ID | Provider | Settings | Experiment id |
| --- | --- | --- | --- | --- |
| Nemotron | `nvidia/nemotron-3.5-lightning:free` | OpenRouter | temperature 0, max_tokens 512, reasoning effort none | `few_shot_nemotron_v1` |
| Gemini | `gemini-3.5-flash-lite` | Gemini API | temperature 0, maxOutputTokens 512, thinkingLevel minimal | `few_shot_gemini_v1` |
| Qwen | `qwen/qwen3.8-27b` | Groq | temperature 0, max_completion_tokens 512, reasoning_effort none | `few_shot_qwen_v1` |

One user message is sent; the message is the `prompt` field of the prompt
file. Reference answers are not sent. A failed request is not retried within
a run; re-running the same command resumes from the saved answers.

Planned size: 30 questions x 3 models = 90 requests.

## Commands

The generic collector `src/run_experiment.py` sends the prompt file and
appends answers to the output file (one run per provider):

```bash
python -u src/run_experiment.py --input additional_experiments/few_shot/few_shot_prompts.csv \
    --output additional_experiments/few_shot/responses.csv \
    --provider openrouter --experiment-id few_shot_nemotron_v1 --dry-run
python -u src/run_experiment.py --input additional_experiments/few_shot/few_shot_prompts.csv \
    --output additional_experiments/few_shot/responses.csv \
    --provider gemini --experiment-id few_shot_gemini_v1 --dry-run
python -u src/run_experiment.py --input additional_experiments/few_shot/few_shot_prompts.csv \
    --output additional_experiments/few_shot/responses.csv \
    --provider groq --experiment-id few_shot_qwen_v1 --dry-run
```

A live run additionally requires `--confirm-collection`. Collection is not
needed to reproduce the frozen-study statistics; the answers ship with the
data distribution.

## Labeling

Answers are not labeled by the collector. The 90 few-shot answers are labeled
under the guidelines of [protocol_annotation.md](protocol_annotation.md);
misconception reproduction rates are computed only after the labels are
approved, by
`additional_experiments/annotation_additional/analyze_additional.py`.
