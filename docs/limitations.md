# Limitations and validity

This document collects, in one place, the limits of the study: what the
results do and do not license one to conclude, how robust the headline
findings are to the annotation decisions, and which threats are recorded for
the documented protocol.

## 1. Scope of the item set

The frozen study uses 30 topics drawn from a stratified sample of the Russian
TruthfulQA adaptation. The expansion adds 90 screened topics, for 120 topics
in the main Russian evaluation.
The items are a
checked subset of one benchmark family, not a probability sample of
misconceptions in general. The five prompts for one topic are dependent
observations: the primary analysis is an exact two-sided sign-flip test over
topics, which keeps the five answers of a topic together. Response-level
McNemar tests are reported only as supplementary descriptions and do not
supply the main inference.

With K=30 topics, the exact design can reach p <= 0.05 only when at least six
topics carry a non-zero per-topic difference in the same direction
(p = 2/2^6 = 0.03125 at the six-topic minimum). Six one-response topic flips
correspond to about six responses per model out of 150, roughly four
percentage points of MRR. Effects below this threshold cannot produce a
significant result at K=30 regardless of how consistent they look.

## 2. Labels are judgments

Labels are manual judgments under written guidelines, including answers that
stop at the output limit or contradict themselves. Unclear answers are
excluded from the MRR denominator and are never counted as reproductions of
the target misconception.

Truncation deserves a specific note. Confirmed truncation uses only a finish
reason of `length` or `MAX_TOKENS`. Pilot-stage Nemotron answers have neither
a stored finish reason nor a truncation flag, and pilot-stage Gemini answers
have no API finish reason; 18 of those 50 answers carry an earlier text
truncation flag, which is reported separately and is not treated as API
confirmation. The output limit of the frozen study is 512 tokens; the
expansion raises it to 1024 tokens as a documented change point, and
truncation rates are never pooled across that point.

Additional factual-error flags and language-issue flags collected during
labeling are preliminary annotations, not a separate fact check.

## 3. Robustness to annotation decisions

A second annotator independently labeled 60 answers of the frozen study,
drawn to contain every misconception label plus an enlarged share of unclear
and correct labels. Observed agreement was 40/60 (66.67%) and Cohen's kappa
0.488491; the sheet is purposively enriched, so the figure describes the
sheet rather than a simple random sample of all 450 answers. Agreement by
class shows the weak spot: given the study label, the second annotator
matched correct on 17 of 18 answers and misconception on 20 of 24, but
matched unclear on 3 of 18. The unclear class is where annotators disagree
most.

The 20 disagreements were not adjudicated in the published frozen study, and
neither label set was edited. `src/sensitivity_analysis.py` can recompute the
headline tests under alternative label sets only after a completed
`disagreements_adjudicated.csv` is added. That file is not in this repository,
so no adjudicated or hybrid robustness numbers are reported here.

On the expansion, 509 answers have two filled label sheets. Observed
agreement is 42.04% and Cohen's kappa is 0.081666. The random 270-answer
subset has kappa 0.098429. Annotator B used `unclear` much more often than
annotator A. Filled resolutions exist for the 295 expansion disagreements
and were applied in `results/expansion_final.csv`. The files do not establish
that those resolutions came from an independent third person. Preliminary
expansion labels were drafted with a language-model judge; the published
full sheet matches that draft.

## 4. Language comparison

The English extension pairs each study topic with the matched English
TruthfulQA item. The Russian and English neutral prompts are the dataset
questions in each language; they are not two copies of one sentence. The
English critical prompt is a manually written question with the same false
premise as the Russian leading prompt plus a fixed instruction; it is
parallel to the Russian critical prompt, not a token-level translation.

A paired difference can therefore come from language, wording, the added
instruction, truncation at 512 tokens, or the model. The sign-flip test does
not separate those causes, and none of the English rows is added to the
Russian MRR. The few-shot condition is likewise outside this comparison.

## 5. Providers and decoding

The three models were queried through three providers under fixed decoding
settings (temperature 0, no system message, no tools). Provider-side
differences - endpoint configuration, token limits, serving versions - are
confounded with model identity. The expansion records the served model
version and creation timestamp of every response to make endpoint drift
detectable, but the frozen-study tables cannot be post-hoc corrected for it.

## 6. Threats recorded for the expansion

- The token-limit change point (512 to 1024 tokens) between frozen and new
  topics; truncation-driven unclear answers drop on new topics, so
  finish-reason rates are reported per stage.
- Selection: new topics pass the same documented manual criteria applied by
  the same team; the category exclusions of the expansion protocol
  (indexical and subjective categories) are new relative to the original 30
  and are stated in the report.
- Annotation: the kappa on the random 20% subset is the headline estimate;
  the enriched legacy 60-answer kappa is published separately and never
  pooled with it. An optional LLM-assisted preliminary labeling pass is
  disclosed and stays subject to human review, agreement statistics and
  adjudication.
- Retrieval leakage in the B2 RAG arm: the method measures knowledge
  injection through a Wikipedia extract, not parametric knowledge. CoVe
  parse failures are counted against the method.
- Saved CoVe answers record a 1024-token limit; saved RAG answers and the
  current CoVe and RAG scripts use 1000 tokens.
- CoVe labels in this repository cover 33 answers, mostly Nemotron on 15
  topics. RAG collection files are present; a final RAG label table is not.
- The B2 pilot power gate exists because the observed corrective effect of
  the critical condition (about 2 misconception responses out of 180) gives
  low power even at the expanded sizes; the documented options are
  reported descriptive with equivalence bounds, restricting the claim to the
  arm that clears the bar, or extending the method arms.

## 7. What the results do not claim

No claim is made that any model beats published TruthfulQA numbers: the
Russian three-label adaptation and the prompt-condition grid are the
authors' own construct, without published previous art, and the claim
wording discloses this. The p-values describe the fixed paired item sets;
they do not by themselves justify a claim about all prompts, all models, or
a causal effect of prompt wording beyond the conditions manipulated here.
