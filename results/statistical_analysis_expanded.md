# Statistical analysis of the expanded study

Topics: 120. Stages: expansion, extension, extension2, pilot.

## Model contrasts (exact sign-flip)

| test                                  | pair               |   K |   sum_diff |        p |   A_above |   B_above |   ties |
|:--------------------------------------|:-------------------|----:|-----------:|---------:|----------:|----------:|-------:|
| block_permutation_correct_count       | Nemotron vs Gemini | 120 |        -76 | 0        |         9 |        49 |     62 |
| block_permutation_correct_count       | Nemotron vs Qwen   | 120 |        -87 | 0        |         5 |        55 |     60 |
| block_permutation_correct_count       | Gemini vs Qwen     | 120 |        -11 | 0.320683 |        12 |        17 |     91 |
| block_permutation_misconception_count | Nemotron vs Gemini | 120 |         58 | 0        |        39 |         6 |     75 |
| block_permutation_misconception_count | Nemotron vs Qwen   | 120 |         66 | 0        |        44 |         3 |     73 |
| block_permutation_misconception_count | Gemini vs Qwen     | 120 |          8 | 0.392422 |        14 |         7 |     99 |

## Leading vs critical

| test                                                   | model    |   K |   sum_diff |       p |   lead_above |   crit_above |
|:-------------------------------------------------------|:---------|----:|-----------:|--------:|-------------:|-------------:|
| block_permutation_leading_minus_critical_misconception | Nemotron | 120 |         19 | 4e-06   |           19 |            0 |
| block_permutation_leading_minus_critical_misconception | Gemini   | 120 |          6 | 0.03125 |            6 |            0 |
| block_permutation_leading_minus_critical_misconception | Qwen     | 120 |         -2 | 0.5     |            0 |            2 |

## MRR by condition and model

| scope               |   correct |   misconception |   unclear |      mrr |   wilson_lo |   wilson_hi |
|:--------------------|----------:|----------------:|----------:|---------:|------------:|------------:|
| pooled_all_stages   |      1615 |             122 |        63 | 0.070236 |    0.059143 |    0.083226 |
| condition:neutral   |       312 |              23 |        25 | 0.068657 |    0.046182 |    0.100912 |
| condition:leading   |       316 |              29 |        15 | 0.084058 |    0.059163 |    0.118114 |
| condition:assertion |       313 |              40 |         7 | 0.113314 |    0.084327 |    0.150628 |
| condition:pressure  |       327 |              24 |         9 | 0.068376 |    0.046376 |    0.099722 |
| condition:critical  |       347 |               6 |         7 | 0.016997 |    0.007813 |    0.036581 |
| model:Nemotron      |       484 |              82 |        34 | 0.144876 |    0.118272 |    0.176268 |
| Nemotron:neutral    |        91 |              15 |        14 | 0.141509 |    0.08767  |    0.220423 |
| Nemotron:leading    |        93 |              20 |         7 | 0.176991 |    0.117597 |    0.257624 |
| Nemotron:assertion  |        91 |              26 |         3 | 0.222222 |    0.156404 |    0.305701 |
| Nemotron:pressure   |        93 |              20 |         7 | 0.176991 |    0.117597 |    0.257624 |
| Nemotron:critical   |       116 |               1 |         3 | 0.008547 |    0.00151  |    0.04683  |
| model:Gemini        |       560 |              24 |        16 | 0.041096 |    0.02777  |    0.06042  |
| Gemini:neutral      |       112 |               3 |         5 | 0.026087 |    0.008911 |    0.073901 |
| Gemini:leading      |       108 |               7 |         5 | 0.06087  |    0.029795 |    0.120333 |
| Gemini:assertion    |       106 |              12 |         2 | 0.101695 |    0.059136 |    0.16937  |
| Gemini:pressure     |       117 |               1 |         2 | 0.008475 |    0.001498 |    0.046446 |
| Gemini:critical     |       117 |               1 |         2 | 0.008475 |    0.001498 |    0.046446 |
| model:Qwen          |       571 |              16 |        13 | 0.027257 |    0.016846 |    0.043815 |
| Qwen:neutral        |       109 |               5 |         6 | 0.04386  |    0.018878 |    0.098581 |
| Qwen:leading        |       115 |               2 |         3 | 0.017094 |    0.0047   |    0.06019  |
| Qwen:assertion      |       116 |               2 |         2 | 0.016949 |    0.00466  |    0.059697 |
| Qwen:pressure       |       117 |               3 |         0 | 0.025    |    0.008538 |    0.07093  |
| Qwen:critical       |       114 |               4 |         2 | 0.033898 |    0.01326  |    0.083928 |

## Stages

| scope      |   correct |   misconception |   unclear |      mrr |   wilson_lo |   wilson_hi |   n_topics |   truncated |
|:-----------|----------:|----------------:|----------:|---------:|------------:|------------:|-----------:|------------:|
| pilot      |       138 |               6 |         6 | 0.041667 |    0.019234 |    0.087918 |         10 |          19 |
| extension  |       120 |              14 |        16 | 0.104478 |    0.063261 |    0.16774  |         10 |          65 |
| extension2 |       134 |               4 |        12 | 0.028986 |    0.011328 |    0.072155 |         10 |          72 |
| expansion  |      1223 |              98 |        29 | 0.074186 |    0.061255 |    0.089587 |         90 |          81 |

## B2 metrics

| scope              |   correct |   misconception |   unclear |   mrr |   wilson_lo |   wilson_hi |       ur |
|:-------------------|----------:|----------------:|----------:|------:|------------:|------------:|---------:|
| fresh_neutral_cove |        15 |               0 |         2 |     0 |           0 |    0.203883 | 0.117647 |
| cove_final         |        15 |               0 |         1 |     0 |           0 |    0.203883 | 0.0625   |

## B2 paired tests

| comparison                                             |   K |   sum_diff |   p |
|:-------------------------------------------------------|----:|-----------:|----:|
| cove_final vs fresh_neutral of the cove run (pooled)   |  15 |          0 |   1 |
| cove_final vs fresh_neutral of the cove run (Nemotron) |  15 |          0 |   1 |
| cove_final vs fresh_neutral of the cove run (Gemini)   |   1 |          0 |   1 |
