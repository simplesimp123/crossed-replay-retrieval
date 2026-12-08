# Saved-prediction extension audit

All results below reuse existing predictions. No model inference, TF-IDF fitting, or retrieval search was run.

## Trajectories among initially correct queries

Never wrong, recovered, and final wrong form a disjoint exhaustive partition of stage-0-correct queries. Recovered means wrong at a measured intermediate stage but correct at the final stage. Final wrong includes any path ending wrong, including a possible earlier recovery and later relapse. Ever wrong = recovered + final wrong. The five measurements cannot detect errors between measured bank fractions.

Rates below are mean ± sample SD across five bank orders. Percentage values have all queries as denominator unless explicitly conditional.

| Dataset | State | Ever wrong (%) | Final wrong (%) | Recovered (%) | Ever wrong / initially correct (%) |
|---|---|---:|---:|---:|---:|
| banking77 | lexical01 | 13.23 ± 0.69 | 6.95 ± 0.44 | 6.27 ± 0.31 | 24.66 ± 1.13 |
| banking77 | lexical10 | 2.83 ± 0.36 | 2.38 ± 0.34 | 0.45 ± 0.13 | 5.28 ± 0.63 |
| banking77 | lexical11 | 12.74 ± 0.82 | 7.06 ± 0.27 | 5.68 ± 0.70 | 23.75 ± 1.38 |
| banking77 | neural | 4.24 ± 0.14 | 2.23 ± 0.12 | 2.01 ± 0.08 | 5.06 ± 0.19 |
| clinc150 | lexical01 | 11.23 ± 0.30 | 5.64 ± 0.20 | 5.58 ± 0.27 | 17.42 ± 0.26 |
| clinc150 | lexical10 | 3.50 ± 0.30 | 2.99 ± 0.20 | 0.51 ± 0.15 | 5.43 ± 0.42 |
| clinc150 | lexical11 | 11.35 ± 0.27 | 7.11 ± 0.14 | 4.24 ± 0.24 | 17.62 ± 0.24 |
| clinc150 | neural | 6.98 ± 0.30 | 4.17 ± 0.28 | 2.81 ± 0.23 | 8.42 ± 0.33 |

## Scorer effects

Old-bank scorer effect is 100(A10−A00); new-bank scorer effect is 100(A11−A01). Their difference is the factorial interaction. Values are paired within each seed before aggregation. The scorer refresh changes the vocabulary as well as IDF weights.

| Dataset | Old-bank scorer effect (pp) | New-bank scorer effect (pp) | Interaction (pp) |
|---|---:|---:|---:|
| banking77 | -0.69 ± 0.35 | 1.73 ± 0.56 | 2.42 ± 0.36 |
| clinc150 | -1.50 ± 0.35 | -1.24 ± 0.22 | 0.26 ± 0.41 |

## Strict score increases versus exact ties

This attribution is valid only for the fixed-scorer states lexical01 and neural. A final regression must select a newly added row. The new winner either has a strictly larger saved cosine than the initial winner, or ties exactly and wins by its smaller original row ID. Equality uses saved float32 values without rounding.

| Dataset | State | Final regressions, mean count | Strict-higher, mean count | Exact-tie, mean count |
|---|---|---:|---:|---:|
| banking77 | lexical01 | 214.2 | 214.2 | 0.0 |
| banking77 | neural | 68.8 | 68.8 | 0.0 |
| clinc150 | lexical01 | 254.0 | 252.0 | 2.0 |
| clinc150 | neural | 187.6 | 187.6 | 0.0 |

The score-increase quantiles are per-seed distributions within final regressions. Their aggregate file averages the seed-level quantiles; it is not a pooled quantile. A score increase is not a class margin, because archived top-1 results omit best competing correct/incorrect scores.

## Adjacent transitions and pattern counts

Adjacent losses and gains compare actual predictions at stage t−1 and t. They use all queries as denominator. For each row, the accuracy change equals gains minus losses divided by test size. Summing adjacent losses counts loss events, not unique queries. All sixteen possible five-bit correctness patterns beginning with 1 are emitted, including zeros, so means and SDs use five seeds for each pattern.

## Illustrative examples

For each dataset at seed 0, choose the lowest original test-row index that is correct initially and wrong at the final stage, separately for lexical01 and neural. Also choose the lowest original test-row index in neural that is correct initially, wrong at one or more intermediate stages, and correct at the final stage. Include all five saved stages. These deterministic examples illustrate possible paths; they are not a representative sample or selected for a semantic theme.

Query and training-record text is copied from the local official split by original zero-based row index. Each prediction is checked against the corresponding training-record label. The file includes exact saved cosines and tie counts for every stage.

## Verification and scope

Read 100 prediction archives and checked 250 state prediction arrays (947,500 query-stage records, including the replay state 00). All partition, gain/loss, scorer-interaction, shared-bank, retrieval-label, and strict/tie attribution assertions passed. Source hashes and explicit denominators are in metadata.json. Observed variation is variation over five bank samples/orders, not a confidence interval over new datasets. This remains a retrieval diagnostic, not an LLM generation or full continual-learning benchmark.
