# LLM add-ons L3 (imagined near-miss negatives) and L4 (grounded regeneration)

nDCG@10 × 100 on the test sets; generator and judge nvidia/nemotron-3.5-lightning-30b-a3b (batch judging, threshold 0.2). Marks compare with the default Grounded HyDE run (γ = 0.15 orthogonal + HyDE): paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected over all 15 tests below; ↑/↓ better/worse with * both p < 0.05, ** both p < 0.01. Requests/q = all LLM requests behind a row, per dataset in column order.

## Reference

| configuration | trec-covid | requests/q |
|---|---|---|
| Hybrid BM25 + Contriever (the judged list) | 58.1 | 0.00 |
| HyDE (seed 0) | 56.4 | 1.00 |
| Grounded HyDE default (γ=0.15 ortho, corpus negatives; stored run) | 66.1 | 2.00 |
| Grounded HyDE, γ = 0 (no negatives) | 64.7 | 2.00 |

## L3: imagined near-miss negatives

| configuration | trec-covid | requests/q |
|---|---|---|
| HyDE + imagined negatives, no judge (γ=0.15 ortho) | 55.5 | 2.00 |
| HyDE + imagined negatives, no judge (γ=0.5 plain) | 50.1 ↓** | 2.00 |
| Grounded HyDE, corpus negatives (γ=0.15 ortho) | 66.1 | 2.00 |
| Grounded HyDE, imagined negatives (γ=0.15 ortho) | 63.9 | 3.00 |
| Grounded HyDE, both negatives (γ=0.15 ortho) | 65.3 | 3.00 |
| Grounded HyDE, corpus negatives (γ=0.5 plain) | 68.5 | 2.00 |
| Grounded HyDE, imagined negatives (γ=0.5 plain) | 58.4 ↓** | 3.00 |
| Grounded HyDE, both negatives (γ=0.5 plain) | 63.1 | 3.00 |

## L4: grounded regeneration (text space vs embedding space)

| configuration | trec-covid | requests/q |
|---|---|---|
| Text space only: HyDE vector from the rewrites | 63.0 | 3.00 |
| Text + embedding space: Rocchio γ=0, rewrites as δ | 65.5 | 3.00 |
| Text + embedding space: Rocchio γ=0.15 ortho, rewrites as δ | 66.4 | 3.00 |
| Text + embedding space: Rocchio γ=0.5 plain, rewrites as δ | 68.9 | 3.00 |
| Rewrites as δ + corpus and imagined negatives (γ=0.15 ortho) | 65.6 | 4.00 |

## All tests

| dataset | system | vs | n | mean | baseline | Δ | t_p (Holm) | wilcoxon_p (Holm) | sig |
|---|---|---|---|---|---|---|---|---|---|
| trec-covid | l3.nojudge.g0.15.ortho | default | 50 | 55.54 | 66.15 | -10.61 | 0.131 | 0.192 |  |
| trec-covid | l3.nojudge.g0.15.ortho | hyde | 50 | 55.54 | 56.42 | -0.87 | 1 | 0.989 |  |
| trec-covid | l3.nojudge.g0.5.plain | default | 50 | 50.12 | 66.15 | -16.03 | 0.00204 | 0.00359 | ** |
| trec-covid | l3.nojudge.g0.5.plain | hyde | 50 | 50.12 | 56.42 | -6.29 | 0.0598 | 0.0675 |  |
| trec-covid | l3.imagined.g0.15.ortho | default | 50 | 63.91 | 66.15 | -2.24 | 0.0285 | 0.146 |  |
| trec-covid | l3.both.g0.15.ortho | default | 50 | 65.27 | 66.15 | -0.88 | 0.257 | 0.478 |  |
| trec-covid | l3.corpus.g0.5.plain | default | 50 | 68.48 | 66.15 | 2.33 | 0.24 | 0.281 |  |
| trec-covid | l3.imagined.g0.5.plain | default | 50 | 58.45 | 66.15 | -7.70 | 7.02e-05 | 0.000363 | ** |
| trec-covid | l3.both.g0.5.plain | default | 50 | 63.05 | 66.15 | -3.10 | 0.0747 | 0.0799 |  |
| trec-covid | l4.text | default | 50 | 63.03 | 66.15 | -3.12 | 1 | 1 |  |
| trec-covid | l4.text | hyde | 50 | 63.03 | 56.42 | 6.61 | 0.24 | 0.487 |  |
| trec-covid | l4.both.g0 | default | 50 | 65.48 | 66.15 | -0.67 | 1 | 1 |  |
| trec-covid | l4.both.g0.15.ortho | default | 50 | 66.45 | 66.15 | 0.30 | 1 | 1 |  |
| trec-covid | l4.both.g0.5.plain | default | 50 | 68.92 | 66.15 | 2.77 | 0.226 | 0.223 |  |
| trec-covid | l3l4.g0.15.ortho | default | 50 | 65.62 | 66.15 | -0.53 | 1 | 1 |  |

## LLM requests per stage

| dataset | stage | requests | new_requests | requests/q | prompt_tokens/q | completion_tokens/q | latency_s/request | wall_s | 429s_so_far |
|---|---|---|---|---|---|---|---|---|---|
| trec-covid | judge top-k (replayed from cache) | 50 | 0 | 1.00 | 2209.80 | 40.00 | 1.63 | - | 0 |
| trec-covid | L3 near-miss passages (n=4) | 50 | 50 | 1.00 | 94.00 | 538.64 | 2.83 | 893.90 | 3 |
| trec-covid | L4 rewrites (n=8, draft: hyde) | 50 | 50 | 1.00 | 1218.76 | 1481.08 | 3.30 | 931.10 | 5 |

## Diagnostics

| measure | trec-covid |
|---|---|
| cos(corpus negatives, query) | 0.807 |
| cos(corpus negatives, relevant) | 0.813 |
| cos(imagined negatives, query) | 0.464 |
| cos(imagined negatives, relevant) | 0.672 |
| cos(imagined, corpus negatives) | 0.526 |
| cos(HyDE vector, relevant) | 0.766 |
| cos(rewritten HyDE vector [hyde], relevant) | 0.749 |
| corpus negatives per query | 7.980 |
| corpus negatives that the qrels call relevant (share) | 0.291 |
| rewrites that copy an evidence passage [hyde] (share) | 0.013 |
