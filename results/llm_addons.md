# LLM add-ons L3 (imagined near-miss negatives) and L4 (grounded regeneration)

nDCG@10 × 100 on the test sets; generator and judge nvidia/nemotron-3.5-lightning-30b-a3b (batch judging, threshold 0.2). Marks compare with the default Grounded HyDE run (γ = 0.15 orthogonal + HyDE): paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected over all 45 tests below; ↑/↓ better/worse with * both p < 0.05, ** both p < 0.01. Requests/q = all LLM requests behind a row, per dataset in column order.

## Reference

| configuration | scifact | trec-covid | pooled (350 q) | requests/q |
|---|---|---|---|---|
| Hybrid BM25 + Contriever (the judged list) | 70.1 | 58.1 | 68.4 | 0.00 / 0.00 |
| HyDE (seed 0) | 69.1 | 56.4 | 67.3 | 1.00 / 1.00 |
| Grounded HyDE default (γ=0.15 ortho, corpus negatives; stored run) | 73.8 | 66.1 | 72.7 | 2.00 / 2.00 |
| Grounded HyDE, γ = 0 (no negatives) | 73.5 | 64.7 | 72.2 | 2.00 / 2.00 |

## L3: imagined near-miss negatives

| configuration | scifact | trec-covid | pooled (350 q) | requests/q |
|---|---|---|---|---|
| HyDE + imagined negatives, no judge (γ=0.15 ortho) | 69.3 ↓** | 55.5 | 67.3 ↓** | 2.00 / 2.00 |
| HyDE + imagined negatives, no judge (γ=0.5 plain) | 65.8 ↓** | 50.1 ↓** | 63.5 ↓** | 2.00 / 2.00 |
| Grounded HyDE, corpus negatives (γ=0.15 ortho) | 73.8 | 66.1 | 72.7 | 2.00 / 2.00 |
| Grounded HyDE, imagined negatives (γ=0.15 ortho) | 72.8 | 63.9 | 71.5 ↓* | 3.00 / 3.00 |
| Grounded HyDE, both negatives (γ=0.15 ortho) | 73.3 | 65.3 | 72.1 | 3.00 / 3.00 |
| Grounded HyDE, corpus negatives (γ=0.5 plain) | 74.0 | 68.5 | 73.2 | 2.00 / 2.00 |
| Grounded HyDE, imagined negatives (γ=0.5 plain) | 72.0 | 58.4 ↓** | 70.1 ↓** | 3.00 / 3.00 |
| Grounded HyDE, both negatives (γ=0.5 plain) | 73.4 | 63.1 | 71.9 | 3.00 / 3.00 |

## L4: grounded regeneration (text space vs embedding space)

| configuration | scifact | trec-covid | pooled (350 q) | requests/q |
|---|---|---|---|---|
| Text space only: HyDE vector from the rewrites | 74.6 | 63.0 | 72.9 | 2.99 / 3.00 |
| Text + embedding space: Rocchio γ=0, rewrites as δ | 74.3 | 65.5 | 73.1 | 2.99 / 3.00 |
| Text + embedding space: Rocchio γ=0.15 ortho, rewrites as δ | 74.5 | 66.4 | 73.4 | 2.99 / 3.00 |
| Text + embedding space: Rocchio γ=0.5 plain, rewrites as δ | 74.4 | 68.9 | 73.6 | 2.99 / 3.00 |
| Rewrites as δ + corpus and imagined negatives (γ=0.15 ortho) | 74.3 | 65.6 | 73.1 | 3.99 / 4.00 |

## All tests

| dataset | system | vs | n | mean | baseline | Δ | t_p (Holm) | wilcoxon_p (Holm) | sig |
|---|---|---|---|---|---|---|---|---|---|
| scifact | l3.nojudge.g0.15.ortho | default | 300 | 69.31 | 73.83 | -4.51 | 0.00493 | 0.00957 | ** |
| scifact | l3.nojudge.g0.15.ortho | hyde | 300 | 69.31 | 69.08 | 0.23 | 1 | 1 |  |
| scifact | l3.nojudge.g0.5.plain | default | 300 | 65.76 | 73.83 | -8.06 | 3.86e-06 | 2.82e-05 | ** |
| scifact | l3.nojudge.g0.5.plain | hyde | 300 | 65.76 | 69.08 | -3.32 | 0.15 | 0.238 |  |
| scifact | l3.imagined.g0.15.ortho | default | 300 | 72.80 | 73.83 | -1.03 | 0.22 | 0.0325 |  |
| scifact | l3.both.g0.15.ortho | default | 300 | 73.28 | 73.83 | -0.54 | 0.953 | 1 |  |
| scifact | l3.corpus.g0.5.plain | default | 300 | 73.96 | 73.83 | 0.13 | 1 | 1 |  |
| scifact | l3.imagined.g0.5.plain | default | 300 | 72.04 | 73.83 | -1.79 | 0.199 | 0.107 |  |
| scifact | l3.both.g0.5.plain | default | 300 | 73.39 | 73.83 | -0.44 | 1 | 1 |  |
| scifact | l4.text | default | 300 | 74.58 | 73.83 | 0.75 | 1 | 1 |  |
| scifact | l4.text | hyde | 300 | 74.58 | 69.08 | 5.50 | 0.000736 | 0.001 | ** |
| scifact | l4.both.g0 | default | 300 | 74.33 | 73.83 | 0.50 | 1 | 1 |  |
| scifact | l4.both.g0.15.ortho | default | 300 | 74.53 | 73.83 | 0.71 | 1 | 1 |  |
| scifact | l4.both.g0.5.plain | default | 300 | 74.35 | 73.83 | 0.52 | 1 | 1 |  |
| scifact | l3l4.g0.15.ortho | default | 300 | 74.30 | 73.83 | 0.47 | 1 | 1 |  |
| trec-covid | l3.nojudge.g0.15.ortho | default | 50 | 55.54 | 66.15 | -10.61 | 0.352 | 0.517 |  |
| trec-covid | l3.nojudge.g0.15.ortho | hyde | 50 | 55.54 | 56.42 | -0.87 | 1 | 1 |  |
| trec-covid | l3.nojudge.g0.5.plain | default | 50 | 50.12 | 66.15 | -16.03 | 0.00539 | 0.00949 | ** |
| trec-covid | l3.nojudge.g0.5.plain | hyde | 50 | 50.12 | 56.42 | -6.29 | 0.159 | 0.166 |  |
| trec-covid | l3.imagined.g0.15.ortho | default | 50 | 63.91 | 66.15 | -2.24 | 0.0745 | 0.371 |  |
| trec-covid | l3.both.g0.15.ortho | default | 50 | 65.27 | 66.15 | -0.88 | 0.953 | 1 |  |
| trec-covid | l3.corpus.g0.5.plain | default | 50 | 68.48 | 66.15 | 2.33 | 0.749 | 0.877 |  |
| trec-covid | l3.imagined.g0.5.plain | default | 50 | 58.45 | 66.15 | -7.70 | 0.000196 | 0.000943 | ** |
| trec-covid | l3.both.g0.5.plain | default | 50 | 63.05 | 66.15 | -3.10 | 0.204 | 0.206 |  |
| trec-covid | l4.text | default | 50 | 63.03 | 66.15 | -3.12 | 1 | 1 |  |
| trec-covid | l4.text | hyde | 50 | 63.03 | 56.42 | 6.61 | 0.79 | 1 |  |
| trec-covid | l4.both.g0 | default | 50 | 65.48 | 66.15 | -0.67 | 1 | 1 |  |
| trec-covid | l4.both.g0.15.ortho | default | 50 | 66.45 | 66.15 | 0.30 | 1 | 1 |  |
| trec-covid | l4.both.g0.5.plain | default | 50 | 68.92 | 66.15 | 2.77 | 0.652 | 0.644 |  |
| trec-covid | l3l4.g0.15.ortho | default | 50 | 65.62 | 66.15 | -0.53 | 1 | 1 |  |
| pooled | l3.nojudge.g0.15.ortho | default | 350 | 67.35 | 72.73 | -5.38 | 0.000205 | 0.00043 | ** |
| pooled | l3.nojudge.g0.15.ortho | hyde | 350 | 67.35 | 67.27 | 0.08 | 1 | 1 |  |
| pooled | l3.nojudge.g0.5.plain | default | 350 | 63.53 | 72.73 | -9.20 | 4.99e-09 | 2.57e-08 | ** |
| pooled | l3.nojudge.g0.5.plain | hyde | 350 | 63.53 | 67.27 | -3.74 | 0.0133 | 0.0156 | * |
| pooled | l3.imagined.g0.15.ortho | default | 350 | 71.53 | 72.73 | -1.20 | 0.0183 | 0.000449 | * |
| pooled | l3.both.g0.15.ortho | default | 350 | 72.14 | 72.73 | -0.59 | 0.345 | 0.242 |  |
| pooled | l3.corpus.g0.5.plain | default | 350 | 73.17 | 72.73 | 0.44 | 1 | 1 |  |
| pooled | l3.imagined.g0.5.plain | default | 350 | 70.10 | 72.73 | -2.63 | 0.000742 | 4.78e-05 | ** |
| pooled | l3.both.g0.5.plain | default | 350 | 71.91 | 72.73 | -0.82 | 1 | 1 |  |
| pooled | l4.text | default | 350 | 72.93 | 72.73 | 0.20 | 1 | 1 |  |
| pooled | l4.text | hyde | 350 | 72.93 | 67.27 | 5.66 | 7.55e-05 | 0.000126 | ** |
| pooled | l4.both.g0 | default | 350 | 73.06 | 72.73 | 0.33 | 1 | 1 |  |
| pooled | l4.both.g0.15.ortho | default | 350 | 73.38 | 72.73 | 0.65 | 1 | 1 |  |
| pooled | l4.both.g0.5.plain | default | 350 | 73.58 | 72.73 | 0.85 | 1 | 1 |  |
| pooled | l3l4.g0.15.ortho | default | 350 | 73.06 | 72.73 | 0.33 | 1 | 1 |  |

## LLM requests per stage

| dataset | stage | requests | new_requests | requests/q | prompt_tokens/q | completion_tokens/q | latency_s/request | wall_s | 429s_so_far |
|---|---|---|---|---|---|---|---|---|---|
| scifact | judge top-k (replayed from cache) | 300 | 0 | 1.00 | 3058.99 | 40.00 | 1.54 | - | 0 |
| scifact | L3 near-miss passages (n=4) | 300 | 286 | 1.00 | 100.24 | 518.04 | 2.29 | 6040.30 | 17 |
| scifact | L4 rewrites (n=8, draft: hyde) | 298 | 288 | 0.99 | 947.23 | 1367.75 | 3.61 | 5347.10 | 32 |
| trec-covid | judge top-k (replayed from cache) | 50 | 0 | 1.00 | 2209.80 | 40.00 | 1.63 | - | 0 |
| trec-covid | L3 near-miss passages (n=4) | 50 | 50 | 1.00 | 94.00 | 538.64 | 2.83 | 893.90 | 3 |
| trec-covid | L4 rewrites (n=8, draft: hyde) | 50 | 50 | 1.00 | 1218.76 | 1481.08 | 3.30 | 931.10 | 5 |

## Diagnostics

| measure | scifact | trec-covid |
|---|---|---|
| cos(corpus negatives, query) | 0.635 | 0.807 |
| cos(corpus negatives, relevant) | 0.648 | 0.813 |
| cos(imagined negatives, query) | 0.620 | 0.464 |
| cos(imagined negatives, relevant) | 0.553 | 0.672 |
| cos(imagined, corpus negatives) | 0.683 | 0.526 |
| cos(HyDE vector, relevant) | 0.610 | 0.766 |
| cos(rewritten HyDE vector [hyde], relevant) | 0.699 | 0.749 |
| corpus negatives per query | 16.377 | 7.980 |
| corpus negatives that the qrels call relevant (share) | 0.007 | 0.291 |
| rewrites that copy an evidence passage [hyde] (share) | 0.105 | 0.013 |
