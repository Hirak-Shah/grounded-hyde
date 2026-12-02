## trec-covid/test, 50 queries: add-ons L3 and L4 (nDCG@10 and R@100 × 100)

Judged list: hybrid top-20, judge threshold 0.2; δ = 0.5; 4 near-miss passages and 8 rewrites per request. 50 of 50 queries have judged-relevant evidence (up to 5 documents, 150 words each) and get rewrites; the others keep their HyDE documents. Requests/q counts every LLM request behind a row (HyDE, judge, near-miss, rewrite). Reproduced default: 66.15 (stored run 66.15). Tests: paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected over this table; * both p < 0.05, ** both p < 0.01.

| add-on | configuration | requests/q | nDCG@10 | R@100 | Δ vs default | p vs default (t / W, Holm) | Δ vs HyDE |
|---|---|---|---|---|---|---|---|
| ref | Hybrid BM25 + Contriever (the judged list) | 0 | 58.12 | 8.98 |  |  |  |
| ref | HyDE (seed 0) | 1.00 | 56.42 | 8.82 |  |  |  |
| ref | Grounded HyDE default (γ=0.15 ortho, corpus negatives; stored run) | 2.00 | 66.15 | 9.62 |  |  |  |
| ref | Grounded HyDE, γ = 0 (no negatives) | 2.00 | 64.65 | 9.56 |  |  |  |
| L3 | HyDE + imagined negatives, no judge (γ=0.15 ortho) | 2.00 | 55.54 | 8.67 | -10.61 | 0.131 / 0.192 | -0.87 |
| L3 | HyDE + imagined negatives, no judge (γ=0.5 plain) | 2.00 | 50.12 | 7.20 | -16.03** | 0.00204 / 0.00359 | -6.29 |
| L3 | Grounded HyDE, corpus negatives (γ=0.15 ortho) | 2.00 | 66.15 | 9.62 |  |  |  |
| L3 | Grounded HyDE, imagined negatives (γ=0.15 ortho) | 3.00 | 63.91 | 9.09 | -2.24 | 0.0285 / 0.146 |  |
| L3 | Grounded HyDE, both negatives (γ=0.15 ortho) | 3.00 | 65.27 | 9.28 | -0.88 | 0.257 / 0.478 |  |
| L3 | Grounded HyDE, corpus negatives (γ=0.5 plain) | 2.00 | 68.48 | 9.91 | +2.33 | 0.24 / 0.281 |  |
| L3 | Grounded HyDE, imagined negatives (γ=0.5 plain) | 3.00 | 58.45 | 7.73 | -7.70** | 7.02e-05 / 0.000363 |  |
| L3 | Grounded HyDE, both negatives (γ=0.5 plain) | 3.00 | 63.05 | 8.74 | -3.10 | 0.0747 / 0.0799 |  |
| L4 | Text space only: HyDE vector from the rewrites | 3.00 | 63.03 | 9.70 | -3.12 | 1 / 1 | +6.61 |
| L4 | Text + embedding space: Rocchio γ=0, rewrites as δ | 3.00 | 65.48 | 9.45 | -0.67 | 1 / 1 |  |
| L4 | Text + embedding space: Rocchio γ=0.15 ortho, rewrites as δ | 3.00 | 66.45 | 9.55 | +0.30 | 1 / 1 |  |
| L4 | Text + embedding space: Rocchio γ=0.5 plain, rewrites as δ | 3.00 | 68.92 | 9.83 | +2.77 | 0.226 / 0.223 |  |
| L3+L4 | Rewrites as δ + corpus and imagined negatives (γ=0.15 ortho) | 4.00 | 65.62 | 9.32 | -0.53 | 1 / 1 |  |

## LLM requests

| stage | requests | new_requests | requests/q | prompt_tokens/q | completion_tokens/q | latency_s/request | wall_s | 429s_so_far |
|---|---|---|---|---|---|---|---|---|
| judge top-k (replayed from cache) | 50 | 0 | 1.00 | 2209.80 | 40.00 | 1.63 | - | 0 |
| L3 near-miss passages (n=4) | 50 | 50 | 1.00 | 94.00 | 538.64 | 2.83 | 893.90 | 3 |
| L4 rewrites (n=8, draft: hyde) | 50 | 50 | 1.00 | 1218.76 | 1481.08 | 3.30 | 931.10 | 5 |

## Diagnostics (cosines are means over queries; qrels used for analysis only)

| measure | value |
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
