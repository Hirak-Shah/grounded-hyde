## scifact/test, 300 queries: add-ons L3 and L4 (nDCG@10 and R@100 × 100)

Judged list: hybrid top-20, judge threshold 0.2; δ = 0.5; 4 near-miss passages and 8 rewrites per request. 298 of 300 queries have judged-relevant evidence (up to 5 documents, 150 words each) and get rewrites; the others keep their HyDE documents. Requests/q counts every LLM request behind a row (HyDE, judge, near-miss, rewrite). Reproduced default: 73.83 (stored run 73.83). Tests: paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected over this table; * both p < 0.05, ** both p < 0.01.

| add-on | configuration | requests/q | nDCG@10 | R@100 | Δ vs default | p vs default (t / W, Holm) | Δ vs HyDE |
|---|---|---|---|---|---|---|---|
| ref | Hybrid BM25 + Contriever (the judged list) | 0 | 70.08 | 95.77 |  |  |  |
| ref | HyDE (seed 0) | 1.00 | 69.08 | 95.10 |  |  |  |
| ref | Grounded HyDE default (γ=0.15 ortho, corpus negatives; stored run) | 2.00 | 73.83 | 96.43 |  |  |  |
| ref | Grounded HyDE, γ = 0 (no negatives) | 2.00 | 73.45 | 96.77 |  |  |  |
| L3 | HyDE + imagined negatives, no judge (γ=0.15 ortho) | 2.00 | 69.31 | 94.77 | -4.51** | 0.00169 / 0.00346 | +0.23 |
| L3 | HyDE + imagined negatives, no judge (γ=0.5 plain) | 2.00 | 65.76 | 93.60 | -8.06** | 1.32e-06 / 9.6e-06 | -3.32 |
| L3 | Grounded HyDE, corpus negatives (γ=0.15 ortho) | 2.00 | 73.83 | 96.43 |  |  |  |
| L3 | Grounded HyDE, imagined negatives (γ=0.15 ortho) | 3.00 | 72.80 | 96.77 | -1.03 | 0.0757 / 0.0115 |  |
| L3 | Grounded HyDE, both negatives (γ=0.15 ortho) | 3.00 | 73.28 | 96.77 | -0.54 | 0.373 / 0.522 |  |
| L3 | Grounded HyDE, corpus negatives (γ=0.5 plain) | 2.00 | 73.96 | 96.60 | +0.13 | 1 / 1 |  |
| L3 | Grounded HyDE, imagined negatives (γ=0.5 plain) | 3.00 | 72.04 | 96.10 | -1.79 | 0.0705 / 0.0357 |  |
| L3 | Grounded HyDE, both negatives (γ=0.5 plain) | 3.00 | 73.39 | 96.10 | -0.44 | 1 / 1 |  |
| L4 | Text space only: HyDE vector from the rewrites | 2.99 | 74.58 | 93.67 | +0.75 | 1 / 1 | +5.50** |
| L4 | Text + embedding space: Rocchio γ=0, rewrites as δ | 2.99 | 74.33 | 96.17 | +0.50 | 1 / 1 |  |
| L4 | Text + embedding space: Rocchio γ=0.15 ortho, rewrites as δ | 2.99 | 74.53 | 96.17 | +0.71 | 1 / 1 |  |
| L4 | Text + embedding space: Rocchio γ=0.5 plain, rewrites as δ | 2.99 | 74.35 | 95.33 | +0.52 | 1 / 1 |  |
| L3+L4 | Rewrites as δ + corpus and imagined negatives (γ=0.15 ortho) | 3.99 | 74.30 | 96.17 | +0.47 | 1 / 1 |  |

## LLM requests

| stage | requests | new_requests | requests/q | prompt_tokens/q | completion_tokens/q | latency_s/request | wall_s | 429s_so_far |
|---|---|---|---|---|---|---|---|---|
| judge top-k (replayed from cache) | 300 | 0 | 1.00 | 3058.99 | 40.00 | 1.54 | - | 0 |
| L3 near-miss passages (n=4) | 300 | 286 | 1.00 | 100.24 | 518.04 | 2.29 | 6040.30 | 17 |
| L4 rewrites (n=8, draft: hyde) | 298 | 288 | 0.99 | 947.23 | 1367.75 | 3.61 | 5347.10 | 32 |

## Diagnostics (cosines are means over queries; qrels used for analysis only)

| measure | value |
|---|---|
| cos(corpus negatives, query) | 0.635 |
| cos(corpus negatives, relevant) | 0.648 |
| cos(imagined negatives, query) | 0.620 |
| cos(imagined negatives, relevant) | 0.553 |
| cos(imagined, corpus negatives) | 0.683 |
| cos(HyDE vector, relevant) | 0.610 |
| cos(rewritten HyDE vector [hyde], relevant) | 0.699 |
| corpus negatives per query | 16.377 |
| corpus negatives that the qrels call relevant (share) | 0.007 |
| rewrites that copy an evidence passage [hyde] (share) | 0.105 |
