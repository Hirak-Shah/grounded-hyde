# Significance of the LLM results (nDCG@10 × 100, test sets)

Judge and generator: nemotron-3.5-lightning-30b-a3b (batched judging); Ultra rows use Nemotron-3 Ultra with pointwise judging. Paired two-sided t-test and Wilcoxon signed-rank on per-query nDCG@10, Holm-corrected over all 34 comparisons. sig: * both p < 0.05, ** both p < 0.01 after correction.

| dataset | system | vs | n | mean | baseline | Δ | t_p (Holm) | wilcoxon_p (Holm) | sig |
|---|---|---|---|---|---|---|---|---|---|
| scifact | default | hybrid | 300 | 73.83 | 70.08 | 3.74 | 0.013 | 0.0169 | * |
| scifact | default | HyDE | 300 | 73.83 | 69.08 | 4.75 | 0.00166 | 0.00252 | ** |
| scifact | default | ReDE-RF | 300 | 73.83 | 66.85 | 6.97 | 4.97e-09 | 1.27e-08 | ** |
| scifact | γ=0.5 | hybrid | 300 | 73.96 | 70.08 | 3.87 | 0.0172 | 0.0197 | * |
| scifact | γ=0.5 | HyDE | 300 | 73.96 | 69.08 | 4.88 | 0.00151 | 0.00222 | ** |
| scifact | γ=0.5 | ReDE-RF | 300 | 73.96 | 66.85 | 7.10 | 3.6e-07 | 1.31e-07 | ** |
| trec-covid | default | hybrid | 50 | 66.15 | 58.12 | 8.02 | 0.0648 | 0.0137 |  |
| trec-covid | default | HyDE | 50 | 66.15 | 56.42 | 9.73 | 0.126 | 0.198 |  |
| trec-covid | default | ReDE-RF | 50 | 66.15 | 62.97 | 3.18 | 0.312 | 0.462 |  |
| trec-covid | γ=0.5 | hybrid | 50 | 68.48 | 58.12 | 10.35 | 0.0123 | 0.00345 | * |
| trec-covid | γ=0.5 | HyDE | 50 | 68.48 | 56.42 | 12.06 | 0.0521 | 0.0366 |  |
| trec-covid | γ=0.5 | ReDE-RF | 50 | 68.48 | 62.97 | 5.50 | 0.106 | 0.16 |  |
| trec-covid | Ultra default | hybrid | 50 | 70.65 | 58.12 | 12.52 | 0.000226 | 7.89e-05 | ** |
| trec-covid | Ultra default | ReDE-RF | 50 | 70.65 | 62.97 | 7.67 | 0.0115 | 0.0111 | * |
| trec-covid | Ultra default | Ultra ReDE-RF | 50 | 70.65 | 67.88 | 2.77 | 0.198 | 0.378 |  |
| trec-covid | Ultra default | default | 50 | 70.65 | 66.15 | 4.50 | 0.0648 | 0.0416 |  |
| nfcorpus | default | hybrid | 323 | 36.09 | 34.54 | 1.55 | 0.173 | 0.462 |  |
| nfcorpus | default | HyDE | 323 | 36.09 | 25.64 | 10.45 | 1.94e-16 | 1.01e-17 | ** |
| nfcorpus | default | ReDE-RF | 323 | 36.09 | 32.79 | 3.30 | 2.01e-05 | 2.83e-05 | ** |
| nfcorpus | γ=0.5 | hybrid | 323 | 36.31 | 34.54 | 1.77 | 0.116 | 0.462 |  |
| nfcorpus | γ=0.5 | HyDE | 323 | 36.31 | 25.64 | 10.68 | 1.1e-16 | 2.05e-17 | ** |
| nfcorpus | γ=0.5 | ReDE-RF | 323 | 36.31 | 32.79 | 3.53 | 8.73e-06 | 5.98e-06 | ** |
| fiqa | default | hybrid | 648 | 29.02 | 29.26 | -0.25 | 0.735 | 0.887 |  |
| fiqa | default | HyDE | 648 | 29.02 | 26.55 | 2.47 | 0.0777 | 0.0111 |  |
| fiqa | default | ReDE-RF | 648 | 29.02 | 18.82 | 10.20 | 1.84e-31 | 1.97e-32 | ** |
| fiqa | γ=0.5 | hybrid | 648 | 30.19 | 29.26 | 0.93 | 0.452 | 0.462 |  |
| fiqa | γ=0.5 | HyDE | 648 | 30.19 | 26.55 | 3.64 | 0.00166 | 0.000224 | ** |
| fiqa | γ=0.5 | ReDE-RF | 648 | 30.19 | 18.82 | 11.37 | 8.81e-33 | 2.4e-32 | ** |
| all four (pooled) | default | hybrid | 1321 | 42.33 | 40.92 | 1.41 | 0.0495 | 0.0235 | * |
| all four (pooled) | default | HyDE | 1321 | 42.33 | 37.11 | 5.21 | 6.98e-15 | 3.86e-18 | ** |
| all four (pooled) | default | ReDE-RF | 1321 | 42.33 | 34.82 | 7.51 | 1.67e-45 | 1.53e-47 | ** |
| all four (pooled) | γ=0.5 | hybrid | 1321 | 43.08 | 40.92 | 2.16 | 0.000525 | 0.000151 | ** |
| all four (pooled) | γ=0.5 | HyDE | 1321 | 43.08 | 37.11 | 5.96 | 2.05e-19 | 5.18e-22 | ** |
| all four (pooled) | γ=0.5 | ReDE-RF | 1321 | 43.08 | 34.82 | 8.26 | 1.67e-45 | 4.68e-47 | ** |

## HyDE over generation seeds (nDCG@10 × 100)

| dataset | seeds | s0 / s1 / s2 | mean | std |
|---|---|---|---|---|
| scifact | 3 | 69.1 / 68.6 / 69.6 | 69.10 | 0.52 |
| trec-covid | 3 | 56.4 / 55.2 / 56.2 | 55.96 | 0.63 |
| nfcorpus | 3 | 25.6 / 25.8 / 25.8 | 25.75 | 0.10 |
| fiqa | 3 | 26.5 / 26.7 / 26.9 | 26.71 | 0.18 |
