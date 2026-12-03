# L5 router: when is the LLM worth calling? (nDCG@10 × 100, test sets)

Leave-one-dataset-out over 1,321 queries (scifact, trec-covid, nfcorpus, fiqa). Routes: hybrid (no LLM), HyDE (1 generation request), Grounded HyDE (generation + 1 batched judging request; γ = 0.15 orthogonal + HyDE). Labels: the cheapest route whose nDCG@10 is within ε = 0.01 of the best. Stage A ranks queries by P(Grounded HyDE beats hybrid by > ε) and sends the top share to the LLM; the cascade's stage B then skips the judging request when P(judging adds > ε over HyDE) < 0.5. The familiarity probe costs one short request for every query (mean 62 tokens).

## Labels

| dataset | queries | hybrid | HyDE | Grounded | LLM worth it (stage A target) | judging worth it (stage B target) |
|---|---|---|---|---|---|---|
| all four (pooled) | 1321 | 841 | 243 | 237 | 28% | 36% |
| scifact | 300 | 221 | 42 | 37 | 23% | 25% |
| trec-covid | 50 | 13 | 15 | 22 | 68% | 56% |
| nfcorpus | 323 | 192 | 45 | 86 | 33% | 54% |
| fiqa | 648 | 415 | 141 | 92 | 26% | 31% |

## Budget curves: area under nDCG@10 vs % of queries sent to the LLM, and nDCG@10 at 25 / 50 / 75%

"headroom captured" = (area − random) / (oracle − random): 0 is a random router at equal budget, 1 the oracle (the oracle routes to Grounded HyDE for stage-A rows, to the better of HyDE and Grounded HyDE for cascades). p vs random: share of 2,000 random orderings with at least the router's area (one-sided permutation test). Pooled rows rank queries within their own dataset, so every dataset sends the same share of its queries to the LLM at every budget (scores from different leave-one-dataset-out models are never compared).

| dataset | router | area | random area | oracle area | headroom captured | p vs random | @25% | @50% | @75% |
|---|---|---|---|---|---|---|---|---|---|
| all four (pooled) | stage A → Grounded (nb) | 41.255 | 41.622 | 45.773 | -0.088 | 0.994 | 40.808 | 41.146 | 41.465 |
| all four (pooled) | stage A → Grounded (logreg) | 41.551 | 41.622 | 45.773 | -0.017 | 0.695 | 41.388 | 41.421 | 41.785 |
| all four (pooled) | stage A → Grounded (gbt) | 41.743 | 41.622 | 45.773 | 0.029 | 0.210 | 41.516 | 41.960 | 41.783 |
| all four (pooled) | cascade A+B (nb) | 40.779 | 41.622 | 48.780 | -0.118 | 1.000 | 40.704 | 40.909 | 40.640 |
| all four (pooled) | cascade A+B (logreg) | 40.526 | 41.622 | 48.780 | -0.153 | 1.000 | 40.989 | 40.608 | 40.263 |
| all four (pooled) | cascade A+B (gbt) | 40.621 | 41.622 | 48.780 | -0.140 | 1.000 | 40.986 | 40.858 | 40.140 |
| all four (pooled) | stage A without the probe → Grounded (logreg) | 41.535 | 41.622 | 45.773 | -0.021 | 0.730 | 41.267 | 41.412 | 41.792 |
| scifact | stage A → Grounded (nb) | 71.859 | 71.954 | 76.405 | -0.021 | 0.623 | 70.539 | 72.359 | 72.527 |
| scifact | stage A → Grounded (logreg) | 72.281 | 71.954 | 76.405 | 0.074 | 0.157 | 71.668 | 72.621 | 73.014 |
| scifact | stage A → Grounded (gbt) | 72.082 | 71.954 | 76.405 | 0.029 | 0.355 | 71.016 | 72.844 | 72.752 |
| scifact | cascade A+B (nb) | 71.205 | 71.954 | 78.490 | -0.115 | 0.989 | 70.539 | 71.994 | 71.369 |
| scifact | cascade A+B (logreg) | 72.266 | 71.954 | 78.490 | 0.048 | 0.166 | 71.665 | 73.046 | 73.106 |
| scifact | cascade A+B (gbt) | 71.479 | 71.954 | 78.490 | -0.073 | 0.933 | 71.039 | 72.243 | 71.943 |
| scifact | stage A without the probe → Grounded (logreg) | 72.253 | 71.954 | 76.405 | 0.067 | 0.178 | 71.589 | 72.315 | 73.380 |
| trec-covid | stage A → Grounded (nb) | 61.220 | 62.137 | 67.033 | -0.187 | 0.883 | 59.049 | 59.976 | 62.196 |
| trec-covid | stage A → Grounded (logreg) | 62.691 | 62.137 | 67.033 | 0.113 | 0.247 | 62.063 | 63.050 | 64.249 |
| trec-covid | stage A → Grounded (gbt) | 62.925 | 62.137 | 67.033 | 0.161 | 0.167 | 61.854 | 62.512 | 65.015 |
| trec-covid | cascade A+B (nb) | 61.179 | 62.137 | 70.640 | -0.113 | 0.893 | 59.049 | 59.711 | 61.950 |
| trec-covid | cascade A+B (logreg) | 59.206 | 62.137 | 70.640 | -0.345 | 1.000 | 60.385 | 59.072 | 59.956 |
| trec-covid | cascade A+B (gbt) | 62.041 | 62.137 | 70.640 | -0.011 | 0.560 | 61.275 | 61.953 | 63.428 |
| trec-covid | stage A without the probe → Grounded (logreg) | 62.867 | 62.137 | 67.033 | 0.149 | 0.184 | 61.293 | 63.692 | 64.657 |
| nfcorpus | stage A → Grounded (nb) | 34.865 | 35.317 | 38.557 | -0.139 | 0.984 | 34.170 | 34.499 | 35.439 |
| nfcorpus | stage A → Grounded (logreg) | 35.187 | 35.317 | 38.557 | -0.040 | 0.722 | 35.144 | 34.720 | 35.625 |
| nfcorpus | stage A → Grounded (gbt) | 35.322 | 35.317 | 38.557 | 0.002 | 0.493 | 34.816 | 35.113 | 35.643 |
| nfcorpus | cascade A+B (nb) | 34.269 | 35.317 | 39.995 | -0.224 | 1.000 | 34.128 | 34.459 | 34.027 |
| nfcorpus | cascade A+B (logreg) | 32.957 | 35.317 | 39.995 | -0.504 | 1.000 | 34.540 | 33.394 | 31.840 |
| nfcorpus | cascade A+B (gbt) | 32.107 | 35.317 | 39.995 | -0.686 | 1.000 | 32.798 | 32.099 | 30.965 |
| nfcorpus | stage A without the probe → Grounded (logreg) | 35.229 | 35.317 | 38.557 | -0.027 | 0.651 | 35.234 | 34.904 | 35.610 |
| fiqa | stage A → Grounded (nb) | 28.729 | 29.140 | 33.496 | -0.095 | 0.968 | 29.013 | 28.540 | 28.463 |
| fiqa | stage A → Grounded (logreg) | 28.858 | 29.140 | 33.496 | -0.065 | 0.902 | 28.857 | 28.568 | 28.657 |
| fiqa | stage A → Grounded (gbt) | 29.257 | 29.140 | 33.496 | 0.027 | 0.286 | 29.617 | 29.489 | 28.758 |
| fiqa | cascade A+B (nb) | 28.358 | 29.140 | 37.655 | -0.092 | 1.000 | 28.822 | 28.266 | 28.042 |
| fiqa | cascade A+B (logreg) | 28.158 | 29.140 | 37.655 | -0.115 | 1.000 | 28.475 | 27.685 | 27.714 |
| fiqa | cascade A+B (gbt) | 28.920 | 29.140 | 37.655 | -0.026 | 0.848 | 29.546 | 29.020 | 28.258 |
| fiqa | stage A without the probe → Grounded (logreg) | 28.805 | 29.140 | 33.496 | -0.077 | 0.941 | 28.705 | 28.647 | 28.443 |

Random router (expected, and 5–95% band over 2,000 random orderings) and oracle at 25 / 50 / 75%:

| dataset | random | random 5–95% | oracle (→ Grounded) |
|---|---|---|---|
| all four (pooled) | 41.3 / 41.6 / 42.0 | 40.9–41.6 / 41.2–42.0 / 41.6–42.3 | 46.3 / 46.5 / 46.5 |
| scifact | 71.0 / 72.0 / 72.9 | 70.2–71.8 / 71.1–72.9 / 72.1–73.7 | 77.1 / 77.1 / 77.1 |
| trec-covid | 60.1 / 62.1 / 64.1 | 58.1–62.0 / 60.0–64.4 / 62.0–66.0 | 65.6 / 68.8 / 69.7 |
| nfcorpus | 34.9 / 35.3 / 35.7 | 34.4–35.5 / 34.7–35.9 / 35.2–36.2 | 39.0 / 39.3 / 39.2 |
| fiqa | 29.2 / 29.1 / 29.1 | 28.7–29.7 / 28.5–29.7 / 28.5–29.6 | 34.2 / 34.2 / 34.2 |

## Operating points (fixed routes, and the routers at P ≥ 0.5)

requests/q and tokens/q include the familiarity probe for routers that use it.

| dataset | router | llm % | judged % | nDCG@10 | requests/q | tokens/q |
|---|---|---|---|---|---|---|
| all four (pooled) | never (hybrid only) | 0.00 | 0.00 | 40.92 | 0.00 | 0.00 |
| all four (pooled) | always HyDE | 100.00 | 0.00 | 37.11 | 1.00 | 1921.90 |
| all four (pooled) | always Grounded HyDE | 100.00 | 100.00 | 42.33 | 2.23 | 4760.84 |
| all four (pooled) | oracle (best route per query) | 36.34 | 17.94 | 49.96 | 0.56 | 1211.04 |
| all four (pooled) | stage A → Grounded (nb), P ≥ 0.5 | 64.35 | 64.35 | 41.28 | 2.48 | 3137.47 |
| all four (pooled) | stage A → Grounded (logreg), P ≥ 0.5 | 35.28 | 35.28 | 41.48 | 1.78 | 1770.73 |
| all four (pooled) | stage A → Grounded (gbt), P ≥ 0.5 | 41.48 | 41.48 | 41.74 | 1.95 | 2011.47 |
| all four (pooled) | cascade A+B (nb), P ≥ 0.5 | 64.35 | 55.03 | 40.82 | 2.36 | 2872.67 |
| all four (pooled) | cascade A+B (logreg), P ≥ 0.5 | 35.28 | 21.95 | 40.90 | 1.63 | 1399.43 |
| all four (pooled) | cascade A+B (gbt), P ≥ 0.5 | 41.48 | 25.59 | 40.92 | 1.75 | 1562.16 |
| scifact | never (hybrid only) | 0.00 | 0.00 | 70.08 | 0.00 | 0.00 |
| scifact | always HyDE | 100.00 | 0.00 | 69.08 | 1.00 | 1503.29 |
| scifact | always Grounded HyDE | 100.00 | 100.00 | 73.83 | 2.00 | 4602.28 |
| scifact | oracle (best route per query) | 26.33 | 12.33 | 79.46 | 0.39 | 776.77 |
| scifact | stage A → Grounded (nb), P ≥ 0.5 | 65.33 | 65.33 | 72.38 | 2.31 | 3071.21 |
| scifact | stage A → Grounded (logreg), P ≥ 0.5 | 38.67 | 38.67 | 72.35 | 1.77 | 1841.62 |
| scifact | stage A → Grounded (gbt), P ≥ 0.5 | 35.00 | 35.00 | 71.95 | 1.70 | 1677.30 |
| scifact | cascade A+B (nb), P ≥ 0.5 | 65.33 | 56.33 | 71.42 | 2.22 | 2795.32 |
| scifact | cascade A+B (logreg), P ≥ 0.5 | 38.67 | 28.00 | 72.41 | 1.67 | 1513.08 |
| scifact | cascade A+B (gbt), P ≥ 0.5 | 35.00 | 26.67 | 71.73 | 1.62 | 1418.16 |
| trec-covid | never (hybrid only) | 0.00 | 0.00 | 58.12 | 0.00 | 0.00 |
| trec-covid | always HyDE | 100.00 | 0.00 | 56.42 | 1.00 | 1765.12 |
| trec-covid | always Grounded HyDE | 100.00 | 100.00 | 66.15 | 2.00 | 4014.92 |
| trec-covid | oracle (best route per query) | 74.00 | 44.00 | 74.59 | 1.18 | 2224.32 |
| trec-covid | stage A → Grounded (nb), P ≥ 0.5 | 52.00 | 52.00 | 60.02 | 2.04 | 2154.80 |
| trec-covid | stage A → Grounded (logreg), P ≥ 0.5 | 26.00 | 26.00 | 62.10 | 1.52 | 1087.76 |
| trec-covid | stage A → Grounded (gbt), P ≥ 0.5 | 44.00 | 44.00 | 62.02 | 1.88 | 1762.72 |
| trec-covid | cascade A+B (nb), P ≥ 0.5 | 52.00 | 44.00 | 60.92 | 1.96 | 1973.24 |
| trec-covid | cascade A+B (logreg), P ≥ 0.5 | 26.00 | 10.00 | 60.42 | 1.36 | 708.34 |
| trec-covid | cascade A+B (gbt), P ≥ 0.5 | 44.00 | 28.00 | 61.87 | 1.72 | 1457.98 |
| nfcorpus | never (hybrid only) | 0.00 | 0.00 | 34.54 | 0.00 | 0.00 |
| nfcorpus | always HyDE | 100.00 | 0.00 | 25.64 | 1.00 | 2463.81 |
| nfcorpus | always Grounded HyDE | 100.00 | 100.00 | 36.09 | 2.00 | 5482.54 |
| nfcorpus | oracle (best route per query) | 40.56 | 26.63 | 40.96 | 0.67 | 1810.84 |
| nfcorpus | stage A → Grounded (nb), P ≥ 0.5 | 61.30 | 61.30 | 35.11 | 2.23 | 3383.30 |
| nfcorpus | stage A → Grounded (logreg), P ≥ 0.5 | 42.11 | 42.11 | 34.94 | 1.84 | 2387.73 |
| nfcorpus | stage A → Grounded (gbt), P ≥ 0.5 | 33.44 | 33.44 | 34.90 | 1.67 | 1843.41 |
| nfcorpus | cascade A+B (nb), P ≥ 0.5 | 61.30 | 54.18 | 34.98 | 2.15 | 3170.23 |
| nfcorpus | cascade A+B (logreg), P ≥ 0.5 | 42.11 | 25.08 | 33.64 | 1.67 | 1882.48 |
| nfcorpus | cascade A+B (gbt), P ≥ 0.5 | 33.44 | 13.00 | 32.65 | 1.46 | 1221.07 |
| fiqa | never (hybrid only) | 0.00 | 0.00 | 29.26 | 0.00 | 0.00 |
| fiqa | always HyDE | 100.00 | 0.00 | 26.55 | 1.00 | 1857.67 |
| fiqa | always Grounded HyDE | 100.00 | 100.00 | 29.02 | 2.46 | 4532.08 |
| fiqa | oracle (best route per query) | 35.96 | 14.20 | 38.88 | 0.53 | 1034.92 |
| fiqa | stage A → Grounded (nb), P ≥ 0.5 | 66.36 | 66.36 | 28.51 | 2.73 | 3121.44 |
| fiqa | stage A → Grounded (logreg), P ≥ 0.5 | 31.02 | 31.02 | 28.85 | 1.77 | 1483.07 |
| fiqa | stage A → Grounded (gbt), P ≥ 0.5 | 48.30 | 48.30 | 29.59 | 2.21 | 2269.14 |
| fiqa | cascade A+B (nb), P ≥ 0.5 | 66.36 | 55.71 | 28.02 | 2.56 | 2829.55 |
| fiqa | cascade A+B (logreg), P ≥ 0.5 | 31.02 | 18.52 | 28.42 | 1.62 | 1159.35 |
| fiqa | cascade A+B (gbt), P ≥ 0.5 | 48.30 | 31.17 | 29.16 | 1.95 | 1806.88 |

## Accuracy / F1 (leave-one-dataset-out, threshold 0.5)

A = stage A (LLM worth calling), B = stage B (judging worth it), 3-route = the cascade's final route vs the 3-way label.

| classifier | dataset | A: AUC | A: acc | A: F1 | A: majority acc | B: AUC | B: acc | B: F1 | 3-route acc | 3-route macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nb | all four (pooled) | 0.462 | 0.419 | 0.374 | 0.716 | 0.491 | 0.451 | 0.459 | 0.332 | 0.280 |
| nb | scifact | 0.481 | 0.400 | 0.318 | 0.773 | 0.480 | 0.417 | 0.335 | 0.310 | 0.233 |
| nb | trec-covid | 0.469 | 0.480 | 0.567 | 0.680 | 0.516 | 0.520 | 0.613 | 0.320 | 0.277 |
| nb | nfcorpus | 0.457 | 0.440 | 0.407 | 0.669 | 0.508 | 0.523 | 0.593 | 0.381 | 0.326 |
| nb | fiqa | 0.473 | 0.414 | 0.362 | 0.744 | 0.522 | 0.426 | 0.417 | 0.318 | 0.274 |
| logreg | all four (pooled) | 0.508 | 0.566 | 0.319 | 0.716 | 0.502 | 0.518 | 0.403 | 0.493 | 0.356 |
| logreg | scifact | 0.528 | 0.593 | 0.337 | 0.773 | 0.563 | 0.500 | 0.375 | 0.540 | 0.383 |
| logreg | trec-covid | 0.695 | 0.540 | 0.511 | 0.680 | 0.472 | 0.440 | 0.391 | 0.360 | 0.321 |
| logreg | nfcorpus | 0.487 | 0.508 | 0.346 | 0.669 | 0.484 | 0.480 | 0.444 | 0.443 | 0.338 |
| logreg | fiqa | 0.515 | 0.585 | 0.267 | 0.744 | 0.536 | 0.551 | 0.392 | 0.506 | 0.350 |
| gbt | all four (pooled) | 0.520 | 0.545 | 0.349 | 0.716 | 0.524 | 0.530 | 0.428 | 0.471 | 0.358 |
| gbt | scifact | 0.542 | 0.623 | 0.347 | 0.773 | 0.503 | 0.493 | 0.361 | 0.547 | 0.341 |
| gbt | trec-covid | 0.616 | 0.520 | 0.571 | 0.680 | 0.614 | 0.600 | 0.583 | 0.360 | 0.336 |
| gbt | nfcorpus | 0.469 | 0.520 | 0.279 | 0.669 | 0.590 | 0.548 | 0.463 | 0.458 | 0.336 |
| gbt | fiqa | 0.545 | 0.523 | 0.355 | 0.744 | 0.556 | 0.532 | 0.425 | 0.451 | 0.363 |

## Feature-set ablation (stage A target; AUC and headroom captured are means over the datasets)

"available" = the latest cost a router must pay before it can read these features: groups available only after generation or judging measure how much those signals know, not a cost saving. Leave-one-dataset-out for all three classifiers; in-domain = 5-fold CV within each dataset (training labels from the same collection).

| features | available | nb: AUC | nb: captured | logreg: AUC | logreg: captured | gbt: AUC | gbt: captured | logreg F1 (pooled) | in-domain logreg: AUC | in-domain logreg: captured |
|---|---|---|---|---|---|---|---|---|---|---|
| QPP, pre-retrieval | before retrieval (free) | 0.442 | -0.110 | 0.559 | 0.075 | 0.500 | 0.039 | 0.397 | 0.551 | 0.038 |
| QPP, post-retrieval | after BM25 + Contriever (free) | 0.514 | -0.024 | 0.489 | -0.054 | 0.523 | -0.019 | 0.304 | 0.592 | 0.111 |
| query TF-IDF | query text (free) | 0.499 | -0.065 | 0.495 | -0.075 | 0.468 | -0.128 | 0.216 | 0.558 | 0.126 |
| familiarity probe | 1 short LLM request per query | 0.505 | -0.039 | 0.516 | -0.036 | 0.495 | -0.044 | 0.387 | 0.492 | 0.045 |
| HyDE dispersion | after HyDE generation | 0.512 | 0.017 | 0.540 | 0.034 | 0.511 | 0.058 | 0.383 | 0.588 | 0.056 |
| judge relevant rate | after judging | 0.519 | -0.068 | 0.493 | -0.088 | 0.542 | 0.035 | 0.370 | 0.556 | 0.066 |
| pre-LLM (QPP + TF-IDF) | query text (free) | 0.471 | -0.104 | 0.557 | 0.028 | 0.521 | 0.037 | 0.309 | 0.590 | 0.080 |
| **stage A** (pre-LLM + familiarity) | 1 short LLM request per query | 0.470 | -0.111 | 0.556 | 0.020 | 0.543 | 0.054 | 0.319 | 0.587 | 0.079 |
| stage A − QPP pre | 1 short LLM request per query | 0.515 | -0.037 | 0.486 | -0.097 | 0.509 | -0.036 | 0.240 | 0.599 | 0.144 |
| stage A − QPP post | 1 short LLM request per query | 0.460 | -0.117 | 0.543 | -0.001 | 0.491 | 0.014 | 0.301 | 0.573 | 0.069 |
| stage A − TF-IDF | 1 short LLM request per query | 0.468 | -0.105 | 0.569 | 0.071 | 0.548 | 0.064 | 0.381 | 0.570 | 0.060 |
| stage A + HyDE | after HyDE generation | 0.461 | -0.118 | 0.554 | 0.036 | 0.537 | 0.044 | 0.355 | 0.582 | 0.074 |
| stage A + HyDE + judge (all) | after judging | 0.457 | -0.143 | 0.554 | 0.072 | 0.521 | 0.026 | 0.343 | 0.577 | 0.085 |
| stage A, no per-dataset standardization | 1 short LLM request per query | 0.546 | 0.067 | 0.550 | 0.003 | 0.535 | 0.027 | 0.385 | 0.587 | 0.079 |
| stage A, cost-sensitive (weight = nDCG@10 at stake) | 1 short LLM request per query | 0.488 | 0.012 | 0.528 | 0.060 | 0.491 | 0.040 | 0.365 | 0.537 | 0.033 |

## Sensitivity to ε (stage A, logreg)

| eps | positives | AUC (mean over datasets) | captured (mean over datasets) | pooled @25% | pooled @50% | pooled @75% |
|---|---|---|---|---|---|---|
| 0.000 | 29% | 0.539 | 0.008 | 41.235 | 41.304 | 41.649 |
| 0.010 | 28% | 0.556 | 0.020 | 41.388 | 41.421 | 41.785 |
| 0.020 | 27% | 0.553 | 0.034 | 41.638 | 41.545 | 41.705 |
| 0.050 | 24% | 0.547 | 0.040 | 41.547 | 41.765 | 41.859 |

## Spearman correlation of each feature with the per-query gain (Grounded HyDE − hybrid nDCG@10)

A feature whose sign flips between datasets cannot transfer leave-one-dataset-out.

| feature | group | SciFact | TREC-COVID | NFCorpus | FiQA | same sign everywhere |
|---|---|---|---|---|---|---|
| q_words | qpp_pre | 0.11 | -0.07 | 0.12 | -0.03 |  |
| q_terms | qpp_pre | 0.10 | -0.27 | 0.12 | -0.04 |  |
| oov_frac | qpp_pre | 0.04 | nan | -0.02 | -0.01 |  |
| idf_max | qpp_pre | -0.05 | -0.14 | 0.07 | -0.02 |  |
| idf_mean | qpp_pre | -0.04 | 0.16 | -0.00 | -0.06 |  |
| idf_min | qpp_pre | -0.00 | 0.31 | -0.07 | -0.01 |  |
| idf_std | qpp_pre | -0.05 | -0.16 | 0.15 | -0.00 |  |
| scq_sum | qpp_pre | 0.07 | -0.21 | 0.11 | -0.05 |  |
| scq_mean | qpp_pre | 0.01 | 0.21 | -0.06 | -0.09 |  |
| scq_max | qpp_pre | -0.04 | -0.05 | -0.04 | -0.07 | yes |
| ictf_mean | qpp_pre | -0.03 | 0.12 | 0.01 | -0.05 |  |
| overlap10 | qpp_post | 0.02 | -0.11 | -0.08 | -0.09 |  |
| overlap100 | qpp_post | 0.01 | -0.14 | -0.00 | -0.07 |  |
| bm25_top1 | qpp_post | 0.02 | -0.33 | 0.13 | -0.09 |  |
| bm25_spread | qpp_post | -0.06 | -0.14 | 0.13 | -0.05 |  |
| bm25_nqc | qpp_post | -0.03 | 0.09 | 0.12 | -0.04 |  |
| contriever_top1 | qpp_post | 0.06 | -0.32 | 0.05 | -0.05 |  |
| contriever_spread | qpp_post | 0.00 | 0.02 | 0.11 | 0.01 | yes |
| contriever_nqc | qpp_post | 0.04 | 0.16 | -0.01 | 0.03 |  |
| fam_expected | familiarity | 0.01 | -0.08 | -0.05 | 0.08 |  |
| fam_p_high | familiarity | -0.00 | -0.02 | -0.07 | 0.07 |  |
| hyde_disp | hyde | 0.05 | -0.07 | 0.07 | 0.02 |  |
| hyde_q_sim | hyde | 0.07 | -0.31 | -0.01 | -0.04 |  |
| hyde_overlap10 | hyde | 0.11 | -0.05 | 0.04 | -0.01 |  |
| hyde_words | hyde | 0.07 | -0.24 | 0.06 | -0.02 |  |
| judge_rel_rate | judge | -0.01 | -0.16 | -0.12 | -0.10 | yes |
| judge_mean_p | judge | -0.04 | -0.15 | -0.11 | -0.07 | yes |
| judge_rel_top5 | judge | -0.02 | -0.29 | -0.12 | -0.07 | yes |
| judge_first_rel | judge | 0.11 | nan | -0.01 | nan |  |

## Significance (pooled, paired t-test and Wilcoxon on per-query nDCG@10)

| cascade (logreg, P ≥ 0.5) vs | n | router | baseline | Δ | t_p | wilcoxon_p |
|---|---|---|---|---|---|---|
| hybrid | 1321 | 40.90 | 40.92 | -0.02 | 0.959 | 0.95 |
| always Grounded HyDE | 1321 | 40.90 | 42.33 | -1.43 | 0.000732 | 0.000411 |
