# L5 router: when is the LLM worth calling? (nDCG@10 × 100, test sets)

Leave-one-dataset-out over 1,321 queries (scifact, trec-covid, nfcorpus, fiqa). Routes: hybrid (no LLM), HyDE (1 generation request), Grounded HyDE (generation + 1 batched judging request; γ = 0.15 orthogonal + HyDE). Labels: the cheapest route whose nDCG@10 is within ε = 0.01 of the best. Stage A ranks queries by P(Grounded HyDE beats hybrid by > ε) and sends the top share to the LLM; the cascade's stage B then skips the judging request when P(judging adds > ε over HyDE) < 0.5. The familiarity probe costs one short request for every query (mean 61 tokens).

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
| all four (pooled) | stage A → Grounded (nb) | 41.198 | 41.622 | 45.773 | -0.102 | 0.999 | 40.856 | 41.078 | 41.529 |
| all four (pooled) | stage A → Grounded (logreg) | 41.515 | 41.622 | 45.773 | -0.026 | 0.772 | 41.208 | 41.419 | 41.709 |
| all four (pooled) | stage A → Grounded (gbt) | 41.658 | 41.622 | 45.773 | 0.008 | 0.417 | 41.404 | 41.873 | 41.841 |
| all four (pooled) | cascade A+B (nb) | 40.834 | 41.622 | 48.780 | -0.110 | 1.000 | 40.804 | 40.952 | 40.960 |
| all four (pooled) | cascade A+B (logreg) | 40.615 | 41.622 | 48.780 | -0.141 | 1.000 | 40.963 | 40.659 | 40.171 |
| all four (pooled) | cascade A+B (gbt) | 40.615 | 41.622 | 48.780 | -0.141 | 1.000 | 40.843 | 40.806 | 40.431 |
| all four (pooled) | stage A without the probe → Grounded (logreg) | 41.535 | 41.622 | 45.773 | -0.021 | 0.730 | 41.314 | 41.412 | 41.792 |
| scifact | stage A → Grounded (nb) | 71.778 | 71.954 | 76.405 | -0.040 | 0.711 | 70.827 | 72.170 | 72.846 |
| scifact | stage A → Grounded (logreg) | 72.238 | 71.954 | 76.405 | 0.064 | 0.193 | 71.530 | 72.621 | 73.022 |
| scifact | stage A → Grounded (gbt) | 71.815 | 71.954 | 76.405 | -0.031 | 0.673 | 70.957 | 72.026 | 72.808 |
| scifact | cascade A+B (nb) | 71.577 | 71.954 | 78.490 | -0.058 | 0.884 | 70.827 | 72.035 | 72.317 |
| scifact | cascade A+B (logreg) | 72.213 | 71.954 | 78.490 | 0.040 | 0.220 | 71.487 | 73.038 | 72.829 |
| scifact | cascade A+B (gbt) | 71.249 | 71.954 | 78.490 | -0.108 | 0.985 | 70.647 | 71.771 | 72.352 |
| scifact | stage A without the probe → Grounded (logreg) | 72.253 | 71.954 | 76.405 | 0.067 | 0.178 | 71.793 | 72.315 | 73.380 |
| trec-covid | stage A → Grounded (nb) | 60.920 | 62.137 | 67.033 | -0.249 | 0.941 | 59.049 | 59.757 | 63.289 |
| trec-covid | stage A → Grounded (logreg) | 62.726 | 62.137 | 67.033 | 0.120 | 0.234 | 61.580 | 62.556 | 64.249 |
| trec-covid | stage A → Grounded (gbt) | 62.965 | 62.137 | 67.033 | 0.169 | 0.154 | 61.375 | 63.252 | 64.792 |
| trec-covid | cascade A+B (nb) | 60.656 | 62.137 | 70.640 | -0.174 | 0.972 | 59.450 | 60.090 | 62.835 |
| trec-covid | cascade A+B (logreg) | 59.440 | 62.137 | 70.640 | -0.317 | 1.000 | 60.064 | 59.160 | 60.152 |
| trec-covid | cascade A+B (gbt) | 60.418 | 62.137 | 70.640 | -0.202 | 0.989 | 59.766 | 60.114 | 61.367 |
| trec-covid | stage A without the probe → Grounded (logreg) | 62.849 | 62.137 | 67.033 | 0.145 | 0.192 | 61.293 | 63.692 | 64.657 |
| nfcorpus | stage A → Grounded (nb) | 34.799 | 35.317 | 38.557 | -0.160 | 0.995 | 33.996 | 34.453 | 35.292 |
| nfcorpus | stage A → Grounded (logreg) | 35.193 | 35.317 | 38.557 | -0.038 | 0.712 | 34.962 | 34.772 | 35.652 |
| nfcorpus | stage A → Grounded (gbt) | 35.324 | 35.317 | 38.557 | 0.002 | 0.488 | 34.950 | 35.436 | 35.872 |
| nfcorpus | cascade A+B (nb) | 34.152 | 35.317 | 39.995 | -0.249 | 1.000 | 33.900 | 34.326 | 34.208 |
| nfcorpus | cascade A+B (logreg) | 33.265 | 35.317 | 39.995 | -0.438 | 1.000 | 34.761 | 33.600 | 32.249 |
| nfcorpus | cascade A+B (gbt) | 32.560 | 35.317 | 39.995 | -0.589 | 1.000 | 33.449 | 32.763 | 31.679 |
| nfcorpus | stage A without the probe → Grounded (logreg) | 35.230 | 35.317 | 38.557 | -0.027 | 0.649 | 35.234 | 34.869 | 35.610 |
| fiqa | stage A → Grounded (nb) | 28.707 | 29.140 | 33.496 | -0.100 | 0.973 | 29.036 | 28.545 | 28.414 |
| fiqa | stage A → Grounded (logreg) | 28.799 | 29.140 | 33.496 | -0.078 | 0.945 | 28.673 | 28.675 | 28.486 |
| fiqa | stage A → Grounded (gbt) | 29.202 | 29.140 | 33.496 | 0.014 | 0.380 | 29.322 | 29.511 | 28.711 |
| fiqa | cascade A+B (nb) | 28.398 | 29.140 | 37.655 | -0.087 | 1.000 | 28.946 | 28.388 | 28.053 |
| fiqa | cascade A+B (logreg) | 28.194 | 29.140 | 37.655 | -0.111 | 1.000 | 28.400 | 27.829 | 27.436 |
| fiqa | cascade A+B (gbt) | 28.916 | 29.140 | 37.655 | -0.026 | 0.852 | 29.223 | 29.027 | 28.393 |
| fiqa | stage A without the probe → Grounded (logreg) | 28.806 | 29.140 | 33.496 | -0.077 | 0.940 | 28.705 | 28.647 | 28.443 |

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
| all four (pooled) | stage A → Grounded (nb), P ≥ 0.5 | 67.15 | 67.15 | 41.21 | 2.54 | 3268.46 |
| all four (pooled) | stage A → Grounded (logreg), P ≥ 0.5 | 35.81 | 35.81 | 41.37 | 1.79 | 1796.13 |
| all four (pooled) | stage A → Grounded (gbt), P ≥ 0.5 | 46.03 | 46.03 | 41.55 | 2.09 | 2209.66 |
| all four (pooled) | cascade A+B (nb), P ≥ 0.5 | 67.15 | 55.03 | 40.79 | 2.39 | 2926.59 |
| all four (pooled) | cascade A+B (logreg), P ≥ 0.5 | 35.81 | 22.56 | 40.86 | 1.64 | 1424.60 |
| all four (pooled) | cascade A+B (gbt), P ≥ 0.5 | 46.03 | 30.13 | 40.85 | 1.88 | 1769.21 |
| scifact | never (hybrid only) | 0.00 | 0.00 | 70.08 | 0.00 | 0.00 |
| scifact | always HyDE | 100.00 | 0.00 | 69.08 | 1.00 | 1503.29 |
| scifact | always Grounded HyDE | 100.00 | 100.00 | 73.83 | 2.00 | 4602.28 |
| scifact | oracle (best route per query) | 26.33 | 12.33 | 79.46 | 0.39 | 776.77 |
| scifact | stage A → Grounded (nb), P ≥ 0.5 | 67.67 | 67.67 | 72.62 | 2.35 | 3179.67 |
| scifact | stage A → Grounded (logreg), P ≥ 0.5 | 39.00 | 39.00 | 72.35 | 1.78 | 1861.66 |
| scifact | stage A → Grounded (gbt), P ≥ 0.5 | 37.33 | 37.33 | 71.66 | 1.75 | 1790.88 |
| scifact | cascade A+B (nb), P ≥ 0.5 | 67.67 | 58.67 | 72.29 | 2.26 | 2901.50 |
| scifact | cascade A+B (logreg), P ≥ 0.5 | 39.00 | 28.33 | 72.52 | 1.67 | 1531.79 |
| scifact | cascade A+B (gbt), P ≥ 0.5 | 37.33 | 29.33 | 71.48 | 1.67 | 1538.82 |
| trec-covid | never (hybrid only) | 0.00 | 0.00 | 58.12 | 0.00 | 0.00 |
| trec-covid | always HyDE | 100.00 | 0.00 | 56.42 | 1.00 | 1765.12 |
| trec-covid | always Grounded HyDE | 100.00 | 100.00 | 66.15 | 2.00 | 4014.92 |
| trec-covid | oracle (best route per query) | 74.00 | 44.00 | 74.59 | 1.18 | 2224.32 |
| trec-covid | stage A → Grounded (nb), P ≥ 0.5 | 44.00 | 44.00 | 59.43 | 1.88 | 1861.96 |
| trec-covid | stage A → Grounded (logreg), P ≥ 0.5 | 26.00 | 26.00 | 62.08 | 1.52 | 1123.52 |
| trec-covid | stage A → Grounded (gbt), P ≥ 0.5 | 40.00 | 40.00 | 63.46 | 1.80 | 1588.50 |
| trec-covid | cascade A+B (nb), P ≥ 0.5 | 44.00 | 36.00 | 59.76 | 1.80 | 1682.72 |
| trec-covid | cascade A+B (logreg), P ≥ 0.5 | 26.00 | 12.00 | 60.57 | 1.38 | 793.36 |
| trec-covid | cascade A+B (gbt), P ≥ 0.5 | 40.00 | 20.00 | 62.35 | 1.60 | 1160.20 |
| nfcorpus | never (hybrid only) | 0.00 | 0.00 | 34.54 | 0.00 | 0.00 |
| nfcorpus | always HyDE | 100.00 | 0.00 | 25.64 | 1.00 | 2463.81 |
| nfcorpus | always Grounded HyDE | 100.00 | 100.00 | 36.09 | 2.00 | 5482.54 |
| nfcorpus | oracle (best route per query) | 40.56 | 26.63 | 40.96 | 0.67 | 1810.84 |
| nfcorpus | stage A → Grounded (nb), P ≥ 0.5 | 64.40 | 64.40 | 34.76 | 2.29 | 3552.04 |
| nfcorpus | stage A → Grounded (logreg), P ≥ 0.5 | 41.80 | 41.80 | 34.94 | 1.84 | 2367.86 |
| nfcorpus | stage A → Grounded (gbt), P ≥ 0.5 | 27.24 | 27.24 | 34.97 | 1.54 | 1518.41 |
| nfcorpus | cascade A+B (nb), P ≥ 0.5 | 64.40 | 53.87 | 34.17 | 2.18 | 3235.26 |
| nfcorpus | cascade A+B (logreg), P ≥ 0.5 | 41.80 | 24.77 | 33.88 | 1.67 | 1860.83 |
| nfcorpus | cascade A+B (gbt), P ≥ 0.5 | 27.24 | 13.62 | 33.42 | 1.41 | 1104.93 |
| fiqa | never (hybrid only) | 0.00 | 0.00 | 29.26 | 0.00 | 0.00 |
| fiqa | always HyDE | 100.00 | 0.00 | 26.55 | 1.00 | 1857.67 |
| fiqa | always Grounded HyDE | 100.00 | 100.00 | 29.02 | 2.46 | 4532.08 |
| fiqa | oracle (best route per query) | 35.96 | 14.20 | 38.88 | 0.53 | 1034.92 |
| fiqa | stage A → Grounded (nb), P ≥ 0.5 | 70.06 | 70.06 | 28.49 | 2.80 | 3276.75 |
| fiqa | stage A → Grounded (logreg), P ≥ 0.5 | 32.10 | 32.10 | 28.64 | 1.80 | 1532.72 |
| fiqa | stage A → Grounded (gbt), P ≥ 0.5 | 59.88 | 59.88 | 29.20 | 2.54 | 2796.04 |
| fiqa | cascade A+B (nb), P ≥ 0.5 | 70.06 | 55.40 | 28.04 | 2.59 | 2880.32 |
| fiqa | cascade A+B (logreg), P ≥ 0.5 | 32.10 | 19.60 | 28.16 | 1.64 | 1206.24 |
| fiqa | cascade A+B (gbt), P ≥ 0.5 | 59.88 | 39.51 | 28.71 | 2.24 | 2253.97 |

## Accuracy / F1 (leave-one-dataset-out, threshold 0.5)

A = stage A (LLM worth calling), B = stage B (judging worth it), 3-route = the cascade's final route vs the 3-way label.

| classifier | dataset | A: AUC | A: acc | A: F1 | A: majority acc | B: AUC | B: acc | B: F1 | 3-route acc | 3-route macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nb | all four (pooled) | 0.454 | 0.397 | 0.369 | 0.716 | 0.518 | 0.462 | 0.467 | 0.313 | 0.271 |
| nb | scifact | 0.490 | 0.397 | 0.332 | 0.773 | 0.553 | 0.437 | 0.381 | 0.310 | 0.246 |
| nb | trec-covid | 0.441 | 0.400 | 0.464 | 0.680 | 0.505 | 0.520 | 0.625 | 0.280 | 0.231 |
| nb | nfcorpus | 0.433 | 0.409 | 0.394 | 0.669 | 0.473 | 0.508 | 0.591 | 0.350 | 0.294 |
| nb | fiqa | 0.473 | 0.392 | 0.365 | 0.744 | 0.535 | 0.446 | 0.411 | 0.299 | 0.268 |
| logreg | all four (pooled) | 0.501 | 0.562 | 0.318 | 0.716 | 0.503 | 0.528 | 0.420 | 0.491 | 0.358 |
| logreg | scifact | 0.526 | 0.590 | 0.335 | 0.773 | 0.568 | 0.503 | 0.387 | 0.533 | 0.376 |
| logreg | trec-covid | 0.691 | 0.540 | 0.511 | 0.680 | 0.469 | 0.460 | 0.426 | 0.380 | 0.346 |
| logreg | nfcorpus | 0.484 | 0.517 | 0.355 | 0.669 | 0.482 | 0.498 | 0.467 | 0.461 | 0.360 |
| logreg | fiqa | 0.504 | 0.574 | 0.262 | 0.744 | 0.538 | 0.559 | 0.407 | 0.495 | 0.342 |
| gbt | all four (pooled) | 0.501 | 0.522 | 0.358 | 0.716 | 0.518 | 0.525 | 0.434 | 0.444 | 0.349 |
| gbt | scifact | 0.505 | 0.593 | 0.322 | 0.773 | 0.511 | 0.483 | 0.357 | 0.527 | 0.335 |
| gbt | trec-covid | 0.564 | 0.560 | 0.593 | 0.680 | 0.555 | 0.540 | 0.489 | 0.380 | 0.360 |
| gbt | nfcorpus | 0.482 | 0.563 | 0.277 | 0.669 | 0.593 | 0.560 | 0.496 | 0.492 | 0.341 |
| gbt | fiqa | 0.537 | 0.466 | 0.375 | 0.744 | 0.552 | 0.526 | 0.430 | 0.386 | 0.337 |

## Feature-set ablation (stage A target; AUC and headroom captured are means over the datasets)

"available" = the latest cost a router must pay before it can read these features: groups available only after generation or judging measure how much those signals know, not a cost saving. Leave-one-dataset-out for all three classifiers; in-domain = 5-fold CV within each dataset (training labels from the same collection).

| features | available | nb: AUC | nb: captured | logreg: AUC | logreg: captured | gbt: AUC | gbt: captured | logreg F1 (pooled) | in-domain logreg: AUC | in-domain logreg: captured |
|---|---|---|---|---|---|---|---|---|---|---|
| QPP, pre-retrieval | before retrieval (free) | 0.442 | -0.110 | 0.559 | 0.075 | 0.500 | 0.038 | 0.397 | 0.551 | 0.038 |
| QPP, post-retrieval | after BM25 + Contriever (free) | 0.514 | -0.024 | 0.489 | -0.054 | 0.523 | -0.019 | 0.304 | 0.592 | 0.111 |
| query TF-IDF | query text (free) | 0.499 | -0.065 | 0.495 | -0.075 | 0.468 | -0.128 | 0.216 | 0.558 | 0.126 |
| familiarity probe | 1 short LLM request per query | 0.488 | -0.086 | 0.487 | -0.057 | 0.485 | -0.001 | 0.388 | 0.491 | 0.003 |
| HyDE dispersion | after HyDE generation | 0.512 | 0.017 | 0.540 | 0.034 | 0.511 | 0.058 | 0.383 | 0.588 | 0.056 |
| judge relevant rate | after judging | 0.519 | -0.068 | 0.493 | -0.088 | 0.542 | 0.035 | 0.370 | 0.556 | 0.066 |
| pre-LLM (QPP + TF-IDF) | query text (free) | 0.471 | -0.104 | 0.557 | 0.027 | 0.519 | 0.034 | 0.309 | 0.590 | 0.080 |
| **stage A** (pre-LLM + familiarity) | 1 short LLM request per query | 0.459 | -0.137 | 0.551 | 0.017 | 0.522 | 0.039 | 0.318 | 0.589 | 0.073 |
| stage A − QPP pre | 1 short LLM request per query | 0.497 | -0.077 | 0.486 | -0.095 | 0.510 | -0.026 | 0.245 | 0.599 | 0.134 |
| stage A − QPP post | 1 short LLM request per query | 0.455 | -0.135 | 0.536 | -0.007 | 0.491 | 0.014 | 0.293 | 0.575 | 0.059 |
| stage A − TF-IDF | 1 short LLM request per query | 0.460 | -0.123 | 0.562 | 0.068 | 0.534 | 0.057 | 0.384 | 0.573 | 0.055 |
| stage A + HyDE | after HyDE generation | 0.454 | -0.140 | 0.553 | 0.035 | 0.527 | 0.041 | 0.332 | 0.585 | 0.071 |
| stage A + HyDE + judge (all) | after judging | 0.445 | -0.170 | 0.548 | 0.064 | 0.527 | 0.029 | 0.331 | 0.579 | 0.081 |
| stage A, no per-dataset standardization | 1 short LLM request per query | 0.529 | 0.033 | 0.547 | -0.003 | 0.511 | 0.001 | 0.382 | 0.589 | 0.073 |
| stage A, cost-sensitive (weight = nDCG@10 at stake) | 1 short LLM request per query | 0.495 | 0.039 | 0.531 | 0.066 | 0.510 | 0.054 | 0.365 | 0.540 | 0.032 |

## Sensitivity to ε (stage A, logreg)

| eps | positives | AUC (mean over datasets) | captured (mean over datasets) | pooled @25% | pooled @50% | pooled @75% |
|---|---|---|---|---|---|---|
| 0.000 | 29% | 0.535 | 0.010 | 41.260 | 41.224 | 41.715 |
| 0.010 | 28% | 0.551 | 0.017 | 41.208 | 41.419 | 41.709 |
| 0.020 | 27% | 0.547 | 0.030 | 41.344 | 41.396 | 41.626 |
| 0.050 | 24% | 0.545 | 0.041 | 41.507 | 41.765 | 41.735 |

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
| bm25_spread | qpp_post | -0.06 | -0.14 | 0.12 | -0.05 |  |
| bm25_nqc | qpp_post | -0.03 | 0.09 | 0.12 | -0.04 |  |
| contriever_top1 | qpp_post | 0.06 | -0.32 | 0.05 | -0.05 |  |
| contriever_spread | qpp_post | 0.00 | 0.02 | 0.11 | 0.01 | yes |
| contriever_nqc | qpp_post | 0.04 | 0.16 | -0.01 | 0.03 |  |
| fam_expected | familiarity | 0.01 | -0.08 | -0.02 | nan |  |
| fam_p_high | familiarity | -0.00 | -0.02 | -0.04 | nan |  |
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
| hybrid | 1321 | 40.86 | 40.92 | -0.06 | 0.881 | 0.864 |
| always Grounded HyDE | 1321 | 40.86 | 42.33 | -1.47 | 0.000478 | 0.000346 |
