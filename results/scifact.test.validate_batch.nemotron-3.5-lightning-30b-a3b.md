# Batched vs pointwise judging: scifact, nvidia/nemotron-3.5-lightning-30b-a3b, 36 queries

## Agreement between the two judges

- documents: 720
- hard_agreement: 0.911
- hard_agreement_ranks_1_10: 0.878
- hard_agreement_ranks_11_20: 0.944
- kappa_point_vs_batch: 0.534
- pearson_probabilities: 0.732
- relevant_rate_pointwise: 0.136
- relevant_rate_batch: 0.075
- batch_threshold_rate_matched: 0.205
- hard_agreement_rate_matched: 0.908

## Each judge against the qrels

| judge | accuracy | precision | recall | kappa |
|---|---|---|---|---|
| pointwise | 0.896 | 0.316 | 0.795 | 0.407 |
| batch | 0.935 | 0.426 | 0.590 | 0.461 |
| batch, t=0.205 (rate-matched) | 0.904 | 0.347 | 0.872 | 0.454 |

## Feedback nDCG@10 on these queries

| method | pointwise | batch | batch rate-matched | nDCG@10 |
|---|---|---|---|---|
| hybrid (no feedback) |  |  |  | 0.8012 |
| ReDE-RF (mean of positives) | 0.7580 | 0.7372 | 0.7924 |  |
| Rocchio γ=0 | 0.8050 | 0.7500 | 0.8249 |  |
| Rocchio γ=0.15 ortho | 0.8167 | 0.7496 | 0.8238 |  |
| Rocchio γ=0.5 plain | 0.8174 | 0.7503 | 0.8251 |  |

## Cost

- pointwise: requests=720, prompt_tokens=173926, completion_tokens=720, latency_s_summed=407.822
- batch: requests=36, prompt_tokens=109685, completion_tokens=1440, wall_clock_s=0.458, fallbacks_to_pointwise=0, rate_limit_hits=0
