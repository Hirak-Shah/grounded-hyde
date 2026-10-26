## fiqa/test, 648 queries: feedback with nvidia/nemotron-3.5-lightning-30b-a3b (nvidia), k=20, threshold=0.2; 210 queries have nothing relevant in the hybrid top-20 ("stuck"), 0 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.2926 | 0.6299 | 0.2926 | 0.0000 |
| contriever | - |  |  | 0 | 0.0000 |  | 0.2449 | 0.5619 | 0.2449 | 0.0215 |
| hyde | - |  |  | 0 | 0.0000 |  | 0.2655 | 0.6168 | 0.2655 | 0.0809 |
| rede-rf | no | - | - | 1 | 20.0000 | 1.0000 | 0.1882 | 0.5182 | 0.0307 | 0.0092 |
| rede-rf | yes | - | - | 1 | 20.0000 | 1.0000 | 0.1882 | 0.5182 | 0.0307 | 0.0092 |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.2532 | 0.6111 | 0.0400 | 0.0046 |
| rocchio | yes | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.2880 | 0.6487 | 0.0659 | 0.0123 |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.2579 | 0.6142 | 0.0432 | 0.0080 |
| rocchio | yes | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.2950 | 0.6582 | 0.0681 | 0.0165 |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.2564 | 0.6097 | 0.0422 | 0.0074 |
| rocchio | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.2902 | 0.6559 | 0.0689 | 0.0134 |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.2681 | 0.6118 | 0.0436 | 0.0081 |
| rocchio | yes | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.3019 | 0.6738 | 0.0750 | 0.0211 |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.2602 | 0.6083 | 0.0438 | 0.0073 |
| rocchio | yes | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.2893 | 0.6564 | 0.0664 | 0.0161 |
| escape | no | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.2532 | 0.6111 | 0.0400 | 0.0046 |
| escape | yes | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.2880 | 0.6487 | 0.0659 | 0.0123 |
| escape | no | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.2564 | 0.6097 | 0.0422 | 0.0074 |
| escape | yes | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.2902 | 0.6559 | 0.0689 | 0.0134 |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.2804 | 0.6138 | 0.0464 | 0.0100 |
| soft | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.3033 | 0.6620 | 0.0664 | 0.0175 |

## Judge vs qrels (relevant = P >= 0.2; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 12960 | 619 | 8232 | 69 | 4040 | 0.3595 | 0.0699 | 0.8997 | 0.6708 | 0.0347 |
| all judged (incl. escape) | 12960 | 619 | 8232 | 69 | 4040 | 0.3595 | 0.0699 | 0.8997 | 0.6708 | 0.0347 |
| top-k of stuck queries | 4200 | 0 | 2935 | 0 | 1265 | 0.3012 | 0.0000 | nan | 0.6988 | 0.0000 |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 948 | 0 | 2633.9846 | 2.8109 | 1921.3499 | 13452.4842 | - |
| escape (extra) | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | - | - |
| total | 948 | 0 | 2633.9846 | 2.8109 | 1921.3499 | 13607.2249 | - |
