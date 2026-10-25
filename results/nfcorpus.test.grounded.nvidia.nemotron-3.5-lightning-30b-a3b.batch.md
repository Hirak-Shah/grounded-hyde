## nfcorpus/test, 323 queries: feedback with nvidia/nemotron-3.5-lightning-30b-a3b (nvidia), k=20, threshold=0.2; 76 queries have nothing relevant in the hybrid top-20 ("stuck"), 2 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.3454 | 0.3010 | 0.3454 | 0.0000 |
| contriever | - |  |  | 0 | 0.0000 |  | 0.3173 | 0.2941 | 0.3173 | 0.0045 |
| hyde | - |  |  | 0 | 0.0000 |  | 0.2564 | 0.2928 | 0.2564 | 0.0258 |
| rede-rf | no | - | - | 1 | 20.0000 | 0.9938 | 0.3279 | 0.2950 | 0.1259 | 0.0142 |
| rede-rf | yes | - | - | 1 | 20.0000 | 0.9938 | 0.3279 | 0.2919 | 0.1259 | 0.0142 |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 0.9938 | 0.3480 | 0.3123 | 0.1227 | 0.0081 |
| rocchio | yes | 0.0000 | - | 1 | 20.0000 | 0.9938 | 0.3595 | 0.3217 | 0.1275 | 0.0161 |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 0.9938 | 0.3554 | 0.3138 | 0.1297 | 0.0129 |
| rocchio | yes | 0.1500 | plain | 1 | 20.0000 | 0.9938 | 0.3630 | 0.3191 | 0.1328 | 0.0178 |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 0.9938 | 0.3533 | 0.3152 | 0.1297 | 0.0129 |
| rocchio | yes | 0.1500 | ortho | 1 | 20.0000 | 0.9938 | 0.3609 | 0.3202 | 0.1331 | 0.0177 |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 0.9938 | 0.3563 | 0.3027 | 0.1308 | 0.0123 |
| rocchio | yes | 0.5000 | plain | 1 | 20.0000 | 0.9938 | 0.3631 | 0.3154 | 0.1413 | 0.0169 |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 0.9938 | 0.3560 | 0.3064 | 0.1313 | 0.0124 |
| rocchio | yes | 0.5000 | ortho | 1 | 20.0000 | 0.9938 | 0.3598 | 0.3167 | 0.1415 | 0.0176 |
| escape | no | 0.0000 | - | 3 | 20.1238 | 1.0000 | 0.3480 | 0.3092 | 0.1227 | 0.0081 |
| escape | yes | 0.0000 | - | 3 | 20.1238 | 1.0000 | 0.3595 | 0.3217 | 0.1275 | 0.0161 |
| escape | no | 0.1500 | ortho | 3 | 20.1238 | 1.0000 | 0.3533 | 0.3121 | 0.1297 | 0.0129 |
| escape | yes | 0.1500 | ortho | 3 | 20.1238 | 1.0000 | 0.3609 | 0.3202 | 0.1331 | 0.0177 |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 0.9938 | 0.3554 | 0.3132 | 0.1294 | 0.0119 |
| soft | yes | 0.1500 | ortho | 1 | 20.0000 | 0.9938 | 0.3580 | 0.3189 | 0.1313 | 0.0147 |

## Judge vs qrels (relevant = P >= 0.2; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 6460 | 838 | 1583 | 357 | 3682 | 0.6997 | 0.3461 | 0.7013 | 0.3007 | 0.2868 |
| all judged (incl. escape) | 6518 | 838 | 1586 | 357 | 3737 | 0.7019 | 0.3457 | 0.7013 | 0.2980 | 0.2883 |
| top-k of stuck queries | 1520 | 0 | 359 | 0 | 1161 | 0.7638 | 0.0000 | nan | 0.2362 | 0.0000 |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 323 | 0 | 2978.7337 | 1.0352 | 1035.2116 | 671.9343 | - |
| escape (extra) | 4 | 0 | 27.6904 | 0.0086 | 694.9723 | - | - |
| total | 327 | 0 | 3006.4241 | 1.0438 | 1031.0497 | 705.3935 | - |
