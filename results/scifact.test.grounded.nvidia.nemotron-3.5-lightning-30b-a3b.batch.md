## scifact/test, 300 queries: feedback with nvidia/nemotron-3.5-lightning-30b-a3b (nvidia), k=20, threshold=0.2; 30 queries have nothing relevant in the hybrid top-20 ("stuck"), 2 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.7008 | 0.9577 | 0.7008 | 0.0000 |
| contriever | - |  |  | 0 | 0.0000 |  | 0.6493 | 0.9260 | 0.6493 | 0.0706 |
| hyde | - |  |  | 0 | 0.0000 |  | 0.6908 | 0.9510 | 0.6908 | 0.1435 |
| rede-rf | no | - | - | 1 | 20.0000 | 0.9933 | 0.6685 | 0.9313 | 0.1882 | 0.0298 |
| rede-rf | yes | - | - | 1 | 20.0000 | 0.9933 | 0.6705 | 0.9313 | 0.1882 | 0.0298 |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 0.9933 | 0.7122 | 0.9570 | 0.2074 | 0.0320 |
| rocchio | yes | 0.0000 | - | 1 | 20.0000 | 0.9933 | 0.7345 | 0.9677 | 0.2352 | 0.0492 |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 0.9933 | 0.7154 | 0.9537 | 0.2078 | 0.0230 |
| rocchio | yes | 0.1500 | plain | 1 | 20.0000 | 0.9933 | 0.7402 | 0.9643 | 0.2361 | 0.0600 |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 0.9933 | 0.7144 | 0.9570 | 0.2252 | 0.0230 |
| rocchio | yes | 0.1500 | ortho | 1 | 20.0000 | 0.9933 | 0.7383 | 0.9643 | 0.2379 | 0.0591 |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 0.9933 | 0.7223 | 0.9427 | 0.2065 | 0.0562 |
| rocchio | yes | 0.5000 | plain | 1 | 20.0000 | 0.9933 | 0.7396 | 0.9660 | 0.2370 | 0.0753 |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 0.9933 | 0.7160 | 0.9537 | 0.2156 | 0.0335 |
| rocchio | yes | 0.5000 | ortho | 1 | 20.0000 | 0.9933 | 0.7330 | 0.9643 | 0.2557 | 0.0569 |
| escape | no | 0.0000 | - | 3 | 20.2000 | 0.9967 | 0.7110 | 0.9537 | 0.2074 | 0.0320 |
| escape | yes | 0.0000 | - | 3 | 20.2000 | 0.9967 | 0.7312 | 0.9677 | 0.2352 | 0.0492 |
| escape | no | 0.1500 | ortho | 3 | 20.2000 | 0.9967 | 0.7132 | 0.9537 | 0.2252 | 0.0230 |
| escape | yes | 0.1500 | ortho | 3 | 20.2000 | 0.9967 | 0.7349 | 0.9643 | 0.2379 | 0.0591 |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 0.9933 | 0.7244 | 0.9510 | 0.2017 | 0.0248 |
| soft | yes | 0.1500 | ortho | 1 | 20.0000 | 0.9933 | 0.7353 | 0.9583 | 0.2486 | 0.0502 |

## Judge vs qrels (relevant = P >= 0.2; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 6000 | 265 | 822 | 35 | 4878 | 0.8572 | 0.2438 | 0.8833 | 0.1442 | 0.3296 |
| all judged (incl. escape) | 6073 | 265 | 823 | 35 | 4950 | 0.8587 | 0.2436 | 0.8833 | 0.1426 | 0.3300 |
| top-k of stuck queries | 600 | 0 | 134 | 0 | 466 | 0.7767 | 0.0000 | nan | 0.2233 | 0.0000 |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 300 | 36 | 3058.9900 | 1.5444 | 1544.3845 | 4015.1128 | - |
| escape (extra) | 5 | 0 | 34.8133 | 0.0280 | 1681.2319 | - | - |
| total | 305 | 36 | 3093.8033 | 1.5724 | 1546.6279 | 4114.5157 | - |
