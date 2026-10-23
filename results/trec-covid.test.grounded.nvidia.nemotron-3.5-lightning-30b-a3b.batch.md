## trec-covid/test, 50 queries: feedback with nvidia/nemotron-3.5-lightning-30b-a3b (nvidia), k=20, threshold=0.2; 0 queries have nothing relevant in the hybrid top-20 ("stuck"), 0 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.5812 | 0.0898 | 0.5812 | nan |
| contriever | - |  |  | 0 | 0.0000 |  | 0.2732 | 0.0368 | 0.2732 | nan |
| hyde | - |  |  | 0 | 0.0000 |  | 0.5642 | 0.0882 | 0.5642 | nan |
| rede-rf | no | - | - | 1 | 20.0000 | 1.0000 | 0.6297 | 0.0818 | 0.4779 | nan |
| rede-rf | yes | - | - | 1 | 20.0000 | 1.0000 | 0.6297 | 0.0818 | 0.4779 | nan |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.5645 | 0.0786 | 0.4122 | nan |
| rocchio | yes | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.6465 | 0.0956 | 0.5403 | nan |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.5725 | 0.0786 | 0.4188 | nan |
| rocchio | yes | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.6610 | 0.0960 | 0.5538 | nan |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.5776 | 0.0794 | 0.4234 | nan |
| rocchio | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.6615 | 0.0962 | 0.5488 | nan |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.6006 | 0.0787 | 0.4226 | nan |
| rocchio | yes | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.6848 | 0.0991 | 0.5907 | nan |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.6071 | 0.0820 | 0.4523 | nan |
| rocchio | yes | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.6755 | 0.0971 | 0.5650 | nan |
| escape | no | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.5645 | 0.0786 | 0.4122 | nan |
| escape | yes | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.6465 | 0.0956 | 0.5403 | nan |
| escape | no | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.5776 | 0.0794 | 0.4234 | nan |
| escape | yes | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.6615 | 0.0962 | 0.5488 | nan |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.6087 | 0.0832 | 0.4351 | nan |
| soft | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.6685 | 0.0975 | 0.5547 | nan |

## Judge vs qrels (relevant = P >= 0.2; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 1000 | 435 | 166 | 116 | 283 | 0.7180 | 0.7238 | 0.7895 | 0.3697 | 0.4241 |
| all judged (incl. escape) | 1000 | 435 | 166 | 116 | 283 | 0.7180 | 0.7238 | 0.7895 | 0.3697 | 0.4241 |
| top-k of stuck queries | 0 | 0 | 0 | 0 | 0 | nan | nan | nan | nan | nan |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 50 | 0 | 2209.8000 | 1.6334 | 1633.3831 | 583.6369 | - |
| escape (extra) | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | - | - |
| total | 50 | 0 | 2209.8000 | 1.6334 | 1633.3831 | 612.0269 | - |
