## trec-covid/test, 50 queries: feedback with nvidia/nemotron-3-ultra-550b-a55b (nvidia), k=20, threshold=0.5; 0 queries have nothing relevant in the hybrid top-20 ("stuck"), 0 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.5812 | 0.0898 | 0.5812 | nan |
| contriever | - |  |  | 0 | 0.0000 |  | 0.2732 | 0.0368 | 0.2732 | nan |
| hyde | - |  |  | 0 | 0.0000 |  | 0.4964 | 0.0760 | 0.4964 | nan |
| rede-rf | no | - | - | 1 | 20.0000 | 1.0000 | 0.6788 | 0.0898 | 0.5280 | nan |
| rede-rf | yes | - | - | 1 | 20.0000 | 1.0000 | 0.6788 | 0.0898 | 0.5280 | nan |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.6384 | 0.0884 | 0.4546 | nan |
| rocchio | yes | 0.0000 | - | 1 | 20.0000 | 1.0000 | 0.6916 | 0.0988 | 0.5686 | nan |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.6522 | 0.0919 | 0.4768 | nan |
| rocchio | yes | 0.1500 | plain | 1 | 20.0000 | 1.0000 | 0.7065 | 0.1027 | 0.5835 | nan |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.6556 | 0.0919 | 0.4816 | nan |
| rocchio | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.7065 | 0.1014 | 0.5794 | nan |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.6893 | 0.1011 | 0.4969 | nan |
| rocchio | yes | 0.5000 | plain | 1 | 20.0000 | 1.0000 | 0.7378 | 0.1106 | 0.6340 | nan |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.6941 | 0.1002 | 0.5200 | nan |
| rocchio | yes | 0.5000 | ortho | 1 | 20.0000 | 1.0000 | 0.7323 | 0.1079 | 0.6109 | nan |
| escape | no | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.6384 | 0.0884 | 0.4546 | nan |
| escape | yes | 0.0000 | - | 3 | 20.0000 | 1.0000 | 0.6916 | 0.0988 | 0.5686 | nan |
| escape | no | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.6556 | 0.0919 | 0.4816 | nan |
| escape | yes | 0.1500 | ortho | 3 | 20.0000 | 1.0000 | 0.7065 | 0.1014 | 0.5794 | nan |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.6714 | 0.0933 | 0.4834 | nan |
| soft | yes | 0.1500 | ortho | 1 | 20.0000 | 1.0000 | 0.7107 | 0.1027 | 0.5834 | nan |

## Judge vs qrels (relevant = P >= 0.5; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 1000 | 465 | 89 | 86 | 360 | 0.8250 | 0.8394 | 0.8439 | 0.1982 | 0.6461 |
| all judged (incl. escape) | 1000 | 465 | 89 | 86 | 360 | 0.8250 | 0.8394 | 0.8439 | 0.1982 | 0.6461 |
| top-k of stuck queries | 0 | 0 | 0 | 0 | 0 | nan | nan | nan | nan | nan |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 1000 | 302 | 3899.8000 | 48.6384 | 2431.9181 | 12408.9664 | - |
| escape (extra) | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | - | - |
| total | 1000 | 302 | 3899.8000 | 48.6384 | 2431.9181 | 12437.0420 | - |
