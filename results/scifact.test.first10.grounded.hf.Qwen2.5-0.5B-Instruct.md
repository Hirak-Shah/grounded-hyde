## scifact/test, 10 queries: feedback with Qwen/Qwen2.5-0.5B-Instruct (hf), k=20, threshold=0.5; 2 queries have nothing relevant in the hybrid top-20 ("stuck"), 10 have nothing the judge calls relevant

| method | hyde | gamma | neg | rounds | judged/q | found | nDCG@10 | R@100 | nDCG@10_resid | nDCG@10_stuck |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | - |  |  | 0 | 0.0000 |  | 0.5436 | 0.9000 | 0.5436 | 0.0000 |
| contriever | - |  |  | 0 | 0.0000 |  | 0.5551 | 0.9000 | 0.5551 | 0.0000 |
| rede-rf | no | - | - | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| rocchio | no | 0.0000 | - | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| rocchio | no | 0.1500 | plain | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| rocchio | no | 0.1500 | ortho | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| rocchio | no | 0.5000 | plain | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| rocchio | no | 0.5000 | ortho | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| escape | no | 0.0000 | - | 3 | 60.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| escape | no | 0.1500 | ortho | 3 | 60.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |
| soft | no | 0.1500 | ortho | 1 | 20.0000 | 0.0000 | 0.5551 | 0.9000 | 0.0000 | 0.0000 |

## Judge vs qrels (relevant = P >= 0.5; pairs missing from the qrels count as non-relevant)

| pairs | n | tp | fp | fn | tn | accuracy | precision | recall | fpr | kappa |
|---|---|---|---|---|---|---|---|---|---|---|
| top-k | 200 | 0 | 0 | 9 | 191 | 0.9550 | nan | 0.0000 | 0.0000 | 0.0000 |
| all judged (incl. escape) | 667 | 0 | 0 | 10 | 657 | 0.9850 | nan | 0.0000 | 0.0000 | 0.0000 |
| top-k of stuck queries | 40 | 0 | 0 | 0 | 40 | 1.0000 | nan | nan | 0.0000 | nan |

## LLM usage (latency as measured on the first, uncached call)

| stage | judgments | cached | prompt_tokens/q | latency_s/q | ms/judgment | wall_s | cost_usd |
|---|---|---|---|---|---|---|---|
| top-k (single round) | 200 | 200 | 4493.3000 | 18.9060 | 945.3008 | 0.2442 | - |
| escape (extra) | 467 | 467 | 10483.4000 | 45.1684 | 967.2033 | - | - |
| total | 667 | 667 | 14976.7000 | 64.0744 | 960.6358 | 1.2024 | - |
