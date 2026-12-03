# grounded-hyde

Zero-shot dense retrieval with LLM-judged relevance feedback, built on
[HyDE](https://github.com/texttron/hyde) (Gao et al., ACL 2023). The proposal is in
[`docs/Grounded_HyDE_Project_v2.md`](docs/Grounded_HyDE_Project_v2.md) (revised) and
[`docs/Grounded_HyDE_Project.md`](docs/Grounded_HyDE_Project.md) (original).

The LLM plays several roles: it **writes** hypothetical documents (HyDE), **judges**
real retrieved documents (feedback), **writes near-miss negatives** (L3), **rewrites**
its hypothetical document from judged evidence (L4), and supplies a **routing signal** (L5).

## Status

| Piece | Code | Verified |
|---|---|---|
| BEIR loading (`data.py`) | done | SciFact, NFCorpus, FiQA, TREC-COVID |
| BM25 and BM25+RM3 in pure Python (`retrieval/bm25.py`) | done | unit test against bm25s; all four datasets |
| Contriever and exact dense search, or Pyserini's prebuilt vectors (`retrieval/dense.py`) | done | all four datasets match published scores |
| RRF hybrid (`retrieval/hybrid.py`) | done | all four datasets |
| Evaluation, significance tests, residual collection, judge agreement with the qrels (`evaluate.py`) | done | unit tests |
| Rocchio with normalized components and orthogonal negatives (`feedback/rocchio.py`) | done | unit tests |
| Judged-feedback loop with escape mode; oracle and memoizing judges (`feedback/loop.py`, `feedback/judges.py`) | done | unit tests; oracle runs |
| LLM API client (provider presets, key from env/.env, cache, per-model rate limits with adaptive 429 handling, n samples per request, cost), API and HF judges (`llm.py`) | done | unit tests; live on the NVIDIA API (Nemotron-3.5 Lightning, Nemotron-3 Ultra) |
| HyDE reproduction (`expansion/hyde.py`, `scripts/run_hyde.py`) | done | all four datasets, 3 seeds each (Nemotron-3.5 Lightning); SciFact 69.1 nDCG@10 = paper |
| ReDE-RF / Grounded HyDE with an LLM judge, pointwise or batched (`scripts/run_grounded.py`, driven by `scripts/run_experiments.py`) | done | all four datasets (Lightning, batched); TREC-COVID with Ultra (pointwise); significance tests (`scripts/significance.py`) |
| Interactive demo on SciFact (`app/demo.py`, Gradio) | done | cached test queries match the saved runs; offline with no API call |
| L5: LLM-aware, cost-aware router: QPP + TF-IDF + LLM-signal features, Naive Bayes / logistic regression / gradient boosting, budget curves (`selective/`, `scripts/run_router.py`) | done | all four datasets, leave-one-dataset-out |
| Add-ons L3, LLM-imagined near-miss negatives, and L4, grounded regeneration (`expansion/near_miss.py`, `expansion/regenerate.py`, `scripts/run_llm_addons.py`) | done | SciFact, TREC-COVID (Nemotron-3.5 Lightning); significance vs the default; unit tests with mocked LLM responses |
| LTR | to do | |

## Setup

Target machine: a Windows laptop with an AMD Radeon RX 5600M (6 GB), a Ryzen 5 4600H and 16 GB RAM.
PyTorch cannot use this GPU on Windows: CUDA is NVIDIA-only, and ROCm does not support this RDNA1 card.
So the work splits like this:

- **Contriever encoding runs on the CPU.** It is the only heavy local step, it runs once per corpus,
  and the embeddings are cached.
- **The LLM runs through a hosted API with an API key**: HyDE generation, relevance judging, and the
  later add-ons. No local LLM and no GPU are needed for it.
- **The stack is pure Python** (bm25s, HF transformers, ir_datasets, ir_measures), because Pyserini
  needs Java 21 and is not supported on Windows.

### Environment

```bash
conda create -y -n ghyde python=3.12
conda activate ghyde
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> If packages seem to come from `AppData\Roaming\Python\Python312\site-packages`, your user
> site-packages is leaking into the env. Set `PYTHONNOUSERSITE=1` before installing and running.

### API key

1. Pick a provider in `configs/default.yaml` (`llm.provider`). Every preset uses the OpenAI-compatible
   chat API, so switching is one line:

   | Provider | Default model | logprobs (soft judgments) | Notes |
   |---|---|---|---|
   | `nvidia` (default) | Nemotron-3.5 Lightning 30B-A3B | yes | **Free** (build.nvidia.com). Rate limits are per model; see below |
   | `deepinfra` | Llama-3.1-8B-Instruct | yes | Same model family as ReDE-RF's judge study, so results compare; pay per token |
   | `openai` | `gpt-6-luna` | not documented; probe it | Sent with `reasoning_effort: none`; price set from OpenAI's models page (Oct 2026) |
   | `groq` | llama-3.1-8b-instant | no (HTTP 400) | Free tier with daily caps; fine for development |
   | `openrouter` | llama-3.1-8b-instruct | depends on the routed provider | One key for many models (useful for the LLM-size study) |
   | `gemini` | gemini-2.5-flash | no | Free tier is limited to about 10–15 requests/minute (`rpm: 10`): too slow for full runs |

2. Put the key in a git-ignored `.env` file in this folder. Copy `.env.example` and fill in the line
   for your provider, for example `NVIDIA_API_KEY=nvapi-...`. A normal environment variable works too.
   The key is never written to the config, the cache or the logs.

3. Check the setup, and which optional parameters your provider accepts:

   ```bash
   python scripts/smoke_llm.py --probe
   ```

   If `--probe` says `logprobs` is rejected or returns nothing, set `logprobs: false` for that provider.
   Judgments are then hard 0/1, and the "soft" feedback variant equals the hard one. If `seed` or
   `temperature` is rejected, set `seed: false` or `temperature: false` for that provider.

### NVIDIA free tier: models and rate limits

Probed in October 2026 with this project's key. Many listed models answer "not found for account"
(Mistral-7B, Gemma, Granite, Nemotron-3 Super); these two work, return logprobs, and accept `n` > 1:

| Model | Role | Sustained rate (measured) | Note |
|---|---|---|---|
| `nvidia/nemotron-3.5-lightning-30b-a3b` | main generator and judge | 30 requests/min (44 of 45 ok) | about 3 s per 256-token passage |
| `nvidia/nemotron-3-ultra-550b-a55b` | large model, subset only | about 5 requests/min (15 of 90 ok at 30/min) | about 12 s per 256-token passage |

Both run with thinking switched off (`chat_template_kwargs: {enable_thinking: false}`), so a judgment is
a single answer token. The client paces each model at its own `rpm`; an HTTP 429 pauses all threads,
slows the rate, and then recovers. HyDE asks for all 8 samples in one request (`native_n`).

`scripts/run_experiments.py` runs everything in order and resumes from the cache after an interruption.
The Ultra subset (`--large`: TREC-COVID end to end, SciFact HyDE) has its own limit and runs in parallel.
Keep the laptop plugged in and awake.

**The limits are not stable.** After about an hour of steady use (around 03:10), Lightning dropped from
30 to roughly 5 requests/minute; even 17/minute got half 429s, and pausing Ultra did not help. Pointwise
judging (one request per document, 26.4K requests for the four datasets) then needs days. So the main runs
use **batched judging** (`judge.mode: batch`): all 20 documents of a query in one request, answered as
20 space-separated digits, each a separate token whose logprobs give that document's P(relevant). That is
1,321 requests instead of 26.4K. See "Batched vs pointwise judging" below for the validation.

### What the API costs

The core datasets have 1,321 test queries. Treat these as estimates; `run_hyde.py` and `run_grounded.py`
report the measured tokens and, when `price_per_million` is set, the dollar cost.

| Stage | Requests | Tokens |
|---|---|---|
| HyDE, 8 samples per query, one seed | about 10.6K | about 0.3M in, about 2M out (passages of about 200 tokens) |
| Judging the top-20 once | about 26.4K | about 6.6M in, 26K out |

At the `gpt-6-luna` price in the config ($0.10 per million input tokens, $0.50 per million output),
that is about $1.10 per HyDE seed and $0.70 for judging. Escape mode and the add-ons add a little;
3 seeds plus ablations stay well under $10. All calls are cached, so reruns are free. Free tiers can
run the quick `--limit` checks but are too rate-limited for full runs.

### Encoding time on this CPU

Measured with Contriever at 512 tokens on the Ryzen 5 4600H: SciFact took 27 minutes (5.2K docs) and
NFCorpus 20 minutes (3.6K docs). Estimates for the others: FiQA (57.6K short docs) about 2–3 hours,
TREC-COVID (171K docs) about 8–10 hours. That is why the default skips it.

**Default: Pyserini's prebuilt vectors** (`encoder.source: prebuilt` in `configs/default.yaml`).
`setup_dense` downloads Pyserini's flat FAISS index of the same model
(facebook/contriever, 512 tokens; from rgw.cs.uwaterloo.ca), checks the published md5, unpacks it
into `cache/prebuilt/` and reads it with faiss-cpu. No Pyserini or Java is needed, and only the
queries are encoded here. The vectors are reordered to our corpus order. On first use, 32 sampled
documents are encoded here and must reach cosine ≥ 0.999 with the prebuilt vectors. Corpus documents
missing from the index are encoded here (up to 1% of the corpus; more is an error), and index
documents not in our corpus are dropped.

| Dataset | Download | Docs | Contriever nDCG@10 (test), prebuilt | Pyserini's published |
|---|---|---|---|---|
| SciFact | 14.8 MB | 5,183 | 64.93 (encoded here: 64.93) | 64.93 |
| NFCorpus | 10.3 MB | 3,633 | 31.73 (encoded here: 31.73) | 31.73 |
| FiQA | 164 MB | 57,638 | 24.49 | 24.49 |
| TREC-COVID | 488 MB | 171,332 | 27.32 | 27.32 |
| ArguAna | 24.7 MB | 8,674 | not downloaded | |

The archive is deleted after unpacking; the unpacked index is about as large as the `.npy` would be
(TREC-COVID ≈ 526 MB). On SciFact, every document's cosine with our own encoding is ≥ 0.9999995.
Rankings differ only at near-ties, because Pyserini encoded in fp16: top-100 overlap is 99.94%. On
FiQA and TREC-COVID the index ids match our corpus exactly, and the 32-document check gave a minimum
cosine of 0.99997 and 1.0. R@100 also equals Pyserini's (FiQA 0.5619, TREC-COVID 0.0368). First run:
the archive download took about 1 min (FiQA) and 3 min (TREC-COVID). The rest of TREC-COVID's 20-min
setup was ir_datasets fetching the corpus text. After that, loading the vectors takes under 1 s.

**To encode on this CPU instead**, set `encoder.source: encode`. Each corpus is then encoded once
(overnight for FiQA and TREC-COVID) and cached in `cache/embeddings/`, which already holds SciFact and
NFCorpus. The SciFact and NFCorpus baselines under "Results so far" were computed this way. With the
prebuilt default they give the same Contriever nDCG@10 to four decimals.

## Running

```bash
# Non-LLM baselines: BM25, BM25+RM3, Contriever, Contriever+VPRF, hybrid RRF
python scripts/run_baselines.py --dataset scifact

# Add-on L1: feedback with the human qrels as the judge (headroom; needs run_baselines first)
python scripts/oracle_rocchio.py --dataset scifact

# Everything with the LLM, in order and resumable (logs in logs/); the large-model subset in parallel
python scripts/run_experiments.py
python scripts/run_experiments.py --large

# HyDE with the configured LLM API: quick check, then a full seed (--provider / --model override the config)
python scripts/run_hyde.py --dataset scifact --limit 20
python scripts/run_hyde.py --dataset scifact --seed 0

# ReDE-RF and Grounded HyDE with an LLM judge (needs run_baselines first). The judge is the
# configured API by default (`judge` in configs/default.yaml; --provider / --judge-model override it).
python scripts/run_grounded.py --dataset scifact --limit 10 --judge-backend hf      # CPU check, tiny local judge, no key
python scripts/run_grounded.py --dataset scifact --limit 10                         # API check on 10 queries
python scripts/run_grounded.py --dataset scifact
python scripts/run_grounded.py --dataset scifact --hyde hyde.nemotron-3.5-lightning-30b-a3b.n8.s0.test.docs.jsonl  # + HyDE
python scripts/run_grounded.py --dataset scifact --judge-mode pointwise            # one request per document (ReDE-RF style)

# Compare batched with pointwise judging on queries already judged pointwise (no new pointwise calls)
python scripts/validate_batch_judge.py --dataset scifact

# Significance tests and HyDE seed spread for the final runs (writes results/significance.md)
python scripts/significance.py

# Add-ons L3 (imagined near-miss negatives) and L4 (grounded regeneration); needs run_grounded first.
# Judgments are replayed from the cache; new requests: 1 near-miss + 1 rewrite per query
python scripts/run_llm_addons.py --dataset scifact --limit 10
python scripts/run_llm_addons.py --dataset scifact --rpm 5 --workers 2   # gentle when the API throttles
python scripts/run_llm_addons.py --summary      # all datasets: results/llm_addons.md

# Add-on L5, the router: the familiarity probe (1 short API request per query, cached), then
# features from the caches (no API calls) and the evaluation (writes results/router.*)
python scripts/run_router.py --probe
python scripts/run_router.py --refresh

# Unit tests
pytest -q
```

Datasets: `scifact`, `nfcorpus`, `fiqa`, `trec-covid` (core), `arguana` (optional).
HyDE files are named `hyde.<model>.n<N>.s<seed>.<split>.docs.jsonl`, so models never overwrite each other.

Outputs: TREC run files in `runs/<dataset>/`, metric tables in `results/`, and embeddings,
LLM generations and judgments in `cache/`.

`run_grounded.py` judges the top-k of the hybrid ranking once and reuses those judgments for every
configuration, so the sweep costs one LLM pass (escape mode judges a few extra documents for queries
where nothing was judged relevant). Configurations: ReDE-RF (positives only, plain mean; falls back to
the query, or to the HyDE vector with `--hyde`), Rocchio with γ ∈ {0, 0.15, 0.5} × {plain, orthogonal}
negatives, escape mode (3 rounds, γ ∈ {0, 0.15}), and soft (probability-weighted) feedback. With
`--hyde`, every configuration also runs with the hypothetical documents as the δ term (`--delta`,
default 0.5) and the HyDE vector as fallback. **Soft feedback needs logprobs:** with a provider whose
`logprobs` flag is false in `configs/default.yaml`, the API judge answers a hard 0/1, so the soft row
equals the hard one; the output says so. It writes, with `<judge>` =
`<provider>.<model>` (e.g. `deepinfra.Meta-Llama-3.1-8B-Instruct`) or `hf.<model>`:

- `runs/<dataset>/grounded.<judge>.<config>.<split>[.firstN].run`, one run per configuration;
- `runs/<dataset>/judge.<judge>.<split>[.firstN].tsv`, every judgment with its qrel;
- `results/<dataset>.<split>[.firstN].grounded.<judge>.{csv,md}`: nDCG@10, R@100, residual nDCG@10,
  and nDCG@10 on stuck queries (nothing relevant in the top-k) per configuration;
- `results/...grounded.<judge>.judge.json`: judge accuracy, precision, recall, false-positive rate and
  Cohen's κ against the qrels (documents missing from the qrels count as non-relevant), and LLM usage
  (prompt tokens, latency and, when the provider has prices, dollars, for the top-k pass and for escape mode).

Use `--limit N` for a quick check on the first N queries, and `--judge-backend` / `--provider` /
`--judge-model` to override the config. Without the provider's API key the script stops before any
work and suggests `--judge-backend hf`.

## Demo

An interactive page over SciFact (proposal C6) that runs the whole pipeline for one query and shows each
LLM role:

1. BM25, Contriever and hybrid (RRF) results;
2. the LLM as **writer**: the 8 HyDE passages;
3. the LLM as **judge**: P(relevant) for each of the hybrid top-20, against the qrels for a test query
   (agrees / false positive / missed);
4. the Grounded HyDE ranking next to hybrid, HyDE and ReDE-RF, with nDCG@10 and R@100 for a test query;
5. LLM requests and tokens per role, and whether they came from the cache.

```bash
python app/demo.py              # then open http://127.0.0.1:7860 (loading takes about 30 s)
python app/demo.py --offline    # never call the API
```

![The demo on SciFact test query 957](docs/demo.png)

- **Test queries run offline.** The LLM answers for all 300 SciFact test queries are in `cache/llm` from the
  experiments, so they make no API call (about 3 s per query on the laptop CPU). For them, the first stage
  is read from `runs/scifact/{bm25,contriever,hybrid}.test.run`, the rankings the experiments judged. Every
  ranking then matches the saved runs (checked on 30 queries). `http://127.0.0.1:7860/?q=957` opens the
  page with test query 957 already run.
- **A typed query** is computed live (BM25, Contriever with the prebuilt vectors, RRF). It sends 2 requests
  to the configured API (1 for the 8 passages, 1 for the batched judgments). It has no qrels, so no nDCG.
  While a request waits on the rate limit (or after an HTTP 429), the status line says so and counts down.
- The settings are those of the results below: Nemotron-3.5 Lightning, batched judging at threshold 0.2,
  and Grounded HyDE = γ 0.15 orthogonal + HyDE (δ 0.5). The add-on roles (L3–L5) are not in the demo yet.

## Results so far

### Batched vs pointwise judging (validation)

`scripts/validate_batch_judge.py` takes the SciFact queries whose pointwise judgments were already cached
(36 queries, 720 documents, Nemotron-3.5 Lightning) and judges the same documents in batches:

| | Pointwise (t = 0.5) | Batched (t = 0.5) | Batched (t = 0.2) |
|---|---|---|---|
| Requests | 720 | 36 | 36 |
| Prompt tokens | 174K | 110K | 110K |
| Documents judged relevant | 13.6% | 7.5% | 13.6% |
| Precision / recall / κ vs qrels | 0.32 / 0.80 / 0.41 | 0.43 / 0.59 / 0.46 | 0.35 / 0.87 / 0.45 |
| nDCG@10, ReDE-RF update | 75.8 | 73.7 | 79.2 |
| nDCG@10, Rocchio γ = 0 | 80.5 | 75.0 | **82.5** |
| nDCG@10, Rocchio γ = 0.5 plain | 81.7 | 75.0 | **82.5** |

On these queries the hybrid ranking alone scores 80.1.

- **At the usual threshold, batched answers are more conservative:** half as many documents are judged
  relevant and recall drops. Feedback then gets worse, because queries with no relevant document fall back
  to the Contriever query vector, which ranks worse than the hybrid list.
- **Lowering the batch threshold to 0.2** makes batch mark as many documents relevant as pointwise judging
  does. This calibration uses no qrels. Batch is then at least as good as pointwise on every measure, with
  20 times fewer requests, so `judge.batch_threshold: 0.2` is fixed from these 36 queries and used everywhere.
- **Agreement between the two judges is 91%** (κ 0.53), slightly lower in ranks 1–10 (88%) than in ranks
  11–20 (94%).
- **Caveat:** 36 queries is a small sample, so treat the differences as indicative.
- **Size study:** Ultra's TREC-COVID run stays pointwise.

### LLM results

Generator and judge: Nemotron-3.5 Lightning (NVIDIA free API), with batched judging at threshold 0.2. Each
judge pass covers the top-20 of the hybrid ranking, and "+ HyDE" adds the hypothetical documents as the
δ term (δ = 0.5). Metric: nDCG@10 × 100 on the full test sets. HyDE is the mean of 3 seeds; feedback uses
the seed-0 HyDE documents.

| Method | SciFact (300 q) | TREC-COVID (50 q) | NFCorpus (323 q) | FiQA (648 q) | All (1,321 q, pooled) |
|---|---|---|---|---|---|
| Contriever | 64.9 | 27.3 | 31.7 | 24.5 | |
| Hybrid (BM25 + Contriever, the judged list) | 70.1 | 58.1 | 34.5 | 29.3 | 40.9 |
| HyDE, mean ± std of 3 seeds | 69.1 ± 0.5 | 56.0 ± 0.6 | 25.8 ± 0.1 | 26.7 ± 0.2 | 37.1 (seed 0) |
| HyDE, paper (InstructGPT 175B) | 69.1 | 59.3 | — | 27.3 | |
| ReDE-RF update (positives, plain mean; our reimplementation) | 66.9 | 63.0 | 32.8 | 18.8 | 34.8 |
| Rocchio γ = 0 + HyDE | 73.5 | 64.7 | 36.0 | 28.8 | |
| **Grounded HyDE, default** (γ = 0.15 orthogonal + HyDE) | **73.8** | **66.1** | **36.1** | 29.0 | **42.3** |
| Grounded HyDE, γ = 0.5 plain + HyDE | 74.0 | **68.5** | 36.3 | **30.2** | **43.1** |
| Soft (probability-weighted), γ = 0.15 orthogonal + HyDE | 73.5 | 66.9 | 35.8 | 30.3 | |
| Escape mode (3 rounds), γ = 0.15 orthogonal + HyDE | 73.5 | 66.1 | 36.1 | 29.0 | |
| **With Nemotron-3 Ultra 550B** (pointwise judge): Grounded HyDE default / γ = 0.5 | | 70.6 / **73.8** | | | |

The default row was fixed in advance; the γ = 0.5 row is the best of the γ sweep on the test queries.

**Significance** (`results/significance.md`): paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected
over all 34 comparisons.

- **Pooled over all 1,321 queries,** the default beats the hybrid ranking (+1.4, p < 0.05), HyDE (+5.2,
  p < 0.01) and ReDE-RF (+7.5, p < 0.01). γ = 0.5 beats the hybrid ranking by +2.2 (p < 0.01).
- **SciFact:** significant against all three.
- **NFCorpus:** significant against HyDE and ReDE-RF, but not against the hybrid ranking.
- **FiQA:** significant against ReDE-RF (and γ = 0.5 against HyDE); level with the hybrid ranking.
- **TREC-COVID:** with only 50 queries, Lightning's gains (+8 over the hybrid ranking) miss significance
  after correction, except γ = 0.5 vs the hybrid ranking. Ultra's default is significant against both the
  hybrid ranking and Lightning's ReDE-RF.

**What the LLM runs show:**

1. **HyDE reproduces with a free 30B model:** 69.1 on SciFact exactly as in the paper, and 26.7 vs 27.3 on
   FiQA. It is below the paper on TREC-COVID (56.0 vs 59.3, close to ReDE-RF's 56.9). On NFCorpus, HyDE is far
   below even Contriever (25.8 vs 31.7).
2. **Grounding HyDE in judged real documents fixes it.** Over HyDE alone (seed 0): +4.7 (SciFact), +9.7
   (TREC-COVID), +10.5 (NFCorpus) and +2.5 (FiQA) with the default.
3. **Negatives help where there are many relevant documents per query, as the oracle study predicted.**
   γ = 0 → 0.5 adds +3.8 on TREC-COVID (+4.6 with the Ultra judge) and only +0.4 to +1.4 elsewhere.
4. **The query-anchored update is the robust one.** On FiQA the LLM judge is nearly useless: it calls 68%
   of the top-20 relevant, with precision 0.07 and κ 0.03 against the qrels. ReDE-RF's plain mean then
   collapses to 18.8, 10.4 below the hybrid ranking; it is also below the hybrid ranking on SciFact and
   NFCorpus. Grounded HyDE stays level with the hybrid ranking on FiQA (29.0, or 30.2 at γ = 0.5) and is
   above it everywhere else. This is the oracle noise study's prediction played out with a real judge.
5. **The judge matters more than the generator.** Ultra 550B writes worse HyDE documents than Lightning
   (49.6 vs 56.4 on TREC-COVID, 67.8 vs 69.1 on SciFact). As a judge it agrees far better with the qrels
   (κ 0.65 vs 0.42), and every feedback method gains 4.5–5.3 points with it.
6. **Escape mode does little with these judges:** they rarely find nothing relevant (2 of 300 SciFact queries).
7. **Batched judging works:** after its threshold is calibrated, it matches or beats pointwise judging
   with 20× fewer requests.

**Judge agreement with the qrels** (Lightning, batched, threshold 0.2):

| Dataset | Precision | Recall | κ |
|---|---|---|---|
| SciFact | 0.24 | 0.88 | 0.33 |
| TREC-COVID | 0.72 | 0.79 | 0.42 |
| NFCorpus | 0.35 | 0.70 | 0.29 |
| FiQA | 0.07 | 0.90 | 0.03 |

The threshold was calibrated on SciFact. On FiQA it is far too lenient: financial "relevance" is loose,
and the qrels hold only about 2.6 relevant answers per question. A per-dataset, label-free calibration
(matching a target relevant rate) is the obvious next fix.

**Model size, TREC-COVID** (each column uses that model as generator and judge; Lightning judges in batches
at threshold 0.2, Ultra pointwise at 0.5, so judging mode is confounded with size):

| Method | Nemotron-3.5 Lightning (30B, 3B active) | Nemotron-3 Ultra (550B, 55B active) |
|---|---|---|
| HyDE alone | 56.4 | 49.6 |
| ReDE-RF update | 63.0 | 67.9 |
| Rocchio γ = 0 + HyDE | 64.7 | 69.2 |
| **Grounded HyDE, default** | 66.1 | **70.6** |
| Grounded HyDE, γ = 0.5 plain + HyDE | 68.5 | **73.8** |
| Judge vs qrels: precision / recall / κ | 0.72 / 0.79 / 0.42 | 0.84 / 0.84 / **0.65** |

**What it cost** (NVIDIA free tier, so $0; requests and time):

| Run | Model | Requests | Time |
|---|---|---|---|
| HyDE, 4 datasets × 3 seeds | Lightning | 3,963 (8 samples each) | about 13 h (rate-limited) |
| Judging, 4 datasets (batched; 15 FiQA batches fell back to pointwise) | Lightning | 1,630 | about 6 h |
| HyDE (SciFact, TREC-COVID) + pointwise judging (TREC-COVID) | Ultra | 350 + 1,000 | about 6 h |

Pointwise judging of the four datasets would have taken 26,420 requests: about 15 hours at 30/min, and
days at the throttled 5/min.

Full tables: `results/<dataset>.test.grounded.nvidia.<model>[.batch].{md,csv,judge.json}` and `results/significance.md`.

### Baselines, nDCG@10 × 100 (test split)

| Method | SciFact | NFCorpus | FiQA | TREC-COVID |
|---|---|---|---|---|
| BM25 | 67.6 | 31.8 | 23.9 | 58.9 |
| BM25 + RM3 | 65.3 | 34.4 | 20.6 | **64.2** |
| Contriever | 64.9 | 31.7 | 24.5 | 27.3 |
| Contriever + VPRF (mean of query and top-5, no judge) | 50.6 | 28.4 | 21.3 | 27.4 |
| Hybrid RRF (BM25 + Contriever) | **70.1** | **34.5** | **29.3** | 58.1 |
| Published | BM25 67.9, Contriever 64.9 (HyDE paper) | BM25 ≈ 32.5 (BEIR), Contriever 31.7 | BM25 23.6, Contriever 24.5 | BM25 59.5, Contriever 27.3 |

Unfiltered vector PRF hurts or does nothing on every dataset, which is why a relevance judge is needed.
On TREC-COVID, Contriever is so weak that the hybrid ranking is slightly below BM25; Judged@10 for
Contriever there is only 34%, so its score is partly an evaluation hole. On SciFact
the qrels list only relevant documents, so Bpref and Judged@10 carry no information there; use
them on TREC-COVID, which also has explicit non-relevant judgments.

### Add-on L1: feedback with the human qrels as a perfect judge

Hybrid initial ranking, k = 20 judged documents. "Stuck" = queries with nothing relevant in the
hybrid top-20 (SciFact 30 of 300, NFCorpus 76 of 323, FiQA 210 of 648, TREC-COVID none); the hybrid ranking
scores 0 on them by construction.

| Feedback (perfect judge) | SciFact nDCG@10 | SciFact, stuck queries | NFCorpus nDCG@10 | NFCorpus, stuck queries | Judged / query (SciFact, NFCorpus) |
|---|---|---|---|---|---|
| none (hybrid) | 70.1 | 0 | 34.5 | 0 | 0, 0 |
| ReDE-RF update (positives, plain mean) | 90.3 | 7.1 | 50.1 | 0.5 | 20, 20 |
| Rocchio, γ = 0 | 90.2 | 7.1 | 48.7 | 0.5 | 20, 20 |
| Rocchio, γ = 0.5, orthogonal negatives | 90.3 | 7.1 | 51.9 | 0.5 | 20, 20 |
| + escape mode (3 rounds), γ = 0 | 93.1 | 36.7 | 51.2 | 10.9 | 23.5, 28.6 |
| + escape mode, γ = 0.25 orthogonal (SciFact) / 0.5 orthogonal (NFCorpus) | 93.5 | 40.0 | 54.2 | 10.1 | 23.5, 28.7 |

What this says, before any API calls are made:

1. **A good judge has large headroom:** +20 nDCG@10 on SciFact and +16–20 on NFCorpus over the hybrid ranking.
2. **The negative term is dataset-dependent.** It adds about +0.2 on SciFact (about 1 relevant document per
   query) but about +3 on NFCorpus (many relevant documents per query). Expect a larger effect on
   TREC-COVID, which has hundreds of relevant documents per query. Orthogonal and plain negatives
   do about equally well, so treat "orthogonal" as an ablation, not the headline.
3. **Escape mode rescues stuck queries:** on those queries, 7 → 37–40 (SciFact) and 0.5 → 10–11 (NFCorpus),
   at 18–43% more judgments. On SciFact, escape with k = 10 (12.1 judged per query, 90.7) beats a single
   round with k = 20 (20 judged, 90.2). On NFCorpus it does not.
4. **The normalized, query-anchored Rocchio update is much more robust to judge errors than ReDE-RF's plain mean.**
   Single round, k = 20, every judgment flipped with probability 1 − accuracy:

| Judge accuracy | SciFact: ReDE-RF / Rocchio γ=0 / γ=0.5 | NFCorpus: ReDE-RF / Rocchio γ=0 / γ=0.5 |
|---|---|---|
| 100% | 90.3 / 90.2 / 90.3 | 50.1 / 48.7 / 51.7 |
| 90% | 71.4 / 78.9 / 78.3 | 42.0 / 43.3 / 46.3 |
| 80% | 55.5 / 71.5 / 70.9 | 35.3 / 38.1 / 40.3 |
| 70% | 44.9 / 64.7 / 63.4 | 29.5 / 34.2 / 35.3 |

   To beat the hybrid ranking (70.1 / 34.5), Rocchio needs a judge that is roughly 75–80% accurate on SciFact
   and about 70% on NFCorpus; ReDE-RF's mean needs about 90% and 80%. Measuring the real judge's accuracy
   against the qrels (week 3) places it on this curve. This noise model flips labels symmetrically; real
   LLM judges err mostly on topical near-misses, so also check the measured confusion matrix.
   (In the table above, the escape and γ > 0 rows report the best γ on the test queries: headroom, not tuned results.)

**FiQA and TREC-COVID** (same setup, k = 20, perfect judge, nDCG@10):

| Feedback (perfect judge) | FiQA | FiQA, stuck queries | TREC-COVID |
|---|---|---|---|
| none (hybrid) | 29.3 | 0 | 58.1 |
| ReDE-RF update | 53.3 | 2.2 | 72.7 |
| Rocchio, γ = 0 | 53.0 | 2.2 | 68.1 |
| Rocchio, γ = 0.5, plain / orthogonal | 53.9 / 53.9 | 2.2 | **75.1** / 74.8 |
| + escape mode (3 rounds), γ = 0 / best γ | 57.8 / 58.1 | 16.7 / 17.3 | (no stuck queries) |

FiQA's escape mode judges 31.9 documents per query (+60%), because a third of its queries are stuck.

**The negative-feedback hypothesis holds.** With a perfect judge, the negative term (γ = 0.5 vs 0, single
round) adds +0.1 (SciFact), +0.8 (FiQA), +3.0 (NFCorpus) and +7.0 (TREC-COVID). That is the same order as
the number of relevant documents per query: about 1, 2.6, 38 and hundreds.

**A counter-finding on robustness.** Single round, k = 20, labels flipped with probability 1 − accuracy
(ReDE-RF / Rocchio γ=0 / γ=0.5):

| Judge accuracy | FiQA | TREC-COVID |
|---|---|---|
| 100% | 53.3 / 53.0 / 53.9 | 72.7 / 68.1 / 75.1 |
| 90% | 38.2 / 40.6 / 41.9 | 70.2 / 63.1 / 69.2 |
| 80% | 29.1 / 33.9 / 34.9 | 65.5 / 57.9 / 59.7 |
| 70% | 22.9 / 28.6 / 29.0 | 60.6 / 54.0 / 53.5 |

The query-anchored update is more robust on FiQA, as on SciFact and NFCorpus. On TREC-COVID it is the
other way round: there the query embedding itself is weak (Contriever 27.3), and the top-20 holds many
relevant documents, so anchoring to the query costs more than a few wrong labels do. The anchor weight
should depend on how good the query vector is; that is a natural ablation for the real-judge runs.

Full tables: `results/<dataset>.test.oracle_rocchio.csv`.

### Add-ons L3 and L4: imagined near-miss negatives and grounded regeneration

`scripts/run_llm_addons.py` adds two more LLM roles to the default Grounded HyDE run. That run uses Nemotron-3.5
Lightning, batched judging at threshold 0.2 on the hybrid top-20, and Rocchio with α = 1, β = 0.75, γ = 0.15
orthogonal and the HyDE documents as δ = 0.5. The judgments are replayed from the cache, so every row below
uses the same judged documents. The script makes no new judging requests.

- **L3, imagined near-miss negatives** (`expansion/near_miss.py`, `prompts.near_miss_messages`).
  - One request per query returns 4 passages on the query's topic that do not answer it.
  - Their embeddings are the γ term, used in one of three ways (`FeedbackParams.neg_source`):
    - with no judge at all, by pushing the HyDE vector away from them (2 requests per query in total);
    - in the feedback loop, in place of the judged non-relevant corpus documents;
    - next to the corpus documents, with half the weight per source.
- **L4, grounded regeneration** (`expansion/regenerate.py`, `prompts.regenerate_messages`).
  - The LLM gets the judged-relevant documents (up to 5 in rank order, 150 words each) and its own first
    hypothetical document as a draft. It returns 8 rewrites in one request.
  - Queries with no judged-relevant document keep their HyDE documents, and no request is made for them.
  - **Text-space grounding:** the mean embedding of the rewrites replaces the HyDE vector, with no Rocchio.
  - **Text plus embedding space:** Rocchio, with the rewrites as the δ documents.

**The scaffold's L4 prompt made the model copy.** With the wording of `prompts.REGENERATE`, 50 of 80 rewrites in
a 10-query SciFact pilot repeated an evidence passage word for word. The final prompt says that the judge makes
mistakes and asks for the model's own words. Now 10.5% (SciFact) and 1.3% (TREC-COVID) of rewrites still start
with 12 words copied from a passage. The prompt was chosen on this copy rate alone, not on nDCG.

nDCG@10 × 100 on the test sets: SciFact 300 queries, TREC-COVID 50, pooled 350. "Requests / query" counts every LLM
request behind a row: HyDE, judge, near-miss and rewrite. ↓ marks a significant loss against the default:
both the paired t-test and the Wilcoxon test, Holm-corrected over all 45 tests in `results/llm_addons.md`.
\* p < 0.05; \*\* p < 0.01. **No row is significantly better than the default.**

| Configuration | Requests / query | SciFact | TREC-COVID | Pooled |
|---|---|---|---|---|
| Hybrid BM25 + Contriever (the judged list) | 0 | 70.1 | 58.1 | 68.4 |
| HyDE | 1 | 69.1 | 56.4 | 67.3 |
| **Grounded HyDE default** (corpus negatives, γ = 0.15 orthogonal) | 2 | 73.8 | 66.1 | 72.7 |
| Grounded HyDE, γ = 0 (no negatives) | 2 | 73.5 | 64.7 | 72.2 |
| Grounded HyDE, corpus negatives, γ = 0.5 plain | 2 | 74.0 | 68.5 | 73.2 |
| L3: HyDE pushed from imagined negatives, no judge, γ = 0.15 orth. | 2 | 69.3 ↓** | 55.5 | 67.3 ↓** |
| L3: same, γ = 0.5 plain | 2 | 65.8 ↓** | 50.1 ↓** | 63.5 ↓** |
| L3: Grounded HyDE, imagined instead of corpus negatives, γ = 0.15 orth. / 0.5 plain | 3 | 72.8 / 72.0 | 63.9 / 58.4 ↓** | 71.5 ↓* / 70.1 ↓** |
| L3: Grounded HyDE, corpus + imagined negatives, γ = 0.15 orth. / 0.5 plain | 3 | 73.3 / 73.4 | 65.3 / 63.1 | 72.1 / 71.9 |
| L4: text space only (HyDE vector from the rewrites) | 3 | 74.6 | 63.0 | 72.9 |
| L4: text + embedding space, γ = 0 | 3 | 74.3 | 65.5 | 73.1 |
| L4: text + embedding space, γ = 0.15 orthogonal | 3 | 74.5 | 66.4 | 73.4 |
| L4: text + embedding space, γ = 0.5 plain | 3 | 74.4 | **68.9** | **73.6** |
| L3 + L4: rewrites as δ, corpus + imagined negatives, γ = 0.15 orth. | 4 | 74.3 | 65.6 | 73.1 |

The L4 rows on SciFact cost 2.99 requests per query, because 2 of the 300 queries have no judged-relevant document.

**The cost of each LLM stage** (per query):

| Stage | Requests | Prompt tokens | Completion tokens | Run time on the throttled API |
|---|---|---|---|---|
| Judge the hybrid top-20 (replayed) | 1 | 2,210–3,060 | 40 | none: no new requests |
| L3: 4 near-miss passages | 1 | about 100 | 520–540 | SciFact 101 min for 286 new requests; TREC-COVID 15 min for 50 |
| L4: 8 rewrites | 1 | 950–1,220 | 1,370–1,480 | SciFact 89 min for 288 new requests; TREC-COVID 16 min for 50 |

During these runs the API was heavily throttled: several clients shared one key, and it answered HTTP 429 at
once, with no Retry-After header. At `--rpm 5 --workers 2` it made about 3 requests a minute, so the SciFact run
took 3.4 hours.

What this says:

1. **Negatives must come from the collection.**
   - **In the feedback loop.** Imagined near-misses never beat the judged corpus negatives. At the same γ, using
     them instead costs 1.0–1.9 on SciFact and 2.2–10.0 on TREC-COVID, and both pooled losses against the
     default are significant. Mixing both sources scores in between.
   - **Without a judge.** Pushing HyDE away from them gives nothing at γ = 0.15 (+0.2 on SciFact, −0.9 on
     TREC-COVID). At γ = 0.5 it hurts: −3.7 against HyDE, pooled, p < 0.05. So L3 cannot replace negative
     feedback without a judge.
   - **Why, on TREC-COVID.** The imagined passages sit closer to the relevant documents (cosine 0.67) than to
     the query (0.46). The model's "related but different question" still states what the relevant documents
     state, so pushing away from it pushes away from relevance.
   - **On SciFact,** they sit nearer the query (0.62) than the relevant documents (0.55) and still lose.
   - **The corpus negatives help even when they are mislabelled:** on TREC-COVID, 29% of them are relevant by
     the qrels (0.7% on SciFact).
2. **Grounding in text space alone recovers most of the gain.**
   - Rewriting the hypothetical documents from the judged evidence and averaging their embeddings, with no
     Rocchio step, beats HyDE by +5.5 on SciFact (p < 0.01) and +6.6 on TREC-COVID (n.s., 50 queries).
     Pooled, it is +5.7 (p < 0.01).
   - **On SciFact** it matches the default Grounded HyDE (74.6 vs 73.8). The rewrites move the HyDE vector
     toward the relevant documents (cosine 0.61 → 0.70).
   - **On TREC-COVID** they do not (0.77 → 0.75), and text space alone stays 3.1 below the default. There the
     embedding-space update, which also uses the judged documents' own vectors, is what adds the gain.
3. **Grounding in both spaces gives the best rows, but not a significant gain.**
   - **Text + embedding space with γ = 0.5 plain** is the best overall: 73.6 pooled, +0.85 over the default
     (n.s.), for one more request per query. On TREC-COVID it reaches 68.9.
   - **The same γ without the rewrites** already scores 73.2. So the L4 rewrites themselves add about +0.4.
   - **Adding the imagined negatives on top** (L3 + L4) does not help.

**Limitations.**
- Only SciFact and TREC-COVID were run: NFCorpus and FiQA were left out because of the rate limit.
- Each configuration uses one generation seed.
- The γ values were not tuned. They are the default and the γ that worked best with the perfect judge (L1).
- L4 without the draft (`--drafts none`) was not run.

Full tables are in `results/llm_addons.md`: pooled results, all 45 tests, requests per stage and diagnostics.
The per-dataset files `results/<dataset>.test.addons.nemotron-3.5-lightning-30b-a3b.{md,json}` add R@100 and
per-query nDCG@10.

### Add-on L5: when is the LLM worth calling? (cost-aware router)

Grounded HyDE beats the hybrid ranking on SciFact, TREC-COVID and NFCorpus but only ties it on FiQA, and it
costs two LLM requests per query. `scripts/run_router.py` asks, query by query, whether those requests are
worth making. It chooses between three routes: **hybrid** (no LLM), **HyDE** (1 generation request) and
**Grounded HyDE** (generation plus 1 batched judging request; the default γ = 0.15 orthogonal + HyDE run).
Each query's label comes from the per-query nDCG@10 of the existing run files: the cheapest route within
ε = 0.01 of the best. The router is a two-stage cascade:

- **Stage A, before any generation.** It predicts P(Grounded HyDE beats hybrid by more than ε) and sends the
  top-ranked share of queries to the LLM. Its features are:
  - free query-performance predictors: query length; IDF max, mean, min and std; SCQ; ICTF;
    BM25–Contriever top-10/100 overlap; and the score spread and NQC of both runs;
  - the query's TF-IDF vector;
  - a one-token **familiarity probe** (`prompts.FAMILIARITY`): the LLM rates its knowledge of the topic
    from 0 to 3, and the feature is the expected rating from the digit log-probabilities.
- **Stage B, after HyDE generation.** It predicts P(judging adds more than ε over HyDE alone) and skips the
  judging request below 0.5. It uses the stage-A features plus the spread of the 8 hypothetical-document
  embeddings and their top-10 overlap with the hybrid ranking.
- **The judge's relevant rate** on the hybrid top-20 (APIBatchJudge replayed from the cache, cache hits only)
  appears only in the ablation, because it is known only after paying for judging.

Classifiers: Naive Bayes (Gaussian NB on the numeric features and multinomial NB on TF-IDF, combined into
one model), logistic regression, and gradient boosting. Validation is **leave-one-dataset-out**, with the
numeric features z-scored within each dataset (label-free). HyDE and judge signals are read from the cache,
so the router made no new HyDE or judging calls. The probe adds 1 short request per query (about 62 tokens).

**Pooled budget curve** (nDCG@10 × 100, all 1,321 queries). Each dataset sends the same share of its own
queries, so scores from different leave-one-dataset-out models are never compared with each other.
"Headroom captured" is (area − random) / (oracle − random) under the nDCG@10-vs-budget curve, and the
p-value is a one-sided permutation test against 2,000 random orderings.

| Router | 25% of queries to the LLM | 50% | 75% | Headroom captured | p vs random |
|---|---|---|---|---|---|
| Random router at equal budget (5–95% band) | 41.3 (40.9–41.6) | 41.6 (41.2–42.0) | 42.0 (41.6–42.3) | 0 | |
| Stage A → Grounded HyDE, logistic regression | 41.4 | 41.4 | 41.8 | −0.02 | 0.70 |
| Stage A → Grounded HyDE, gradient boosting | 41.5 | 42.0 | 41.8 | 0.03 | 0.21 |
| Stage A → Grounded HyDE, Naive Bayes | 40.8 | 41.1 | 41.5 | −0.09 | 0.99 |
| Cascade A + B (stage B may skip judging), logistic regression | 41.0 | 40.6 | 40.3 | −0.15 | 1.00 |
| Oracle router (true per-query gains) | 46.3 | 46.5 | 46.5 | 1 | |

Fixed points: hybrid only 40.9 (0 LLM tokens); always HyDE 37.1; always Grounded HyDE 42.3 (4,760 tokens and
2.2 requests per query). The 3-route oracle reaches **50.0 while calling the LLM for only 36% of queries**.

![L5 router budget curves](results/router.png)

- **Accuracy / F1** (leave-one-dataset-out, threshold 0.5, pooled):
  - stage A has AUC 0.46–0.52, accuracy 0.42–0.57 (the majority class alone gives 0.72) and F1 0.32–0.37;
  - stage B has AUC 0.49–0.52;
  - the final 3-route decision has macro-F1 0.28–0.36.
- **At its default threshold,** the logistic cascade calls the LLM for 35% of queries and scores 40.9. That
  ties the hybrid ranking (p = 0.96) while spending 1,399 tokens per query, and is 1.4 below always
  Grounded HyDE (p < 0.001).
- **Feature-set ablation** (logistic regression, mean over the four datasets; full table in `results/router.md`):

| Features | Available after | AUC | Headroom captured |
|---|---|---|---|
| QPP, pre-retrieval | nothing (free) | 0.56 | 0.08 |
| QPP, post-retrieval | BM25 + Contriever (free) | 0.49 | −0.05 |
| Query TF-IDF | nothing (free) | 0.50 | −0.08 |
| Familiarity probe | 1 short LLM request | 0.52 | −0.04 |
| HyDE embedding spread | HyDE generation | 0.54 | 0.03 |
| Judge relevant rate | judging | 0.49 | −0.09 |
| Stage A (all pre-generation features) | 1 short LLM request | 0.56 | 0.02 |
| All features | judging | 0.55 | 0.07 |
| Stage A, in-domain (5-fold CV within each dataset) | 1 short LLM request | 0.59 | 0.08 |
| Stage A, cost-sensitive (each query weighted by the nDCG@10 at stake) | 1 short LLM request | 0.53 | 0.06 |

**What the router shows:**

1. **The headroom is large, but these signals cannot find it.** An oracle could gain 9 points over the hybrid
   ranking with a third of the LLM calls. Yet no classifier and no feature set beats a random router at equal
   budget on any dataset (smallest p = 0.16). Only 2 of 105 points at the 25/50/75% budgets sit just above
   the random 5–95% band, by less than 0.2 points. The best case, gradient boosting on TREC-COVID, captures
   16% of the headroom at p = 0.17.
2. **Why:** on the three large datasets, no single feature correlates with the per-query gain beyond
   |ρ| ≈ 0.15, and most features change sign from one dataset to another (last table in `results/router.md`).
   Training on three datasets therefore teaches the wrong direction for the fourth. Even in-domain, AUC is
   only 0.59.
   - The only signal with the same sign on all four datasets is the judge's relevant rate (ρ from −0.01 to
     −0.16; −0.02 to −0.29 for its top-5 rate): when the judge already finds many relevant documents, there is
     less to gain. But it is known only after paying for judging.
   - This fits the literature. Per-query prediction of expansion gain is notoriously weak (Amati et al.,
     ECIR 2004; Cronen-Townsend et al., CIKM 2004), and whether LLM expansion helps depends mostly on the
     retriever and dataset (Weller et al., EACL 2024).
3. **The familiarity probe is flat.** Nemotron-3.5 Lightning answers "2" for almost every query: on each of
   the four datasets the mean expected rating is 1.97–2.17 and the std 0.11–0.17. Its correlation with the
   gain is weak and changes sign (−0.08 on TREC-COVID, +0.08 on FiQA), so it adds nothing; stage A without
   it does the same (−0.02 headroom captured with or without it).
4. **Skipping the judge is the wrong saving.** Stage B sends about 40% of the LLM queries to HyDE alone,
   which is far worse than the hybrid ranking on NFCorpus (25.6 vs 34.5) and FiQA (26.5 vs 29.3). So the
   cascade falls below the random router once more than about 10–15% of queries go to the LLM, and with
   every query sent it ends at 39.8: 2.6 below always Grounded HyDE and under the hybrid ranking. When the
   LLM is called, it should also judge.
5. **The useful decision is per collection, not per query.** Grounded HyDE wins clearly on TREC-COVID and
   ties on FiQA, and HyDE alone should never be served on NFCorpus or FiQA. With four datasets that can be
   stated but not learned.

**Probe coverage:** the familiarity probe covers all 1,321 queries. The FiQA queries and the last 19 NFCorpus
queries were probed after the L3/L4 runs had finished with the shared free-tier quota: 667 requests at
about 3.5 per minute, with 44 rate-limit retries. An earlier version of these results imputed them with the
training median. Filling them in moved pooled headroom captured by at most 0.02, and no conclusion changed.

Outputs:
- `results/router.md`: every table, per dataset and pooled, for all three classifiers, plus ε sensitivity,
  per-feature correlations and significance;
- `results/router.png`;
- `results/router.json`;
- `results/router.curves.csv`: curves at every 1% of budget;
- `results/router.queries.csv`: per query, every feature, the nDCG@10 of each route, and LLM tokens and
  requests;
- hypothetical-document embeddings, cached in `cache/router/`.

## Layout

```
configs/default.yaml        shared settings (encoder, Rocchio defaults, LLM provider presets)
.env.example                API key template (copy to .env, which is git-ignored)
src/grounded_hyde/
  data.py                   BEIR via ir_datasets
  pipeline.py               dataset + encoder + index + query vectors
  prompts.py                HyDE prompts (official, verbatim) + judge / near-miss / rewrite / router prompts
  llm.py                    API client (key, cache, retries, rate limit, cost); APIJudge; HFJudge (CPU tests)
  evaluate.py               ir_measures, paired tests, Holm, residual collection, judge agreement, run I/O
  retrieval/bm25.py         BM25, RM3
  retrieval/dense.py        Contriever encoder, exact inner-product index
  retrieval/hybrid.py       reciprocal rank fusion
  feedback/rocchio.py       Rocchio (normalized, orthogonal negatives), HyDE/ReDE-RF mean
  feedback/judges.py        oracle judge (qrels + noise), text judge adapter, memoizing wrapper
  feedback/loop.py          judge -> (escape) -> update -> search
  expansion/hyde.py         HyDE
  expansion/near_miss.py    L3: near-miss passages; judge-free push away from them
  expansion/regenerate.py   L4: evidence selection and grounded rewrites
  selective/features.py     L5 router features: QPP, first-stage agreement, familiarity probe, HyDE spread, judge replay
  selective/classifier.py   L5 classifiers (Naive Bayes, logistic regression, gradient boosting), LODO and in-domain CV
  selective/routing.py      L5 route labels, budget curves, random and oracle routers, permutation test
scripts/                    run_baselines.py, oracle_rocchio.py, run_hyde.py, run_grounded.py, run_experiments.py,
                            validate_batch_judge.py, significance.py, smoke_llm.py, run_router.py,
                            run_llm_addons.py
app/demo.py                 Gradio demo: every pipeline step and LLM role for one SciFact query
docs/                       project proposal (original and revised); demo screenshot
tests/                      unit tests
```

## Notes on the original HyDE code

The current `src/hyde/generator.py` upstream does not run: it is half-migrated to the chat API
(a missing comma after `messages=[...]` is a syntax error), `parse_response` still reads the
legacy `choices[].text` and `logprobs.token_logprobs`, the client is created before `base_url` is
set, and `logprobs=1` is not valid for chat completions. The repository has no licence file;
we reuse only its short prompt templates, with attribution, in `prompts.py`.
