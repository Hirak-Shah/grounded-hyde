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
| HyDE reproduction (`expansion/hyde.py`, `scripts/run_hyde.py`) | done | SciFact with Nemotron-3.5 Lightning: 69.1 nDCG@10 (paper: 69.1); other datasets in progress |
| ReDE-RF / Grounded HyDE with an LLM judge, pointwise or batched (`scripts/run_grounded.py`, driven by `scripts/run_experiments.py`) | done | batched judging validated against pointwise on 36 SciFact queries (`scripts/validate_batch_judge.py`); full runs in progress |
| L3–L5, router, LTR, demo | to do | |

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

### LLM runs (in progress)

`scripts/run_experiments.py` is running on the NVIDIA API; this section fills in as runs finish.
Generator and judge: Nemotron-3.5 Lightning, with batched judging at threshold 0.2. Each judge pass
covers the hybrid top-20, and "+HyDE" adds the hypothetical documents as the δ term (δ = 0.5).
Metric: nDCG@10 × 100 on the full test sets.

| Method | SciFact (300 q) | TREC-COVID (50 q) | NFCorpus (323 q) |
|---|---|---|---|
| Contriever | 64.9 | 27.3 | 31.7 |
| Hybrid (BM25 + Contriever, the judged list) | 70.1 | 58.1 | 34.5 |
| HyDE (8 samples, seed 0) | 69.1 (paper: 69.1) | 56.4 (paper: 59.3; ReDE-RF's reproduction: 56.9) | 25.6 (ReDE-RF's reproduction: 27.7) |
| HyDE with Nemotron-3 Ultra 550B | 67.8 | | |
| ReDE-RF update (positives, plain mean; our reimplementation) | 66.9 | 63.0 | 32.8 |
| Rocchio γ = 0 | 71.2 | 56.5 | 34.8 |
| Rocchio γ = 0 + HyDE | 73.5 | 64.7 | 36.0 |
| **Grounded HyDE, default** (γ = 0.15 orthogonal + HyDE) | **73.8** | **66.2** | **36.1** |
| Grounded HyDE, γ = 0.5 plain + HyDE | 74.0 | **68.5** | 36.3 |
| Escape mode (3 rounds), γ = 0.15 orthogonal + HyDE | 73.5 | 66.2 | 36.1 |
| Soft (probability-weighted), γ = 0.15 orthogonal + HyDE | 73.5 | 66.9 | 35.8 |

The γ = 0.5 row is the best of the sweep on the test queries; the default row was fixed in advance.
Significance tests come with the final tables.

What the real judge shows so far:

- **NFCorpus:** HyDE alone hurts badly (25.6 vs 34.5 for the hybrid ranking), as in ReDE-RF's reproduction.
  Yet adding the same hypothetical documents to judged feedback still helps (+1.2), because the real
  judged documents anchor them. The default is +1.6 over the hybrid ranking, +10.5 over HyDE and +3.3 over ReDE-RF.
- **Ultra 550B does not beat Lightning 30B at writing HyDE documents** (67.8 vs 69.1 on SciFact). See the
  model-size comparison below.
- **Grounded HyDE beats every baseline on SciFact and TREC-COVID.** On TREC-COVID it is +8.0 over the hybrid ranking,
  +9.7 over HyDE and +3.2 over ReDE-RF with the default setting (+10.4, +12.1 and +5.5 at γ = 0.5).
  That is where HyDE fails in the paper and where the LLM knows least.
- **Negatives help where the oracle said they would.** On TREC-COVID, γ = 0 → 0.5 adds +3.8 with HyDE
  and +3.6 without. On SciFact it is +0.5, the same pattern as in the oracle study.
- **ReDE-RF's plain mean is below the hybrid ranking on SciFact.** The judge is lenient there (precision
  0.24, recall 0.88 against the qrels), and the plain mean is fragile to false positives, exactly as the
  noise study predicted. The query-anchored update stays above the hybrid ranking.
- **HyDE documents and judged feedback add up:** +2 to +3 on SciFact and +8 on TREC-COVID over feedback alone.
- **Escape mode does little with this judge.** It calls something relevant in the top-20 for 298 of 300
  SciFact queries, including the 30 stuck ones (there it has precision 0), so escape rarely triggers.
- **Agreement with the qrels:** κ 0.33 on SciFact (precision 0.24, recall 0.88), 0.42 on TREC-COVID
  (precision 0.72, recall 0.79), and 0.29 on NFCorpus (precision 0.35, recall 0.70).
- **Cost:** one request per query (about 3K prompt tokens on SciFact, 2.2K on TREC-COVID), about 1.6 s each.

**Model size, TREC-COVID** (nDCG@10). Each column uses that model as both generator and judge.
Lightning is judged in batches (threshold 0.2), Ultra pointwise (threshold 0.5), so judging mode is confounded
with model size here.

| Method | Nemotron-3.5 Lightning (30B, 3B active) | Nemotron-3 Ultra (550B, 55B active) |
|---|---|---|
| HyDE alone | 56.4 | 49.6 |
| ReDE-RF update | 63.0 | 67.9 |
| Rocchio γ = 0 + HyDE | 64.7 | 69.2 |
| **Grounded HyDE, default** (γ = 0.15 orthogonal + HyDE) | 66.2 | **70.7** |
| Grounded HyDE, γ = 0.5 plain + HyDE | 68.5 | **73.8** |
| Judge vs qrels: precision / recall / κ | 0.72 / 0.79 / 0.42 | 0.84 / 0.84 / **0.65** |

- **The bigger model is a much better judge** (κ 0.65 vs 0.42), and every feedback method gains 4–5 points.
  Yet it is a *worse* HyDE writer (49.6 vs 56.4).
- **For Grounded HyDE, the judge matters more than the generator:** the LLM's value lies in reading real
  documents, not in imagining them. That is the project's core claim.
- **With Ultra, negatives help even more:** γ = 0 → 0.5 adds +4.6 (with HyDE) and +5.1 (without).
- **Ultra's judging cost:** 1,000 pointwise requests at about 5/minute, 3.5 hours. With batched judging it
  would have been 50 requests.

| Run | Model | Requests | Notes |
|---|---|---|---|
| HyDE, SciFact, seed 0 | Nemotron-3.5 Lightning | 300 (8 samples each) | 1,434 output tokens/query, 0 rate-limit hits, 10 min |
| Judging, SciFact | Nemotron-3.5 Lightning | 305 (batched) | 80 min at the throttled rate |
| HyDE + judging, TREC-COVID | Nemotron-3.5 Lightning | 50 + 50 | 12 + 12 min |
| HyDE + judging, NFCorpus | Nemotron-3.5 Lightning | 323 + 327 | 92 min (throttled) + 26 min |
| HyDE, SciFact | Nemotron-3 Ultra | 300 | 56 min, 1,669 output tokens/query |
| HyDE + pointwise judging, TREC-COVID | Nemotron-3 Ultra | 50 + 1,000 | 4 min + 3.5 h |
| HyDE, FiQA | Nemotron-3.5 Lightning | 648 | 48 min; 26.6 nDCG@10 (paper: 27.3, Contriever: 24.5) |
| FiQA judging; HyDE seeds 1-2 | | | running |

Full tables: `results/<dataset>.test.grounded.nvidia.nemotron-3.5-lightning-30b-a3b.batch.{md,csv,judge.json}`.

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
scripts/                    run_baselines.py, oracle_rocchio.py, run_hyde.py, run_grounded.py, run_experiments.py,
                            validate_batch_judge.py, smoke_llm.py
docs/                       project proposal (original and revised)
tests/                      unit tests
```

## Notes on the original HyDE code

The current `src/hyde/generator.py` upstream does not run: it is half-migrated to the chat API
(a missing comma after `messages=[...]` is a syntax error), `parse_response` still reads the
legacy `choices[].text` and `logprobs.token_logprobs`, the client is created before `base_url` is
set, and `logprobs=1` is not valid for chat completions. The repository has no licence file;
we reuse only its short prompt templates, with attribution, in `prompts.py`.
