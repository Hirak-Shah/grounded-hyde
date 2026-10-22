# Grounded HyDE: Improving Zero-Shot Dense Retrieval with LLM-Judged Relevance Feedback

> **Course:** Information Retrieval — Course Project
> **Project type:** Combination (research paper + existing open-source system + original extension)
> **Base paper venue:** ACL 2023 (Annual Meeting of the Association for Computational Linguistics)
> **Base code:** <https://github.com/texttron/hyde>
> **Proposed repository name:** `grounded-hyde`

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Background and Motivation](#2-background-and-motivation)
3. [Base Project](#3-base-project)
4. [Related Work We Build On or Compare Against](#4-related-work-we-build-on-or-compare-against)
5. [Proposed Contributions (What We Add)](#5-proposed-contributions-what-we-add)
6. [System Architecture](#6-system-architecture)
7. [Mapping to Course Outcomes and Lectures](#7-mapping-to-course-outcomes-and-lectures)
8. [Experimental Setup](#8-experimental-setup)
9. [Proposed Repository Structure](#9-proposed-repository-structure)
10. [Work Plan and Timeline](#10-work-plan-and-timeline)
11. [Risks and Mitigations](#11-risks-and-mitigations)
12. [Expected Deliverables](#12-expected-deliverables)
13. [Links and Resources](#13-links-and-resources)
14. [References](#14-references)

---

## 1. Project Summary

**One-line statement.** HyDE retrieves documents using LLM-generated *hypothetical* answers, but it fails when the LLM lacks domain knowledge; we **ground** it in the actual corpus by having an LLM judge retrieved documents and applying **Rocchio-style relevance feedback with both relevant and non-relevant evidence**, and we **learn when expansion is worth applying at all**.

**What the project does.**

The project takes HyDE (Hypothetical Document Embeddings), a well-known zero-shot dense retrieval method published at ACL 2023, and improves it in four ways:

1. **Modernization and reproduction.** The original code depends on a retired OpenAI completion model and an outdated API. We rewrite the LLM layer for current chat APIs and open-source LLMs, extend the experiments from TREC DL19 to several BEIR datasets, and reproduce all baselines under identical conditions.
2. **LLM-Judged Rocchio Feedback (core contribution).** Instead of relying only on text the LLM *imagines*, the LLM *judges* real retrieved documents as relevant or non-relevant. The query vector is then updated with the classic Rocchio formula, moving *toward* relevant documents and *away from* non-relevant ones. Prior work (ReDE-RF) uses only the relevant documents; adding the negative term is our extension.
3. **Selective Query Expansion.** A lightweight text classifier predicts, per query, whether LLM expansion/feedback will help. Queries predicted not to benefit skip the expensive LLM path, saving cost and avoiding harmful expansions.
4. **Clustering, hybrid retrieval and learning-to-rank.** We cluster the sampled hypothetical documents to filter out hallucinated outliers and detect ambiguous queries, fuse sparse (BM25) and dense signals, and train a LambdaMART ranker over all signals.

The final system is packaged as a small interactive search demo that shows each step: the hypothetical documents, the LLM's relevance judgments, and the final ranking compared to BM25.

---

## 2. Background and Motivation

### 2.1 The zero-shot dense retrieval problem

Dense retrievers encode queries and documents into vectors and rank documents by inner product (or cosine) similarity. Training a good dense retriever normally requires large amounts of labelled query–document relevance data (for example, MS MARCO). In many real settings — a new domain, a new language, a private corpus — such labels do not exist. This is the **zero-shot dense retrieval** problem: build an effective dense retriever *without any relevance labels*.

### 2.2 How HyDE works

HyDE sidesteps the need to learn a query–document relevance function:

1. An instruction-following LLM is prompted to *write a passage that answers the query*. This is a **hypothetical document**: it looks like a relevant document but may contain made-up details.
2. An **unsupervised contrastive encoder** (Contriever) embeds the hypothetical document(s).
3. The resulting vector is used to search the real corpus. Because the encoder captures document–document similarity, it finds real documents that resemble the hypothetical one. The paper argues the encoder's "dense bottleneck" filters out the hallucinated details.

HyDE samples *N* hypothetical documents and averages their embeddings together with the query embedding:

$$
\hat{v}_q = \frac{1}{N+1}\left[\sum_{k=1}^{N} f(\hat{d}_k) + f(q)\right]
$$

where $f$ is the Contriever encoder and $\hat{d}_k$ are the generated documents.

### 2.3 Why HyDE needs improving

| Limitation | Evidence / explanation | How this project addresses it |
|---|---|---|
| **Depends entirely on the LLM's own knowledge** | If the LLM does not know the domain, the hypothetical document points in the wrong direction. On TREC-COVID, HyDE (59.3 nDCG@10) does *not* beat plain BM25 (59.5). | Ground the query in **real corpus documents** judged by the LLM (C1). |
| **Hallucinated or off-topic generations** | The method assumes the encoder filters errors, but a badly off-topic sample still pulls the averaged vector away. | **Cluster** the sampled hypothetical documents and drop outliers (C3). |
| **Assumes queries are unambiguous** | The paper explicitly assumes the distribution of hypothetical-document embeddings is uni-modal and leaves ambiguous queries and diversity to future work. | Detect multi-cluster (ambiguous) queries and retrieve per cluster (C3). |
| **Expensive** | Generating 8 passages per query (up to 512 tokens each in the default code) is slow and costly. | A **selective-expansion classifier** skips the LLM when it will not help (C2); LLM judging needs only one output token per document (C1). |
| **Sensitive to LLM size** | On DL19, nDCG@10 drops from 61.3 with GPT-3 (175B) to 48.9 with FLAN-T5 (11B). | Systematic evaluation with modern open LLMs; corpus grounding should reduce reliance on LLM size (C0, C1). |
| **Code no longer runs as-is** | The code targets OpenAI's legacy Completions API, and the paper used `text-davinci-003`, which OpenAI has since retired. | Rewrite the generator for current APIs and local open models (C0). |
| **Never applies relevance feedback to real documents** | HyDE uses only generated text; classic IR shows that feedback from real documents (Rocchio, RM3) is a strong signal. | Combine HyDE with Rocchio feedback over LLM-judged real documents (C1). |

---

## 3. Base Project

### 3.1 Base research paper

| Field | Details |
|---|---|
| **Title** | *Precise Zero-Shot Dense Retrieval without Relevance Labels* |
| **Authors** | Luyu Gao, Xueguang Ma, Jimmy Lin, Jamie Callan (Carnegie Mellon University and University of Waterloo) |
| **Venue** | ACL 2023 (main conference, long papers) |
| **arXiv** | <https://arxiv.org/abs/2212.10496> |
| **arXiv PDF** | <https://arxiv.org/pdf/2212.10496> |
| **arXiv HTML** | <https://arxiv.org/html/2212.10496v1> |
| **ACL Anthology page** | <https://aclanthology.org/2023.acl-long.99/> |
| **ACL Anthology PDF** | <https://aclanthology.org/2023.acl-long.99.pdf> |
| **Author-hosted PDF** | <https://boston.lti.cs.cmu.edu/luyug/HyDE/HyDE.pdf> |
| **Hugging Face paper page** | <https://huggingface.co/papers/2212.10496> |

**Key facts from the paper.**

- **LLM used:** InstructGPT (`text-davinci-003`), sampled at temperature 0.7. The paper also tests a Cohere model (52B) and FLAN-T5-XXL (11B).
- **Encoder:** unsupervised Contriever for English; multilingual mContriever for non-English tasks.
- **Toolkit:** all retrieval experiments were run with Pyserini.
- **Datasets:** TREC DL19 and DL20 (web search, MS MARCO passages); six low-resource BEIR datasets (SciFact, ArguAna, TREC-COVID, FiQA, DBPedia, TREC-NEWS); four Mr. TyDi languages (Swahili, Korean, Japanese, Bengali).
- **Prompts:** a different instruction per dataset (for example, a scientific passage for SciFact, a counter-argument for ArguAna, a financial article passage for FiQA). The exact wording is in **Appendix A.1** of the paper and should be reused verbatim for faithful reproduction.

### 3.2 Base code repository

| Field | Details |
|---|---|
| **Repository** | <https://github.com/texttron/hyde> |
| **Size / activity** | Small research repository: 7 commits, roughly 580 stars and 41 forks at the time of writing |
| **Language** | Mostly Jupyter notebooks, with a small Python package |
| **Generator module** | <https://github.com/texttron/hyde/blob/main/src/hyde/generator.py> |
| **DL19 experiment notebook** | <https://github.com/texttron/hyde/blob/main/hyde-dl19.ipynb> |
| **Demo notebook** | <https://github.com/texttron/hyde/blob/main/hyde-demo.ipynb> |
| **Prebuilt Contriever MS MARCO index** | <https://www.dropbox.com/s/dytqaqngaupp884/contriever_msmarco_index.tar.gz> (from 2022; may no longer be available) |

**What is in the repository.**

- `src/hyde/` — a small package with three main pieces:
  - `HyDE` — the pipeline class: generate → encode → search.
  - `Promptor` — prompt templates for each task.
  - `OpenAIGenerator` / `CohereGenerator` — LLM backends. The OpenAI generator defaults to 8 samples per query, 512 max tokens, temperature 0.7.
- `hyde-dl19.ipynb` — runs the TREC DL19 experiment end-to-end with Pyserini.
- `hyde-demo.ipynb` — walks through the pipeline on a single example query.
- `setup.py` — package installation.

**How the original code is run.**

1. Install Pyserini (used for dense retrieval and evaluation).
2. Download the prebuilt Contriever FAISS index for MS MARCO.
3. Set an OpenAI API key.
4. Run `hyde-dl19.ipynb` (experiment) or `hyde-demo.ipynb` (walkthrough).

**Known problems with the code today.**

| Problem | Consequence | Fix in this project |
|---|---|---|
| Uses the legacy OpenAI Completions response format (reads `choices[].text` and `logprobs`) | Breaks with the current `openai` Python SDK | Rewrite `generator.py` for the chat API and any OpenAI-compatible server (vLLM, Ollama) |
| Paper's model `text-davinci-003` has been retired | Original results cannot be regenerated with the same LLM | Re-run every baseline with the same modern LLM; report the reproduction gap |
| Only a DL19 notebook is provided | BEIR results cannot be reproduced from the repo | Add a scripted BEIR runner using the paper's Appendix A.1 prompts |
| DL19 needs the full MS MARCO passage index (8.8M passages) | By our estimate the flat Contriever index is ~27 GB (8.8M × 768 floats), too large for free Colab | Use BEIR datasets with Pyserini's small prebuilt indexes; DL19 becomes optional |
| No caching of LLM outputs | Every rerun costs money and time | Cache all generations and judgments to disk, keyed by (model, prompt, query, seed) |

### 3.3 Results reported in the base paper

These are the numbers our reproduction and our method will be compared against. **Important:** because the original LLM is retired, our own reproduced HyDE numbers (with a modern LLM) will be the main reference point. The paper's numbers are reported for context.

**Web search — TREC DL19 / DL20**

| System | DL19 MAP | DL19 nDCG@10 | DL19 R@1k | DL20 MAP | DL20 nDCG@10 | DL20 R@1k |
|---|---|---|---|---|---|---|
| BM25 | 30.1 | 50.6 | 75.0 | 28.6 | 48.0 | 78.6 |
| Contriever | 24.0 | 44.5 | 74.6 | 24.0 | 42.1 | 75.4 |
| **HyDE** | **41.8** | **61.3** | **88.0** | **38.2** | **57.9** | **84.4** |
| Contriever-FT (supervised reference) | 41.7 | 62.1 | 83.6 | 43.6 | 63.2 | 85.8 |

**Low-resource BEIR — nDCG@10**

| System | SciFact | ArguAna | TREC-COVID | FiQA | DBPedia | TREC-NEWS |
|---|---|---|---|---|---|---|
| BM25 | 67.9 | 39.7 | **59.5** | 23.6 | 31.8 | 39.5 |
| Contriever | 64.9 | 37.9 | 27.3 | 24.5 | 29.2 | 34.8 |
| **HyDE** | **69.1** | **46.6** | 59.3 | **27.3** | **36.8** | **44.0** |
| Contriever-FT (supervised reference) | 67.7 | 44.6 | 59.6 | 32.9 | 41.3 | 42.8 |

**Low-resource BEIR — Recall@100**

| System | SciFact | ArguAna | TREC-COVID | FiQA | DBPedia | TREC-NEWS |
|---|---|---|---|---|---|---|
| BM25 | 92.5 | 93.2 | 49.8 | 54.0 | 46.8 | 44.7 |
| Contriever | 92.6 | 90.1 | 17.2 | 56.2 | 45.3 | 42.3 |
| **HyDE** | 96.4 | 97.9 | 41.4 | 62.1 | 47.2 | 50.9 |

**Effect of LLM size — DL19 / DL20 nDCG@10 (Contriever encoder)**

| Generator | DL19 | DL20 |
|---|---|---|
| FLAN-T5 (11B) | 48.9 | 52.9 |
| Cohere (52B) | 53.8 | 53.8 |
| InstructGPT (175B) | 61.3 | 57.9 |

**Two observations that motivate this project:**

1. **TREC-COVID** is the one BEIR dataset where HyDE fails to beat BM25. It is a specialised, fast-moving biomedical domain where the LLM's parametric knowledge is weakest. This is exactly where grounding in real documents should help most, so it is our showcase dataset.
2. **LLM size matters a lot.** Swapping to a smaller open model costs over 12 nDCG points on DL19. A method that leans on real corpus evidence rather than the LLM's memory should be more robust to this.

---

## 4. Related Work We Build On or Compare Against

### 4.1 Directly related methods (baselines and inspiration)

| Method | What it does | Role in this project | Paper | Code |
|---|---|---|---|---|
| **HyDE** (Gao et al., ACL 2023) | LLM writes hypothetical documents; their embeddings are used to search the corpus | **Base project** | <https://arxiv.org/abs/2212.10496> | <https://github.com/texttron/hyde> |
| **ReDE-RF** (Jedidi et al., 2024) | LLM judges initially retrieved *real* documents (one output token each); query vector is updated using only the documents judged relevant; falls back to the query or a hypothetical document if none are relevant | **Closest prior work**; we reimplement it and extend it with negative feedback | <https://arxiv.org/abs/2410.21242> · PDF: <https://arxiv.org/pdf/2410.21242> · HF: <https://huggingface.co/papers/2410.21242> | No public code found at the time of writing. The paper gives its relevance-judging prompt (Figure 2), so it can be reimplemented. |
| **CSQE** — Corpus-Steered Query Expansion (Lei et al., EACL 2024) | Inspired by pseudo-relevance feedback: the LLM identifies relevant documents among the top-retrieved ones and extracts key sentences, which are combined with LLM-generated expansions | Sparse-retrieval baseline that also grounds expansion in the corpus | <https://arxiv.org/abs/2402.18031> · ACL Anthology PDF: <https://aclanthology.org/2024.eacl-short.34.pdf> | <https://github.com/Yibin-Lei/CSQE> |
| **Query2doc** (Wang et al., 2023) | LLM generates a pseudo-document that is appended to the query for BM25 | Sparse LLM-expansion baseline | <https://arxiv.org/abs/2303.07678> | Simple to reimplement |
| **RM3** (relevance model 3) | Classic pseudo-relevance feedback: expansion terms estimated from top-k documents | Classic query-expansion baseline (no LLM) | Abdul-Jaleel et al., UMass at TREC 2004 | Built into Pyserini and PyTerrier |
| **Rocchio** (1971) | Moves the query vector toward relevant and away from non-relevant document vectors | The formula our core contribution applies in embedding space | Classic; see Manning et al., *Introduction to IR*, Ch. 9 | Implemented ourselves |
| **Contriever** (Izacard et al., 2021) | Unsupervised contrastive dense encoder | Encoder used by HyDE and by us | <https://arxiv.org/abs/2112.09118> | <https://github.com/facebookresearch/contriever> · HF: `facebook/contriever` |

### 4.2 Supporting work

| Work | Why it matters here | Links |
|---|---|---|
| **BEIR benchmark** (Thakur et al., 2021) | Source of our zero-shot evaluation datasets | Paper: <https://arxiv.org/abs/2104.08663> · Code: <https://github.com/beir-cellar/beir> |
| **UMBRELA** (Upadhyay et al., 2024) | Open-source LLM relevance assessor (graded 0–3 labels). ReDE-RF's feedback prompt is adapted from the same line of work. Useful for our LLM-judge prompt design and graded-feedback variant | Paper: <https://arxiv.org/abs/2406.06519> · Code: <https://github.com/castorini/umbrela> |
| **Does UMBRELA Work on Other LLMs?** (Farzi et al., SIGIR 2025) | Shows how LLM-judge quality changes across open LLMs — relevant when we use a small open model as the judge | <https://arxiv.org/abs/2507.09483> |
| **Benchmarking LLM-based Relevance Judgment Methods** (2025) | Reports that LLM judges can be more lenient than humans and biased toward LLM-based rankers — a caveat we respect by evaluating only against human qrels | <https://arxiv.org/abs/2504.12558> |
| **RankGPT** (Sun et al., EMNLP 2023) | LLM listwise reranking; optional final-stage reranker extension | Paper: <https://arxiv.org/abs/2304.09542> · Code: <https://github.com/sunnweiwei/RankGPT> |
| **RankLLM / RankZephyr** (Pradeep et al., 2023) | Open-source LLM rerankers; alternative to RankGPT | Paper: <https://arxiv.org/abs/2312.02724> · Code: <https://github.com/castorini/rank_llm> |
| **LLM4IR Survey** | Curated paper list on LLMs for IR (query rewriting, retrieval, reranking) | <https://github.com/RUC-NLPIR/LLM4IR-Survey> |
| **Query Expansion in the Age of PLMs and LLMs** (survey, 2025) | Taxonomy of query-expansion methods, including HyDE, Query2doc and CSQE | Paper: <https://arxiv.org/abs/2509.07794> · Paper list: <https://github.com/lmh0921/QueryExpansion-PLM-LLM-Survey-paperList> |

---

## 5. Proposed Contributions (What We Add)

Each contribution is labelled **C0–C6**. C1 is the core novelty; C2 and C3 are secondary contributions; C0, C4, C5 and C6 make the work complete and reproducible.

### C0 — Modernize the codebase and reproduce baselines

**Goal:** a clean, runnable, reproducible pipeline before adding anything new.

- Rewrite `generator.py` to use the current chat-completions interface, supporting:
  - an API model, and
  - a local open-source instruct model served through an OpenAI-compatible endpoint (vLLM or Ollama).
- Add a **disk cache** for every LLM call (key = model name + prompt + query + sampling seed), so experiments can be rerun for free.
- Add a scripted **BEIR runner** using the per-dataset prompts from Appendix A.1 of the HyDE paper.
- Use **Pyserini prebuilt indexes** (BM25 Lucene indexes and Contriever FAISS indexes for BEIR), so no corpus needs to be encoded from scratch.
- Reproduce: BM25, Contriever, and HyDE on every dataset with the *same* LLM used for our method.
- Report the **reproduction gap** between our HyDE numbers and the paper's (a legitimate finding in itself, given the LLM change).

### C1 — LLM-Judged Rocchio Feedback (core contribution)

**Idea.** Use the LLM as a *relevance judge* on real documents rather than only as a *writer* of hypothetical ones, then apply the full Rocchio formula in embedding space — including the **negative term** that ReDE-RF omits.

**Algorithm.**

```
Input: query q, encoder f, dense index D, LLM judge J, depth k
1. Initial retrieval: get top-k documents for q
   (from HyDE, Contriever, BM25, or a hybrid of BM25 + dense)
2. For each document d in top-k:
       J(q, d) -> relevant (1) or non-relevant (0)   # single output token
3. R  = { d : J(q, d) = 1 }      # LLM-judged relevant
   NR = { d : J(q, d) = 0 }      # LLM-judged non-relevant
4. If R is empty: fall back to the HyDE vector
5. Updated query vector:
       v' = α·f(q) + β·mean_{d∈R} f(d) − γ·mean_{d∈NR} f(d)   [+ δ·mean_k f(d̂_k)]
6. Normalize v' and search the dense index again
Output: final ranked list
```

The optional δ term keeps HyDE's hypothetical documents as additional pseudo-relevant evidence.

**Variants to evaluate.**

| Variant | Setting | Purpose |
|---|---|---|
| G-HyDE-Pos | γ = 0 | Positive-only feedback; equivalent in spirit to ReDE-RF (our reimplementation) |
| **G-HyDE-PosNeg** | γ > 0 | **Main proposed method** — full Rocchio with LLM-judged negatives |
| G-HyDE-Hybrid | γ > 0, δ > 0 | Combines real-document feedback with hypothetical documents |
| G-HyDE-Soft | weights = LLM's probability of "relevant" instead of hard 0/1 | Uses judge confidence; down-weights uncertain documents |
| G-HyDE-Graded | 0–3 graded labels (UMBRELA-style) as weights | Tests whether graded relevance beats binary |
| G-HyDE-Conf | include a document in NR only if the judge is confident it is non-relevant | Guards against noisy negatives |

**Hyperparameters.** α, β, γ, δ, the feedback depth k (e.g. 5, 10, 20), and the source of the initial ranking.
To keep the zero-shot setting honest, tune these **once** on a single development split (e.g. SciFact train or FiQA dev) and apply the same values to every test dataset.

**Hypothesis.** Negative evidence helps most on queries where the top results contain many topically similar but non-relevant documents (common in TREC-COVID and FiQA). Pushing the query away from them should raise precision at the top ranks.

### C2 — Selective Query Expansion (text classification)

**Idea.** LLM expansion and feedback do not help every query; sometimes they hurt. Train a lightweight classifier to predict, **before** making LLM calls, whether a query will benefit.

- **Label per query:** 1 if the Grounded HyDE run beats the cheap baseline (BM25 or Contriever) on nDCG@10 by more than a small margin ε, else 0.
- **Features** (all cheap to compute):
  - *Pre-retrieval:* query length; maximum, average and minimum IDF of query terms; simplified clarity score (SCQ); proportion of out-of-vocabulary terms.
  - *Post-retrieval* (from the cheap first stage): BM25 score spread between rank 1 and rank 10; overlap between BM25 and Contriever top-10 results; score-distribution statistics.
  - *Text features:* bag-of-words / TF-IDF of the query text itself.
- **Models:** Multinomial / Gaussian Naive Bayes (from the course), logistic regression, and a small gradient-boosted tree as a stronger reference.
- **Evaluation:** classifier accuracy and F1; end-to-end nDCG@10 of the routed system; **percentage of LLM calls saved**; comparison against an *oracle router* (best choice per query) and *always-expand*.
- **Validation:** leave-one-dataset-out (train on three datasets, test on the fourth), so the classifier is evaluated on an unseen domain.

### C3 — Clustering hypothetical and feedback documents

**Idea 1: outlier filtering.** Sample N = 8 hypothetical documents, embed them, and cluster them (k-means with k chosen by silhouette score, or agglomerative clustering with a distance threshold). Keep the dominant cluster's centroid and discard outlier generations, which are likely hallucinations.

**Idea 2: ambiguity handling.** HyDE assumes one "meaning" per query. If the hypothetical documents form two or more well-separated clusters, treat the query as ambiguous: search once per cluster centroid and merge the result lists with Reciprocal Rank Fusion (RRF). This directly addresses the limitation the HyDE authors left for future work.

**Idea 3 (optional): cluster-based feedback.** Cluster the top-k retrieved documents and let the LLM judge one representative per cluster, propagating the label to the cluster. This reduces the number of LLM judgments per query.

### C4 — Hybrid retrieval, vector search and learning-to-rank

- **Hybrid retrieval:** fuse BM25 and dense rankings with Reciprocal Rank Fusion; use the hybrid list as the initial ranking for C1.
- **Vector search study:** compare FAISS Flat (exact), IVF (inverted file built by k-means clustering — linking back to C3) and HNSW (graph-based) indexes on recall versus latency.
- **Learning-to-rank:** a LambdaMART model (LightGBM) over per-document features — BM25 score, Contriever score, HyDE similarity, Grounded-HyDE similarity, LLM-judge probability, document length, and rank positions.
- **Keeping it zero-shot:** train LambdaMART either (a) on *LLM-generated pseudo-labels* from the judge (fully label-free), or (b) leave-one-dataset-out on human qrels. Clearly separate any run that uses target-dataset human labels as a *supervised reference*, not a zero-shot result.

### C5 — Efficiency and cost analysis

For every method, report:

- LLM calls per query.
- Generated (output) tokens per query.
- Wall-clock latency per query.
- Effectiveness versus cost plot (nDCG@10 against tokens per query).

HyDE generates several long passages per query, while LLM judging needs one output token per document. This makes the comparison meaningful for practical deployment.

### C6 — Interactive demo

A small Gradio (or FastAPI) search page over one dataset (e.g. SciFact) that shows, for a typed query:

1. The BM25 baseline results.
2. The hypothetical documents the LLM generated, with their cluster assignment.
3. The LLM's relevant / non-relevant judgment on each retrieved document.
4. The selective-expansion classifier's decision.
5. The final Grounded HyDE ranking side by side with BM25 and HyDE.

### Optional extension (only if time permits)

- **LLM reranking** of the final top-20 with RankGPT-style listwise prompting or an open RankZephyr model.

---

## 6. System Architecture

```mermaid
flowchart TD
    Q[User query] --> SC{Selective-expansion<br/>classifier - C2}
    SC -- "expansion unlikely to help" --> CHEAP[BM25 + Contriever<br/>hybrid via RRF - C4]
    SC -- "expansion likely to help" --> GEN[LLM generates N<br/>hypothetical documents]
    GEN --> CL[Cluster hypothetical docs - C3<br/>drop outliers / detect ambiguity]
    CL --> HV[HyDE vector]
    HV --> R1[Initial dense / hybrid retrieval<br/>top-k real documents]
    R1 --> J[LLM relevance judge<br/>relevant vs non-relevant - C1]
    J --> ROC["Rocchio update in embedding space<br/>v' = αq + β·mean(R) − γ·mean(NR) - C1"]
    ROC --> R2[Final dense retrieval<br/>FAISS index - C4]
    R2 --> LTR[Optional LambdaMART fusion - C4]
    CHEAP --> LTR
    LTR --> OUT[Final ranked list]
    OUT --> EVAL[Evaluation: nDCG@10, MAP, R@100,<br/>MRR, Bpref + cost metrics - C5]
    OUT --> DEMO[Interactive demo - C6]
```

---

## 7. Mapping to Course Outcomes and Lectures

### 7.1 Required course outcomes

| Course outcome | Where it is covered in this project |
|---|---|
| **Outcome 1:** Apply relevance feedback, query expansion, text classification and clustering to improve retrieval effectiveness | **Relevance feedback:** LLM-judged Rocchio (C1), RM3 baseline. **Query expansion:** HyDE, Query2doc, CSQE. **Text classification:** selective-expansion classifier with Naive Bayes and logistic regression (C2). **Clustering:** hypothetical-document clustering, ambiguity detection, cluster-based feedback (C3) |
| **Outcome 2:** Design neural IR systems using learning-to-rank, semantic search, dense retrieval, transformer-based retrieval models and vector search | **Dense retrieval and semantic search:** Contriever (transformer encoder). **Vector search:** FAISS Flat, IVF and HNSW comparison. **Learning-to-rank:** LambdaMART over sparse, dense and LLM features. **Hybrid:** RRF fusion (C4) |
| **Outcome 3:** Design and develop LLM-based IR systems | The LLM is used three ways: as a **generator** (hypothetical documents), as a **relevance judge** (feedback), and as a **pseudo-label source** for learning-to-rank. Plus the interactive demo (C6) |

### 7.2 Course lectures used

| Lecture topic | How it appears in the project |
|---|---|
| Query, relevance and test corpora | BEIR test collections, queries and qrels; the zero-shot evaluation setting |
| Tokenization and text pre-processing; inverted index | The BM25 baseline uses a Lucene inverted index with tokenization, stopword removal and stemming |
| IR models (vector space model) | Dense retrieval is a vector space model with learned embeddings; cosine / inner-product ranking |
| Relevance feedback and query expansion | **The core of the project:** Rocchio, pseudo-relevance feedback (RM3), LLM-based expansion |
| IR evaluation I and II | P@k, R-Precision, MAP, MRR, nDCG, pooling, and Bpref for incomplete judgments |
| Probabilistic IR | BM25 as the main lexical baseline |
| Language modelling (n-grams) and language models for IR | RM3 is a language-model-based feedback method; LLMs are large generative language models |
| Naive Bayes and text classification | The selective-expansion classifier (C2) |

---

## 8. Experimental Setup

### 8.1 Datasets

All datasets below are publicly available. Corpus sizes and query counts are approximate, from the BEIR benchmark.

| Dataset | Domain | Corpus size | Test queries | Train / dev split? | Status in this project |
|---|---|---|---|---|---|
| **SciFact** | Scientific claim verification | ~5.2K | 300 | Train available | **Core**; also used as the tuning split |
| **ArguAna** | Counter-argument retrieval | ~8.7K | ~1.4K | Test only | **Core** |
| **FiQA-2018** | Financial question answering | ~57.6K | 648 | Train and dev available | **Core** |
| **TREC-COVID** | Biomedical (COVID-19 literature) | ~171K | 50 | Test only | **Core / showcase**: HyDE ties BM25 here, and its pooled judgments are incomplete, which makes it ideal for comparing Bpref and MAP |
| NFCorpus | Medical / nutrition | ~3.6K | 323 | Train and dev available | Optional extra dataset |
| TREC DL19 | Web passages (MS MARCO) | ~8.8M | 43 | — | Optional: very large index |
| DBPedia-Entity | Entity retrieval | ~4.6M | 400 | Dev available | Optional: large index |
| TREC-NEWS | News | — | — | — | **Excluded**: the underlying Washington Post corpus is license-restricted |
| Mr. TyDi | Multilingual | — | — | — | **Excluded**: out of scope |

**Ways to obtain the data.**

| Source | What it provides | Link |
|---|---|---|
| **Pyserini prebuilt indexes** (recommended) | BM25 Lucene indexes and FAISS indexes encoded with unsupervised Contriever, Contriever-MSMARCO and BGE-base for BEIR datasets; topics and qrels are built in | <https://github.com/castorini/pyserini/blob/master/docs/prebuilt-indexes.md> |
| **Pyserini BEIR reproduction page** | Exact commands and reference scores for every BEIR dataset and model | <https://castorini.github.io/pyserini/2cr/beir.html> |
| **BEIR direct download** | Raw corpus, queries and qrels as zip files | URL pattern: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip` |
| **ir_datasets** | Unified Python loader for BEIR and TREC collections | <https://github.com/allenai/ir_datasets> |

### 8.2 Getting started: reproducing the first baselines with Pyserini

Dense retrieval with unsupervised Contriever on a BEIR dataset (here TREC-COVID):

```bash
python -m pyserini.search.faiss \
  --encoder-class contriever --encoder facebook/contriever \
  --index beir-v1.0.0-trec-covid.contriever \
  --topics beir-v1.0.0-trec-covid-test \
  --output run.beir-contriever.trec-covid.txt \
  --batch 128 --threads 16 --hits 1000 --remove-query
```

Evaluation:

```bash
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 beir-v1.0.0-trec-covid-test run.beir-contriever.trec-covid.txt
python -m pyserini.eval.trec_eval -c -m recall.100  beir-v1.0.0-trec-covid-test run.beir-contriever.trec-covid.txt
```

Replace `trec-covid` with `scifact`, `arguana` or `fiqa` for the other datasets. BM25 (and BM25 + RM3) runs use the corresponding Lucene indexes; the exact commands are on the Pyserini BEIR reproduction page.

> **Setup note:** Pyserini requires a Java JDK. Install it first; it is the most common installation problem. If Java is unavailable, `bm25s` (pure-Python BM25) plus FAISS is a fallback.

### 8.3 Core update rule (illustrative sketch)

```python
import numpy as np

def grounded_hyde_vector(q_vec, rel_vecs, nonrel_vecs, hyde_vecs=None,
                         alpha=1.0, beta=0.75, gamma=0.15, delta=0.0):
    """Rocchio update in embedding space with LLM-judged feedback.
    q_vec:       encoder embedding of the query, shape (dim,)
    rel_vecs:    embeddings of documents the LLM judged relevant, shape (r, dim)
    nonrel_vecs: embeddings of documents the LLM judged non-relevant, shape (n, dim)
    hyde_vecs:   optional embeddings of hypothetical documents, shape (h, dim)
    """
    v = alpha * q_vec
    if len(rel_vecs):
        v += beta * rel_vecs.mean(axis=0)
    if len(nonrel_vecs):
        v -= gamma * nonrel_vecs.mean(axis=0)
    if hyde_vecs is not None and len(hyde_vecs):
        v += delta * hyde_vecs.mean(axis=0)
    return v / np.linalg.norm(v)
```

The weights shown are illustrative starting points (classic Rocchio defaults); the real values are tuned on the development split.

### 8.4 Systems compared

| ID | System | Uses LLM? | Type |
|---|---|---|---|
| S1 | BM25 | No | Lexical baseline |
| S2 | BM25 + RM3 | No | Classic pseudo-relevance feedback |
| S3 | Contriever | No | Dense baseline |
| S4 | Contriever + vector pseudo-relevance feedback (Rocchio on top-k, no LLM) | No | Ablation: feedback without the LLM judge |
| S5 | HyDE (reproduced with our LLM) | Yes (generation) | **Base method** |
| S6 | Query2doc + BM25 | Yes (generation) | LLM expansion for sparse retrieval |
| S7 | CSQE | Yes (judging + generation) | Corpus-grounded expansion |
| S8 | ReDE-RF (our reimplementation) = G-HyDE-Pos | Yes (judging) | Closest prior work |
| **S9** | **Grounded HyDE (G-HyDE-PosNeg)** | Yes | **Main proposed method** |
| S10 | S9 + hypothetical-document clustering (C3) | Yes | Proposed |
| S11 | S10 + selective expansion (C2) | Partly | Proposed (cost-aware) |
| S12 | S11 + hybrid RRF + LambdaMART (C4) | Yes | Full system |
| Ref | Contriever-MSMARCO / BGE-base | No | Supervised reference (not zero-shot) |

### 8.5 Models

| Component | Primary choice | Alternatives |
|---|---|---|
| Dense encoder | `facebook/contriever` (unsupervised, matches HyDE) | `facebook/contriever-msmarco`, BGE-base (both have Pyserini prebuilt indexes) for robustness checks |
| Generator and judge LLM | One small open-source instruct model (7–8B class) served locally with vLLM or Ollama | One inexpensive API model, to measure how results depend on LLM strength |
| Learning-to-rank | LightGBM LambdaMART | XGBoost ranker (PyTerrier integration) |
| Classifier (C2) | Naive Bayes, logistic regression (scikit-learn) | Gradient-boosted trees |
| Clustering (C3) | k-means with silhouette selection; agglomerative clustering | HDBSCAN |

Fix the sampling temperature and random seeds. Because HyDE samples at temperature 0.7, report results averaged over **3 generation seeds**.

### 8.6 Evaluation metrics

All metrics are computed with `ir_measures`, which supports every metric from the course's evaluation lectures.

| Metric | Why it is included |
|---|---|
| **nDCG@10** | Primary metric; standard for BEIR; uses graded relevance |
| MAP (AP@1000) | Single-figure measure across recall levels (standard in TREC) |
| Recall@100 | Measures how well the first stage feeds a later reranker |
| P@10 | Precision of the first results page |
| R-Precision | Precision at rank equal to the number of relevant documents |
| MRR@10 | Rank of the first relevant document |
| **Bpref** | Robust to incomplete judgments. TREC-COVID's pooled judgments leave many documents retrieved by modern systems unjudged; we compare Bpref with MAP to test ranking stability |
| Judged@10 | Fraction of top-10 documents that have a relevance judgment; flags evaluation holes |
| LLM calls, output tokens, latency per query | Efficiency and cost (C5) |

**Statistical significance.** Paired two-sided t-test (and Wilcoxon signed-rank as a check) on per-query nDCG@10 against HyDE and against ReDE-RF, with Holm–Bonferroni correction for multiple comparisons. Significance level p < 0.05.

> **Evaluation integrity:** results are judged only against the official **human** qrels. LLM judges are used inside the retrieval system, never as the evaluator, because LLM assessors have been shown to be biased toward LLM-based ranking methods.

### 8.7 Research questions

| RQ | Question | Expected outcome |
|---|---|---|
| **RQ1** | Does adding LLM-judged *non-relevant* documents (negative Rocchio feedback) improve over positive-only feedback (ReDE-RF) and over HyDE? | Gains in nDCG@10 and P@10, largest on TREC-COVID and FiQA |
| **RQ2** | Can a lightweight classifier predict per query whether LLM expansion helps, saving LLM calls without losing effectiveness? | A large share of LLM calls saved with little or no loss in nDCG@10 |
| **RQ3** | Does clustering hypothetical documents reduce hallucination drift and help ambiguous queries? | Small but consistent gains; larger gains on queries detected as ambiguous |
| **RQ4** | How do hybrid fusion and learning-to-rank combine sparse, dense and LLM signals, and what is the cost–effectiveness trade-off? | Hybrid + LTR gives the best effectiveness; LLM judging is cheaper per query than HyDE generation |
| **RQ5** | How well do HyDE's reported gains reproduce with a modern open-source LLM? | A measurable reproduction gap; grounding (C1) should narrow it |

### 8.8 Ablation studies

1. Effect of the negative weight γ (0, 0.1, 0.25, 0.5).
2. Feedback depth k (5, 10, 20).
3. Source of the initial ranking (BM25 vs. Contriever vs. HyDE vs. hybrid).
4. Hard 0/1 labels vs. soft probabilities vs. graded 0–3 labels.
5. With vs. without hypothetical documents in the update (δ).
6. With vs. without clustering of hypothetical documents.
7. Classifier features: pre-retrieval only vs. pre- + post-retrieval.
8. Small open LLM vs. API LLM as generator and as judge.
9. FAISS Flat vs. IVF vs. HNSW (recall vs. latency).

---

## 9. Proposed Repository Structure

```
grounded-hyde/
├── README.md
├── requirements.txt
├── configs/                  # YAML config per experiment (dataset, model, hyperparameters)
├── src/grounded_hyde/
│   ├── data.py               # BEIR / Pyserini loaders
│   ├── llm.py                # Modern generator: chat API + OpenAI-compatible local server, with caching
│   ├── prompts.py            # HyDE prompts (Appendix A.1) + relevance-judge prompts
│   ├── retrieval/
│   │   ├── bm25.py           # BM25 and BM25 + RM3
│   │   ├── dense.py          # Contriever + FAISS (Flat / IVF / HNSW)
│   │   └── hybrid.py         # Reciprocal Rank Fusion
│   ├── expansion/
│   │   ├── hyde.py           # Reproduced HyDE
│   │   ├── query2doc.py
│   │   └── csqe.py           # Wrapper around or port of the official CSQE code
│   ├── feedback/
│   │   ├── llm_judge.py      # Binary / soft / graded relevance judgments
│   │   ├── rede_rf.py        # Positive-only baseline (our reimplementation)
│   │   └── rocchio.py        # Grounded HyDE update rule (C1)
│   ├── clustering.py         # Hypothetical-document clustering (C3)
│   ├── selective/
│   │   ├── features.py       # Pre- and post-retrieval query features
│   │   └── classifier.py     # Naive Bayes / logistic regression router (C2)
│   ├── ltr.py                # LambdaMART (C4)
│   └── evaluate.py           # ir_measures + significance tests + cost tracking
├── scripts/                  # run_baselines.py, run_grounded.py, run_ablations.py, make_tables.py
├── app/demo.py               # Gradio demo (C6)
├── cache/                    # Cached LLM outputs (git-ignored)
├── runs/                     # TREC-format run files
├── results/                  # Metric tables and plots
└── report/                   # Final report and slides
```

---

## 10. Work Plan and Timeline

A 10-week plan; compress or stretch it to fit the actual deadline.

| Week | Tasks | Milestone |
|---|---|---|
| 1 | Environment setup (Pyserini + Java, FAISS); BM25 and Contriever on SciFact; evaluation harness with `ir_measures` | Baselines reproduce Pyserini's reference scores |
| 2 | Rewrite `generator.py`; add LLM caching; reproduce HyDE on SciFact and ArguAna | First HyDE reproduction numbers |
| 3 | Extend to FiQA and TREC-COVID; add BM25 + RM3, vector pseudo-relevance feedback, Query2doc | All classic baselines on all core datasets |
| 4 | LLM relevance judge; ReDE-RF reimplementation; run CSQE | All prior-work baselines complete |
| 5 | Grounded HyDE (C1): all variants; tune hyperparameters on the development split | Main method results (RQ1) |
| 6 | Hypothetical-document clustering (C3); selective-expansion classifier (C2) | RQ2 and RQ3 results |
| 7 | Hybrid RRF; FAISS index comparison; LambdaMART (C4) | Full-system results (RQ4) |
| 8 | Full evaluation with 3 seeds; significance tests; ablations; cost analysis (C5) | Final results tables and plots |
| 9 | Gradio demo (C6); write the report | Demo working |
| 10 | Buffer; slides; final polish; presentation rehearsal | Submission |

---

## 11. Risks and Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| LLM API cost or rate limits | Medium | Cache every call; develop on a query subset first; use a local open model as the default |
| Pyserini / Java installation problems | Medium | Fallback stack: `bm25s` + FAISS + `ir_measures` in pure Python |
| LLM-judged negatives are noisy and hurt results | Medium | Small γ; confidence-thresholded negatives (G-HyDE-Conf); report honestly as a negative result if needed |
| Reproduced HyDE numbers differ from the paper's | High | Expected, because the original LLM is retired. Compare all methods under the same LLM and report the gap (RQ5) |
| Leakage from hyperparameter tuning or classifier training | Medium | Tune once on a fixed development split; leave-one-dataset-out for the classifier and LTR |
| Pre-training contamination (the LLM may have seen BEIR documents) | Low–medium | State it as a limitation; contamination affects all LLM-based baselines equally |
| Large datasets do not fit in free Colab memory | Low | Core datasets are small; DL19 and DBPedia are optional |
| The main idea does not beat ReDE-RF | Medium | Negative results with careful ablations and analysis of *why* are still a valid contribution; secondary contributions (C2, C3) stand on their own |

---

## 12. Expected Deliverables

1. **GitHub repository** (`grounded-hyde`) with modernized, documented, reproducible code.
2. **Results tables** for every system, dataset and metric, with significance markers.
3. **Ablation and cost–effectiveness plots.**
4. **Interactive demo** (Gradio) showing every pipeline step.
5. **Project report** in research-paper style: introduction, related work, method, experiments, results, analysis, limitations, conclusion.
6. **Presentation slides.**

---

## 13. Links and Resources

> Links were checked in October 2026. Star counts and code-release status may change.

### 13.1 Base project

| Resource | Link |
|---|---|
| HyDE paper (arXiv abstract) | <https://arxiv.org/abs/2212.10496> |
| HyDE paper (arXiv PDF) | <https://arxiv.org/pdf/2212.10496> |
| HyDE paper (arXiv HTML) | <https://arxiv.org/html/2212.10496v1> |
| HyDE paper (ACL Anthology) | <https://aclanthology.org/2023.acl-long.99/> |
| HyDE paper (ACL Anthology PDF) | <https://aclanthology.org/2023.acl-long.99.pdf> |
| HyDE paper (author-hosted PDF) | <https://boston.lti.cs.cmu.edu/luyug/HyDE/HyDE.pdf> |
| HyDE on Hugging Face Papers | <https://huggingface.co/papers/2212.10496> |
| **HyDE official code** | <https://github.com/texttron/hyde> |
| HyDE generator module | <https://github.com/texttron/hyde/blob/main/src/hyde/generator.py> |
| HyDE DL19 notebook | <https://github.com/texttron/hyde/blob/main/hyde-dl19.ipynb> |
| HyDE demo notebook | <https://github.com/texttron/hyde/blob/main/hyde-demo.ipynb> |
| Prebuilt Contriever MS MARCO index (2022) | <https://www.dropbox.com/s/dytqaqngaupp884/contriever_msmarco_index.tar.gz> |

### 13.2 Prior work: papers and code

| Work | Paper | Code |
|---|---|---|
| ReDE-RF (LLM relevance feedback for zero-shot dense retrieval) | <https://arxiv.org/abs/2410.21242> · <https://arxiv.org/pdf/2410.21242> · <https://huggingface.co/papers/2410.21242> | Not publicly released at the time of writing |
| CSQE (Corpus-Steered Query Expansion) | <https://arxiv.org/abs/2402.18031> · <https://aclanthology.org/2024.eacl-short.34.pdf> · <https://huggingface.co/papers/2402.18031> | <https://github.com/Yibin-Lei/CSQE> |
| Query2doc | <https://arxiv.org/abs/2303.07678> | — (simple to reimplement) |
| Contriever | <https://arxiv.org/abs/2112.09118> | <https://github.com/facebookresearch/contriever> · <https://huggingface.co/facebook/contriever> · <https://huggingface.co/facebook/contriever-msmarco> |
| RankGPT | <https://arxiv.org/abs/2304.09542> | <https://github.com/sunnweiwei/RankGPT> |
| RankZephyr / RankLLM | <https://arxiv.org/abs/2312.02724> | <https://github.com/castorini/rank_llm> |
| UMBRELA (LLM relevance assessor) | <https://arxiv.org/abs/2406.06519> | <https://github.com/castorini/umbrela> |
| Does UMBRELA Work on Other LLMs? | <https://arxiv.org/abs/2507.09483> | — |
| Benchmarking LLM-based Relevance Judgment Methods | <https://arxiv.org/abs/2504.12558> | — |

### 13.3 Datasets and benchmarks

| Resource | Link |
|---|---|
| BEIR paper | <https://arxiv.org/abs/2104.08663> |
| BEIR code and dataset list | <https://github.com/beir-cellar/beir> |
| BEIR BM25 evaluation example | <https://github.com/beir-cellar/beir/blob/main/examples/retrieval/evaluation/lexical/evaluate_bm25.py> |
| BEIR dataset download pattern | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip` |
| Pyserini prebuilt indexes (BM25, Contriever, BGE for BEIR) | <https://github.com/castorini/pyserini/blob/master/docs/prebuilt-indexes.md> |
| Pyserini BEIR reproduction commands and scores | <https://castorini.github.io/pyserini/2cr/beir.html> |
| ir_datasets | <https://github.com/allenai/ir_datasets> |

### 13.4 Tools and libraries

| Tool | Purpose | Link |
|---|---|---|
| Pyserini | BM25, RM3, dense retrieval, prebuilt indexes, evaluation | <https://github.com/castorini/pyserini> · paper: <https://cs.uwaterloo.ca/~jimmylin/publications/Lin_etal_SIGIR2021_Pyserini.pdf> |
| PyTerrier | Declarative IR pipelines: RM3, Bo1, KL query expansion; learning-to-rank | <https://github.com/terrier-org/pyterrier> · pipelines: <https://pyterrier.readthedocs.io/en/latest/pipeline_examples.html> · query expansion: <https://pyterrier.readthedocs.io/en/stable/rewrite.html> |
| ir_measures | All evaluation metrics (nDCG, AP, P@k, R-Prec, RR, Bpref, Judged@k) | <https://github.com/terrierteam/ir_measures> · paper: <https://arxiv.org/abs/2111.13466> |
| FAISS | Vector search (Flat, IVF, HNSW) | <https://github.com/facebookresearch/faiss> |
| bm25s | Fast pure-Python BM25 (fallback if Java is a problem) | <https://github.com/xhluca/bm25s> |
| LightGBM | LambdaMART learning-to-rank | <https://github.com/microsoft/LightGBM> |
| scikit-learn | Naive Bayes, logistic regression, k-means, agglomerative clustering | <https://scikit-learn.org> |
| vLLM | Serve open-source LLMs with an OpenAI-compatible API | <https://github.com/vllm-project/vllm> |
| Ollama | Run open-source LLMs locally | <https://ollama.com> |
| Gradio | Interactive demo UI | <https://www.gradio.app> |

### 13.5 Tutorials, explainers and other material

| Material | Link |
|---|---|
| Haystack blog: Optimizing Retrieval with HyDE | <https://haystack.deepset.ai/blog/optimizing-retrieval-with-hyde> |
| Haystack documentation: HyDE | <https://docs.haystack.deepset.ai/docs/hypothetical-document-embeddings-hyde> |
| Paper summary of HyDE (fanpu.io) | <https://fanpu.io/summaries/2024-09-27-precise-zero-shot-dense-retrieval-without-relevance-labels/> |
| *Introduction to Information Retrieval* (Manning, Raghavan, Schütze), free online; Chapter 9 covers relevance feedback and query expansion | <https://nlp.stanford.edu/IR-book/> |
| LLM4IR survey paper list | <https://github.com/RUC-NLPIR/LLM4IR-Survey> |
| Query-expansion survey (PLMs and LLMs) | <https://arxiv.org/abs/2509.07794> · paper list: <https://github.com/lmh0921/QueryExpansion-PLM-LLM-Survey-paperList> |
| Jina AI: LLM-based query expansion experiments for embedding models | <https://github.com/jina-ai/llm-query-expansion> |
| LLM-QE (aligning LLM query expansion with ranking preferences) | <https://github.com/NEUIR/LLM-QE> |
| MILL (mutual verification for zero-shot query expansion) | <https://github.com/Applied-Machine-Learning-Lab/MILL> |

---

## 14. References

1. Gao, L., Ma, X., Lin, J., & Callan, J. (2023). *Precise Zero-Shot Dense Retrieval without Relevance Labels.* ACL 2023. arXiv:2212.10496.
2. Jedidi, N., Chuang, Y.-S., Shing, L., & Glass, J. (2024). *Zero-Shot Dense Retrieval with Embeddings from Relevance Feedback.* arXiv:2410.21242.
3. Lei, Y., et al. (2024). *Corpus-Steered Query Expansion with Large Language Models.* EACL 2024 (short papers). arXiv:2402.18031.
4. Wang, L., Yang, N., & Wei, F. (2023). *Query2doc: Query Expansion with Large Language Models.* EMNLP 2023. arXiv:2303.07678.
5. Izacard, G., et al. (2021). *Unsupervised Dense Information Retrieval with Contrastive Learning* (Contriever). arXiv:2112.09118.
6. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks. arXiv:2104.08663.
7. Rocchio, J. J. (1971). *Relevance Feedback in Information Retrieval.* In *The SMART Retrieval System: Experiments in Automatic Document Processing*, Prentice-Hall.
8. Abdul-Jaleel, N., et al. (2004). *UMass at TREC 2004: Novelty and HARD.* TREC 2004 (origin of RM3).
9. Buckley, C., & Voorhees, E. M. (2004). *Retrieval Evaluation with Incomplete Information.* SIGIR 2004 (Bpref).
10. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
11. Burges, C. J. C. (2010). *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research Technical Report MSR-TR-2010-82.
12. Lin, J., Ma, X., Lin, S.-C., Yang, J.-H., Pradeep, R., & Nogueira, R. (2021). *Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations.* SIGIR 2021.
13. Upadhyay, S., et al. (2024). *UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor.* arXiv:2406.06519.
14. Sun, W., et al. (2023). *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents.* EMNLP 2023. arXiv:2304.09542.
15. Pradeep, R., Sharifymoghaddam, S., & Lin, J. (2023). *RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze!* arXiv:2312.02724.
16. MacAvaney, S., Macdonald, C., & Ounis, I. (2022). *Streamlining Evaluation with ir-measures.* ECIR 2022. arXiv:2111.13466.
17. Johnson, J., Douze, M., & Jégou, H. (2017). *Billion-scale Similarity Search with GPUs* (FAISS). arXiv:1702.08734.
18. Cronen-Townsend, S., Zhou, Y., & Croft, W. B. (2002). *Predicting Query Performance.* SIGIR 2002 (clarity score).
19. He, B., & Ounis, I. (2004). *Inferring Query Performance Using Pre-retrieval Predictors.* SPIRE 2004.
20. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press.

### BibTeX for the base paper

```bibtex
@article{hyde,
  title   = {Precise Zero-Shot Dense Retrieval without Relevance Labels},
  author  = {Luyu Gao and Xueguang Ma and Jimmy Lin and Jamie Callan},
  journal = {arXiv preprint arXiv:2212.10496},
  year    = {2022}
}
```

The official ACL 2023 BibTeX entry is available on the ACL Anthology page: <https://aclanthology.org/2023.acl-long.99/>.

```bibtex
@article{jedidi2024rederf,
  title   = {Zero-Shot Dense Retrieval with Embeddings from Relevance Feedback},
  author  = {Nour Jedidi and Yung-Sung Chuang and Leslie Shing and James Glass},
  journal = {arXiv preprint arXiv:2410.21242},
  year    = {2024}
}
```
