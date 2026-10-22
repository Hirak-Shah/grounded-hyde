# Grounded HyDE: Robust LLM-Judged Relevance Feedback for Zero-Shot Dense Retrieval

> **Course:** Information Retrieval — Course Project
> **Project type:** Combination (research paper + existing open-source system + original extension)
> **Document version:** 2 (revised scope, October 2026). It replaces version 1; Appendix A lists what changed.
> **Base paper venue:** ACL 2023 (Annual Meeting of the Association for Computational Linguistics)
> **Base code:** <https://github.com/texttron/hyde>
> **Repository:** `grounded-hyde`
> **Team and resources:** 1–2 students, 8–10 weeks, one Windows laptop (Ryzen 5 4600H, 16 GB RAM, AMD RX 5600M that PyTorch cannot use, so everything local runs on the CPU), and a hosted LLM API reached with an API key (full runs cost under about $10)
> **Status:** week-0 results (CPU, no LLM yet) for baselines and oracle feedback on SciFact and NFCorpus are in [Section 9.9](#99-preliminary-results-week-0)

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Background and Motivation](#2-background-and-motivation)
3. [Base Project](#3-base-project)
4. [Related Work and Positioning](#4-related-work-and-positioning)
5. [Proposed Contributions (What We Add)](#5-proposed-contributions-what-we-add)
6. [Technical Design Notes](#6-technical-design-notes)
7. [System Architecture](#7-system-architecture)
8. [Mapping to Course Outcomes and Lectures](#8-mapping-to-course-outcomes-and-lectures)
9. [Experimental Setup](#9-experimental-setup)
10. [Repository Structure](#10-repository-structure)
11. [Work Plan and Timeline](#11-work-plan-and-timeline)
12. [Risks and Mitigations](#12-risks-and-mitigations)
13. [Expected Deliverables](#13-expected-deliverables)
14. [Links and Resources](#14-links-and-resources)
15. [References](#15-references)
- [Appendix A. Changes from Version 1](#appendix-a-changes-from-version-1)

---

## 1. Project Summary

**One-line statement.** HyDE searches with documents an LLM *imagines*, so it fails when the LLM lacks domain knowledge. Recent work (ReDE-RF) already fixes much of this by letting an LLM judge *real* retrieved documents and averaging the ones judged relevant. We make that feedback **robust and complete**:
- a **query-anchored update** that tolerates the judge's mistakes;
- an **escape mode** for queries where the judge finds nothing relevant;
- **negative feedback** whose value we tie to how many relevant documents a query has.

We also put the LLM at the centre of every stage of the pipeline, as **generator, judge, negative-writer, rewriter and router signal**. Everything runs on a laptop without a usable GPU: retrieval runs on the CPU, and the LLM is called through a hosted API, with every call cached.

**What the project does.**

The project takes HyDE (Hypothetical Document Embeddings), a well-known zero-shot dense retrieval method from ACL 2023, and extends it in five steps:

1. **Modernize and reproduce (C0).** The original code depends on a retired OpenAI completion model and an outdated API. We rebuild the pipeline as a pure-Python stack that runs on a Windows CPU. It calls the LLM through any OpenAI-compatible hosted API, by default Llama-3.1-8B-Instruct on DeepInfra. We reproduce BM25, Contriever, hybrid retrieval, HyDE and ReDE-RF on four BEIR datasets under identical conditions.
2. **Measure the headroom first (L1).** Before spending anything on the API, we run the feedback pipeline with the *human* relevance labels as the judge, with and without simulated judge errors. This oracle tells us how much LLM judging *can* help, and how accurate the judge must be for the gain to survive. **Done in week 0 for SciFact and NFCorpus (Section 9.9):** a perfect judge adds +16 to +20 nDCG@10 over the hybrid ranking.
3. **Robust, complete LLM-judged feedback (C1, the core).** The LLM judges the top-ranked real documents, and the query vector is updated from those judgments. Three parts:
   - **A query-anchored, normalized update.** ReDE-RF averages the query with every document judged relevant, so each false positive counts as much as a true one. We L2-normalize each Rocchio component and keep the query as a fixed anchor. In week-0 runs with simulated judge errors, this update stays above the hybrid ranking down to about 75–80% judge accuracy (SciFact) and 70% (NFCorpus). ReDE-RF's mean needs about 90% and 80%.
   - **Escape mode for "stuck" queries**, where the judge finds no relevant document. The query is pushed away from what was rejected, the *next* unjudged documents are retrieved, and judging continues for up to *T* rounds. The ReDE-RF authors name this as future work. With a perfect judge it lifts stuck queries from 7.1 to 36.7–40.0 nDCG@10 (SciFact) and from 0.5 to 10–11 (NFCorpus).
   - **Negative feedback where it pays.** With a perfect judge, the negative term adds about +0.2 on SciFact (about 1 relevant document per query) and about +3 on NFCorpus (dozens per query). We test this relationship on FiQA (few relevant documents per query) and TREC-COVID (hundreds). Orthogonal negatives did not differ consistently from plain ones, so they are an ablation.
4. **LLM add-ons that test where grounding should happen.**
   - **L3, imagined negatives.** The LLM writes "near-miss" passages that are on topic but do not answer the query. Do negatives have to come from the corpus?
   - **L4, text-space grounding.** The LLM rewrites its hypothetical document using the judged evidence. Is grounding better in text space or in embedding space?
   - **L5, LLM-aware router.** A three-way, cost-aware router decides per query between *no LLM*, *HyDE only* and *full Grounded HyDE*, and stops judging early once enough evidence is found.
   - **L6, optional.** A listwise LLM reranker checks whether first-stage gains survive reranking.
5. **Classic IR components, kept small.** Hybrid BM25 + dense retrieval with Reciprocal Rank Fusion (RRF) as the first stage, a clustering ablation over hypothetical documents (C3), a one-day vector-index table and a minimal LambdaMART (C4), and a cost study that counts API requests, input and output tokens, dollars and latency (C5).

A small interactive demo (C6) shows each step: the hypothetical documents, the LLM's judgments, the router's decision and the final ranking next to BM25 and HyDE.

**The LLM's roles in the system.**

| LLM role | Contribution | What the LLM produces | Main cost |
|---|---|---|---|
| **Generator** | C0 (HyDE) | *N* hypothetical documents per query | Output tokens |
| **Judge** | C1, L1 (accuracy), escape mode | P(relevant) for each retrieved document, from the answer token's log-probabilities (or a hard 0/1 if the provider returns none) | Input tokens; one output token |
| **Negative-writer** | L3 | Near-miss passages that are on topic but non-answering | Output tokens |
| **Rewriter** | L4 | A hypothetical document rewritten from judged real evidence | Input + output tokens |
| **Router signal** | L5 | A one-token "topic familiarity" probe; spread of the generated documents | One short request |
| Reranker (optional) | L6 | A listwise permutation of the top-20 | Input + short output |
| Pseudo-labeller | C4 | Judge labels reused as LambdaMART training labels | None extra (cached) |

**What is new and what is not.** Section 4.3 states this precisely. In short:
- LLM-judged *positive* feedback for HyDE-style retrieval is prior work (ReDE-RF), and so is corpus-conditioned generation (ReDE-RF's HyDE_PRF, LameR, CSQE).
- Our claims are:
  - a judge-error-robust (query-anchored) update, with noisy-oracle break-even analysis;
  - escape-mode iterative judging for stuck queries;
  - negative feedback characterized by the number of relevant documents per query;
  - imagined near-miss negatives;
  - a cost-aware router that uses LLM signals, evaluated against a random router given the same LLM budget.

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
| **Depends entirely on the LLM's own knowledge** | If the LLM does not know the domain, the hypothetical document points in the wrong direction. On TREC-COVID, HyDE (59.3 nDCG@10) does *not* beat plain BM25 (59.5). With a 7B open LLM, HyDE falls *below* unsupervised Contriever on FiQA (21.6 vs 24.5) and NFCorpus (27.7 vs 31.7) (ReDE-RF, Table 1). | Ground the query in **real corpus documents** judged by the LLM, in embedding space (C1) and in text space (L4). |
| **Plain averaging is fragile to judge errors** | ReDE-RF averages the query with every document judged relevant, so a false positive counts as much as a true one. In our week-0 oracle with simulated errors, ReDE-RF's mean falls from 90.3 to 55.5 nDCG@10 on SciFact at 80% judge accuracy, below the hybrid ranking (70.1). | A **query-anchored, normalized update** (C1): 71.5 at the same accuracy (Section 9.9). |
| **Positive-only feedback ignores half of the judge's output** | ReDE-RF uses only the documents judged relevant. The documents judged *non-relevant* — often topically close "near misses" — are discarded. | **Negative feedback** (C1), whose value we tie to the number of relevant documents per query, and LLM-**imagined negatives** (L3). |
| **No answer when nothing relevant is found** | When the judge rejects every top-*k* document, ReDE-RF falls back to the query or a hypothetical document. Its authors list "keep assessing documents" as future work. | **Escape mode** (C1): push away from the rejected documents and judge the next unjudged ones, for up to *T* rounds. |
| **Hallucinated or off-topic generations** | The method assumes the encoder filters errors, but a badly off-topic sample still pulls the averaged vector away. | A small **aggregation ablation**: mean vs trimmed mean vs medoid vs dominant k-means cluster (C3). |
| **Expensive, and not every query needs it** | Generating 8 passages per query (up to 512 tokens each in the default code) is slow. LLM expansion is known to *hurt* strong retrievers on some queries (Weller et al., 2024). | A **three-way cost-aware router** with LLM signals and **adaptive judging depth** (L5). C5 reports API requests, input and output tokens, dollars and latency. |
| **Sensitive to LLM size** | On DL19, nDCG@10 drops from 61.3 with GPT-3 (175B) to 48.9 with FLAN-T5 (11B). | A size study with smaller and larger models than the 8B default, reached through the same or another API, as generator and as judge, plus a noisy-oracle curve that predicts the gain from judge accuracy (L1). |
| **Code no longer runs as-is** | The code targets OpenAI's legacy Completions API, and the paper used `text-davinci-003`, which OpenAI has since retired. | Rebuild the generator for current OpenAI-compatible hosted APIs, serving open models such as Llama-3.1-8B-Instruct (C0). |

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
- **Prompts:** a different instruction per dataset (for example, a scientific passage for SciFact, a counter-argument for ArguAna, a financial article passage for FiQA). The exact wording is in **Appendix A.1** of the paper and in the official `promptor.py`. We reuse it verbatim. The paper has **no NFCorpus prompt**, so we write one in the same style and document it (Section 9.1).

### 3.2 Base code repository

| Field | Details |
|---|---|
| **Repository** | <https://github.com/texttron/hyde> |
| **Size / activity** | Small research repository: 7 commits, roughly 580 stars and 41 forks at the time of writing |
| **Language** | Mostly Jupyter notebooks, with a small Python package |
| **Generator module** | <https://github.com/texttron/hyde/blob/main/src/hyde/generator.py> |
| **Prompt templates** | <https://github.com/texttron/hyde/blob/main/src/hyde/promptor.py> |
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
| Uses the legacy OpenAI Completions response format (reads `choices[].text` and `logprobs`) | Breaks with the current `openai` Python SDK | Rewrite the generator for the chat API of any OpenAI-compatible hosted provider (DeepInfra by default; OpenAI, Groq, OpenRouter and Gemini as presets), reached with an API key |
| Paper's model `text-davinci-003` has been retired | Original results cannot be regenerated with the same LLM | Re-run every baseline with the same modern open LLM; report the reproduction gap (RQ6) |
| Only a DL19 notebook is provided | BEIR results cannot be reproduced from the repo | Scripted BEIR runner using the official prompts, plus a new NFCorpus prompt |
| Depends on Pyserini (Java) and prebuilt FAISS indexes | Pyserini needs Java 21 and does not support Windows | **Pure-Python stack:** `bm25s` + our own RM3, Hugging Face Contriever with exact inner-product search, `ir_datasets`, `ir_measures`. Pyserini's published scores remain our reference numbers |
| DL19 needs the full MS MARCO passage index (8.8M passages) | By our estimate the flat Contriever index is ~27 GB (8.8M × 768 floats) | Drop DL19 and DBPedia; use four small and medium BEIR datasets |
| No caching of LLM outputs | Every rerun costs API money and time | Cache every generation and judgment to disk, keyed by the full request (provider, model, prompt, seed, parameters) |

### 3.3 Results reported in the base paper and in ReDE-RF

These are the numbers our reproduction and our methods will be compared against. **Important:** because the original LLM is retired, our own reproduced HyDE numbers (with a modern LLM) are the main reference point. The paper's numbers are reported for context.

**Web search — TREC DL19 / DL20 (HyDE paper)**

| System | DL19 MAP | DL19 nDCG@10 | DL19 R@1k | DL20 MAP | DL20 nDCG@10 | DL20 R@1k |
|---|---|---|---|---|---|---|
| BM25 | 30.1 | 50.6 | 75.0 | 28.6 | 48.0 | 78.6 |
| Contriever | 24.0 | 44.5 | 74.6 | 24.0 | 42.1 | 75.4 |
| **HyDE** | **41.8** | **61.3** | **88.0** | **38.2** | **57.9** | **84.4** |
| Contriever-FT (supervised reference) | 41.7 | 62.1 | 83.6 | 43.6 | 63.2 | 85.8 |

**Low-resource BEIR — nDCG@10 (HyDE paper)**

| System | SciFact | ArguAna | TREC-COVID | FiQA | DBPedia | TREC-NEWS |
|---|---|---|---|---|---|---|
| BM25 | 67.9 | 39.7 | **59.5** | 23.6 | 31.8 | 39.5 |
| Contriever | 64.9 | 37.9 | 27.3 | 24.5 | 29.2 | 34.8 |
| **HyDE** | **69.1** | **46.6** | 59.3 | **27.3** | **36.8** | **44.0** |
| Contriever-FT (supervised reference) | 67.7 | 44.6 | 59.6 | 32.9 | 41.3 | 42.8 |

**Low-resource BEIR — Recall@100 (HyDE paper)**

| System | SciFact | ArguAna | TREC-COVID | FiQA | DBPedia | TREC-NEWS |
|---|---|---|---|---|---|---|
| BM25 | 92.5 | 93.2 | 49.8 | 54.0 | 46.8 | 44.7 |
| Contriever | 92.6 | 90.1 | 17.2 | 56.2 | 45.3 | 42.3 |
| **HyDE** | 96.4 | 97.9 | 41.4 | 62.1 | 47.2 | 50.9 |

**Effect of LLM size — DL19 / DL20 nDCG@10 (HyDE paper, Contriever encoder)**

| Generator | DL19 | DL20 |
|---|---|---|
| FLAN-T5 (11B) | 48.9 | 52.9 |
| Cohere (52B) | 53.8 | 53.8 |
| InstructGPT (175B) | 61.3 | 57.9 |

**ReDE-RF on our four core datasets — nDCG@10 (ReDE-RF, Table 1; generator and judge: Mistral-7B-Instruct-v0.2)**

| System | SciFact | NFCorpus | FiQA | TREC-COVID |
|---|---|---|---|---|
| Contriever (no LLM) | 64.9 | 31.7 | 24.5 | 27.3 |
| HyDE (Mistral-7B) | 65.1 | 27.7 | 21.6 | 56.9 |
| ReDE-RF (fallback: Contriever) | 67.4 | 34.8 | 28.2 | 65.6 |
| ReDE-RF (fallback: HyDE_PRF) | 66.9 | 35.5 | 29.3 | 65.6 |

ReDE-RF judges the top-20 documents of a hybrid BM25 + Contriever ranking. It truncates each document to 128 tokens for the judge. Its judge ablation (Table 4) includes **Llama-3.1-8B-Instruct**, our main model, and **Llama-3.2-3B-Instruct**, a candidate for our size study. This gives us an external sanity check for our reimplementation.

**Four observations that shape this project:**

1. **TREC-COVID is already largely fixed by positive feedback.** HyDE ties BM25 there in the original paper, and ReDE-RF lifts it from 56.9 to 65.6. Our showcase is therefore not "fixing TREC-COVID". It is three other things:
   - the queries where positive feedback has nothing to work with (no document judged relevant);
   - robustness when the judge makes mistakes;
   - negative feedback on a collection with hundreds of relevant documents per query, where our week-0 results predict it helps most.
2. **A real judge loses much of the oracle headroom.** ReDE-RF's 67.4 on SciFact is below our own hybrid first stage (70.1) and far below what a perfect judge reaches (90.3, Section 9.9). The setups differ, but the gap shows that robustness to judge errors is the first thing to get right.
3. **With a small open LLM, HyDE can hurt.** On NFCorpus and FiQA, HyDE with a 7B model is *below* Contriever. Deciding *when* to spend LLM calls (L5) therefore matters as much as how.
4. **LLM size matters a lot.** Swapping to a smaller open model costs over 12 nDCG points on DL19. Grounding in real documents should make results less sensitive to model size; we test this with smaller and larger models than our 8B default, called through the same API layer (RQ5).

---

## 4. Related Work and Positioning

### 4.1 Directly related methods (baselines and inspiration)

| Method | What it does | Role in this project | Paper | Code |
|---|---|---|---|---|
| **HyDE** (Gao et al., ACL 2023) | LLM writes hypothetical documents; their embeddings are used to search the corpus | **Base project** | <https://arxiv.org/abs/2212.10496> | <https://github.com/texttron/hyde> |
| **ReDE-RF** (Jedidi et al., 2024) | LLM judges the top-20 *real* documents of a hybrid ranking (one output token each); the query vector is rebuilt from the documents judged relevant only; if none are relevant it falls back to Contriever or **HyDE_PRF** (HyDE with top-retrieved documents as context). Evaluated on DL19/20 and seven BEIR-style sets, including **all four of our core datasets**. Ablates judge size from 2B to 8x7B | **Closest prior work and main baseline.** We reimplement it from the paper (judge prompt in its Figure 2) and extend it with negative evidence and escape mode | <https://arxiv.org/abs/2410.21242> · PDF: <https://arxiv.org/pdf/2410.21242> · HF: <https://huggingface.co/papers/2410.21242> | **No public code** found at the time of writing |
| **ADORE** (Bigdeli et al., 2026) | Iterative query expansion: an LLM writes pseudo-passages, a retriever returns corpus documents, an assessor judges them, and the judgments tell the next round which terms to reinforce and which to **suppress** | Closest work on *iterative* judged feedback and on using negative evidence; it works in expansion-text space. Discussed, not reimplemented | <https://arxiv.org/abs/2606.13905> | — |
| **LameR** (Shen et al., 2023) | Gives the LLM the query *plus* BM25-retrieved candidates and asks for likely answers, which expand the query for BM25 | Prior corpus-conditioned generation; related to our text-space grounding (L4) | <https://arxiv.org/abs/2304.14233> | — |
| **Generative relevance feedback** (Mackie et al., SIGIR 2023) | Replaces pseudo-relevant documents with LLM-generated text as the feedback source for expansion | Background for "feedback from generated text" (HyDE, L3) | <https://arxiv.org/abs/2304.13157> | — |
| **Generative and pseudo-relevant feedback for sparse, dense and learned sparse retrieval** (Mackie et al., 2023) | Extends generative feedback to dense and learned sparse retrieval; combining generative and pseudo-relevant feedback improves recall | Background: generated vs corpus feedback is a known axis; we study it for *negatives* (L3) | <https://arxiv.org/abs/2305.07477> | — |
| **Dense PRF: successes and pitfalls** (Li et al., ACM TOIS 2023) | Vector pseudo-relevance feedback (VPRF) for dense retrievers; it works best when the original query keeps at least half the weight and feedback is shallow | Source of our **Contriever + VPRF** baseline (no LLM) and of our weighting defaults | <https://arxiv.org/abs/2108.11044> | — |
| **LLM-VPRF** (Li et al., 2025) | Vector PRF for LLM-based dense retrievers | Shows VPRF still helps with LLM embedders; related background | <https://arxiv.org/abs/2504.01448> | — |
| **Query2doc** (Wang et al., 2023) | LLM generates a pseudo-document that is appended to the query for BM25 | Optional sparse LLM-expansion baseline | <https://arxiv.org/abs/2303.07678> | Simple to reimplement |
| **CSQE** — Corpus-Steered Query Expansion (Lei et al., EACL 2024) | The LLM identifies relevant documents among the top-retrieved ones and extracts key sentences, which are combined with LLM-generated expansions | **Cited only, not run.** Porting it from OpenAI and BM25 is too costly for our scope; it is another instance of corpus-conditioned generation | <https://arxiv.org/abs/2402.18031> · ACL Anthology PDF: <https://aclanthology.org/2024.eacl-short.34.pdf> | <https://github.com/Yibin-Lei/CSQE> |
| **RM3** (relevance model 3) | Classic pseudo-relevance feedback: expansion terms estimated from top-k documents | Classic query-expansion baseline (no LLM); our own implementation on top of `bm25s` with Pyserini's defaults | Abdul-Jaleel et al., UMass at TREC 2004 | Built into Pyserini and PyTerrier; reimplemented in our repository |
| **Rocchio** (1971) | Moves the query vector toward relevant and away from non-relevant document vectors | The formula our core contribution applies in embedding space | Classic; see Manning et al., *Introduction to IR*, Ch. 9 | Implemented ourselves |
| **Contriever** (Izacard et al., 2021) | Unsupervised contrastive dense encoder | Encoder used by HyDE, ReDE-RF and us | <https://arxiv.org/abs/2112.09118> | <https://github.com/facebookresearch/contriever> · HF: `facebook/contriever` |

### 4.2 When expansion fails, and selective expansion

| Work | Why it matters here | Links |
|---|---|---|
| **When do Generative Query and Document Expansions Fail?** (Weller et al., EACL 2024) | Across many methods, retrievers and datasets, LLM-based expansion helps weaker retrievers but generally hurts stronger ones. This motivates per-query routing (L5) and a "no LLM" route | <https://arxiv.org/abs/2309.08541> |
| **A Framework for Selective Query Expansion** (Cronen-Townsend, Zhou & Croft, CIKM 2004) | Decides per query whether to apply expansion by comparing the clarity of the original and expanded queries. Selective expansion is **not new**; our router adds LLM signals, three routes and a cost-aware evaluation | <https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=481> (CIIR technical-report version, titled *A Language Modeling Framework for Selective Query Expansion*) |
| **Query Difficulty, Robustness, and Selective Application of Query Expansion** (Amati, Carpineto & Romano, ECIR 2004) | Uses query-difficulty predictors to decide when to apply expansion | ECIR 2004, LNCS 2997 |
| **Predicting Query Performance** (Cronen-Townsend et al., SIGIR 2002) and **pre-retrieval predictors** (He & Ounis, SPIRE 2004) | Source of the clarity score, SCQ and IDF-based features used by the router | See References 18–19 |

### 4.3 Positioning: what is already known and what we add

| Question | Status in prior work | What this project does |
|---|---|---|
| Does LLM-judged *positive* feedback fix HyDE on hard domains? | **Yes.** ReDE-RF reaches 65.6 vs 56.9 (HyDE) on TREC-COVID with Mistral-7B, and gains on FiQA, SciFact and NFCorpus | Reimplement it as our strongest baseline (S8); do not claim this result |
| How does judge size affect the gain? | Partly answered. ReDE-RF ablates judges from 2B to 8x7B | Add *why*: a noisy-oracle curve that maps judge accuracy (Cohen's κ vs qrels) to gain (L1, RQ5) |
| How sensitive is the feedback update to judge errors? | Not studied as far as we found. ReDE-RF varies the judge, not the update, and its plain mean gives every judged-relevant document full weight | A **query-anchored, normalized update** (C1). Week 0 (oracle with simulated errors): its break-even accuracy against the hybrid ranking is about 75–80% (SciFact) / 70% (NFCorpus), vs about 90% / 80% for ReDE-RF's mean |
| Can generation be conditioned on the corpus? | **Yes.** ReDE-RF's HyDE_PRF, LameR, CSQE and ADORE all do this | L4 is presented as a **controlled comparison** of text-space vs embedding-space grounding under one judge and one cache, not as a new method |
| Do LLM-judged *negatives* help dense retrieval? | Not studied for embedding-space feedback as far as we found. Classic Rocchio negatives give small gains; ADORE suppresses terms in text space | **Negative feedback** (C1) characterized by relevant documents per query, with an oracle upper bound (L1). Week 0: about +0.2 on SciFact, +3 on NFCorpus; orthogonal ≈ plain, so orthogonal is an ablation |
| What if no top-*k* document is relevant? | ReDE-RF falls back and lists continued assessment as future work; ADORE iterates every query in text space | **Escape mode** (C1): embedding-space push-away triggered only for stuck queries, reported on that subset. Week 0 (perfect judge): stuck queries 7.1 → 36.7–40.0 (SciFact), 0.5 → 10–11 (NFCorpus) |
| Must negatives come from the corpus? | We found no prior inference-time use of LLM-*imagined* near-miss negatives. We will re-check during the week-1 literature pass | **L3** compares imagined vs corpus negatives, including a judge-free variant |
| When should the LLM be called at all? | Selective expansion is classic (2004); Weller et al. show expansion often hurts | **L5**: three routes, LLM familiarity probe, adaptive judging depth, evaluated against a random router at equal budget |

### 4.4 Supporting work

| Work | Why it matters here | Links |
|---|---|---|
| **BEIR benchmark** (Thakur et al., 2021) | Source of our zero-shot evaluation datasets | Paper: <https://arxiv.org/abs/2104.08663> · Code: <https://github.com/beir-cellar/beir> |
| **UMBRELA** (Upadhyay et al., 2024) | Open-source LLM relevance assessor (graded 0–3 labels). ReDE-RF's feedback prompt is adapted from the same line of work. Used for our judge prompt design and graded variant | Paper: <https://arxiv.org/abs/2406.06519> · Code: <https://github.com/castorini/umbrela> |
| **Does UMBRELA Work on Other LLMs?** (Farzi et al., SIGIR 2025) | Shows how LLM-judge quality changes across open LLMs — relevant when we use a small open model as the judge | <https://arxiv.org/abs/2507.09483> |
| **Benchmarking LLM-based Relevance Judgment Methods** (2025) | Reports that LLM judges can be more lenient than humans and biased toward LLM-based rankers — a caveat we respect by evaluating only against human qrels | <https://arxiv.org/abs/2504.12558> |
| **RankGPT** (Sun et al., EMNLP 2023) | LLM listwise reranking; template for the optional L6 reranker | Paper: <https://arxiv.org/abs/2304.09542> · Code: <https://github.com/sunnweiwei/RankGPT> |
| **RankLLM / RankZephyr** (Pradeep et al., 2023) | Open-source LLM rerankers; alternative for L6 | Paper: <https://arxiv.org/abs/2312.02724> · Code: <https://github.com/castorini/rank_llm> |
| **LLM4IR Survey** | Curated paper list on LLMs for IR (query rewriting, retrieval, reranking) | <https://github.com/RUC-NLPIR/LLM4IR-Survey> |
| **Query Expansion in the Age of PLMs and LLMs** (survey, 2025) | Taxonomy of query-expansion methods, including HyDE, Query2doc and CSQE | Paper: <https://arxiv.org/abs/2509.07794> · Paper list: <https://github.com/lmh0921/QueryExpansion-PLM-LLM-Survey-paperList> |

---

## 5. Proposed Contributions (What We Add)

C-numbers are the core pipeline contributions and L-numbers are the LLM add-ons. Priorities follow MoSCoW: **Must** is needed for a complete project, **Should** is planned, **Could** is done if time allows, and **Stretch** is optional.

| ID | Contribution | LLM role | Priority | Scope decision |
|---|---|---|---|---|
| C0 | Modernize the code; reproduce BM25, RM3, Contriever, VPRF, hybrid, HyDE, ReDE-RF | Generator, judge | Must | Pure-Python stack; 4 datasets |
| L1 | Oracle and noisy-oracle feedback; judge accuracy (κ) | Judge (evaluated) | **Must, first** | Costs no LLM time. **Done for SciFact and NFCorpus in week 0**; FiQA and TREC-COVID in week 2 |
| **C1** | **Robust, complete LLM-judged feedback:** (1) query-anchored normalized Rocchio, (2) **escape mode** for stuck queries, (3) negative feedback tied to relevant documents per query; orthogonal negatives, soft and confident labels as ablations | Judge | **Must (core)** | Framing set by the week-0 oracle results |
| L3 | LLM-imagined near-miss negatives vs corpus negatives | Negative-writer | Should | New |
| L4 | Text-space grounded regeneration vs embedding-space Rocchio | Rewriter | Should | A controlled comparison, not a new method |
| L5 | LLM-aware three-way cost-aware router + adaptive judging depth | Router signal | Should | **Replaces v1's C2** |
| C3 | HyDE aggregation ablation: mean vs trimmed mean vs medoid vs dominant cluster | — | Could | **Demoted** from a contribution to an ablation |
| C4 | Hybrid RRF first stage (Must); vector-index table (Could, 1 day); minimal LambdaMART (Could, late) | Pseudo-labeller | Mixed | LTR uses the label-leakage rule (Section 6.8) |
| C5 | Cost study: API requests, input and output tokens, dollars, latency | — | Must | Input tokens are counted, not just output tokens |
| C6 | Minimal Gradio demo | All roles shown | Should | Kept minimal |
| L6 | Listwise LLM reranker on the top-20 | Reranker | Stretch | Only if ahead of schedule |
| — | CSQE baseline | — | Dropped | Cited only (Section 4.1) |

### C0 — Modernize the codebase and reproduce baselines

**Goal:** a clean, runnable, reproducible pipeline before adding anything new.

- **LLM layer** (`llm.py`):
  - A chat client for any OpenAI-compatible **hosted API**, with provider presets (DeepInfra by default; OpenAI, Groq, OpenRouter, Gemini), concurrent requests, a requests-per-minute cap, and retries with backoff.
  - The API key is read from an environment variable or a git-ignored `.env` file. It is never stored in the config, the cache or the logs.
  - An API judge that reads P("1") from the answer token's log-probabilities when the provider returns them, and otherwise falls back to a hard 0/1 label.
  - Every request records input tokens, output tokens, latency and dollar cost for C5.
- **Disk cache** for every LLM call, keyed by the full request (provider, model, prompt, seed, parameters). Every experiment can be rerun for free, and the cache is the exact record of what the provider returned.
- **Data and retrieval in pure Python:** `ir_datasets` for corpora, queries and qrels; `bm25s` (Lucene-style BM25, k1 = 0.9, b = 0.4) with our own RM3 (10 feedback documents, 10 terms, original-query weight 0.5, as in Pyserini); Contriever through `transformers` with mean pooling and exact inner-product search; RRF for hybrid retrieval.
- **Prompts:** HyDE prompts copied verbatim from the official `promptor.py`, plus a new NFCorpus prompt in the same style.
- **Reproduce** BM25, BM25 + RM3, Contriever, Contriever + VPRF, hybrid RRF, HyDE and ReDE-RF on every core dataset with the *same* LLM.
- **Report the reproduction gap** against the HyDE paper and against ReDE-RF's Table 1 (RQ6). With a retired LLM and a different open model, a gap is expected and is a finding in itself.

### L1 — Oracle and noisy-oracle feedback (headroom before any API spending)

**Idea.** Run the exact C1 pipeline with the **human qrels as the judge**. This costs no LLM calls and answers two questions before any money is spent on the API:

1. **Headroom.** Sweep γ ∈ {0, 0.1, 0.25, 0.5}, plain vs orthogonal negatives, and feedback depth k ∈ {10, 20}. If even perfect negatives do not improve over γ = 0, the core contribution is re-centred on escape mode and on L3/L4 (decision gate G1, Section 11).
2. **Required judge accuracy.** Flip a fraction p ∈ {0, 0.1, 0.2, 0.3, 0.4} of the oracle labels (deterministically per query–document pair) and plot nDCG@10 against p. Overlay the real LLM judge's accuracy (Cohen's κ against the qrels, plus precision and recall of the "relevant" label) for each dataset and model size.

Documents in the top-*k* without a qrel are treated as non-relevant by default, with "skip" as a sensitivity check. This matters on TREC-COVID, where pooled judgments are incomplete.

**Status (week 0, Section 9.9).** Gate G1 passed. A perfect judge adds +20 nDCG@10 on SciFact and +16 to +20 on NFCorpus over the hybrid ranking. The negative term is dataset-dependent, and orthogonal and plain negatives perform about the same. The noisy-oracle curves already separate the update rules: ReDE-RF's plain mean collapses much faster with judge errors than the query-anchored update. Two caveats follow from this, and both shape the plan:
- The symmetric flip model is a simplification. Real LLM judges err mostly on topical near-misses, so in week 3 we also measure the judge's confusion matrix and rerun the curves with asymmetric false-positive and false-negative rates.
- The escape and γ > 0 numbers report the best γ on the test queries. They measure headroom; they are not tuned results.

### C1 — Robust, complete LLM-judged feedback (core contribution)

**Idea.** Use the LLM as a *relevance judge* on real documents, then update the query in embedding space. The contribution has three parts, in order of importance; the exact formulas are in Section 6.

1. **A query-anchored, normalized update that is robust to judge errors.** ReDE-RF averages the raw query vector with every document judged relevant. The query's weight therefore shrinks as 1/(1+|R|), and every false positive counts as much as a true positive. Our Rocchio update normalizes each component and keeps the query as a fixed anchor (weight α against β for the evidence centroid). A few wrong judgments therefore move the vector only part of the way.
2. **Escape mode for stuck queries.** When nothing in the top-*k* is judged relevant, push away from what was rejected and judge the next unjudged documents, for up to *T* rounds.
3. **Negative feedback where it pays.** The value of the γ term depends on how many relevant documents a query has. With about one relevant document per query (SciFact), the top-*k* holds almost nothing to learn from beyond the positive. With dozens (NFCorpus) or hundreds (TREC-COVID), the near-miss structure is richer. We test this across the four datasets instead of claiming a uniform gain.

Orthogonal negatives (Section 6.2) are kept as an **ablation**: in week 0 they did not differ consistently from plain negatives.

**Algorithm (one query).**

```
Input: query q, starting vector v0 (query or HyDE vector), encoder f, dense index D,
       first-stage ranking L (hybrid BM25 + Contriever), LLM judge J,
       depth k, rounds T, threshold τ
1. C ← top-k of L;  Judged ← {}
2. for t = 1..T:
       for d in C:  p_d ← P_J("1" | q, d)          # one API request per document (1 output token), concurrent
       Judged ← Judged ∪ {(d, p_d) : d ∈ C}
       R  ← {d : p_d ≥ τ};  NR ← {d : p_d < τ}
       if some p_d ≥ τ_esc: break                   # τ_esc ≥ τ; τ_esc = τ in week 0 (Section 6.3)
       # Escape mode (T > 1): the query is stuck
       v_push ← unit(α·q̂ − γ·n(NR))                # push away from what was rejected
       C ← top-k of D for v_push, excluding Judged  # the next unjudged documents
3. if R = ∅: v' ← fallback (HyDE vector, as in ReDE-RF)
   else:     v' ← α·q̂ + β·p̂(R) − γ·n(NR) [+ δ·ĥ]   # query-anchored, normalized components
4. Search D with v'
Output: final ranked list, plus the judgment trace (rounds used, round of first relevant document)
```

Here q̂ is the normalized query vector, p̂(R) the normalized centroid of the judged-relevant documents, n(NR) the normalized centroid of the judged non-relevant documents (projected orthogonally in the ablation), and ĥ the normalized centroid of the HyDE documents.

**Variants to evaluate.** All variants reuse one cached set of judgments. Only the vector arithmetic differs, so most variants cost no extra LLM time.

| Variant | Setting | Purpose |
|---|---|---|
| ReDE-RF (reimplemented) | Positives only, plain mean of the query and relevant-document vectors, fallback | Closest prior work (S8) |
| G-HyDE-Pos | Query-anchored, normalized components, γ = 0 | Isolates the effect of the update rule |
| **G-HyDE** | G-HyDE-Pos + plain negatives, γ > 0 | **Main method, single round** |
| **G-HyDE-Escape** | G-HyDE + escape mode, T ∈ {2, 3} | **Main method, full** |
| G-HyDE-Ortho | Orthogonal instead of plain negatives | Ablation (no consistent difference in week 0) |
| G-HyDE-Soft | Weights = P(relevant) for R and 1 − P for NR | Uses judge confidence |
| G-HyDE-Conf | A document enters NR only if P ≤ τ_neg (for example 0.1) | Guards against noisy negatives |
| G-HyDE-Hybrid | δ > 0 | Keeps HyDE documents as extra positive evidence |
| G-HyDE-Graded (optional) | UMBRELA-style 0–3 labels as weights | Graded vs binary relevance |

**Hypotheses** (week-0 oracle evidence in brackets).
- *H1a. Robustness.* With a real LLM judge, the query-anchored update beats ReDE-RF's plain mean, and the margin grows as judge accuracy falls. [Oracle, 80% accuracy: 71.5 vs 55.5 on SciFact, 38.1 vs 35.3 on NFCorpus.] With a perfect judge and many relevant documents, the plain mean can be slightly better (NFCorpus, γ = 0: 50.1 vs 48.7); the γ term closes that gap (51.7–51.9).
- *H1b. Escape.* Escape mode helps on the stuck subset, at a modest judging cost. [Perfect judge: SciFact 7.1 → 36.7–40.0, NFCorpus 0.5 → 10–11, at 18–43% more judgments.] It needs a judge that rarely raises false alarms (Section 6.3).
- *H1c. Negatives.* The gain from γ > 0 grows with the number of relevant documents per query. [Perfect judge: +0.2 on SciFact (~1 per query), +3 on NFCorpus (dozens).] We predict a small effect on FiQA (few per query) and the largest on TREC-COVID (hundreds).
- *H1d.* Orthogonal and plain negatives perform the same within noise. [Week 0: no consistent difference.]

### L3 — LLM-imagined near-miss negatives

**Idea.** Ask the LLM for passages that are **on the same topic and use similar words but do not answer the query** (for example, a related but different claim). Embed them and use them in the γ term, either instead of or together with corpus negatives.

- **HyDE + imagined negatives** needs *no judge at all*. It is the cheapest way to use negative evidence, at the cost of 1–2 extra short generations per query.
- **G-HyDE-Escape + imagined negatives** combines both sources of negatives.
- **Research question (RQ2):** do negatives have to come from the corpus? The two failure modes differ. Corpus negatives can be mislabelled positives (judge errors). Imagined negatives can miss the real confusers in the collection.

### L4 — Text-space grounding (grounded regeneration)

**Idea.** The LLM rewrites its hypothetical document using the **judged-relevant documents as evidence**. Optionally, the judged-non-relevant ones are shown as content to avoid. The rewritten passage is encoded as a new HyDE vector.

- Compare three settings: grounding in **embedding space** (C1 Rocchio), in **text space** (regeneration), and **both** (the regenerated passage as the δ term of C1).
- **Positioning:** this is a controlled comparison, not a new method. ReDE-RF's HyDE_PRF, LameR, CSQE and ADORE all condition generation on the corpus. What we add is a comparison under one judge, one cache and one cost model, so the text-vs-embedding question is answered cleanly (RQ3).

### L5 — LLM-aware, cost-aware router (replaces v1's C2)

**Idea.** Not every query needs the LLM, and HyDE with a small model can hurt (NFCorpus, FiQA). A router sends each query down one of **three routes**:

| Route | Pipeline | LLM cost |
|---|---|---|
| 0 | Hybrid BM25 + Contriever only | None |
| 1 | HyDE | Generation (output-heavy) |
| 2 | Full Grounded HyDE (G-HyDE-Escape) | Generation + judging |

The decision is made in **two stages**, so each stage only uses signals that are already paid for:

- **Stage A (before any generation): route 0 vs LLM.**
  - Classic query-performance-prediction features: query length, max/avg/min IDF, SCQ, BM25 score spread between ranks 1 and 10, BM25–Contriever top-10 overlap.
  - An **LLM familiarity probe**: one short request in which the LLM rates how much it knows about the query's topic (0–3). The feature is the expected rating, computed from the digit log-probabilities, or the stated digit when the provider returns no log-probabilities.
- **Stage B (after HyDE generation): route 1 vs route 2.** Uses the spread among the *N* hypothetical-document embeddings and the overlap between the HyDE top-10 and the hybrid top-10.

**Labels and models.**
- Each training query is labelled with the route that maximizes *nDCG@10 − λ·cost*. Sweeping λ traces an effectiveness–cost curve.
- Models: Multinomial / Gaussian Naive Bayes and logistic regression (course material), with gradient-boosted trees as a stronger reference.
- Validation is leave-one-dataset-out.

**Adaptive judging depth.** Within route 2, judge in blocks of 5 by rank and stop once *m* documents (for example 3) have P(relevant) ≥ 0.9. Report the average number of judged documents per query.

**Evaluation** (see Section 6.5): an nDCG@10 vs %-LLM-calls curve, compared against a **random router at equal LLM budget**, always-expand, never-expand and an oracle router. Accuracy and F1 alone are not enough.

### C3 — Clustering hypothetical documents (ablation)

The *N* = 8 hypothetical documents per query are aggregated in four ways, reported as one ablation table:

1. **Mean** (HyDE default, including the query vector).
2. **Trimmed mean:** drop the 2 documents farthest from the mean.
3. **Medoid:** the generated document closest to all the others.
4. **Dominant cluster:** k-means with k = 2 and a silhouette check; keep the larger cluster's centroid.

With only 8 points, silhouette scores are unstable. Modern models also produce near-duplicate samples at temperature 0.7, and BEIR queries are rarely ambiguous. We therefore expect small effects, so this is an ablation, not a headline contribution. It still covers the course's clustering outcome. Per-cluster retrieval for ambiguous queries is out of scope.

### C4 — Hybrid retrieval, vector search and learning-to-rank

- **Hybrid retrieval (Must):** fuse BM25 and Contriever rankings with RRF (k = 60). This is ReDE-RF's first stage, our route 0, and the default initial ranking for C1.
- **Vector-index table (Could, one day):** FAISS Flat (exact) vs IVF (inverted file built by k-means; links back to clustering) vs HNSW (graph-based) on TREC-COVID, the largest corpus at 171K documents. Report recall@100 relative to exact search and latency per query, for a few `nprobe` / `efSearch` settings. Our main experiments use exact search; this table only covers the course's vector-search outcome.
- **Learning-to-rank (Could, late, minimal):** a LightGBM LambdaMART over the hybrid top-100 per query. Features: BM25 score, Contriever score, HyDE similarity, G-HyDE similarity, ranks and document length.
  - Training regime (a): the LLM judge's pseudo-labels, which is fully label-free.
  - Training regime (b): human qrels with leave-one-dataset-out.
  - **The judge probability is a feature only in regime (b)** (label-leakage rule, Section 6.8).
  - Any run using target-dataset human labels is reported as a *supervised reference*, not a zero-shot result.

### C5 — Efficiency and cost analysis

For every system, we report:

- **API requests** per query.
- **Input tokens** and **output tokens** per query, separately, taken from the API's usage fields.
- **Dollar cost** per query and per run, from the provider's per-million-token prices in the config.
- **Wall-clock latency** per query and per stage (generation, judging, CPU encoding, search). Note that API latency depends on the provider and its rate limits, not only on the method.
- Effectiveness vs cost plots: nDCG@10 against dollars, against total tokens and against latency.

**Why input tokens matter.** Judging the top-20 costs about 5K input tokens per query and almost no output. HyDE costs about 1.6K output tokens per query. Output tokens are priced several times higher than input tokens (5× for the reference price in Section 9.3). So at that price, judging all queries (about $0.70) is still cheaper than one HyDE seed (about $1.10). Saying "one output token" alone would understate the judging cost, so C5 reports all of these numbers.

### C6 — Interactive demo (minimal)

A small Gradio page over SciFact that shows, for a typed query:

1. The BM25 / hybrid baseline results.
2. The hypothetical documents the LLM generated (and any imagined negatives).
3. The LLM's P(relevant) for each judged document, and the escape rounds if any.
4. The router's decision and the familiarity probe's score.
5. The final Grounded HyDE ranking side by side with BM25 and HyDE.

The demo reads from the experiment caches where possible, so it stays responsive on the laptop.

### L6 (stretch) — Listwise LLM reranker

Rerank the top-20 of the best first-stage system with RankGPT-style sliding-window prompting, using the same API model. Question: **do first-stage gains survive reranking**, or does a reranker erase the difference between HyDE, ReDE-RF and G-HyDE? This runs only if we are ahead of schedule.

---

## 6. Technical Design Notes

### 6.1 Embedding normalization

Unsupervised Contriever uses **mean pooling without normalization** and scores by **dot product**. Query and document vectors therefore have different norms, and a raw Rocchio sum lets the longest vector dominate, which makes α, β and γ meaningless. We therefore **L2-normalize each component before mixing**: each document vector is normalized before averaging, and each centroid is normalized again:

$$
\hat{x} = \frac{x}{\lVert x \rVert}, \qquad
\hat{p} = \widehat{\textstyle\sum_{d \in R} w_d\, \hat{f}(d)}, \qquad
\hat{n} = \widehat{\textstyle\sum_{d \in NR} w_d\, \hat{f}(d)}
$$

with $w_d = 1$ (hard labels) or $w_d = P(\text{rel})$ for $R$ and $1 - P(\text{rel})$ for $NR$ (soft labels). Normalizing the *final* vector does not change an inner-product ranking. We still normalize it so that escape-mode rounds start from a vector of comparable scale. The ReDE-RF reimplementation keeps its original *unnormalized* mean, so that the normalization effect is measured separately (G-HyDE-Pos vs ReDE-RF).

**Why the query anchor makes the update robust.** The two update rules treat the judged documents differently:

$$
v_{\text{ReDE-RF}} = \frac{1}{1+|R|}\Big[f(q) + \textstyle\sum_{d \in R} f(d)\Big]
\qquad\text{vs}\qquad
v' = \alpha\,\hat{q} + \beta\,\hat{p} - \gamma\,\hat{n}
$$

- In ReDE-RF's mean, the query's share falls as $1/(1+|R|)$, and a false positive gets exactly the weight of a true one. One wrong judgment among two "relevant" documents moves a third of the vector to an off-topic document.
- In $v'$, the query keeps weight α against β for the *whole* evidence centroid. A false positive can only bend $\hat{p}$, and $\hat{p}$ is diluted by the true positives.

The week-0 noisy-oracle runs show the consequence (Section 9.9). At 80% judge accuracy, ReDE-RF's mean drops to 55.5 on SciFact, while the anchored update keeps 71.5, above the hybrid ranking. The price shows up with a perfect judge and many relevant documents: on NFCorpus, γ = 0 gives 48.7 vs 50.1 for the mean, a gap that the negative term more than closes (51.7–51.9).

### 6.2 Orthogonal negatives (ablation)

*Status: in the week-0 oracle runs, orthogonal and plain negatives did not differ consistently (for example, NFCorpus γ = 0.5: 51.9 vs 51.7). The main method therefore uses plain negatives, and the orthogonal projection is an ablation.*

Top-ranked non-relevant documents usually share the query's topic with the relevant ones. Subtracting $\hat{n}$ therefore also subtracts the shared topic direction. We remove that component first:

$$
n_\perp = \hat{n} - (\hat{n} \cdot \hat{p})\,\hat{p}
$$

The implementation also removes the query direction, using Gram–Schmidt over $\{\hat{q}, \hat{p}\}$. When no document is relevant (escape mode), only $\hat{q}$ is removed. $n_\perp$ is **not** re-normalized: its length equals the sine of the angle between the negatives and the positive evidence. A negative centroid that looks almost like the positives therefore pushes only weakly. In the ablation the update is

$$
v' = \alpha\,\hat{q} + \beta\,\hat{p} - \gamma\, n_\perp \; [+\, \delta\,\hat{h}]
$$

and the main method uses $\hat{n}$ in place of $n_\perp$. Unit tests in the repository confirm that $n_\perp \cdot \hat{p} = 0$, and that γ = 0 gives back the positive-only vector.

```python
import numpy as np

def unit(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v / n if n > eps else v

def centroid(vecs, weights=None):
    x = np.asarray(vecs, dtype=np.float64)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)    # normalize each document first
    w = np.ones(len(x)) if weights is None else np.asarray(weights)
    return unit((w[:, None] * x).sum(0) / w.sum())

def grounded_hyde_vector(q_vec, rel_vecs, nonrel_vecs, hyde_vecs=None,
                         alpha=1.0, beta=0.75, gamma=0.15, delta=0.0, ortho=False):
    """Query-anchored Rocchio with normalized components; ortho=True is the ablation."""
    q = unit(q_vec)
    v = alpha * q
    p = centroid(rel_vecs) if len(rel_vecs) else None
    if p is not None:
        v += beta * p
    if hyde_vecs is not None and len(hyde_vecs) and delta:
        v += delta * centroid(hyde_vecs)
    if len(nonrel_vecs) and gamma:
        n = centroid(nonrel_vecs)
        if ortho:                                        # Gram-Schmidt over {q, p}
            for a in ([q] if p is None else [q, unit(p - (p @ q) * q)]):
                n = n - (n @ a) * a
        v -= gamma * n
    return unit(v)
```

This is a simplified sketch; the repository version (`feedback/rocchio.py`) handles soft weights and degenerate cases.

### 6.3 Escape mode

- **Trigger:** the query is *stuck*: no document in the current round reaches the escape threshold τ_esc. In week 0, τ_esc = τ = 0.5.
- **Step:** $v_{\text{push}} = \text{unit}(\alpha\,\hat{q} - \gamma\, n)$. Here the negative centroid is projected orthogonal to $\hat{q}$ by default: with no positives, a plain push would subtract the query's own topic. Retrieve the top-*k* documents for $v_{\text{push}}$, **excluding every document already judged**, and judge them. With γ = 0 this reduces to "judge the next *k* documents of the query's own ranking". That is a useful ablation, because it separates the push from simply judging deeper. In week 0 the two were close: on SciFact, 93.1 with γ = 0 vs 93.5 with γ = 0.25.
- **Stop:** as soon as a document reaches τ_esc, or after *T* rounds (T ∈ {2, 3}). Then apply the normal update with all accumulated judgments. If nothing relevant was found at all, fall back to the HyDE vector, as ReDE-RF does.
- **Cost:** with a perfect judge, three rounds cost 18% more judgments on SciFact (23.5 per query at k = 20) and 43% more on NFCorpus (28.6). At a *fixed* judging budget the picture is mixed:
  - On SciFact, escape with k = 10 (12.1 judged per query, 90.7) beats a single round with k = 20 (20 judged, 90.2).
  - On NFCorpus it does not (47.4 with 15.3 judged vs 48.7 with 20 judged).
  
  We therefore report escape against single-round judging at equal judging budget, not only at equal k.
- **Escape needs a precise trigger.** Under the symmetric noise model, the escape gain disappears at 90% judge accuracy (SciFact 78.9 → 78.5, NFCorpus 43.3 → 43.4). A stuck query's top-20 holds 20 non-relevant documents, and with a 10% flip rate at least one of them is wrongly judged relevant about 88% of the time (1 − 0.9²⁰). That false alarm ends the search early. Two planned fixes:
  - a stricter trigger, τ_esc ∈ {0.5, 0.8, 0.9} on the judge's P(relevant);
  - tracking how often the real LLM judge raises false alarms on stuck queries (its false-positive rate), which week 3 measures directly.
- **Reporting:** results on all queries **and on the stuck subset** (no relevant document in round 1), plus the extra judgments spent.

### 6.4 Judging

- **Soft labels from log-probabilities.** The prompt asks for a single digit (1 = relevant, 0 = not). The judge sends one API request per document at temperature 0, with one output token and the top log-probabilities. From the log-probabilities of "1" and "0" it computes $P(\text{rel}) = \text{softmax}(\ell_1, \ell_0)_1$. Judging runs **once**, not per seed.
- **Hard labels when the provider returns no log-probabilities.** Groq rejects them, for example, and they are not documented for gpt-6-luna. The judge then reads a hard 0/1 from the answer text, and the soft variant (G-HyDE-Soft) collapses to the hard one. `scripts/smoke_llm.py --probe` checks what a provider accepts before any run. The default provider (DeepInfra, Llama-3.1-8B-Instruct) returns log-probabilities, so soft judging works there.
- **Prompt:** binary, in the style of UMBRELA and ReDE-RF, with a per-dataset definition of relevance (for example, "contains scientific evidence that supports or refutes the claim" for SciFact).
- **Input:** documents truncated to about 100 words (about the 128 tokens ReDE-RF keeps); feedback depth k = 20 by default (k = 10 in the ablation).
- **Threshold:** τ = 0.5 for hard labels; τ_neg for G-HyDE-Conf.
- **Accuracy:** Cohen's κ, precision and recall of the relevant label against the qrels on judged pairs. For datasets with graded qrels (NFCorpus, TREC-COVID), any grade ≥ 1 counts as relevant.
- **Reasoning models** run with reasoning switched off (gpt-6-luna with `reasoning_effort: none`), so that the answer token comes first and costs stay comparable.
- **Local judge for tests only.** A local Hugging Face judge (Qwen2.5-0.5B-Instruct on the CPU) reads exact logits. It exists only to test the pipeline without an API key; no reported result uses it.

### 6.5 Router evaluation protocol

- **Curve, not a single point.** Sweep the router's decision threshold (or λ) and plot nDCG@10 against the percentage of queries sent to an LLM route. Also plot it against total LLM tokens.
- **Baselines on the same axes:**
  - a **random router at equal LLM budget**, the main comparison;
  - never-expand (route 0 everywhere);
  - always-HyDE;
  - always-G-HyDE;
  - an **oracle router** that picks the best route per query.
- **Generalization:** leave-one-dataset-out (train on three datasets, test on the fourth). With only four datasets the classifier could collapse to the majority route. The curve against the random router makes that visible instead of hiding it behind accuracy.

### 6.6 Tuning protocol

- Hyperparameters (α, β, γ, δ, k, T, τ) are tuned **once** on the **SciFact train** split and then frozen for every test dataset.
- Because this makes SciFact partly in-domain, **SciFact results with tuned weights are marked †**.
- Every table also reports the **untuned classic defaults (α, β, γ) = (1, 0.75, 0.15)**, so the zero-shot claim does not depend on tuning.
- Li et al. (TOIS) found that dense PRF works best when the original query keeps at least half the weight and feedback is shallow. Our search grid respects this.

### 6.7 Seeds and determinism

- **Three seeds only for sampled generation:** HyDE (temperature 0.7), imagined negatives (L3) and regeneration (L4).
- **One run for the other stages:** judging and the familiarity probe (temperature 0), retrieval, RRF and Rocchio.
- **Hosted APIs are not guaranteed to be deterministic,** even at temperature 0 or with a fixed seed: batching and hardware differ from call to call. The cache is therefore the record of what was generated. Every LLM output is cached under the full request, *including the seed*, so a rerun reproduces exactly the same numbers. The released cache lets others reproduce them without calling the API. Providers that reject a `seed` parameter still get the seed in the cache key.

### 6.8 Learning-to-rank label-leakage rule

If LambdaMART is trained on **judge pseudo-labels**, the **judge probability must not be a feature**. Otherwise the model only learns to copy its label source, and its offline scores look better than its real ranking quality. The judge probability is allowed as a feature only when training on human qrels from *other* datasets (leave-one-dataset-out).

### 6.9 Cost accounting

- Every API request logs input tokens and output tokens (from the response's usage fields), latency, and dollar cost (from `price_per_million` in the config).
- `run_hyde.py` and `run_grounded.py` print the measured totals. Costs are reported per query, per stage and per run; they are measured, not estimated.
- Cached calls keep their recorded usage and cost, so a rerun reports the cost of a cold run. Latency is reported from the first, uncached run.
- Each results file records the provider and the exact model id, because prices and models change over time.

### 6.10 Statistical testing

- Paired two-sided t-test, with Wilcoxon signed-rank as a check, on per-query nDCG@10.
- Comparisons: against HyDE, against our ReDE-RF reimplementation, γ > 0 vs γ = 0, and escape vs single round (all queries and the stuck subset).
- Holm–Bonferroni correction for multiple comparisons; significance level p < 0.05.
- TREC-COVID has only 50 queries, so its per-dataset tests have little power. We also test **pooled over all 1,321 queries** of the four core datasets.

---

## 7. System Architecture

```mermaid
flowchart TD
    Q[User query] --> H[Hybrid first stage<br/>BM25 + Contriever via RRF - C4]
    H --> RA{"Router stage A - L5<br/>QPP features + LLM familiarity probe"}
    RA -- "route 0: no LLM" --> OUT
    RA -- "LLM likely to help" --> GEN[LLM generator<br/>N hypothetical documents - C0]
    GEN --> AGG["Aggregate HyDE vectors<br/>mean / trimmed mean / medoid - C3 ablation"]
    GEN --> NEG[LLM negative-writer<br/>near-miss passages - L3]
    AGG --> RB{"Router stage B - L5<br/>HyDE spread, HyDE vs hybrid overlap"}
    RB -- "route 1: HyDE only" --> R2
    RB -- "route 2: full G-HyDE" --> J["LLM judge on top-k real documents<br/>P of relevant, adaptive depth - C1 / L5"]
    J --> ANY{Any document<br/>judged relevant?}
    ANY -- "no, rounds left" --> ESC["Escape mode - C1<br/>push away from judged non-relevant documents,<br/>retrieve the next unjudged documents"]
    ESC --> J
    ANY -- "no, T rounds used" --> FB[Fallback: HyDE vector]
    ANY -- "yes" --> ROC["Query-anchored Rocchio, normalized components<br/>v' = αq + βp − γn - C1"]
    NEG --> ROC
    ANY -- "yes" --> REGEN[LLM rewriter<br/>grounded regeneration - L4]
    REGEN --> ROC
    ROC --> R2[Final dense retrieval<br/>exact inner product]
    FB --> R2
    R2 --> RR["Optional: listwise LLM reranker - L6<br/>or minimal LambdaMART - C4"]
    RR --> OUT[Final ranked list]
    OUT --> EVAL["Evaluation vs human qrels: nDCG@10, AP, R@100, Bpref<br/>+ API requests, tokens, dollars, latency - C5"]
    OUT --> DEMO[Gradio demo - C6]
```

In experiments, each box runs as a separate **stage over all queries**, with its outputs cached:
- Contriever encoding runs once per corpus on the CPU.
- The LLM stages send their API requests concurrently, within the provider's rate limit.
- Every later configuration reads the cached judgments and generations instead of calling the API again.

The per-query flow above is how the demo and the router compose the cached stages.

---

## 8. Mapping to Course Outcomes and Lectures

### 8.1 Required course outcomes

| Course outcome | Where it is covered in this project |
|---|---|
| **Outcome 1:** Apply relevance feedback, query expansion, text classification and clustering to improve retrieval effectiveness | **Relevance feedback:** query-anchored LLM-judged Rocchio with negatives and escape mode (C1); oracle feedback (L1); RM3 and vector PRF baselines. **Query expansion:** HyDE, grounded regeneration (L4), Query2doc (optional). **Text classification:** the router with Naive Bayes and logistic regression (L5). **Clustering:** hypothetical-document aggregation by k-means / medoid (C3); IVF index built by k-means (C4) |
| **Outcome 2:** Design neural IR systems using learning-to-rank, semantic search, dense retrieval, transformer-based retrieval models and vector search | **Dense retrieval and semantic search:** Contriever (transformer encoder), exact inner-product search. **Vector search:** FAISS Flat vs IVF vs HNSW table. **Learning-to-rank:** minimal LambdaMART over sparse, dense and LLM features. **Hybrid:** RRF fusion (C4) |
| **Outcome 3:** Design and develop LLM-based IR systems | **The LLM is central to every stage**, in five roles: **generator** (hypothetical documents), **judge** (relevance feedback, escape mode), **negative-writer** (near-miss passages, L3), **rewriter** (grounded regeneration, L4) and **router signal** (familiarity probe, L5). It is also an optional **reranker** (L6) and a **pseudo-label source** for LTR. The project calls open and commercial LLMs through hosted APIs, measures their cost in tokens and dollars (C5) and shows them in the demo (C6) |

### 8.2 Course lectures used

| Lecture topic | How it appears in the project |
|---|---|
| Query, relevance and test corpora | BEIR test collections, queries and qrels; the zero-shot evaluation setting; incomplete pooled judgments on TREC-COVID |
| Tokenization and text pre-processing; inverted index | The BM25 baseline uses `bm25s` with stopword removal and Snowball stemming over a sparse term × document index |
| IR models (vector space model) | Dense retrieval is a vector space model with learned embeddings; inner-product ranking; Rocchio in vector space |
| Relevance feedback and query expansion | **The core of the project:** Rocchio with negatives, pseudo-relevance feedback (RM3, VPRF), LLM-based expansion and regeneration |
| IR evaluation I and II | P@k, R-Precision, MAP, MRR, nDCG, pooling, Bpref and Judged@k for incomplete judgments |
| Probabilistic IR | BM25 as the main lexical baseline |
| Language modelling (n-grams) and language models for IR | RM3 is a language-model-based feedback method; LLMs are large generative language models used in five roles |
| Naive Bayes and text classification | The router's classifiers (L5) |

---

## 9. Experimental Setup

### 9.1 Datasets

All datasets are public and loaded through `ir_datasets`. Corpus sizes and query counts are from BEIR.

| Dataset | Domain | Corpus size | Test queries | Other splits | `ir_datasets` id | Status in this project |
|---|---|---|---|---|---|---|
| **SciFact** | Scientific claim verification | 5,183 | 300 | Train | `beir/scifact/test` | **Core**; its train split is the tuning split, so tuned SciFact results are marked † |
| **NFCorpus** | Medical / nutrition | 3,633 | 323 | Train, dev | `beir/nfcorpus/test` | **Core**. HyDE *hurts* here with a 7B LLM (27.7 vs 31.7), which makes it ideal for the router. Needs a **new HyDE prompt** (below) |
| **FiQA-2018** | Financial question answering | 57,638 | 648 | Train, dev | `beir/fiqa/test` | **Core**. HyDE with a 7B LLM falls below Contriever (21.6 vs 24.5) |
| **TREC-COVID** | Biomedical (COVID-19 literature) | 171,332 | 50 | — | `beir/trec-covid` | **Core / showcase** for negatives and escape mode. Incomplete pooled judgments, so Bpref and Judged@10 are reported. Only 50 queries, so tests are also pooled |
| **Total (core)** | | ~238K | **1,321** | | | |
| ArguAna | Counter-argument retrieval | 8,674 | 1,406 | — | `beir/arguana` | **Optional**, as a fixed random subsample. It is the most expensive dataset (long queries), needs a counter-argument judge prompt and is not in ReDE-RF |
| TREC DL19 | Web passages (MS MARCO) | ~8.8M | 43 | — | — | **Dropped**: index too large for the laptop |
| DBPedia-Entity | Entity retrieval | ~4.6M | 400 | Dev | — | **Dropped**: index too large |
| TREC-NEWS | News | — | — | — | — | **Excluded**: the Washington Post corpus is license-restricted |
| Mr. TyDi | Multilingual | — | — | — | — | **Excluded**: out of scope |

**New NFCorpus HyDE prompt.** NFCorpus queries are a mix of questions and article titles, and the HyDE paper has no prompt for it. We use the following prompt, in the style of Appendix A.1, and report it in the paper:

```
Please write a medical or nutrition article passage about the query.
Query: {query}
Passage:
```

**Ways to obtain the data.**

| Source | What it provides | Link |
|---|---|---|
| **ir_datasets** (used) | Unified Python loader for BEIR corpora, queries and qrels; downloads once and caches | <https://github.com/allenai/ir_datasets> · BEIR catalogue: <https://ir-datasets.com/beir.html> |
| **BEIR direct download** | Raw corpus, queries and qrels as zip files | URL pattern: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip` |
| **Pyserini BEIR reproduction page** (reference only) | Reference scores for every BEIR dataset and model, used to check our pure-Python baselines | <https://castorini.github.io/pyserini/2cr/beir.html> |
| **Pyserini prebuilt indexes** (reference only) | BM25 Lucene indexes and Contriever / BGE FAISS indexes for BEIR, usable on Linux or Colab | <https://github.com/castorini/pyserini/blob/master/docs/prebuilt-indexes.md> |

### 9.2 Hardware, models and serving

**Hardware.** One Windows laptop, a Dell G5 5505:
- AMD Ryzen 5 4600H CPU, 16 GB RAM;
- AMD Radeon RX 5600M GPU (6 GB), which **PyTorch cannot use**. CUDA is NVIDIA-only, and ROCm does not support this RDNA1 card on Windows.

So the work splits in two:
- **Everything local runs on the CPU.** Data loading, BM25, RRF, Rocchio, evaluation and the oracle study are light. The only heavy local step is **Contriever encoding**, which runs once per corpus and is cached:
  - measured: SciFact 27 minutes, NFCorpus 20 minutes;
  - estimated: FiQA about 2–3 hours, TREC-COVID about 8–10 hours, each run once overnight.
- **Every LLM role goes through a hosted API**, reached with an API key: generator, judge, near-miss writer, rewriter and router probe. No local LLM and no GPU are needed.

**Software stack (pure Python, runs natively on Windows).** Pyserini is avoided because it needs Java 21 and does not support Windows. The stack is:

| Layer | Choice |
|---|---|
| Data | `ir_datasets` |
| Sparse retrieval | `bm25s` + PyStemmer (Lucene-style BM25, k1 = 0.9, b = 0.4) + our own RM3 |
| Dense retrieval | `transformers` Contriever on the CPU (mean pooling, dot product); corpus embeddings cached as `.npy`; exact search as a matrix product (~238K × 768 floats ≈ 0.7 GB in total) |
| Vector-index table | `faiss-cpu` (Flat / IVF / HNSW) |
| Evaluation | `ir_measures` + SciPy significance tests |
| LLM access | `openai` Python SDK against any **OpenAI-compatible hosted API**: concurrent requests, a requests-per-minute cap, retries with backoff |
| Caching | On-disk cache of every LLM request and response |
| Classifiers / LTR | scikit-learn, LightGBM |

**LLM providers.** Every preset uses the OpenAI-compatible chat API, so switching provider is one line in `configs/default.yaml` (`llm.provider`).
- The API key is read from an environment variable or a git-ignored `.env` file. It is never written to the config, the cache or the logs.
- `scripts/smoke_llm.py --probe` checks which optional parameters (log-probabilities, seed, temperature) a provider accepts.

| Provider | Model | Log-probabilities (soft judging) | Role in this project |
|---|---|---|---|
| **DeepInfra** (default) | Llama-3.1-8B-Instruct | Yes | Main runs. It is the same model family as ReDE-RF's judge ablation, so results compare |
| OpenAI | `gpt-6-luna`, run with `reasoning_effort: none` | Not documented; probed before use | Commercial reference; its listed price ($0.10 / $0.50 per million input / output tokens, Oct 2026) is the reference price in Section 9.3 |
| Groq | llama-3.1-8b-instant | No (rejected) | Free tier for development; hard labels only |
| OpenRouter | Many models behind one key | Depends on the routed provider | LLM-size study |
| Gemini | gemini-2.5-flash | No | Free tier at about 10–15 requests per minute: quick checks only, too slow for full runs |

Without log-probabilities, judgments are hard 0/1 and the soft variant collapses to the hard one (Section 6.4).

**Models.**

| Component | Primary choice | Alternatives / notes |
|---|---|---|
| Dense encoder | `facebook/contriever` (unsupervised, matches HyDE and ReDE-RF), on the CPU | `facebook/contriever-msmarco` as a supervised reference only |
| Main LLM: generator, judge, negative-writer, rewriter, router probe | **Llama-3.1-8B-Instruct via API** (DeepInfra) | It is in ReDE-RF's judge ablation, so our judge results have an external sanity check |
| LLM-size study | Smaller and larger models through the same or another provider, for example Llama-3.2-3B-Instruct (also in ReDE-RF's ablation) and a 70B Llama model via OpenRouter | Judge on all datasets; generator on one seed. `gpt-6-luna` as a commercial reference if its log-probabilities pass the probe |
| Local judge (tests only) | Qwen2.5-0.5B-Instruct through `transformers` on the CPU | Exercises the pipeline without an API key; not used for reported results |
| Learning-to-rank | LightGBM LambdaMART | — |
| Router classifiers | Naive Bayes, logistic regression (scikit-learn) | Gradient-boosted trees |
| C3 aggregation | Trimmed mean, medoid, k-means (scikit-learn) | — |

**Running the stages.** Experiments run **stage by stage** over all queries: encode (CPU, once) → generate (API) → judge (API) → retrieve and update (CPU). Every stage reads and writes the cache, so only the first run of a stage costs money or time. Each results file records the provider and the exact model id.

### 9.3 Compute and cost budget (estimates, to be measured in weeks 1–2)

The estimates assume about 200 output tokens per hypothetical document, about 250 input tokens per judged pair and 1,321 test queries. Dollar figures use a **reference price** of $0.10 per million input tokens and $0.50 per million output tokens: `gpt-6-luna`'s listed price, Oct 2026, to be rechecked before use. DeepInfra's price for Llama-3.1-8B-Instruct is filled into the config from its pricing page before the full runs. `run_hyde.py` and `run_grounded.py` then report the **measured** tokens and dollars, which replace these estimates (decision gate G2).

| Stage | API requests | Input tokens | Output tokens | Cost at reference price |
|---|---|---|---|---|
| Contriever encoding (CPU, once per corpus) | — | — | — | $0; SciFact 27 min and NFCorpus 20 min (measured); FiQA ≈ 2–3 h and TREC-COVID ≈ 8–10 h (estimated, overnight) |
| HyDE, N = 8, one seed | **≈ 10.6K** | ≈ 0.3M | **≈ 2.1M** | **≈ $1.10** per seed; 3 seeds ≈ $3.30 |
| HyDE, N = 4 (ablation) | ≈ 5.3K | ≈ 0.15M | ≈ 1.05M | ≈ $0.55 |
| Judging the top-20 once (k = 10 reuses these) | **≈ 26.4K** | **≈ 6.6M** | ≈ 26K | **≈ $0.70**, single run |
| Escape rounds (stuck queries only, ≤ 2 extra rounds) | ≤ ≈ 16K (worst case: 30% stuck; week 0 had 10% and 24%) | ≤ ≈ 4M | ≤ ≈ 16K | ≤ ≈ $0.40 |
| L3 imagined negatives (2 per query) | ≈ 2.6K | ≈ 0.1M | ≈ 0.5M | ≈ $0.26 per seed |
| L4 regeneration (1–2 per query, ~1.5K-token evidence) | ≈ 1.3–2.6K | ≈ 2–4M | ≈ 0.3–0.5M | ≈ $0.35–0.65 per seed |
| L5 familiarity probe | ≈ 1.3K | ≈ 0.1M | ≈ 1.3K | < $0.02 |
| LLM-size study (judging with two more models) | ≈ 2 × 26.4K | ≈ 2 × 6.6M | small | ≈ $0.70 per model at the reference price; larger models cost more per token |
| L6 listwise reranker (stretch) | ≈ 1.3–4K | ≈ 5M | ≈ 0.1M | ≈ $0.55 |

**Total:** 3 seeds plus ablations stay **under about $10** at the reference price. A 70B model in the size study adds to this according to its price. All calls are cached, so reruns are free.

**Wall-clock time** is set by the provider's rate limits, not by our hardware. It is measured in weeks 1–2. Free tiers suit only the quick `--limit` checks: at 10 requests per minute (Gemini's free tier), one HyDE seed would take about 18 hours and judging about 44 hours. Full runs therefore use a paid tier with 8 concurrent requests.

### 9.4 Getting started

The repository README is authoritative; the commands below are indicative.

```bash
conda create -y -n ghyde python=3.12
conda activate ghyde
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

cp .env.example .env                    # then fill in the key for the chosen provider, e.g. DEEPINFRA_API_KEY=...
python scripts/smoke_llm.py --probe     # which parameters the provider accepts (logprobs, seed, temperature)

python scripts/run_baselines.py  --dataset scifact               # BM25, RM3, Contriever, VPRF, hybrid; encodes the corpus once
python scripts/oracle_rocchio.py --dataset scifact               # L1: gamma sweep, plain vs ortho, escape, label noise
python scripts/run_grounded.py   --dataset scifact --limit 10    # small API check before a full run
```

FiQA and TREC-COVID are encoded once, overnight (`python scripts/run_baselines.py --dataset fiqa`, then `trec-covid`). After that, every script reuses the cached embeddings.

**Harness check:** evaluating the qrels themselves as a run must give nDCG@10 = 1.0. **Baseline check:** SciFact BM25 ≈ 67.9 and Contriever ≈ 64.9; NFCorpus Contriever ≈ 31.7 and BM25 ≈ 32–33, each within about one point. Week 0 met this: 67.6, 64.9, 31.7 and 31.8 (Section 9.9). Any gap caused by `bm25s` tokenization vs Pyserini is documented.

<details>
<summary>Reference: the equivalent Pyserini commands (Linux / Colab only)</summary>

```bash
python -m pyserini.search.faiss \
  --encoder-class contriever --encoder facebook/contriever \
  --index beir-v1.0.0-trec-covid.contriever \
  --topics beir-v1.0.0-trec-covid-test \
  --output run.beir-contriever.trec-covid.txt \
  --batch 128 --threads 16 --hits 1000 --remove-query

python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 beir-v1.0.0-trec-covid-test run.beir-contriever.trec-covid.txt
python -m pyserini.eval.trec_eval -c -m recall.100  beir-v1.0.0-trec-covid-test run.beir-contriever.trec-covid.txt
```

Pyserini requires a Java JDK (Java 21 for current versions). We use it only to cross-check reference scores.

</details>

### 9.5 Systems compared

| ID | System | LLM role(s) | Type |
|---|---|---|---|
| S1 | BM25 (`bm25s`) | — | Lexical baseline |
| S2 | BM25 + RM3 | — | Classic pseudo-relevance feedback |
| S3 | Contriever | — | Dense baseline |
| S4 | Contriever + VPRF (top-k feedback, no judge): plain mean of the query and top-5 (week 0), plus the query-anchored update with every top-k document treated as relevant (week 1) | — | Dense PRF without an LLM (Li et al.). The query-anchored version follows Li et al.'s finding that the query should keep at least half the weight, so this baseline is not a straw man |
| S5 | Hybrid RRF (S1 + S3) | — | First stage for all judged systems; router route 0 |
| S6 | HyDE (reproduced with Llama-3.1-8B) | Generator | **Base method**; router route 1 |
| S7 | Query2doc + BM25 | Generator | Optional sparse LLM-expansion baseline |
| S8 | ReDE-RF (our reimplementation) | Judge | **Closest prior work** |
| **S9** | **G-HyDE** (query-anchored, normalized Rocchio with plain negatives; γ = 0 reported too) | Judge | **Main method, single round** |
| S10 | G-HyDE-Ortho (S9 with orthogonal negatives) | Judge | Ablation |
| **S11** | **G-HyDE-Escape** (S9 + escape mode) | Judge | **Main method, full**; router route 2 |
| S12 | S11 with soft weights / confident negatives / stricter escape trigger | Judge | Variant |
| S13 | HyDE + imagined negatives (no judge) | Generator, negative-writer | L3, judge-free |
| S14 | S11 with imagined + corpus negatives | Judge, negative-writer | L3 |
| S15 | Grounded regeneration (text space only) | Judge, rewriter | L4 |
| S16 | S15 + S11 (text + embedding grounding) | Judge, rewriter | L4 |
| S17 | Router over {S5, S6, S11} with adaptive judging depth | Router signal + all above | L5, cost-aware |
| S18 | S17 + minimal LambdaMART | Pseudo-labeller | C4 (Could) |
| S19 | Best first stage + listwise LLM reranker | Reranker | L6 (Stretch) |
| UB1 | Oracle feedback (qrels as judge) for S8–S11, with and without simulated judge errors | — | Upper bound (L1); SciFact and NFCorpus done in week 0 |
| UB2 | Oracle router | — | Upper bound (L5) |
| Ref | Contriever-MSMARCO | — | Supervised reference (not zero-shot; optional) |

S8–S12 share one cache of judgments. Beyond S8, they cost only vector arithmetic, plus the extra judgments of escape mode for stuck queries. This is what keeps the system list affordable.

### 9.6 Evaluation metrics

All metrics are computed with `ir_measures`, which supports every metric from the course's evaluation lectures.

| Metric | Why it is included |
|---|---|
| **nDCG@10** | Primary metric; standard for BEIR; uses graded relevance |
| MAP (AP@1000) | Single-figure measure across recall levels (standard in TREC) |
| Recall@100 | Measures how well the first stage feeds a later reranker |
| P@10 | Precision of the first results page |
| R-Precision | Precision at rank equal to the number of relevant documents |
| MRR@10 | Rank of the first relevant document |
| **Bpref** | Robust to incomplete judgments. TREC-COVID's pooled judgments leave many documents retrieved by modern systems unjudged; we compare Bpref with MAP to test ranking stability. Reported for TREC-COVID only: SciFact's qrels list only relevant documents, so Bpref carries no information there |
| Judged@10 | Fraction of top-10 documents that have a relevance judgment; flags evaluation holes. Reported for TREC-COVID only, for the same reason (on SciFact it equals P@10) |
| Judge accuracy | Cohen's κ, precision and recall of the LLM judge against qrels (L1, RQ5) |
| API requests, input tokens, output tokens, dollars, latency per query | Efficiency and cost (C5) |

**Statistical significance:** see Section 6.10, including tests pooled over all 1,321 queries.

> **Evaluation integrity:** results are judged only against the official **human** qrels. LLM judges are used inside the retrieval system, never as the evaluator, because LLM assessors have been shown to be biased toward LLM-based ranking methods.

### 9.7 Research questions

| RQ | Question | Expected outcome | If the result is null |
|---|---|---|---|
| **RQ1** | With a real LLM judge: (a) is the **query-anchored update** more robust than ReDE-RF's plain mean? (b) does **escape mode** rescue stuck queries at an acceptable judging cost? (c) does the gain from **negative feedback** grow with the number of relevant documents per query? (C1, with L1 as the upper bound) | (a) Anchored update ≥ ReDE-RF, with a margin that grows as judge accuracy falls. (b) Large gains on the stuck subset if the judge's false-positive rate is low. (c) γ > 0 helps little on SciFact and FiQA, and more on NFCorpus and TREC-COVID. Orthogonal ≈ plain | Week-0 oracle results already support (a)–(c) as headroom. If the real judge erases them, the noisy-oracle and confusion-matrix analysis (RQ5) explains why, and L3/L4 carry the LLM-side findings |
| **RQ2** | Do negatives have to come from the corpus? LLM-**imagined** near-miss negatives vs corpus negatives vs both (L3) | Imagined negatives give part of the gain at no judging cost; the combination is best | A useful negative result: confusers must come from the collection |
| **RQ3** | Is grounding better in **text space** (regeneration) or **embedding space** (Rocchio), or both? (L4) | Embedding space is cheaper and at least as good; both combined is best on hard domains | Report the cost–effectiveness trade-off |
| **RQ4** | Can an **LLM-aware three-way router** with adaptive judging depth keep most of the gain with fewer LLM calls and tokens, and beat a **random router at equal budget**? (L5, C5) | A curve above the random router; large savings on NFCorpus, where HyDE hurts | The curve vs the random router shows it honestly |
| **RQ5** | How does the gain depend on **judge accuracy** (noisy-oracle curve, κ) and **LLM size** (smaller and larger models than the 8B default, via API)? (L1) | Gain falls smoothly with label noise; smaller judges sit lower on the same curve and larger ones higher | — |
| **RQ6** | How well do HyDE's and ReDE-RF's reported gains **reproduce** with a modern open LLM? (C0) | A measurable reproduction gap; grounding narrows it | — |

### 9.8 Ablation studies

1. Negative weight γ ∈ {0, 0.1, 0.25, 0.5}, **plain vs orthogonal**, with the oracle and with the LLM judge.
2. Feedback depth k ∈ {10, 20}.
3. Escape rounds T ∈ {1, 2, 3}; escape push (γ > 0) vs simply judging deeper (γ = 0); escape trigger τ_esc ∈ {0.5, 0.8, 0.9}; escape vs single round **at equal judging budget** (for example escape with k = 10 vs one round with k = 20).
4. Hard 0/1 labels vs soft probabilities vs confident negatives (G-HyDE-Conf).
5. Update rule: query-anchored normalized Rocchio vs ReDE-RF's plain mean (G-HyDE-Pos vs ReDE-RF), under the real judge and under symmetric and asymmetric simulated judge errors.
6. With vs without hypothetical documents in the update (δ); initial ranking from hybrid vs HyDE.
7. Imagined negatives only vs corpus only vs both (L3).
8. HyDE aggregation: mean vs trimmed mean vs medoid vs dominant cluster (C3); N = 4 vs N = 8.
9. Judge and generator size: Llama-3.1-8B (default) vs a smaller and a larger model via API (for example Llama-3.2-3B and a 70B Llama); soft (log-probability) vs hard judging on the same model.
10. Router features: QPP only vs QPP + LLM signals; adaptive vs fixed judging depth.
11. FAISS Flat vs IVF vs HNSW (recall vs latency; one-day table).

### 9.9 Preliminary results (week 0)

These runs used the laptop's CPU only, with no LLM yet. They cover the non-LLM baselines and the oracle study (L1) on SciFact and NFCorpus. All numbers are nDCG@10 × 100 on the test split. Full tables are in the repository (`README.md`, "Results so far", and `results/<dataset>.test.*`).

**Baselines.** All are within one point of published numbers where those exist.

| Method | SciFact | NFCorpus | Published reference |
|---|---|---|---|
| BM25 (`bm25s`) | 67.6 | 31.8 | SciFact 67.9 (HyDE paper); NFCorpus ≈ 32.5 (BEIR) |
| BM25 + RM3 | 65.3 | 34.4 | — |
| Contriever | 64.9 | 31.7 | SciFact 64.9 (HyDE paper); NFCorpus 31.7 (ReDE-RF) |
| Contriever + VPRF (plain mean of the query and top-5, no judge) | 50.6 | 28.4 | — |
| Hybrid RRF (BM25 + Contriever) | **70.1** | **34.5** | — |

Unfiltered vector PRF *hurts* on both datasets, which is the case for a relevance judge. The query-anchored VPRF variant (S4) is added in week 1 to check that this is not only an effect of the plain mean.

**Oracle feedback (L1).** The human qrels act as a perfect judge. Setup: hybrid initial ranking, k = 20, single round unless stated. "Stuck" queries have nothing relevant in the hybrid top-20 (SciFact 30 of 300, NFCorpus 76 of 323).

| Feedback (perfect judge) | SciFact | SciFact, stuck | NFCorpus | NFCorpus, stuck | Judged per query (SciFact, NFCorpus) |
|---|---|---|---|---|---|
| None (hybrid) | 70.1 | 0 | 34.5 | 0 | 0, 0 |
| ReDE-RF update (positives, plain mean) | 90.3 | 7.1 | 50.1 | 0.5 | 20, 20 |
| Query-anchored Rocchio, γ = 0 | 90.2 | 7.1 | 48.7 | 0.5 | 20, 20 |
| Query-anchored Rocchio, γ = 0.5 (plain / orthogonal) | 90.3 / 90.3 | 7.1 | 51.7 / 51.9 | 0.5 | 20, 20 |
| + escape mode (3 rounds), γ = 0 | 93.1 | 36.7 | 51.2 | 10.9 | 23.5, 28.6 |
| + escape mode, best γ (0.25 orth. SciFact / 0.5 orth. NFCorpus) | 93.5 | 40.0 | 54.2 | 10.1 | 23.5, 28.7 |

**Robustness to judge errors.** Single round, k = 20, each judgment flipped with probability 1 − accuracy:

| Judge accuracy | SciFact: ReDE-RF / anchored γ = 0 / anchored γ = 0.5 | NFCorpus: ReDE-RF / anchored γ = 0 / anchored γ = 0.5 |
|---|---|---|
| 100% | 90.3 / 90.2 / 90.3 | 50.1 / 48.7 / 51.7 |
| 90% | 71.4 / 78.9 / 78.3 | 42.0 / 43.3 / 46.3 |
| 80% | 55.5 / 71.5 / 70.9 | 35.3 / 38.1 / 40.3 |
| 70% | 44.9 / 64.7 / 63.4 | 29.5 / 34.2 / 35.3 |

(γ = 0.5 with plain negatives. Orthogonal negatives are equal or slightly lower under noise.)

**What this changes in the plan.**

1. **The headroom for LLM judging is large.** A perfect judge adds +20 nDCG@10 on SciFact and +16 to +20 on NFCorpus over the hybrid ranking. Gate G1 is passed.
2. **The update rule matters more than expected once the judge makes mistakes.** To beat the hybrid ranking, the query-anchored update needs roughly 75–80% judge accuracy on SciFact and about 70% on NFCorpus. ReDE-RF's plain mean needs about 90% and 80%. Robustness to judge errors becomes the first part of C1.
3. **The negative term is dataset-dependent.** It adds about +0.2 on SciFact (about 1 relevant document per query) and about +3 on NFCorpus (dozens per query). We expect a larger effect on TREC-COVID (hundreds per query) and a small one on FiQA. Orthogonal and plain negatives perform about the same, so orthogonal becomes an ablation.
4. **Escape mode rescues stuck queries,** at 18–43% more judgments: from 7.1 to 36.7–40.0 (SciFact) and from 0.5 to 10–11 (NFCorpus). At an equal judging budget it wins on SciFact (k = 10 with escape, 12.1 judged per query: 90.7, vs a single k = 20 round: 90.2) but not on NFCorpus. Under symmetric noise at 90% accuracy, the escape gain vanishes, because false alarms end the search (Section 6.3).

**Caveats.**
- The escape and best-γ rows pick γ on the test queries. They measure *headroom*, not tuned results; real runs tune once on SciFact train (Section 6.6).
- Symmetric label flips are a simplification; real LLM judges err mostly on topical near-misses. Week 3 measures the real judge's confusion matrix and reruns the curves with asymmetric error rates.
- On SciFact, the qrels list only relevant documents, so Bpref and Judged@k carry no information there. We report them for TREC-COVID.

---

## 10. Repository Structure

The repository is being built in parallel with this proposal; the week-0 results in Section 9.9 come from it. Items marked *(planned)* are added in the weeks shown in Section 11.

```
grounded-hyde/
├── README.md                 # setup (CPU-only laptop), API key, API costs, encoding times, results
├── .env.example              # API-key variables per provider; copy to a git-ignored .env
├── pyproject.toml
├── requirements.txt          # pure-Python stack (CPU torch): bm25s, PyStemmer, faiss-cpu, transformers,
│                             # ir_datasets, ir_measures, openai, diskcache, scikit-learn,
│                             # scipy, lightgbm, pyyaml, pandas, pytest
├── configs/
│   └── default.yaml          # paths, encoder, BM25/RM3, RRF, VPRF, Rocchio, feedback,
│                             # LLM provider presets (llm.providers), judge
├── src/grounded_hyde/
│   ├── config.py             # config loading, device selection
│   ├── data.py               # BEIR corpora, queries, qrels via ir_datasets
│   ├── pipeline.py           # dataset + encoder + index + query vectors in one setup call
│   ├── llm.py                # hosted-API client (OpenAI-compatible, provider presets, API key from env/.env)
│   │                         # with disk cache, rpm cap, retries, token/latency/$ logging; APIJudge
│   │                         # (logprobs or hard 0/1); HFJudge (tiny local model, CPU tests only)
│   ├── prompts.py            # HyDE prompts (verbatim from promptor.py) + NFCorpus prompt;
│   │                         # judge, near-miss (L3), regeneration (L4), familiarity probe (L5)
│   ├── evaluate.py           # ir_measures, paired t-test / Wilcoxon + Holm, TREC run I/O
│   ├── retrieval/
│   │   ├── bm25.py           # bm25s BM25 + our RM3
│   │   ├── dense.py          # Contriever encoder, cached embeddings, exact inner-product search
│   │   └── hybrid.py         # Reciprocal Rank Fusion
│   ├── feedback/
│   │   ├── rocchio.py        # query-anchored normalized Rocchio, orthogonal option, ReDE-RF mean (C1)
│   │   ├── judges.py         # oracle judge with label noise (L1); adapter for LLM judges
│   │   └── loop.py           # judged-feedback loop with escape mode (C1)
│   ├── expansion/
│   │   ├── hyde.py           # reproduced HyDE
│   │   └── ...               # (planned) imagined_negatives.py (L3), regenerate.py (L4),
│   │                         #           query2doc.py (optional)
│   ├── aggregate.py          # (planned) mean / trimmed mean / medoid / k-means (C3)
│   ├── router/               # (planned) features.py, classifier.py, adaptive depth (L5)
│   ├── ltr.py                # (planned) minimal LambdaMART with the leakage rule (C4)
│   └── rerank.py             # (planned, stretch) listwise LLM reranker (L6)
├── scripts/
│   ├── run_baselines.py      # BM25, RM3, Contriever, VPRF, hybrid on one dataset → runs + metrics
│   ├── oracle_rocchio.py     # L1: qrels-judged feedback, γ sweep, plain vs ortho, escape, label noise
│   ├── run_hyde.py           # HyDE generation and retrieval via the API; reports tokens and $
│   ├── run_grounded.py       # ReDE-RF and G-HyDE with a real judge (API, or --judge-backend hf),
│   │                         # judge agreement with qrels; reports tokens and $
│   ├── smoke_llm.py          # checks generator and judge; --probe: which parameters the provider accepts
│   └── ...                   # (planned) train_router.py, index_study.py, make_tables.py
├── tests/                    # test_rocchio.py, test_feedback_llm.py, test_llm_api.py, test_retrieval_eval.py:
│                             # n⊥·p = 0, γ = 0 = positive-only, qrels-as-run nDCG = 1, API client, ...
├── app/demo.py               # (planned) Gradio demo (C6)
├── cache/                    # embeddings, LLM generations and judgments (git-ignored)
├── runs/                     # TREC-format run files (git-ignored)
├── results/                  # metric tables: <dataset>.test.baselines.json, <dataset>.test.oracle_rocchio.csv
└── report/                   # final report and slides
```

---

## 11. Work Plan and Timeline

A 10-week plan for 1–2 people. With two people, **A** owns retrieval and feedback (C0 retrieval, L1, C1, C3, C4) and **B** owns the LLM layer and add-ons (C0 LLM layer, L3, L4, L5, C6). Both write the report.

| Week | Tasks | Owner (2 people) | Milestone / decision gate |
|---|---|---|---|
| 0 (done) | Baselines on SciFact and NFCorpus (CPU); evaluation harness; **oracle feedback (L1)** with γ sweep, plain vs orthogonal, escape mode and label noise (Section 9.9) | A | Baselines within ~1 point of reference scores. **G1 passed:** large headroom; framing of C1 set |
| 1 | **Get an API key** and run `smoke_llm.py --probe` (log-probabilities, seed, temperature); `--limit` API checks of HyDE and the judge; **overnight CPU encodings of FiQA and TREC-COVID**; query-anchored VPRF baseline; oracle runs with asymmetric judge errors; literature re-check for imagined negatives | A: encodings, VPRF, asymmetric noise · B: API key, provider probe, LLM smoke tests | API access verified on a provider with log-probabilities; noise curves complete for SciFact and NFCorpus; all four corpora encoded |
| 2 | NFCorpus prompt; HyDE on SciFact and NFCorpus via the API; **measure tokens, dollars and rate limits**; **oracle feedback on FiQA and TREC-COVID** | B: HyDE · A: baselines and oracle on all datasets | First HyDE numbers; relevant-documents-per-query prediction (H1c) tested under the oracle. **G2:** measured cost and rate; choose provider and N = 8 or 4 |
| 3 | HyDE on FiQA and TREC-COVID; API judge; **ReDE-RF reimplementation**; judge κ, **confusion matrix** and false-positive rate on stuck queries; place the real judge on the noisy-oracle curves | B: HyDE runs, judge · A: ReDE-RF, judge-accuracy analysis | All prior-work baselines complete (RQ6); is the real judge above the break-even accuracy? |
| 4 | C1 with the real judge: anchored vs ReDE-RF update, γ, soft and confident labels, **escape mode** with τ_esc sweep and the equal-budget comparison, orthogonal ablation; tune once on SciFact train | A | Main method results (RQ1) |
| 5 | **L3** imagined negatives; **L4** grounded regeneration | B (A helps with evaluation) | RQ2 and RQ3 results |
| 6 | **L5** router (two stages, familiarity probe, adaptive depth); C3 aggregation ablation | B: router · A: C3 | RQ4 results. **G3:** does the router beat random at equal budget? |
| 7 | LLM-size study (smaller and larger models via API); vector-index table (one day); minimal LambdaMART; L6 only if ahead | A: LTR, index table · B: size-study runs | RQ5 results; full system |
| 8 | Seeds 2 and 3 for sampled stages; significance tests (per dataset and pooled); ablations; cost analysis (C5) | Both | Final tables and plots |
| 9 | Gradio demo (C6); write the report | B: demo · A: report draft | Demo working; report draft |
| 10 | Buffer; slides; final polish; presentation rehearsal | Both | Submission |

**If only one person:** drop S7 (Query2doc), S18 (LTR) and S19 (L6) and the optional ArguAna subsample. Run L3 and L4 with one seed. Run the LLM-size study for the judge only. C0, L1, C1 and L5 stay, and the timeline holds by merging weeks 5–6 work into fewer variants.

---

## 12. Risks and Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| ~~Oracle shows no headroom~~ | Resolved in week 0 | Gate G1 passed (+16 to +20 nDCG@10 with a perfect judge). The *negative* term alone is small on SciFact (+0.2), so C1 is framed around robustness, escape mode, and negatives *where they pay*, not around a uniform gain from negatives |
| **The real LLM judge is below the break-even accuracy** (about 75–80% on SciFact, 70% on NFCorpus for the anchored update) | Medium | Week 3 places the judge on the noisy-oracle curves. Mitigations: a larger judge model through the same API; soft weights; confident labels (G-HyDE-Conf); smaller k. If it is still below, the result is reported with the curve that explains it |
| **Escape mode loses its gain with a noisy judge**, because a false "relevant" ends the search (seen at 90% simulated accuracy) | Medium–high | Stricter trigger τ_esc ∈ {0.5, 0.8, 0.9} on P(relevant); measure the real judge's false-positive rate on stuck queries; report escape on the stuck subset and at equal judging budget |
| **Negative feedback gives little on most datasets** (+0.2 on SciFact in week 0) | Medium | Claimed only as dataset-dependent and tested against relevant documents per query; TREC-COVID and NFCorpus are where it should show. A flat result on FiQA is consistent with that claim |
| **Week-0 numbers are optimistic** (γ picked on test queries; symmetric noise model) | High | They are labelled as headroom only. Real runs tune once on SciFact train (†); week 3 measures the judge's confusion matrix and reruns the curves with asymmetric errors |
| LLM-judged negatives are noisy and hurt results | Medium | Small γ, soft weights, confident negatives (G-HyDE-Conf); the noisy-oracle curve explains the outcome. In week 0, plain negatives held up as well as orthogonal ones under noise |
| Our ReDE-RF reimplementation does not match the paper (no public code, different LLM) | Medium | Compare with ReDE-RF's own Llama-3.1-8B judge row (Table 4); report the gap; all our methods share the same judge cache, so the comparison between them stays fair |
| **API cost overruns or rate limits** | Medium | Every call is cached, so reruns are free. Develop with `--limit` runs on a few queries; set an `rpm` cap and retry with backoff on HTTP 429; check measured dollars after each stage (G2); fall back to N = 4 hypothetical documents |
| **Provider-side nondeterminism** (the same request can return different text, even at temperature 0) | High | The cache is the record of what was generated, and seeds are part of the cache key. Results are computed from the cache and the cache is released, so every reported number is reproducible |
| **Model deprecation or renaming** by a provider during the project | Medium | Pin and record the exact model id and provider in every results file. Switching provider is one config line, and a model change is reported as such, never mixed silently |
| **No log-probabilities on some providers** (Groq rejects them; undocumented for `gpt-6-luna`) | Medium | Probe each provider first (`smoke_llm.py --probe`). Use a provider with log-probabilities (DeepInfra) for soft judging; otherwise report hard labels, where the soft variant equals the hard one |
| **Data leaves the machine** (queries and documents are sent to the provider) | Low | Only public BEIR data is sent, so this is acceptable. The API key stays in an environment variable or a git-ignored `.env` file |
| CPU-only encoding is slow (TREC-COVID about 8–10 hours) | Medium | One overnight run per corpus in week 1, cached as `.npy`; every later step reuses the embeddings |
| Windows tooling (Pyserini needs Java 21 and does not support Windows) | Low | Pure-Python stack (`bm25s`, `transformers`, `ir_datasets`, `ir_measures`); Pyserini's published scores serve only as references |
| `bm25s` scores differ from Pyserini's | Low–medium | Document the gap; every method uses the same BM25, so comparisons stay fair |
| Router collapses to the majority route or QPP signals are weak | Medium–high | Cost-aware three-way labels; evaluation as a curve against the random router at equal budget; a null router result is reported, not hidden |
| TREC-COVID's 50 queries give low statistical power | High | Pooled tests over 1,321 queries; Bpref and Judged@10 for incomplete judgments (meaningful on TREC-COVID only; SciFact's qrels list only relevant documents) |
| Leakage from tuning or LTR training | Medium | Tune once on SciFact train and mark SciFact with †; report default weights; label-leakage rule for LTR; leave-one-dataset-out |
| Pre-training contamination (the LLM may have seen BEIR documents) | Low–medium | State it as a limitation; it affects all LLM-based systems equally |
| Reproduced HyDE numbers differ from the paper's | High | Expected, because the original LLM is retired. Compare all methods under the same LLM and report the gap (RQ6) |
| Scope creep for 1–2 people | Medium | MoSCoW priorities (Section 5), decision gates G1–G3, and the one-person cut list (Section 11) |
| The main idea does not beat ReDE-RF | Medium | Negative results with oracle analysis and ablations are a valid contribution; L3, L4 and L5 answer their own questions independently of C1's outcome |

---

## 13. Expected Deliverables

1. **GitHub repository** (`grounded-hyde`) with modernized, documented, reproducible code that runs on Windows, plus unit tests.
2. **Results tables** for every system, dataset and metric, with significance markers (per dataset and pooled) and † for tuned SciFact results.
3. **Oracle and noisy-oracle plots** (L1): headroom, nDCG@10 vs judge accuracy for each update rule (with break-even points against the hybrid ranking), escape mode on stuck queries, and the real judges overlaid.
4. **Cost–effectiveness plots** (C5) and the **router curve** against the random router (L5).
5. **Ablation tables** (Section 9.8).
6. **Released caches** of generations and judgments, so that every number can be reproduced without an API key or any API cost.
7. **Interactive demo** (Gradio) showing every pipeline step and every LLM role.
8. **Project report** in research-paper style: introduction, related work, method, experiments, results, analysis, limitations, conclusion.
9. **Presentation slides.**

---

## 14. Links and Resources

> Links were checked in October 2026. Star counts and code-release status may change.

### 14.1 Base project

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
| HyDE prompt templates (`promptor.py`) | <https://github.com/texttron/hyde/blob/main/src/hyde/promptor.py> |
| HyDE DL19 notebook | <https://github.com/texttron/hyde/blob/main/hyde-dl19.ipynb> |
| HyDE demo notebook | <https://github.com/texttron/hyde/blob/main/hyde-demo.ipynb> |
| Prebuilt Contriever MS MARCO index (2022) | <https://www.dropbox.com/s/dytqaqngaupp884/contriever_msmarco_index.tar.gz> |

### 14.2 Prior work: papers and code

| Work | Paper | Code |
|---|---|---|
| ReDE-RF (LLM relevance feedback for zero-shot dense retrieval) | <https://arxiv.org/abs/2410.21242> · <https://arxiv.org/pdf/2410.21242> · <https://arxiv.org/html/2410.21242> · <https://huggingface.co/papers/2410.21242> | Not publicly released at the time of writing |
| ADORE (iterative query expansion with retrieval-grounded relevance feedback) | <https://arxiv.org/abs/2606.13905> | — |
| LameR (LLMs are strong zero-shot retrievers) | <https://arxiv.org/abs/2304.14233> | — |
| Generative relevance feedback (Mackie et al.) | <https://arxiv.org/abs/2304.13157> | — |
| Generative and pseudo-relevant feedback for sparse, dense and learned sparse retrieval | <https://arxiv.org/abs/2305.07477> | — |
| Dense PRF: successes and pitfalls (Li et al., TOIS) | <https://arxiv.org/abs/2108.11044> · PDF: <https://arxiv.org/pdf/2108.11044> | — |
| LLM-VPRF | <https://arxiv.org/abs/2504.01448> · PDF: <https://arxiv.org/pdf/2504.01448> | — |
| When do generative query and document expansions fail? | <https://arxiv.org/abs/2309.08541> | — |
| A Framework for Selective Query Expansion (CIKM 2004) | <https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=481> (technical-report version) | — |
| CSQE (Corpus-Steered Query Expansion) — cited only | <https://arxiv.org/abs/2402.18031> · <https://aclanthology.org/2024.eacl-short.34.pdf> · <https://huggingface.co/papers/2402.18031> | <https://github.com/Yibin-Lei/CSQE> |
| Query2doc | <https://arxiv.org/abs/2303.07678> | — (simple to reimplement) |
| Contriever | <https://arxiv.org/abs/2112.09118> | <https://github.com/facebookresearch/contriever> · <https://huggingface.co/facebook/contriever> · <https://huggingface.co/facebook/contriever-msmarco> |
| RankGPT | <https://arxiv.org/abs/2304.09542> | <https://github.com/sunnweiwei/RankGPT> |
| RankZephyr / RankLLM | <https://arxiv.org/abs/2312.02724> | <https://github.com/castorini/rank_llm> |
| UMBRELA (LLM relevance assessor) | <https://arxiv.org/abs/2406.06519> | <https://github.com/castorini/umbrela> |
| Does UMBRELA Work on Other LLMs? | <https://arxiv.org/abs/2507.09483> | — |
| Benchmarking LLM-based Relevance Judgment Methods | <https://arxiv.org/abs/2504.12558> | — |

### 14.3 Datasets and benchmarks

| Resource | Link |
|---|---|
| BEIR paper | <https://arxiv.org/abs/2104.08663> |
| BEIR code and dataset list | <https://github.com/beir-cellar/beir> |
| BEIR BM25 evaluation example | <https://github.com/beir-cellar/beir/blob/main/examples/retrieval/evaluation/lexical/evaluate_bm25.py> |
| BEIR dataset download pattern | `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip` |
| ir_datasets | <https://github.com/allenai/ir_datasets> |
| ir_datasets BEIR catalogue | <https://ir-datasets.com/beir.html> |
| Pyserini prebuilt indexes (BM25, Contriever, BGE for BEIR) | <https://github.com/castorini/pyserini/blob/master/docs/prebuilt-indexes.md> |
| Pyserini BEIR reproduction commands and scores | <https://castorini.github.io/pyserini/2cr/beir.html> |

### 14.4 Tools, libraries and models

| Tool | Purpose | Link |
|---|---|---|
| bm25s | Fast pure-Python BM25 (our sparse retriever) | <https://github.com/xhluca/bm25s> |
| ir_measures | All evaluation metrics (nDCG, AP, P@k, R-Prec, RR, Bpref, Judged@k) | <https://github.com/terrierteam/ir_measures> · paper: <https://arxiv.org/abs/2111.13466> |
| Hugging Face Transformers | Contriever encoder on the CPU; tiny local judge for pipeline tests | <https://github.com/huggingface/transformers> |
| PyTorch | Deep learning backend, CPU build (the AMD RX 5600M is not supported) | <https://pytorch.org/get-started/locally/> |
| OpenAI Python SDK | Client for every OpenAI-compatible provider | <https://github.com/openai/openai-python> |
| DeepInfra | Default LLM provider (Llama-3.1-8B-Instruct, with log-probabilities) | <https://deepinfra.com> |
| OpenAI API | `gpt-6-luna` preset; models and prices | <https://platform.openai.com/docs/models> |
| Groq | Free-tier provider for development (no log-probabilities) | <https://console.groq.com/docs/openai> |
| OpenRouter | One key for many models (LLM-size study) | <https://openrouter.ai> |
| Gemini API (OpenAI compatibility) | Free-tier provider for quick checks | <https://ai.google.dev/gemini-api/docs/openai> |
| Llama-3.1-8B-Instruct | Main LLM (generator and judge), via API | <https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct> |
| Llama-3.2-3B-Instruct | Smaller model for the LLM-size study, via API | <https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct> |
| Qwen2.5-0.5B-Instruct | Tiny local judge for CPU pipeline tests (not used for results) | <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct> |
| diskcache | On-disk cache for LLM outputs | <https://github.com/grantjenks/python-diskcache> |
| FAISS | Vector-index study (Flat, IVF, HNSW) | <https://github.com/facebookresearch/faiss> |
| LightGBM | LambdaMART learning-to-rank; gradient-boosted router reference | <https://github.com/microsoft/LightGBM> |
| scikit-learn | Naive Bayes, logistic regression, k-means, agglomerative clustering | <https://scikit-learn.org> |
| Gradio | Interactive demo UI | <https://www.gradio.app> |
| Pyserini | Reference scores and prebuilt indexes (Linux / Colab; not used on Windows) | <https://github.com/castorini/pyserini> · paper: <https://cs.uwaterloo.ca/~jimmylin/publications/Lin_etal_SIGIR2021_Pyserini.pdf> |
| PyTerrier | Declarative IR pipelines: RM3, Bo1, KL query expansion; learning-to-rank (reference) | <https://github.com/terrier-org/pyterrier> · pipelines: <https://pyterrier.readthedocs.io/en/latest/pipeline_examples.html> · query expansion: <https://pyterrier.readthedocs.io/en/stable/rewrite.html> |
| vLLM | Self-hosted LLM serving with an OpenAI-compatible API (not used: self-hosting needs a supported GPU) | <https://github.com/vllm-project/vllm> |

### 14.5 Tutorials, explainers and other material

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

## 15. References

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
21. Bigdeli, A., Arabzadeh, N., Hamidi Rad, R., Ebrahimi, S., Clarke, C. L. A., & Bagheri, E. (2026). *ADORE: Iterative Query Expansion with Retrieval-Grounded Relevance Feedback.* arXiv:2606.13905.
22. Shen, T., Long, G., Geng, X., Tao, C., Zhou, T., & Jiang, D. (2023). *Large Language Models are Strong Zero-Shot Retriever.* arXiv:2304.14233.
23. Li, H., Mourad, A., Zhuang, S., Koopman, B., & Zuccon, G. (2023). *Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers: Successes and Pitfalls.* ACM Transactions on Information Systems. arXiv:2108.11044.
24. Li, H., Zhuang, S., Koopman, B., & Zuccon, G. (2025). *LLM-VPRF: Large Language Model Based Vector Pseudo Relevance Feedback.* arXiv:2504.01448.
25. Mackie, I., Chatterjee, S., & Dalton, J. (2023). *Generative Relevance Feedback with Large Language Models.* SIGIR 2023 (short paper). arXiv:2304.13157.
26. Mackie, I., Chatterjee, S., & Dalton, J. (2023). *Generative and Pseudo-Relevant Feedback for Sparse, Dense and Learned Sparse Retrieval.* arXiv:2305.07477.
27. Weller, O., Lo, K., Wadden, D., Lawrie, D., Van Durme, B., Cohan, A., & Soldaini, L. (2024). *When do Generative Query and Document Expansions Fail? A Comprehensive Study Across Methods, Retrievers, and Datasets.* EACL 2024. arXiv:2309.08541.
28. Cronen-Townsend, S., Zhou, Y., & Croft, W. B. (2004). *A Framework for Selective Query Expansion.* CIKM 2004.
29. Amati, G., Carpineto, C., & Romano, G. (2004). *Query Difficulty, Robustness, and Selective Application of Query Expansion.* ECIR 2004, LNCS 2997.
30. Llama Team, AI @ Meta (2024). *The Llama 3 Herd of Models.* arXiv:2407.21783.
31. Lù, X. H. (2024). *BM25S: Orders of magnitude faster lexical search via eager sparse scoring.* arXiv:2407.03618.
32. MacAvaney, S., Yates, A., Feldman, S., Downey, D., Cohan, A., & Goharian, N. (2021). *Simplified Data Wrangling with ir_datasets.* SIGIR 2021. arXiv:2103.02280.
33. Cohen, J. (1960). *A Coefficient of Agreement for Nominal Scales.* Educational and Psychological Measurement, 20(1), 37–46.
34. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 6(2), 65–70.

### BibTeX for the base paper and the closest prior work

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

---

## Appendix A. Changes from Version 1

| Area | Version 1 | Version 2 |
|---|---|---|
| Core claim | Adding the negative Rocchio term to ReDE-RF | Robust, complete LLM-judged feedback: a query-anchored update robust to judge errors, escape mode for stuck queries, and negative feedback tied to relevant documents per query. Orthogonal negatives are an ablation. Framing set by the week-0 oracle results (Section 9.9) |
| Evidence before API spending | None | Week-0 baselines and oracle study on SciFact and NFCorpus: +16 to +20 headroom, break-even judge accuracies, escape-mode gains, and the caveats that come with them |
| Positioning | ReDE-RF as the only close work | Adds ADORE, LameR, Mackie et al., Li et al. (TOIS), LLM-VPRF, Weller et al. and classic selective expansion; states what ReDE-RF already shows (TREC-COVID 65.6, judge-size ablation, HyDE_PRF) |
| Role of the LLM | Generator and judge | Generator, judge, negative-writer, rewriter, router signal (+ optional reranker) |
| Selective expansion (C2) | Binary classifier, accuracy/F1 | Three-way, cost-aware, LLM-aware router with adaptive depth (L5), evaluated against a random router at equal budget |
| Clustering (C3) | Contribution, including ambiguity handling | Ablation vs trimmed mean / medoid |
| C4 | Three FAISS indexes, full LTR | Hybrid kept; index study is a one-day table; LTR minimal and late, with the label-leakage rule |
| Cost (C5) | Output tokens | API requests, input and output tokens, dollars and latency |
| CSQE | Run as a baseline | Cited only |
| Datasets | SciFact, ArguAna, FiQA, TREC-COVID (+ optional NFCorpus, DL19, DBPedia) | SciFact, NFCorpus, FiQA, TREC-COVID (1,321 queries); ArguAna optional subsample; DL19 and DBPedia dropped |
| Hardware | Free Colab | One CPU-only Windows laptop (Ryzen 5 4600H, 16 GB RAM; its AMD RX 5600M is not usable by PyTorch); Contriever encoding on the CPU, once per corpus |
| Stack | Pyserini + vLLM, Colab | Pure Python on Windows; every LLM role through an OpenAI-compatible hosted API with an API key (DeepInfra default; OpenAI, Groq, OpenRouter, Gemini presets); everything cached |
| Models | Unspecified 7–8B model + an API model | Llama-3.1-8B-Instruct via API (in ReDE-RF's judge ablation); smaller and larger models via API for the size study |
| Compute budget | Not estimated | API requests, tokens and dollars: about $1.10 per HyDE seed and $0.70 for judging at the reference price; under about $10 in total |
| Rigor | 3 seeds for everything; tuning on one split | 3 seeds only for sampled generation; † on tuned SciFact; default weights also reported; pooled significance tests |
