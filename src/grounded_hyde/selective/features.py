"""Router features (L5): query-performance predictors, query TF-IDF and LLM signals.

Feature groups, by when they are available and what they cost:

* ``qpp_pre`` (before retrieval, free): query length, IDF statistics, SCQ and ICTF, from the
  corpus statistics of the same bm25s tokenization BM25 uses (stopwords, Snowball stemmer).
* ``qpp_post`` (after the first-stage runs, free): BM25 vs Contriever top-10/top-100 overlap,
  score spread between ranks 1 and 10, and NQC-style score dispersion of each run.
* ``tfidf`` (free): the query text itself; vectorized inside each training fold (classifier.py).
* ``familiarity`` (one short LLM request): the model rates how much it knows about the query's
  topic (prompts.FAMILIARITY, 0-3) in one output token. The feature is the expected rating over
  the digits 0-3 from the first token's log-probabilities (renormalized over the digits among the
  top tokens), or the stated digit when the provider returns no log-probabilities.
* ``hyde`` (after HyDE generation): dispersion of the N hypothetical-document embeddings, their
  similarity to the query, and the overlap of the HyDE top-10 with the hybrid top-10.
* ``judge`` (after judging): the batched judge's relevant rate on the hybrid top-k, replayed from
  the LLM cache (APIBatchJudge on a cache-only client, so no request is ever sent).

Every LLM signal is read through LLMClient, so it is cached under the full request like any other call.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import bm25s
import numpy as np
import Stemmer

from ..llm import LLMClient
from ..prompts import FAMILIARITY, hyde_messages

FEATURE_GROUPS: dict[str, list[str]] = {
    "qpp_pre": ["q_words", "q_terms", "oov_frac", "idf_max", "idf_mean", "idf_min", "idf_std",
                "scq_sum", "scq_mean", "scq_max", "ictf_mean"],
    "qpp_post": ["overlap10", "overlap100", "bm25_top1", "bm25_spread", "bm25_nqc",
                 "contriever_top1", "contriever_spread", "contriever_nqc"],
    "tfidf": [],  # the query text; vectorized per training fold in classifier.py
    "familiarity": ["fam_expected", "fam_p_high"],
    "hyde": ["hyde_disp", "hyde_q_sim", "hyde_overlap10", "hyde_words"],
    "judge": ["judge_rel_rate", "judge_mean_p", "judge_rel_top5", "judge_first_rel"],
}

# When each group is known, i.e. which LLM cost has been paid before the router can read it.
AVAILABILITY = {
    "qpp_pre": "before retrieval (free)",
    "qpp_post": "after BM25 + Contriever (free)",
    "tfidf": "query text (free)",
    "familiarity": "1 short LLM request per query",
    "hyde": "after HyDE generation",
    "judge": "after judging",
}


# --- Pre-retrieval QPP --------------------------------------------------------------------

@dataclass
class TermStats:
    """Corpus statistics of the BM25 tokenization: document and collection frequency per term."""
    vocab: dict[str, int]
    df: np.ndarray
    cf: np.ndarray
    n_docs: int
    n_tokens: int
    stopwords: str = "en"
    stemmer: str = "english"

    def tokenize(self, text: str) -> list[str]:
        stem = Stemmer.Stemmer(self.stemmer) if self.stemmer else None
        return bm25s.tokenize([text], stopwords=self.stopwords, stemmer=stem, return_ids=False,
                              show_progress=False)[0]


def term_stats(texts: list[str], stopwords: str = "en", stemmer: str = "english") -> TermStats:
    """Same tokenizer settings as retrieval/bm25.py, so IDF here is the IDF BM25 scores with."""
    stem = Stemmer.Stemmer(stemmer) if stemmer else None
    tok = bm25s.tokenize(texts, stopwords=stopwords, stemmer=stem, show_progress=False)
    v = len(tok.vocab)
    df, cf = np.zeros(v, dtype=np.int64), np.zeros(v, dtype=np.int64)
    for ids in tok.ids:
        ids = np.asarray(ids, dtype=np.int64)
        cf += np.bincount(ids, minlength=v)
        df[np.unique(ids)] += 1
    return TermStats(dict(tok.vocab), df, cf, len(texts), int(cf.sum()), stopwords, stemmer)


def bm25_idf(df: np.ndarray | float, n_docs: int) -> np.ndarray | float:
    """Lucene's BM25 IDF, as bm25s computes it with method="lucene"."""
    return np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def qpp_pre(query: str, stats: TermStats) -> dict[str, float]:
    """Query length, IDF max/mean/min/std, SCQ sum/mean/max (Zhao et al. 2008) and mean ICTF.

    Terms not in the corpus are left out of the statistics (and counted in oov_frac); a query with
    no known term gets zeros. Repeated terms count once.
    """
    terms = stats.tokenize(query)
    known = [stats.vocab[t] for t in dict.fromkeys(terms) if t in stats.vocab]
    out = {"q_words": float(len(query.split())), "q_terms": float(len(terms)),
           "oov_frac": 1.0 - len(known) / len(set(terms)) if terms else 1.0}
    if not known:
        return out | {k: 0.0 for k in FEATURE_GROUPS["qpp_pre"] if k not in out}
    df, cf = stats.df[known].astype(float), stats.cf[known].astype(float)
    idf = bm25_idf(df, stats.n_docs)
    scq = (1.0 + np.log(cf)) * np.log(1.0 + stats.n_docs / df)
    ictf = np.log(stats.n_tokens / cf)
    return out | {"idf_max": float(idf.max()), "idf_mean": float(idf.mean()), "idf_min": float(idf.min()),
                  "idf_std": float(idf.std()), "scq_sum": float(scq.sum()), "scq_mean": float(scq.mean()),
                  "scq_max": float(scq.max()), "ictf_mean": float(ictf.mean())}


# --- Post-retrieval QPP (first-stage runs, no LLM) ----------------------------------------

def ranked(docs: dict[str, float], k: int | None = None) -> list[tuple[str, float]]:
    """(doc_id, score) best first; ties broken by doc id so the order is reproducible."""
    out = sorted(docs.items(), key=lambda x: (-x[1], x[0]))
    return out[:k] if k else out


def overlap(a: list[str], b: list[str], k: int) -> float:
    """|top-k of a ∩ top-k of b| / k."""
    return len(set(a[:k]) & set(b[:k])) / k


def _score_stats(hits: list[tuple[str, float]], prefix: str, k_nqc: int = 100) -> dict[str, float]:
    scores = np.array([s for _, s in hits], dtype=float)
    if len(scores) == 0:
        return {f"{prefix}_top1": 0.0, f"{prefix}_spread": 0.0, f"{prefix}_nqc": 0.0}
    top = scores[:k_nqc]
    s10 = scores[min(9, len(scores) - 1)]
    mean = float(np.abs(top).mean())
    return {f"{prefix}_top1": float(scores[0]), f"{prefix}_spread": float(scores[0] - s10),
            f"{prefix}_nqc": float(top.std() / mean) if mean > 0 else 0.0}


def qpp_post(bm25: dict[str, float], contriever: dict[str, float]) -> dict[str, float]:
    """Agreement of the two first-stage rankings and how peaked each score distribution is.

    NQC here is std / mean of the top-100 scores (Shtok et al. normalize by the corpus score;
    the mean of the top-100 is a stand-in that needs no full-corpus scoring).
    """
    b, c = ranked(bm25), ranked(contriever)
    ids_b, ids_c = [d for d, _ in b], [d for d, _ in c]
    return {"overlap10": overlap(ids_b, ids_c, 10), "overlap100": overlap(ids_b, ids_c, 100),
            **_score_stats(b, "bm25"), **_score_stats(c, "contriever")}


# --- LLM signal 1: familiarity probe ----------------------------------------------------------

DIGITS = ("0", "1", "2", "3")


def familiarity_request(query: str, logprobs: bool = True) -> dict:
    """Keyword arguments for LLMClient.chat / .cached (temperature 0, one output token)."""
    return dict(messages=[{"role": "user", "content": FAMILIARITY.format(query)}], temperature=0.0,
                max_tokens=1, top_logprobs=5 if logprobs else None)


def familiarity_score(record: dict | None) -> dict[str, float]:
    """{"fam_expected", "fam_p_high", "fam_stated"} from one cached answer; NaN when nothing usable."""
    nan = float("nan")
    if record is None:
        return {"fam_expected": nan, "fam_p_high": nan, "fam_stated": nan}
    match = re.search(r"[0-3]", record.get("text") or "")
    stated = float(match.group()) if match else nan
    probs: dict[int, float] = {}
    for token, lp in (record.get("top_logprobs") or {}).items():
        t = token.strip()
        if t in DIGITS:
            probs[int(t)] = max(probs.get(int(t), 0.0), math.exp(lp))
    total = sum(probs.values())
    if total > 0:
        expected = sum(d * p for d, p in probs.items()) / total
        p_high = sum(p for d, p in probs.items() if d >= 2) / total
    else:
        expected, p_high = stated, (float(stated >= 2) if not math.isnan(stated) else nan)
    return {"fam_expected": expected, "fam_p_high": p_high, "fam_stated": stated}


def familiarity(client: LLMClient, queries: dict[str, str]) -> dict[str, dict[str, float]]:
    """Probe every query (concurrently, rate-limited, cached); {qid: familiarity_score(...)}."""
    qids = list(queries)
    records = client.map([familiarity_request(queries[q], client.supports_logprobs) for q in qids])
    return {q: familiarity_score(r) for q, r in zip(qids, records)}


def familiarity_from_cache(client: LLMClient, queries: dict[str, str]) -> dict[str, dict]:
    """{qid: familiarity_score(...) | {"probe_tokens"}} from cache hits only (NaN when missing)."""
    out = {}
    for q, text in queries.items():
        record = client.cached(**familiarity_request(text, client.supports_logprobs))
        tokens = (record["prompt_tokens"] + record["completion_tokens"]) if record else float("nan")
        out[q] = familiarity_score(record) | {"probe_tokens": tokens}
    return out


# --- LLM signal 2: hypothetical documents -----------------------------------------------------

def _unit(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def hyde_features(q_vec: np.ndarray, doc_vecs: np.ndarray, hyde_top: list[str], hybrid_top: list[str],
                  docs: list[str] | None = None) -> dict[str, float]:
    """hyde_disp: mean pairwise cosine distance among the hypothetical documents (0 = all the same);
    hyde_q_sim: their mean cosine with the query; hyde_overlap10: HyDE top-10 ∩ hybrid top-10."""
    d = _unit(doc_vecs)
    n = len(d)
    if n >= 2:
        sims = d @ d.T
        disp = float(1.0 - (sims.sum() - np.trace(sims)) / (n * (n - 1)))
    else:
        disp = 0.0
    q_sim = float((d @ _unit(q_vec)[0]).mean()) if n else 0.0
    words = float(np.mean([len(t.split()) for t in docs])) if docs else 0.0
    return {"hyde_disp": disp, "hyde_q_sim": q_sim, "hyde_overlap10": overlap(hyde_top, hybrid_top, 10),
            "hyde_words": words}


def hyde_request(task: str, query: str, n: int, temperature: float, max_tokens: int, seed: int) -> dict:
    """The request HyDE.generate_all sends for one query when the provider returns n samples at once."""
    return dict(messages=hyde_messages(task, query), seed=seed, n=n, temperature=temperature,
                max_tokens=max_tokens)


# --- LLM signal 3: the judge, replayed from the cache ----------------------------------------

class CacheMiss(RuntimeError):
    pass


def cache_only(client: LLMClient) -> LLMClient:
    """Make `client` answer from its disk cache only: a request that is not cached raises CacheMiss
    instead of reaching the API (judges and HyDE run unchanged on top of it)."""
    def _no_api(params: dict):
        raise CacheMiss(f"not in the LLM cache: {params.get('model')} request")

    client._create = _no_api
    return client


def judge_features(probs: list[float], threshold: float) -> dict[str, float]:
    """The judge's view of the initial top-k: share judged relevant (P >= threshold), mean P,
    share relevant in the top 5, and the rank of the first relevant document (k + 1 if none)."""
    p = np.asarray(probs, dtype=float)
    if len(p) == 0:
        return {"judge_rel_rate": float("nan"), "judge_mean_p": float("nan"),
                "judge_rel_top5": float("nan"), "judge_first_rel": float("nan")}
    rel = p >= threshold
    return {"judge_rel_rate": float(rel.mean()), "judge_mean_p": float(p.mean()),
            "judge_rel_top5": float(rel[:5].mean()),
            "judge_first_rel": float(np.argmax(rel) + 1 if rel.any() else len(p) + 1)}


def _tokens(record: dict | None) -> float:
    return float(record["prompt_tokens"] + record["completion_tokens"]) if record else float("nan")


def _counted(before: dict, after: dict) -> tuple[int, int]:
    """(requests, tokens) between two Usage.as_dict() snapshots."""
    tokens = (after["prompt_tokens"] + after["completion_tokens"]
              - before["prompt_tokens"] - before["completion_tokens"])
    return after["calls"] - before["calls"], tokens


# --- Everything for one dataset ---------------------------------------------------------------

def run_names(cfg: dict) -> dict[str, str]:
    """Run-file stems of the three routes (and the first-stage runs) for the configured LLM."""
    provider = cfg["llm"]["provider"]
    p = cfg["llm"]["providers"][provider]
    model = re.sub(r"[^A-Za-z0-9._-]+", "-", (cfg["llm"].get("model") or p["model"]).split("/")[-1])
    h = cfg["llm"]["hyde"]
    judge = f"grounded.{provider}.{model}" + (".batch" if cfg["judge"].get("mode") == "batch" else "")
    return {"hybrid": "hybrid", "hyde": f"hyde.{model}.n{h['n']}.s{h['seed']}",
            "grounded": f"{judge}.rocchio.g0.15.ortho.hyde", "bm25": "bm25", "contriever": "contriever"}


def build_features(name: str, cfg: dict, split: str = "test", log=print):
    """One row per evaluated query of `name`: every feature group plus the LLM cost of each route.

    Reads the run files and HyDE documents in runs/<name>/, and the LLM cache through cache-only
    clients, so it never sends a request: run the familiarity probe first (run_router.py --probe).
    Hypothetical-document embeddings are encoded once and kept in cache/router/.
    Cost columns: probe_tokens; hyde_requests / hyde_tokens (generation); judge_requests /
    judge_tokens (the batched judge pass over the hybrid top-k).
    """
    import json

    import pandas as pd

    from ..config import repo_path, resolve_device
    from ..data import load_dataset
    from ..evaluate import read_trec_run
    from ..llm import make_client, make_judge
    from ..retrieval.dense import ContrieverEncoder
    from ..retrieval.hybrid import top_docs

    ds = load_dataset(name, split)
    qids = ds.query_ids
    names = run_names(cfg)
    runs_dir = repo_path(cfg["paths"]["runs"], name)
    runs = {k: read_trec_run(runs_dir / f"{v}.{split}.run") for k, v in names.items() if k != "grounded"}
    with open(runs_dir / f"{names['hyde']}.{split}.docs.jsonl", encoding="utf-8") as f:
        hyde_docs = {r["qid"]: r["docs"] for r in map(json.loads, f)}

    log(f"{name}: term statistics over {len(ds.doc_ids):,} documents")
    stats = term_stats(ds.doc_texts)

    # Contriever embeddings of the queries and of every hypothetical document (cached).
    emb_path = repo_path(cfg["paths"]["cache"], "router", f"{name}.{names['hyde']}.{split}.emb.npz")
    if emb_path.exists():
        z = np.load(emb_path, allow_pickle=False)
        q_mat, d_mat, counts = z["q"], z["d"], z["counts"]
        assert list(z["qids"]) == qids, f"{emb_path} is for other queries; delete it"
    else:
        e = cfg["encoder"]
        enc = ContrieverEncoder(e["model"], resolve_device(cfg.get("device", "auto")), e["max_length"],
                                e["batch_size"])
        log(f"{name}: encoding {len(qids)} queries and their hypothetical documents")
        q_mat = enc.encode([ds.queries[q] for q in qids])
        flat = [d for q in qids for d in hyde_docs.get(q, [])]
        counts = np.array([len(hyde_docs.get(q, [])) for q in qids])
        d_mat = enc.encode(flat, show_progress=True)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(emb_path, qids=np.array(qids), q=q_mat, d=d_mat, counts=counts)
    offsets = np.concatenate([[0], np.cumsum(counts)])

    # LLM signals, from the cache only.
    client = cache_only(make_client(cfg))
    fam = familiarity_from_cache(client, {q: ds.queries[q] for q in qids})
    h = cfg["llm"]["hyde"]
    judge = make_judge(cfg, ds.task, backend="api", mode=cfg["judge"].get("mode"))
    cache_only(judge.client)
    threshold = (cfg["judge"].get("batch_threshold", cfg["feedback"]["threshold"])
                 if cfg["judge"].get("mode") == "batch" else cfg["feedback"]["threshold"])
    k = cfg["feedback"]["k"]

    rows, misses = [], Counter()
    for i, q in enumerate(qids):
        text = ds.queries[q]
        row = {"dataset": name, "qid": q, "query": text}
        row |= qpp_pre(text, stats)
        row |= qpp_post(runs["bm25"].get(q, {}), runs["contriever"].get(q, {}))
        row |= {c: v for c, v in fam[q].items() if c != "fam_stated"}
        hybrid_top = top_docs(runs["hybrid"], q, 10)
        row |= hyde_features(q_mat[i], d_mat[offsets[i]:offsets[i + 1]], top_docs(runs["hyde"], q, 10),
                             hybrid_top, hyde_docs.get(q))
        # HyDE generation cost: the n-sample request, plus single-sample top-ups if it came back short.
        rec = client.cached(**hyde_request(ds.task, text, h["n"], h["temperature"], h["max_tokens"], h["seed"]))
        n_got = len(rec["texts"]) if rec else 0
        extra = [client.cached(messages=hyde_messages(ds.task, text), seed=h["seed"] + 1000 + j,
                               temperature=h["temperature"], max_tokens=h["max_tokens"]) for j in range(n_got, h["n"])]
        misses["hyde"] += rec is None
        row |= {"hyde_requests": 1 + len(extra), "hyde_tokens": _tokens(rec) + sum(_tokens(r) for r in extra)}
        # The batched judge pass over the hybrid top-k, replayed: same documents, same order, same requests.
        top_k = [d for d in top_docs(runs["hybrid"], q, k + 1) if not (ds.remove_self and d == q)][:k]
        before = judge.usage.as_dict()
        try:
            probs = judge(text, [ds.doc_text(d) for d in top_k])
        except CacheMiss:
            probs = []
            misses["judge"] += 1
        calls, tokens = _counted(before, judge.usage.as_dict())
        row |= judge_features(probs, threshold) | {"judge_requests": calls if probs else float("nan"),
                                                    "judge_tokens": tokens if probs else float("nan")}
        misses["familiarity"] += math.isnan(fam[q]["fam_expected"])
        rows.append(row)
    log(f"{name}: {len(qids)} queries; cache misses: familiarity {misses['familiarity']}, "
        f"HyDE {misses['hyde']}, judge {misses['judge']}")
    return pd.DataFrame(rows)
