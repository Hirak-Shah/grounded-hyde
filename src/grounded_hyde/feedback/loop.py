"""The judged-feedback search loop shared by ReDE-RF and Grounded HyDE.

One query:
1. Judge the top-k documents of the initial ranking.
2. Escape mode (max_rounds > 1): if nothing relevant was found, push the query
   away from the judged non-relevant documents, retrieve the next k *unjudged*
   documents, and judge those. Repeat until something relevant turns up or the
   rounds run out. (ReDE-RF instead falls back to the query or a HyDE vector.)
3. Build the final query vector from all judgments and search the index again.

The negative (gamma) term comes from the judged non-relevant documents ("corpus"), from vectors
supplied per query such as LLM-imagined near-miss passages ("imagined", add-on L3), or from both
with equal weight per source ("both").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..retrieval.dense import DenseIndex
from .judges import Judge
from .rocchio import average_update, rocchio


@dataclass
class FeedbackParams:
    k: int = 20                     # documents judged per round
    max_rounds: int = 1             # 1 = single round (ReDE-RF); >1 = escape mode
    threshold: float = 0.5          # P(relevant) >= threshold -> relevant
    neg_threshold: float | None = None  # if set, only P <= neg_threshold counts as non-relevant
    update: str = "rocchio"         # "rocchio" | "average" (ReDE-RF: positives only, plain mean)
    alpha: float = 1.0
    beta: float = 0.75
    gamma: float = 0.15
    delta: float = 0.0              # weight of the hypothetical documents (extra_vecs)
    neg_mode: str = "ortho"
    normalize_components: bool = True
    soft: bool = False              # weight documents by the judge's probability
    fallback: str = "query"         # no relevant doc at the end: "query" (use fallback_vec) | "negpush"
    neg_source: str = "corpus"      # gamma term: "corpus" (judged non-relevant) | "imagined" (neg_vecs) | "both"


@dataclass
class FeedbackTrace:
    judged: dict[str, float] = field(default_factory=dict)
    rounds: int = 0
    found_in_round: int | None = None   # first round that produced a relevant document


def _split(judged: dict[str, float], p: FeedbackParams):
    pos = {d: s for d, s in judged.items() if s >= p.threshold}
    neg_cut = p.threshold if p.neg_threshold is None else p.neg_threshold
    neg = {d: s for d, s in judged.items() if s < p.threshold and s <= neg_cut}
    return pos, neg


def _negatives(neg: dict[str, float], imagined, index: DenseIndex, p: FeedbackParams):
    """(negative vectors, weights or None) for the gamma term, following p.neg_source."""
    if p.neg_source not in ("corpus", "imagined", "both"):
        raise ValueError(f"neg_source must be 'corpus', 'imagined' or 'both', got {p.neg_source!r}")
    neg_ids = list(neg)
    corpus = index.vectors(neg_ids)
    corpus_w = np.array([1 - neg[d] for d in neg_ids] if p.soft else np.ones(len(neg_ids)), dtype=np.float64)
    has_imagined = imagined is not None and len(imagined) > 0
    if p.neg_source == "corpus" or (p.neg_source == "both" and not has_imagined):
        return corpus, (corpus_w if p.soft else None)
    if p.neg_source == "imagined" or not neg_ids or corpus_w.sum() <= 0:
        return (imagined if has_imagined else None), None
    # both: each source gets half of the weight, so 4 imagined passages are not drowned by 19 documents
    imagined = np.atleast_2d(np.asarray(imagined, dtype=np.float32))
    weights = np.concatenate([0.5 * corpus_w / corpus_w.sum(), np.full(len(imagined), 0.5 / len(imagined))])
    return np.vstack([corpus, imagined]), weights


def _vector(q_vec, pos, neg, index: DenseIndex, p: FeedbackParams, extra_vecs, fallback_vec, neg_vecs=None):
    pos_ids = list(pos)
    if p.update == "average":
        if not pos_ids:
            return fallback_vec
        return average_update(q_vec, index.vectors(pos_ids))
    if not pos_ids and p.fallback == "query":
        return fallback_vec
    negs, neg_weights = _negatives(neg, neg_vecs, index, p)
    return rocchio(
        q_vec,
        index.vectors(pos_ids),
        negs,
        extra_vecs,
        alpha=p.alpha, beta=p.beta, gamma=p.gamma, delta=p.delta,
        pos_weights=[pos[d] for d in pos_ids] if p.soft else None,
        neg_weights=neg_weights,
        neg_mode=p.neg_mode,
        normalize_components=p.normalize_components,
    )


def feedback_search(
    qid: str,
    q_vec: np.ndarray,
    initial: list[str],
    index: DenseIndex,
    judge: Judge,
    params: FeedbackParams,
    depth: int = 1000,
    extra_vecs: np.ndarray | None = None,
    fallback_vec: np.ndarray | None = None,
    remove_self: bool = False,
    neg_vecs: np.ndarray | None = None,
) -> tuple[list[tuple[str, float]], FeedbackTrace]:
    """Run judged feedback for one query; returns the final ranking and what was judged.

    q_vec: vector the update starts from (query, or a HyDE vector).
    initial: doc ids of the first-stage ranking, best first.
    fallback_vec: used when nothing relevant was found (default: q_vec).
    neg_vecs: extra negative vectors (e.g. imagined near-misses) for params.neg_source "imagined" / "both".
    Escape mode always pushes away from the judged corpus documents.
    """
    fallback_vec = q_vec if fallback_vec is None else fallback_vec
    self_ex = {qid} if remove_self else set()
    trace = FeedbackTrace()
    candidates = [d for d in initial if d not in self_ex][: params.k]

    for rnd in range(params.max_rounds):
        new = [d for d in candidates if d not in trace.judged]
        for d, s in zip(new, judge(qid, new)):
            if s is not None:
                trace.judged[d] = float(s)
        trace.rounds = rnd + 1
        pos, neg = _split(trace.judged, params)
        if pos:
            trace.found_in_round = rnd + 1
            break
        if rnd == params.max_rounds - 1:
            break
        # Escape: nothing relevant yet. Move away from the non-relevant documents and look further down.
        # With gamma = 0 this simply judges the next k documents of the query's own ranking.
        push = rocchio(q_vec, None, index.vectors(list(neg)), alpha=params.alpha, gamma=params.gamma,
                       neg_mode=params.neg_mode, normalize_components=params.normalize_components)
        exclude = set(trace.judged) | set(candidates) | self_ex
        candidates = [d for d, _ in index.search(push, k=params.k, exclude=[exclude])[0]]

    pos, neg = _split(trace.judged, params)
    v = _vector(q_vec, pos, neg, index, params, extra_vecs, fallback_vec, neg_vecs)
    hits = index.search(v, k=depth, exclude=[self_ex] if self_ex else None)[0]
    return hits, trace


def feedback_run(
    q_vecs: dict[str, np.ndarray],
    initial_run: dict[str, dict[str, float]],
    index: DenseIndex,
    judge: Judge,
    params: FeedbackParams,
    depth: int = 1000,
    extra_vecs: dict[str, np.ndarray] | None = None,
    fallback_vecs: dict[str, np.ndarray] | None = None,
    remove_self: bool = False,
    neg_vecs: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, FeedbackTrace]]:
    """feedback_search over every query in q_vecs; returns (run, traces)."""
    run, traces = {}, {}
    for qid, q_vec in q_vecs.items():
        initial = [d for d, _ in sorted(initial_run.get(qid, {}).items(), key=lambda x: -x[1])]
        hits, traces[qid] = feedback_search(
            qid, q_vec, initial, index, judge, params, depth,
            extra_vecs=(extra_vecs or {}).get(qid),
            fallback_vec=(fallback_vecs or {}).get(qid),
            remove_self=remove_self,
            neg_vecs=(neg_vecs or {}).get(qid),
        )
        run[qid] = dict(hits)
    return run, traces
