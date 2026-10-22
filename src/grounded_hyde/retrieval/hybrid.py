"""Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)."""

from __future__ import annotations

from . import Run


def rrf(runs: list[Run], k: int = 60, depth: int = 1000) -> Run:
    """Fuse runs with score(d) = sum over runs of 1 / (k + rank(d)), ranks starting at 1."""
    fused: Run = {}
    for qid in set().union(*runs):
        scores: dict[str, float] = {}
        for run in runs:
            ranked = sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:depth]
            for rank, (doc_id, _) in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        fused[qid] = dict(sorted(scores.items(), key=lambda x: -x[1])[:depth])
    return fused


def top_docs(run: Run, qid: str, k: int) -> list[str]:
    """The k highest-scoring doc ids of one query, best first."""
    return [d for d, _ in sorted(run.get(qid, {}).items(), key=lambda x: -x[1])[:k]]
