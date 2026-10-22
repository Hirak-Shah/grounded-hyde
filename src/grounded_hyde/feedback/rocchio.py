"""Query-vector updates in embedding space.

`rocchio` is the Grounded HyDE update:

    v' = alpha * q + beta * centroid(R) - gamma * n + delta * centroid(H)

where R are judged-relevant documents, H are hypothetical documents, and n is the
centroid of judged non-relevant documents. Two choices differ from textbook Rocchio:

* normalize_components: Contriever vectors are unnormalized and queries and
  documents have different norms, so each component is L2-normalized before
  mixing. Otherwise alpha/beta/gamma do not mean what they say.
* neg_mode="ortho": top-ranked non-relevant documents share the query's topic with
  the relevant ones, so subtracting their centroid also subtracts the topic. The
  orthogonal mode first removes from n its component in span(q, centroid(R)), so
  the negative term only pushes away from what the non-relevant documents do
  *not* share with the evidence of relevance.

`average_update` is the plain mean used by HyDE and ReDE-RF.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > EPS else v


def centroid(vecs, weights=None, normalize_each: bool = True) -> np.ndarray | None:
    """Weighted mean of row vectors, or None when there are none (or all weights are 0)."""
    if vecs is None or len(vecs) == 0:
        return None
    x = np.atleast_2d(np.asarray(vecs, dtype=np.float64))
    if normalize_each:
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.sum() <= EPS:
        return None
    return (w[:, None] * x).sum(0) / w.sum()


def project_out(v: np.ndarray, anchors: list[np.ndarray]) -> np.ndarray:
    """Remove from v its component in the span of the anchor vectors (Gram-Schmidt)."""
    basis: list[np.ndarray] = []
    for a in anchors:
        a = a - sum((a @ b) * b for b in basis)
        if np.linalg.norm(a) > 1e-8:
            basis.append(unit(a))
    return v - sum((v @ b) * b for b in basis) if basis else v


def rocchio(
    q: np.ndarray,
    pos=None,
    neg=None,
    extra=None,
    *,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.15,
    delta: float = 0.0,
    pos_weights=None,
    neg_weights=None,
    neg_mode: str = "plain",
    normalize_components: bool = True,
) -> np.ndarray:
    """Return the updated (unit-length) query vector. See the module docstring."""
    if neg_mode not in ("plain", "ortho"):
        raise ValueError(f"neg_mode must be 'plain' or 'ortho', got {neg_mode!r}")
    prep = unit if normalize_components else (lambda v: v)

    qv = prep(np.asarray(q, dtype=np.float64))
    v = alpha * qv

    p = centroid(pos, pos_weights, normalize_components)
    if p is not None:
        p = prep(p)
        v = v + beta * p

    h = centroid(extra, None, normalize_components)
    if h is not None and delta:
        v = v + delta * prep(h)

    n = centroid(neg, neg_weights, normalize_components)
    if n is not None and gamma:
        n = prep(n)
        if neg_mode == "ortho":
            n = project_out(n, [qv] + ([p] if p is not None else []))
        v = v - gamma * n

    return unit(v).astype(np.float32)


def average_update(q: np.ndarray, docs=None) -> np.ndarray:
    """HyDE / ReDE-RF update: plain mean of the raw query vector and the document vectors."""
    q = np.asarray(q, dtype=np.float64)
    if docs is None or len(docs) == 0:
        return q.astype(np.float32)
    x = np.atleast_2d(np.asarray(docs, dtype=np.float64))
    return ((q + x.sum(0)) / (1 + len(x))).astype(np.float32)
