"""Route labels, routing policies and the budget-curve evaluation of L5 (v2 §6.5).

Routes: 0 = hybrid BM25 + Contriever (no LLM), 1 = HyDE (generation), 2 = Grounded HyDE
(generation + one batched judging request). A router ranks queries by how much the LLM is expected
to help and sends the top fraction b to an LLM route; sweeping b traces nDCG@10 against the share
of queries that call the LLM. Everything here works on per-query score matrices, so it is cheap and
exact: the curve at m queries is the hybrid total plus the gains of the m queries ranked first.
"""

from __future__ import annotations

import numpy as np

ROUTES = ("hybrid", "hyde", "grounded")
HYBRID, HYDE, GROUNDED = 0, 1, 2


def route_labels(scores: np.ndarray, eps: float) -> np.ndarray:
    """Cheapest route whose nDCG@10 is within eps of the query's best route (routes ordered by cost).

    scores: (n_queries, 3) per-query nDCG@10 of hybrid, HyDE, Grounded HyDE. A costlier route
    must win by more than eps to be the label, so ties go to the cheaper route.
    """
    best = scores.max(axis=1, keepdims=True)
    return np.argmax(scores >= best - eps, axis=1)


def binary_targets(scores: np.ndarray, eps: float) -> dict[str, np.ndarray]:
    """The two decisions of the cascade, each labelled cheapest-within-eps:

    llm:   Grounded HyDE beats the hybrid ranking by more than eps (worth calling the LLM at all);
    judge: Grounded HyDE beats HyDE alone by more than eps (worth the judging request once HyDE exists).
    """
    return {"llm": (scores[:, GROUNDED] > scores[:, HYBRID] + eps).astype(int),
            "judge": (scores[:, GROUNDED] > scores[:, HYDE] + eps).astype(int)}


def _order(priority: np.ndarray) -> np.ndarray:
    """Indices by descending priority; ties keep the input order (stable), so curves are reproducible."""
    return np.argsort(-np.asarray(priority, dtype=float), kind="stable")


def budget_curve(scores: np.ndarray, priority: np.ndarray, llm_route: np.ndarray | int,
                 tokens: np.ndarray | None = None, base_tokens: np.ndarray | float = 0.0) -> dict[str, np.ndarray]:
    """Send the m highest-priority queries to their LLM route, the rest to the hybrid ranking, for m = 0..n.

    llm_route: the route (1 or 2) each query takes when it is sent to the LLM (an int for all).
    tokens: (n, 3) LLM tokens per query and route (route 0 = 0); base_tokens: tokens every query pays
    anyway (e.g. the familiarity probe). Returns {"frac", "ndcg", "tokens"} with n + 1 points.
    """
    n = len(scores)
    route = np.broadcast_to(np.asarray(llm_route), (n,))
    rows = np.arange(n)
    gain = scores[rows, route] - scores[:, HYBRID]
    order = _order(priority)
    ndcg = (scores[:, HYBRID].sum() + np.concatenate([[0.0], np.cumsum(gain[order])])) / n
    out = {"frac": np.arange(n + 1) / n, "ndcg": ndcg}
    if tokens is not None:
        extra = tokens[rows, route]
        base = float(np.sum(np.broadcast_to(base_tokens, (n,))))
        out["tokens"] = (base + np.concatenate([[0.0], np.cumsum(extra[order])])) / n
    return out


def stratify(priority: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
    """Priority -> percentile rank within its group (dataset), in (0, 1].

    Pooling several datasets by raw scores would let a router spend the budget on whichever dataset
    its (separately trained, leave-one-dataset-out) model scores highest. Ranking within each dataset
    gives every dataset the same share of LLM calls at every budget, so a pooled curve measures
    per-query routing only. Within a single group the order is unchanged.
    """
    from scipy.stats import rankdata

    p = np.asarray(priority, dtype=float)
    if groups is None:
        return p
    groups = np.asarray(groups)
    out = np.empty(len(p))
    for g in np.unique(groups):
        m = groups == g
        out[m] = rankdata(p[m], method="average") / m.sum()
    return out


def oracle_curve(scores: np.ndarray, routes: tuple[int, ...] = (HYDE, GROUNDED),
                 tokens: np.ndarray | None = None, groups: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The best possible router at each budget: queries sorted by their true gain over the hybrid
    ranking, each sent to its best route among `routes` (exactly m queries sent, as for every router).
    With `groups`, the gain is ranked within each group (see stratify), like the routers it bounds."""
    sub = scores[:, list(routes)]
    best = np.asarray(routes)[np.argmax(sub, axis=1)]
    gain = sub.max(axis=1) - scores[:, HYBRID]
    return budget_curve(scores, stratify(gain, groups), best, tokens)


def random_curve(scores: np.ndarray, llm_route: int = GROUNDED, draws: int = 2000, seed: int = 0,
                 band: tuple[float, float] = (5, 95), groups: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """A random router at equal budget: the expected curve (a straight line from never to always
    sending to `llm_route`), a percentile band over random orderings, and each ordering's area
    (for a permutation test). With `groups`, each draw orders queries randomly within each group,
    like the stratified routers (see stratify)."""
    n = len(scores)
    gain = scores[:, llm_route] - scores[:, HYBRID]
    expected = scores[:, HYBRID].mean() + np.arange(n + 1) / n * gain.sum() / n
    rng = np.random.default_rng(seed)
    sims = np.empty((draws, n + 1))
    for i in range(draws):
        order = rng.permutation(n) if groups is None else _order(stratify(rng.random(n), groups))
        sims[i] = np.concatenate([[0.0], np.cumsum(gain[order])])
    sims = (scores[:, HYBRID].sum() + sims) / n
    lo, hi = np.percentile(sims, band, axis=0)
    return {"frac": np.arange(n + 1) / n, "ndcg": expected, "lo": lo, "hi": hi, "areas": sims.mean(axis=1)}


def p_vs_random(curve: dict[str, np.ndarray], random: dict[str, np.ndarray]) -> float:
    """One-sided permutation p-value: share of random orderings whose area is at least the router's."""
    areas = random["areas"]
    return float((1 + np.sum(areas >= area(curve) - 1e-12)) / (1 + len(areas)))


def at_budget(curve: dict[str, np.ndarray], frac: float, key: str = "ndcg") -> float:
    """Curve value at a share of queries sent to the LLM (nearest point at or below `frac`)."""
    n = len(curve["frac"]) - 1
    return float(curve[key][int(np.floor(frac * n + 1e-9))])


def area(curve: dict[str, np.ndarray]) -> float:
    """Mean nDCG@10 over all budgets 0..100% (area under the budget curve)."""
    return float(np.mean(curve["ndcg"]))


def headroom_captured(router: dict, random: dict, oracle: dict) -> float:
    """(area of router − area of random) / (area of oracle − area of random): 0 = random, 1 = oracle."""
    denom = area(oracle) - area(random)
    return (area(router) - area(random)) / denom if denom > 0 else float("nan")


def route_by_threshold(p_llm: np.ndarray, p_judge: np.ndarray | None, t_llm: float = 0.5,
                       t_judge: float = 0.5) -> np.ndarray:
    """The cascade's routes at fixed thresholds: hybrid unless P(llm) >= t_llm; then Grounded HyDE if
    P(judge) >= t_judge (or always, without a stage-B model), else HyDE alone."""
    routes = np.zeros(len(p_llm), dtype=int)
    send = np.asarray(p_llm) >= t_llm
    if p_judge is None:
        routes[send] = GROUNDED
    else:
        routes[send] = np.where(np.asarray(p_judge)[send] >= t_judge, GROUNDED, HYDE)
    return routes
