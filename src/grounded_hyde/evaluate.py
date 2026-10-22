"""Evaluation with ir_measures, significance tests, and TREC run-file I/O.

Results are always judged against the official human qrels, never an LLM.
"""

from __future__ import annotations

from pathlib import Path

import ir_measures
import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .retrieval import Run

Qrels = dict[str, dict[str, int]]

DEFAULT_MEASURES = ["nDCG@10", "AP@1000", "R@100", "P@10", "RR@10", "Bpref", "Judged@10"]


def per_query(run: Run, qrels: Qrels, measures: list[str] = DEFAULT_MEASURES) -> dict[str, dict[str, float]]:
    """{measure: {qid: value}} over every query in qrels; a query missing from the run scores 0."""
    parsed = [ir_measures.parse_measure(m) for m in measures]
    out = {m: {qid: 0.0 for qid in qrels} for m in measures}
    names = {str(p): m for p, m in zip(parsed, measures)}
    # Empty rankings (e.g. a BM25 query of only stopwords) score 0 via the default above;
    # passing them on makes ir_measures' Judged@k divide by zero.
    run = {q: docs for q, docs in run.items() if docs}
    for r in ir_measures.iter_calc(parsed, qrels, run):
        out[names[str(r.measure)]][r.query_id] = float(r.value)
    return out


def evaluate(run: Run, qrels: Qrels, measures: list[str] = DEFAULT_MEASURES) -> dict[str, float]:
    """Mean of each measure over all qrels queries (missing queries count as 0, unlike trec_eval)."""
    return {m: float(np.mean(list(v.values()))) for m, v in per_query(run, qrels, measures).items()}


def paired_test(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """Two-sided paired t-test and Wilcoxon signed-rank test of per-query scores a vs b."""
    qids = sorted(set(a) & set(b))
    x = np.array([a[q] for q in qids])
    y = np.array([b[q] for q in qids])
    t_p = float(stats.ttest_rel(x, y).pvalue) if np.any(x != y) else 1.0
    w_p = float(stats.wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0
    return {"n": len(qids), "mean_a": x.mean(), "mean_b": y.mean(), "delta": x.mean() - y.mean(),
            "t_p": t_p, "wilcoxon_p": w_p}


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted.tolist()


def residualize(run: Run, qrels: Qrels, judged: dict[str, set[str]]) -> tuple[Run, Qrels]:
    """Residual-collection evaluation: drop documents seen during feedback from run and qrels."""
    run_r = {q: {d: s for d, s in docs.items() if d not in judged.get(q, set())} for q, docs in run.items()}
    qrels_r = {q: {d: r for d, r in docs.items() if d not in judged.get(q, set())} for q, docs in qrels.items()}
    return run_r, qrels_r


def judge_agreement(judgments: dict[str, dict[str, float]], qrels: Qrels, threshold: float = 0.5) -> dict:
    """How well relevance judgments {qid: {doc_id: P(relevant)}} agree with the qrels, over the judged pairs.

    A judgment says relevant when P >= threshold; a pair missing from the qrels counts as non-relevant.
    Precision, recall and the false-positive rate are NaN when undefined; so is kappa when both
    labelings are constant and equal.
    """
    pairs = [(q, d) for q, docs in judgments.items() for d in docs]
    nan = float("nan")
    if not pairs:
        return {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "accuracy": nan, "precision": nan,
                "recall": nan, "fpr": nan, "kappa": nan}
    y_true = [int(qrels.get(q, {}).get(d, 0) >= 1) for q, d in pairs]
    y_pred = [int(judgments[q][d] >= threshold) for q, d in pairs]
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    kappa = float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true) | set(y_pred)) > 1 else nan
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / len(pairs),
            "precision": tp / (tp + fp) if tp + fp else nan,
            "recall": tp / (tp + fn) if tp + fn else nan,
            "fpr": fp / (fp + tn) if fp + tn else nan,
            "kappa": kappa}


def write_trec_run(run: Run, path: str | Path, tag: str = "run") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, docs in run.items():
            for rank, (doc_id, score) in enumerate(sorted(docs.items(), key=lambda x: -x[1]), start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {tag}\n")


def read_trec_run(path: str | Path) -> Run:
    run: Run = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, doc_id, _, score, _ = line.split()
            run.setdefault(qid, {})[doc_id] = float(score)
    return run


def markdown_table(rows: list[dict], columns: list[str], digits: int = 4) -> str:
    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
