"""Check batched judging against pointwise judging before using it for full runs.

Takes the queries whose pointwise judgments of the hybrid top-k are all in the cache (so no new
pointwise calls are made), judges the same documents in batch mode (one request per query), and compares:
- agreement between the two judges (hard labels, Cohen's kappa, correlation of the probabilities);
- each judge against the qrels;
- the feedback results each one gives (single round; same queries, same documents);
- requests, tokens and time.

    python scripts/validate_batch_judge.py --dataset scifact
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import DATASETS
from grounded_hyde.evaluate import evaluate, judge_agreement, markdown_table, read_trec_run
from grounded_hyde.feedback.loop import FeedbackParams, feedback_run
from grounded_hyde.llm import APIBatchJudge, APIJudge, make_client
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.hybrid import top_docs


class StoredJudge:
    """Replays stored judgments {qid: {doc: P}}; unknown documents are left out (None)."""

    def __init__(self, store):
        self.store = store

    def __call__(self, qid, doc_ids):
        return [self.store.get(qid, {}).get(d) for d in doc_ids]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default=None, help="judge model (default: judge.model, else the llm model)")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    jcfg, k, threshold = cfg["judge"], cfg["feedback"]["k"], cfg["feedback"]["threshold"]
    model = args.model or jcfg.get("model")
    task = DATASETS[args.dataset]["task"]

    point = APIJudge(make_client(cfg, model=model), task, max_doc_words=jcfg.get("max_doc_words"))
    batch = APIBatchJudge(make_client(cfg, model=model), task, max_doc_words=jcfg.get("max_doc_words"),
                          batch_docs=jcfg.get("batch_docs", 20))
    setup = setup_dense(args.dataset, args.split, cfg)
    ds, index = setup.dataset, setup.index
    initial = read_trec_run(repo_path(cfg["paths"]["runs"], ds.name, f"hybrid.{ds.split}.run"))

    # 1. Queries already judged pointwise (cache only).
    P, docs_of, point_records = {}, {}, []
    for q in ds.query_ids:
        docs = [d for d in top_docs(initial, q, k + 1) if not (ds.remove_self and d == q)][:k]
        texts = [ds.doc_text(d) for d in docs]
        probs = point.from_cache(ds.queries[q], texts)
        if probs is None:
            continue
        P[q], docs_of[q] = dict(zip(docs, probs)), docs
        point_records += [point.client.cached(**r) for r in point._requests(ds.queries[q], texts)]
        if args.max_queries and len(P) >= args.max_queries:
            break
    qids = list(P)
    if not qids:
        raise SystemExit("No query has all its pointwise judgments cached yet.")
    print(f"{ds.name}: {len(qids)} queries with cached pointwise judgments ({len(qids) * k} documents)")

    # 2. The same documents, batched.
    t0 = time.time()
    B = {q: dict(zip(docs_of[q], batch(ds.queries[q], [ds.doc_text(d) for d in docs_of[q]]))) for q in qids}
    batch_wall = time.time() - t0

    # 3. Agreement.
    pairs = [(P[q][d], B[q][d], i) for q in qids for i, d in enumerate(docs_of[q])]
    p, b, pos = (np.array(x) for x in zip(*pairs))
    hp, hb = (p >= threshold).astype(int), (b >= threshold).astype(int)
    kappa = cohen_kappa_score(hp, hb) if len(set(hp) | set(hb)) > 1 else float("nan")
    agree = {
        "documents": len(pairs),
        "hard_agreement": float((hp == hb).mean()),
        "hard_agreement_ranks_1_10": float((hp[pos < 10] == hb[pos < 10]).mean()),
        "hard_agreement_ranks_11_20": float((hp[pos >= 10] == hb[pos >= 10]).mean()) if (pos >= 10).any() else None,
        "kappa_point_vs_batch": float(kappa),
        "pearson_probabilities": float(np.corrcoef(p, b)[0, 1]) if p.std() and b.std() else float("nan"),
        "relevant_rate_pointwise": float(hp.mean()),
        "relevant_rate_batch": float(hb.mean()),
    }
    # Label-free calibration (no qrels): the batch threshold at which batch marks as many documents
    # relevant as pointwise judging does at the normal threshold.
    rate = float(hp.mean())
    t_matched = float(np.quantile(b, 1 - rate)) if 0 < rate < 1 else threshold
    agree["batch_threshold_rate_matched"] = t_matched
    agree["hard_agreement_rate_matched"] = float((hp == (b >= t_matched)).mean())
    qrels = {q: ds.qrels[q] for q in qids}
    vs_qrels = {"pointwise": judge_agreement(P, qrels, threshold), "batch": judge_agreement(B, qrels, threshold),
                f"batch, t={t_matched:.3g} (rate-matched)": judge_agreement(B, qrels, t_matched)}

    # 4. Feedback results with each judge (single round, so only the stored judgments are used).
    q_vecs = {q: setup.q_vecs[q] for q in qids}
    rc = cfg["rocchio"]
    configs = {
        "ReDE-RF (mean of positives)": dict(update="average"),
        "Rocchio γ=0": dict(gamma=0.0),
        "Rocchio γ=0.15 ortho": dict(gamma=0.15, neg_mode="ortho"),
        "Rocchio γ=0.5 plain": dict(gamma=0.5, neg_mode="plain"),
    }
    rows = [{"method": "hybrid (no feedback)", **_ndcg({q: initial[q] for q in qids}, qrels)}]
    for name, overrides in configs.items():
        row = {"method": name}
        for label, store, t in (("pointwise", P, threshold), ("batch", B, threshold),
                                ("batch rate-matched", B, t_matched)):
            params = FeedbackParams(k=k, threshold=t, alpha=rc["alpha"], beta=rc["beta"],
                                    normalize_components=rc["normalize_components"], **overrides)
            run, _ = feedback_run(q_vecs, initial, index, StoredJudge(store), params, remove_self=ds.remove_self)
            row[label] = evaluate(run, qrels, ["nDCG@10"])["nDCG@10"]
        rows.append(row)

    # 5. Cost.
    cost = {
        "pointwise": {"requests": len(point_records),
                      "prompt_tokens": sum(r["prompt_tokens"] for r in point_records),
                      "completion_tokens": sum(r["completion_tokens"] for r in point_records),
                      "latency_s_summed": sum(r["latency_s"] for r in point_records)},
        "batch": {"requests": batch.usage.calls, "prompt_tokens": batch.usage.prompt_tokens,
                  "completion_tokens": batch.usage.completion_tokens, "wall_clock_s": batch_wall,
                  "fallbacks_to_pointwise": batch.fallbacks, "rate_limit_hits": batch.client.rate_limit_hits},
    }

    out = {"dataset": ds.name, "model": point.model_name, "queries": len(qids), "agreement": agree,
           "vs_qrels": vs_qrels, "feedback_ndcg10": rows, "cost": cost}
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", point.model_name.split("/")[-1])
    stem = repo_path(cfg["paths"]["results"], f"{ds.name}.{ds.split}.validate_batch.{slug}")
    Path(f"{stem}.json").write_text(json.dumps(out, indent=2))  # not with_suffix: model names contain dots

    def fmt(x):
        return f"{x:.3f}" if isinstance(x, float) else str(x)

    lines = [f"# Batched vs pointwise judging: {ds.name}, {point.model_name}, {len(qids)} queries\n",
             "## Agreement between the two judges\n"]
    lines += [f"- {k_}: {fmt(v)}" for k_, v in agree.items()]
    lines += ["\n## Each judge against the qrels\n",
              markdown_table([{"judge": j, **{m: v[m] for m in ("accuracy", "precision", "recall", "kappa")}}
                              for j, v in vs_qrels.items()], ["judge", "accuracy", "precision", "recall", "kappa"], 3),
              "\n## Feedback nDCG@10 on these queries\n",
              markdown_table(rows, ["method", "pointwise", "batch", "batch rate-matched", "nDCG@10"], 4),
              "\n## Cost\n"]
    lines += [f"- {j}: " + ", ".join(f"{k_}={fmt(v)}" for k_, v in c.items()) for j, c in cost.items()]
    text = "\n".join(lines) + "\n"
    Path(f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)


def _ndcg(run, qrels):
    return {"nDCG@10": evaluate(run, qrels, ["nDCG@10"])["nDCG@10"]}


if __name__ == "__main__":
    main()
