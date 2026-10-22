"""Add-on L1: feedback with the human qrels as the judge (no LLM needed).

Gives the headroom of every feedback variant before any GPU time is spent:
* ReDE-RF update (positives only, plain mean) vs Rocchio with negatives,
* plain vs orthogonal negatives, swept over gamma,
* escape mode (rounds > 1) for queries with nothing relevant in the top-k,
* label noise: how accurate must an LLM judge be? (accuracy = 1 - noise)

Uses the initial ranking written by run_baselines.py (hybrid by default, as in ReDE-RF).

    python scripts/oracle_rocchio.py --dataset scifact
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time

import numpy as np

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.evaluate import evaluate, markdown_table, per_query, read_trec_run, residualize
from grounded_hyde.feedback.judges import OracleJudge
from grounded_hyde.feedback.loop import FeedbackParams, feedback_run
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.hybrid import top_docs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--init", default="hybrid", help="baseline run used as the initial ranking")
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--neg-modes", nargs="+", default=["plain", "ortho"])
    ap.add_argument("--rounds", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.75)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    t0 = time.time()
    setup = setup_dense(args.dataset, args.split, cfg)
    ds, index, q_vecs = setup.dataset, setup.index, setup.q_vecs
    init_path = repo_path(cfg["paths"]["runs"], ds.name, f"{args.init}.{ds.split}.run")
    initial = read_trec_run(init_path)
    dense_path = repo_path(cfg["paths"]["runs"], ds.name, f"contriever.{ds.split}.run")
    reference = {"init": initial, "contriever": read_trec_run(dense_path)}

    rows = []
    for name, run in reference.items():
        # On the "zero" subsets the initial ranking scores 0 by construction, so that column stays empty.
        rows.append({"method": name, "k": "-", "noise": "-", "gamma": "-", "neg": "-", "rounds": "-",
                     **_scores(run, ds.qrels, {}, set())})

    for k, noise in itertools.product(args.ks, args.noise):
        # Queries with no relevant document in the initial top-k: where escape mode can matter.
        zero = {q for q in ds.query_ids if not any(ds.is_relevant(q, d) for d in top_docs(initial, q, k))}
        judge = OracleJudge(ds.qrels, noise=noise)

        configs = [("rede-rf", dict(update="average"), 0.0, "-", 1)]
        configs += [("rocchio", {}, 0.0, "-", r) for r in args.rounds]
        configs += [("rocchio", {}, g, m, r) for g, m, r in itertools.product(args.gammas, args.neg_modes, args.rounds)]
        for method, extra, gamma, neg_mode, rounds in configs:
            params = FeedbackParams(k=k, max_rounds=rounds, alpha=args.alpha, beta=args.beta, gamma=gamma,
                                    neg_mode=neg_mode if neg_mode != "-" else "plain", **extra)
            run, traces = feedback_run(q_vecs, initial, index, judge, params, remove_self=ds.remove_self)
            judged = {q: set(t.judged) for q, t in traces.items()}
            rows.append({"method": method, "k": k, "noise": noise, "gamma": gamma, "neg": neg_mode,
                         "rounds": rounds, "n_zero": len(zero),
                         "judged/q": float(np.mean([len(j) for j in judged.values()])),
                         **_scores(run, ds.qrels, judged, zero)})
        print(f"k={k} noise={noise}: {len(configs)} configs ({time.time() - t0:.0f}s)")

    cols = ["method", "k", "noise", "gamma", "neg", "rounds", "judged/q", "nDCG@10", "R@100", "nDCG@10_resid",
            "nDCG@10_zero", "n_zero"]
    clean = [r for r in rows if r["noise"] in ("-", 0.0)]
    print("\n## Oracle feedback, no label noise\n")
    print(markdown_table(clean, cols))
    print("\n## Label noise (accuracy = 1 - noise): best configuration per method family\n"
          "(picked on the test queries, so this is headroom, not a tuned result)\n")
    print(markdown_table(_best_per_noise(rows), cols))

    out = repo_path(cfg["paths"]["results"], f"{ds.name}.{ds.split}.oracle_rocchio.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows([{c: r.get(c, "") for c in cols} for r in rows])
    print(f"\nsaved {out} ({time.time() - t0:.0f}s total)")


def _scores(run, qrels, judged, zero) -> dict:
    full = evaluate(run, qrels, ["nDCG@10", "R@100"])
    run_r, qrels_r = residualize(run, qrels, judged)
    resid = evaluate(run_r, {q: r for q, r in qrels_r.items() if any(v >= 1 for v in r.values())}, ["nDCG@10"])
    pq = per_query(run, qrels, ["nDCG@10"])["nDCG@10"]
    zero_score = float(np.mean([pq[q] for q in zero])) if zero else float("nan")
    return {"nDCG@10": full["nDCG@10"], "R@100": full["R@100"], "nDCG@10_resid": resid["nDCG@10"],
            "nDCG@10_zero": zero_score}


def _best_per_noise(rows: list[dict]) -> list[dict]:
    """For each (k, noise): ReDE-RF, best positive-only Rocchio, best Rocchio with negatives."""
    out = []
    groups = sorted({(r["k"], r["noise"]) for r in rows if r["k"] != "-"})
    for k, noise in groups:
        g = [r for r in rows if r["k"] == k and r["noise"] == noise]
        families = {
            "rede-rf": [r for r in g if r["method"] == "rede-rf"],
            "rocchio gamma=0": [r for r in g if r["method"] == "rocchio" and r["gamma"] == 0.0],
            "rocchio gamma>0": [r for r in g if r["method"] == "rocchio" and r["gamma"] > 0],
        }
        for fam in families.values():
            if fam:
                out.append(max(fam, key=lambda r: r["nDCG@10"]))
    return out


if __name__ == "__main__":
    main()
