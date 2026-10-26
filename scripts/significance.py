"""Significance tests for the final LLM runs, plus HyDE's spread over seeds.

For each dataset, Grounded HyDE (default: Rocchio gamma=0.15 orthogonal + HyDE) and the gamma=0.5
variant are compared with the hybrid ranking, HyDE (seed 0) and ReDE-RF on per-query nDCG@10:
paired two-sided t-test and Wilcoxon signed-rank, Holm-corrected over all comparisons in one table.
A pooled test over all queries of all datasets is added. Writes results/significance.md.

    python scripts/significance.py
"""

from __future__ import annotations

import argparse
import re

import numpy as np

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import load_dataset
from grounded_hyde.evaluate import evaluate, holm, markdown_table, paired_test, per_query, read_trec_run

DATASETS = ["scifact", "trec-covid", "nfcorpus", "fiqa"]


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = cfg["llm"]["providers"][cfg["llm"]["provider"]]
    model = slug(cfg["llm"].get("model") or p["model"])
    judge = f"grounded.{cfg['llm']['provider']}.{model}" + (".batch" if cfg["judge"].get("mode") == "batch" else "")
    n = cfg["llm"]["hyde"]["n"]
    large = "grounded.nvidia.nemotron-3-ultra-550b-a55b"

    rows, pooled, seed_rows = [], {}, []
    for ds_name in DATASETS:
        ds = load_dataset(ds_name, "test")
        runs_dir = repo_path(cfg["paths"]["runs"], ds_name)
        systems = {
            "hybrid": runs_dir / "hybrid.test.run",
            "HyDE": runs_dir / f"hyde.{model}.n{n}.s0.test.run",
            "ReDE-RF": runs_dir / f"{judge}.rede-rf.test.run",
            "default": runs_dir / f"{judge}.rocchio.g0.15.ortho.hyde.test.run",
            "γ=0.5": runs_dir / f"{judge}.rocchio.g0.5.plain.hyde.test.run",
        }
        if (runs_dir / f"{large}.rocchio.g0.15.ortho.hyde.test.run").exists():
            systems["Ultra default"] = runs_dir / f"{large}.rocchio.g0.15.ortho.hyde.test.run"
            systems["Ultra ReDE-RF"] = runs_dir / f"{large}.rede-rf.test.run"
        pq = {name: per_query(read_trec_run(path), ds.qrels, ["nDCG@10"])["nDCG@10"]
              for name, path in systems.items() if path.exists()}
        comparisons = [("default", b) for b in ("hybrid", "HyDE", "ReDE-RF")] + \
                      [("γ=0.5", b) for b in ("hybrid", "HyDE", "ReDE-RF")]
        if "Ultra default" in pq:
            comparisons += [("Ultra default", b) for b in ("hybrid", "ReDE-RF", "Ultra ReDE-RF", "default")]
        for a, b in comparisons:
            t = paired_test(pq[a], pq[b])
            rows.append({"dataset": ds_name, "system": a, "vs": b, "n": t["n"], "mean": 100 * t["mean_a"],
                         "baseline": 100 * t["mean_b"], "Δ": 100 * t["delta"], "t_p": t["t_p"],
                         "wilcoxon_p": t["wilcoxon_p"]})
            if not a.startswith("Ultra"):
                pooled.setdefault((a, b), ({}, {}))
                pooled[(a, b)][0].update({f"{ds_name}:{q}": v for q, v in pq[a].items()})
                pooled[(a, b)][1].update({f"{ds_name}:{q}": v for q, v in pq[b].items()})

        # HyDE over the three generation seeds
        vals = []
        for seed in (0, 1, 2):
            path = runs_dir / f"hyde.{model}.n{n}.s{seed}.test.run"
            if path.exists():
                vals.append(100 * evaluate(read_trec_run(path), ds.qrels, ["nDCG@10"])["nDCG@10"])
        if vals:
            seed_rows.append({"dataset": ds_name, "seeds": len(vals), "s0 / s1 / s2": " / ".join(f"{v:.1f}" for v in vals),
                              "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})

    for (a, b), (xa, xb) in pooled.items():
        t = paired_test(xa, xb)
        rows.append({"dataset": "all four (pooled)", "system": a, "vs": b, "n": t["n"], "mean": 100 * t["mean_a"],
                     "baseline": 100 * t["mean_b"], "Δ": 100 * t["delta"], "t_p": t["t_p"],
                     "wilcoxon_p": t["wilcoxon_p"]})

    adj_t, adj_w = holm([r["t_p"] for r in rows]), holm([r["wilcoxon_p"] for r in rows])
    for r, at, aw in zip(rows, adj_t, adj_w):
        r["t_p (Holm)"], r["wilcoxon_p (Holm)"] = at, aw
        r["sig"] = "**" if at < 0.01 and aw < 0.01 else "*" if at < 0.05 and aw < 0.05 else ""
    for r in rows:
        for key in ("t_p", "wilcoxon_p", "t_p (Holm)", "wilcoxon_p (Holm)"):
            r[key] = f"{r[key]:.3g}"

    cols = ["dataset", "system", "vs", "n", "mean", "baseline", "Δ", "t_p (Holm)", "wilcoxon_p (Holm)", "sig"]
    text = ("# Significance of the LLM results (nDCG@10 × 100, test sets)\n\n"
            f"Judge and generator: {model}{' (batched judging)' if '.batch' in judge else ''}; "
            "Ultra rows use Nemotron-3 Ultra with pointwise judging. "
            "Paired two-sided t-test and Wilcoxon signed-rank on per-query nDCG@10, Holm-corrected over all "
            f"{len(rows)} comparisons. sig: * both p < 0.05, ** both p < 0.01 after correction.\n\n"
            + markdown_table(rows, cols, 2) + "\n\n## HyDE over generation seeds (nDCG@10 × 100)\n\n"
            + markdown_table(seed_rows, ["dataset", "seeds", "s0 / s1 / s2", "mean", "std"], 2) + "\n")
    out = repo_path(cfg["paths"]["results"], "significance.md")
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
