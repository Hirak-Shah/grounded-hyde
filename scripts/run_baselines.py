"""Non-LLM baselines on one BEIR dataset: BM25, BM25+RM3, Contriever, Contriever+VPRF, hybrid RRF.

Writes TREC run files to runs/<dataset>/ and a metric table to results/.

    python scripts/run_baselines.py --dataset scifact
"""

from __future__ import annotations

import argparse
import json
import time

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.evaluate import DEFAULT_MEASURES, evaluate, markdown_table, write_trec_run
from grounded_hyde.feedback.rocchio import average_update
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.bm25 import BM25
from grounded_hyde.retrieval.hybrid import rrf, top_docs

ALL_METHODS = ["bm25", "bm25_rm3", "contriever", "contriever_vprf", "hybrid"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument("--depth", type=int, default=1000)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    t0 = time.time()
    setup = setup_dense(args.dataset, args.split, cfg)
    ds, index = setup.dataset, setup.index
    qids = ds.query_ids
    print(f"{ds.name}/{ds.split}: {len(ds.doc_ids)} docs, {len(qids)} queries "
          f"(setup {time.time() - t0:.0f}s, device {setup.encoder.device})")

    runs = {}
    if {"bm25", "bm25_rm3", "hybrid"} & set(args.methods):
        bm25 = BM25(ds.doc_ids, ds.doc_texts, **cfg["bm25"])
        queries = {q: ds.queries[q] for q in qids}
        runs["bm25"] = bm25.search_run(queries, args.depth, remove_self=ds.remove_self)
        if "bm25_rm3" in args.methods:
            runs["bm25_rm3"] = bm25.search_run(queries, args.depth, rm3=cfg["rm3"], remove_self=ds.remove_self)

    q_mat = [setup.q_vecs[q] for q in qids]
    runs["contriever"] = index.search_run(qids, q_mat, args.depth, remove_self=ds.remove_self)

    if "contriever_vprf" in args.methods:
        # Vector PRF without a judge: mean of the query and its top-k documents (ReDE-RF's "no filter" ablation).
        k = cfg["vprf"]["k"]
        vecs = [average_update(setup.q_vecs[q], index.vectors(top_docs(runs["contriever"], q, k))) for q in qids]
        runs["contriever_vprf"] = index.search_run(qids, vecs, args.depth, remove_self=ds.remove_self)

    if "hybrid" in args.methods:
        runs["hybrid"] = rrf([runs["bm25"], runs["contriever"]], k=cfg["hybrid"]["rrf_k"], depth=args.depth)

    rows = []
    for method in args.methods:
        write_trec_run(runs[method], repo_path(cfg["paths"]["runs"], ds.name, f"{method}.{ds.split}.run"), method)
        rows.append({"method": method, **evaluate(runs[method], ds.qrels)})

    print(markdown_table(rows, ["method"] + DEFAULT_MEASURES))
    out = repo_path(cfg["paths"]["results"], f"{ds.name}.{ds.split}.baselines.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"saved {out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
