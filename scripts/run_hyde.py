"""Reproduce HyDE on one BEIR dataset with the configured LLM API.

Needs the provider's API key (see README, "API key"). Generations are cached in
cache/llm, so a rerun with the same settings costs nothing.

    python scripts/run_hyde.py --dataset scifact --limit 20     # quick check on 20 queries
    python scripts/run_hyde.py --dataset scifact --seed 0       # full run, one seed
    python scripts/run_hyde.py --dataset scifact --provider groq
"""

from __future__ import annotations

import argparse
import json
import re
import time

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.evaluate import DEFAULT_MEASURES, evaluate, markdown_table, write_trec_run
from grounded_hyde.expansion.hyde import HyDE
from grounded_hyde.llm import MissingAPIKey, make_client
from grounded_hyde.pipeline import setup_dense


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries")
    ap.add_argument("--n", type=int, default=None, help="hypothetical documents per query")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--depth", type=int, default=1000)
    ap.add_argument("--provider", default=None, help="override llm.provider")
    ap.add_argument("--model", default=None, help="override the model")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    hcfg = cfg["llm"]["hyde"]
    n = args.n or hcfg["n"]
    seed = hcfg["seed"] if args.seed is None else args.seed

    try:  # fail on a missing key before spending time on encoding
        llm = make_client(cfg, model=args.model, provider=args.provider)
    except MissingAPIKey as e:
        raise SystemExit(str(e))

    setup = setup_dense(args.dataset, args.split, cfg)
    ds, index = setup.dataset, setup.index
    qids = ds.query_ids[: args.limit] if args.limit else ds.query_ids
    q_vecs = {q: setup.q_vecs[q] for q in qids}

    hyde = HyDE(llm, setup.encoder, ds.task, n=n, temperature=hcfg["temperature"],
                max_tokens=hcfg["max_tokens"], seed=seed)

    t0 = time.time()
    docs = hyde.generate_all({q: ds.queries[q] for q in qids})
    gen_s = time.time() - t0
    hyde_vecs, _ = hyde.vectors(q_vecs, docs)

    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", llm.model.split("/")[-1])
    tag = f"hyde.{model_slug}.n{n}.s{seed}"
    runs = {
        "contriever": index.search_run(qids, [q_vecs[q] for q in qids], args.depth, ds.remove_self),
        tag: index.search_run(qids, [hyde_vecs[q] for q in qids], args.depth, ds.remove_self),
    }
    qrels = {q: ds.qrels[q] for q in qids}
    rows = [{"method": m, **evaluate(r, qrels)} for m, r in runs.items()]
    print(markdown_table(rows, ["method"] + DEFAULT_MEASURES))

    out_dir = repo_path(cfg["paths"]["runs"], ds.name)
    suffix = f"{ds.split}" + (f".first{args.limit}" if args.limit else "")
    write_trec_run(runs[tag], out_dir / f"{tag}.{suffix}.run", tag)
    with open(out_dir / f"{tag}.{suffix}.docs.jsonl", "w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"qid": q, "query": ds.queries[q], "docs": docs[q]}, ensure_ascii=False) + "\n")

    usage = llm.report()  # tokens, latency and cost_usd (when the provider's prices are set in the config)
    usage.update(queries=len(qids), wall_clock_s=gen_s,
                 completion_tokens_per_query=usage["completion_tokens"] / max(len(qids), 1))
    print(json.dumps(usage, indent=2))
    (out_dir / f"{tag}.{suffix}.usage.json").write_text(json.dumps(usage, indent=2))


if __name__ == "__main__":
    main()
