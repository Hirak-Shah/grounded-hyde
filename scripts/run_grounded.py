"""ReDE-RF and Grounded HyDE with a real LLM judge, and how well that judge agrees with the qrels.

The top-k documents of the initial ranking (hybrid, from run_baselines.py) are judged once.
Every feedback configuration then reuses those judgments; only escape mode asks about new
documents. The judge caches on disk, and judgments are also memoized per (query, document)
here, so the whole sweep costs one LLM pass. The judge comes from configs/default.yaml (`judge`):
the hosted API by default (needs the provider's API key), or `--judge-backend hf` for a tiny
local model on CPU.

Configurations: ReDE-RF (positives only, plain mean), Rocchio over gamma x {plain, ortho}
negatives, escape mode, and soft (probability-weighted) feedback. With --hyde, each one also
runs with the HyDE vector as fallback and the hypothetical documents as the delta term. A provider
without logprobs gives hard 0/1 judgments, and then soft feedback equals the hard version.

    python scripts/run_grounded.py --dataset scifact --limit 10 --judge-backend hf   # CPU check, no key
    python scripts/run_grounded.py --dataset scifact --limit 10                      # API check
    python scripts/run_grounded.py --dataset scifact
    python scripts/run_grounded.py --dataset scifact --hyde hyde.nemotron-3.5-lightning-30b-a3b.n8.s0.test.docs.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import DATASETS
from grounded_hyde.evaluate import (evaluate, judge_agreement, markdown_table, per_query, read_trec_run,
                                    residualize, write_trec_run)
from grounded_hyde.expansion.hyde import HyDE
from grounded_hyde.feedback.judges import MemoJudge, TextJudge
from grounded_hyde.feedback.loop import FeedbackParams, feedback_run
from grounded_hyde.llm import MissingAPIKey, Usage, make_judge, provider_settings
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.hybrid import top_docs

COLUMNS = ["method", "hyde", "gamma", "neg", "rounds", "judged/q", "found", "nDCG@10", "R@100",
           "nDCG@10_resid", "nDCG@10_stuck"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--init", default="hybrid", help="baseline run used as the initial ranking")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries")
    ap.add_argument("--judge-backend", choices=["api", "hf"], default=None, help="default: judge.backend")
    ap.add_argument("--judge-model", default=None, help="default: judge.model (api) or judge.hf_model (hf)")
    ap.add_argument("--provider", default=None, help="API provider preset (default: llm.provider)")
    ap.add_argument("--judge-mode", choices=["pointwise", "batch"], default=None,
                    help="API judge: one request per document, or all of a query's documents in one (default: judge.mode)")
    ap.add_argument("--hyde", default=None,
                    help="hypothetical documents from run_hyde.py (*.docs.jsonl; path, or file name in runs/<dataset>/)")
    ap.add_argument("--delta", type=float, default=0.5, help="weight of the hypothetical documents (with --hyde)")
    ap.add_argument("--k", type=int, default=None, help="documents judged per round (default: feedback.k)")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.15, 0.5])
    ap.add_argument("--neg-modes", nargs="+", default=["plain", "ortho"], choices=["plain", "ortho"])
    ap.add_argument("--escape-rounds", type=int, default=3)
    ap.add_argument("--escape-gammas", type=float, nargs="+", default=[0.0, 0.15])
    ap.add_argument("--neg-threshold", type=float, default=None, help="only P <= this counts as non-relevant")
    ap.add_argument("--depth", type=int, default=1000)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc, k, threshold = cfg["rocchio"], args.k or cfg["feedback"]["k"], cfg["feedback"]["threshold"]

    # Build the judge first, so a missing API key fails before the slow setup.
    t0 = time.time()
    backend = args.judge_backend or cfg["judge"]["backend"]
    try:
        scorer = make_judge(cfg, DATASETS[args.dataset]["task"], backend=backend, model=args.judge_model,
                            provider=args.provider, mode=args.judge_mode)
    except MissingAPIKey as e:
        raise SystemExit(f"{e}\nFor a local CPU check without a key, add --judge-backend hf.")
    source = provider_settings(cfg, args.provider)[0] if backend == "api" else "hf"
    client = getattr(scorer, "client", None)  # API judges only
    hard = client is not None and not client.supports_logprobs
    model, usage = scorer.model_name, scorer.usage
    # Provider in the name too: the same model can judge differently on another provider (e.g. no logprobs).
    slug = f"{source}." + re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1])
    if backend == "api" and (args.judge_mode or cfg["judge"].get("mode", "pointwise")) == "batch":
        slug += ".batch"  # batched judgments are a different judge; keep their runs apart
        threshold = cfg["judge"].get("batch_threshold", threshold)  # calibrated: batch answers are more conservative

    setup = setup_dense(args.dataset, args.split, cfg)
    ds, index = setup.dataset, setup.index
    qids = ds.query_ids[: args.limit] if args.limit else ds.query_ids
    q_vecs = {q: setup.q_vecs[q] for q in qids}
    qrels = {q: ds.qrels[q] for q in qids}
    runs_dir = repo_path(cfg["paths"]["runs"], ds.name)
    initial = _subset(read_trec_run(runs_dir / f"{args.init}.{ds.split}.run"), qids)
    reference = {args.init: initial, "contriever": _subset(read_trec_run(runs_dir / f"contriever.{ds.split}.run"), qids)}

    hyde_vecs = hyde_docs = None
    if args.hyde:
        hyde_vecs, hyde_docs = _hyde_vectors(args.hyde, runs_dir, setup, qids)
        reference["hyde"] = index.search_run(list(hyde_vecs), np.stack(list(hyde_vecs.values())), args.depth,
                                             ds.remove_self)

    judge = MemoJudge(TextJudge(ds, scorer))
    print(f"{ds.name}/{ds.split}: {len(qids)} queries, judge {model} ({source}), k={k} "
          f"(setup {time.time() - t0:.0f}s)" + ("; no logprobs, so judgments are hard 0/1" if hard else ""))

    # 1. Judge the initial top-k once; the single-round configurations below only read these judgments.
    top_k = {q: [d for d in top_docs(initial, q, k + 1) if not (ds.remove_self and d == q)][:k] for q in qids}
    t1 = time.time()
    for q in tqdm(qids, desc="judge top-k"):
        judge(q, top_k[q])
    topk_usage, topk_wall = Usage(**usage.as_dict()), time.time() - t1
    stuck = {q for q in qids if not any(ds.is_relevant(q, d) for d in top_k[q])}
    judge_stuck = sum(not any(p is not None and p >= threshold for p in judge(q, top_k[q])) for q in qids)

    # 2. Every feedback configuration, evaluated against the qrels.
    rows = [{"method": name, "hyde": "-", "rounds": 0, "judged/q": 0.0, **_scores(run, qrels, {}, stuck)}
            for name, run in reference.items()]
    suffix = ds.split + (f".first{args.limit}" if args.limit else "")
    t2 = time.time()
    for name, tag, overrides in _configs(args, rc):
        for use_hyde in ([False, True] if hyde_vecs else [False]):
            params = FeedbackParams(k=k, threshold=threshold, neg_threshold=args.neg_threshold, alpha=rc["alpha"],
                                    beta=rc["beta"], delta=args.delta if use_hyde else 0.0,
                                    normalize_components=rc["normalize_components"], **overrides)
            run, traces = feedback_run(q_vecs, initial, index, judge, params, args.depth,
                                       extra_vecs=hyde_docs if use_hyde else None,
                                       fallback_vecs=hyde_vecs if use_hyde else None, remove_self=ds.remove_self)
            judged = {q: set(t.judged) for q, t in traces.items()}
            gamma = "-" if params.update == "average" else params.gamma
            rows.append({"method": name, "hyde": "yes" if use_hyde else "no", "gamma": gamma,
                         "neg": params.neg_mode if params.update != "average" and params.gamma else "-",
                         "rounds": params.max_rounds,
                         "judged/q": float(np.mean([len(j) for j in judged.values()])),
                         "found": float(np.mean([t.found_in_round is not None for t in traces.values()])),
                         **_scores(run, qrels, judged, stuck)})
            run_tag = f"grounded.{slug}.{tag}" + (".hyde" if use_hyde else "")
            write_trec_run(run, runs_dir / f"{run_tag}.{suffix}.run", run_tag)
    total_wall = topk_wall + time.time() - t2

    # 3. The judge against the qrels, and what it cost.
    judgments = judge.by_query()
    first_round = {q: {d: judgments[q][d] for d in top_k[q] if d in judgments.get(q, {})} for q in qids}
    agreement = [
        {"pairs": "top-k", **judge_agreement(first_round, qrels, threshold)},
        {"pairs": "all judged (incl. escape)", **judge_agreement(judgments, qrels, threshold)},
        {"pairs": "top-k of stuck queries", **judge_agreement({q: first_round[q] for q in stuck}, qrels, threshold)},
    ]
    escape_usage = Usage(**{f: v - getattr(topk_usage, f) for f, v in usage.as_dict().items()})
    price = client.price_per_million if client is not None else None
    usage_rows = [_usage_row("top-k (single round)", topk_usage, len(qids), topk_wall, price),
                  _usage_row("escape (extra)", escape_usage, len(qids), None, price),
                  _usage_row("total", usage, len(qids), total_wall, price)]

    title = (f"{ds.name}/{ds.split}, {len(qids)} queries: feedback with {model} ({source}), k={k}, "
             f"threshold={threshold}; {len(stuck)} queries have nothing relevant in the {args.init} top-{k} "
             f"(\"stuck\"), {judge_stuck} have nothing the judge calls relevant")
    if hard:
        title += ". The provider returns no logprobs, so judgments are hard 0/1 and soft feedback equals hard"
    report = "\n\n".join([
        f"## {title}", markdown_table(rows, COLUMNS),
        f"## Judge vs qrels (relevant = P >= {threshold}; pairs missing from the qrels count as non-relevant)",
        markdown_table(agreement, ["pairs", "n", "tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "fpr",
                                   "kappa"]),
        "## LLM usage (latency as measured on the first, uncached call)",
        markdown_table(usage_rows, list(usage_rows[0])),
    ])
    print("\n" + report)

    # Not Path.with_suffix: model names such as "Qwen2.5-0.5B" contain dots.
    results_dir, stem = repo_path(cfg["paths"]["results"]), f"{ds.name}.{suffix}.grounded.{slug}"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows([{c: r.get(c, "") for c in COLUMNS} for r in rows])
    (results_dir / f"{stem}.md").write_text(report + "\n", encoding="utf-8")
    (results_dir / f"{stem}.judge.json").write_text(json.dumps(
        {"model": model, "backend": backend, "source": source, "hard_judgments": hard, "k": k,
         "threshold": threshold, "queries": len(qids), "stuck": len(stuck), "judge_stuck": judge_stuck,
         "usage": usage_rows, "api": client.report() if client is not None else None,
         # Undefined scores (NaN) become null, so the file stays valid JSON.
         "agreement": [{c: None if isinstance(v, float) and np.isnan(v) else v for c, v in r.items()}
                       for r in agreement]}, indent=2))
    with open(runs_dir / f"judge.{slug}.{suffix}.tsv", "w", encoding="utf-8") as f:
        f.write("qid\tdoc_id\tp_relevant\tqrel\n")
        for q, docs in judgments.items():
            for d, p in docs.items():
                f.write(f"{q}\t{d}\t{p:.6f}\t{ds.qrels.get(q, {}).get(d, 0)}\n")
    print(f"\nsaved {results_dir / stem}.{{csv,md,judge.json}} and runs in {runs_dir} ({time.time() - t0:.0f}s total)")


def _configs(args, rc) -> list[tuple[str, str, dict]]:
    """(method, run-file tag, FeedbackParams overrides) for every configuration of the sweep."""
    out = [("rede-rf", "rede-rf", dict(update="average"))]
    for g in args.gammas:
        for m in (args.neg_modes if g else ["plain"]):
            out.append(("rocchio", f"rocchio.g{g:g}" + (f".{m}" if g else ""), dict(gamma=g, neg_mode=m)))
    for g in args.escape_gammas:
        m = rc["neg_mode"]
        out.append(("escape", f"escape.r{args.escape_rounds}.g{g:g}" + (f".{m}" if g else ""),
                    dict(gamma=g, neg_mode=m, max_rounds=args.escape_rounds)))
    out.append(("soft", f"soft.g{rc['gamma']:g}.{rc['neg_mode']}",
                dict(gamma=rc["gamma"], neg_mode=rc["neg_mode"], soft=True)))
    return out


def _hyde_vectors(path: str, runs_dir: Path, setup, qids: list[str]):
    """Re-embed the hypothetical documents; returns (HyDE vector, document embeddings) per query that has them."""
    p = Path(path) if Path(path).exists() else runs_dir / path
    wanted = set(qids)
    with open(p, encoding="utf-8") as f:
        docs = {r["qid"]: r["docs"] for r in map(json.loads, f) if r["qid"] in wanted}
    if not docs:
        raise SystemExit(f"hyde: {p} has no documents for any of the {len(qids)} queries")
    if len(docs) < len(qids):
        print(f"hyde: {p.name} has no documents for {len(qids) - len(docs)} of {len(qids)} queries; "
              "those fall back to the query")
    # HyDE.vectors only needs the encoder, so no LLM client is created here.
    return HyDE(None, setup.encoder, setup.dataset.task).vectors(setup.q_vecs, docs)


def _subset(run: dict, qids: list[str]) -> dict:
    return {q: run.get(q, {}) for q in qids}


def _scores(run, qrels, judged, stuck) -> dict:
    full = evaluate(run, qrels, ["nDCG@10", "R@100"])
    run_r, qrels_r = residualize(run, qrels, judged)
    qrels_r = {q: r for q, r in qrels_r.items() if any(v >= 1 for v in r.values())}
    resid = evaluate(run_r, qrels_r, ["nDCG@10"])["nDCG@10"] if qrels_r else float("nan")
    pq = per_query(run, qrels, ["nDCG@10"])["nDCG@10"]
    return {"nDCG@10": full["nDCG@10"], "R@100": full["R@100"], "nDCG@10_resid": resid,
            "nDCG@10_stuck": float(np.mean([pq[q] for q in stuck])) if stuck else float("nan")}


def _usage_row(stage: str, u: Usage, n_queries: int, wall_s: float | None, price: dict | None) -> dict:
    """price: the provider's $ per million tokens ({input, output}); the cost is "-" when unknown or local."""
    cost = u.cost_usd(price)
    return {"stage": stage, "judgments": u.calls, "cached": u.cached_calls,
            "prompt_tokens/q": u.prompt_tokens / n_queries, "latency_s/q": u.latency_s / n_queries,
            "ms/judgment": 1000 * u.latency_s / u.calls if u.calls else 0.0,
            "wall_s": "-" if wall_s is None else wall_s, "cost_usd": "-" if cost is None else cost}


if __name__ == "__main__":
    main()
