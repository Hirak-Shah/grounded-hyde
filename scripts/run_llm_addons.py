"""Add-ons L3 (LLM-imagined near-miss negatives) and L4 (grounded regeneration) next to Grounded HyDE.

Both start from what run_grounded.py already did: the hybrid top-k judged by the LLM (batched), and
the seed-0 HyDE documents. The judgments are replayed through the same judge in cache-only mode, so a
judgment that is not cached stops the script instead of costing a request. The new LLM requests are:

  L3  one near-miss request per query (n on-topic, non-answering passages through the API's native n);
  L4  one rewrite request per query with a judged-relevant document (n rewrites of the HyDE draft).

L3, the gamma (negative) term:
  HyDE + imagined negatives, no judge    unit(HyDE vector) - gamma * centroid(near-miss passages)
  Grounded HyDE with corpus | imagined | both negatives (both = half the weight to each source)
L4, where the judged evidence enters:
  text space only        HyDE's formula over the rewrites (mean of the query and rewrite embeddings)
  embedding space only   Grounded HyDE's default (Rocchio; the original HyDE documents as delta)
  both                   Rocchio with the rewrites as delta and the rewritten HyDE vector as fallback

Every configuration is compared with the stored default Grounded HyDE run (gamma 0.15 orthogonal + HyDE)
on per-query nDCG@10 (paired t-test and Wilcoxon, Holm-corrected); the judge-free L3 rows and L4's
text-only row are also compared with HyDE. Writes results/<dataset>.<split>.addons.<model>.{md,json}
and runs/<dataset>/addon.<model>.<config>.<split>.run. --summary pools every dataset that has results
into results/llm_addons.md.

    python scripts/run_llm_addons.py --dataset scifact --limit 10    # quick check
    python scripts/run_llm_addons.py --dataset scifact
    python scripts/run_llm_addons.py --dataset scifact --drafts hyde none   # + L4 without a draft (ablation)
    python scripts/run_llm_addons.py --summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import diskcache
import numpy as np
from tqdm import tqdm

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import DATASETS, load_dataset
from grounded_hyde.evaluate import (evaluate, holm, markdown_table, paired_test, per_query, read_trec_run,
                                    write_trec_run)
from grounded_hyde.expansion.hyde import HyDE
from grounded_hyde.expansion.near_miss import NearMissWriter, push_away
from grounded_hyde.expansion.regenerate import GroundedRewriter, select_evidence
from grounded_hyde.feedback.judges import MemoJudge, TextJudge
from grounded_hyde.feedback.loop import FeedbackParams, feedback_run
from grounded_hyde.feedback.rocchio import centroid, unit
from grounded_hyde.llm import CacheMiss, MissingAPIKey, Usage, make_client, make_judge, provider_settings
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.hybrid import top_docs

ORDER = ["scifact", "trec-covid", "nfcorpus", "fiqa"]
SETTINGS = [(0.15, "ortho"), (0.5, "plain")]  # the default, and the best gamma of run_grounded's sweep


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1])


class CachedEncoder:
    """Contriever embeddings of generated passages, cached on disk by text, so reruns skip the CPU encoding."""

    def __init__(self, encoder, cache_dir: Path):
        self.encoder, self.cache = encoder, diskcache.Cache(str(cache_dir))
        self.tag = f"{encoder.model_name}|{encoder.max_length}|"

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        keys = [hashlib.sha256((self.tag + t).encode()).hexdigest() for t in texts]
        found = [self.cache.get(k) for k in keys]
        todo = [i for i, v in enumerate(found) if v is None]
        if todo:
            emb = self.encoder.encode([texts[i] for i in todo], show_progress=show_progress)
            for i, v in zip(todo, emb):
                found[i] = v
                self.cache.set(keys[i], v)
        dim = self.encoder.model.config.hidden_size
        return np.stack(found).astype(np.float32) if found else np.zeros((0, dim), dtype=np.float32)


# --- one dataset ------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries")
    ap.add_argument("--summary", action="store_true", help="pool the per-dataset results into results/llm_addons.md")
    ap.add_argument("--hyde", default=None, help="HyDE documents (default: the seed-0 file of the configured model)")
    ap.add_argument("--delta", type=float, default=0.5, help="weight of the (rewritten) hypothetical documents")
    ap.add_argument("--near-miss-n", type=int, default=4, help="near-miss passages per query (one request)")
    ap.add_argument("--regen-n", type=int, default=8, help="rewrites per query (one request; HyDE's N)")
    ap.add_argument("--max-evidence", type=int, default=5, help="judged-relevant documents shown to the rewriter")
    ap.add_argument("--evidence-words", type=int, default=150, help="words kept per evidence document")
    ap.add_argument("--drafts", nargs="+", default=["hyde"], choices=["hyde", "none"],
                    help="L4: rewrite the first HyDE document (hyde), or write from the evidence alone (none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generate-only", action="store_true",
                    help="only the LLM requests (fills the cache; no encoder, no evaluation)")
    ap.add_argument("--rpm", type=float, default=None, help="cap on generation requests per minute (default: config)")
    ap.add_argument("--workers", type=int, default=None, help="concurrent generation requests (default: llm.workers)")
    ap.add_argument("--chunk", type=int, default=25, help="queries per progress line during generation")
    ap.add_argument("--depth", type=int, default=1000)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.rpm:  # pacing only; it is not part of the cache key
        cfg["llm"]["rpm"] = args.rpm
    if args.workers:
        cfg["llm"]["workers"] = args.workers
    if args.summary:
        return summary(cfg, args.split)
    if not args.dataset:
        ap.error("--dataset is required (or --summary)")

    t0 = time.time()
    task = DATASETS[args.dataset]["task"]
    provider = provider_settings(cfg)[0]
    try:
        scorer = make_judge(cfg, task, backend="api")  # the judge exactly as run_grounded.py built it
        gen = make_client(cfg)
    except MissingAPIKey as e:
        raise SystemExit(str(e))
    jclient, batch = scorer.client, cfg["judge"].get("mode", "pointwise") == "batch"
    threshold = cfg["judge"].get("batch_threshold", cfg["feedback"]["threshold"]) if batch else cfg["feedback"]["threshold"]
    judge_tag = f"grounded.{provider}.{slug(scorer.model_name)}" + (".batch" if batch else "")
    gen_slug, hcfg = slug(gen.model), cfg["llm"]["hyde"]
    rc, k = cfg["rocchio"], cfg["feedback"]["k"]

    ds = load_dataset(args.dataset, args.split)
    qids = ds.query_ids[: args.limit] if args.limit else ds.query_ids
    queries = {q: ds.queries[q] for q in qids}
    qrels = {q: ds.qrels[q] for q in qids}
    runs_dir = repo_path(cfg["paths"]["runs"], ds.name)
    suffix = ds.split + (f".first{args.limit}" if args.limit else "")
    hybrid = {q: read_trec_run(runs_dir / f"hybrid.{ds.split}.run").get(q, {}) for q in qids}
    hyde_name = args.hyde or f"hyde.{gen_slug}.n{hcfg['n']}.s0.{ds.split}.docs.jsonl"
    hyde_path = Path(hyde_name) if Path(hyde_name).exists() else runs_dir / hyde_name
    hyde_text = {q: d for q, d in _read_docs(hyde_path).items() if q in queries}
    hyde_usage = json.loads(Path(str(hyde_path).replace(".docs.jsonl", ".usage.json")).read_text())
    print(f"{ds.name}/{ds.split}: {len(qids)} queries; generator {gen.model}; judge {scorer.model_name} "
          f"({'batched' if batch else 'pointwise'}, threshold {threshold}); loaded in {time.time() - t0:.0f}s",
          flush=True)

    # 1. Replay the judgments of the hybrid top-k from the cache.
    judge = MemoJudge(TextJudge(ds, scorer))
    top_k = {q: [d for d in top_docs(hybrid, q, k + 1) if not (ds.remove_self and d == q)][:k] for q in qids}
    try:
        with jclient.cache_only():
            for q in tqdm(qids, desc="replay judgments"):
                judge(q, top_k[q])
    except CacheMiss as e:
        raise SystemExit(f"{e}: run run_grounded.py for {ds.name} first (this script never judges anew)")
    judgments = judge.by_query()
    judge_usage = Usage(**scorer.usage.as_dict())

    # 2. All LLM generation first (the API is the slow part), then the CPU encoding.
    stages: list[dict] = [_stage("judge top-k (replayed from cache)", judge_usage, len(qids), None, 0)]
    writer = NearMissWriter(gen, None, task, n=args.near_miss_n, temperature=hcfg["temperature"],
                            max_tokens=hcfg["max_tokens"], seed=args.seed)
    before, t1 = Usage(**gen.usage.as_dict()), time.time()
    nm_text = _in_chunks(lambda part: writer.generate_all(part), queries, args.chunk, "L3 near-miss", gen)
    stages.append(_stage(f"L3 near-miss passages (n={args.near_miss_n})", _diff(gen.usage, before), len(qids),
                         time.time() - t1, gen.rate_limit_hits))
    _write_docs(runs_dir / f"nearmiss.{gen_slug}.n{args.near_miss_n}.s{args.seed}.{suffix}.docs.jsonl", queries, nm_text)

    evidence_ids = {q: select_evidence(top_k[q], judgments.get(q, {}), threshold, args.max_evidence) for q in qids}
    evidence = {q: [ds.doc_text(d) for d in ids] for q, ids in evidence_ids.items()}
    rewriter = GroundedRewriter(gen, task, n=args.regen_n, temperature=hcfg["temperature"],
                                max_tokens=hcfg["max_tokens"], seed=args.seed, evidence_words=args.evidence_words)
    regen_text, copy_rates = {}, {}
    for draft in args.drafts:
        before, t1 = Usage(**gen.usage.as_dict()), time.time()
        drafts = {q: hyde_text[q][0] for q in qids if hyde_text.get(q)} if draft == "hyde" else None
        regen_text[draft] = _in_chunks(lambda part: rewriter.generate_all(part, evidence, drafts), queries, args.chunk,
                                       f"L4 rewrites ({draft})", gen)
        stages.append(_stage(f"L4 rewrites (n={args.regen_n}, draft: {draft})", _diff(gen.usage, before), len(qids),
                             time.time() - t1, gen.rate_limit_hits))
        _write_docs(runs_dir / f"regen.{gen_slug}.n{args.regen_n}.s{args.seed}.{draft}.{suffix}.docs.jsonl",
                    queries, regen_text[draft])
        copy_rates[draft] = _copy_rate(regen_text[draft], evidence)
    if args.generate_only:
        print(markdown_table(stages, list(stages[0]), 2))
        print(f"generated; {time.time() - t0:.0f}s total")
        return

    # 3. Embeddings: queries, HyDE documents, near-misses, rewrites (generated passages are cached by text).
    setup = setup_dense(args.dataset, args.split, cfg, dataset=ds)
    index = setup.index
    q_vecs = {q: setup.q_vecs[q] for q in qids}
    enc = CachedEncoder(setup.encoder, repo_path(cfg["paths"]["cache"], "gen_embeddings"))
    hyde_vecs, hyde_emb = HyDE(None, enc, task).vectors(q_vecs, hyde_text)
    writer.encoder = enc
    nm_vecs = writer.vectors(nm_text)
    regen = {}
    for draft, text in regen_text.items():
        # Queries without evidence (or without usable output) keep their original HyDE documents.
        merged = {q: text.get(q) or hyde_text[q] for q in hyde_text}
        regen[draft] = (*HyDE(None, enc, task).vectors(q_vecs, merged), sum(bool(text.get(q)) for q in qids))
    print(f"encoded; {time.time() - t0:.0f}s so far", flush=True)

    # 4. Every configuration.
    base = dict(k=k, threshold=threshold, alpha=rc["alpha"], beta=rc["beta"],
                normalize_components=rc["normalize_components"])
    hyde_rq = hyde_usage["calls"] / hyde_usage["queries"]
    judge_rq = judge_usage.calls / len(qids)
    nm_rq = stages[1]["requests"] / len(qids)
    regen_rq = {d: s["requests"] / len(qids) for d, s in zip(args.drafts, stages[2:])}

    def fb(**kw):
        extra, fallback, negs = kw.pop("extra"), kw.pop("fallback"), kw.pop("negs", None)
        params = FeedbackParams(**base, **kw)
        return feedback_run(q_vecs, hybrid, index, judge, params, args.depth, extra_vecs=extra, fallback_vecs=fallback,
                            remove_self=ds.remove_self, neg_vecs=negs)[0]

    def search(vecs: dict) -> dict:
        return index.search_run(qids, np.stack([vecs[q] for q in qids]), args.depth, ds.remove_self)

    configs: list[dict] = []

    def add(key, addon, label, run, requests, gamma="-", neg="-", vs=("default",)):
        configs.append({"key": key, "addon": addon, "label": label, "run": run, "requests/q": requests,
                        "gamma": gamma, "neg": neg, "vs": list(vs)})

    stored = runs_dir / f"{judge_tag}.rocchio.g{rc['gamma']:g}.{rc['neg_mode']}.hyde.{ds.split}.run"
    add("hybrid", "ref", "Hybrid BM25 + Contriever (the judged list)", hybrid, 0, vs=())
    add("hyde", "ref", "HyDE (seed 0)", search(hyde_vecs), hyde_rq, vs=())
    add("default", "ref", f"Grounded HyDE default (γ={rc['gamma']:g} {rc['neg_mode']}, corpus negatives; stored run)",
        {q: read_trec_run(stored).get(q, {}) for q in qids}, hyde_rq + judge_rq, rc["gamma"], "corpus", vs=())
    add("ghyde.g0", "ref", "Grounded HyDE, γ = 0 (no negatives)",
        fb(gamma=0.0, delta=args.delta, extra=hyde_emb, fallback=hyde_vecs), hyde_rq + judge_rq, 0.0, vs=())

    for g, m in SETTINGS:
        add(f"l3.nojudge.g{g:g}.{m}", "L3", f"HyDE + imagined negatives, no judge (γ={g:g} {m})",
            search({q: push_away(hyde_vecs[q], nm_vecs.get(q), g, m, rc["normalize_components"]) for q in qids}),
            hyde_rq + nm_rq, g, "imagined", vs=("default", "hyde"))
    for g, m in SETTINGS:
        for source, rq in (("corpus", 0.0), ("imagined", nm_rq), ("both", nm_rq)):
            vs = () if (source, g, m) == ("corpus", rc["gamma"], rc["neg_mode"]) else ("default",)
            add(f"l3.{source}.g{g:g}.{m}", "L3", f"Grounded HyDE, {source} negatives (γ={g:g} {m})",
                fb(gamma=g, neg_mode=m, delta=args.delta, extra=hyde_emb, fallback=hyde_vecs, neg_source=source,
                   negs=nm_vecs), hyde_rq + judge_rq + rq, g, source, vs=vs)

    for draft, (r_vecs, r_emb, n_regen) in regen.items():
        tag, rq = ("" if draft == "hyde" else ".nodraft"), hyde_rq + judge_rq + regen_rq[draft]
        name = "rewrites" if draft == "hyde" else "fresh grounded passages (no draft)"
        add(f"l4{tag}.text", "L4", f"Text space only: HyDE vector from the {name}", search(r_vecs), rq,
            vs=("default", "hyde"))
        for g, m in [(0.0, "plain"), *SETTINGS]:
            add(f"l4{tag}.both.g{g:g}" + (f".{m}" if g else ""), "L4",
                f"Text + embedding space: Rocchio γ={g:g}{' ' + m if g else ''}, {name} as δ",
                fb(gamma=g, neg_mode=m, delta=args.delta, extra=r_emb, fallback=r_vecs), rq, g,
                "corpus" if g else "-")
        if draft == "hyde":
            g, m = rc["gamma"], rc["neg_mode"]
            add(f"l3l4.g{g:g}.{m}", "L3+L4", f"Rewrites as δ + corpus and imagined negatives (γ={g:g} {m})",
                fb(gamma=g, neg_mode=m, delta=args.delta, extra=r_emb, fallback=r_vecs, neg_source="both",
                   negs=nm_vecs), rq + nm_rq, g, "both")

    # 5. Scores and tests against the default run (and HyDE for the judge-free / text-only rows).
    pq = {c["key"]: per_query(c["run"], qrels, ["nDCG@10"])["nDCG@10"] for c in configs}
    for c in configs:
        c.update(evaluate(c["run"], qrels, ["nDCG@10", "R@100"]))
        write_trec_run(c["run"], runs_dir / f"addon.{gen_slug}.{c['key']}.{suffix}.run", f"addon.{c['key']}")
    tests = _tests([(ds.name, c["key"], b, pq[c["key"]], pq[b]) for c in configs for b in c["vs"]])
    repro = next(c for c in configs if c["key"] == f"l3.corpus.g{rc['gamma']:g}.{rc['neg_mode']}")
    stored_ndcg = next(c for c in configs if c["key"] == "default")["nDCG@10"]

    diag = _diagnostics(qids, ds, index, q_vecs, top_k, judgments, threshold, nm_vecs, hyde_vecs,
                        {d: v[0] for d, v in regen.items()})
    diag.update({f"rewrites that copy an evidence passage [{d}] (share)": r for d, r in copy_rates.items()})
    report = _report(ds, qids, args, k, threshold, configs, tests, stages, diag, repro["nDCG@10"], stored_ndcg,
                     evidence_ids)
    print("\n" + report)
    results_dir = repo_path(cfg["paths"]["results"])
    stem = f"{ds.name}.{suffix}.addons.{gen_slug}"
    (results_dir / f"{stem}.md").write_text(report + "\n", encoding="utf-8")
    (results_dir / f"{stem}.json").write_text(json.dumps({
        "dataset": ds.name, "split": ds.split, "queries": len(qids), "generator": gen.model,
        "judge": scorer.model_name, "judge_mode": "batch" if batch else "pointwise", "threshold": threshold,
        "settings": {k_: v for k_, v in vars(args).items() if k_ not in ("summary", "config")},
        "reproduced_default_ndcg10": repro["nDCG@10"], "stored_default_ndcg10": stored_ndcg,
        "queries_with_evidence": {d: v[2] for d, v in regen.items()},
        "stages": stages, "api": gen.report(), "diagnostics": diag,
        "configs": [{k_: v for k_, v in c.items() if k_ != "run"} | {"per_query_ndcg10": pq[c["key"]]}
                    for c in configs],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {results_dir / stem}.{{md,json}} ({time.time() - t0:.0f}s total)")


def _in_chunks(fn, queries: dict[str, str], size: int, label: str, client) -> dict:
    """fn over chunks of the queries, with a progress line per chunk (generation can take hours when throttled)."""
    out, qids, t = {}, list(queries), time.time()
    for i in range(0, len(qids), size):
        out.update(fn({q: queries[q] for q in qids[i : i + size]}))
        u = client.usage
        print(f"[{time.strftime('%H:%M:%S')}] {label}: {min(i + size, len(qids))}/{len(qids)} queries, "
              f"{u.calls - u.cached_calls} new requests in total, {client.rate_limit_hits} HTTP 429s, "
              f"{time.time() - t:.0f}s", flush=True)
    return out


def _read_docs(path: Path) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r["docs"] for r in map(json.loads, f)}


def _write_docs(path: Path, queries: dict[str, str], docs: dict[str, list[str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in queries:
            if q in docs:
                f.write(json.dumps({"qid": q, "query": queries[q], "docs": docs[q]}, ensure_ascii=False) + "\n")


def _copy_rate(rewrites: dict[str, list[str]], evidence: dict[str, list[str]], words: int = 12) -> float:
    """Share of rewrites whose first `words` words appear verbatim in one of the query's evidence passages."""
    flags = [" ".join(r.split()[:words]) in " ".join(e.split())
             for q, rs in rewrites.items() for r in rs for e in [" ".join(evidence.get(q, []))]]
    return float(np.mean(flags)) if flags else 0.0


def _diff(now: Usage, before: Usage) -> Usage:
    return Usage(**{f: v - getattr(before, f) for f, v in now.as_dict().items()})


def _stage(name: str, u: Usage, n: int, wall: float | None, rate_limit_hits: int) -> dict:
    """requests: as originally sent (cached calls count too, so a rerun reports the same cost)."""
    return {"stage": name, "requests": u.calls, "new_requests": u.calls - u.cached_calls,
            "requests/q": u.calls / n, "prompt_tokens/q": u.prompt_tokens / n,
            "completion_tokens/q": u.completion_tokens / n, "latency_s/request": u.latency_s / u.calls if u.calls else 0.0,
            "wall_s": "-" if wall is None else round(wall, 1), "429s_so_far": rate_limit_hits}


def _tests(pairs: list[tuple]) -> list[dict]:
    """Paired t-test and Wilcoxon per (dataset, system, baseline), Holm-corrected over the whole list."""
    rows = []
    for dataset, a, b, xa, xb in pairs:
        t = paired_test(xa, xb)
        rows.append({"dataset": dataset, "system": a, "vs": b, "n": t["n"], "mean": 100 * t["mean_a"],
                     "baseline": 100 * t["mean_b"], "Δ": 100 * t["delta"], "t_p": t["t_p"],
                     "wilcoxon_p": t["wilcoxon_p"]})
    if rows:
        for r, at, aw in zip(rows, holm([r["t_p"] for r in rows]), holm([r["wilcoxon_p"] for r in rows])):
            r["t_p (Holm)"], r["wilcoxon_p (Holm)"] = at, aw
            r["sig"] = "**" if at < 0.01 and aw < 0.01 else "*" if at < 0.05 and aw < 0.05 else ""
    return rows


def _cos(a, b) -> float:
    return float(unit(np.asarray(a, dtype=np.float64)) @ unit(np.asarray(b, dtype=np.float64)))


def _diagnostics(qids, ds, index, q_vecs, top_k, judgments, threshold, nm_vecs, hyde_vecs, regen_vecs) -> dict:
    """Where the negatives and the rewritten HyDE vectors sit, measured against the qrels (analysis only).

    rel = centroid of the qrels-relevant documents of a query (each normalized). Corpus negatives are the
    judged non-relevant top-k documents; "mislabelled" = the share of them the qrels call relevant."""
    out: dict[str, list[float]] = {}
    mislabelled, corpus_negs = 0, 0
    for q in qids:
        rel_ids = [d for d, r in ds.qrels.get(q, {}).items() if r >= 1 and d in index._row]
        if not rel_ids:
            continue
        rel = centroid(index.vectors(rel_ids))
        neg_ids = [d for d in top_k[q] if judgments.get(q, {}).get(d, 1.0) < threshold]
        corpus_negs += len(neg_ids)
        mislabelled += sum(ds.is_relevant(q, d) for d in neg_ids)
        if neg_ids:
            cn = centroid(index.vectors(neg_ids))
            out.setdefault("cos(corpus negatives, query)", []).append(_cos(cn, q_vecs[q]))
            out.setdefault("cos(corpus negatives, relevant)", []).append(_cos(cn, rel))
        if q in nm_vecs:
            im = centroid(nm_vecs[q])
            out.setdefault("cos(imagined negatives, query)", []).append(_cos(im, q_vecs[q]))
            out.setdefault("cos(imagined negatives, relevant)", []).append(_cos(im, rel))
            if neg_ids:
                out.setdefault("cos(imagined, corpus negatives)", []).append(_cos(im, cn))
        out.setdefault("cos(HyDE vector, relevant)", []).append(_cos(hyde_vecs[q], rel))
        for draft, vecs in regen_vecs.items():
            out.setdefault(f"cos(rewritten HyDE vector [{draft}], relevant)", []).append(_cos(vecs[q], rel))
    diag = {name: float(np.mean(v)) for name, v in out.items()}
    diag["corpus negatives per query"] = corpus_negs / len(qids)
    diag["corpus negatives that the qrels call relevant (share)"] = mislabelled / corpus_negs if corpus_negs else 0.0
    return diag


def _report(ds, qids, args, k, threshold, configs, tests, stages, diag, repro, stored, evidence_ids) -> str:
    vs_default = {t["system"]: t for t in tests if t["vs"] == "default"}
    vs_hyde = {t["system"]: t for t in tests if t["vs"] == "hyde"}
    rows = []
    for c in configs:
        d, h = vs_default.get(c["key"]), vs_hyde.get(c["key"])
        rows.append({"add-on": c["addon"], "configuration": c["label"], "requests/q": c["requests/q"],
                     "nDCG@10": 100 * c["nDCG@10"], "R@100": 100 * c["R@100"],
                     "Δ vs default": f"{d['Δ']:+.2f}{d['sig']}" if d else "",
                     "p vs default (t / W, Holm)": f"{d['t_p (Holm)']:.3g} / {d['wilcoxon_p (Holm)']:.3g}" if d else "",
                     "Δ vs HyDE": f"{h['Δ']:+.2f}{h['sig']}" if h else ""})
    with_ev = sum(bool(v) for v in evidence_ids.values())
    title = (f"## {ds.name}/{ds.split}, {len(qids)} queries: add-ons L3 and L4 (nDCG@10 and R@100 × 100)\n\n"
             f"Judged list: hybrid top-{k}, judge threshold {threshold}; "
             f"δ = {args.delta}; {args.near_miss_n} near-miss passages and {args.regen_n} rewrites per request. "
             f"{with_ev} of {len(qids)} queries have judged-relevant evidence (up to {args.max_evidence} documents, "
             f"{args.evidence_words} words each) and get rewrites; the others keep their HyDE documents. "
             f"Requests/q counts every LLM request behind a row (HyDE, judge, near-miss, rewrite). "
             f"Reproduced default: {100 * repro:.2f} (stored run {100 * stored:.2f}). "
             "Tests: paired t-test and Wilcoxon on per-query nDCG@10, Holm-corrected over this table; "
             "* both p < 0.05, ** both p < 0.01.")
    stat = lambda v: {k_: (round(x, 2) if isinstance(x, float) else x) for k_, x in v.items()}
    return "\n\n".join([
        title,
        markdown_table(rows, list(rows[0]), 2),
        "## LLM requests",
        markdown_table([stat(s) for s in stages], list(stages[0]), 2),
        "## Diagnostics (cosines are means over queries; qrels used for analysis only)",
        markdown_table([{"measure": k_, "value": v} for k_, v in diag.items()], ["measure", "value"], 3),
    ])


# --- pooled summary -------------------------------------------------------------------------------------

def summary(cfg: dict, split: str) -> None:
    gen_slug = slug(cfg["llm"].get("model") or provider_settings(cfg)[1]["model"])
    results_dir = repo_path(cfg["paths"]["results"])
    data = {}
    for name in ORDER:
        path = results_dir / f"{name}.{split}.addons.{gen_slug}.json"
        if path.exists():
            data[name] = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        raise SystemExit(f"no results/<dataset>.{split}.addons.{gen_slug}.json yet")
    names = list(data)
    cfgs = {n: {c["key"]: c for c in d["configs"]} for n, d in data.items()}
    keys = list(dict.fromkeys(k_ for n in names for k_ in cfgs[n]))
    first = {k_: next(cfgs[n][k_] for n in names if k_ in cfgs[n]) for k_ in keys}

    pairs, pooled = [], {}
    for n in names:
        for k_, c in cfgs[n].items():
            for b in c["vs"]:
                pairs.append((n, k_, b, c["per_query_ndcg10"], cfgs[n][b]["per_query_ndcg10"]))
                pa, pb = pooled.setdefault((k_, b), ({}, {}))
                pa.update({f"{n}:{q}": v for q, v in c["per_query_ndcg10"].items()})
                pb.update({f"{n}:{q}": v for q, v in cfgs[n][b]["per_query_ndcg10"].items()})
    if len(names) > 1:
        pairs += [("pooled", k_, b, xa, xb) for (k_, b), (xa, xb) in pooled.items()]
    tests = _tests(pairs)
    sig = {(t["dataset"], t["system"], t["vs"]): t for t in tests}

    def mark(n, k_):
        t = sig.get((n, k_, "default"))
        return f" {'↑' if t['Δ'] > 0 else '↓'}{t['sig']}" if t and t["sig"] else ""

    def score(n, k_):
        if k_ not in cfgs.get(n, {}):
            return ""
        return f"{100 * cfgs[n][k_]['nDCG@10']:.1f}{mark(n, k_)}"

    def pooled_score(k_):
        if len(names) < 2 or not all(k_ in cfgs[n] for n in names):
            return ""
        vals = [v for n in names for v in cfgs[n][k_]["per_query_ndcg10"].values()]
        return f"{100 * np.mean(vals):.1f}{mark('pooled', k_)}"

    def table(addons):
        rows = []
        for k_ in keys:
            if first[k_]["addon"] not in addons:
                continue
            row = {"configuration": first[k_]["label"]}
            row.update({n: score(n, k_) for n in names})
            if len(names) > 1:
                row[f"pooled ({sum(d['queries'] for d in data.values())} q)"] = pooled_score(k_)
            row["requests/q"] = " / ".join(f"{cfgs[n][k_]['requests/q']:.2f}" for n in names if k_ in cfgs[n])
            rows.append(row)
        return markdown_table(rows, list(rows[0]), 2)

    usage_rows = []
    for n, d in data.items():
        for s in d["stages"]:
            usage_rows.append({"dataset": n, **{k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in s.items()}})
    diag_keys = list(dict.fromkeys(k_ for d in data.values() for k_ in d["diagnostics"]))
    diag_rows = [{"measure": k_, **{n: data[n]["diagnostics"].get(k_, "") for n in names}} for k_ in diag_keys]
    for t in tests:
        for key in ("t_p", "wilcoxon_p", "t_p (Holm)", "wilcoxon_p (Holm)"):
            t[key] = f"{t[key]:.3g}"
    text = "\n\n".join([
        "# LLM add-ons L3 (imagined near-miss negatives) and L4 (grounded regeneration)",
        f"nDCG@10 × 100 on the test sets; generator and judge {data[names[0]]['generator']} "
        f"({data[names[0]]['judge_mode']} judging, threshold {data[names[0]]['threshold']}). "
        "Marks compare with the default Grounded HyDE run (γ = 0.15 orthogonal + HyDE): paired t-test and "
        f"Wilcoxon on per-query nDCG@10, Holm-corrected over all {len(tests)} tests below; ↑/↓ better/worse with "
        "* both p < 0.05, ** both p < 0.01. Requests/q = all LLM requests behind a row, per dataset in column order.",
        "## Reference", table({"ref"}),
        "## L3: imagined near-miss negatives", table({"L3"}),
        "## L4: grounded regeneration (text space vs embedding space)", table({"L4", "L3+L4"}),
        "## All tests", markdown_table(tests, ["dataset", "system", "vs", "n", "mean", "baseline", "Δ", "t_p (Holm)",
                                               "wilcoxon_p (Holm)", "sig"], 2),
        "## LLM requests per stage", markdown_table(usage_rows, list(usage_rows[0]), 2),
        "## Diagnostics", markdown_table(diag_rows, ["measure", *names], 3),
    ])
    out = results_dir / "llm_addons.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
