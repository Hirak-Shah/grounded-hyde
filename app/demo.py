"""Grounded HyDE, step by step: an interactive Gradio demo on SciFact (proposal C6).

For a SciFact test query, or any claim you type, the page shows every stage and every LLM role:

1. first-stage retrieval: BM25, Contriever and their hybrid (reciprocal rank fusion);
2. the LLM as **writer**: the 8 hypothetical passages of HyDE;
3. the LLM as **judge**: P(relevant) for each of the hybrid top-20, checked against the qrels for test queries;
4. the rankings side by side: hybrid, HyDE, ReDE-RF and Grounded HyDE, with nDCG@10 when qrels exist;
5. what the LLM calls cost: requests, tokens, and whether they came from the cache.

The settings are the README's: Lightning as generator and batched judge (threshold 0.2), the judged
list is the hybrid top-20, and Grounded HyDE is the default row (gamma = 0.15 orthogonal + HyDE, delta = 0.5).

The 300 test queries were run in the experiments, so their LLM answers are in cache/llm and the demo
answers them with no API call. For them the first stage is read from runs/scifact/*.test.run, the
rankings the experiments judged, so every number matches the reported runs. A typed query is computed
live and calls the configured API (NVIDIA by default, key in .env); the page says when it is waiting
on the rate limit.

    python app/demo.py              # then open http://127.0.0.1:7860
    python app/demo.py --offline    # never call the API (typed queries then show an error)

http://127.0.0.1:7860/?q=957 opens the page with test query 957 already run.
"""

from __future__ import annotations

import argparse
import html
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage analytics sent to Gradio

import numpy as np

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import DATASETS, Dataset
from grounded_hyde.evaluate import per_query
from grounded_hyde.expansion.hyde import HyDE
from grounded_hyde.feedback.judges import MemoJudge
from grounded_hyde.feedback.loop import FeedbackParams, feedback_search
from grounded_hyde.llm import LLMClient, MissingAPIKey, make_judge, provider_settings, truncate_words
from grounded_hyde.pipeline import setup_dense
from grounded_hyde.retrieval.bm25 import BM25
from grounded_hyde.retrieval.hybrid import rrf

DATASET, SPLIT = "scifact", "test"
SHOW = 10                 # rows shown per ranking
PREVIEW_WORDS = 40        # words of each HyDE passage shown before "show all"
KEEP = 100                # ranking depth kept per method (enough for nDCG@10 and R@100)
FIRST_STAGE_DEPTH = 1000  # BM25 / Contriever depth fused by RRF, as in run_baselines.py
GROUNDED_DELTA = 0.5      # weight of the HyDE passages in Grounded HyDE (run_grounded.py --delta; README rows)
TYPED = "typed"           # query id used for a typed query
# Test queries worth a look (per-query nDCG@10 from the saved runs, hybrid / HyDE / ReDE-RF / Grounded HyDE):
EXAMPLES = ["957",   # 0.63 / 0.63 / 0.63 / 1.00: only the grounded update finds the answer at rank 1
            "1368",  # 0.33 / 0.50 / 1.00 / 1.00
            "1088",  # 0.33 / 1.00 / 0.50 / 1.00
            "569"]   # 1.00 / 1.00 / 0.00 / 0.63: ReDE-RF's plain mean collapses; the query anchor limits the damage
FIRST_STAGE = ["BM25", "Contriever", "Hybrid"]
COMPARED = ["Hybrid", "HyDE", "ReDE-RF", "Grounded HyDE"]


class DemoError(RuntimeError):
    """A query the demo cannot answer (shown on the page, not as a traceback)."""


class APIGate:
    """Sits between LLMClient and the API: blocks requests when they are not allowed, and records
    rate-limit waits so the page can say what it is waiting for.

    Cached answers never reach `_create`, so a fully cached query passes the gate with zero requests."""

    def __init__(self, client: LLMClient, allow: bool, reason: str = ""):
        self.client, self.allow, self.reason = client, allow, reason
        self.wait_until, self.wait_kind = 0.0, ""
        self._create, self._throttle = client._create, client._throttle
        client._create, client._throttle = self._guarded_create, self._watched_throttle

    def _guarded_create(self, params: dict):
        if not self.allow:
            raise DemoError(self.reason or "API calls are off")
        return self._create(params)

    def _watched_throttle(self) -> None:
        c, now = self.client, time.monotonic()
        until = max(c._next_slot, c._pause_until)  # what LLMClient._throttle is about to sleep until
        if until > now + 0.2:
            self.wait_until = until
            self.wait_kind = "429" if c._pause_until >= c._next_slot else "rpm"
        try:
            self._throttle()
        finally:
            self.wait_until = 0.0

    def waiting(self) -> str | None:
        """A sentence for the status line while a request waits on the rate limit, else None."""
        left = self.wait_until - time.monotonic()
        if left < 0.5:
            return None
        if self.wait_kind == "429":
            return f"The API answered HTTP 429 (too many requests): waiting {left:.0f} s before retrying."
        interval = self.client._interval
        rate = f" (about {60.0 / interval:.0f} requests per minute)" if interval else ""
        return f"Waiting on the API rate limit{rate}: next request in {left:.0f} s."


@dataclass
class QueryResult:
    """Everything one query produced; filled stage by stage."""

    text: str
    qid: str | None                      # set for a SciFact test query
    qrels: dict[str, int]
    source: str = ""                     # where the first stage came from
    first_stage: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    hyde_docs: list[str] = field(default_factory=list)
    judged: list[tuple[str, float]] = field(default_factory=list)   # hybrid top-k with P(relevant)
    rankings: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    usage: dict[str, dict] = field(default_factory=dict)            # LLM stage -> usage delta
    timings: dict[str, float] = field(default_factory=dict)         # stage -> seconds
    fallbacks: int = 0                   # judge batches that fell back to one request per document
    done: bool = False


def load_saved_runs(runs_dir: Path, depth: int = KEEP) -> dict[str, dict[str, list[tuple[str, float]]]] | None:
    """{method: {qid: [(doc, score), ...]}} from the experiments' first-stage run files, or None if one is missing."""
    files = {"BM25": "bm25", "Contriever": "contriever", "Hybrid": "hybrid"}
    paths = {m: runs_dir / f"{f}.{SPLIT}.run" for m, f in files.items()}
    if not all(p.exists() for p in paths.values()):
        return None
    out = {}
    for method, path in paths.items():
        run: dict[str, list[tuple[str, float]]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                qid, _, doc, _, score, _ = line.split()
                run.setdefault(qid, []).append((doc, float(score)))
        out[method] = {q: sorted(hits, key=lambda x: -x[1])[:depth] for q, hits in run.items()}
    return out


class DemoEngine:
    def __init__(self, cfg: dict, dataset: Dataset, encoder, index, q_vecs: dict[str, np.ndarray], bm25: BM25,
                 scorer, *, titles: dict[str, str] | None = None, saved_runs: dict | None = None,
                 offline: bool = False, has_key: bool = True, provider: str = ""):
        """scorer: the batched API judge; its client also writes the HyDE passages (one client, one rate limit)."""
        self.cfg, self.ds, self.encoder, self.index, self.q_vecs, self.bm25 = cfg, dataset, encoder, index, q_vecs, bm25
        self.scorer, self.client = scorer, scorer.client
        self.titles, self.saved = titles or {}, saved_runs
        self.provider, self.has_key, self.offline = provider, has_key, offline
        reason = ("the demo runs with --offline" if offline else
                  "no API key is set (add it to .env, see README 'API key')")
        self.gate = APIGate(self.client, allow=has_key and not offline,
                            reason=f"This query is not in the LLM cache and {reason}. Pick a SciFact test query instead.")
        hc = cfg["llm"]["hyde"]
        self.hyde = HyDE(self.client, encoder, dataset.task, n=hc["n"], temperature=hc["temperature"],
                         max_tokens=hc["max_tokens"], seed=hc["seed"])
        rc, self.k = cfg["rocchio"], cfg["feedback"]["k"]
        self.threshold = cfg["judge"].get("batch_threshold", cfg["feedback"]["threshold"])  # calibrated for batches
        common = dict(k=self.k, threshold=self.threshold, alpha=rc["alpha"], beta=rc["beta"],
                      normalize_components=rc["normalize_components"])
        self.params = {
            "ReDE-RF": FeedbackParams(update="average", **common),   # positives only, plain mean; falls back to q
            "Grounded HyDE": FeedbackParams(gamma=rc["gamma"], neg_mode=rc["neg_mode"], delta=GROUNDED_DELTA,
                                            **common),
        }
        self.text_to_qid = {" ".join(ds_text.split()): q for q, ds_text in dataset.queries.items()}
        self.stage = ""
        self.cached = self.cached_test_queries()

    @classmethod
    def from_config(cls, cfg: dict, offline: bool = False) -> "DemoEngine":
        import ir_datasets

        provider, pset = provider_settings(cfg)
        task, has_key = DATASETS[DATASET]["task"], True
        try:
            scorer = make_judge(cfg, task, mode="batch")
        except MissingAPIKey:
            # Build the client with a placeholder key; the gate then refuses every request that is not cached.
            has_key, env = False, pset["api_key_env"]
            os.environ[env] = "no-key"
            try:
                scorer = make_judge(cfg, task, mode="batch")
            finally:
                os.environ.pop(env, None)
        setup = setup_dense(DATASET, SPLIT, cfg)
        ds = setup.dataset
        bm25 = BM25(ds.doc_ids, ds.doc_texts, **cfg["bm25"])
        titles = {d.doc_id: d.title for d in ir_datasets.load(f"beir/{DATASET}").docs_iter()}
        saved = load_saved_runs(repo_path(cfg["paths"]["runs"], DATASET))
        return cls(cfg, ds, setup.encoder, setup.index, setup.q_vecs, bm25, scorer, titles=titles,
                   saved_runs=saved, offline=offline, has_key=has_key, provider=provider)

    # --- documents -------------------------------------------------------------------------

    def title(self, doc_id: str) -> str:
        t = self.titles.get(doc_id)
        return t if t else " ".join(self.ds.doc_text(doc_id).split()[:14])

    def abstract(self, doc_id: str) -> str:
        text, t = self.ds.doc_text(doc_id), self.titles.get(doc_id, "")
        return text[len(t):].strip() if t and text.startswith(t) else text

    # --- pipeline --------------------------------------------------------------------------

    def first_stage(self, qid: str | None, text: str, q_vec: np.ndarray) -> tuple[dict, str]:
        """BM25, Contriever and hybrid rankings, and a note on where they came from."""
        if qid is not None and self.saved is not None and qid in self.saved["Hybrid"]:
            return ({m: self.saved[m].get(qid, []) for m in FIRST_STAGE},
                    "read from the experiment's run files (runs/scifact/*.test.run), so the judged top-20 is "
                    "the one in the reported results")
        bm25 = dict(self.bm25.search(text, FIRST_STAGE_DEPTH))
        dense = dict(self.index.search(q_vec, k=FIRST_STAGE_DEPTH)[0])
        fused = rrf([{"q": bm25}, {"q": dense}], k=self.cfg["hybrid"]["rrf_k"], depth=FIRST_STAGE_DEPTH)["q"]
        ranked = {m: sorted(r.items(), key=lambda x: -x[1])[:KEEP]
                  for m, r in (("BM25", bm25), ("Contriever", dense), ("Hybrid", fused))}
        return ranked, "computed live: BM25 (bm25s) and Contriever (Pyserini's prebuilt vectors), fused by RRF (k = 60)"

    def _judge_fn(self, text: str):
        def judge(_qid: str, doc_ids: list[str]) -> list[float]:
            return list(self.scorer(text, [self.ds.doc_text(d) for d in doc_ids])) if doc_ids else []
        return MemoJudge(judge)

    def cached_test_queries(self) -> set[str]:
        """Test queries whose HyDE passages and judgments are all in the LLM cache (they run with no API call)."""
        allow, self.gate.allow = self.gate.allow, False
        out = set()
        try:
            for qid in self.ds.query_ids:
                text = self.ds.queries[qid]
                try:
                    self.hyde.generate_all({qid: text})
                    ranked, _ = self.first_stage(qid, text, self.q_vecs[qid])
                    self.scorer(text, [self.ds.doc_text(d) for d, _ in ranked["Hybrid"][: self.k]])
                except DemoError:
                    continue
                out.add(qid)
        finally:
            self.gate.allow = allow
            self.client.usage.__init__()  # the probe is not part of any query's usage
            self.scorer.fallbacks = 0
        return out

    def _usage_since(self, before: dict, hits_before: int) -> dict:
        now = self.client.usage.as_dict()
        d = {k: now[k] - before[k] for k in now}
        d["api_requests"] = d["calls"] - d["cached_calls"]
        d["rate_limit_hits"] = self.client.rate_limit_hits - hits_before
        return d

    def run(self, text: str):
        """Run one query; yields the QueryResult after each stage so the page can fill in as it goes."""
        text = " ".join(text.split())
        if not text:
            raise DemoError("Type a claim, or pick a SciFact test query.")
        qid = self.text_to_qid.get(text)
        key = qid or TYPED
        r = QueryResult(text=text, qid=qid, qrels=dict(self.ds.qrels.get(qid, {})) if qid else {})

        def lap(stage: str, t0: float) -> float:
            r.timings[stage] = time.perf_counter() - t0
            return time.perf_counter()

        t = time.perf_counter()
        self.stage = "Encoding the query; BM25, Contriever and hybrid retrieval"
        q_vec = self.q_vecs[qid] if qid in self.q_vecs else self.encoder.encode_one(text)
        r.first_stage, r.source = self.first_stage(qid, text, q_vec)
        t = lap("First stage (query encoding, BM25, Contriever, RRF)", t)
        yield r

        self.stage = "LLM as writer: generating the 8 HyDE passages"
        before, hits = self.client.usage.as_dict(), self.client.rate_limit_hits
        r.hyde_docs = self.hyde.generate_all({key: text})[key]
        r.usage["Writer: 8 HyDE passages"] = self._usage_since(before, hits)
        t = lap("HyDE passages (LLM)", t)
        self.stage = "Encoding the HyDE passages with Contriever (CPU)"
        hyde_vecs, doc_vecs = self.hyde.vectors({key: q_vec}, {key: r.hyde_docs})
        r.rankings["HyDE"] = self.index.search(hyde_vecs[key], k=KEEP)[0]
        t = lap("HyDE encoding and search", t)
        yield r

        self.stage = f"LLM as judge: P(relevant) for the hybrid top-{self.k}, one batched request"
        judge = self._judge_fn(text)
        initial = [d for d, _ in r.first_stage["Hybrid"]]
        top = initial[: self.k]
        before, hits, fb = self.client.usage.as_dict(), self.client.rate_limit_hits, self.scorer.fallbacks
        r.judged = [(d, float(p)) for d, p in zip(top, judge(key, top))]
        r.usage[f"Judge: hybrid top-{self.k}"] = self._usage_since(before, hits)
        r.fallbacks = self.scorer.fallbacks - fb
        t = lap("Judging (LLM)", t)
        yield r

        self.stage = "Feedback: ReDE-RF and Grounded HyDE"
        r.rankings["Hybrid"] = r.first_stage["Hybrid"]
        r.rankings["ReDE-RF"], _ = feedback_search(key, q_vec, initial, self.index, judge, self.params["ReDE-RF"],
                                                   depth=KEEP)
        r.rankings["Grounded HyDE"], _ = feedback_search(key, q_vec, initial, self.index, judge,
                                                         self.params["Grounded HyDE"], depth=KEEP,
                                                         extra_vecs=doc_vecs[key], fallback_vec=hyde_vecs[key])
        t = lap("Feedback searches", t)
        if r.qrels:
            runs = {m: r.first_stage[m] for m in ("BM25", "Contriever")}
            runs.update({m: r.rankings[m] for m in COMPARED})
            for m, hits in runs.items():
                pq = per_query({key: dict(hits)}, {key: r.qrels}, ["nDCG@10", "R@100"])
                r.metrics[m] = {name: vals[key] for name, vals in pq.items()}
        r.done = True
        self.stage = ""
        yield r


# --- rendering (plain HTML, styled by CSS below; works in light and dark mode) -------------------

CSS = """
.gh table {border-collapse: collapse; width: 100%; font-size: 0.88rem; table-layout: fixed;}
.gh th, .gh td {border-bottom: 1px solid var(--border-color-primary); padding: 5px 7px; text-align: left;
  vertical-align: top; overflow-wrap: anywhere;}
.gh th {font-weight: 600; color: var(--body-text-color-subdued);}
.gh td.rk, .gh th.rk {width: 2.6em; color: var(--body-text-color-subdued); text-align: right;}
.gh .rel {background: rgba(34, 197, 94, 0.20);}
.gh .did {font-family: var(--font-mono); font-size: 0.78rem; color: var(--body-text-color-subdued); margin-right: 6px;}
.gh .badge {display: inline-block; border-radius: 4px; padding: 0 5px; margin-left: 5px; font-size: 0.72rem;
  font-weight: 700; background: rgba(59, 130, 246, 0.22);}
.gh .muted {color: var(--body-text-color-subdued);}
.gh .note {margin: 4px 0 10px 0; font-size: 0.9rem;}
.gh .cards {display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 10px;
  align-items: start;}
.gh .card {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 8px 11px; font-size: 0.86rem;
  line-height: 1.4;}
.gh .card b {display: block; margin-bottom: 3px;}
.gh details.card summary {list-style: none;} .gh details.card summary::-webkit-details-marker {display: none;}
.gh details.card[open] .preview {display: none;}
.gh .more {color: var(--color-accent); white-space: nowrap;}
.gh .bar {display: inline-block; width: 70px; height: 8px; border-radius: 4px; vertical-align: middle;
  background: var(--border-color-primary); margin-right: 6px; overflow: hidden;}
.gh .bar > span {display: block; height: 100%; background: #3b82f6;}
.gh .tp {color: #16a34a; font-weight: 600;} .gh .tn {color: var(--body-text-color-subdued);}
.gh .fp, .gh .fn {color: #dc2626; font-weight: 600;}
.gh details summary {cursor: pointer;}
.gh details div {margin-top: 4px; font-size: 0.82rem; color: var(--body-text-color-subdued);}
.gh .best {font-weight: 700;}
.gh .scroll {overflow-x: auto;}
.gh-status p {margin: 0;}
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _cut(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _doc_cell(eng: DemoEngine, r: QueryResult, doc: str | None, judged_rel: set[str], width: int = 80) -> str:
    if doc is None:
        return "<td></td>"
    cls = ' class="rel"' if r.qrels.get(doc, 0) >= 1 else ""
    badge = '<span class="badge" title="The LLM judge called this relevant">J</span>' if doc in judged_rel else ""
    tip = _esc(_cut(eng.abstract(doc), 500))
    return (f'<td{cls} title="{tip}"><span class="did">{_esc(doc)}</span>'
            f"{_esc(_cut(eng.title(doc), width))}{badge}</td>")


def _ranking_table(eng: DemoEngine, r: QueryResult, columns: dict[str, list[tuple[str, float]]], width: int) -> str:
    judged_rel = {d for d, p in r.judged if p >= eng.threshold}
    head = '<tr><th class="rk">#</th>' + "".join(f"<th>{_esc(c)}</th>" for c in columns) + "</tr>"
    rows = []
    for i in range(SHOW):
        cells = "".join(_doc_cell(eng, r, hits[i][0] if i < len(hits) else None, judged_rel, width)
                        for hits in columns.values())
        rows.append(f'<tr><td class="rk">{i + 1}</td>{cells}</tr>')
    return f'<div class="scroll"><table>{head}{"".join(rows)}</table></div>'


def _legend(r: QueryResult) -> str:
    rel = ('<span class="rel">&nbsp;green&nbsp;</span> = relevant in the SciFact qrels; ' if r.qrels else
           "A typed query has no qrels, so nothing is marked relevant; ")
    return (f'<p class="note muted">{rel}<span class="badge">J</span> = the LLM judge called it relevant. '
            "Hover a document for its abstract.</p>")


def render_query_info(eng: DemoEngine, r: QueryResult) -> str:
    if r.qid:
        n = sum(v >= 1 for v in r.qrels.values())
        cached = "its LLM answers are cached, so it runs offline" if r.qid in eng.cached else "not cached: calls the API"
        return (f'<div class="gh"><p class="note"><b>SciFact test query {_esc(r.qid)}</b> · {n} relevant '
                f"document{'s' if n != 1 else ''} in the qrels · {cached}.</p></div>")
    return ('<div class="gh"><p class="note"><b>Typed query</b> · not in the SciFact test set, so there are no qrels '
            "and no nDCG. Computed live; the LLM calls go to the API unless they are cached.</p></div>")


def render_first_stage(eng: DemoEngine, r: QueryResult) -> str:
    if not r.first_stage:
        return ""
    note = f'<p class="note muted">Top {SHOW} of each; {_esc(r.source)}.</p>'
    return f'<div class="gh">{note}{_ranking_table(eng, r, r.first_stage, 60)}{_legend(r)}</div>'


def render_hyde(eng: DemoEngine, r: QueryResult) -> str:
    if not r.hyde_docs:
        return ""
    def card(i: int, p: str) -> str:  # the first PREVIEW_WORDS words; a click shows the whole passage
        words = p.split()
        head = f'<b>Passage {i} <span class="muted">· {len(words)} words</span></b>'
        if len(words) <= PREVIEW_WORDS:
            return f'<div class="card">{head}{_esc(p)}</div>'
        return (f'<details class="card"><summary>{head}<span class="preview">'
                f'{_esc(" ".join(words[:PREVIEW_WORDS]))} … <span class="more">show all</span></span></summary>'
                f"{_esc(p)}</details>")

    cards = "".join(card(i, p) for i, p in enumerate(r.hyde_docs, start=1))
    note = (f'<p class="note muted">{eng.client.model} wrote these from the official HyDE prompt (temperature '
            f"{eng.hyde.temperature}, seed {eng.hyde.seed}). They may be wrong: HyDE only needs them to look like "
            "relevant abstracts. The HyDE vector is the mean of the query embedding and these 8 embeddings.</p>")
    return f'<div class="gh">{note}<div class="cards">{cards}</div></div>'


def render_judge(eng: DemoEngine, r: QueryResult) -> str:
    if not r.judged:
        return ""
    tau, has_qrels = eng.threshold, bool(r.qrels)
    n_rel = sum(p >= tau for _, p in r.judged)
    summary = (f"The judge called <b>{n_rel} of {len(r.judged)}</b> documents relevant (P &ge; {tau:g}, the "
               "threshold calibrated for batched judging).")
    if has_qrels:
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for d, p in r.judged:
            counts[("t" if (p >= tau) == (r.qrels.get(d, 0) >= 1) else "f") + ("p" if p >= tau else "n")] += 1
        prec = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else float("nan")
        rec = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else float("nan")
        summary += (f" Against the qrels: {counts['tp']} TP, {counts['fp']} FP, {counts['fn']} FN, {counts['tn']} TN "
                    f"(precision {prec:.2f}, recall {rec:.2f}). Documents missing from the qrels count as not relevant.")
    if r.fallbacks:
        summary += f" {r.fallbacks} batch answer(s) were malformed, so those documents were judged one by one."
    soft = "" if eng.client.supports_logprobs else " (this provider returns no logprobs, so P is a hard 0 or 1)"
    head = ('<tr><th class="rk">#</th><th>Document (hybrid rank)</th><th style="width:150px">P(relevant)'
            f'{soft}</th><th style="width:90px">Judge</th>'
            + ('<th style="width:80px">Qrels</th><th style="width:150px">Judge vs qrels</th>' if has_qrels else "")
            + "</tr>")
    rows = []
    labels = {"tp": "agrees (relevant)", "tn": "agrees", "fp": "false positive", "fn": "missed"}
    for i, (d, p) in enumerate(r.judged, start=1):
        rel_j, rel_q = p >= tau, r.qrels.get(d, 0) >= 1
        cls = ' class="rel"' if rel_q else ""
        doc = (f'<details><summary><span class="did">{_esc(d)}</span>{_esc(_cut(eng.title(d), 110))}</summary>'
               f"<div>The judge saw: {_esc(truncate_words(eng.ds.doc_text(d), eng.scorer.max_doc_words))}</div></details>")
        cells = (f'<td class="rk">{i}</td><td{cls}>{doc}</td>'
                 f'<td><span class="bar"><span style="width:{100 * p:.0f}%"></span></span>{p:.2f}</td>'
                 f"<td>{'relevant' if rel_j else '-'}</td>")
        if has_qrels:
            kind = ("t" if rel_j == rel_q else "f") + ("p" if rel_j else "n")
            cells += f"<td>{'relevant' if rel_q else '-'}</td><td class=\"{kind}\">{labels[kind]}</td>"
        rows.append(f"<tr>{cells}</tr>")
    return (f'<div class="gh"><p class="note">{summary}</p><p class="note muted">Click a document to see the text '
            f'the judge saw (the first {eng.scorer.max_doc_words} words).</p>'
            f'<div class="scroll"><table>{head}{"".join(rows)}</table></div></div>')


def render_rankings(eng: DemoEngine, r: QueryResult) -> str:
    if not r.done:
        return ""
    tau = eng.threshold
    n_pos = sum(p >= tau for _, p in r.judged)
    n_neg = len(r.judged) - n_pos
    gp, rp = eng.params["Grounded HyDE"], eng.params["ReDE-RF"]
    if n_pos:
        how = (f"<b>Grounded HyDE</b>: v = {gp.alpha:g}·q̂ + {gp.beta:g}·centroid(R) + {gp.delta:g}·centroid(H) "
               f"&minus; {gp.gamma:g}·n&#8869;, with R = the {n_pos} document{'s' if n_pos != 1 else ''} the judge "
               f"called relevant, H = the {len(r.hyde_docs)} HyDE passages, and n&#8869; = the centroid of the "
               f"{n_neg} judged non-relevant documents, minus its part along q̂ and centroid(R) "
               f"({gp.neg_mode} negatives). Every part is normalized first. "
               f"<b>ReDE-RF</b>: the plain mean of the query vector and the {n_pos} relevant documents.")
    else:
        how = ("The judge called nothing relevant, so <b>Grounded HyDE</b> falls back to the HyDE vector and "
               "<b>ReDE-RF</b> to the query vector.")
    columns = {m: r.rankings[m] for m in COMPARED}
    parts = [f'<p class="note">{how}</p>', _ranking_table(eng, r, columns, 55), _legend(r)]
    if r.metrics:
        methods = list(r.metrics)
        best = max(r.metrics[m]["nDCG@10"] for m in methods)
        head = "<tr><th>Method</th><th>nDCG@10</th><th>R@100</th><th>Relevant in top 10</th></tr>"
        rows = []
        for m in methods:
            hits = r.first_stage.get(m) or r.rankings.get(m)
            n_top = sum(r.qrels.get(d, 0) >= 1 for d, _ in hits[:SHOW])
            v = r.metrics[m]["nDCG@10"]
            cls = ' class="best"' if v == best else ""
            rows.append(f"<tr><td{cls}>{_esc(m)}</td><td{cls}>{v:.3f}</td><td>{r.metrics[m]['R@100']:.3f}</td>"
                        f"<td>{n_top}</td></tr>")
        parts.append(f'<p class="note"><b>This query against the qrels</b></p>'
                     f'<div class="scroll"><table style="max-width:560px">{head}{"".join(rows)}</table></div>')
    return f'<div class="gh">{"".join(parts)}</div>'


def render_usage(eng: DemoEngine, r: QueryResult) -> str:
    if not r.usage:
        return ""
    keys = ["calls", "cached_calls", "api_requests", "prompt_tokens", "completion_tokens", "latency_s"]
    total = {k: sum(u[k] for u in r.usage.values()) for k in keys + ["rate_limit_hits"]}
    head = ("<tr><th>LLM role</th><th>Requests</th><th>From cache</th><th>Sent to the API</th>"
            "<th>Prompt tokens</th><th>Completion tokens</th><th>LLM time (s)</th></tr>")
    rows = [f"<tr><td>{_esc(stage)}</td>" + "".join(
                f"<td>{u[k]:.1f}</td>" if k == "latency_s" else f"<td>{u[k]:,}</td>" for k in keys) + "</tr>"
            for stage, u in list(r.usage.items()) + [("Total", total)]]
    if total["calls"] and not total["api_requests"]:
        mode = ("<b>Offline:</b> every LLM request was answered from the cache, so nothing was sent to the API. "
                "Tokens and LLM time are those of the original call.")
    else:
        mode = (f"<b>{total['api_requests']} request(s) went to the API</b> ({_esc(eng.provider)}, "
                f"{_esc(eng.client.model)}).")
        if total["rate_limit_hits"]:
            mode += f" The API answered HTTP 429 (rate limit) {total['rate_limit_hits']} time(s); the client waited and retried."
    timing = " · ".join(f"{_esc(k)} {v:.1f} s" for k, v in r.timings.items())
    return (f'<div class="gh"><p class="note">{mode}</p><div class="scroll"><table>{head}{"".join(rows)}</table></div>'
            f'<p class="note muted">Wall clock on this machine: {timing}.</p></div>')


RENDERERS = [render_query_info, render_first_stage, render_hyde, render_judge, render_rankings, render_usage]


def render_all(eng: DemoEngine, r: QueryResult) -> list[str]:
    return [f(eng, r) for f in RENDERERS]


# --- page -----------------------------------------------------------------------------------------


def build_ui(eng: DemoEngine):
    import gradio as gr

    model = eng.client.model
    n_test = len(eng.ds.query_ids)
    if eng.offline:
        api = "The demo runs with <code>--offline</code>: typed queries that are not cached show an error."
    elif eng.has_key:
        api = (f"A typed query calls <code>{_esc(model)}</code> on the {_esc(eng.provider)} API: one request for the "
               "8 HyDE passages and one for the judgments.")
    else:
        api = "No API key found (see README, 'API key'), so typed queries that are not cached show an error."
    header = f"""<div class="gh">
<h1 style="margin-bottom:4px">Grounded HyDE, step by step</h1>
<p class="note">SciFact: {len(eng.ds.doc_ids):,} paper abstracts, {n_test} test claims. Type a claim or pick a test
query. The page shows each stage and each LLM role: <b>&#9312;</b> first-stage retrieval, <b>&#9313;</b> the LLM as
<b>writer</b> (HyDE), <b>&#9314;</b> the LLM as <b>judge</b>, <b>&#9315;</b> the rankings with and without judged
feedback, <b>&#9316;</b> what the LLM calls cost.</p>
<p class="note muted">{len(eng.cached)} of {n_test} test queries have their LLM answers in the cache and run offline.
{api} Settings as in the README: judged list = hybrid top-{eng.k}, judge threshold {eng.threshold:g}, Grounded HyDE =
&gamma; {eng.params['Grounded HyDE'].gamma:g} {eng.params['Grounded HyDE'].neg_mode} + HyDE (&delta; {GROUNDED_DELTA:g}).
The add-on roles (near-miss negatives, regeneration, router) are not in the demo yet.</p></div>"""

    choices = [(f"{q} · {eng.ds.queries[q]}" + ("" if q in eng.cached else "  (not cached: calls the API)"), q)
               for q in eng.ds.query_ids]
    examples = [[eng.ds.queries[q]] for q in EXAMPLES if q in eng.ds.queries]

    with gr.Blocks(title="Grounded HyDE demo") as demo:
        # Outputs are created first and rendered further down, so the examples (which need them) can sit
        # right under the query box.
        status = gr.Markdown(elem_classes="gh-status", render=False)
        info, first, hyde, judge, ranks, usage = (gr.HTML(render=False) for _ in range(6))
        views = [info, first, hyde, judge, ranks, usage]
        outputs = [status] + views

        def on_run(text: str):
            """Runs the query in a worker thread; meanwhile the status line shows the stage and any rate-limit wait."""
            events: queue.Queue = queue.Queue()

            def work():
                try:
                    for res in eng.run(text or ""):
                        events.put(("partial", res))
                except DemoError as e:
                    events.put(("error", str(e)))
                except Exception as e:  # shown on the page; the traceback goes to the console
                    import traceback

                    traceback.print_exc()
                    events.put(("error", f"{type(e).__name__}: {e}"))
                events.put(("end", None))

            threading.Thread(target=work, daemon=True).start()
            t0 = time.monotonic()
            yield {status: "⏳ Starting…", **{v: "" for v in views}}
            while True:
                try:
                    kind, item = events.get(timeout=0.5)
                except queue.Empty:
                    line = f"⏳ **{eng.stage or 'Working'}** · {time.monotonic() - t0:.0f} s"
                    wait = eng.gate.waiting()
                    if wait:
                        line += f"  \n🚦 {wait}"
                    yield {status: line}
                    continue
                if kind == "partial":
                    line = ("⏳ **" + (eng.stage or "Working") + f"** · {time.monotonic() - t0:.0f} s") if not item.done \
                        else _done_line(item, time.monotonic() - t0)
                    yield {status: line, **dict(zip(views, render_all(eng, item)))}
                elif kind == "error":
                    yield {status: f"⚠️ {item}"}
                else:
                    break

        gr.HTML(header)
        with gr.Row(equal_height=True):
            query = gr.Textbox(label="Query: a scientific claim", scale=5, lines=1, autofocus=True,
                               placeholder="e.g. Vitamin D supplementation lowers the risk of respiratory infections.")
            run_btn = gr.Button("Run", variant="primary", scale=1, min_width=100)
        picker = gr.Dropdown(choices=choices, value=None, label=f"Or pick a SciFact test query ({n_test})",
                             filterable=True)
        if examples:
            gr.Examples(examples=examples, inputs=query, outputs=outputs, fn=on_run, run_on_click=True,
                        cache_examples=False,
                        label="Examples: test queries where the methods differ (cached, so they run offline)")
        status.render()
        info.render()
        for title, view in [("① First stage: BM25, Contriever, hybrid (RRF)", first),
                            ("② LLM as writer: the 8 HyDE passages", hyde),
                            (f"③ LLM as judge: P(relevant) for the hybrid top-{eng.k}", judge),
                            ("④ Rankings: hybrid, HyDE, ReDE-RF and Grounded HyDE", ranks),
                            ("⑤ LLM requests and tokens", usage)]:
            gr.Markdown(f"## {title}")
            view.render()

        # One query at a time, whichever control started it; the status line shows progress, so no overlays.
        one = dict(concurrency_limit=1, concurrency_id="pipeline", show_progress="hidden")
        run_btn.click(on_run, query, outputs, **one)
        query.submit(on_run, query, outputs, **one)
        picker.input(lambda q: eng.ds.queries.get(q, "") if q else "", picker, query).then(on_run, query, outputs, **one)

        def on_load(request: gr.Request):
            """?q=<test query id> (or ?q=<text>) in the URL runs that query when the page opens."""
            q = (request.query_params.get("q", "") if request else "").strip()
            if not q:
                yield {status: ""}
                return
            text = eng.ds.queries.get(q, q)
            yield {query: text}
            yield from on_run(text)

        # Gradio injects the request only if it can resolve this hint; under `from __future__ import annotations`
        # it is the string "gr.Request", which it cannot resolve because gradio is imported in this function.
        on_load.__annotations__["request"] = gr.Request

        demo.load(on_load, None, [query] + outputs, **one)
    return demo


def _done_line(r: QueryResult, seconds: float) -> str:
    sent = sum(u["api_requests"] for u in r.usage.values())
    calls = sum(u["calls"] for u in r.usage.values())
    llm = (f"{calls} LLM requests, all from the cache (no API call)" if not sent else
           f"{sent} of {calls} LLM requests sent to the API")
    return f"✅ Done in {seconds:.1f} s · {llm}."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--offline", action="store_true", help="never call the API; only cached queries work")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    import gradio as gr

    t0 = time.time()
    print("Loading SciFact, Contriever, BM25 and the LLM cache...")
    eng = DemoEngine.from_config(load_config(args.config), offline=args.offline)
    print(f"Ready in {time.time() - t0:.0f} s: {len(eng.cached)} of {len(eng.ds.query_ids)} test queries cached; "
          f"API {'off' if eng.offline or not eng.has_key else 'on'}.")
    demo = build_ui(eng)
    demo.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, css=CSS,
                                                   theme=gr.themes.Soft(), show_error=True)


if __name__ == "__main__":
    main()
