"""The demo engine (app/demo.py) end to end on a toy corpus, with a faked LLM API."""

import importlib.util
import re
import sys
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grounded_hyde.config import load_config
from grounded_hyde.data import Dataset
from grounded_hyde.llm import APIBatchJudge, LLMClient
from grounded_hyde.retrieval.bm25 import BM25
from grounded_hyde.retrieval.dense import DenseIndex

_spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).resolve().parents[1] / "app" / "demo.py")
demo = importlib.util.module_from_spec(_spec)
sys.modules["demo_app"] = demo
_spec.loader.exec_module(demo)

DOCS = {
    "d1": "Podocytes migrate after kidney injury and are motile cells",
    "d2": "Kidney filtration depends on podocyte foot processes",
    "d3": "Stock markets fell sharply on Monday",
    "d4": "Bananas are rich in potassium",
    "d5": "Injury response of glomerular cells includes migration",
    "d6": "T cells in adult tissue are mostly memory cells",
}
QUERY = "Podocytes are motile and migrate in the presence of injury."


class HashEncoder:
    """Bag of words hashed into 32 dimensions: enough for a deterministic toy dense index."""

    def encode(self, texts, show_progress=False):
        out = np.zeros((len(texts), 32), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % 32] += 1
        return out

    def encode_one(self, text):
        return self.encode([text])[0]


def fake_api(calls):
    """HyDE requests get n passages; batched judge requests get "1 0 0 ..." (the first passage relevant)."""
    def create(**req):
        calls.append(req)
        m = re.search(r"exactly (\d+) digits", req["messages"][-1]["content"])
        texts = ([" ".join(["1"] + ["0"] * (int(m.group(1)) - 1))] if m else
                 [f"Podocytes migrate after injury, passage {i}." for i in range(req.get("n", 1))])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=t), logprobs=None) for t in texts],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10))
    return create


@pytest.fixture
def engine(tmp_path, monkeypatch):
    cfg = load_config()
    ids, texts = list(DOCS), list(DOCS.values())
    ds = Dataset(name="toy", split="test", task="scifact", doc_ids=ids, doc_texts=texts, queries={"q1": QUERY},
                 qrels={"q1": {"d1": 1}})
    enc = HashEncoder()
    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, native_n=True, supports_logprobs=False)
    calls = []
    monkeypatch.setattr(client.client.chat.completions, "create", fake_api(calls))
    scorer = APIBatchJudge(client, "scifact", max_doc_words=100, batch_docs=20)
    eng = demo.DemoEngine(cfg, ds, enc, DenseIndex(ids, enc.encode(texts)), {"q1": enc.encode_one(QUERY)},
                          BM25(ids, texts, **cfg["bm25"]), scorer)
    return eng, calls


def _last(gen):
    *_, r = gen
    return r


def test_test_query_runs_every_stage_then_comes_from_the_cache(engine):
    eng, calls = engine
    assert eng.cached == set() and calls == []  # the startup probe never calls the API

    r = _last(eng.run("  " + QUERY + " "))  # whitespace does not matter for matching a test query
    assert r.done and r.qid == "q1" and len(r.hyde_docs) == eng.hyde.n
    assert set(r.first_stage) == {"BM25", "Contriever", "Hybrid"}
    assert [d for d, _ in r.judged] == [d for d, _ in r.first_stage["Hybrid"][: eng.k]]
    assert r.judged[0][1] == 1.0 and all(p == 0.0 for _, p in r.judged[1:])
    assert set(r.rankings) == set(demo.COMPARED)
    assert set(r.metrics) == {"BM25", "Contriever", *demo.COMPARED}
    assert sum(u["api_requests"] for u in r.usage.values()) == 2 == len(calls)  # one HyDE request, one judge batch

    assert eng.cached_test_queries() == {"q1"}
    again = _last(eng.run(QUERY))
    assert sum(u["api_requests"] for u in again.usage.values()) == 0 and len(calls) == 2
    assert sum(u["cached_calls"] for u in again.usage.values()) == 2
    assert [d for d, _ in again.rankings["Grounded HyDE"]] == [d for d, _ in r.rankings["Grounded HyDE"]]


def test_typed_query_has_no_qrels_and_is_refused_when_offline(engine):
    eng, calls = engine
    r = _last(eng.run("Bananas are a source of potassium"))
    assert r.qid is None and not r.qrels and not r.metrics and r.done

    eng.gate.allow = False
    with pytest.raises(demo.DemoError, match="not in the LLM cache"):
        _last(eng.run("Memory T cells dominate adult tissue"))
    with pytest.raises(demo.DemoError):
        _last(eng.run("   "))


def test_pages_mark_relevant_and_judged_documents(engine):
    eng, _ = engine
    r = _last(eng.run(QUERY))
    info, first, hyde, judge, ranks, usage = demo.render_all(eng, r)
    assert "test query q1" in info
    assert 'class="rel"' in first and ">J</span>" in first
    assert hyde.count('class="card"') == eng.hyde.n
    assert "agrees (relevant)" in judge  # d1: judged relevant and relevant in the qrels
    assert "nDCG@10" in ranks and "Grounded HyDE" in ranks
    assert "Sent to the API" in usage


def test_page_builds(engine):
    pytest.importorskip("gradio")
    eng, calls = engine
    page = demo.build_ui(eng)
    assert page.title == "Grounded HyDE demo" and calls == []  # building the page calls no API
    import gradio as gr

    # ?q= needs the request: Gradio must see the gr.Request hint of the page-load handler.
    load = next(fn for fn in page.fns.values() if getattr(fn.fn, "__name__", "") == "on_load")
    assert load.fn.__annotations__["request"] is gr.Request


def test_gate_reports_rate_limit_waits(engine):
    eng, _ = engine
    client = eng.client
    assert eng.gate.waiting() is None
    client._next_slot = time.monotonic() + 1.5  # the next request may only start in 1.5 s
    t = threading.Thread(target=client._throttle)
    t.start()
    time.sleep(0.2)
    msg = eng.gate.waiting()
    t.join()
    assert msg and "rate limit" in msg
    assert eng.gate.waiting() is None  # cleared once the wait is over

    client._pause_until = client._next_slot = 0.0
    eng.gate.wait_until, eng.gate.wait_kind = time.monotonic() + 5, "429"
    assert "429" in eng.gate.waiting()
