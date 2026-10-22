from types import SimpleNamespace

import numpy as np

from grounded_hyde.feedback.judges import MemoJudge, OracleJudge
from grounded_hyde.feedback.loop import FeedbackParams, feedback_search
from grounded_hyde.llm import LLMClient, _prob_from_logprobs
from grounded_hyde.retrieval.dense import DenseIndex

QRELS = {"q": {"r1": 1, "r2": 1}}


def toy_index():
    # Non-relevant docs n* sit next to the query; relevant docs r* point elsewhere.
    ids = ["n1", "n2", "n3", "r1", "r2"]
    emb = np.array([[1, 0.1, 0], [1, 0, 0.1], [0.9, 0.1, 0.1], [0.3, 1, 0], [0.2, 1, 0.1]], dtype=np.float32)
    return DenseIndex(ids, emb)


def test_oracle_judge_noise_is_deterministic():
    j1, j2 = OracleJudge(QRELS, noise=0.5, seed=1), OracleJudge(QRELS, noise=0.5, seed=1)
    docs = ["r1", "r2", "x", "y", "z"]
    assert j1("q", docs) == j2("q", docs)
    assert OracleJudge(QRELS)("q", docs) == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert OracleJudge(QRELS, unjudged="skip")("q", ["r1", "x"]) == [1.0, None]


def test_single_round_without_positives_falls_back_to_query():
    idx = toy_index()
    q = np.array([1, 0, 0], dtype=np.float32)
    hits, trace = feedback_search("q", q, ["n1", "n2"], idx, OracleJudge(QRELS), FeedbackParams(k=2, max_rounds=1))
    assert trace.found_in_round is None and set(trace.judged) == {"n1", "n2"}
    assert hits[0][0].startswith("n")


def test_escape_mode_finds_relevant_docs_and_moves_toward_them():
    idx = toy_index()
    q = np.array([1, 0, 0], dtype=np.float32)
    params = FeedbackParams(k=2, max_rounds=3, beta=2.0, gamma=0.5, neg_mode="ortho")
    hits, trace = feedback_search("q", q, ["n1", "n2"], idx, OracleJudge(QRELS), params)
    assert trace.found_in_round == 2
    assert hits[0][0] == "r1"


def test_memo_judge_asks_once_per_pair():
    calls = []

    def inner(qid, docs):
        calls.append((qid, list(docs)))
        return [None if d == "skip" else float(d == "r1") for d in docs]

    memo = MemoJudge(inner)
    assert memo("q", ["r1", "x", "skip"]) == [1.0, 0.0, None]
    assert memo("q", ["x", "r1", "y", "y", "skip"]) == [0.0, 1.0, 0.0, 0.0, None]
    assert memo("q2", ["r1"]) == [1.0]
    assert memo("q", []) == []
    # Only unseen pairs reach the judge, each once; the same doc under another query is a new pair.
    assert calls == [("q", ["r1", "x", "skip"]), ("q", ["y"]), ("q2", ["r1"])]
    assert memo.by_query() == {"q": {"r1": 1.0, "x": 0.0, "y": 0.0}, "q2": {"r1": 1.0}}


def test_memo_judge_shares_judgments_across_feedback_configs():
    idx = toy_index()
    q = np.array([1, 0, 0], dtype=np.float32)
    asked = []
    oracle = OracleJudge(QRELS)
    memo = MemoJudge(lambda qid, docs: asked.extend(docs) or oracle(qid, docs))
    for beta in (0.75, 2.0):  # beta changes the final vector but not which documents escape mode judges
        params = FeedbackParams(k=2, max_rounds=3, beta=beta, gamma=0.5, neg_mode="ortho")
        _, trace = feedback_search("q", q, ["n1", "n2"], idx, memo, params)
        assert trace.found_in_round == 2
    assert sorted(asked) == sorted(set(asked)) and len(asked) == len(trace.judged)


def test_prob_from_logprobs():
    assert _prob_from_logprobs({"1": np.log(0.75), "0": np.log(0.25)}, "1") == 0.75
    assert _prob_from_logprobs(None, "0") == 0.0
    assert _prob_from_logprobs({"maybe": -0.1}, "1") == 1.0


def test_llm_client_caches_and_counts_usage(tmp_path, monkeypatch):
    client = LLMClient("fake", base_url="http://localhost:1/v1", cache_dir=tmp_path)
    calls = []

    def create(**req):
        calls.append(req)
        msg = SimpleNamespace(content=f"doc seed {req.get('seed')}")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, logprobs=None)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    first = client.sample("write a passage", n=3, seed=0)
    again = client.sample("write a passage", n=3, seed=0)
    assert first == again == ["doc seed 0", "doc seed 1", "doc seed 2"]
    assert len(calls) == 3
    assert client.usage.calls == 6 and client.usage.cached_calls == 3
    assert client.usage.completion_tokens == 30
