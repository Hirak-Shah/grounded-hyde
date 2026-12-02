"""Add-ons L3 (imagined near-miss negatives) and L4 (grounded regeneration), with mocked LLM responses."""

from types import SimpleNamespace

import numpy as np
import pytest

from grounded_hyde.expansion.near_miss import NearMissWriter, push_away
from grounded_hyde.expansion.regenerate import GroundedRewriter, select_evidence
from grounded_hyde.feedback.judges import OracleJudge
from grounded_hyde.feedback.loop import FeedbackParams, _negatives, feedback_search
from grounded_hyde.feedback.rocchio import rocchio, unit
from grounded_hyde.llm import CacheMiss, LLMClient
from grounded_hyde.prompts import near_miss_messages, regenerate_messages
from grounded_hyde.retrieval.dense import DenseIndex


def mocked_client(tmp_path, monkeypatch, reply):
    """An LLMClient whose API returns reply(request, i) for each of the n choices asked for."""
    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, native_n=True, supports_logprobs=False)
    calls = []

    def create(**req):
        calls.append(req)
        choices = [SimpleNamespace(message=SimpleNamespace(content=reply(req, i)), logprobs=None)
                   for i in range(req.get("n") or 1)]
        return SimpleNamespace(choices=choices, usage=SimpleNamespace(prompt_tokens=40, completion_tokens=30))

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    return client, calls


class FakeEncoder:
    """Bag-of-words over a tiny vocabulary, so tests can reason about directions."""
    VOCAB = ["vitamin", "bone", "heart", "cancer"]

    def encode(self, texts, show_progress=False):
        return np.array([[t.lower().count(w) + 0.01 for w in self.VOCAB] for t in texts], dtype=np.float32)


# --- prompts --------------------------------------------------------------------------------------------

def test_near_miss_prompt_uses_task_wording():
    sci = near_miss_messages("scifact", "Vitamin D prevents fractures.")
    assert sci[0]["role"] == "system" and "passage text only" in sci[0]["content"]
    assert "scientific paper passage" in sci[1]["content"] and "does NOT support or refute the claim" in sci[1]["content"]
    assert sci[1]["content"].endswith("Claim: Vitamin D prevents fractures.\nPassage:")
    generic = near_miss_messages("dbpedia-entity", "who wrote x")[1]["content"]
    assert generic.startswith("Please write a passage that is on the same topic as the query")


def test_regenerate_prompt_with_and_without_draft():
    with_draft = regenerate_messages("trec-covid", "how does it spread?", ["E1", "E2"], draft="My draft.")[1]["content"]
    assert "[1] E1\n\n[2] E2" in with_draft and "My draft." in with_draft
    assert "Rewrite the draft" in with_draft and with_draft.endswith("Question: how does it spread?\nPassage:")
    fresh = regenerate_messages("trec-covid", "how does it spread?", ["E1"])[1]["content"]
    assert "draft" not in fresh and fresh.startswith("Below are passages from the collection")


# --- L3 -------------------------------------------------------------------------------------------------

def test_near_miss_writer_one_request_per_query_and_cleans_labels(tmp_path, monkeypatch):
    client, calls = mocked_client(tmp_path, monkeypatch, lambda req, i: f"**Passage:** heart text {i}")
    writer = NearMissWriter(client, FakeEncoder(), "scifact", n=3, seed=0)
    docs = writer.generate_all({"q1": "vitamin bone", "q2": "cancer"})
    assert len(calls) == 2 and all(c["n"] == 3 for c in calls)
    assert docs["q1"] == ["heart text 0", "heart text 1", "heart text 2"]
    prompts = sorted(c["messages"][1]["content"] for c in calls)  # requests run concurrently: any order
    assert prompts[0].endswith("Claim: cancer\nPassage:") and prompts[1].endswith("Claim: vitamin bone\nPassage:")
    vecs = writer.vectors(docs)
    assert vecs["q1"].shape == (3, 4)
    # A rerun is served from the cache: no new requests.
    writer.generate_all({"q1": "vitamin bone", "q2": "cancer"})
    assert len(calls) == 2 and client.usage.cached_calls == 2


def test_push_away_equals_hyde_at_gamma_zero_and_moves_away_from_near_misses():
    hyde = np.array([1.0, 1.0, 0.0, 0.0])
    near = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.8, 0.0]])
    assert np.allclose(push_away(hyde, near, 0.0), unit(hyde))
    assert np.allclose(push_away(hyde, None, 0.5), unit(hyde))
    pushed = push_away(hyde, near, 0.5)
    c = unit(near.mean(0))
    assert pushed @ c < unit(hyde) @ c
    ortho = push_away(hyde, near, 0.5, "ortho")
    assert ortho @ unit(hyde) > pushed @ unit(hyde)  # the orthogonal push keeps more of the HyDE direction


def toy_index():
    ids = ["n1", "n2", "r1"]
    emb = np.array([[1, 0.2, 0, 0], [1, 0, 0.2, 0], [0.2, 1, 0, 0]], dtype=np.float32)
    return DenseIndex(ids, emb)


def test_negative_sources_in_the_feedback_loop():
    idx = toy_index()
    neg = {"n1": 0.0, "n2": 0.0}
    imagined = np.array([[0, 0, 0, 1.0], [0, 0, 0, 2.0]], dtype=np.float32)
    corpus_vecs, w = _negatives(neg, imagined, idx, FeedbackParams(neg_source="corpus"))
    assert corpus_vecs.shape == (2, 4) and w is None
    vecs, w = _negatives(neg, imagined, idx, FeedbackParams(neg_source="imagined"))
    assert np.array_equal(vecs, imagined) and w is None
    vecs, w = _negatives(neg, imagined, idx, FeedbackParams(neg_source="both"))
    assert vecs.shape == (4, 4) and np.allclose(w, [0.25, 0.25, 0.25, 0.25])  # half the weight per source
    vecs, w = _negatives(neg, None, idx, FeedbackParams(neg_source="both"))  # nothing imagined: corpus only
    assert vecs.shape == (2, 4)
    vecs, w = _negatives({}, imagined, idx, FeedbackParams(neg_source="both"))  # no corpus negatives
    assert np.array_equal(vecs, imagined)
    with pytest.raises(ValueError):
        _negatives(neg, imagined, idx, FeedbackParams(neg_source="dreamed"))


def test_feedback_search_with_imagined_negatives():
    idx = toy_index()
    q = np.array([1, 1, 0, 0], dtype=np.float32)
    judge = OracleJudge({"q": {"r1": 1}})
    imagined = np.array([[0, 0, 0, 1.0]], dtype=np.float32)
    common = dict(k=3, beta=0.75, gamma=0.5, neg_mode="plain")
    _, trace = feedback_search("q", q, ["n1", "n2", "r1"], idx, judge, FeedbackParams(**common))
    hits_c, _ = feedback_search("q", q, ["n1", "n2", "r1"], idx, judge, FeedbackParams(**common))
    hits_i, _ = feedback_search("q", q, ["n1", "n2", "r1"], idx, judge,
                                FeedbackParams(**common, neg_source="imagined"), neg_vecs=imagined)
    assert hits_c[0][0] == hits_i[0][0] == "r1"
    # Imagined negatives only: the corpus negatives are not subtracted, so they keep a higher score.
    expected = rocchio(q, idx.vectors(["r1"]), imagined, beta=0.75, gamma=0.5)
    assert dict(hits_i)["n1"] == pytest.approx(float(idx.vectors(["n1"])[0] @ expected), rel=1e-5)
    assert dict(hits_i)["n1"] > dict(hits_c)["n1"]


# --- L4 -------------------------------------------------------------------------------------------------

def test_select_evidence_keeps_rank_order_threshold_and_cap():
    ranking = ["a", "b", "c", "d", "e"]
    judged = {"a": 0.1, "b": 0.9, "c": 0.3, "d": 0.95, "e": None}
    assert select_evidence(ranking, judged, 0.2, 5) == ["b", "c", "d"]
    assert select_evidence(ranking, judged, 0.2, 2) == ["b", "c"]
    assert select_evidence(ranking, {}, 0.2, 5) == []


def test_rewriter_skips_queries_without_evidence_and_truncates(tmp_path, monkeypatch):
    client, calls = mocked_client(tmp_path, monkeypatch, lambda req, i: f"Passage: bone rewrite {i}")
    rewriter = GroundedRewriter(client, "scifact", n=2, evidence_words=3)
    out = rewriter.generate_all({"q1": "vitamin", "q2": "cancer"},
                                {"q1": ["one two three four five"], "q2": []}, {"q1": "the draft", "q2": "d2"})
    assert list(out) == ["q1"] and out["q1"] == ["bone rewrite 0", "bone rewrite 1"]
    assert len(calls) == 1 and calls[0]["n"] == 2
    prompt = calls[0]["messages"][1]["content"]
    assert "[1] one two three\n" in prompt and "four" not in prompt and "the draft" in prompt


def test_cache_only_mode_refuses_uncached_requests(tmp_path, monkeypatch):
    client, calls = mocked_client(tmp_path, monkeypatch, lambda req, i: "1")
    msgs = [{"role": "user", "content": "x"}]
    client.chat(msgs)
    with client.cache_only():
        assert client.chat(msgs)["text"] == "1"  # cached: fine
        with pytest.raises(CacheMiss):
            client.chat([{"role": "user", "content": "new"}])
    assert len(calls) == 1
    client.chat([{"role": "user", "content": "new"}])  # outside the block the API is used again
    assert len(calls) == 2
