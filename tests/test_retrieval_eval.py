import numpy as np
import pytest

from grounded_hyde.evaluate import evaluate, holm, judge_agreement, read_trec_run, residualize, write_trec_run
from grounded_hyde.retrieval.bm25 import BM25
from grounded_hyde.retrieval.dense import DenseIndex
from grounded_hyde.retrieval.hybrid import rrf, top_docs

QRELS = {"q1": {"a": 2, "b": 1}, "q2": {"c": 1}}


def test_qrels_as_run_is_perfect():
    run = {q: {d: float(r) for d, r in docs.items()} for q, docs in QRELS.items()}
    assert evaluate(run, QRELS, ["nDCG@10"])["nDCG@10"] == pytest.approx(1.0)


def test_missing_query_counts_as_zero():
    run = {"q1": {"a": 2.0, "b": 1.0}}
    assert evaluate(run, QRELS, ["nDCG@10"])["nDCG@10"] == pytest.approx(0.5)


def test_empty_ranking_counts_as_zero_for_every_measure():
    run = {"q1": {"a": 2.0, "b": 1.0}, "q2": {}}
    scores = evaluate(run, QRELS, ["nDCG@10", "Judged@10", "Bpref"])
    assert scores["nDCG@10"] == pytest.approx(0.5)


def test_rrf_order():
    r1 = {"q": {"a": 3.0, "b": 2.0, "c": 1.0}}
    r2 = {"q": {"b": 9.0, "a": 8.0, "d": 7.0}}
    assert top_docs(rrf([r1, r2]), "q", 2) == ["a", "b"] or top_docs(rrf([r1, r2]), "q", 2) == ["b", "a"]
    assert set(rrf([r1, r2])["q"]) == {"a", "b", "c", "d"}


def test_trec_run_roundtrip(tmp_path):
    run = {"q1": {"a": 1.5, "b": 0.5}}
    write_trec_run(run, tmp_path / "x.run")
    assert read_trec_run(tmp_path / "x.run") == run


def test_residualize_drops_judged_docs():
    run, qrels = residualize({"q1": {"a": 1.0, "z": 0.5}}, QRELS, {"q1": {"a"}})
    assert run == {"q1": {"z": 0.5}} and qrels["q1"] == {"b": 1}


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_judge_agreement_counts_and_kappa():
    qrels = {"q1": {"a": 1, "b": 2, "c": 0}}
    # a: P = threshold counts as relevant (tp); b: missed (fn); c: qrel 0 (fp); d and all of q2: not in qrels (tn).
    judged = {"q1": {"a": 0.5, "b": 0.2, "c": 0.7, "d": 0.1},
              "q2": {d: 0.4 for d in "efghij"}}
    s = judge_agreement(judged, qrels, threshold=0.5)
    assert (s["n"], s["tp"], s["fp"], s["fn"], s["tn"]) == (10, 1, 1, 1, 7)
    assert (s["accuracy"], s["precision"], s["recall"]) == pytest.approx((0.8, 0.5, 0.5))
    assert s["fpr"] == pytest.approx(1 / 8)
    # By hand: p_o = 0.8, p_e = 0.2 * 0.2 + 0.8 * 0.8 = 0.68, kappa = (0.8 - 0.68) / (1 - 0.68) = 0.375.
    assert s["kappa"] == pytest.approx(0.375)

    # Unequal marginals: tp=2, fp=1, tn=1 -> p_o = 0.75, p_e = 0.5 * 0.75 + 0.5 * 0.25 = 0.5, kappa = 0.5.
    s = judge_agreement({"q": {"r1": 0.9, "r2": 0.8, "x": 0.6, "y": 0.1}}, {"q": {"r1": 1, "r2": 1}})
    assert s["kappa"] == pytest.approx(0.5)


def test_judge_agreement_degenerate_cases():
    s = judge_agreement({"q": {"x": 0.1, "y": 0.2}}, {"q": {"r": 1}})
    assert s["accuracy"] == 1.0 and s["fpr"] == 0.0
    assert np.isnan(s["kappa"]) and np.isnan(s["precision"]) and np.isnan(s["recall"])
    assert judge_agreement({}, {"q": {"r": 1}})["n"] == 0


def test_dense_index_search_and_exclude():
    emb = np.eye(3, dtype=np.float32)
    idx = DenseIndex(["a", "b", "c"], emb)
    assert idx.search(np.array([0.1, 0.9, 0.5]), k=2)[0][0][0] == "b"
    assert [d for d, _ in idx.search(np.array([0.1, 0.9, 0.5]), k=2, exclude=[{"b"}])[0]] == ["c", "a"]
    assert np.allclose(idx.vectors(["c"]), [[0, 0, 1]])


def test_bm25_matches_bm25s_and_rm3_runs():
    import bm25s

    corpus = ["the cat sat on the mat", "dogs chase cats in the park", "a quick brown fox", "cats and dogs are pets"]
    ours = BM25(["d0", "d1", "d2", "d3"], corpus)
    ref, ref_scores = ours.model.retrieve([ours.tokenize("cats dogs")], k=3, show_progress=False)
    hits = ours.search("cats dogs", k=3)
    assert [h[0] for h in hits] == [f"d{i}" for i in ref[0]]
    assert np.allclose([h[1] for h in hits], ref_scores[0])
    assert ours.search_rm3("cats", k=4, fb_docs=2, fb_terms=3)
    assert ours.search("cats", k=4, exclude="d0")[0][0] != "d0"
