"""L5 router: labels, budget curves, features and classifiers (offline; the API is faked)."""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from grounded_hyde.llm import APIBatchJudge, LLMClient
from grounded_hyde.selective.classifier import (RouterClassifier, balanced_weights, lodo_predict,
                                                 standardize_per_dataset, within_dataset_predict)
from grounded_hyde.selective.features import (CacheMiss, bm25_idf, cache_only, familiarity,
                                              familiarity_from_cache, familiarity_score, hyde_features,
                                              judge_features, qpp_post, qpp_pre, term_stats)
from grounded_hyde.selective.routing import (GROUNDED, HYBRID, HYDE, area, at_budget, binary_targets,
                                             budget_curve, headroom_captured, oracle_curve, p_vs_random, random_curve,
                                             route_by_threshold, route_labels, stratify)

# --- labels and curves ------------------------------------------------------------------------

S = np.array([[0.50, 0.40, 0.505],   # grounded wins by less than eps -> hybrid (cheapest)
              [0.20, 0.60, 0.61],    # HyDE within eps of grounded -> HyDE
              [0.10, 0.20, 0.90],    # grounded clearly best
              [0.30, 0.30, 0.30]])   # all tied -> hybrid


def test_labels_take_the_cheapest_route_within_eps():
    assert route_labels(S, 0.01).tolist() == [HYBRID, HYDE, GROUNDED, HYBRID]
    assert route_labels(S, 0.0).tolist() == [GROUNDED, GROUNDED, GROUNDED, HYBRID]
    t = binary_targets(S, 0.01)
    assert t["llm"].tolist() == [0, 1, 1, 0] and t["judge"].tolist() == [1, 0, 1, 0]


def test_budget_curve_endpoints_order_and_tokens():
    tokens = np.array([[0, 10, 30]] * 4, dtype=float)
    cur = budget_curve(S, np.array([0.1, 0.9, 0.5, 0.0]), GROUNDED, tokens, base_tokens=2.0)
    assert cur["ndcg"][0] == pytest.approx(S[:, 0].mean()) and cur["ndcg"][-1] == pytest.approx(S[:, 2].mean())
    # the highest-priority query (index 1) goes first: +0.41 over hybrid
    assert cur["ndcg"][1] == pytest.approx((S[:, 0].sum() + 0.41) / 4)
    assert cur["tokens"].tolist() == pytest.approx([2, 2 + 30 / 4, 2 + 60 / 4, 2 + 90 / 4, 2 + 120 / 4])
    assert at_budget(cur, 0.5) == pytest.approx(cur["ndcg"][2])
    mixed = budget_curve(S, np.arange(4), np.array([HYDE, HYDE, GROUNDED, GROUNDED]))
    assert mixed["ndcg"][-1] == pytest.approx(np.mean([0.40, 0.60, 0.90, 0.30]))


def test_oracle_bounds_every_router_and_random_is_the_straight_line():
    rng = np.random.default_rng(0)
    scores = rng.random((60, 3))
    orc = oracle_curve(scores, (GROUNDED,))
    for _ in range(20):
        cur = budget_curve(scores, rng.random(60), GROUNDED)
        assert np.all(orc["ndcg"] >= cur["ndcg"] - 1e-12)
    rand = random_curve(scores, GROUNDED, draws=300)
    assert rand["ndcg"][0] == pytest.approx(scores[:, 0].mean()) and rand["ndcg"][-1] == pytest.approx(scores[:, 2].mean())
    assert np.all(rand["lo"] <= rand["ndcg"] + 1e-12) and np.all(rand["ndcg"] <= rand["hi"] + 1e-12)
    assert headroom_captured(orc, rand, orc) == pytest.approx(1.0)
    assert headroom_captured(rand, rand, orc) == pytest.approx(0.0)
    assert area(orc) > area(rand)


def test_route_by_threshold():
    p_llm, p_judge = np.array([0.2, 0.6, 0.9]), np.array([0.9, 0.3, 0.7])
    assert route_by_threshold(p_llm, None).tolist() == [HYBRID, GROUNDED, GROUNDED]
    assert route_by_threshold(p_llm, p_judge).tolist() == [HYBRID, HYDE, GROUNDED]


# --- features ---------------------------------------------------------------------------------

CORPUS = ["the cat sat on the mat", "dogs chase cats", "a dog and a cat", "stock markets fell sharply"]


def test_qpp_pre_matches_bm25_idf_and_counts_unknown_terms():
    stats = term_stats(CORPUS)
    f = qpp_pre("cat zebra", stats)
    assert f["q_words"] == 2 and f["q_terms"] == 2 and f["oov_frac"] == pytest.approx(0.5)
    df_cat = stats.df[stats.vocab["cat"]]
    assert df_cat == 3 and stats.cf[stats.vocab["cat"]] == 3  # the stemmer folds "cats" into "cat"
    assert stats.cf[stats.vocab["dog"]] == 2 and stats.df[stats.vocab["dog"]] == 2
    assert f["idf_max"] == pytest.approx(bm25_idf(df_cat, 4)) == pytest.approx(f["idf_min"])
    assert f["scq_sum"] == pytest.approx((1 + math.log(3)) * math.log(1 + 4 / 3))
    assert qpp_pre("zebra", stats)["idf_mean"] == 0.0


def test_qpp_post_overlap_and_spread():
    bm25 = {f"d{i}": 20.0 - i for i in range(20)}
    contriever = {f"d{i}": 1.0 - i / 100 for i in range(5, 25)}
    f = qpp_post(bm25, contriever)
    assert f["overlap10"] == pytest.approx(0.5) and f["overlap100"] == pytest.approx(15 / 100)
    assert f["bm25_top1"] == 20.0 and f["bm25_spread"] == pytest.approx(9.0)
    assert qpp_post({}, {})["bm25_nqc"] == 0.0


def test_familiarity_expected_rating_from_logprobs_or_text():
    rec = {"text": "2", "top_logprobs": {"2": math.log(0.5), "3": math.log(0.25), " 1": math.log(0.25), "I": -1.0}}
    f = familiarity_score(rec)
    assert f["fam_expected"] == pytest.approx(2.0) and f["fam_p_high"] == pytest.approx(0.75) and f["fam_stated"] == 2
    assert familiarity_score({"text": "3", "top_logprobs": None})["fam_expected"] == 3.0
    assert math.isnan(familiarity_score(None)["fam_expected"])


def test_hyde_features():
    q = np.array([1.0, 0.0])
    same = np.array([[1.0, 1.0], [2.0, 2.0]])
    f = hyde_features(q, same, ["a", "b"] + list("cdefghij"), ["a"] + list("klmnopqrs"), ["x y", "x y z w"])
    assert f["hyde_disp"] == pytest.approx(0.0, abs=1e-9) and f["hyde_q_sim"] == pytest.approx(math.sqrt(0.5))
    assert f["hyde_overlap10"] == pytest.approx(0.1) and f["hyde_words"] == 3
    assert hyde_features(q, np.array([[1.0, 0.0], [0.0, 1.0]]), [], [])["hyde_disp"] == pytest.approx(1.0)


def test_judge_features():
    f = judge_features([0.1, 0.3, 0.05, 0.9, 0.0, 0.0], threshold=0.2)
    assert f["judge_rel_rate"] == pytest.approx(2 / 6) and f["judge_first_rel"] == 2
    assert f["judge_rel_top5"] == pytest.approx(2 / 5)
    assert judge_features([0.0, 0.1], 0.2)["judge_first_rel"] == 3


def _fake(calls, content, positions=None, top=None):
    def create(**req):
        calls.append(req)
        lp = None
        if positions is not None:
            lp = SimpleNamespace(content=positions)
        elif top is not None:
            lp = SimpleNamespace(content=[SimpleNamespace(token=content, top_logprobs=[
                SimpleNamespace(token=t, logprob=v) for t, v in top.items()])])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), logprobs=lp)],
                               usage=SimpleNamespace(prompt_tokens=40, completion_tokens=1))
    return create


def test_cache_only_replays_the_batch_judge_and_the_probe_without_requests(tmp_path, monkeypatch):
    def pos(tok, p1):
        tops = [SimpleNamespace(token="1", logprob=math.log(p1)), SimpleNamespace(token="0", logprob=math.log(1 - p1))]
        return SimpleNamespace(token=tok, top_logprobs=tops)

    live = LLMClient("m", "http://x/v1", cache_dir=tmp_path, supports_logprobs=True)
    calls = []
    monkeypatch.setattr(live.client.chat.completions, "create",
                        _fake(calls, "1 0", positions=[pos("1", 0.9), pos(" ", 0.5), pos("0", 0.2)]))
    first = APIBatchJudge(live, "scifact")("q", ["a", "b"])

    replay = cache_only(LLMClient("m", "http://x/v1", cache_dir=tmp_path, supports_logprobs=True))
    monkeypatch.setattr(replay.client.chat.completions, "create", lambda **r: pytest.fail("API called"))
    judge = APIBatchJudge(replay, "scifact")
    assert judge("q", ["a", "b"]) == first and judge.usage.calls == 1 and judge.usage.cached_calls == 1
    with pytest.raises(CacheMiss):
        judge("another query", ["a", "b"])

    monkeypatch.setattr(live.client.chat.completions, "create",
                        _fake(calls, "2", top={"2": math.log(0.6), "3": math.log(0.4)}))
    probed = familiarity(live, {"q1": "what is a roth ira"})
    cached = familiarity_from_cache(replay, {"q1": "what is a roth ira", "q2": "never probed"})
    assert cached["q1"]["fam_expected"] == pytest.approx(probed["q1"]["fam_expected"]) == pytest.approx(2.4)
    assert cached["q1"]["probe_tokens"] == 41 and math.isnan(cached["q2"]["fam_expected"])
    assert calls[-1]["max_tokens"] == 1 and calls[-1]["temperature"] == 0.0


# --- classifiers ------------------------------------------------------------------------------

def _toy(n=240, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    x = y + rng.normal(0, 0.6, n)
    words = np.where(y == 1, "genome protein cell", "market stock bond")
    df = pd.DataFrame({"dataset": np.repeat(["a", "b", "c", "d"], n // 4), "x": x, "noise": rng.normal(size=n),
                       "query": [f"{w} query {i}" for i, w in enumerate(words)]})
    return df, y


@pytest.mark.parametrize("kind", ["nb", "logreg", "gbt"])
def test_classifiers_learn_numeric_and_text_signals(kind):
    from sklearn.metrics import roc_auc_score

    df, y = _toy()
    p_num = RouterClassifier(kind, ["x", "noise"]).fit(df, y).predict_proba(df)
    p_txt = RouterClassifier(kind, [], text=True).fit(df, y).predict_proba(df)
    assert roc_auc_score(y, p_num) > 0.8 and roc_auc_score(y, p_txt) > 0.95
    both = RouterClassifier(kind, ["x"], text=True).fit(df, y).predict_proba(df)
    assert both.shape == (len(df),) and np.all((both >= 0) & (both <= 1))


def test_mixed_naive_bayes_adds_the_two_log_likelihood_ratios():
    df, y = _toy()
    num = RouterClassifier("nb", ["x"]).fit(df, y).predict_proba(df)
    txt = RouterClassifier("nb", [], text=True).fit(df, y).predict_proba(df)
    both = RouterClassifier("nb", ["x"], text=True).fit(df, y).predict_proba(df)
    logit = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    np.testing.assert_allclose(logit(both), logit(num) + logit(txt), rtol=1e-6, atol=1e-6)


def test_lodo_never_trains_on_the_held_out_dataset_and_nan_is_imputed():
    df, y = _toy()
    df.loc[0, "x"] = np.nan
    seen = []

    class Spy(RouterClassifier):
        def fit(self, d, yy, w=None):
            seen.append(set(d["dataset"]))
            return super().fit(d, yy, w)

    p = lodo_predict(df, y, lambda: Spy("logreg", ["x"]))
    assert not np.isnan(p).any() and len(seen) == 4
    assert all(len(s) == 3 for s in seen) and set.union(*seen) == {"a", "b", "c", "d"}
    assert not np.isnan(within_dataset_predict(df, y, lambda: RouterClassifier("nb", ["x"]))).any()


def test_standardize_per_dataset():
    df = pd.DataFrame({"dataset": ["a", "a", "b", "b"], "f": [1, 3, 100, 300], "g": [5.0, 5.0, 1.0, 2.0]})
    z = standardize_per_dataset(df, ["f", "g"])
    assert z["f"].tolist() == pytest.approx([-1, 1, -1, 1]) and z["g"].tolist()[:2] == [0.0, 0.0]


def test_balanced_cost_sensitive_weights():
    y = np.array([1, 0, 0, 0])
    assert balanced_weights(y).tolist() == pytest.approx([2, 2 / 3, 2 / 3, 2 / 3])  # equal mass per class
    w = balanced_weights(y, np.array([0.3, 0.0, 0.1, 0.3]))
    assert w[1] == 0 and w[0] == pytest.approx(w[2] + w[3]) and w.mean() == pytest.approx(1.0)
    # zero-weight queries (ties) do not move the model: same fit as dropping them
    df, yy = _toy()
    stake = np.where(np.arange(len(yy)) % 3 == 0, 0.0, 1.0)
    p_w = RouterClassifier("logreg", ["x"]).fit(df, yy, stake).predict_proba(df)
    keep = stake > 0
    p_d = RouterClassifier("logreg", ["x"]).fit(df[keep].copy(), yy[keep]).predict_proba(df)
    assert np.corrcoef(p_w, p_d)[0, 1] > 0.999


def test_stratified_pooling_and_permutation_test():
    groups = np.array(["a"] * 4 + ["b"] * 2)
    pr = stratify(np.array([0.9, 0.1, 0.5, 0.3, 100.0, -5.0]), groups)
    assert pr.tolist() == pytest.approx([1.0, 0.25, 0.75, 0.5, 1.0, 0.5])  # ranks within each dataset
    rng = np.random.default_rng(1)
    scores = rng.random((80, 3))
    g = np.repeat(["a", "b"], 40)
    rand = random_curve(scores, GROUNDED, draws=500, groups=g)
    assert rand["ndcg"][-1] == pytest.approx(scores[:, 2].mean()) and len(rand["areas"]) == 500
    orc = oracle_curve(scores, (GROUNDED,), groups=g)
    assert p_vs_random(orc, rand) == pytest.approx(1 / 501)
    worst = budget_curve(scores, -(scores[:, 2] - scores[:, 0]), GROUNDED)
    assert p_vs_random(worst, rand) == pytest.approx(1.0)
