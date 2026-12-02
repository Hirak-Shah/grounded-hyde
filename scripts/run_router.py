"""L5: an LLM-aware, cost-aware router that decides per query whether the LLM is worth calling.

Routes: 0 = hybrid BM25 + Contriever (no LLM), 1 = HyDE, 2 = Grounded HyDE (HyDE + one batched
judging request). Per-query labels come from the existing run files' nDCG@10 (cheapest route within
--eps of the best). The router is a cascade:

  stage A (before any generation): P(Grounded HyDE beats the hybrid ranking by > eps), from free
          query-performance predictors, the query's TF-IDF and a one-token LLM familiarity probe;
          the queries ranked highest are sent to the LLM, the rest keep the hybrid ranking.
  stage B (after HyDE generation): P(judging adds > eps over HyDE alone), from the same features plus
          the dispersion of the hypothetical-document embeddings; below 0.5 the judging request is skipped.

Classifiers: Naive Bayes, logistic regression, gradient boosting; validated leave-one-dataset-out.
Reported (v2 §6.5): nDCG@10 vs % of queries sent to the LLM (and vs LLM tokens), against a random router
at equal budget, never/always-expand and the oracle router; accuracy/F1; a feature-set ablation.

    python scripts/run_router.py --probe     # familiarity probe for every query (API; cached, 1 request each)
    python scripts/run_router.py             # features from the caches (no API calls) + evaluation
    python scripts/run_router.py --refresh   # rebuild the feature table

Outputs: results/router.{md,json,png}, results/router.queries.csv (features, per-route nDCG@10 and
tokens per query), results/router.curves.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from grounded_hyde.config import load_config, repo_path
from grounded_hyde.data import load_dataset
from grounded_hyde.evaluate import markdown_table, paired_test, per_query, read_trec_run
from grounded_hyde.selective.classifier import (CLASSIFIERS, RouterClassifier, lodo_predict,
                                                 standardize_per_dataset, within_dataset_predict)
from grounded_hyde.selective.features import AVAILABILITY, FEATURE_GROUPS, build_features, familiarity, run_names
from grounded_hyde.selective.routing import (GROUNDED, HYBRID, HYDE, area, at_budget, binary_targets,
                                             budget_curve, headroom_captured, oracle_curve, p_vs_random, random_curve,
                                             route_by_threshold, route_labels, stratify)

DATASETS = ["scifact", "trec-covid", "nfcorpus", "fiqa"]
PRE_LLM = ["qpp_pre", "qpp_post", "tfidf"]
STAGE_A = PRE_LLM + ["familiarity"]          # the main stage-A feature set
STAGE_B = STAGE_A + ["hyde"]                 # stage B sees the hypothetical documents too
MAIN_CLF = "logreg"
BUDGETS = (0.25, 0.5, 0.75)

# Feature-set ablation for the stage-A decision: (name, groups).
ABLATION = [
    ("QPP, pre-retrieval", ["qpp_pre"]),
    ("QPP, post-retrieval", ["qpp_post"]),
    ("query TF-IDF", ["tfidf"]),
    ("familiarity probe", ["familiarity"]),
    ("HyDE dispersion", ["hyde"]),
    ("judge relevant rate", ["judge"]),
    ("pre-LLM (QPP + TF-IDF)", PRE_LLM),
    ("**stage A** (pre-LLM + familiarity)", STAGE_A),
    ("stage A − QPP pre", [g for g in STAGE_A if g != "qpp_pre"]),
    ("stage A − QPP post", [g for g in STAGE_A if g != "qpp_post"]),
    ("stage A − TF-IDF", [g for g in STAGE_A if g != "tfidf"]),
    ("stage A + HyDE", STAGE_B),
    ("stage A + HyDE + judge (all)", STAGE_B + ["judge"]),
]


def num_cols(groups: list[str]) -> list[str]:
    return [c for g in groups for c in FEATURE_GROUPS[g]]


def available(groups: list[str]) -> str:
    latest = max(groups, key=list(AVAILABILITY).index)
    return AVAILABILITY[latest]


# --- data ---------------------------------------------------------------------------------

def run_probe(cfg: dict, datasets: list[str]) -> None:
    from grounded_hyde.llm import make_client

    client = make_client(cfg)
    for name in datasets:
        ds = load_dataset(name, "test")
        t0 = time.time()
        scores = familiarity(client, {q: ds.queries[q] for q in ds.query_ids})
        mean = np.nanmean([s["fam_expected"] for s in scores.values()])
        print(f"{name}: probed {len(scores)} queries in {time.time() - t0:.0f}s, mean expected rating {mean:.2f}")
    print(json.dumps(client.report(), indent=2))


def load_table(cfg: dict, datasets: list[str], refresh: bool) -> pd.DataFrame:
    path = repo_path(cfg["paths"]["results"], "router.queries.csv")
    if path.exists() and not refresh:
        df = pd.read_csv(path, dtype={"qid": str})
        if set(datasets) <= set(df["dataset"]):
            return df[df["dataset"].isin(datasets)].reset_index(drop=True)
    names = run_names(cfg)
    parts = []
    for name in datasets:
        df = build_features(name, cfg)
        ds = load_dataset(name, "test")
        runs_dir = repo_path(cfg["paths"]["runs"], name)
        for route in ("hybrid", "hyde", "grounded"):
            pq = per_query(read_trec_run(runs_dir / f"{names[route]}.test.run"), ds.qrels, ["nDCG@10"])["nDCG@10"]
            df[f"ndcg_{route}"] = df["qid"].map(pq)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    print(f"saved {path} ({len(df)} queries)")
    return df


def score_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[["ndcg_hybrid", "ndcg_hyde", "ndcg_grounded"]].to_numpy(dtype=float)


def token_matrix(df: pd.DataFrame) -> np.ndarray:
    """LLM tokens per query for each route (a missing record gets its dataset's mean)."""
    t = df[["hyde_tokens", "judge_tokens"]].copy()
    t = t.fillna(t.groupby(df["dataset"]).transform("mean"))
    return np.stack([np.zeros(len(df)), t["hyde_tokens"], t["hyde_tokens"] + t["judge_tokens"]], axis=1)


def request_matrix(df: pd.DataFrame) -> np.ndarray:
    h = df["hyde_requests"].fillna(1).to_numpy(float)
    j = df["judge_requests"].fillna(1).to_numpy(float)
    return np.stack([np.zeros(len(df)), h, h + j], axis=1)


# --- predictions ----------------------------------------------------------------------------

class Predictor:
    """Out-of-fold P(class 1) per query, memoized per (target, groups, classifier, protocol, options).

    standardize: z-score numeric features within each dataset (label-free); weighted: cost-sensitive
    training with each query weighted by the nDCG@10 at stake in its decision.
    """

    def __init__(self, df: pd.DataFrame, targets: dict[str, np.ndarray], stakes: dict[str, np.ndarray]):
        self.df, self.targets, self.stakes, self.memo = df, targets, stakes, {}
        cols = [c for cs in FEATURE_GROUPS.values() for c in cs]
        self.std_df = standardize_per_dataset(df, cols)

    def __call__(self, target: str, groups: list[str], kind: str = MAIN_CLF, protocol: str = "lodo",
                 standardize: bool = True, weighted: bool = False) -> np.ndarray:
        key = (target, tuple(groups), kind, protocol, standardize, weighted)
        if key not in self.memo:
            cols, text = num_cols(groups), "tfidf" in groups
            make = lambda: RouterClassifier(kind, cols, text=text)  # noqa: E731
            df = self.std_df if standardize else self.df
            run = lodo_predict if protocol == "lodo" else within_dataset_predict
            self.memo[key] = run(df, self.targets[target], make,
                                 weights=self.stakes[target] if weighted else None)
        return self.memo[key]


def stakes(S: np.ndarray) -> dict[str, np.ndarray]:
    """nDCG@10 at stake in each decision: stage A chooses hybrid vs Grounded HyDE, stage B HyDE vs Grounded HyDE."""
    return {"llm": np.abs(S[:, GROUNDED] - S[:, HYBRID]), "judge": np.abs(S[:, GROUNDED] - S[:, HYDE])}


# --- evaluation -----------------------------------------------------------------------------

def safe_auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def subsets(df: pd.DataFrame, datasets: list[str]) -> list[tuple[str, np.ndarray]]:
    return [("all four (pooled)", np.ones(len(df), bool))] + [(d, (df["dataset"] == d).to_numpy()) for d in datasets]


def curves_for(S, T, probe, p_llm, p_judge, groups) -> dict[str, dict]:
    """Every curve the plot needs on one query subset (priorities ranked within each dataset)."""
    route_b = np.where(p_judge >= 0.5, GROUNDED, HYDE)
    prio = stratify(p_llm, groups)
    return {
        "router": budget_curve(S, prio, GROUNDED, T, probe),
        "cascade": budget_curve(S, prio, route_b, T, probe),
        "random": (r := random_curve(S, GROUNDED, groups=groups)) | {"tokens": r["frac"] * T[:, GROUNDED].mean()},
        "oracle": oracle_curve(S, (GROUNDED,), T, groups),   # the bound for routing to Grounded HyDE
    }


def macro(df: pd.DataFrame, datasets: list[str], y: np.ndarray, p: np.ndarray, S: np.ndarray, refs: dict) -> tuple:
    """Mean over datasets of the per-dataset AUC and headroom captured (stage A, routing to Grounded HyDE)."""
    aucs, caps = [], []
    for d in datasets:
        m = (df["dataset"] == d).to_numpy()
        aucs.append(safe_auc(y[m], p[m]))
        caps.append(headroom_captured(budget_curve(S[m], p[m], GROUNDED), *refs[d]))
    return float(np.nanmean(aucs)), float(np.nanmean(caps))


def grid_rows(dataset: str, router: str, curve: dict, step: float = 0.01) -> list[dict]:
    """The curve at every whole percent of queries sent to the LLM (for router.curves.csv)."""
    rows = []
    for frac in np.round(np.arange(0, 1 + step / 2, step), 4):
        rows.append({"dataset": dataset, "router": router, "llm_pct": round(100 * frac),
                     "ndcg10": round(100 * at_budget(curve, frac), 3),
                     "tokens_per_q": round(at_budget(curve, frac, "tokens"), 1) if "tokens" in curve else ""})
    return rows


def operating_point(S, T, R, probe, routes) -> dict:
    n = len(S)
    rows = np.arange(n)
    return {"llm %": 100 * float(np.mean(routes != HYBRID)), "judged %": 100 * float(np.mean(routes == GROUNDED)),
            "nDCG@10": 100 * float(S[rows, routes].mean()),
            "requests/q": float(R[rows, routes].mean() + (1 if np.any(probe) else 0)),
            "tokens/q": float(T[rows, routes].mean() + np.mean(probe))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--eps", type=float, default=0.01, help="a costlier route must win by more than this nDCG@10")
    ap.add_argument("--probe", action="store_true", help="run the familiarity probe through the API, then exit")
    ap.add_argument("--refresh", action="store_true", help="rebuild results/router.queries.csv from the caches")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # the report has γ, ε, →; don't crash on a cp1252 console
        sys.stdout.reconfigure(errors="replace")
    cfg = load_config(args.config)
    if args.probe:
        run_probe(cfg, args.datasets)
        return

    t0 = time.time()
    df = load_table(cfg, args.datasets, args.refresh)
    S, T, R = score_matrix(df), token_matrix(df), request_matrix(df)
    probe = df["probe_tokens"].fillna(df["probe_tokens"].mean()).to_numpy(float)
    y3 = route_labels(S, args.eps)
    targets = binary_targets(S, args.eps)
    pred = Predictor(df, targets, stakes(S))
    sets = subsets(df, args.datasets)
    summary = {"eps": args.eps, "queries": len(df), "datasets": args.datasets}

    # 1. Labels
    label_rows = []
    for name, m in sets:
        c = np.bincount(y3[m], minlength=3)
        label_rows.append({"dataset": name, "queries": int(m.sum()), "hybrid": int(c[0]), "HyDE": int(c[1]),
                           "Grounded": int(c[2]), "LLM worth it (stage A target)": f"{100 * targets['llm'][m].mean():.0f}%",
                           "judging worth it (stage B target)": f"{100 * targets['judge'][m].mean():.0f}%"})

    # 2. Main comparison: each classifier as stage A (→ Grounded HyDE) and as the full cascade.
    p_a = {k: pred("llm", STAGE_A, k) for k in CLASSIFIERS}
    p_b = {k: pred("judge", STAGE_B, k) for k in CLASSIFIERS}
    p_free = pred("llm", PRE_LLM, MAIN_CLF)
    main_rows, budget_rows, curve_rows, op_rows, plot_curves = [], [], [], [], {}
    for name, m in sets:
        Sm, Tm, Rm, pm, g = S[m], T[m], R[m], probe[m], df["dataset"].to_numpy()[m]
        n = int(m.sum())
        rand = random_curve(Sm, GROUNDED, groups=g)
        orc_g, orc = oracle_curve(Sm, (GROUNDED,), Tm, g), oracle_curve(Sm, (HYDE, GROUNDED), Tm, g)
        best3 = route_labels(Sm, args.eps)
        fixed = {
            "never (hybrid only)": np.full(n, HYBRID),
            "always HyDE": np.full(n, HYDE),
            "always Grounded HyDE": np.full(n, GROUNDED),
            "oracle (best route per query)": best3,
        }
        for label, routes in fixed.items():
            op = operating_point(Sm, Tm, Rm, np.zeros(n), routes)
            op_rows.append({"dataset": name, "router": label, **op})
        variants = {f"stage A → Grounded ({k})": (p_a[k][m], np.full(n, GROUNDED), pm) for k in CLASSIFIERS}
        variants |= {f"cascade A+B ({k})": (p_a[k][m], np.where(p_b[k][m] >= 0.5, GROUNDED, HYDE), pm)
                     for k in CLASSIFIERS}
        variants["stage A without the probe → Grounded (logreg)"] = (p_free[m], np.full(n, GROUNDED), np.zeros(n))
        for label, (prio, llm_route, base) in variants.items():
            cur = budget_curve(Sm, stratify(prio, g), llm_route, Tm, base)
            ref = orc if label.startswith("cascade") else orc_g
            main_rows.append({"dataset": name, "router": label, "area": 100 * area(cur),
                              "random area": 100 * area(rand), "oracle area": 100 * area(ref),
                              "headroom captured": headroom_captured(cur, rand, ref), "p vs random": p_vs_random(cur, rand),
                              **{f"@{int(100 * b)}%": 100 * at_budget(cur, b) for b in BUDGETS}})
            curve_rows += grid_rows(name, label, cur)
            if label.startswith("cascade") or label.startswith("stage A →"):
                kind = label.split("(")[-1].rstrip(")")
                routes = route_by_threshold(prio, p_b[kind][m] if label.startswith("cascade") else None)
                op_rows.append({"dataset": name, "router": f"{label}, P ≥ 0.5", **operating_point(Sm, Tm, Rm, base, routes)})
        for label, cur in (("random (→ Grounded)", rand), ("oracle (→ Grounded)", orc_g), ("oracle (→ HyDE or Grounded)", orc)):
            curve_rows += grid_rows(name, label, cur)
        budget_rows.append({"dataset": name, "random": " / ".join(f"{100 * at_budget(rand, b):.1f}" for b in BUDGETS),
                            "random 5–95%": " / ".join(f"{100 * rand['lo'][int(b * n)]:.1f}–{100 * rand['hi'][int(b * n)]:.1f}"
                                                        for b in BUDGETS),
                            "oracle (→ Grounded)": " / ".join(f"{100 * at_budget(orc_g, b):.1f}" for b in BUDGETS)})
        plot_curves[name] = curves_for(Sm, Tm, pm, p_a[MAIN_CLF][m], p_b[MAIN_CLF][m], g)

    # 3. Accuracy / F1 of each decision (P >= 0.5), leave-one-dataset-out.
    acc_rows = []
    for k in CLASSIFIERS:
        for name, m in sets:
            ya, yb = targets["llm"][m], targets["judge"][m]
            routes = route_by_threshold(p_a[k][m], p_b[k][m])
            acc_rows.append({
                "classifier": k, "dataset": name,
                "A: AUC": safe_auc(ya, p_a[k][m]), "A: acc": accuracy_score(ya, p_a[k][m] >= 0.5),
                "A: F1": f1_score(ya, p_a[k][m] >= 0.5, zero_division=0),
                "A: majority acc": max(ya.mean(), 1 - ya.mean()),
                "B: AUC": safe_auc(yb, p_b[k][m]), "B: acc": accuracy_score(yb, p_b[k][m] >= 0.5),
                "B: F1": f1_score(yb, p_b[k][m] >= 0.5, zero_division=0),
                "3-route acc": accuracy_score(y3[m], routes), "3-route macro-F1": f1_score(y3[m], routes, average="macro"),
            })

    # 4. Feature-set ablation (stage A target): mean over the datasets of the per-dataset AUC and headroom
    #    captured, leave-one-dataset-out for every classifier, and in-domain 5-fold CV for logreg.
    refs = {}
    for d in args.datasets:
        m = (df["dataset"] == d).to_numpy()
        refs[d] = (random_curve(S[m], GROUNDED, draws=1), oracle_curve(S[m], (GROUNDED,)))
    abl_rows = []
    variants_abl = [(label, groups, {}) for label, groups in ABLATION] + [
        ("stage A, no per-dataset standardization", STAGE_A, {"standardize": False}),
        ("stage A, cost-sensitive (weight = nDCG@10 at stake)", STAGE_A, {"weighted": True}),
    ]
    for label, groups, opts in variants_abl:
        row = {"features": label, "available": available(groups)}
        for k in CLASSIFIERS:
            row[f"{k}: AUC"], row[f"{k}: captured"] = macro(df, args.datasets, targets["llm"],
                                                            pred("llm", groups, k, "lodo", **opts), S, refs)
        row["logreg F1 (pooled)"] = f1_score(targets["llm"], pred("llm", groups, MAIN_CLF, "lodo", **opts) >= 0.5)
        row["in-domain logreg: AUC"], row["in-domain logreg: captured"] = macro(
            df, args.datasets, targets["llm"], pred("llm", groups, MAIN_CLF, "cv", **opts), S, refs)
        abl_rows.append(row)

    # 5. Sensitivity to eps (labels change; the curves always use the true nDCG@10).
    eps_rows = []
    for eps in (0.0, 0.01, 0.02, 0.05):
        tg = binary_targets(S, eps)
        pr = Predictor(df, tg, stakes(S)) if eps != args.eps else pred
        p = pr("llm", STAGE_A, MAIN_CLF)
        cur = budget_curve(S, stratify(p, df["dataset"].to_numpy()), GROUNDED)
        auc, cap = macro(df, args.datasets, tg["llm"], p, S, refs)
        eps_rows.append({"eps": eps, "positives": f"{100 * tg['llm'].mean():.0f}%", "AUC (mean over datasets)": auc,
                         "captured (mean over datasets)": cap,
                         **{f"pooled @{int(100 * b)}%": 100 * at_budget(cur, b) for b in BUDGETS}})

    # 6. Which single features track the gain, and is the sign the same on every dataset?
    gain = S[:, GROUNDED] - S[:, HYBRID]
    corr_rows = []
    for group, cols in FEATURE_GROUPS.items():
        for col in cols:
            row = {"feature": col, "group": group}
            rhos = []
            for d in args.datasets:
                m = (df["dataset"] == d).to_numpy()
                rho = spearmanr(df.loc[m, col], gain[m], nan_policy="omit").statistic
                row[PRETTY.get(d, d)] = rho
                rhos.append(rho)
            row["same sign everywhere"] = "yes" if (np.all(np.array(rhos) > 0) or np.all(np.array(rhos) < 0)) else ""
            corr_rows.append(row)

    # 7. Significance of the default operating point (pooled), paired over queries.
    rows_idx = np.arange(len(S))
    routes_main = route_by_threshold(p_a[MAIN_CLF], p_b[MAIN_CLF])
    routed = {f"{i}": v for i, v in enumerate(S[rows_idx, routes_main])}
    sig_rows = []
    for label, col in (("hybrid", HYBRID), ("always Grounded HyDE", GROUNDED)):
        t = paired_test(routed, {f"{i}": v for i, v in enumerate(S[:, col])})
        sig_rows.append({"cascade (logreg, P ≥ 0.5) vs": label, "n": t["n"], "router": 100 * t["mean_a"],
                         "baseline": 100 * t["mean_b"], "Δ": 100 * t["delta"], "t_p": f"{t['t_p']:.3g}",
                         "wilcoxon_p": f"{t['wilcoxon_p']:.3g}"})

    # --- write ---------------------------------------------------------------------------
    res = repo_path(cfg["paths"]["results"])
    pd.DataFrame(curve_rows).to_csv(res / "router.curves.csv", index=False)
    plot(plot_curves, op_rows, res / "router.png")
    summary |= {"main": main_rows, "operating_points": op_rows, "accuracy": acc_rows, "ablation": abl_rows,
                "eps_sensitivity": eps_rows, "significance": sig_rows, "labels": label_rows,
                "feature_gain_spearman": corr_rows}
    (res / "router.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    main_cols = ["dataset", "router", "area", "random area", "oracle area", "headroom captured", "p vs random"] + \
                [f"@{int(100 * b)}%" for b in BUDGETS]
    acc_cols = list(acc_rows[0])
    abl_cols = list(abl_rows[0])
    text = "\n\n".join([
        "# L5 router: when is the LLM worth calling? (nDCG@10 × 100, test sets)",
        f"Leave-one-dataset-out over {len(df):,} queries ({', '.join(args.datasets)}). Routes: hybrid (no LLM), "
        "HyDE (1 generation request), Grounded HyDE (generation + 1 batched judging request; γ = 0.15 orthogonal + HyDE). "
        f"Labels: the cheapest route whose nDCG@10 is within ε = {args.eps} of the best. Stage A ranks queries by "
        "P(Grounded HyDE beats hybrid by > ε) and sends the top share to the LLM; the cascade's stage B then skips the "
        "judging request when P(judging adds > ε over HyDE) < 0.5. The familiarity probe costs one short request "
        f"for every query (mean {np.mean(probe):.0f} tokens).",
        "## Labels", markdown_table(label_rows, list(label_rows[0])),
        "## Budget curves: area under nDCG@10 vs % of queries sent to the LLM, and nDCG@10 at 25 / 50 / 75%\n\n"
        "\"headroom captured\" = (area − random) / (oracle − random): 0 is a random router at equal budget, 1 the oracle "
        "(the oracle routes to Grounded HyDE for stage-A rows, to the better of HyDE and Grounded HyDE for cascades). "
        "p vs random: share of 2,000 random orderings with at least the router's area (one-sided permutation test). "
        "Pooled rows rank queries within their own dataset, so every dataset sends the same share of its queries "
        "to the LLM at every budget (scores from different leave-one-dataset-out models are never compared).",
        markdown_table(main_rows, main_cols, 3),
        "Random router (expected, and 5–95% band over 2,000 random orderings) and oracle at 25 / 50 / 75%:",
        markdown_table(budget_rows, list(budget_rows[0]), 1),
        "## Operating points (fixed routes, and the routers at P ≥ 0.5)\n\nrequests/q and tokens/q include the "
        "familiarity probe for routers that use it.",
        markdown_table(op_rows, list(op_rows[0]), 2),
        "## Accuracy / F1 (leave-one-dataset-out, threshold 0.5)\n\nA = stage A (LLM worth calling), "
        "B = stage B (judging worth it), 3-route = the cascade's final route vs the 3-way label.",
        markdown_table(acc_rows, acc_cols, 3),
        "## Feature-set ablation (stage A target; AUC and headroom captured are means over the datasets)\n\n"
        "\"available\" = the latest cost a router must pay before it can read these features: groups available only "
        "after generation or judging measure how much those signals know, not a cost saving. Leave-one-dataset-out "
        "for all three classifiers; in-domain = 5-fold CV within each dataset (training labels from the same collection).",
        markdown_table(abl_rows, abl_cols, 3),
        "## Sensitivity to ε (stage A, logreg)", markdown_table(eps_rows, list(eps_rows[0]), 3),
        "## Spearman correlation of each feature with the per-query gain (Grounded HyDE − hybrid nDCG@10)\n\n"
        "A feature whose sign flips between datasets cannot transfer leave-one-dataset-out.",
        markdown_table(corr_rows, list(corr_rows[0]), 2),
        "## Significance (pooled, paired t-test and Wilcoxon on per-query nDCG@10)",
        markdown_table(sig_rows, list(sig_rows[0]), 2),
    ])
    (res / "router.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nsaved results/router.{{md,json,png}}, router.curves.csv ({time.time() - t0:.0f}s)")


# --- plot -----------------------------------------------------------------------------------

# Reference palette (dataviz skill): categorical slots 1-3, validated all-pairs; neutrals for baselines.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#e9e9e9"
PRETTY = {"scifact": "SciFact", "trec-covid": "TREC-COVID", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}


def plot(curves: dict[str, dict], op_rows: list[dict], path) -> None:
    """Row 1: pooled nDCG@10 vs % of queries sent to the LLM, vs LLM tokens, and the router minus the random
    router (where the band shows chance); a legend panel. Row 2: one panel per dataset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    names = list(curves)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), constrained_layout=True)
    pooled = names[0]
    panels = [(axes[0, 0], pooled, "frac"), (axes[0, 1], pooled, "tokens")] +              [(ax, n, "frac") for ax, n in zip(axes[1], names[1:])]
    handles = {}
    for ax, name, xkey in panels:
        c = curves[name]
        scale = 100 if xkey == "frac" else 1
        _style(ax)
        r = c["random"]
        if xkey == "frac":
            handles["band"] = ax.fill_between(100 * r["frac"], 100 * r["lo"], 100 * r["hi"], color=BAND, linewidth=0)
        handles["random"], = ax.plot(scale * r[xkey], 100 * r["ndcg"], color=INK2, linewidth=1.5, linestyle=(0, (4, 3)))
        handles["oracle"], = ax.plot(scale * c["oracle"][xkey], 100 * c["oracle"]["ndcg"], color=AQUA, linewidth=2)
        handles["cascade"], = ax.plot(scale * c["cascade"][xkey], 100 * c["cascade"]["ndcg"], color=ORANGE, linewidth=2)
        handles["router"], = ax.plot(scale * c["router"][xkey], 100 * c["router"]["ndcg"], color=BLUE, linewidth=2)
        ops = {o["router"]: o for o in op_rows if o["dataset"] == name}
        for label, short, offset, ha in (("never (hybrid only)", "hybrid", (7, -3), "left"),
                                         ("always HyDE", "always HyDE", (-8, -3), "right"),
                                         ("always Grounded HyDE", "always Grounded", (-8, 6), "right")):
            o = ops[label]
            x = o["llm %"] if xkey == "frac" else o["tokens/q"]
            handles["points"], = ax.plot([x], [o["nDCG@10"]], marker="o", markersize=7, color=INK,
                                         markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=5)
            ax.annotate(short, (x, o["nDCG@10"]), textcoords="offset points", xytext=offset, ha=ha, va="center",
                        fontsize=8, color=INK2)
        title = "All four datasets (each sends the same share)" if name == pooled else PRETTY.get(name, name)
        ax.set_title(title if xkey == "frac" else "All four datasets: cost in LLM tokens", loc="left", fontsize=10,
                     color=INK)
        ax.set_xlabel("% of queries sent to the LLM" if xkey == "frac" else "LLM tokens per query (incl. the probe)")
        ax.set_ylabel("nDCG@10 × 100")
        ax.margins(x=0.08)

    # Router minus the random router at the same budget (pooled): the band is what chance alone gives.
    ax = axes[0, 2]
    _style(ax)
    c = curves[pooled]
    r, x = c["random"], 100 * c["random"]["frac"]
    ax.fill_between(x, 100 * (r["lo"] - r["ndcg"]), 100 * (r["hi"] - r["ndcg"]), color=BAND, linewidth=0)
    ax.axhline(0, color=INK2, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.plot(x, 100 * (c["cascade"]["ndcg"] - r["ndcg"]), color=ORANGE, linewidth=2)
    ax.plot(x, 100 * (c["router"]["ndcg"] - r["ndcg"]), color=BLUE, linewidth=2)
    ax.set_title("All four datasets: router minus random", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("% of queries sent to the LLM")
    ax.set_ylabel("Δ nDCG@10 × 100 vs random router")

    legend_ax = axes[0, 3]
    legend_ax.axis("off")
    legend_ax.legend([handles[k] for k in ("router", "cascade", "oracle", "random", "band", "points")],
                     ["stage A → Grounded HyDE (logreg)", "cascade A+B: stage B may skip judging (logreg)",
                      "oracle router (true per-query gains)", "random router at equal budget (→ Grounded)",
                      "random router, 5–95% of 2,000 orderings", "fixed routes: hybrid, always HyDE, always Grounded"],
                     loc="center left", frameon=False, fontsize=9, handlelength=2.5)
    fig.suptitle("L5 router, leave-one-dataset-out: nDCG@10 against LLM budget", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    main()
