"""Router classifiers (L5) and their validation protocols.

Three binary classifiers, each fed numeric router features and/or the query text (TF-IDF):

* ``nb`` — Naive Bayes, the course's text classifier: Gaussian NB on the numeric features and
  Multinomial NB on the query's TF-IDF vector, combined as one model. Naive Bayes assumes the
  features are independent given the class, so the two parts' log-likelihoods simply add up:
  log P(c | x) = log P(c) + log P(x_num | c) + log P(x_text | c) + const.
* ``logreg`` — logistic regression on the standardized numeric features and the TF-IDF vector.
* ``gbt`` — gradient-boosted trees (a stronger, non-linear reference).

All three use balanced classes (uniform NB priors, sample weights that give both classes the same
total weight), so P >= 0.5 means "more likely than the base rate" whatever the training mix of
datasets. Optional per-query weights make training cost-sensitive (e.g. |nDCG gain|: a wrong decision
on a query where the routes tie costs nothing). The TF-IDF vocabulary is fitted on the training fold
only. Missing values (a cache miss) get the training median.

Protocols: leave-one-dataset-out (train on three datasets, predict the fourth; v2 §6.5) and, as an
in-domain reference, stratified k-fold within each dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = ("nb", "logreg", "gbt")


def tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", lowercase=True)


class RouterClassifier:
    """Binary classifier over a DataFrame: numeric columns `num_cols`, plus the "query" column as
    TF-IDF when `text` is true. predict_proba returns P(class 1) as a 1-D array."""

    def __init__(self, kind: str, num_cols: list[str], text: bool = False, seed: int = 0):
        if kind not in CLASSIFIERS:
            raise ValueError(f"classifier must be one of {CLASSIFIERS}, not {kind!r}")
        if not num_cols and not text:
            raise ValueError("no features: give numeric columns, text, or both")
        self.kind, self.num_cols, self.text, self.seed = kind, list(num_cols), text, seed

    # -- feature matrices ------------------------------------------------------------------
    def _num(self, df: pd.DataFrame, fit: bool) -> np.ndarray | None:
        if not self.num_cols:
            return None
        x = df[self.num_cols].to_numpy(dtype=float)
        if fit:
            med = np.nanmedian(x, axis=0)
            self.median_ = np.where(np.isnan(med), 0.0, med)
        x = np.where(np.isnan(x), self.median_, x)
        if fit:
            self.scaler_ = StandardScaler().fit(x)
        return self.scaler_.transform(x)

    def _txt(self, df: pd.DataFrame, fit: bool):
        if not self.text:
            return None
        if fit:
            self.vectorizer_ = tfidf_vectorizer().fit(df["query"])
        return self.vectorizer_.transform(df["query"])

    # -- fit / predict ---------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RouterClassifier":
        y = np.asarray(y).astype(int)
        xn, xt = self._num(df, fit=True), self._txt(df, fit=True)
        self.constant_ = None
        w = balanced_weights(y, sample_weight)
        if len(np.unique(y[w > 0])) < 2:  # one class only: predict it
            self.constant_ = float(y[w > 0][0]) if (w > 0).any() else 0.5
            return self
        if self.kind == "nb":
            self.gnb_ = GaussianNB(priors=[0.5, 0.5]).fit(xn, y, sample_weight=w) if xn is not None else None
            self.mnb_ = (MultinomialNB(alpha=1.0, fit_prior=False).fit(xt, y, sample_weight=w)
                         if xt is not None else None)
        elif self.kind == "logreg":
            self.model_ = LogisticRegression(C=1.0, max_iter=5000)
            self.model_.fit(self._stack(xn, xt), y, sample_weight=w)
        else:
            self.model_ = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                     subsample=0.8, min_samples_leaf=10, random_state=self.seed)
            self.model_.fit(self._stack(xn, xt), y, sample_weight=w)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.constant_ is not None:
            return np.full(len(df), self.constant_)
        xn, xt = self._num(df, fit=False), self._txt(df, fit=False)
        if self.kind == "nb":
            joint = np.zeros((len(df), 2))
            parts = 0
            for model, x in ((self.gnb_, xn), (self.mnb_, xt)):
                if model is not None:
                    joint += model.predict_joint_log_proba(x)
                    parts += 1
            joint -= (parts - 1) * np.log(0.5)  # the (uniform) prior is counted once, not per part
            joint -= joint.max(axis=1, keepdims=True)
            p = np.exp(joint)
            return p[:, 1] / p.sum(axis=1)
        return self.model_.predict_proba(self._stack(xn, xt))[:, 1]

    @staticmethod
    def _stack(xn, xt):
        if xt is None:
            return xn
        if xn is None:
            return xt.tocsr()
        return sparse.hstack([sparse.csr_matrix(xn), xt]).tocsr()


def balanced_weights(y: np.ndarray, sample_weight: np.ndarray | None = None) -> np.ndarray:
    """Per-sample weights (default 1) rescaled so both classes carry the same total weight; mean weight 1."""
    y = np.asarray(y).astype(int)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float).copy()
    for c in (0, 1):
        mass = w[y == c].sum()
        if mass > 0:
            w[y == c] /= mass  # each class now sums to 1
    return w * len(y) / w.sum() if w.sum() > 0 else w


def standardize_per_dataset(df: pd.DataFrame, cols: list[str], by: str = "dataset") -> pd.DataFrame:
    """z-score each numeric column within each dataset (label-free).

    QPP values live on collection-dependent scales (IDF grows with corpus size, BM25 scores with
    document length), so across datasets they mean different things. Standardizing within a
    collection uses only that collection's unlabelled queries, as a deployed router could.
    """
    out = df.copy()
    out[cols] = out[cols].astype(float)  # integer columns (e.g. query length) would reject z-scores
    for _, idx in df.groupby(by).groups.items():
        block = df.loc[idx, cols].astype(float)
        std = block.std(ddof=0).replace(0, 1.0).fillna(1.0)
        out.loc[idx, cols] = (block - block.mean()) / std
    return out


def lodo_predict(df: pd.DataFrame, y: np.ndarray, make, by: str = "dataset",
                 weights: np.ndarray | None = None) -> np.ndarray:
    """Leave-one-dataset-out: for each dataset, fit `make()` on the others and predict it."""
    y = np.asarray(y)
    p = np.full(len(df), np.nan)
    for name in df[by].unique():
        test = (df[by] == name).to_numpy()
        model = make().fit(df[~test], y[~test], None if weights is None else weights[~test])
        p[test] = model.predict_proba(df[test])
    return p


def within_dataset_predict(df: pd.DataFrame, y: np.ndarray, make, folds: int = 5, seed: int = 0,
                           by: str = "dataset", weights: np.ndarray | None = None) -> np.ndarray:
    """In-domain reference: stratified k-fold inside each dataset (training labels from the same collection)."""
    y = np.asarray(y)
    p = np.full(len(df), np.nan)
    for name in df[by].unique():
        idx = np.flatnonzero((df[by] == name).to_numpy())
        yy = y[idx]
        k = min(folds, int(np.bincount(yy, minlength=2).min())) if len(np.unique(yy)) > 1 else 0
        if k < 2:  # too few of one class to stratify: predict the base rate
            p[idx] = yy.mean()
            continue
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, yy):
            model = make().fit(df.iloc[idx[tr]], yy[tr], None if weights is None else weights[idx[tr]])
            p[idx[te]] = model.predict_proba(df.iloc[idx[te]])
    return p
