"""Relevance judges for the feedback loop.

A judge is any callable ``judge(qid, doc_ids) -> list[float | None]`` that returns
P(relevant) per document, or None to leave a document out of the feedback.

* OracleJudge reads the human qrels (optionally with label noise). It gives the
  headroom of feedback methods before any LLM is used, and, with noise, how
  accurate an LLM judge has to be.
* TextJudge adapts a text scorer, such as the LLM judges in `grounded_hyde.llm`,
  to the same interface.
* MemoJudge remembers every judgment by (query, document), so a sweep over feedback
  settings asks the underlying judge about each pair only once.
"""

from __future__ import annotations

import random
from typing import Callable, Optional

from ..data import Dataset

Judge = Callable[[str, list[str]], list[Optional[float]]]


class OracleJudge:
    def __init__(self, qrels: dict[str, dict[str, int]], noise: float = 0.0, seed: int = 0,
                 unjudged: str = "nonrel"):
        """noise: probability of flipping each label; unjudged: 'nonrel' (label 0) or 'skip'."""
        if unjudged not in ("nonrel", "skip"):
            raise ValueError("unjudged must be 'nonrel' or 'skip'")
        self.qrels, self.noise, self.seed, self.unjudged = qrels, noise, seed, unjudged

    def __call__(self, qid: str, doc_ids: list[str]) -> list[Optional[float]]:
        out: list[Optional[float]] = []
        judged = self.qrels.get(qid, {})
        for d in doc_ids:
            if d not in judged and self.unjudged == "skip":
                out.append(None)
                continue
            label = 1.0 if judged.get(d, 0) >= 1 else 0.0
            # Deterministic per (seed, query, doc), so every configuration sees the same flips.
            if self.noise and random.Random(f"{self.seed}|{qid}|{d}").random() < self.noise:
                label = 1.0 - label
            out.append(label)
        return out


class TextJudge:
    def __init__(self, dataset: Dataset, scorer: Callable[[str, list[str]], list[float]]):
        """scorer(query_text, doc_texts) -> P(relevant) per document."""
        self.dataset, self.scorer = dataset, scorer

    def __call__(self, qid: str, doc_ids: list[str]) -> list[Optional[float]]:
        if not doc_ids:
            return []
        texts = [self.dataset.doc_text(d) for d in doc_ids]
        return list(self.scorer(self.dataset.queries[qid], texts))


class MemoJudge:
    def __init__(self, judge: Judge):
        """Wrap any judge; only (query, document) pairs not seen before reach it."""
        self.judge = judge
        self.memo: dict[tuple[str, str], Optional[float]] = {}

    def __call__(self, qid: str, doc_ids: list[str]) -> list[Optional[float]]:
        new = list(dict.fromkeys(d for d in doc_ids if (qid, d) not in self.memo))
        if new:
            for d, s in zip(new, self.judge(qid, new)):
                self.memo[(qid, d)] = s
        return [self.memo[(qid, d)] for d in doc_ids]

    def by_query(self) -> dict[str, dict[str, float]]:
        """{qid: {doc_id: P(relevant)}} for every pair judged so far (documents left out as None are skipped)."""
        out: dict[str, dict[str, float]] = {}
        for (qid, d), s in self.memo.items():
            if s is not None:
                out.setdefault(qid, {})[d] = s
        return out
