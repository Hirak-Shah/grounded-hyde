"""BM25 and BM25+RM3 in pure Python (bm25s), so no Java/Pyserini is needed.

bm25s precomputes a sparse term x document matrix of BM25 contributions. Scoring
a weighted query is a weighted sum of that matrix's columns, which is all RM3
needs. Parameters follow Anserini/Pyserini: k1=0.9, b=0.4, and for RM3
fb_docs=10, fb_terms=10, original_query_weight=0.5.
"""

from __future__ import annotations

from collections import Counter

import bm25s
import numpy as np
import Stemmer

from . import Run


class BM25:
    def __init__(self, doc_ids: list[str], texts: list[str], k1: float = 0.9, b: float = 0.4,
                 stopwords: str = "en", stemmer: str = "english"):
        self.doc_ids = doc_ids
        self.texts = texts
        self.stopwords = stopwords
        self.stemmer = Stemmer.Stemmer(stemmer) if stemmer else None
        corpus_tokens = bm25s.tokenize(texts, stopwords=stopwords, stemmer=self.stemmer, show_progress=False)
        self.model = bm25s.BM25(k1=k1, b=b, method="lucene")
        self.model.index(corpus_tokens, show_progress=False)
        self.vocab: dict[str, int] = self.model.vocab_dict
        s = self.model.scores
        self._data, self._indices, self._indptr = s["data"], s["indices"], s["indptr"]

    def tokenize(self, text: str) -> list[str]:
        return bm25s.tokenize([text], stopwords=self.stopwords, stemmer=self.stemmer,
                              return_ids=False, show_progress=False)[0]

    def score(self, term_weights: dict[str, float]) -> np.ndarray:
        """BM25 score of every document for a weighted bag of (already tokenized) terms."""
        scores = np.zeros(len(self.doc_ids), dtype=np.float32)
        for term, w in term_weights.items():
            col = self.vocab.get(term)
            if col is None:
                continue
            start, end = self._indptr[col], self._indptr[col + 1]
            scores[self._indices[start:end]] += w * self._data[start:end]
        return scores

    def _top(self, scores: np.ndarray, k: int, exclude: str | None = None) -> list[tuple[str, float]]:
        k = min(k, int((scores > 0).sum()))
        if k == 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        idx = idx[np.argsort(-scores[idx])]
        return [(self.doc_ids[i], float(scores[i])) for i in idx if self.doc_ids[i] != exclude]

    def search(self, query: str, k: int = 1000, exclude: str | None = None) -> list[tuple[str, float]]:
        weights = Counter(self.tokenize(query))  # repeated terms add up, as in Lucene
        return self._top(self.score(weights), k + 1, exclude)[:k]

    def rm3_weights(self, query: str, fb_docs: int = 10, fb_terms: int = 10,
                    original_query_weight: float = 0.5) -> dict[str, float]:
        """Expanded query = interpolation of the L1-normalized query and the relevance model."""
        q = Counter(t for t in self.tokenize(query) if t in self.vocab)
        if not q:
            return {}
        q_total = sum(q.values())
        q_vec = {t: c / q_total for t, c in q.items()}

        feedback = self._top(self.score(q), fb_docs)
        rm: Counter = Counter()
        for doc_id, doc_score in feedback:
            tf = Counter(t for t in self.tokenize(self._text(doc_id)) if len(t) > 1 and t in self.vocab)
            length = sum(tf.values())
            for t, c in tf.items():
                rm[t] += doc_score * c / length
        top_terms = dict(rm.most_common(fb_terms))
        rm_total = sum(top_terms.values()) or 1.0

        w = original_query_weight
        terms = set(q_vec) | set(top_terms)
        return {t: w * q_vec.get(t, 0.0) + (1 - w) * top_terms.get(t, 0.0) / rm_total for t in terms}

    def search_rm3(self, query: str, k: int = 1000, exclude: str | None = None, **rm3) -> list[tuple[str, float]]:
        return self._top(self.score(self.rm3_weights(query, **rm3)), k + 1, exclude)[:k]

    def _text(self, doc_id: str) -> str:
        if not hasattr(self, "_row"):
            self._row = {d: i for i, d in enumerate(self.doc_ids)}
        return self.texts[self._row[doc_id]]

    def search_run(self, queries: dict[str, str], k: int = 1000, rm3: dict | None = None,
                   remove_self: bool = False) -> Run:
        run: Run = {}
        for qid, text in queries.items():
            exclude = qid if remove_self else None
            hits = self.search_rm3(text, k, exclude, **rm3) if rm3 is not None else self.search(text, k, exclude)
            run[qid] = dict(hits)
        return run
