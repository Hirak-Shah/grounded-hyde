"""Add-on L3: LLM-imagined near-miss negatives.

The LLM writes passages that are on the query's topic and use its words but do not answer it
(`prompts.near_miss_messages`). Their embeddings serve as the gamma (negative) term of Rocchio:

* without a judge: HyDE vector minus the near-miss centroid (`push_away`), so the only LLM cost is
  one extra generation request per query;
* with the judge: instead of, or together with, the judged non-relevant corpus documents
  (`FeedbackParams.neg_source` in `feedback/loop.py`).
"""

from __future__ import annotations

import numpy as np

from ..feedback.rocchio import rocchio
from ..llm import LLMClient
from ..prompts import near_miss_messages
from .hyde import clean_passage


class NearMissWriter:
    def __init__(self, llm: LLMClient | None, encoder, task: str, n: int = 4, temperature: float = 0.7,
                 max_tokens: int = 512, seed: int = 0):
        """n near-miss passages per query; with a native-n provider that is one request per query."""
        self.llm, self.encoder, self.task = llm, encoder, task
        self.n, self.temperature, self.max_tokens, self.seed = n, temperature, max_tokens, seed

    def generate_all(self, queries: dict[str, str]) -> dict[str, list[str]]:
        qids = list(queries)
        samples = self.llm.sample_many([near_miss_messages(self.task, queries[q]) for q in qids], self.n,
                                       temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed)
        return {q: [p for p in map(clean_passage, texts) if p] for q, texts in zip(qids, samples)}

    def vectors(self, docs: dict[str, list[str]]) -> dict[str, np.ndarray]:
        """Embeddings of each query's near-miss passages, shape (n, dim); queries without any are left out."""
        qids = [q for q in docs if docs[q]]
        flat = [d for q in qids for d in docs[q]]
        emb = self.encoder.encode(flat, show_progress=True)
        out, pos = {}, 0
        for q in qids:
            out[q] = emb[pos : pos + len(docs[q])]
            pos += len(docs[q])
        return out


def push_away(base: np.ndarray, near_miss: np.ndarray | None, gamma: float, neg_mode: str = "plain",
              normalize_components: bool = True) -> np.ndarray:
    """Judge-free L3: unit(base) - gamma * centroid(near-miss passages), as a unit vector.

    base is the HyDE vector, so gamma = 0 (or no passages) ranks exactly like HyDE. With "ortho", the
    near-miss centroid's component along the base vector is removed first.
    """
    return rocchio(base, None, near_miss, alpha=1.0, gamma=gamma, neg_mode=neg_mode,
                   normalize_components=normalize_components)
