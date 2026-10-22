"""HyDE (Gao et al., ACL 2023), reproduced on top of LLMClient.

The HyDE vector is the plain mean of the query embedding and the embeddings of N
sampled hypothetical documents (the paper's formula and the official code).
"""

from __future__ import annotations

import re

import numpy as np

from ..feedback.rocchio import average_update
from ..llm import LLMClient
from ..prompts import hyde_messages
from ..retrieval.dense import ContrieverEncoder

# "Passage:", "**Passage:**", "**Passage**:", "## Passage:" (a colon is required, so "Passages of..." is kept)
_LABEL = re.compile(r"^\s*(?:\*\*|#+\s*)?(?:passage|counter[- ]argument)\s*(?::\s*\*\*|\*\*\s*:|:)\s*", re.IGNORECASE)


_MARKDOWN = re.compile(r"\*\*|__|^#+\s*", re.MULTILINE)


def clean_passage(text: str) -> str:
    """Drop a leading "Passage:" label and markdown markers (bold, headings) that chat models add."""
    return _MARKDOWN.sub("", _LABEL.sub("", text, count=1)).strip()


class HyDE:
    def __init__(self, llm: LLMClient, encoder: ContrieverEncoder, task: str, n: int = 8,
                 temperature: float = 0.7, max_tokens: int = 512, seed: int = 0):
        self.llm, self.encoder, self.task = llm, encoder, task
        self.n, self.temperature, self.max_tokens, self.seed = n, temperature, max_tokens, seed

    def generate_all(self, queries: dict[str, str]) -> dict[str, list[str]]:
        """N hypothetical documents per query (one request per query when the API supports `n`)."""
        qids = list(queries)
        samples = self.llm.sample_many([hyde_messages(self.task, queries[q]) for q in qids], self.n,
                                       temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed)
        return {q: [clean_passage(t) for t in texts] for q, texts in zip(qids, samples)}

    def vectors(self, q_vecs: dict[str, np.ndarray], docs: dict[str, list[str]]
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return (HyDE vector per query, hypothetical-document embeddings per query)."""
        qids = list(docs)
        flat = [d for q in qids for d in docs[q]]
        emb = self.encoder.encode(flat, show_progress=True)
        hyde_vecs, doc_vecs, pos = {}, {}, 0
        for q in qids:
            doc_vecs[q] = emb[pos : pos + len(docs[q])]
            pos += len(docs[q])
            hyde_vecs[q] = average_update(q_vecs[q], doc_vecs[q])
        return hyde_vecs, doc_vecs
