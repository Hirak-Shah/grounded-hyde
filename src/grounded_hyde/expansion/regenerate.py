"""Add-on L4: grounded regeneration (text-space grounding).

After judging, the LLM rewrites its hypothetical document using the judged-relevant documents as
evidence (`prompts.regenerate_messages`). The rewrites are embedded and averaged with the query
exactly as in HyDE, so the result is a new HyDE vector that can be searched on its own (grounding in
text space only) or used as the delta term and fallback of Grounded HyDE's Rocchio update (text and
embedding space). Queries with no judged-relevant document keep their original HyDE documents and
cost no request.
"""

from __future__ import annotations

from ..llm import LLMClient, truncate_words
from ..prompts import regenerate_messages
from .hyde import clean_passage


def select_evidence(ranking: list[str], judgments: dict[str, float], threshold: float, max_docs: int) -> list[str]:
    """Judged-relevant documents (P >= threshold) in first-stage rank order, at most max_docs."""
    return [d for d in ranking if judgments.get(d) is not None and judgments[d] >= threshold][:max_docs]


class GroundedRewriter:
    def __init__(self, llm: LLMClient | None, task: str, n: int = 8, temperature: float = 0.7,
                 max_tokens: int = 512, seed: int = 0, evidence_words: int | None = 150):
        """n rewrites per query (HyDE's N, so the vector is built the same way); one request with native n.
        evidence_words: each evidence passage is cut to this many words."""
        self.llm, self.task = llm, task
        self.n, self.temperature, self.max_tokens, self.seed = n, temperature, max_tokens, seed
        self.evidence_words = evidence_words

    def messages(self, query: str, evidence: list[str], draft: str | None) -> list[dict]:
        return regenerate_messages(self.task, query, [truncate_words(e, self.evidence_words) for e in evidence],
                                   draft)

    def generate_all(self, queries: dict[str, str], evidence: dict[str, list[str]],
                     drafts: dict[str, str | None] | None = None) -> dict[str, list[str]]:
        """Rewrites per query that has evidence (others are left out). drafts: per query, the hypothetical
        document to rewrite; None (or missing) = write from the evidence alone (prompts.REGENERATE)."""
        qids = [q for q in queries if evidence.get(q)]
        msgs = [self.messages(queries[q], evidence[q], (drafts or {}).get(q)) for q in qids]
        samples = self.llm.sample_many(msgs, self.n, temperature=self.temperature, max_tokens=self.max_tokens,
                                       seed=self.seed)
        return {q: [p for p in map(clean_passage, texts) if p] for q, texts in zip(qids, samples)}
