"""BEIR datasets (corpus, queries, qrels) loaded through ir_datasets.

ir_datasets downloads each dataset once into ~/.ir_datasets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import ir_datasets

# name -> ir_datasets ids per split, the HyDE prompt task, and whether a query is
# also a corpus document that must be dropped from its own ranking (ArguAna).
DATASETS: dict[str, dict] = {
    "scifact": {
        "splits": {"test": "beir/scifact/test", "train": "beir/scifact/train"},
        "task": "scifact",
    },
    "nfcorpus": {
        "splits": {
            "test": "beir/nfcorpus/test",
            "dev": "beir/nfcorpus/dev",
            "train": "beir/nfcorpus/train",
        },
        "task": "nfcorpus",
    },
    "fiqa": {
        "splits": {"test": "beir/fiqa/test", "dev": "beir/fiqa/dev", "train": "beir/fiqa/train"},
        "task": "fiqa",
    },
    "trec-covid": {"splits": {"test": "beir/trec-covid"}, "task": "trec-covid"},
    "arguana": {"splits": {"test": "beir/arguana"}, "task": "arguana", "remove_self": True},
}


@dataclass
class Dataset:
    name: str
    split: str
    task: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    remove_self: bool = False
    _doc_index: dict[str, int] = field(default_factory=dict, repr=False)

    @property
    def query_ids(self) -> list[str]:
        """Queries that have relevance judgments (BEIR evaluates only these)."""
        return [qid for qid in self.queries if qid in self.qrels]

    def doc_text(self, doc_id: str) -> str:
        if not self._doc_index:
            self._doc_index = {d: i for i, d in enumerate(self.doc_ids)}
        return self.doc_texts[self._doc_index[doc_id]]

    def is_relevant(self, qid: str, doc_id: str) -> bool:
        return self.qrels.get(qid, {}).get(doc_id, 0) >= 1


@lru_cache(maxsize=4)
def _load_corpus(corpus_id: str) -> tuple[list[str], list[str]]:
    ds = ir_datasets.load(corpus_id)
    doc_ids, texts = [], []
    for doc in ds.docs_iter():
        title = getattr(doc, "title", "") or ""
        doc_ids.append(doc.doc_id)
        texts.append(f"{title} {doc.text}".strip() if title else doc.text)
    return doc_ids, texts


def load_dataset(name: str, split: str = "test") -> Dataset:
    spec = DATASETS[name]
    ds = ir_datasets.load(spec["splits"][split])

    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    queries = {q.query_id: q.text for q in ds.queries_iter() if q.query_id in qrels}

    # All splits of a BEIR dataset share one corpus; load it under the base id.
    doc_ids, texts = _load_corpus(f"beir/{name}")
    return Dataset(
        name=name,
        split=split,
        task=spec["task"],
        doc_ids=doc_ids,
        doc_texts=texts,
        queries=queries,
        qrels=qrels,
        remove_self=spec.get("remove_self", False),
    )
