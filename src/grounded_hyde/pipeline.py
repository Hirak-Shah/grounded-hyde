"""Setup shared by the scripts: dataset, encoder, dense index and query vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import repo_path, resolve_device
from .data import Dataset, load_dataset
from .retrieval.dense import ContrieverEncoder, DenseIndex, load_or_build_index, load_prebuilt_index


@dataclass
class DenseSetup:
    dataset: Dataset
    encoder: ContrieverEncoder
    index: DenseIndex
    q_vecs: dict[str, np.ndarray]


def setup_dense(name: str, split: str, cfg: dict, dataset: Dataset | None = None) -> DenseSetup:
    """dataset: an already loaded Dataset for (name, split), so the corpus is not read twice."""
    ds = dataset if dataset is not None else load_dataset(name, split)
    enc_cfg = cfg["encoder"]
    encoder = ContrieverEncoder(enc_cfg["model"], resolve_device(cfg.get("device", "auto")),
                                enc_cfg["max_length"], enc_cfg["batch_size"])
    source = enc_cfg.get("source", "encode")
    if source == "encode":
        index = load_or_build_index(encoder, ds.doc_ids, ds.doc_texts,
                                    repo_path(cfg["paths"]["cache"], "embeddings"), name)
    elif source == "prebuilt":
        index = load_prebuilt_index(encoder, ds.doc_ids, ds.doc_texts,
                                    repo_path(cfg["paths"]["cache"], "prebuilt"), name)
    else:
        raise ValueError(f"encoder.source must be 'encode' or 'prebuilt', not {source!r}")
    qids = ds.query_ids
    q_mat = encoder.encode([ds.queries[q] for q in qids])
    return DenseSetup(ds, encoder, index, dict(zip(qids, q_mat)))
