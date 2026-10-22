"""Contriever encoder and an exact inner-product index.

Contriever (unsupervised) uses mean pooling and dot-product scoring without
normalization; this matches HyDE and Pyserini's Contriever indexes. Corpora in
this project are at most ~171K documents, so exact search with a matrix product
is fast and needs no FAISS index. FAISS is only used to read Pyserini's prebuilt
flat indexes, which replace hours of corpus encoding on a CPU.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from . import Run


class ContrieverEncoder:
    def __init__(
        self,
        model_name: str = "facebook/contriever",
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        if device.startswith("cuda"):
            self.model.half()

    @torch.inference_mode()
    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Return float32 embeddings of shape (len(texts), dim)."""
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        # Encode in length order so each batch pads to a similar length.
        order = np.argsort([len(t) for t in texts])[::-1]
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        batches = range(0, len(texts), self.batch_size)
        for start in tqdm(batches, disable=not show_progress, desc="encode"):
            idx = order[start : start + self.batch_size]
            enc = self.tokenizer(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx] = emb.float().cpu().numpy()
        return out

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class DenseIndex:
    def __init__(self, doc_ids: list[str], embeddings: np.ndarray):
        assert len(doc_ids) == len(embeddings)
        self.doc_ids = doc_ids
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self._row = {d: i for i, d in enumerate(doc_ids)}
        self._matrix = torch.from_numpy(self.embeddings)

    def vectors(self, doc_ids: list[str]) -> np.ndarray:
        """Stored embeddings of the given documents (needed by feedback methods)."""
        if not doc_ids:
            return np.zeros((0, self.embeddings.shape[1]), dtype=np.float32)
        return self.embeddings[[self._row[d] for d in doc_ids]]

    def search(
        self,
        query_vectors: np.ndarray,
        k: int = 1000,
        exclude: list[set[str]] | None = None,
        batch_size: int = 256,
    ) -> list[list[tuple[str, float]]]:
        """Top-k (doc_id, score) per query vector; `exclude[i]` drops doc ids for query i."""
        query_vectors = np.atleast_2d(query_vectors).astype(np.float32)
        results: list[list[tuple[str, float]]] = []
        for start in range(0, len(query_vectors), batch_size):
            q = torch.from_numpy(query_vectors[start : start + batch_size])
            scores = q @ self._matrix.T
            extra = max((len(e) for e in exclude[start : start + len(q)]), default=0) if exclude else 0
            top = torch.topk(scores, min(k + extra, scores.shape[1]), dim=1)
            for row, (vals, idxs) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
                skip = exclude[start + row] if exclude else ()
                hits = [(self.doc_ids[i], v) for i, v in zip(idxs, vals) if self.doc_ids[i] not in skip]
                results.append(hits[:k])
        return results

    def search_run(
        self, qids: list[str], query_vectors: np.ndarray, k: int = 1000, remove_self: bool = False
    ) -> Run:
        exclude = [{qid} for qid in qids] if remove_self else None
        hits = self.search(query_vectors, k=k, exclude=exclude)
        return {qid: dict(h) for qid, h in zip(qids, hits)}


def _fingerprint(doc_ids: list[str]) -> str:
    return hashlib.sha1("\n".join(doc_ids).encode()).hexdigest()[:16]


def load_or_build_index(
    encoder: ContrieverEncoder,
    doc_ids: list[str],
    texts: list[str],
    cache_dir: str | Path,
    name: str,
) -> DenseIndex:
    """Encode the corpus once and cache the embeddings as .npy next to a small manifest."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    slug = encoder.model_name.replace("/", "__")
    stem = cache_dir / f"{name}__{slug}__ml{encoder.max_length}"
    npy, manifest = stem.with_suffix(".npy"), stem.with_suffix(".json")
    fp = _fingerprint(doc_ids)
    if npy.exists() and manifest.exists() and json.loads(manifest.read_text())["fingerprint"] == fp:
        return DenseIndex(doc_ids, np.load(npy))
    emb = encoder.encode(texts, show_progress=True)
    np.save(npy, emb)
    manifest.write_text(json.dumps({"fingerprint": fp, "n_docs": len(doc_ids), "model": encoder.model_name}))
    return DenseIndex(doc_ids, emb)


# Pyserini's prebuilt flat FAISS indexes of the BEIR corpora, encoded with unsupervised
# facebook/contriever at 512 tokens (Tevatron, fp16). Entries are copied from castorini/prebuilt-indexes
# faiss/beir-faiss.json (commit 367560b); "name" is the archive stem and the folder inside the archive.
PREBUILT_URL = "https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/{}.tar.gz"
PREBUILT_MODEL = ("facebook/contriever", 512)
PREBUILT_CONTRIEVER: dict[str, dict] = {
    "scifact": {"name": "faiss-flat.beir-v1.0.0-scifact.contriever.20230124",
                "md5": "b0fe70f77488b3f296ccc98ffce65b49", "size": 14_753_571, "n_docs": 5_183},
    "nfcorpus": {"name": "faiss-flat.beir-v1.0.0-nfcorpus.contriever.20230124",
                 "md5": "30008d78302ee205f704bae116523efa", "size": 10_322_413, "n_docs": 3_633},
    "fiqa": {"name": "faiss-flat.beir-v1.0.0-fiqa.contriever.20230124",
             "md5": "dd7812b413b2bb6d1168937402b2ac6c", "size": 164_024_743, "n_docs": 57_638},
    "trec-covid": {"name": "faiss-flat.beir-v1.0.0-trec-covid.contriever.20230124",
                   "md5": "3f178cadc4a2d31bb1087e344f99ab4c", "size": 488_100_337, "n_docs": 171_332},
    "arguana": {"name": "faiss-flat.beir-v1.0.0-arguana.contriever.20230124",
                "md5": "d75510f440ba12c645de1a1aa1d2cbc9", "size": 24_710_574, "n_docs": 8_674},
}


def align_vectors(
    doc_ids: list[str], src_ids: list[str], src_vecs: np.ndarray
) -> tuple[np.ndarray, list[int], list[str]]:
    """Reorder `src_vecs` (one row per id in `src_ids`) to the order of `doc_ids`.

    Returns (vectors, missing, extra): `missing` holds the rows of `doc_ids` absent from `src_ids`
    (left as zeros for the caller to fill) and `extra` the ids of `src_ids` absent from `doc_ids`
    (dropped). An id repeated in `src_ids` is ambiguous and raises ValueError.
    """
    row: dict[str, int] = {}
    for i, d in enumerate(src_ids):
        if d in row:
            raise ValueError(f"doc id {d!r} appears twice in the prebuilt index")
        row[d] = i
    take = np.array([row.get(d, -1) for d in doc_ids], dtype=np.int64)
    found = take >= 0
    out = np.zeros((len(doc_ids), src_vecs.shape[1]), dtype=np.float32)
    out[found] = src_vecs[take[found]]
    ours = set(doc_ids)
    return out, np.flatnonzero(~found).tolist(), [d for d in src_ids if d not in ours]


def _download(url: str, dest: Path, md5: str, size: int) -> None:
    """Stream `url` to `dest`; the file gets its final name only if its md5 matches the published one."""
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.md5()
    with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f, \
            tqdm(total=size, unit="B", unit_scale=True, desc=dest.name) as bar:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
            bar.update(len(chunk))
    if digest.hexdigest() != md5:
        part.unlink()
        raise ValueError(f"{url}: md5 {digest.hexdigest()} does not match the published {md5}")
    part.replace(dest)


def fetch_prebuilt(info: dict, cache_dir: str | Path) -> Path:
    """Download and unpack a prebuilt index once; return the folder holding `index` and `docid`.

    The archive is untrusted data: it is unpacked into its own new folder with tarfile's "data"
    filter (which refuses absolute paths, "..", links out of the folder and device files), and
    nothing in it is run. The archive is deleted once unpacked.
    """
    cache_dir = Path(cache_dir)
    out = cache_dir / info["name"]
    if not out.is_dir():
        cache_dir.mkdir(parents=True, exist_ok=True)
        archive = cache_dir / f"{info['name']}.tar.gz"
        if not archive.exists():
            _download(PREBUILT_URL.format(info["name"]), archive, info["md5"], info["size"])
        tmp = cache_dir / f"{info['name']}.partial"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(tmp, filter="data")
        tmp.rename(out)
        archive.unlink()
    for folder in (out / info["name"], out):
        if (folder / "index").is_file() and (folder / "docid").is_file():
            return folder
    raise FileNotFoundError(f"{out} has no 'index' and 'docid' files")


def read_faiss_flat(folder: str | Path) -> tuple[list[str], np.ndarray]:
    """Doc ids and float32 vectors of a Pyserini FAISS flat index folder (files `index` and `docid`)."""
    import faiss  # only the prebuilt path needs it

    folder = Path(folder)
    index = faiss.read_index(str(folder / "index"))
    if not isinstance(index, faiss.IndexFlat):
        raise ValueError(f"{folder}: expected a flat index, got {type(index).__name__}")
    lines = (folder / "docid").read_text(encoding="utf-8").splitlines()
    doc_ids = [line.strip() for line in lines if line.strip()]
    if len(doc_ids) != index.ntotal:
        raise ValueError(f"{folder}: {len(doc_ids)} doc ids for {index.ntotal} vectors")
    return doc_ids, index.reconstruct_n(0, index.ntotal)


def load_prebuilt_index(
    encoder: ContrieverEncoder,
    doc_ids: list[str],
    texts: list[str],
    cache_dir: str | Path,
    name: str,
    max_missing: float = 0.01,
    check_docs: int = 32,
) -> DenseIndex:
    """Corpus vectors from Pyserini's prebuilt Contriever index instead of encoding the corpus here.

    The vectors are reordered to `doc_ids`. Corpus documents missing from the index are encoded
    here when they are at most `max_missing` of the corpus (more raises); index documents that
    are not in the corpus are dropped. On first use, `check_docs` sampled documents are encoded
    here and must have cosine >= 0.999 with the prebuilt vectors (the result is kept next to the
    index, so later runs skip it).
    """
    if name not in PREBUILT_CONTRIEVER:
        raise ValueError(f"no prebuilt Contriever index for {name!r} (have {sorted(PREBUILT_CONTRIEVER)}); "
                         "set encoder.source: encode")
    if (encoder.model_name, encoder.max_length) != PREBUILT_MODEL:
        raise ValueError(f"prebuilt vectors are {PREBUILT_MODEL[0]} at {PREBUILT_MODEL[1]} tokens, not "
                         f"{encoder.model_name} at {encoder.max_length}; set encoder.source: encode")
    info = PREBUILT_CONTRIEVER[name]
    cache_dir = Path(cache_dir)
    src_ids, src_vecs = read_faiss_flat(fetch_prebuilt(info, cache_dir))
    emb, missing, extra = align_vectors(doc_ids, src_ids, src_vecs)
    del src_vecs
    if extra:
        print(f"prebuilt {name}: dropped {len(extra)} index documents not in the corpus, e.g. {extra[:3]}")
    if len(missing) > max_missing * len(doc_ids):
        raise ValueError(f"prebuilt {name}: {len(missing)} of {len(doc_ids)} corpus documents are not in the "
                         f"index, e.g. {[doc_ids[i] for i in missing[:3]]}; set encoder.source: encode")

    fp = _fingerprint(doc_ids)
    check = cache_dir / f"{info['name']}.check.json"
    if check_docs and not (check.exists() and json.loads(check.read_text())["fingerprint"] == fp):
        have = np.setdiff1d(np.arange(len(doc_ids)), missing)
        rows = np.random.default_rng(0).choice(have, size=min(check_docs, len(have)), replace=False)
        ours, theirs = encoder.encode([texts[i] for i in rows]), emb[rows]
        cos = (ours * theirs).sum(1) / np.maximum(np.linalg.norm(ours, axis=1) * np.linalg.norm(theirs, axis=1), 1e-12)
        if cos.min() < 0.999:
            raise ValueError(f"prebuilt {name}: document {doc_ids[rows[cos.argmin()]]!r} has cosine "
                             f"{cos.min():.4f} with this encoder; set encoder.source: encode")
        check.write_text(json.dumps({"fingerprint": fp, "docs": len(rows), "min_cosine": float(cos.min())}))
        print(f"prebuilt {name}: {len(rows)} sampled documents match this encoder (min cosine {cos.min():.6f})")

    if missing:
        print(f"prebuilt {name}: encoding {len(missing)} corpus documents missing from the index")
        emb[missing] = encoder.encode([texts[i] for i in missing])
    return DenseIndex(doc_ids, emb)
