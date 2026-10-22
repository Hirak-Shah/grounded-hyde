"""Prebuilt Pyserini index loading, offline: a toy FAISS flat index served from a file:// URL."""

import hashlib
import io
import tarfile

import faiss
import numpy as np
import pytest

from grounded_hyde.retrieval import dense
from grounded_hyde.retrieval.dense import align_vectors, fetch_prebuilt, load_prebuilt_index

NAME = "faiss-flat.toy.contriever"
VECS = {d: np.array(v, dtype=np.float32) for d, v in
        {"a": [1, 0, 0, 0], "b": [0, 2, 0, 0], "c": [0, 0, 3, 0], "d": [0, 0, 0, 4], "e": [1, 1, 1, 1]}.items()}
INDEX_IDS = ["c", "a", "b", "d"]          # index order differs from ours; "d" is not in our corpus
CORPUS_IDS = ["a", "b", "c", "e"]         # "e" is not in the index


class FakeEncoder:
    model_name, max_length = "facebook/contriever", 512

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.stack([VECS[t.removeprefix("text ")] for t in texts])


def test_align_vectors_reorders_and_reports_gaps():
    src = np.stack([VECS[d] for d in INDEX_IDS])
    out, missing, extra = align_vectors(CORPUS_IDS, INDEX_IDS, src)
    assert out.dtype == np.float32 and out.shape == (4, 4)
    for i, d in enumerate(CORPUS_IDS[:3]):
        assert np.array_equal(out[i], VECS[d])
    assert missing == [3] and not out[3].any()
    assert extra == ["d"]


def test_align_vectors_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="twice"):
        align_vectors(["a"], ["a", "b", "a"], np.zeros((3, 4), dtype=np.float32))


def _serve(tmp_path, monkeypatch, members: dict[str, bytes] | None = None, md5: str | None = None):
    """Write a toy archive under tmp_path/remote and point the registry and URL at it."""
    if members is None:
        index = faiss.IndexFlatIP(4)
        index.add(np.stack([VECS[d] for d in INDEX_IDS]))
        members = {f"{NAME}/index": faiss.serialize_index(index).tobytes(),
                   f"{NAME}/docid": "\n".join(INDEX_IDS).encode() + b"\n"}
    remote = tmp_path / "remote"
    remote.mkdir()
    archive = remote / f"{NAME}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for path, data in members.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    real_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(dense, "PREBUILT_URL", remote.as_uri() + "/{}.tar.gz")
    monkeypatch.setitem(dense.PREBUILT_CONTRIEVER, "toy",
                        {"name": NAME, "md5": md5 or real_md5, "size": archive.stat().st_size, "n_docs": 4})
    return archive


def test_load_prebuilt_index_aligns_and_fills_missing(tmp_path, monkeypatch):
    archive = _serve(tmp_path, monkeypatch)
    cache, enc = tmp_path / "cache", FakeEncoder()
    texts = [f"text {d}" for d in CORPUS_IDS]
    idx = load_prebuilt_index(enc, CORPUS_IDS, texts, cache, "toy", max_missing=0.5)
    for d in CORPUS_IDS:
        assert np.array_equal(idx.vectors([d])[0], VECS[d])
    assert len(enc.calls) == 2
    assert sorted(enc.calls[0]) == ["text a", "text b", "text c"]   # the cosine check
    assert enc.calls[1] == ["text e"]                                # the document missing from the index
    assert (cache / NAME / NAME / "index").is_file() and not (cache / f"{NAME}.tar.gz").exists()

    # Second load: no download (the remote archive is gone) and no repeated check.
    archive.unlink()
    enc2 = FakeEncoder()
    idx2 = load_prebuilt_index(enc2, CORPUS_IDS, texts, cache, "toy", max_missing=0.5)
    assert np.array_equal(idx2.embeddings, idx.embeddings) and enc2.calls == [["text e"]]


def test_load_prebuilt_index_refuses_too_many_missing(tmp_path, monkeypatch):
    _serve(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="1 of 4 corpus documents"):
        load_prebuilt_index(FakeEncoder(), CORPUS_IDS, [f"text {d}" for d in CORPUS_IDS], tmp_path / "c", "toy")


def test_load_prebuilt_index_refuses_other_encoders(tmp_path):
    enc = FakeEncoder()
    enc.max_length = 256
    with pytest.raises(ValueError, match="encoder.source: encode"):
        load_prebuilt_index(enc, CORPUS_IDS, CORPUS_IDS, tmp_path, "scifact")


def test_bad_checksum_keeps_nothing(tmp_path, monkeypatch):
    _serve(tmp_path, monkeypatch, md5="0" * 32)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="md5"):
        fetch_prebuilt(dense.PREBUILT_CONTRIEVER["toy"], cache)
    assert list(cache.iterdir()) == []


def test_archive_escaping_its_folder_is_refused(tmp_path, monkeypatch):
    _serve(tmp_path, monkeypatch, members={"../evil.txt": b"x", f"{NAME}/docid": b"a\n"})
    cache = tmp_path / "cache"
    with pytest.raises(tarfile.FilterError):
        fetch_prebuilt(dense.PREBUILT_CONTRIEVER["toy"], cache)
    assert not (cache / NAME).exists() and not (tmp_path / "evil.txt").exists()
    assert not (cache / "evil.txt").exists()
