import numpy as np
import pytest

from grounded_hyde.feedback.rocchio import average_update, centroid, project_out, rocchio, unit

rng = np.random.default_rng(0)
DIM = 16


def vecs(n):
    return rng.normal(size=(n, DIM)) * rng.uniform(0.5, 3.0, size=(n, 1))


def test_project_out_is_orthogonal_to_anchors():
    q, p, n = rng.normal(size=(3, DIM))
    out = project_out(n, [unit(q), unit(p)])
    assert abs(out @ unit(q)) < 1e-9
    assert abs(out @ unit(p)) < 1e-9


def test_gamma_zero_ignores_negatives_in_both_modes():
    q, pos, neg = rng.normal(size=DIM), vecs(3), vecs(4)
    base = rocchio(q, pos, None, gamma=0.0)
    for mode in ("plain", "ortho"):
        assert np.allclose(rocchio(q, pos, neg, gamma=0.0, neg_mode=mode), base, atol=1e-6)


def test_ortho_negative_leaves_the_query_positive_mix_unchanged():
    q, pos, neg = rng.normal(size=DIM), vecs(3), vecs(4)
    with_neg = rocchio(q, pos, neg, gamma=0.5, neg_mode="ortho").astype(np.float64)
    without = rocchio(q, pos, None).astype(np.float64)
    # Inside span(q, centroid(pos)) the result must still point exactly like the positive-only vector.
    basis, _ = np.linalg.qr(np.stack([unit(q), unit(centroid(pos))], axis=1))
    inside = basis @ (basis.T @ with_neg)
    assert inside @ without / np.linalg.norm(inside) == pytest.approx(1.0, abs=1e-5)
    # The plain negative term, in contrast, changes that mix.
    plain = rocchio(q, pos, neg, gamma=0.5, neg_mode="plain").astype(np.float64)
    inside_plain = basis @ (basis.T @ plain)
    assert inside_plain @ without / np.linalg.norm(inside_plain) < 1 - 1e-4


def test_component_normalization_makes_scale_irrelevant():
    q, pos, neg = rng.normal(size=DIM), vecs(3), vecs(2)
    a = rocchio(q, pos, neg, gamma=0.3)
    b = rocchio(10 * q, 5 * pos, 0.1 * neg, gamma=0.3)
    assert np.allclose(a, b, atol=1e-6)


def test_output_is_unit_length():
    assert np.linalg.norm(rocchio(rng.normal(size=DIM), vecs(2), vecs(2))) == pytest.approx(1.0, abs=1e-5)


def test_average_update_matches_hyde_formula():
    q, docs = rng.normal(size=DIM), vecs(4)
    assert np.allclose(average_update(q, docs), (q + docs.sum(0)) / 5, atol=1e-6)
    assert np.allclose(average_update(q, []), q)


def test_bad_neg_mode_raises():
    with pytest.raises(ValueError):
        rocchio(np.ones(DIM), neg_mode="nope")
