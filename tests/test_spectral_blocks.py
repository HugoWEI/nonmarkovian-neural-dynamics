"""Spectral and sector-wise inverses of the deepest HEOM tier equal the dense inverse."""
import numpy as np
import pytest
import scipy.sparse as sp

from nonmarkovian_neural_dynamics.spectral_blocks import (
    SectorBlockInverse, SpectralDeepestInverse, liouvillian)


def _deepest_block(rng, H, n):
    d = H.shape[0]
    Ls = liouvillian(H)
    g = rng.random(n) + 0.2 + 1j * rng.normal(size=n)       # Re g > 0, complex as for mu != 0
    blocks = [sp.csr_matrix(Ls - gj * np.eye(d * d)) for gj in g]
    return sp.block_diag(blocks, format="csr"), g


def _random_hermitian(rng, d):
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return M + M.conj().T


@pytest.mark.parametrize("d", [2, 4, 8])
def test_spectral_matches_dense(d):
    rng = np.random.default_rng(d)
    H = _random_hermitian(rng, d)
    D, g = _deepest_block(rng, H, 7)
    inv = SpectralDeepestInverse(D, H)
    assert np.allclose(inv.g, g)
    v = rng.normal(size=D.shape[0]) + 1j * rng.normal(size=D.shape[0])
    ref = np.linalg.solve(D.toarray(), v)
    assert np.allclose(inv.apply(v), ref, atol=1e-12, rtol=1e-12)
    assert np.allclose(inv.explicit().toarray(), np.linalg.inv(D.toarray()), atol=1e-12)


def test_spectral_rejects_wrong_structure():
    rng = np.random.default_rng(0)
    H = _random_hermitian(rng, 3)
    D, _ = _deepest_block(rng, H, 4)
    D = D.tolil(); D[0, 1] += 0.5                              # e.g. a terminator term
    with pytest.raises(ValueError):
        SpectralDeepestInverse(D.tocsr(), H)


def test_sector_matches_dense_and_keeps_zeros():
    rng = np.random.default_rng(1)
    # number-conserving two-level-pair Hamiltonian: block diagonal in N -> sectors
    H = np.zeros((4, 4), complex)
    H[0, 0], H[3, 3] = 0.3, -0.7
    H[1:3, 1:3] = _random_hermitian(rng, 2)
    D, _ = _deepest_block(rng, H, 5)
    inv = SectorBlockInverse(D, 16)
    assert len(inv.sectors) > 1
    ref = np.linalg.inv(D.toarray())
    assert np.allclose(inv.M.toarray(), ref, atol=1e-13)
    assert inv.M.nnz == np.count_nonzero(np.abs(ref) > 1e-14)


def test_spectral_preserve_zeros_restores_sector_zeros():
    rng = np.random.default_rng(2)
    H = np.zeros((4, 4), complex)
    H[0, 0], H[3, 3] = 0.3, -0.7
    H[1:3, 1:3] = _random_hermitian(rng, 2)
    D, _ = _deepest_block(rng, H, 6)
    inv = SpectralDeepestInverse(D, H, preserve_zeros=True)
    dense = np.linalg.inv(D.toarray())
    v = np.zeros(D.shape[0], complex)
    v[[0, 5, 16 + 6]] = [1.0, 2.0 - 1j, 0.5]          # a few sector components only
    w = inv.apply(v)
    exact = dense @ v
    assert np.allclose(w, exact, atol=1e-14)
    assert np.all(w[np.abs(exact) == 0] == 0)       # exact zeros preserved
