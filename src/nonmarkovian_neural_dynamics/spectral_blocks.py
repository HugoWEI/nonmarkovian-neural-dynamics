"""Spectral inverse of the deepest-tier HEOM blocks (experimental).

Under assumptions (A1)-(A3) of the paper, every deepest-tier block is

    D_j = L_S - g_j I,     L_S X = -i [H_S, X],     g_j = sum of the decay rates of ADO j,

so all blocks share the eigenbasis of H_S = U E U^dagger.  Solving D_j X = Y is then

    Y~ = U^dagger Y U,    X~_ab = Y~_ab / (-i (E_a - E_b) - g_j),    X = U X~ U^dagger,

which costs O(d^3) per ADO, needs O(d^2) setup and storage per ADO (only g_j), and one
O(d^3) diagonalisation in total, instead of O(d^6) setup, O(d^4) storage and O(d^4)
application for a dense inverse of each d^2 x d^2 block.

Vectorisation follows QuTiP's HEOM generator: each ADO occupies d^2 consecutive entries
holding its operator stacked by columns, vec(X)[i + d*j] = X[i, j].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def liouvillian(H):
    """-i [H, .] as a d^2 x d^2 matrix in the column-stacking convention."""
    H = np.asarray(H, dtype=complex)
    d = H.shape[0]
    I = np.eye(d)
    return -1j * (np.kron(I, H) - np.kron(H.T, I))


class SpectralDeepestInverse:
    """Exact inverse of the block-diagonal deepest-tier block D of a HEOM generator.

    Parameters
    ----------
    D : sparse matrix, the deepest-tier block (n_deep * d^2 square).
    H : (d, d) Hermitian system Hamiltonian, in the same units as the generator.
    check : verify D == blockdiag(L_S - g_j I) to ``tol`` (raises otherwise, e.g. when a
        terminator or Lindblad term has been added to the deepest tier).
    """

    def __init__(self, D, H, check: bool = True, tol: float = 1e-10, preserve_zeros: bool = False):
        H = np.asarray(H, dtype=complex)
        if not np.allclose(H, H.conj().T, atol=1e-12 * max(1.0, np.abs(H).max())):
            raise ValueError("H must be Hermitian")
        self.d = d = H.shape[0]
        D = sp.csr_matrix(D)
        if D.shape[0] % (d * d):
            raise ValueError("D is not a multiple of d^2")
        self.n = n = D.shape[0] // (d * d)
        Ls = liouvillian(H)
        # g_j from the diagonal only: diag(D_j) = diag(L_S) - g_j
        diagD = D.diagonal().reshape(n, d * d)
        self.g = -(diagD - np.diag(Ls)[None, :]).mean(axis=1)
        if check:
            model = sp.kron(sp.identity(n, format="csr"), sp.csr_matrix(Ls), format="csr") \
                - sp.diags(np.repeat(self.g, d * d))
            R = (D - model).tocoo()
            err = np.abs(R.data).max() if R.nnz else 0.0
            scale = max(1.0, np.abs(D.data).max())
            if err > tol * scale:
                raise ValueError(f"deepest-tier block is not L_S - g_j I (max deviation {err:.2e})")
        if np.any(self.g.real <= 0):
            raise np.linalg.LinAlgError("Re g_j <= 0: assumption (A3) violated")
        self.E, self.U = np.linalg.eigh(H)
        self.Uh = self.U.conj().T
        # denominators lambda_{j,a,b} = -i (E_a - E_b) - g_j, stored as their inverse
        dE = self.E[:, None] - self.E[None, :]
        self.inv_lam = 1.0 / (-1j * dE[None, :, :] - self.g[:, None, None])
        # Optional: restore the exact zeros that the eigenbasis transformation destroys.
        # D^{-1} maps each symmetry sector of each ADO into itself, so an output part can
        # only be nonzero where the corresponding input part is.  Without this, rounding-level
        # leakage into other sectors is amplified by GMRES (see experiments/deepest_blocks).
        self.sector_of = None
        if preserve_zeros:
            from scipy.sparse.csgraph import connected_components
            coo = D.tocoo(); blk = d * d
            pat = sp.csr_matrix((np.ones(coo.nnz), (coo.row % blk, coo.col % blk)), shape=(blk, blk))
            self.n_sectors, self.sector_of = connected_components(pat + pat.T, directed=False)

    # -- matrix-free application ---------------------------------------------------
    def apply(self, v):
        """Return D^{-1} v for a vector (or the columns of a 2-D array) of length n d^2."""
        v = np.asarray(v)
        if v.ndim == 2:
            return np.column_stack([self.apply(v[:, k]) for k in range(v.shape[1])])
        d, n = self.d, self.n
        # blocks as matrices: X_k = v_k reshaped column-wise; stack them as Xcat = [X_1 ... X_n]
        # (d x n d), so that U^dagger X_k U for all k is two large GEMMs, not n tiny ones.
        X = v.reshape(n, d, d)                       # X[k] = X_k^T (column stacking)
        # Work with the transposes: (U^dagger X U)^T = U^T X^T conj(U).  With Z_k = X_k^T:
        Z = X.reshape(n * d, d) @ self.U.conj()      # Z_k conj(U)           (one GEMM)
        Z = Z.reshape(n, d, d).transpose(1, 0, 2).reshape(d, n * d)
        Z = self.U.T @ Z                             # U^T Z_k conj(U)        (one GEMM)
        Z = Z.reshape(d, n, d).transpose(1, 0, 2)    # (U^dagger X_k U)^T
        Z = Z * self.inv_lam.transpose(0, 2, 1)
        Y = Z.reshape(n * d, d) @ self.U.T           # back: (U Xt U^dagger)^T = conj(U) Xt^T U^T
        Y = Y.reshape(n, d, d).transpose(1, 0, 2).reshape(d, n * d)
        Y = self.U.conj() @ Y
        out = Y.reshape(d, n, d).transpose(1, 0, 2).reshape(-1)
        if self.sector_of is not None:
            vin = (v.reshape(n, d * d) != 0)
            active = np.zeros((n, self.n_sectors), bool)
            np.logical_or.at(active, (np.repeat(np.arange(n), d * d), np.tile(self.sector_of, n)), vin.reshape(-1))
            out = out * active[:, self.sector_of].reshape(-1)
        return out

    __matmul__ = apply

    # -- explicit block-diagonal inverse (for the direct, explicit Schur complement) --
    def explicit(self, drop_tol: float = 1e-13):
        """Block-diagonal sparse D^{-1}, built as W diag(1/lambda_j) W^dagger with the
        unitary W = conj(U) (x) U, one batched matrix product."""
        W = np.kron(self.U.conj(), self.U)
        Wh = W.conj().T
        il = self.inv_lam.transpose(0, 2, 1).reshape(self.n, -1)   # column-stacked order
        blocks = (W[None, :, :] * il[:, None, :]) @ Wh[None, :, :]
        d2 = self.d * self.d
        rows = np.repeat(np.arange(self.n * d2), d2)
        cols = (np.arange(self.n)[:, None, None] * d2
                + np.broadcast_to(np.arange(d2), (d2, d2))[None]).reshape(-1)
        vals = blocks.reshape(-1)
        # In the occupation basis the exact inverse inherits zeros from conserved quantities;
        # the eigenbasis construction turns them into rounding noise, which would destroy the
        # sparsity of B D^-1 C and the fill-in of its factorisation.  Drop it.
        keep = np.abs(vals) > drop_tol * np.abs(vals).max()
        M = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(self.n * d2,) * 2)
        M.sort_indices()
        return M

    @property
    def nbytes(self):
        return self.g.nbytes + self.inv_lam.nbytes + self.U.nbytes * 2


class SectorBlockInverse:
    """Exact block-diagonal inverse of the deepest tier using the sparsity sectors of L_S.

    All deepest-tier blocks share the off-diagonal structure of L_S (they differ only by
    -g_j on the diagonal).  The connected components of that sparsity graph - the
    symmetry sectors of L_S, e.g. fixed particle numbers of ket and bra - decouple, so
    each block is inverted sector by sector, batched over all ADOs.  The inverse is
    stored sparsely with exact zeros outside the sectors.  Setup costs
    O(n_deep * sum_s k_s^3) instead of O(n_deep * d^6), and needs no Hamiltonian.
    """

    def __init__(self, D, block: int):
        from scipy.sparse.csgraph import connected_components
        D = sp.csr_matrix(D)
        n = D.shape[0] // block
        coo = D.tocoo()
        if np.any(coo.row // block != coo.col // block):
            raise ValueError("D couples different ADOs")
        # union of the sparsity patterns of all blocks (they should coincide)
        pat = sp.csr_matrix((np.ones(coo.nnz), (coo.row % block, coo.col % block)),
                            shape=(block, block))
        ncomp, lab = connected_components(pat + pat.T, directed=False)
        self.sectors = [np.flatnonzero(lab == c) for c in range(ncomp)]
        dense_rows, dense_cols, dense_vals = [], [], []
        Dd = D  # extract each sector of every block in one fancy-indexing pass
        base = (np.arange(n) * block)[:, None, None]
        for idx in self.sectors:
            k = len(idx)
            r = np.broadcast_to(base + idx[None, :, None], (n, k, k)).reshape(-1)
            c = np.broadcast_to(base + idx[None, None, :], (n, k, k)).reshape(-1)
            sub = np.asarray(Dd[r, c]).reshape(n, k, k)
            inv = np.linalg.inv(sub)
            dense_rows.append(r); dense_cols.append(c); dense_vals.append(inv.reshape(-1))
        rows = np.concatenate(dense_rows); cols = np.concatenate(dense_cols)
        vals = np.concatenate(dense_vals)
        nz = vals != 0
        self.M = sp.csr_matrix((vals[nz], (rows[nz], cols[nz])), shape=D.shape)
        self.M.sort_indices()
        self.sector_sizes = [len(i) for i in self.sectors]

    def apply(self, v):
        return self.M @ v

    __matmul__ = apply

    def explicit(self):
        return self.M
