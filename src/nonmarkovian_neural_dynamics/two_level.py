"""Two-level preconditioner for the reduced stationary HEOM system (experimental).

After the exact elimination of the deepest tier n, the reduced system S x = b (with the
trace condition in row 0) has the block form, with z = tiers 0..n-2 and u = tier n-1,

    S = [[S_zz, S_zu],          S_uu = T = A_uu - B_u D^{-1} C_u ,
         [S_uz, T   ]]

where T contains the couplings induced inside tier n-1 (ADOs differing by one exchanged
exponent).  Writing T = T_d (I - G), G = -T_d^{-1} T_off, the Neumann approximation of order m

    T_m^{-1} = sum_{k=0}^{m} G^k T_d^{-1}

is applied matrix-free (one product with T per term).  The preconditioner is the block-LU solve

    u1 = T_m^{-1} r_u ;   z = S2^{-1} (r_z - S_zu u1) ;   u = u1 - T_m^{-1} S_uz z ,

with the coarse operator S2 = S_zz - S_zu T_c^{-1} S_uz assembled explicitly and factorised
once; T_c^{-1} is the Neumann series of order coarse_order (default 0, i.e. T_d^{-1}).  It is used as a RIGHT preconditioner, so GMRES minimises the residual of
the exact equations S x = b.  All components are sparse products or block-diagonal inverses
with exact sector zeros, so they preserve the invariant subspace of the problem.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .spectral_blocks import SectorBlockInverse


def _split_tiers(labels, blk):
    tiers = np.array([sum(l) for l in labels])
    n = int(tiers.max())
    ex = lambda a: (a[:, None] * blk + np.arange(blk)).reshape(-1)
    keep = ex(np.flatnonzero(tiers < n)); last = ex(np.flatnonzero(tiers == n))
    kept_tiers = tiers[tiers < n]
    zmask = np.repeat(kept_tiers < n - 1, blk)
    return n, keep, last, np.flatnonzero(zmask), np.flatnonzero(~zmask)


def _block_diag_part(M, blk):
    M = sp.csr_matrix(M); c = M.tocoo()
    m = (c.row // blk) == (c.col // blk)
    return sp.csr_matrix((c.data[m], (c.row[m], c.col[m])), shape=M.shape)


def _block_inverse(M, blk, identity_first=False):
    """Inverse of the block diagonal of M; exact zeros kept (sector-wise inversion)."""
    Mb = _block_diag_part(M, blk)
    if identity_first:
        Mb = Mb.tolil(); Mb[:blk, :blk] = sp.identity(blk); Mb = Mb.tocsr()
    return SectorBlockInverse(Mb, blk).M


class ReducedSystem:
    """Exact single-tier reduction S of a HEOM generator L (trace condition in row 0)."""

    def __init__(self, L, labels, d, trace_mode="replace", Dinv=None):
        """trace_mode: "replace" puts the trace functional in place of row 0 (two-level
        investigation); "add" adds it to row 0, E = e0 tau^T (second-elimination
        investigation, as HEOMTierElimination.jl).  Both have the same exact solution.
        Dinv: optional callable/operator applying D^{-1} (default: zero-preserving sector
        inverse, formed explicitly)."""
        t0 = time.perf_counter()
        if trace_mode not in ("replace", "add"):
            raise ValueError(trace_mode)
        self.trace_mode = trace_mode
        self.d = d; self.blk = blk = d * d; self.L = L = sp.csr_matrix(L)
        self.n, self.keep, self.last, self.iz, self.iu = _split_tiers(labels, blk)
        self.A = L[self.keep][:, self.keep].tocsr()
        self.B = L[self.keep][:, self.last].tocsr()
        self.C = L[self.last][:, self.keep].tocsr()
        self.Dinv = SectorBlockInverse(L[self.last][:, self.last], blk).M if Dinv is None else Dinv
        self.tr = np.array([i * d + i for i in range(d)])
        A0 = self.A.tolil()
        if trace_mode == "replace":
            A0[0, :] = 0; A0[0, self.tr] = 1.0
            B0 = self.B.tolil(); B0[0, :] = 0; self.B0 = B0.tocsr()
        else:
            for i in self.tr:
                A0[0, i] = A0[0, i] + 1.0
            self.B0 = self.B
        self.A0 = A0.tocsr()
        self.size = self.A.shape[0]
        self.setup_s = time.perf_counter() - t0

    def matvec(self, x):
        return self.A0 @ x - self.B0 @ (self.Dinv @ (self.C @ x))

    def op(self):
        return spla.LinearOperator((self.size,) * 2, matvec=self.matvec, dtype=complex)

    def rhs(self):
        b = np.zeros(self.size, complex); b[0] = 1.0; return b

    def reconstruct(self, x):
        y = np.zeros(self.L.shape[0], complex); y[self.keep] = x
        y[self.last] = -(self.Dinv @ (self.C @ x)); return y

    def explicit(self):
        return (self.A0 - self.B0 @ self.Dinv @ self.C).tocsr()


class TwoLevelPreconditioner:
    """Right preconditioner P ~ S^{-1} (see module docstring); order = Neumann order m."""

    def __init__(self, R: ReducedSystem, order: int = 1, coarse_order: int = 0):
        t0 = time.perf_counter()
        self.R = R; self.m = order; blk = R.blk
        iz, iu = R.iz, R.iu
        S0 = R.A0
        # explicit pieces of S that do not involve the deepest tier
        self.Szz = S0[iz][:, iz].tocsr(); self.Szu = S0[iz][:, iu].tocsr()
        self.Suz = S0[iu][:, iz].tocsr()
        self.Auu = S0[iu][:, iu].tocsr()
        self.Bu = R.B0[iu].tocsr(); self.Cu = R.C[:, iu].tocsr()
        # block diagonal of T = A_uu - B_u D^-1 C_u (only the block diagonal is formed)
        BDC = self.Bu @ R.Dinv @ self.Cu
        self.Td = (_block_diag_part(self.Auu, blk) - _block_diag_part(BDC, blk)).tocsr()
        self.Tdinv = _block_inverse(self.Td, blk)
        # coarse operator S2 = S_zz - S_zu T_c^{-1} S_uz with T_c^{-1} the Neumann series of
        # order coarse_order (0: T_d^{-1}; 1: T_d^{-1} + G T_d^{-1}, needs T_off explicitly)
        self.coarse_order = coarse_order
        W = self.Tdinv @ self.Suz
        Y = W
        if coarse_order >= 1:
            Toff = (self.Auu - BDC - self.Td).tocsr()
            for _ in range(coarse_order):
                W = -(self.Tdinv @ (Toff @ W)); Y = Y + W
            del Toff
        del BDC
        S2 = (self.Szz - self.Szu @ Y).tocsc()
        self.coarse = spla.splu(S2)
        self.coarse_size = S2.shape[0]; self.coarse_lu_nnz = int(self.coarse.L.nnz + self.coarse.U.nnz)
        self.setup_s = time.perf_counter() - t0

    def T(self, v):
        return self.Auu @ v - self.Bu @ (self.R.Dinv @ (self.Cu @ v))

    def Tm_inv(self, r):
        y = self.Tdinv @ r; w = y
        for _ in range(self.m):
            w = -(self.Tdinv @ (self.T(w) - self.Td @ w))       # G w
            y = y + w
        return y

    def apply(self, r):
        R = self.R
        rz, ru = r[R.iz], r[R.iu]
        u1 = self.Tm_inv(ru)
        z = self.coarse.solve(rz - self.Szu @ u1)
        u = u1 - self.Tm_inv(self.Suz @ z)
        out = np.empty_like(r); out[R.iz] = z; out[R.iu] = u
        return out

    def op(self):
        return spla.LinearOperator((self.R.size,) * 2, matvec=self.apply, dtype=complex)


def residual_correction(Aop, b, P, rtol=1e-12, atol=1e-14, maxiter=200):
    """Stationary residual correction x <- x + P (b - A x), started from x = P b.

    With P the two-level preconditioner of orders (m, m) this is the "approximate second
    elimination + refinement" of the second-elimination investigation: x_1 = P b is the
    approximate second elimination itself.  Stops on the same criterion as gmres_right,
    ||b - A x||_2 <= max(rtol ||b||_2, atol).  Returns x, steps, info (0 = converged), history."""
    Pf = P if callable(P) else (lambda v: P @ v)
    tol = max(rtol * np.linalg.norm(b), atol)
    x = Pf(b); r = b - Aop @ x; hist = [float(np.linalg.norm(r))]; k = 1
    while hist[-1] > tol and k < maxiter:
        x = x + Pf(r); r = b - Aop @ x; hist.append(float(np.linalg.norm(r))); k += 1
        if not np.isfinite(hist[-1]) or hist[-1] > 1e6 * hist[0]:
            break
    return x, k, int(hist[-1] > tol), hist


def block_jacobi(M, blk):
    """Block-Jacobi preconditioner (inverse of local blocks; identity for rho_0)."""
    return _block_inverse(M, blk, identity_first=True)


def gmres_right(Aop, b, P=None, rtol=1e-12, atol=1e-14, restart=100, maxiter=200):
    """GMRES on A P y = b, x = P y: right preconditioning, residual of the exact system."""
    n = b.size
    if P is None:
        op = Aop
    else:
        Pf = P if callable(P) else (lambda v: P @ v)
        op = spla.LinearOperator((n, n), matvec=lambda v: Aop @ Pf(v), dtype=complex)
    its = [0]
    y, info = spla.gmres(op, b, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter,
                         callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
    x = y if P is None else (P(y) if callable(P) else P @ y)
    return x, its[0], info
