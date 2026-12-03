"""Charge-compressed fermionic HEOM: assembly and stationary solve without the full hierarchy.

Conserved charges
-----------------
If the system Hamiltonian H commutes with a charge (diagonal in the given basis, e.g. the
particle number of each spin or orbital in a Fock basis) and every coupling operator Q
changes it by a fixed amount, then the entry <a|rho_j|b> of ADO j can be non-zero only if

    c(a) - c(b) = Delta(j) = sum_{k in j} s_k delta(Q_k),      s_k = -1 ("+"), +1 ("-"),

for every such charge c.  The sector Delta(0) = 0 of the auxiliary-density-operator space is
invariant under the HEOM generator and contains the stationary state, so the problem can be
solved on these entries alone.  Whole ADOs vanish when no entry satisfies the condition.

The charges are found automatically: unknown state charges c(a) and shifts delta(Q) must
satisfy c(a) = c(b) for every off-diagonal element of H and c(a) - c(b) = delta(Q) for every
element of Q.  The null space of this linear system spans all U(1) charges that are diagonal
in the given basis; with none, the method reduces to the uncompressed hierarchy.

Assembly
--------
The generator is built directly in the compressed space with the conventions of QuTiP's
``HEOMSolver`` (fermionic exponents, ``odd_parity`` included), so the compressed matrix equals
QuTiP's generator restricted to the non-zero entries.  ADOs are ordered by tier, so the
deepest tier is a contiguous suffix.  Nothing of size (number of ADOs) x d^2 is formed.

Solve
-----
The deepest tier is eliminated exactly (Schur complement, block-diagonal inverse per ADO) and
the reduced system is solved by right-preconditioned GMRES with the two-level (0, 0)
preconditioner of ``two_level.py``, whose coarse level (tiers 0..n-2) is factorised directly.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import null_space

__all__ = ["FermionicExponent", "exponents_from_qutip", "charge_gradings",
           "CompressedHierarchy", "CompressedReducedSystem", "CompressedTwoLevel",
           "steady_state_compressed"]

_TOL = 1e-12          # structural zero threshold for H and Q elements
_KEY_TOL = 1e-6       # resolution of charge values when grouping ADOs


@dataclass(frozen=True)
class FermionicExponent:
    """One fermionic bath exponent c_k e^{-v_k t} with coupling operator Q.

    type: "+" or "-"; partner: absolute index of the sigma-bar exponent (QuTiP's
    k + sigma_bar_k_offset)."""
    type: str
    Q: np.ndarray
    ck: complex
    vk: complex
    partner: int


def exponents_from_qutip(baths):
    """Exponents of QuTiP fermionic baths, in the order HEOMSolver uses."""
    from qutip.solver.heom import BathExponent
    plus = BathExponent.types["+"]; minus = BathExponent.types["-"]
    out, k = [], 0
    for bath in baths:
        for e in bath.exponents:
            if e.type not in (plus, minus):
                raise ValueError("only fermionic (+/-) exponents are supported")
            out.append(FermionicExponent("+" if e.type == plus else "-",
                                         np.asarray(e.Q.full(), complex), complex(e.ck),
                                         complex(e.vk), k + int(e.sigma_bar_k_offset)))
            k += 1
    return out


def charge_gradings(H, Qs, tol=_TOL):
    """U(1) charges diagonal in the given basis.

    Returns (C, delta, op_of): C is (d, g), the charges of the basis states; delta is
    (n_ops, g), the shift of each distinct coupling operator; op_of[k] indexes Qs[k] into
    the distinct operators.  g = 0 means no conserved charge was found."""
    H = np.asarray(H); d = H.shape[0]
    uniq, op_of = [], []
    for Q in Qs:
        for i, U in enumerate(uniq):
            if U.shape == Q.shape and np.array_equal(U, Q):
                op_of.append(i); break
        else:
            uniq.append(np.asarray(Q)); op_of.append(len(uniq) - 1)
    m = d + len(uniq)
    rows = []
    for a, b in zip(*np.nonzero(np.abs(H) > tol)):
        if a != b:
            r = np.zeros(m); r[a] += 1; r[b] -= 1; rows.append(r)
    for q, Q in enumerate(uniq):
        for a, b in zip(*np.nonzero(np.abs(Q) > tol)):
            r = np.zeros(m); r[a] += 1; r[b] -= 1; r[d + q] -= 1; rows.append(r)
    M = np.unique(np.array(rows), axis=0) if rows else np.zeros((1, m))
    N = null_space(M)
    v0 = np.r_[np.ones(d), np.zeros(len(uniq))] / np.sqrt(d)       # trivial constant charge
    N = N - np.outer(v0, v0 @ N)
    if N.shape[1]:
        u, s, _ = np.linalg.svd(N, full_matrices=False)
        N = u[:, s > 1e-8]
    return N[:d], N[d:], np.array(op_of)


def _batched_block_inverse(M, starts, sizes):
    """Inverse of a block-diagonal matrix whose blocks are contiguous ranges; csr result.
    Exact zeros of the inverse are dropped."""
    M = sp.csr_matrix(M); rows, cols, vals = [], [], []
    for s in np.unique(sizes):
        if s == 0:
            continue
        st = starts[sizes == s]
        loc = np.arange(s)
        r = (st[:, None, None] + loc[None, :, None]) + 0 * loc[None, None, :]
        c = (st[:, None, None] + loc[None, None, :]) + 0 * loc[None, :, None]
        blocks = np.asarray(M[r.reshape(-1), c.reshape(-1)]).reshape(len(st), s, s)
        inv = np.linalg.inv(blocks)
        rows.append(r.reshape(-1)); cols.append(c.reshape(-1)); vals.append(inv.reshape(-1))
    r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals); nz = v != 0
    out = sp.csr_matrix((v[nz], (r[nz], c[nz])), shape=M.shape)
    out.sort_indices()
    return out


class CompressedHierarchy:
    """Fermionic HEOM hierarchy restricted to its charge-allowed entries.

    Unknowns are ordered by tier; ``Nk`` of them belong to tiers 0..n-1 and the rest to the
    deepest tier n.  The generator is stored as the blocks
        L = [[A, B],     A: tiers < n,  B: tier n-1 <- tier n,
             [C, D]]     C: tier n <- tier n-1,  D: block diagonal (one block per ADO),
    with D kept implicitly as the class Liouvillians minus sum_k v_k.

    Attributes: members (n_ado, depth) exponent indices padded with K, tier, cls (charge
    class of each ADO), size/offset (number and position of its unknowns), class_idx[c]
    (allowed column-stacked indices i = b*d + a of a d x d ADO), class_L[c] (the system
    Liouvillian on those entries), vsum (sum of v_k over each ADO's exponents)."""

    def __init__(self, H, exponents, max_depth, *, odd_parity=False, gradings=None):
        t0 = time.perf_counter()
        H = np.asarray(H, complex); d = H.shape[0]; self.d = d
        self.exponents = exponents; K = len(exponents); self.K = K
        self.max_depth = n = int(max_depth); self.odd_parity = int(bool(odd_parity))
        if n < 1:
            raise ValueError("max_depth must be >= 1")
        if K > 62:
            raise NotImplementedError("more than 62 exponents")
        Qs = [e.Q for e in exponents]
        C, delta, op_of = charge_gradings(H, Qs) if gradings is None else gradings
        self.n_charges = C.shape[1]
        sgn = np.array([-1.0 if e.type == "+" else 1.0 for e in exponents])
        shift = np.vstack([sgn[:, None] * delta[op_of], np.zeros((1, C.shape[1]))])  # row K: pad

        # ADOs, tier by tier, members sorted ascending (as QuTiP's labels)
        mem = [np.full((1, n), K, np.int8)]
        for t in range(1, n + 1):
            c = np.fromiter((x for cmb in combinations(range(K), t) for x in cmb), np.int8)
            c = c.reshape(-1, t)
            mem.append(np.hstack([c, np.full((c.shape[0], n - t), K, np.int8)]))
        members = np.vstack(mem); del mem
        tier = (members < K).sum(1).astype(np.int8)

        # charge classes and allowed entries
        a = np.tile(np.arange(d), d); b = np.repeat(np.arange(d), d)  # i = b*d + a
        if C.shape[1]:
            keys = np.round(shift[members].sum(1) / _KEY_TOL).astype(np.int64)
            ukeys, cls = np.unique(keys, axis=0, return_inverse=True); del keys
            cls = cls.reshape(-1)
            cd = C[a] - C[b]
            class_idx = [np.flatnonzero(np.all(np.abs(cd - k * _KEY_TOL) < 10 * _KEY_TOL, 1))
                         for k in ukeys]
        else:
            cls = np.zeros(len(members), np.int64); class_idx = [np.arange(d * d)]
        csize = np.array([len(i) for i in class_idx])
        keep = csize[cls] > 0                                       # drop identically zero ADOs
        self.n_ado_total = len(members)
        self.members = members[keep]; self.tier = tier[keep]; self.cls = cls[keep].astype(np.int32)
        del members, tier, cls
        self.class_idx = class_idx
        self.size = csize[self.cls]
        self.offset = np.r_[0, np.cumsum(self.size)[:-1]]
        self.N = int(self.size.sum())
        self.Nk = int(self.size[self.tier < n].sum())
        vk = np.r_[[e.vk for e in exponents], 0.0]
        self.vsum = vk[self.members].sum(1)
        self.class_L = [-1j * (self._pre(H, c, c) - self._post(H, c, c))
                        for c in range(len(class_idx))]
        self._assemble()
        self.assembly_s = time.perf_counter() - t0

    # --- helpers -------------------------------------------------------------------------
    def _keys(self):
        """Integer keys of ADOs (bitmask of members) for parent lookup."""
        m = self.members.astype(np.int64)
        return np.where(m < self.K, np.left_shift(np.int64(1), np.minimum(m, 62)), 0).sum(1)

    def _ab(self, c):
        i = self.class_idx[c]; return i % self.d, i // self.d

    def _pre(self, X, cr, cc):
        """spre(X) restricted to rows of class cr and columns of class cc (dense)."""
        ar, br = self._ab(cr); ac, bc = self._ab(cc)
        return X[ar[:, None], ac[None, :]] * (br[:, None] == bc[None, :])

    def _post(self, X, cr, cc):
        ar, br = self._ab(cr); ac, bc = self._ab(cc)
        return X[bc[None, :], br[:, None]] * (ar[:, None] == ac[None, :])

    def _assemble(self):
        K, odd, n, Nk = self.K, self.odd_parity, self.max_depth, self.Nk
        ex = self.exponents; ck = np.array([e.ck for e in ex])
        quad = {"A": ([], [], []), "B": ([], [], []), "C": ([], [], [])}
        shifts = {"A": (0, 0), "B": (0, Nk), "C": (Nk, 0)}

        def emit(q, rows_ado, cols_ado, blocks):
            """blocks: (n_pairs, sr, sc) dense; emit the union pattern of non-zeros."""
            pat = np.any(blocks != 0, axis=0)
            lr, lc = np.nonzero(pat)
            if lr.size == 0:
                return
            r0, c0 = shifts[q]; R, Cc, V = quad[q]
            R.append(((self.offset[rows_ado] - r0)[:, None] + lr[None, :]).astype(np.int32).reshape(-1))
            Cc.append(((self.offset[cols_ado] - c0)[:, None] + lc[None, :]).astype(np.int32).reshape(-1))
            V.append(blocks[:, lr, lc].reshape(-1))

        # diagonal blocks of tiers < n: L_sys - sum_k v_k (tier n is kept implicit)
        for c in range(len(self.class_idx)):
            ados = np.flatnonzero((self.cls == c) & (self.tier < n))
            if ados.size == 0:
                continue
            Ls = self.class_L[c]
            blocks = Ls[None] - self.vsum[ados][:, None, None] * np.eye(Ls.shape[0])[None]
            emit("A", ados, ados, blocks)

        # couplings between child j and parent p = j - e_k
        keys = self._keys(); order = np.argsort(keys); skeys = keys[order]
        Qd = [np.asarray(e.Q, complex) for e in ex]; Qdag = [q.conj().T for q in Qd]
        ncls = len(self.class_idx)
        for t in range(1, n + 1):
            child = np.flatnonzero(self.tier == t)
            if child.size == 0:
                continue
            for s in range(t):
                k = self.members[child, s].astype(np.int64)
                pk = keys[child] - np.left_shift(np.int64(1), k)
                pos = np.minimum(np.searchsorted(skeys, pk), len(skeys) - 1)
                ok = skeys[pos] == pk                         # parent stored (non-zero ADO)
                j = child[ok]; p = order[pos[ok]]; k = k[ok]
                if j.size == 0:
                    continue
                sign2 = (-1.0) ** (s + odd)
                sign1_j = (-1.0) ** (t + 1 - odd)              # row ADO j (prev)
                sign1_p = (-1.0) ** (t - 1 + 1 - odd)          # row ADO p (next)
                qp, qn = ("C", "B") if t == n else ("A", "A")
                grp = k * ncls + self.cls[p]
                o = np.argsort(grp, kind="stable"); grp_s = grp[o]
                for g in np.split(o, np.flatnonzero(np.diff(grp_s)) + 1):
                    kk = int(k[g[0]]); cp = int(self.cls[p[g[0]]]); cj = int(self.cls[j[g[0]]])
                    e = ex[kk]
                    X = Qdag[kk] if e.type == "+" else Qd[kk]     # prev: rho_j <- rho_p
                    Y = Qd[kk] if e.type == "+" else Qdag[kk]     # next: rho_p <- rho_j
                    blk = (-1j * sign2 * ck[kk]) * self._pre(X, cj, cp) + \
                        (1j * sign2 * sign1_j * np.conj(ck[e.partner])) * self._post(X, cj, cp)
                    emit(qp, j[g], p[g], np.broadcast_to(blk, (g.size,) + blk.shape))
                    blk = (-1j * sign2) * (self._pre(Y, cp, cj) + sign1_p * self._post(Y, cp, cj))
                    emit(qn, p[g], j[g], np.broadcast_to(blk, (g.size,) + blk.shape))
        del keys, skeys, order
        shapes = {"A": (Nk, Nk), "B": (Nk, self.N - Nk), "C": (self.N - Nk, Nk)}
        for q in ("C", "B", "A"):
            R, Cc, V = quad.pop(q)
            if R:
                r = np.concatenate(R); R.clear(); c = np.concatenate(Cc); Cc.clear()
                v = np.concatenate(V); V.clear()
            else:
                r = c = np.zeros(0, np.int32); v = np.zeros(0, complex)
            M = sp.csr_matrix((v, (r, c)), shape=shapes[q]); del r, c, v
            M.sum_duplicates(); M.eliminate_zeros(); M.sort_indices()
            setattr(self, q, M)

    def deepest_inverse(self):
        """D^{-1} (csr, deepest-tier indices), batched per charge class."""
        n, Nk = self.max_depth, self.Nk
        rows, cols, vals = [], [], []
        for c in range(len(self.class_idx)):
            ados = np.flatnonzero((self.cls == c) & (self.tier == n))
            if ados.size == 0:
                continue
            Ls = self.class_L[c]; s = Ls.shape[0]
            inv = np.linalg.inv(Ls[None] - self.vsum[ados][:, None, None] * np.eye(s)[None])
            st = (self.offset[ados] - Nk)[:, None, None]; loc = np.arange(s)
            rows.append((st + loc[None, :, None] + 0 * loc[None, None, :]).astype(np.int32).reshape(-1))
            cols.append((st + loc[None, None, :] + 0 * loc[None, :, None]).astype(np.int32).reshape(-1))
            vals.append(inv.reshape(-1))
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals); nz = v != 0
        M = sp.csr_matrix((v[nz], (r[nz], c[nz])), shape=(self.N - Nk,) * 2); M.sort_indices()
        return M

    def generator(self):
        """Full compressed generator (for checks; not needed by the solver)."""
        n, Nk = self.max_depth, self.Nk
        blocks = []
        for i in np.flatnonzero(self.tier == n):
            Ls = self.class_L[self.cls[i]]
            blocks.append(sp.csr_matrix(Ls - self.vsum[i] * np.eye(Ls.shape[0])))
        D = sp.block_diag(blocks, format="csr") if blocks else sp.csr_matrix((0, 0))
        return sp.bmat([[self.A, self.B], [self.C, D]], format="csr")

    # --- user-facing ---------------------------------------------------------------------
    def ado(self, y, label):
        """Dense d x d ADO with the given exponent indices (iterable) from a compressed y."""
        lab = np.full(self.max_depth, self.K, np.int64); m = sorted(label)
        lab[:len(m)] = m
        hit = np.flatnonzero(np.all(self.members == lab, 1))
        out = np.zeros(self.d * self.d, complex)
        if hit.size:
            i = hit[0]; out[self.class_idx[self.cls[i]]] = y[self.offset[i]:self.offset[i] + self.size[i]]
        return out.reshape(self.d, self.d, order="F")

    def rho(self, y):
        return self.ado(y, ())

    def labels(self):
        """Occupation-number labels (as QuTiP's HierarchyADOs.labels) of the stored ADOs."""
        occ = np.zeros((len(self.members), self.K + 1), np.int8)
        np.put_along_axis(occ, self.members.astype(np.int64), 1, axis=1)
        return [tuple(int(v) for v in r) for r in occ[:, :self.K]]


class CompressedReducedSystem:
    """Exact elimination of the deepest tier of a CompressedHierarchy.

    S x = A x - B D^{-1} C x, except row 0 (entry (0,0) of rho_0), which is the trace
    condition Tr rho_0 = 1."""

    def __init__(self, h: CompressedHierarchy):
        t0 = time.perf_counter()
        self.h = h; self.size = h.Nk
        self.A, self.B, self.C = h.A, h.B, h.C
        self.Dinv = h.deepest_inverse()
        i0 = h.class_idx[h.cls[0]]; self.tr = np.flatnonzero(i0 % h.d == i0 // h.d)
        self.setup_s = time.perf_counter() - t0

    def matvec(self, x):
        y = self.A @ x - self.B @ (self.Dinv @ (self.C @ x))
        y[0] = x[self.tr].sum()
        return y

    def op(self):
        return spla.LinearOperator((self.size,) * 2, matvec=self.matvec, dtype=complex)

    def rhs(self):
        b = np.zeros(self.size, complex); b[0] = 1.0; return b

    def reconstruct(self, x):
        return np.concatenate([x, -(self.Dinv @ (self.C @ x))])

    def explicit(self):
        S = (self.A - self.B @ self.Dinv @ self.C).tolil()
        S[0, :] = 0
        for t in self.tr:
            S[0, t] = 1.0
        return S.tocsr()


class CompressedTwoLevel:
    """Two-level (0, 0) right preconditioner for CompressedReducedSystem.

    u = tier n-1 (its block diagonal T_d inverted ADO by ADO), z = tiers 0..n-2 (coarse
    operator S2 = S_zz - S_zu T_d^{-1} S_uz factorised by LU, dense when small since its
    factors fill in almost completely).  With n = 1 there is
    no coarse level and the (small) reduced system is factorised directly."""

    def __init__(self, R: CompressedReducedSystem, chunk=2000, dense_coarse_max=2500):
        t0 = time.perf_counter()
        h = R.h; n = h.max_depth; self.R = R
        Nz = int(h.size[h.tier < n - 1].sum()); self.Nz = Nz
        if Nz == 0:
            self.direct = spla.splu(R.explicit().tocsc()); self.coarse_size = R.size
            self.setup_s = time.perf_counter() - t0
            return
        self.direct = None
        A = R.A
        # B and C only touch tier n-1, so S_zz, S_zu, S_uz are blocks of A (row 0 = trace)
        Szz = A[:Nz, :Nz].tolil(); Szz[0, :] = 0
        for t in R.tr:
            Szz[0, t] = 1.0
        Szu = A[:Nz, Nz:].tolil(); Szu[0, :] = 0
        self.Szu = Szu.tocsr(); self.Suz = A[Nz:, :Nz].tocsr()
        # block diagonal of T = A_uu - B_u D^{-1} C_u, product formed in row chunks
        u_ado = np.flatnonzero(h.tier == n - 1)
        st = h.offset[u_ado] - Nz; sz = h.size[u_ado]
        gid = np.repeat(np.arange(u_ado.size), sz)
        # B has non-zero rows only in tier n-1 and C non-zero columns only there, so both
        # are used in place (no copies); the product is formed row chunk by row chunk
        Auu = A[Nz:, Nz:].tocoo()
        m = gid[Auu.row] == gid[Auu.col]
        rows, cols, vals = [Auu.row[m]], [Auu.col[m]], [Auu.data[m]]; del Auu
        for r0 in range(0, R.size - Nz, chunk):
            P = ((R.B[Nz + r0:Nz + r0 + chunk] @ R.Dinv) @ R.C).tocoo()
            m = P.col >= Nz
            r = P.row[m] + r0; c = P.col[m] - Nz; v = P.data[m]; del P
            m = gid[r] == gid[c]
            rows.append(r[m]); cols.append(c[m]); vals.append(-v[m])
        Nu = R.size - Nz
        Td = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(Nu, Nu))
        self.Tdinv = _batched_block_inverse(Td, st, sz); del Td
        S2 = Szz.tocsr() - self.Szu @ (self.Tdinv @ self.Suz)
        self.coarse_size = S2.shape[0]
        if self.coarse_size <= dense_coarse_max:     # the coarse LU fills in almost completely
            S2 = S2.toarray(order="F")             # lu_factor overwrites it in place
            self.lu = _DenseLU(S2)
        else:
            self.lu = spla.splu(S2.tocsc(), permc_spec="MMD_AT_PLUS_A")
        del S2
        self.setup_s = time.perf_counter() - t0

    def apply(self, r):
        if self.direct is not None:
            return self.direct.solve(r)
        Nz = self.Nz; rz, ru = r[:Nz], r[Nz:]
        u1 = self.Tdinv @ ru
        z = self.lu.solve(rz - self.Szu @ u1)
        return np.concatenate([z, u1 - self.Tdinv @ (self.Suz @ z)])


class _DenseLU:
    def __init__(self, M):
        from scipy.linalg import lu_factor
        self.f = lu_factor(M, overwrite_a=True, check_finite=False)

    def solve(self, b):
        from scipy.linalg import lu_solve
        return lu_solve(self.f, b, check_finite=False)


def _gmres_right(A, b, P, rtol, atol, restart, maxiter):
    n = b.size; its = [0]
    op = spla.LinearOperator((n, n), matvec=lambda v: A @ P(v), dtype=complex)
    y, info = spla.gmres(op, b, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter,
                         callback=lambda _: its.__setitem__(0, its[0] + 1),
                         callback_type="pr_norm")
    return P(y), its[0], info


def steady_state_compressed(H, exponents, max_depth, *, odd_parity=False, rtol=1e-12,
                            atol=1e-14, restart=30, maxiter=50):
    """Stationary state of a fermionic HEOM on its charge-allowed entries.

    H: system Hamiltonian (d x d array, in a basis where the conserved charges are
    diagonal, e.g. Fock); exponents: list of FermionicExponent (see baths.py, which needs
    no QuTiP, or exponents_from_qutip).
    Returns (rho, info); info["hierarchy"] and info["y"] give access to all ADOs via
    info["hierarchy"].ado(info["y"], label)."""
    t0 = time.perf_counter()
    h = CompressedHierarchy(H, exponents, max_depth, odd_parity=odd_parity)
    t1 = time.perf_counter()
    R = CompressedReducedSystem(h); P = CompressedTwoLevel(R)
    t2 = time.perf_counter()
    A = R.op(); b = R.rhs()
    x, its, flag = _gmres_right(A, b, P.apply, rtol, atol, restart, maxiter)
    y = R.reconstruct(x)
    t3 = time.perf_counter()
    res = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
    info = dict(iterations=its, converged=flag == 0, residual=res,
                unknowns_full=h.N, nnz=h.A.nnz + h.B.nnz + h.C.nnz, unknowns_solved=R.size, coarse_size=P.coarse_size,
                n_ado=len(h.members), n_ado_total=h.n_ado_total, n_charges=h.n_charges,
                assembly_s=t1 - t0, setup_s=t2 - t1, solve_s=t3 - t2, y=y, hierarchy=h)
    return h.rho(y), info
