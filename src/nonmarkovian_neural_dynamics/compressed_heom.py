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
from math import comb

import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import null_space

from ._parallel import pmv, pmap as _pmap

__all__ = ["FermionicExponent", "BosonicExponent", "bosonic_partners", "exponents_from_qutip",
           "charge_gradings",
           "CompressedHierarchy", "CompressedReducedSystem", "CompressedTwoLevel",
           "ConjugateReducedSystem", "ConjugateTwoLevel", "conjugation_applies",
           "MultilevelCoarse",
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


@dataclass(frozen=True)
class BosonicExponent:
    """One bosonic bath exponent with coupling operator Q, in QuTiP's convention:
    type "R" (real part of the correlation function, coefficient ck), "I" (imaginary
    part, ck) or "RI" (both, ck for the real and ck2 for the imaginary part).  partner:
    index of the exponent with conjugate rate and coefficients (found automatically
    when None)."""
    type: str
    Q: np.ndarray
    ck: complex
    vk: complex
    ck2: complex = 0.0
    partner: int = None


def exponents_from_qutip(baths):
    """Exponents of QuTiP baths (fermionic, bosonic or both), in HEOMSolver's order."""
    from qutip.solver.heom import BathExponent
    T = BathExponent.types
    if not isinstance(baths, (list, tuple)):
        baths = [baths]
    out, k = [], 0
    for bath in baths:
        for e in bath.exponents:
            Q = np.asarray(e.Q.full(), complex)
            if e.type in (T["+"], T["-"]):
                out.append(FermionicExponent("+" if e.type == T["+"] else "-", Q, complex(e.ck),
                                             complex(e.vk), k + int(e.sigma_bar_k_offset)))
            elif e.type in (T.R, T.I, T.RI):
                if e.dim is not None:
                    raise NotImplementedError("bosonic exponents with a cut-off dimension")
                name = "R" if e.type == T.R else ("I" if e.type == T.I else "RI")
                out.append(BosonicExponent(name, Q, complex(e.ck), complex(e.vk),
                                           complex(e.ck2) if e.ck2 is not None else 0.0))
            else:
                raise ValueError(f"unsupported exponent type {e.type}")
            k += 1
    return out


def _bosonic_mask(exponents):
    """True for the bosonic exponents (fermionic and bosonic exponents may be mixed)."""
    return np.array([isinstance(e, BosonicExponent) for e in exponents], bool)


def _is_bosonic(exponents):
    """True if every exponent is bosonic."""
    return bool(len(exponents)) and bool(_bosonic_mask(exponents).all())


def bosonic_partners(exponents, tol=1e-12):
    """Partner of each exponent, or None if some bosonic exponent has none.  Fermionic
    exponents keep their given partner; a bosonic exponent is paired with a bosonic one of
    the same type and Q, conjugate rate and coefficients (self-partners preferred)."""
    K = len(exponents); out = []
    close = lambda a, b: abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    for k, e in enumerate(exponents):
        if e.partner is not None:
            out.append(e.partner); continue
        cands = [j for j, f in enumerate(exponents)
                 if isinstance(f, BosonicExponent) and f.type == e.type
                 and np.array_equal(f.Q, e.Q) and close(f.vk, np.conj(e.vk))
                 and close(f.ck, np.conj(e.ck)) and close(f.ck2, np.conj(e.ck2))]
        if not cands:
            return None
        out.append(k if k in cands else cands[0])
    if any(out[out[k]] != k for k in range(K)):
        return None
    return out


def charge_gradings(H, Qs, tol=_TOL, zero_shift=False):
    """U(1) charges diagonal in the given basis.

    Returns (C, delta, op_of): C is (d, g), the charges of the basis states; delta is
    (n_ops, g), the shift of each distinct coupling operator; op_of[k] indexes Qs[k] into
    the distinct operators.  g = 0 means no conserved charge was found.  zero_shift (bool,
    or one bool per entry of Qs): those coupling operators must conserve the charges
    (bosonic exponents, whose couplings act through commutators and anticommutators with
    the same Q in both directions)."""
    H = np.asarray(H); d = H.shape[0]
    zs = np.broadcast_to(np.asarray(zero_shift, bool), (len(Qs),))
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
        if any(z for z, o in zip(zs, op_of) if o == q):
            r = np.zeros(m); r[d + q] = 1.0; rows.append(r)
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


def conjugation_applies(H, exponents, max_depth, odd_parity=False, tol=1e-12):
    """True if rho_nbar = c(n) rho_n^dagger is a symmetry of the hierarchy generator.

    H Hermitian and odd_parity off; every fermionic exponent's partner is fermionic, of
    the opposite type, with the same coupling operator and the conjugate rate (the
    coefficients need not be related); every bosonic exponent has a Hermitian Q and a
    partner of the same type and Q with conjugate rate and coefficients
    (bosonic_partners).  c(n) depends on the fermionic members only (1 for purely bosonic
    hierarchies).  Folding needs at least two tiers (max_depth >= 2)."""
    if odd_parity or max_depth < 2:
        return False
    H = np.asarray(H)
    herm = lambda X: np.allclose(X, np.conj(X).T, atol=tol * max(1.0, np.abs(X).max()))
    if not herm(H):
        return False
    isb = _bosonic_mask(exponents)
    if isb.any():
        if not all(herm(np.asarray(e.Q)) for e, b in zip(exponents, isb) if b):
            return False
        if bosonic_partners(exponents) is None:
            return False
    K = len(exponents)
    for k, e in enumerate(exponents):
        if isb[k]:
            continue
        p = e.partner
        if not 0 <= p < K or isb[p]:
            return False
        if not 0 <= p < K or exponents[p].partner != k or exponents[p].type == e.type:
            return False
        if not np.array_equal(np.asarray(exponents[p].Q), np.asarray(e.Q)):
            return False
        if abs(exponents[p].vk - np.conj(e.vk)) > tol * max(1.0, abs(e.vk)):
            return False
    return True


def _real_to_pq(R):
    """(P, Q) with P x + Q conj(x) equal to the real map R on interleaved (Re, Im)."""
    R11, R12, R21, R22 = R[0::2, 0::2], R[0::2, 1::2], R[1::2, 0::2], R[1::2, 1::2]
    return 0.5 * (R11 + R22 + 1j * (R21 - R12)), 0.5 * (R11 - R22 + 1j * (R21 + R12))


def _pq_to_real(P, Q):
    """Real sparse matrix, interleaved (Re, Im), of the real-linear map x -> P x + Q conj(x)."""
    P = sp.coo_matrix(P); Q = sp.coo_matrix(Q)
    rows, cols, vals = [], [], []
    for M, sq in ((P, 1.0), (Q, -1.0)):          # Q x^*: [[Re q, Im q], [Im q, -Re q]]
        r, c, a, b = M.row, M.col, M.data.real, M.data.imag
        rows += [2 * r, 2 * r, 2 * r + 1, 2 * r + 1]
        cols += [2 * c, 2 * c + 1, 2 * c, 2 * c + 1]
        vals += [a, -sq * b, b, sq * a]
    shape = (2 * P.shape[0], 2 * P.shape[1])
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=shape)
    M.sum_duplicates(); M.eliminate_zeros(); return M


def _rl(P, Q, x):
    return pmv(P, x) + pmv(Q, np.conj(x))


class CompressedHierarchy:
    """HEOM hierarchy (fermionic, bosonic or mixed baths) restricted to its
    charge-allowed entries.

    Unknowns are ordered by tier; ``Nk`` of them belong to tiers 0..n-1 and the rest to the
    deepest tier n.  The generator is stored as the blocks
        L = [[A, B],     A: tiers < n,  B: tier n-1 <- tier n,
             [C, D]]     C: tier n <- tier n-1,  D: block diagonal (one block per ADO),
    with D kept implicitly as the class Liouvillians minus sum_k v_k.

    Attributes: members (n_ado, depth) exponent indices padded with K, tier, cls (charge
    class of each ADO), size/offset (number and position of its unknowns), class_idx[c]
    (allowed column-stacked indices i = b*d + a of a d x d ADO), class_L[c] (the system
    Liouvillian on those entries), vsum (sum of v_k over each ADO's exponents)."""

    def __init__(self, H, exponents, max_depth, *, odd_parity=False, gradings=None,
                 conjugation=None, keep_plan=False, max_depth_f=None, max_depth_b=None):
        """max_depth: limit on the total number of bath excitations of an ADO (QuTiP's
        convention).  max_depth_f, max_depth_b: optional separate limits on its fermionic and
        bosonic excitations, applied together with max_depth (None: max_depth alone).
        conjugation: use the Hermitian-conjugate symmetry rho_nbar = c(n) rho_n^dagger to
        store one ADO of each conjugate pair (None: whenever it holds, see
        conjugation_applies; True: require it; False: never)."""
        t0 = time.perf_counter()
        H = np.asarray(H, complex); d = H.shape[0]; self.d = d
        self.exponents = exponents; K = len(exponents); self.K = K
        self.max_depth = n = int(max_depth); self.odd_parity = int(bool(odd_parity))
        if n < 1:
            raise ValueError("max_depth must be >= 1")
        if K > 62:
            raise NotImplementedError("more than 62 exponents")
        isb = _bosonic_mask(exponents); self._isb = np.r_[isb, False]; self._anyb = bool(isb.any())
        self.bosonic = bool(isb.all()); self.mixed = bool(isb.any() and not isb.all())
        part = bosonic_partners(exponents) if isb.any() else [e.partner for e in exponents]
        self._part_ok = part is not None
        part = [e.partner if e.partner is not None else k for k, e in enumerate(exponents)] \
            if part is None else part
        self._part = np.r_[part, K].astype(np.int64)
        Qs = [e.Q for e in exponents]
        C, delta, op_of = charge_gradings(H, Qs, zero_shift=isb) if gradings is None else gradings
        self.n_charges = C.shape[1]
        if self.bosonic and self.n_charges:
            warnings.warn("a bosonic hierarchy with a conserved charge has no unique stationary "
                          "state; the solution returned is the one in the sector of the "
                          "reference state", RuntimeWarning, stacklevel=2)
        sgn = np.array([1.0 if b else (-1.0 if e.type == "+" else 1.0)
                        for e, b in zip(exponents, isb)])
        shift = np.vstack([sgn[:, None] * delta[op_of], np.zeros((1, C.shape[1]))])  # row K: pad

        # ADOs, tier by tier.  An ADO is a set of fermionic exponents and a multiset of
        # bosonic ones; members are its exponent indices sorted ascending (bosonic ones
        # repeated by occupation) and padded with K.  Within tier t, ADOs with tb bosonic
        # members form a block, ordered by the colexicographic rank of the fermionic set
        # (major) and of the bosonic multiset (minor), both in the local numbering of their
        # kind (combinatorial number system): rank_f = sum_i C(f_i, i + 1) and
        # rank_b = sum_i C(b_i + i, i + 1).  index = off[t, tb] + rank_f * Cb[tb] + rank_b,
        # so the position of any ADO follows from its members.
        fidx = np.flatnonzero(~isb); bidx = np.flatnonzero(isb); Kf, Kb = fidx.size, bidx.size
        # separate limits; the total depth is cut to what they allow, so that the deepest
        # tier (eliminated exactly by the solvers) is never empty
        for name, v in (("max_depth_f", max_depth_f), ("max_depth_b", max_depth_b)):
            if v is not None and int(v) < 0:
                raise ValueError(f"{name} must be >= 0")
        Nf = min(Kf, n if max_depth_f is None else int(max_depth_f))
        Nb = (n if max_depth_b is None else int(max_depth_b)) if Kb else 0
        n = min(n, Nf + Nb)
        if n < 1:
            raise ValueError("the depth limits leave no tier above the reduced density matrix")
        self.max_depth = n; self.max_depth_f = min(Nf, n); self.max_depth_b = min(Nb, n)
        loc = np.zeros(K + 1, np.int64); loc[fidx] = np.arange(Kf); loc[bidx] = np.arange(Kb)
        self._loc = loc
        Mb = Kb + n - 1 if Kb else 0
        Mx = max(Kf, Mb, 1)
        Bn = np.array([[comb(m_, j_) for j_ in range(n + 2)] for m_ in range(Mx + 1)], np.int64)
        self._binom = Bn

        def colex_sets(M, tmax):
            """t-subsets of range(M(t)) in colexicographic order, t = 0..tmax.  Each list is
            built from the previous one, which must cover range(M(t) - 1), as M(t - 1) does
            for M(t) = const (sets) and for M(t) = Kb + t - 1 (multisets, stars and bars)."""
            out = [np.zeros((1, 0), np.int16)]; prev = out[0]
            for t in range(1, tmax + 1):
                parts = [np.hstack([prev[:comb(m_, t - 1)],
                                    np.full((comb(m_, t - 1), 1), m_, np.int16)])
                         for m_ in range(t - 1, M(t))]
                prev = np.vstack(parts) if parts else np.zeros((0, t), np.int16)
                out.append(prev)
            return out
        SF = colex_sets(lambda t: Kf, min(n, Kf, Nf))
        SB = colex_sets(lambda t: Kb + t - 1, min(n, Nb)) if Kb else [np.zeros((1, 0), np.int16)]
        Cf = np.array([comb(Kf, t) for t in range(n + 1)], np.int64)
        Cb = np.array([1] + [comb(Kb + t - 1, t) if Kb else 0 for t in range(1, n + 1)], np.int64)
        self._Cb = Cb
        off = np.zeros((n + 1, n + 1), np.int64); pos = 0; mem = []
        for t in range(n + 1):
            for tb in range(t + 1):
                off[t, tb] = pos; tf = t - tb
                nf, nb = int(Cf[tf]), int(Cb[tb])
                if nf == 0 or nb == 0 or tf > Nf or tb > Nb:
                    continue
                F = fidx[SF[tf]] if tf else np.zeros((1, 0), np.int64)
                B = bidx[SB[tb] - np.arange(tb)] if tb else np.zeros((1, 0), np.int64)
                rows = np.hstack([np.repeat(F, nb, 0), np.tile(B, (nf, 1))])
                if tf and tb:
                    rows.sort(axis=1)
                mem.append(np.hstack([rows.astype(np.int8), np.full((nf * nb, n - t), K, np.int8)]))
                pos += nf * nb
        del SF, SB
        self._off = off
        members = np.vstack(mem); del mem
        tier = (members < K).sum(1).astype(np.int8)

        # charge classes and allowed entries
        a = np.tile(np.arange(d), d); b = np.repeat(np.arange(d), d)  # i = b*d + a
        if C.shape[1]:
            keys = np.round(shift[members].sum(1) / _KEY_TOL).astype(np.int64)
            code = np.zeros(len(members), np.int64)
            for col in range(keys.shape[1]):               # mixed radix over the charges
                u, inv = np.unique(keys[:, col], return_inverse=True)
                code = code * len(u) + inv.reshape(-1)
            _, first, cls = np.unique(code, return_index=True, return_inverse=True)
            ukeys = keys[first]; del keys, code
            self._class_keys = ukeys
            cls = cls.reshape(-1)
            cd = C[a] - C[b]
            class_idx = [np.flatnonzero(np.all(np.abs(cd - k * _KEY_TOL) < 10 * _KEY_TOL, 1))
                         for k in ukeys]
        else:
            cls = np.zeros(len(members), np.int64); class_idx = [np.arange(d * d)]
            self._class_keys = None
        csize = np.array([len(i) for i in class_idx])
        keep = csize[cls] > 0                                       # drop identically zero ADOs
        self.n_ado_total = len(members)
        self.members = members[keep]; self.tier = tier[keep]; self.cls = cls[keep].astype(np.int32)
        self._full2kept = np.full(len(members), -1, np.int64)
        self._full2kept[np.flatnonzero(keep)] = np.arange(int(keep.sum()))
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
        ok = conjugation_applies(H, exponents, n, odd_parity) and self._part_ok
        if conjugation and not ok:
            raise ValueError("the conjugate-pair symmetry does not hold for this model")
        self.folded = bool(ok if conjugation is None else conjugation)
        self.keep_plan = bool(keep_plan); self._H = H
        self._Hpat = np.abs(H) > _TOL
        if self.folded:
            self._build_conjugation()
        self._assemble()
        self.assembly_s = time.perf_counter() - t0

    # --- helpers -------------------------------------------------------------------------
    def _index_sorted(self, m, t):
        """Stored index (-1 if identically zero) of the ADOs with sorted members m (rows,
        padded with K) and tiers t."""
        m = np.asarray(m, np.int64)
        valid = m < self.K
        if not self._anyb:                                  # fermionic exponents only
            i = np.arange(1, m.shape[1] + 1)
            rank = (self._binom[np.where(valid, m, 0), i[None, :]] * valid).sum(1)
            return self._full2kept[self._off[t, 0] + rank]
        bm = self._isb[m] & valid; fm = valid & ~bm
        lm = self._loc[m]; Bn = self._binom
        i_f = np.cumsum(fm, 1); i_b = np.cumsum(bm, 1)          # position + 1 within kind
        rf = (Bn[np.where(fm, lm, 0), np.where(fm, i_f, 0)] * fm).sum(1)
        rb = (Bn[np.where(bm, lm + i_b - 1, 0), np.where(bm, i_b, 0)] * bm).sum(1)
        tb = bm.sum(1)
        return self._full2kept[self._off[t, tb] + rf * self._Cb[tb] + rb]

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
        fold = self.folded
        names = [q + t for q in "ABC" for t in ("PQ" if fold else ("",))]
        quad = {q: ([], [], []) for q in names}
        keep = self.keep_plan
        plan = {q: dict(kind=[], k=[], u1=[], u2=[], li=[], isd=[], ado=[], f=[]) for q in names}
        if keep:
            sz = [len(i) for i in self.class_idx]
            self._Loff = np.r_[0, np.cumsum(np.square(sz))].astype(np.int64)
        Nkc = self.Nk_c if fold else Nk
        shifts = {"A": (0, 0), "B": (0, Nkc), "C": (Nkc, 0)}

        def record(q, sel, info, f):
            """Value recipe of the emitted entries (keep_plan): 0 constant, 1 previous-tier
            coupling u1 c_k + u2 conj(c_kbar), 2 diagonal-block entry; f = folding factor."""
            P = plan[q]; kind = info[0]; m = int(sel.sum()) if sel.dtype == bool else sel.size
            P["kind"].append(np.full(m, kind, np.int8))
            if kind == 1:
                P["k"].append(np.full(m, info[1], np.int16))
                P["u1"].append(info[2][sel] * f); P["u2"].append(info[3][sel] * f)
            elif kind == 2:
                P["li"].append(info[1][sel]); P["isd"].append(info[2][sel])
                P["ado"].append(info[3][sel]); P["f"].append(np.broadcast_to(f, (m,)).astype(np.int8))

        def emit(q, rows_ado, cols_ado, blocks, how=(0,)):
            """blocks: (n_pairs, sr, sc) dense; emit the union pattern of non-zeros.
            Folded: only rows of canonical entries; columns of the other member of a
            conjugate pair go to the Q block (conjugated unknown) with the factor c(n).
            how: (0,) constant, (1, k, U1, U2) previous-tier coupling, (2, class) diagonal."""
            if fold:
                kp = self.canon_ado[rows_ado]
                if not kp.all():
                    rows_ado = rows_ado[kp]; cols_ado = cols_ado[kp]; blocks = blocks[kp]
                if rows_ado.size == 0:
                    return
            pat = np.any(blocks != 0, axis=0)
            lr, lc = np.nonzero(pat)
            if lr.size == 0:
                return
            V = blocks[:, lr, lc].reshape(-1)
            info = None
            if keep:
                npair = rows_ado.size
                if how[0] == 2:
                    s_ = len(self.class_idx[how[1]])
                    info = (2, np.tile(self._Loff[how[1]] + lr * s_ + lc, npair),
                            np.tile(lr == lc, npair), np.repeat(rows_ado, lr.size).astype(np.int32))
                else:
                    info = (0,)
            finish(q, rows_ado, cols_ado, lr, lc, V, info)

        def emit_pair(q, rows_ado, cols_ado, pre, post, c1, c2, plan1=None):
            """Pair-dependent combination c1 pre + c2 post of two templates (one exponent,
            one pair of classes); plan1 = (k, u1 coefficients, u2 coefficients) for the
            previous-tier couplings, whose values depend on the bath coefficients."""
            if fold:
                kp = self.canon_ado[rows_ado]
                if not kp.all():
                    rows_ado = rows_ado[kp]; cols_ado = cols_ado[kp]; c1 = c1[kp]; c2 = c2[kp]
                    if plan1 is not None:
                        plan1 = (plan1[0],) + tuple(v[kp] for v in plan1[1:])
                if rows_ado.size == 0:
                    return
            lr, lc = np.nonzero((pre != 0) | (post != 0))
            if lr.size == 0:
                return
            a_, b_ = pre[lr, lc], post[lr, lc]
            V = (c1[:, None] * a_[None, :] + c2[:, None] * b_[None, :]).reshape(-1)
            info = None
            if keep:
                info = (0,) if plan1 is None else \
                    (1, plan1[0],
                     (plan1[1][:, None] * a_[None, :] + plan1[2][:, None] * b_[None, :]).reshape(-1),
                     (plan1[3][:, None] * a_[None, :] + plan1[4][:, None] * b_[None, :]).reshape(-1))
            finish(q, rows_ado, cols_ado, lr, lc, V, info)

        def finish(q, rows_ado, cols_ado, lr, lc, V, info):
            r0, c0 = shifts[q]
            R = (self.offset[rows_ado][:, None] + lr[None, :]).reshape(-1)
            C = (self.offset[cols_ado][:, None] + lc[None, :]).reshape(-1)
            if not fold:
                quad[q][0].append((R - r0).astype(np.int32)); quad[q][1].append((C - c0).astype(np.int32))
                quad[q][2].append(V)
                if keep:
                    record(q, np.ones(V.size, bool), info, 1)
                return
            rm = self.rowmap[R]; k = rm >= 0
            rm = rm[k]; C = C[k]; V = V[k]
            if keep and info[0]:
                info = (info[0],) + tuple(a[k] if isinstance(a, np.ndarray) else a for a in info[1:])
            cm = self.colmap[C]; cj = self.cconj[C]
            for t, sel in (("P", ~cj), ("Q", cj)):
                if sel.any():
                    f = 1 if t == "P" else self.cfac[C[sel]]
                    v = V[sel] if t == "P" else V[sel] * f
                    quad[q + t][0].append((rm[sel] - r0).astype(np.int32))
                    quad[q + t][1].append((cm[sel] - c0).astype(np.int32))
                    quad[q + t][2].append(v)
                    if keep:
                        record(q + t, sel, info, f)

        # diagonal blocks of tiers < n: L_sys - sum_k v_k (tier n is kept implicit)
        for c in range(len(self.class_idx)):
            ados = np.flatnonzero((self.cls == c) & (self.tier < n))
            if ados.size == 0:
                continue
            Ls = self.class_L[c]
            blocks = Ls[None] - self.vsum[ados][:, None, None] * np.eye(Ls.shape[0])[None]
            emit("A", ados, ados, blocks, (2, c))

        # couplings between child j and parent p = j - e_k, all tiers at once, grouped by
        # (exponent, parent class); signs depend on the pair through its tier and position
        Qd = [np.asarray(e.Q, complex) for e in ex]; Qdag = [q.conj().T for q in Qd]
        ncls = len(self.class_idx)
        isbK = self._isb
        J, Pp, Kk, S_, T_, TF = self._coupling_pairs()
        grp = Kk.astype(np.int64) * ncls + self.cls[Pp]
        o = np.argsort(grp, kind="stable"); cuts = np.flatnonzero(np.diff(grp[o])) + 1; del grp
        groups = np.split(o, cuts); del o
        sgn = lambda v: 1.0 - 2.0 * (v % 2)
        coef2 = self._coef2(ex)
        Ntot = self.Nc if fold else self.N
        shapes = {"A": (Nkc, Nkc), "B": (Nkc, Ntot - Nkc), "C": (Ntot - Nkc, Nkc)}
        self._plan = {}

        def finalize(letter):
            """Convert the entries of one matrix (A, B or C, both parts when folded) to CSR
            and free them, so that only one matrix is held as coordinate lists at a time."""
            for q in [nm for nm in names if nm[0] == letter]:
                R, Cc, V = quad.pop(q)
                if R:
                    r = np.concatenate(R); R.clear(); c = np.concatenate(Cc); Cc.clear()
                    v = np.concatenate(V); V.clear()
                else:
                    r = c = np.zeros(0, np.int32); v = np.zeros(0, complex)
                shape = shapes[q[0]]
                if not keep:
                    M = sp.csr_matrix((v, (r, c)), shape=shape); del r, c, v
                    M.sum_duplicates(); M.eliminate_zeros(); M.sort_indices()
                    setattr(self, q, M); continue
                # keep_plan: CSR built by hand so that every stored entry has one recipe
                order = np.lexsort((c, r))
                rs, cs = r[order], c[order]
                if rs.size > 1 and np.any((rs[1:] == rs[:-1]) & (cs[1:] == cs[:-1])):
                    raise RuntimeError("duplicate entries: value plan not applicable")
                indptr = np.r_[0, np.cumsum(np.bincount(rs, minlength=shape[0]))]
                M = sp.csr_matrix((v[order], cs, indptr), shape=shape)
                inv = np.empty_like(order); inv[order] = np.arange(order.size)
                P = plan[q]
                kind = np.concatenate(P["kind"]) if P["kind"] else np.zeros(0, np.int8)
                pl = dict(pos1=inv[kind == 1].astype(np.int64), pos2=inv[kind == 2].astype(np.int64))
                pl["k"] = np.concatenate(P["k"]) if P["k"] else np.zeros(0, np.int16)
                pl["u1"] = np.concatenate(P["u1"]) if P["u1"] else np.zeros(0, complex)
                pl["u2"] = np.concatenate(P["u2"]) if P["u2"] else np.zeros(0, complex)
                for key in ("li", "isd", "ado", "f"):
                    pl[key] = np.concatenate(P[key]) if P[key] else np.zeros(0)
                self._plan[q] = pl; plan.pop(q)
                setattr(self, q, M)

        # one pass over the groups per target matrix: A (tiers < n, with the diagonal blocks
        # emitted above), then C (tier n rows), then B (tier n columns)
        for letter in ("A", "C", "B"):
            for g in groups:
                kk = int(Kk[g[0]]); cp = int(self.cls[Pp[g[0]]]); cj = int(self.cls[J[g[0]]])
                deep = T_[g] == n
                sel = ~deep if letter == "A" else deep
                if not sel.any():
                    continue
                e = ex[kk]; eb = bool(isbK[kk])
                if eb:
                    X = Y = Qd[kk]
                else:
                    X = Qdag[kk] if e.type == "+" else Qd[kk]     # prev: rho_j <- rho_p
                    Y = Qd[kk] if e.type == "+" else Qdag[kk]     # next: rho_p <- rho_j
                gs = g[sel]
                Sg = S_[gs].astype(np.int64); z = np.zeros(gs.size)
                Fg = TF[gs].astype(np.int64)                 # fermionic tier of the child
                if eb:
                    # prev: n_k [ -i c_k (Q. - .Q) (R, RI) or c_k (Q. + .Q) (I) + c2_k (Q. + .Q) (RI) ]
                    nk = Sg.astype(float)
                    a1, b1 = ((nk + 0j, nk + 0j) if e.type == "I" else (-1j * nk, 1j * nk))
                    a2, b2 = ((nk + 0j, nk + 0j) if e.type == "RI" else (z + 0j, z + 0j))
                    n1 = np.full(gs.size, -1j); n2 = np.full(gs.size, 1j)   # next: -i [Q, .]
                else:
                    s2 = sgn(Sg + odd)
                    a1, b1 = -1j * s2, z + 0j
                    a2, b2 = z + 0j, 1j * s2 * sgn(Fg + 1 - odd)
                    n1 = -1j * s2; n2 = -1j * s2 * sgn(Fg - odd)            # row ADO p (next)
                jj, pp = J[gs], Pp[gs]
                if letter in ("A", "C"):                     # prev: rho_j <- rho_p
                    c1 = a1 * ck[kk] + a2 * coef2[kk]; c2 = b1 * ck[kk] + b2 * coef2[kk]
                    emit_pair(letter, jj, pp, self._pre(X, cj, cp), self._post(X, cj, cp), c1, c2,
                              (kk, a1, b1, a2, b2))
                if letter in ("A", "B"):                     # next: rho_p <- rho_j
                    emit_pair(letter, pp, jj, self._pre(Y, cp, cj), self._post(Y, cp, cj), n1, n2)
            finalize(letter)
        del J, Pp, Kk, S_, T_, TF, groups

    def _coupling_pairs(self):
        """All (child j, parent p = j - e_k) pairs: arrays J, P, K (exponent), S (fermionic:
        fermionic members of j before k; bosonic: occupation n_k), T (tier of j), F
        (fermionic tier of j).  A separate method, so that the large per-tier work arrays
        are freed before the couplings are emitted."""
        n = self.max_depth
        isbK = self._isb; Js, Ps, Ks, Ss, Ts, Fs = [], [], [], [], [], []
        Bn = self._binom; loc = self._loc; Cb = self._Cb; off = self._off
        for t in range(1, n + 1):
            child = np.flatnonzero(self.tier == t)
            if child.size == 0:
                continue
            m = self.members[child].astype(np.int64)[:, :t]
            bm = isbK[m]; fm = ~bm; lm = loc[m]; anyb = bool(bm.any())
            pf = np.cumsum(fm, 1) - fm; pb = np.cumsum(bm, 1) - bm   # position within kind
            nf_before = pf
            tf = fm.sum(1); tb = bm.sum(1)
            # rank contributions of each member in place (A) and moved one position down (B)
            if anyb:
                lf_ = np.where(fm, lm, 0); lb_ = np.where(bm, lm + pb, 0)
                A = np.where(fm, Bn[lf_, pf + 1], Bn[lb_, np.where(bm, pb + 1, 0)])
                Bsh = np.where(fm, Bn[lf_, pf], Bn[np.maximum(lb_ - 1, 0), np.where(bm, pb, 0)])
                Af = A * fm; Ab = A * bm; Bf = Bsh * fm; Bb = Bsh * bm
                rb_all = Ab.sum(1); cAb = np.cumsum(Ab, 1) - Ab
                sBb = np.cumsum(Bb[:, ::-1], 1)[:, ::-1] - Bb
            else:                                              # fermionic members only
                Af = Bn[lm, pf + 1]; Bf = Bn[lm, pf]
            rf_all = Af.sum(1)
            cAf = np.cumsum(Af, 1) - Af                                  # sums before s
            sBf = np.cumsum(Bf[:, ::-1], 1)[:, ::-1] - Bf                # sums after s
            if anyb:
                # members are sorted, so equal exponents form runs; the occupation n_k of
                # the member at position s is s - (start of its run) + 1
                pos = np.arange(t)
                new = np.ones_like(bm); new[:, 1:] = m[:, 1:] != m[:, :-1]
                run0 = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
                occ_all = pos - run0 + 1
            for s_ in range(t):
                if anyb:
                    # one removal per distinct bosonic exponent (its last occurrence)
                    sel = np.flatnonzero(~bm[:, s_] | (m[:, s_] != m[:, s_ + 1])) \
                        if s_ + 1 < t else np.arange(len(m))
                    kcol = m[sel, s_]; isb_s = bm[sel, s_]
                    rf = np.where(isb_s, rf_all[sel], cAf[sel, s_] + sBf[sel, s_])
                    rb = np.where(isb_s, cAb[sel, s_] + sBb[sel, s_], rb_all[sel])
                    tbp = tb[sel] - isb_s
                    p = self._full2kept[off[t - 1, tbp] + rf * Cb[tbp] + rb]
                    ok = p >= 0                                           # parent not zero
                    # fermionic: fermionic members before k (sign); bosonic: occupation n_k
                    so = sel[ok]
                    tag = np.where(isb_s[ok], occ_all[so, s_], nf_before[so, s_])
                else:
                    kcol = m[:, s_]
                    p = self._full2kept[off[t - 1, 0] + cAf[:, s_] + sBf[:, s_]]
                    ok = p >= 0
                    so = np.flatnonzero(ok); tag = nf_before[so, s_]
                Js.append(child[so].astype(np.int32)); Ps.append(p[ok].astype(np.int32))
                Ks.append(kcol[ok].astype(np.int16))
                Ss.append(tag.astype(np.int8)); Ts.append(np.full(len(so), t, np.int8))
                Fs.append(tf[so].astype(np.int8))
        cat = lambda L, dt: np.concatenate(L) if L else np.zeros(0, dt)
        return (cat(Js, np.int32), cat(Ps, np.int32), cat(Ks, np.int16), cat(Ss, np.int8),
                cat(Ts, np.int8), cat(Fs, np.int8))

    def _coef2(self, ex):
        """Second coefficient of each exponent in the previous-tier coupling: conj(c of the
        partner) for fermionic exponents, ck2 for bosonic ones."""
        return np.array([e.ck2 if isinstance(e, BosonicExponent) else np.conj(ex[e.partner].ck)
                         for e in ex], complex)

    def compatible(self, H, exponents):
        """True if (H, exponents) has the structure of this hierarchy: same exponent types,
        partners and coupling operators, same off-diagonal pattern of H, and the same
        applicability of the conjugate-pair folding."""
        if len(exponents) != self.K:
            return False
        for a, b in zip(exponents, self.exponents):
            if type(a) is not type(b) or a.type != b.type or a.partner != b.partner \
                    or not np.array_equal(a.Q, b.Q):
                return False
        if self._isb[:-1].any() and self.folded:
            part = bosonic_partners(exponents)
            if part is None or not np.array_equal(np.r_[part, self.K], self._part):
                return False
        H = np.asarray(H)
        if H.shape != self._Hpat.shape or not np.array_equal(np.abs(H) > _TOL, self._Hpat):
            return False
        return conjugation_applies(H, exponents, self.max_depth, self.odd_parity) == self.folded \
            or not self.folded

    def update(self, H=None, exponents=None):
        """Refresh the values for new parameters with the same structure (keep_plan=True):
        coefficients and rates of the exponents and/or entries of H.  The ADOs, classes,
        conjugate pairs and sparsity patterns are reused."""
        if not self.keep_plan:
            raise RuntimeError("update() needs keep_plan=True")
        H = self._H if H is None else np.asarray(H, complex)
        exponents = self.exponents if exponents is None else exponents
        if not self.compatible(H, exponents):
            raise ValueError("incompatible structure: build a new hierarchy")
        self.exponents = exponents; self._H = H
        vk = np.r_[[e.vk for e in exponents], 0.0]
        self.vsum = vk[self.members].sum(1)
        self.class_L = [-1j * (self._pre(H, c, c) - self._post(H, c, c))
                        for c in range(len(self.class_idx))]
        Lflat = np.concatenate([L.ravel() for L in self.class_L])
        ck = np.array([e.ck for e in exponents]); c2 = self._coef2(exponents)
        for q, pl in self._plan.items():
            M = getattr(self, q)
            if pl["pos1"].size:
                k = pl["k"].astype(np.int64)
                M.data[pl["pos1"]] = pl["u1"] * ck[k] + pl["u2"] * c2[k]
            if pl["pos2"].size:
                li = pl["li"].astype(np.int64); ado = pl["ado"].astype(np.int64)
                M.data[pl["pos2"]] = (Lflat[li] - pl["isd"] * self.vsum[ado]) * pl["f"]

    def _build_conjugation(self):
        """Partner of every ADO and entry under rho_nbar = c(n) rho_n^dagger, with
        c(n) = (-1)^(n(n-1)/2 + inv(n)), and the canonical numbering of the entries (one of
        each conjugate pair, in global order, so that tiers stay contiguous)."""
        K, d, n = self.K, self.d, self.max_depth
        part = self._part
        m = self.members.astype(np.int64); pm = part[m]
        pado = self._index_sorted(np.sort(pm, axis=1), self.tier.astype(np.int64))
        if np.any(pado < 0):
            raise RuntimeError("conjugate partner of a stored ADO is missing")
        # c(n) from the fermionic members only (bosonic ones: rho_nbar = rho_n^dagger);
        # with bosons present, the fermionic members are moved to the first max_depth_f
        # columns first, so that the inversion count costs max_depth_f^2 passes, not n^2
        fm = (m < K) & ~self._isb[m]
        if self._anyb:
            nf = self.max_depth_f
            o = np.argsort(~fm, axis=1, kind="stable")[:, :nf]
            pm = np.take_along_axis(pm, o, 1); fm = np.take_along_axis(fm, o, 1); del o
        else:
            nf = n
        inv = np.zeros(len(m), np.int64)
        for i in range(nf):
            for j in range(i + 1, nf):
                inv += (pm[:, i] > pm[:, j]) & fm[:, i] & fm[:, j]
        t = fm.sum(1).astype(np.int64)
        fac = np.where((t * (t - 1) // 2 + inv) % 2 == 0, 1, -1).astype(np.int8)
        del m, pm, inv, fm
        ncls = len(self.class_idx)
        if self._class_keys is None:
            pcls = np.zeros(1, np.int64)
        else:
            look = {tuple(k): i for i, k in enumerate(self._class_keys.tolist())}
            pcls = np.array([look[tuple((-k).tolist())] for k in self._class_keys])
        if not np.array_equal(pcls[self.cls], self.cls[pado]):
            raise RuntimeError("inconsistent charge classes of conjugate partners")
        emap = []
        for c in range(ncls):
            v = self.class_idx[c]; w = v // d + d * (v % d)
            q = np.searchsorted(self.class_idx[pcls[c]], w); emap.append(q)
        emoff = np.r_[0, np.cumsum([len(e) for e in emap])]; emflat = np.concatenate(emap)
        nado = len(self.members)
        ado_of = np.repeat(np.arange(nado), self.size)
        loc = np.arange(self.N) - self.offset[ado_of]
        ploc = emflat[emoff[self.cls[ado_of]] + loc]
        gp = self.offset[pado[ado_of]] + ploc
        canon = (ado_of < pado[ado_of]) | ((ado_of == pado[ado_of]) & (loc <= ploc))
        cidx = np.cumsum(canon) - 1
        self.canon_ado = np.arange(nado) <= pado
        self.rowmap = np.where(canon, cidx, -1).astype(np.int32)
        self.colmap = np.where(canon, cidx, cidx[gp]).astype(np.int32)
        self.cconj = ~canon
        self.cfac = fac[ado_of]
        selfe = canon & (gp == np.arange(self.N))
        self.self_idx = cidx[selfe].astype(np.int64); self.self_sign = fac[ado_of[selfe]]
        self.Nc = int(canon.sum()); self.Nk_c = int(canon[:self.Nk].sum())
        self._ccount = np.r_[0, np.cumsum(canon)].astype(np.int64)
        self.pado = pado; self.adofac = fac; self.emap = emap
        # canonical entries of each canonical ADO (contiguous in the canonical numbering)
        ca = np.flatnonzero(self.canon_ado)
        self.cado = ca
        self.cstart = self._ccount[self.offset[ca]]
        self.csize = self._ccount[self.offset[ca] + self.size[ca]] - self.cstart

    def _self_block_pq(self, i, M):
        """(P, Q) on the canonical entries of the self-conjugate ADO i for the real-linear
        map y -> M^{-1} y restricted to symmetric ADOs (redundant components -> 0)."""
        c = int(self.adofac[i]); em = np.asarray(self.emap[self.cls[i]]); s_ = len(em)
        T = np.flatnonzero(np.arange(s_) <= em); mi = len(T)
        pair = em[T] != T
        # real parameters: (Re, Im) for pairs; Re (c = 1) or Im (c = -1) for self entries
        pa = np.concatenate([np.repeat(np.flatnonzero(pair), 2), np.flatnonzero(~pair)])
        pc = np.concatenate([np.tile([0, 1], int(pair.sum())),
                             np.full(int((~pair).sum()), 0 if c == 1 else 1)])
        o = np.lexsort((pc, pa)); pa, pc = pa[o], pc[o]; r = pa.size
        z = np.where(pc == 0, 1.0, 1j)
        E = np.zeros((s_, r), complex)
        E[T[pa], np.arange(r)] += z
        pr = pair[pa]
        E[em[T[pa[pr]]], np.flatnonzero(pr)] += c * np.conj(z[pr])
        W = (M @ E)[T[pa]]
        Rr = np.where(pc[:, None] == 0, W.real, W.imag)
        Ri = np.linalg.inv(Rr)
        Rf = np.zeros((2 * mi, 2 * mi)); pidx = 2 * pa + pc
        Rf[np.ix_(pidx, pidx)] = Ri
        return _real_to_pq(Rf)

    def deepest_inverse_folded(self):
        """D^{-1} on the canonical deepest-tier entries as a real-linear pair (DP, DQ)."""
        n, Nkc = self.max_depth, self.Nk_c
        Nd = self.Nc - Nkc
        Pr, Pc, Pv, Qr, Qc, Qv = [], [], [], [], [], []
        deep = self.cado[self.tier[self.cado] == n]
        selfa = deep[self.pado[deep] == deep]
        pair = deep[self.pado[deep] != deep]
        cpos = {a: k for k, a in enumerate(self.cado.tolist())}
        for c in range(len(self.class_idx)):
            ados = pair[self.cls[pair] == c]
            if ados.size == 0:
                continue
            Ls = self.class_L[c]; s = Ls.shape[0]
            inv = np.linalg.inv(Ls[None] - self.vsum[ados][:, None, None] * np.eye(s)[None])
            st = (self._ccount[self.offset[ados]] - Nkc)[:, None, None]; loc = np.arange(s)
            Pr.append((st + loc[None, :, None] + 0 * loc[None, None, :]).reshape(-1))
            Pc.append((st + loc[None, None, :] + 0 * loc[None, :, None]).reshape(-1))
            Pv.append(inv.reshape(-1))
        for i in selfa.tolist():
            Ls = self.class_L[self.cls[i]]
            P, Q = self._self_block_pq(i, Ls - self.vsum[i] * np.eye(Ls.shape[0]))
            st = self._ccount[self.offset[i]] - Nkc; mi = P.shape[0]
            rr, cc = np.meshgrid(np.arange(mi), np.arange(mi), indexing="ij")
            Pr.append(st + rr.ravel()); Pc.append(st + cc.ravel()); Pv.append(P.ravel())
            Qr.append(st + rr.ravel()); Qc.append(st + cc.ravel()); Qv.append(Q.ravel())

        def mk(r, c, v):
            if not r:
                return sp.csr_matrix((Nd, Nd), dtype=complex)
            r = np.concatenate(r); c = np.concatenate(c); v = np.concatenate(v); nz = v != 0
            M = sp.csr_matrix((v[nz], (r[nz], c[nz])), shape=(Nd, Nd)); M.sort_indices(); return M
        return mk(Pr, Pc, Pv), mk(Qr, Qc, Qv)

    def expand(self, X):
        """Full compressed vector y (all entries) from the canonical vector X (folded)."""
        v = X[self.colmap]
        return np.where(self.cconj, self.cfac * np.conj(v), v)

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
        if self.folded:
            raise RuntimeError("generator() needs conjugation=False")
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
        rows = np.repeat(np.arange(len(self.members)), self.members.shape[1])
        np.add.at(occ, (rows, self.members.astype(np.int64).ravel()), 1)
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
        y = pmv(self.A, x) - pmv(self.B, pmv(self.Dinv, pmv(self.C, x)))
        y[0] = x[self.tr].sum()
        return y

    def op(self):
        return spla.LinearOperator((self.size,) * 2, matvec=self.matvec, dtype=complex)

    def rhs(self):
        b = np.zeros(self.size, complex); b[0] = 1.0; return b

    def reconstruct(self, x):
        return np.concatenate([x, -pmv(self.Dinv, pmv(self.C, x))])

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

    def __init__(self, R: CompressedReducedSystem, chunk=2000, dense_bytes=4 * 2 ** 20,
                 neumann_coarse=0):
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
        def chunk_blocks(r0):
            P = ((R.B[Nz + r0:Nz + r0 + chunk] @ R.Dinv) @ R.C).tocoo()
            m = P.col >= Nz
            r = P.row[m] + r0; c = P.col[m] - Nz; v = P.data[m]; del P
            m = gid[r] == gid[c]
            return r[m], c[m], -v[m]

        for r, c, v in _pmap(chunk_blocks, range(0, R.size - Nz, chunk)):
            rows.append(r); cols.append(c); vals.append(v)
        Nu = R.size - Nz
        Td = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(Nu, Nu))
        self.Tdinv = _batched_block_inverse(Td, st, sz); del Td
        S2 = [Szz.tocsr() - self.Szu @ (self.Tdinv @ self.Suz)]; del Szz
        self.coarse_size = S2[0].shape[0]
        zado = np.flatnonzero(h.tier < n - 1)
        # the coarse LU fills in almost completely: dense when small, recursive otherwise
        self.lu = MultilevelCoarse(S2, h.offset[zado], h.size[zado], h.tier[zado], dense_bytes,
                                   neumann=neumann_coarse)
        self.levels = self.lu.levels + 1
        self.setup_s = time.perf_counter() - t0

    def apply(self, r):
        if self.direct is not None:
            return self.direct.solve(r)
        Nz = self.Nz; rz, ru = r[:Nz], r[Nz:]
        u1 = pmv(self.Tdinv, ru)
        z = self.lu.solve(rz - pmv(self.Szu, u1))
        return np.concatenate([z, u1 - pmv(self.Tdinv, pmv(self.Suz, z))])


class MultilevelCoarse:
    """Approximate inverse of a tier-structured coarse operator by recursive two-level steps.

    M acts on tiers 0..m, ordered by tier, with one contiguous block per ADO (starts, sizes,
    tiers).  If M is small enough (dense factor <= dense_bytes) it is factorised densely.
    Otherwise its top tier u is approximated by its ADO-block diagonal T_d, the remaining
    tiers z get the operator M' = M_zz - M_zu T_d^{-1} M_uz, which has the same structure one
    tier lower, and M' is treated recursively.  The result is a fixed linear operator (one
    V-cycle), so the outer GMRES needs no flexible variant.  With one level it is the exact
    coarse solve of the two-level preconditioner."""

    def __init__(self, M, starts, sizes, tiers, dense_bytes=4 * 2 ** 20, level=0, neumann=0):
        # M may be handed over as a one-element list, so that this frame holds the only
        # reference and the matrix is freed as soon as its blocks have been taken
        M = sp.csr_matrix(M.pop() if isinstance(M, list) else M); n = M.shape[0]
        self.level = level; self.size = n
        item = 16 if np.iscomplexobj(M.data) else 8
        top = int(tiers.max()) if tiers.size else 0
        if n * n * item <= dense_bytes or top == 0:
            self.child = None
            self.lu = _DenseLU(M.toarray(order="F")) if n * n * item <= 4 * dense_bytes \
                else spla.splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A")
            self.levels = level + 1
            return
        u_blk = tiers == top
        nz = int(starts[u_blk].min())                       # tiers are contiguous, u is a suffix
        self.nz = nz
        Muz = M[nz:, :nz].tocsr(); Mzu = M[:nz, nz:].tocsr(); Mzz = M[:nz, :nz].tocsr()
        Muu = M[nz:, nz:].tocoo()
        ust = starts[u_blk] - nz; usz = sizes[u_blk]
        gid = np.repeat(np.arange(usz.size), usz)
        k = gid[Muu.row] == gid[Muu.col]
        Td = sp.csr_matrix((Muu.data[k], (Muu.row[k], Muu.col[k])), shape=Muu.shape)
        self.neumann = int(neumann)
        self.Muu = Muu.tocsr() if self.neumann > 0 else None; del Muu
        self.Tdinv = _batched_block_inverse(Td, ust, usz); del Td
        self.Mzu, self.Muz = Mzu, Muz
        M2 = [(Mzz - Mzu @ (self.Tdinv @ Muz)).tocsr()]; del M, Mzz
        zb = ~u_blk
        self.child = MultilevelCoarse(M2, starts[zb], sizes[zb], tiers[zb], dense_bytes, level + 1,
                                      neumann)
        self.levels = self.child.levels

    def _smooth(self, r):
        """T_d^{-1} r, or its order-m Neumann refinement towards M_uu^{-1} r (m Richardson
        steps from T_d^{-1} r)."""
        x = pmv(self.Tdinv, r)
        for _ in range(self.neumann):
            x += pmv(self.Tdinv, r - pmv(self.Muu, x))
        return x

    def solve(self, r):
        if self.child is None:
            return self.lu.solve(r)
        nz = self.nz; rz, ru = r[:nz], r[nz:]
        u1 = self._smooth(ru)
        z = self.child.solve(rz - pmv(self.Mzu, u1))
        return np.concatenate([z, u1 - self._smooth(pmv(self.Muz, z))])


class _DenseLU:
    def __init__(self, M):
        from scipy.linalg import lu_factor
        self.f = lu_factor(M, overwrite_a=True, check_finite=False)

    def solve(self, b):
        from scipy.linalg import lu_solve
        return lu_solve(self.f, b, check_finite=False)


class ConjugateReducedSystem:
    """Reduced system on the canonical entries of a folded CompressedHierarchy.

    The operator x -> A x - B D^{-1} C x is real-linear (each block is a pair P, Q acting as
    P x + Q conj(x)); it is solved in real arithmetic on interleaved (Re, Im) components.
    For a self-conjugate entry (rho_n = c rho_n^dagger with the entry on the diagonal), the
    redundant component (Im for c = 1, Re for c = -1) gets the equation 'component = 0';
    row 0 carries the trace condition and Im x_0 = 0."""

    def __init__(self, h: CompressedHierarchy):
        t0 = time.perf_counter()
        if not h.folded:
            raise ValueError("needs a folded hierarchy")
        self.h = h; self.size = h.Nk_c
        self.AP, self.AQ, self.BP, self.BQ, self.CP, self.CQ = h.AP, h.AQ, h.BP, h.BQ, h.CP, h.CQ
        self.DP, self.DQ = h.deepest_inverse_folded()
        Nk = h.Nk_c
        keep = h.self_idx < Nk
        self.s1 = h.self_idx[keep & (h.self_sign == 1)]
        self.sm = h.self_idx[keep & (h.self_sign == -1)]
        i0 = h.class_idx[h.cls[0]]; diag = np.flatnonzero(i0 % h.d == i0 // h.d)
        self.tr = h._ccount[h.offset[0] + diag]           # rho_0 diagonal (self-conjugate)
        red = np.r_[2 * self.s1 + 1, 2 * self.sm]
        self.redundant = np.sort(red)                     # real indices of 'component = 0' rows
        self.setup_s = time.perf_counter() - t0

    def cmatvec(self, x):
        w = _rl(self.DP, self.DQ, _rl(self.CP, self.CQ, x))
        z = _rl(self.AP, self.AQ, x) - _rl(self.BP, self.BQ, w)
        z[self.s1] = z[self.s1].real + 1j * x[self.s1].imag
        z[self.sm] = x[self.sm].real + 1j * z[self.sm].imag
        z[0] = x[self.tr].real.sum() + 1j * x[0].imag
        return z

    def matvec(self, v):
        return self.cmatvec(np.ascontiguousarray(v).view(complex)).view(float)

    def op(self):
        n = 2 * self.size
        return spla.LinearOperator((n, n), matvec=self.matvec, dtype=float)

    def rhs(self):
        b = np.zeros(2 * self.size); b[0] = 1.0; return b

    def reconstruct(self, v):
        """Full compressed vector y (all ADOs, all entries) from the real solution."""
        x = np.ascontiguousarray(v).view(complex)
        u = -_rl(self.DP, self.DQ, _rl(self.CP, self.CQ, x))
        return self.h.expand(np.concatenate([x, u]))


class ConjugateTwoLevel:
    """Two-level (0, 0) preconditioner for ConjugateReducedSystem, in real arithmetic:
    T_d block diagonal over the canonical ADOs of tier n-1 (real 2m x 2m blocks), dense real
    LU of the coarse operator on tiers 0..n-2."""

    def __init__(self, R: ConjugateReducedSystem, chunk=1000, dense_bytes=4 * 2 ** 20,
                 neumann_coarse=0):
        t0 = time.perf_counter()
        h = R.h; n = h.max_depth; self.R = R
        Nz = int(h._ccount[int(h.size[h.tier < n - 1].sum())]); self.Nz = Nz
        Nk = h.Nk_c; Nu = Nk - Nz
        keep = np.ones(2 * Nk); keep[R.redundant] = 0.0; keep[0] = 0.0
        Ar = _pq_to_real(R.AP, R.AQ)
        z2, k2 = 2 * Nz, 2 * Nk
        fix_z = R.redundant[R.redundant < z2]; fix_u = R.redundant[R.redundant >= z2] - z2
        Szz = sp.diags(keep[:z2]) @ Ar[:z2, :z2]
        Szz = Szz + sp.csr_matrix((np.ones(fix_z.size), (fix_z, fix_z)), shape=(z2, z2)) + \
            sp.csr_matrix((np.ones(R.tr.size), (np.zeros(R.tr.size, int), 2 * R.tr)), shape=(z2, z2))
        self.Szu = (sp.diags(keep[:z2]) @ Ar[:z2, z2:]).tocsr()
        self.Suz = (sp.diags(keep[z2:]) @ Ar[z2:, :z2]).tocsr()
        # block diagonal of T = A_uu - B_u D^{-1} C_u (real-linear), with 'component = 0' rows
        u_ado = h.cado[h.tier[h.cado] == n - 1]
        st = h._ccount[h.offset[u_ado]] - Nz
        sz = h._ccount[h.offset[u_ado] + h.size[u_ado]] - h._ccount[h.offset[u_ado]]
        gid = np.repeat(np.arange(u_ado.size), sz)
        parts = []
        Auu = Ar[z2:, z2:].tocoo(); del Ar; g2 = np.repeat(gid, 2)
        m = g2[Auu.row] == g2[Auu.col]
        parts.append(sp.csr_matrix((Auu.data[m], (Auu.row[m], Auu.col[m])), shape=(2 * Nu,) * 2))
        del Auu
        Pr, Pc, Pv, Qr, Qc, Qv = [], [], [], [], [], []
        # conj(X) @ Y = conj(X_c @ conj(Y)) is evaluated as conj(conj(X) @ Y) on the small
        # chunk factor, so no conjugated copy of D or C is formed
        cj = lambda M: M.conjugate()

        def chunk_blocks(r0):
            BP = R.BP[Nz + r0:Nz + r0 + chunk]; BQ = R.BQ[Nz + r0:Nz + r0 + chunk]
            MP = BP @ R.DP + cj(cj(BQ) @ R.DQ); MQ = BP @ R.DQ + cj(cj(BQ) @ R.DP)
            del BP, BQ
            out = []
            for TT in ((MP @ R.CP + cj(cj(MQ) @ R.CQ)).tocoo(), (MP @ R.CQ + cj(cj(MQ) @ R.CP)).tocoo()):
                k = TT.col >= Nz
                a = TT.row[k] + r0; b = TT.col[k] - Nz; v = TT.data[k]
                k = gid[a] == gid[b]
                out.append((a[k], b[k], -v[k]))
            return out

        # independent row chunks; SciPy's sparse products release the GIL (threads opt-in)
        for (pa, pb, pv), (qa, qb, qv) in _pmap(chunk_blocks, range(0, Nu, chunk)):
            Pr.append(pa); Pc.append(pb); Pv.append(pv); Qr.append(qa); Qc.append(qb); Qv.append(qv)
        mk = lambda r, c, v: sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                                           shape=(Nu, Nu))
        parts.append(_pq_to_real(mk(Pr, Pc, Pv), mk(Qr, Qc, Qv)))
        Td = (sp.diags(keep[z2:]) @ (parts[0] + parts[1])) + \
            sp.csr_matrix((np.ones(fix_u.size), (fix_u, fix_u)), shape=(2 * Nu,) * 2)
        del parts
        self.Tdinv = _batched_block_inverse(Td, 2 * st, 2 * sz); del Td
        S2 = [Szz.tocsr() - self.Szu @ (self.Tdinv @ self.Suz)]; del Szz
        self.coarse_size = S2[0].shape[0]
        za = h.cado[h.tier[h.cado] < n - 1]
        zst = 2 * (h._ccount[h.offset[za]]); zsz = 2 * (h._ccount[h.offset[za] + h.size[za]] - h._ccount[h.offset[za]])
        self.lu = MultilevelCoarse(S2, zst, zsz, h.tier[za], dense_bytes, neumann=neumann_coarse)
        self.levels = self.lu.levels + 1
        self.setup_s = time.perf_counter() - t0

    def apply(self, r):
        z2 = 2 * self.Nz; rz, ru = r[:z2], r[z2:]
        u1 = pmv(self.Tdinv, ru)
        z = self.lu.solve(rz - pmv(self.Szu, u1))
        return np.concatenate([z, u1 - pmv(self.Tdinv, pmv(self.Suz, z))])


def _gmres_right(A, b, P, rtol, atol, restart, maxiter, x0=None):
    """Right-preconditioned restarted GMRES on A x = b with x = P y; stops when
    ||b - A x||_2 <= max(rtol ||b||_2, atol).  x0: initial guess (warm start).
    Returns (x, iterations, info) with info = 0 on convergence.

    Arnoldi with classical Gram-Schmidt and one reorthogonalisation (two BLAS-2 products
    per step), Givens rotations for the small least-squares problem; at each restart the
    residual is recomputed from A, so the stopping test is on the true residual."""
    Amul = A.matvec if hasattr(A, "matvec") else (lambda v: A @ v)
    n = b.size; dt = np.result_type(b.dtype, np.float64)
    tol = max(rtol * np.linalg.norm(b), atol)
    x = np.zeros(n, dt) if x0 is None else np.array(x0, dt)
    r = b - Amul(x) if x0 is not None else b.astype(dt, copy=True)
    beta = np.linalg.norm(r)
    its = 0
    if beta <= tol:
        return x, 0, 0
    m = int(restart); cplx = np.iscomplexobj(np.zeros(0, dt))
    V = np.empty((m + 1, n), dt)                         # rows: Krylov basis
    Hm = np.zeros((m + 1, m), dt)
    cs = np.zeros(m, dt); sn = np.zeros(m, dt)
    for _cycle in range(int(maxiter)):
        V[0] = r / beta
        g = np.zeros(m + 1, dt); g[0] = beta
        k = 0
        for k in range(m):
            w = Amul(P(V[k]))
            its += 1
            Vk = V[:k + 1]
            if cplx:                                     # conj(V) w = conj(V conj(w)): no copy of V
                h = (Vk @ w.conj()).conj(); w -= h @ Vk
                h2 = (Vk @ w.conj()).conj(); w -= h2 @ Vk; h += h2
            else:
                h = Vk @ w; w -= h @ Vk
                h2 = Vk @ w; w -= h2 @ Vk; h += h2
            hn = np.linalg.norm(w)
            col = np.zeros(m + 1, dt); col[:k + 1] = h; col[k + 1] = hn
            for i in range(k):                           # apply the previous rotations
                t = cs[i] * col[i] + sn[i] * col[i + 1]
                col[i + 1] = -np.conj(sn[i]) * col[i] + cs[i] * col[i + 1]; col[i] = t
            a_, b_ = col[k], col[k + 1]
            den = np.hypot(abs(a_), abs(b_))
            if den == 0:
                cs[k], sn[k] = 1.0, 0.0
            else:
                cs[k] = abs(a_) / den
                sn[k] = (a_ / abs(a_)) * np.conj(b_) / den if abs(a_) > 0 else 1.0
            col[k] = cs[k] * a_ + sn[k] * b_; col[k + 1] = 0.0
            g[k + 1] = -np.conj(sn[k]) * g[k]; g[k] = cs[k] * g[k]
            Hm[:, k] = col
            if hn > 0 and k + 1 < m + 1:
                V[k + 1] = w / hn
            if abs(g[k + 1]) <= tol or hn == 0:
                k += 1
                break
        else:
            k = m
        # y from the triangular system, x += P (V^T y)
        y = np.linalg.solve(np.triu(Hm[:k, :k]), g[:k]) if k else np.zeros(0, dt)
        x = x + P(y @ V[:k])
        r = b - Amul(x); beta = np.linalg.norm(r)
        if beta <= tol:
            return x, its, 0
    return x, its, 1


def steady_state_compressed(H, exponents, max_depth, *, odd_parity=False, rtol=1e-12,
                            atol=1e-14, restart=60, maxiter=50, conjugation=None,
                            max_depth_f=None, max_depth_b=None):
    """Stationary state of a fermionic HEOM on its charge-allowed entries.

    H: system Hamiltonian (d x d array, in a basis where the conserved charges are
    diagonal, e.g. Fock); exponents: list of FermionicExponent (see baths.py, which needs
    no QuTiP, or exponents_from_qutip).
    Returns (rho, info); info["hierarchy"] and info["y"] give access to all ADOs via
    info["hierarchy"].ado(info["y"], label)."""
    t0 = time.perf_counter()
    h = CompressedHierarchy(H, exponents, max_depth, odd_parity=odd_parity,
                            conjugation=conjugation, max_depth_f=max_depth_f, max_depth_b=max_depth_b)
    t1 = time.perf_counter()
    if h.folded:
        R = ConjugateReducedSystem(h); P = ConjugateTwoLevel(R)
    else:
        R = CompressedReducedSystem(h); P = CompressedTwoLevel(R)
    t2 = time.perf_counter()
    A = R.op(); b = R.rhs()
    x, its, flag = _gmres_right(A, b, P.apply, rtol, atol, restart, maxiter)
    y = R.reconstruct(x)
    t3 = time.perf_counter()
    res = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
    nnz = (h.AP.nnz + h.AQ.nnz + h.BP.nnz + h.BQ.nnz + h.CP.nnz + h.CQ.nnz) if h.folded \
        else h.A.nnz + h.B.nnz + h.C.nnz
    info = dict(iterations=its, converged=flag == 0, residual=res, folded=h.folded,
                levels=getattr(P, "levels", 1),
                unknowns_full=h.N, nnz=nnz, unknowns_solved=R.size, coarse_size=P.coarse_size,
                n_ado=len(h.members), n_ado_total=h.n_ado_total, n_charges=h.n_charges,
                assembly_s=t1 - t0, setup_s=t2 - t1, solve_s=t3 - t2, y=y, hierarchy=h)
    return h.rho(y), info
