"""Constants of the multilevel error bound (paper, Theorem "Multilevel error bound").

For the multilevel preconditioner as implemented (m_l = 0, block-diagonal top tier at each
level, dense LU at the last level), on the restricted reduced system S of a hierarchy:
  q_l      Perron root of G^(l) (Theorem "Neumann approximation" with the best weights w_l,
           the Perron vector of G^(l));
  beta_l   ||T_d^-1 S_vz||, gamma_l = ||P^(l+1) S_zv||, in the weighted block maximum norms of
           the theorem (weights w_l on the top tier of level l, the weights of the lower
           levels below it, unit weights at the last level), bounded by weighted block row
           sums of the 2-norms of the ADO blocks, which keeps eps_ML an upper bound;
  beta_gamma  invariant under a rescaling of the weights of one level against the others
           (beta scales as 1/s, gamma as s), so the term of level l cannot drop much below
           q_l (1 + beta_l gamma_l) whatever the weights;
  eps_ML   the bound, and for comparison rho(I - P^(1) S) (Arnoldi) and the GMRES count.
Usage: python multilevel_constants.py CASE [DENSE_BYTES] >> out.jsonl
  CASE: anderson:NK:DEPTH | chain:LAMBDA:DEPTH"""
import json, sys, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from nonmarkovian_neural_dynamics import lorentzian_pade_baths
from nonmarkovian_neural_dynamics.compressed_heom import (CompressedHierarchy, CompressedReducedSystem,
    CompressedTwoLevel, MultilevelCoarse, _gmres_right, exponents_from_qutip)

warnings.filterwarnings("ignore")


def hierarchy(case):
    s = case.split(":")
    if s[0] == "anderson":
        nk, depth = int(s[1]), int(s[2])
        a = np.array([[0, 1], [0, 0]], complex); up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1., -1]), a)
        nu = up.T @ up; nd = dn.T @ dn; HB = 0.658211928
        H = (-0.5 / HB) * (nu + nd) + (1 / HB) * nu @ nd
        ex = lorentzian_pade_baths([dict(Q=o, gamma=0.1 / HB, W=10 / HB, mu=0.0, T=0.03 / HB, Nk=nk) for o in (up, dn)])
        return CompressedHierarchy(H, ex, depth, conjugation=False)
    sys.path.insert(0, str(ROOT / "experiments" / "bosonic_chain"))
    from bench_chain import model
    H, ex = model(float(s[1]))
    return CompressedHierarchy(H, ex, int(s[2]), conjugation=False)


def block_norms(X, rst, rsz, cst, csz):
    """2-norms of the (row block, column block) sub-matrices of X (sparse) that are non-zero."""
    X = X.tocoo(); rb = np.repeat(np.arange(rsz.size), rsz); cb = np.repeat(np.arange(csz.size), csz)
    out = {}
    keys = rb[X.row] * csz.size + cb[X.col]
    order = np.argsort(keys, kind="stable"); keys = keys[order]
    r, c, v = X.row[order], X.col[order], X.data[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, keys.size]
    for a, b in zip(bounds[:-1], bounds[1:]):
        i, j = divmod(int(keys[a]), csz.size)
        M = np.zeros((rsz[i], csz[j]), complex)
        M[r[a:b] - rst[i], c[a:b] - cst[j]] = v[a:b]
        out[(i, j)] = np.linalg.norm(M, 2)
    return out


def rowsum_norm(bn, nrow, w_out, w_in):
    """Upper bound of the induced weighted block-max norm: max_i sum_j ||X_ij|| w_in_j / w_out_i."""
    s = np.zeros(nrow)
    for (i, j), x in bn.items():
        s[i] += x * w_in[j]
    return float(np.max(s / w_out))


def perron(Gm):
    n = Gm.shape[0]
    if Gm.nnz == 0:
        return 0.0, np.ones(n)
    vals, vecs = spla.eigs(Gm.astype(float), k=1, which="LR", tol=1e-10, maxiter=20000) if n > 2 \
        else np.linalg.eig(Gm.toarray())
    k = int(np.argmax(vals.real)); w = np.abs(vecs[:, k].real); q = float(vals[k].real)
    w = np.maximum(w, 1e-12 * w.max())                 # strictly positive (reducible G)
    q = float(np.max((Gm @ w) / w))                    # q_w for these weights (>= Perron root)
    return q, w / w.max()


def main():
    case = sys.argv[1]; dense = int(sys.argv[2]) if len(sys.argv) > 2 else 4 * 2 ** 20
    t0 = time.perf_counter()
    h = hierarchy(case); R = CompressedReducedSystem(h); S = R.explicit().tocsr(); n = h.max_depth
    kept = np.flatnonzero(h.tier < n)
    st, sz, tr = h.offset[kept].astype(np.int64), h.size[kept].astype(np.int64), h.tier[kept].astype(np.int64)
    # the levels exactly as MultilevelCoarse builds them (m_l = 0)
    levels = []; M = S
    while True:
        item = 16; N = M.shape[0]; top = int(tr.max())
        if N * N * item <= dense or top == 0:
            break
        u = tr == top; nz = int(st[u].min())
        ust, usz = st[u] - nz, sz[u]
        T = M[nz:, nz:].tocsr(); Svz = M[nz:, :nz].tocsr(); Szv = M[:nz, nz:].tocsr()
        gid = np.repeat(np.arange(usz.size), usz)
        Tc = T.tocoo(); k = gid[Tc.row] == gid[Tc.col]
        Td = sp.csr_matrix((Tc.data[k], (Tc.row[k], Tc.col[k])), shape=T.shape)
        inv = [np.linalg.inv(Td[a:a + b, a:a + b].toarray()) for a, b in zip(ust, usz)]
        Tdinv = sp.block_diag(inv, format="csr")
        # G_jj' = ||T_jj^-1 T_jj'||_2
        bn = block_norms(Tdinv @ (T - Td), ust, usz, ust, usz)
        I = np.array([i for i, j in bn if i != j], int); J = np.array([j for i, j in bn if i != j], int)
        Gm = sp.csr_matrix((np.array([bn[(i, j)] for i, j in zip(I, J)]), (I, J)), shape=(usz.size,) * 2)
        q, w = perron(Gm)
        M = (M[:nz, :nz] - Szv @ (Tdinv @ Svz)).tocsr()
        levels.append(dict(N=N, nz=nz, nado_top=int(usz.size), tier=top, q=q, w=w, Tdinv=Tdinv,
                           Svz=Svz, Szv=Szv, st=st.copy(), sz=sz.copy(), tr=tr.copy(), u=u, S_next=M))
        st, sz, tr = st[~u], sz[~u], tr[~u]
    L = len(levels) + 1
    # weights of every ADO (kept order): w_l on the top tier of level l, 1 at the last level
    wall = np.ones(kept.size); pos = np.arange(kept.size)
    for lv in levels:
        idx = pos[lv["u"]]; wall[idx] = lv["w"]; pos = pos[~lv["u"]]
    out = []; eps = 0.0; prod = 1.0
    for l, lv in enumerate(levels):
        u = lv["u"]; zst, zsz = lv["st"][~u], lv["sz"][~u]; ust, usz = lv["st"][u] - lv["nz"], lv["sz"][u]
        wz = wall[:zsz.size]; wv = lv["w"]
        beta = rowsum_norm(block_norms(lv["Tdinv"] @ lv["Svz"], ust, usz, zst, zsz), usz.size, wv, wz)
        # gamma: P^(l+1) S_zv one top-tier ADO (column block) at a time
        Pn = MultilevelCoarse([lv["S_next"].copy()], zst, zsz, lv["tr"][~u], dense)
        acc = np.zeros(zsz.size); Szv = lv["Szv"].tocsc()
        for j, (a, b) in enumerate(zip(ust, usz)):
            X = Pn.solve(Szv[:, a:a + b].toarray())
            for i, (c, e) in enumerate(zip(zst, zsz)):
                blk = X[c:c + e]
                if np.any(blk):
                    acc[i] += np.linalg.norm(blk, 2) * wv[j]
        gamma = float(np.max(acc / wz))
        prod *= 1 + beta; term = prod * max(1.0, gamma) * lv["q"]; eps += term
        out.append(dict(level=l + 1, unknowns=lv["N"], top_tier=lv["tier"], top_ados=lv["nado_top"],
                        q=lv["q"], beta=beta, gamma=gamma, beta_gamma=beta * gamma, term=term))
    # observed: spectral radius of I - P S and GMRES iterations, same preconditioner
    P = CompressedTwoLevel(R, dense_bytes=dense); Nn = S.shape[0]
    E = spla.LinearOperator((Nn, Nn), matvec=lambda v: v - P.apply(S @ v), dtype=complex)
    rhoE = float(abs(spla.eigs(E, k=1, which="LM", tol=1e-8, maxiter=5000, return_eigenvectors=False)[0]))
    _, its, fl = _gmres_right(R.op(), R.rhs(), P.apply, 1e-12, 1e-14, 60, 50)
    print(json.dumps(dict(case=case, dense_bytes=dense, levels=L, implemented_levels=P.levels,
                          eps_ML=eps, rho_I_minus_PS=rhoE, gmres_iterations=its, converged=fl == 0,
                          records=out, seconds=round(time.perf_counter() - t0, 1))), flush=True)


if __name__ == "__main__":
    main()
