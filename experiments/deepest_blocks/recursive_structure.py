"""Point 5: structure of the intra-tier couplings induced in tier n-1 by eliminating tier n.

Analytic prediction (fermionic hierarchy, ADOs labelled by sets of occupied exponents):
  T := S restricted to tier n-1 = A_{n-1,n-1} - B D^{-1} C, with A_{n-1,n-1} block diagonal.
  (B D^{-1} C)[i, i'] = sum over tier-n ADOs k adjacent to both i and i'  B[i,k] D_k^{-1} C[k,i'].
  k adjacent to i  <=>  k = i + {a};  so k contains i and i'  =>  k = i U i', |i U i'| = n.
  Hence, for i != i':  T[i,i'] != 0  iff  |i ∩ i'| = n-2  (i and i' differ by exchanging one
  exponent), with the single term  -A_a D_{i U i'}^{-1} C_b,  a = i' \\ i, b = i \\ i';
  and T[i,i] = A[i,i] - sum_{a not in i} A_a D_{i+a}^{-1} C_a.
  Each tier-(n-1) ADO has (n-1)(K-n+1) coupled neighbours (Johnson-graph adjacency).

Numerically, for each case:
  * exact comparison of the predicted and observed ADO-level coupling pattern of T;
  * degree statistics;
  * coupling strength: for each row of ADO blocks, sum_j ||T_ii^{-1} T_ij||_2 (block-Jacobi
    row sum; < 1 everywhere is a sufficient condition for block-Jacobi/Neumann convergence),
    and the spectral radius rho(T_d^{-1} T_off) computed with ARPACK;
  * fill: nnz of T, of its block diagonal, and of the LU factors of T (what an exact second
    elimination would have to factorise), compared with the LU of the whole reduced matrix.
Writes recursive_structure.json.
"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc, bench  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse  # noqa: E402


def analyse(name, solver, d, ratio=None):
    L = rc.generator(solver); labels = [tuple(l) for l in solver.ados.labels]
    blk = d * d
    tiers = np.array([sum(l) for l in labels]); n = tiers.max(); K = len(labels[0])
    keep, last = rc.split(labels, blk)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    Minv = SectorBlockInverse(D, blk).M
    S = (A - B @ Minv @ C).tocsr()
    kept_ados = [i for i in range(len(labels)) if tiers[i] < n]
    pos = {a: p for p, a in enumerate(kept_ados)}
    t1 = [a for a in kept_ados if tiers[a] == n - 1]
    rows = np.concatenate([np.arange(pos[a] * blk, (pos[a] + 1) * blk) for a in t1])
    T = S[rows][:, rows].tocsr()
    m = len(t1)
    # observed ADO-level pattern
    Tc = T.tocoo()
    obs = set(zip((Tc.row // blk).tolist(), (Tc.col // blk).tolist()))
    obs_off = {(i, j) for i, j in obs if i != j}
    # predicted: |i ∩ i'| = n-2  (labels are 0/1 occupation vectors)
    sets = [frozenset(np.flatnonzero(labels[a])) for a in t1]
    index = {s: p for p, s in enumerate(sets)}
    pred = set()
    for p, s in enumerate(sets):
        for x in s:
            for y in range(K):
                if y not in s:
                    q = index.get((s - {x}) | {y})
                    if q is not None:
                        pred.add((p, q))
    deg = np.bincount([i for i, _ in obs_off], minlength=m)
    rec = dict(case=name, T_over_Gamma=ratio, K=int(K), depth=int(n), tier_n1_ados=m,
               predicted_pattern_equals_observed=(pred == obs_off),
               missing_predicted=len(pred - obs_off), unexpected=len(obs_off - pred),
               degree_predicted=int((n - 1) * (K - n + 1)), degree_min=int(deg.min()), degree_max=int(deg.max()))
    # coupling strengths
    Td = rc.block_diag_inv(T, blk)            # inverse of the block diagonal
    rowsum = np.zeros(m)
    for i, j in obs_off:
        blkij = T[i * blk:(i + 1) * blk, j * blk:(j + 1) * blk].toarray()
        rowsum[i] += np.linalg.norm(Td[i * blk:(i + 1) * blk, i * blk:(i + 1) * blk].toarray() @ blkij, 2)
    rec["blockJacobi_rowsum_max"] = float(rowsum.max()); rec["blockJacobi_rowsum_median"] = float(np.median(rowsum))
    Toff = T - sp.block_diag([T[i * blk:(i + 1) * blk, i * blk:(i + 1) * blk] for i in range(m)], format="csr")
    J = spla.LinearOperator(T.shape, matvec=lambda v: Td @ (Toff @ v), dtype=complex)
    try:
        ev = spla.eigs(J, k=4, which="LM", return_eigenvectors=False, maxiter=5000, tol=1e-8)
        rec["blockJacobi_spectral_radius"] = float(np.abs(ev).max())
    except Exception as e:  # noqa: BLE001
        rec["blockJacobi_spectral_radius"] = f"eigs failed: {e!r}"[:200]
    # fill-in of an exact second elimination (skipped with --no-lu: memory)
    if "--no-lu" in sys.argv:
        rec["T_nnz"] = int(T.nnz); rec["T_blockdiag_nnz"] = int(T.nnz - Toff.nnz)
        rec["tier_n1_share_of_reduced"] = len(rows) / S.shape[0]
        print(json.dumps(rec), flush=True)
        return rec
    t0 = time.perf_counter(); lu = spla.splu(T.tocsc()); rec["T_lu_s"] = time.perf_counter() - t0
    rec["T_nnz"] = int(T.nnz); rec["T_blockdiag_nnz"] = int(T.nnz - Toff.nnz); rec["T_lu_nnz"] = int(lu.L.nnz + lu.U.nnz)
    Sfull = rc.with_trace_row(S, d).tocsc(); lu2 = spla.splu(Sfull)
    rec["S_nnz"] = int(S.nnz); rec["S_lu_nnz"] = int(lu2.L.nnz + lu2.U.nnz)
    rec["tier_n1_share_of_reduced"] = len(rows) / S.shape[0]
    print(json.dumps(rec), flush=True)
    return rec


out = []
if "--parity-only" in sys.argv:
    s, _, d = rc.build_ddot(1, 3, True, pair_meV=0.15, bx_meV=0.1)
    out.append(analyse("spinful double dot parity-only Nk=1 n=3", s, d, 0.3))
    Path(__file__).with_name("recursive_structure_parity_only.json").write_text(json.dumps(out, indent=1))
    raise SystemExit
for ratio in (0.3, 3.0):
    old = bench.RATIO; bench.RATIO = ratio
    for nk, depth in ((3, 3), (3, 4), (7, 3), (5, 4)):
        s, _, _ = bench.build(nk, depth)
        out.append(analyse(f"Anderson Nk={nk} n={depth}", s, 4, ratio))
        Path(__file__).with_name("recursive_structure.json").write_text(json.dumps(out, indent=1))
    bench.RATIO = old
s, _, d = rc.build_ddot(1, 3, True)
out.append(analyse("spinful double dot Nk=1 n=3", s, d, 0.3))
s, _, d = rc.build_ddot(1, 3, True, pair_meV=0.15, bx_meV=0.1)
out.append(analyse("spinful double dot parity-only Nk=1 n=3", s, d, 0.3))
Path(__file__).with_name("recursive_structure.json").write_text(json.dumps(out, indent=1))
