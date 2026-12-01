"""Experimental: dense vs sector-wise vs spectral inversion of the deepest-tier blocks.

Serial double quantum dot of the paper (non-diagonal H_S), spinless (d = 4) and spinful
(d = 16).  For each case:
  * setup: dense batched inverse of every d^2 x d^2 block (current implementation) vs
    the spectral setup (one eigendecomposition + g_j), with and without the structure
    check, and the explicit spectral inverse used by the direct path;
  * storage of D^{-1};
  * time of one application D^{-1} v;
  * end-to-end matrix-free reduced GMRES (restart 100, rtol 1e-12) with each variant,
    including setup, and its incremental peak memory;
  * end-to-end reduced direct solve with the dense and the explicit spectral inverse.
Writes results/spectral_blocks.json.  Usage: OPENBLAS_NUM_THREADS=1 python spectral_blocks_bench.py
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa: E402

CASES = [(False, 3, 3), (False, 3, 4), (False, 3, 5), (True, 1, 2), (True, 2, 2), (True, 1, 3)]
if "--big" in sys.argv:
    CASES.append((True, 2, 3))


def med(f, k=7):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def reduced_gmres(A, B, C, dinv_apply, d, n_full, keep, last):
    tr = np.array([i * d + i for i in range(d)])

    def mv(x):
        o = A @ x - B @ dinv_apply(C @ x); o[0] = x[tr].sum(); return o
    op = spla.LinearOperator(A.shape, matvec=mv, dtype=complex)
    b = np.zeros(A.shape[0], complex); b[0] = 1
    its = [0]
    x, info = spla.gmres(op, b, rtol=1e-12, atol=1e-14, restart=100, maxiter=100,
                         callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
    y = np.zeros(n_full, complex); y[keep] = x; y[last] = -dinv_apply(C @ x)
    return y, its[0], info


def direct_with(A, B, C, Dinv, d, n_full, keep, last):
    S = rc.with_trace_row(A - B @ Dinv @ C, d).tocsc()
    x = spla.splu(S).solve(rc.rhs_vec(S.shape[0]))
    y = np.zeros(n_full, complex); y[keep] = x; y[last] = -(Dinv @ (C @ x))
    return y


out = dict(env=rc.env_info(), cases=[])
for spinful, nk, depth in CASES:
    solver, Hq, d = rc.build_ddot(nk, depth, spinful)
    H = Hq.full()
    L = rc.generator(solver); labels = list(solver.ados.labels); del solver; gc.collect()
    keep, last = rc.split(labels, d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr()
    C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    n_deep = len(last) // (d * d)
    rec = dict(spinful=spinful, d=d, Nk=nk, depth=depth, unknowns=int(L.shape[0]),
               reduced_unknowns=int(len(keep)), deepest_ados=n_deep)
    dense_bytes = n_deep * (d * d) ** 2 * 16
    rec["dense_inverse_MiB"] = dense_bytes / 2**20
    do_dense = dense_bytes < 1.5 * 2**30
    gc.collect()
    t0 = time.perf_counter(); S0 = SpectralDeepestInverse(D, H, check=False); rec["spectral_setup_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); SpectralDeepestInverse(D, H, check=True); rec["spectral_setup_checked_s"] = time.perf_counter() - t0
    rec["spectral_storage_MiB"] = S0.nbytes / 2**20
    v = np.random.default_rng(1).normal(size=D.shape[0]) + 0j
    rec["spectral_apply_s"] = med(lambda: S0.apply(v))
    if do_dense:
        gc.collect(); t0 = time.perf_counter(); Dd = rc.block_diag_inv(D, d * d); rec["dense_setup_s"] = time.perf_counter() - t0
        rec["dense_apply_s"] = med(lambda: Dd @ v)
        rec["apply_rel_diff"] = float(np.linalg.norm(Dd @ v - S0.apply(v)) / np.linalg.norm(Dd @ v))
        gc.collect(); t0 = time.perf_counter(); Ds = S0.explicit(); rec["spectral_explicit_s"] = time.perf_counter() - t0
    gc.collect(); t0 = time.perf_counter(); Sec = SectorBlockInverse(D, d * d); rec["sector_setup_s"] = time.perf_counter() - t0
    rec["sector_count"] = len(Sec.sectors); rec["sector_max_size"] = max(Sec.sector_sizes)
    rec["inverse_nnz"] = int(Sec.M.nnz); rec["sector_storage_MiB"] = Sec.M.data.nbytes / 2**20 + Sec.M.indices.nbytes / 2**20
    rec["sector_apply_s"] = med(lambda: Sec.apply(v))
    rec["sector_vs_spectral_apply_rel_diff"] = float(np.linalg.norm(Sec.apply(v) - S0.apply(v)) / np.linalg.norm(S0.apply(v)))
    def run_sector():
        s = SectorBlockInverse(D, d * d)
        return reduced_gmres(A, B, C, s.apply, d, L.shape[0], keep, last)
    gc.collect(); t0 = time.perf_counter(); y_c, its_c, info_c = run_sector(); tc = time.perf_counter() - t0
    st, _, peak_c, _ = rc.run_measured(lambda: (run_sector(), None)[1])
    rec["gmres_sector"] = dict(seconds=tc, iterations=its_c, converged=info_c == 0, peak_MiB=peak_c,
                               **rc.metrics(L, y_c, d))
    # end-to-end reduced GMRES, setup included
    def run_spec():
        s = SpectralDeepestInverse(D, H, check=False)
        return reduced_gmres(A, B, C, s.apply, d, L.shape[0], keep, last)
    gc.collect(); t0 = time.perf_counter(); y_s, its_s, info_s = run_spec(); ts = time.perf_counter() - t0
    st, _, peak_s, _ = rc.run_measured(lambda: (run_spec(), None)[1])
    rec["gmres_spectral"] = dict(seconds=ts, iterations=its_s, converged=info_s == 0, peak_MiB=peak_s,
                                 **rc.metrics(L, y_s, d))
    if do_dense:
        def run_dense():
            Dd_ = rc.block_diag_inv(D, d * d)
            return reduced_gmres(A, B, C, lambda w: Dd_ @ w, d, L.shape[0], keep, last)
        gc.collect(); t0 = time.perf_counter(); y_d, its_d, info_d = run_dense(); td = time.perf_counter() - t0
        st, _, peak_d, _ = rc.run_measured(lambda: (run_dense(), None)[1])
        rec["gmres_dense"] = dict(seconds=td, iterations=its_d, converged=info_d == 0, peak_MiB=peak_d,
                                  **rc.metrics(L, y_d, d))
        rec["gmres_rel_diff"] = float(np.linalg.norm(y_s - y_d) / np.linalg.norm(y_d))
        if len(keep) <= 40_000:   # direct path, explicit inverse
            gc.collect(); t0 = time.perf_counter(); Dd_ = rc.block_diag_inv(D, d * d); y1 = direct_with(A, B, C, Dd_, d, L.shape[0], keep, last); rec["direct_dense_s"] = time.perf_counter() - t0
            gc.collect(); t0 = time.perf_counter(); E_ = SpectralDeepestInverse(D, H, check=False).explicit(); y2 = direct_with(A, B, C, E_, d, L.shape[0], keep, last); rec["direct_spectral_s"] = time.perf_counter() - t0
            gc.collect(); t0 = time.perf_counter(); E2 = SectorBlockInverse(D, d * d).M; y3 = direct_with(A, B, C, E2, d, L.shape[0], keep, last); rec["direct_sector_s"] = time.perf_counter() - t0
            rec["direct_sector_rel_diff"] = float(np.linalg.norm(y1 - y3) / np.linalg.norm(y1))
            rec["direct_rel_diff"] = float(np.linalg.norm(y1 - y2) / np.linalg.norm(y1))
            rec["direct_res_inf"] = rc.metrics(L, y2, d)["res_inf"]
    out["cases"].append(rec)
    print(json.dumps(rec), flush=True)
    (HERE / "results" / "spectral_blocks.json").write_text(json.dumps(out, indent=1, default=float))
    del L, A, B, C, D; gc.collect()
