"""Symmetry leakage in GMRES: per-iteration diagnostics (dense / spectral / spectral+zeros).

Setting.  S is the reduced (tier-eliminated) operator with the trace row, b = e_0.  P is the
orthogonal coordinate projector onto the set R of unknowns structurally reachable from b
under the exact operator (A - B M C with the exact sector-sparse inverse M), Q = I - P.
By construction Q S P = 0 (range P is S-invariant); we also report ||P S Q||.

For each implementation S~ of the same operator (dense = sparse exact inverse, spectral,
spectral with sector zeros restored), we run UNRESTARTED Arnoldi-GMRES (modified
Gram-Schmidt with one reorthogonalisation, as in gmres_discrepancy.py; zero initial guess)
and record at every step j:

  lq      = ||Q v_j||                       leakage of the normalised Krylov vector
  lp      = ||P v_j||
  qw      = ||Q w_j||                       leakage before normalisation
  pw      = ||P w_j||
  h       = h_{j+1,j} = ||w_j||
  inj     = ||Q (S~ - S) v_j||               injection by the operator perturbation
  prop    = ||Q S l_j - sum_i h_ij l_i||     propagation through the complement (S = dense)
  rec_err = ||l_{j+1} - (Q S l_j + Q dS v_j - sum_i h_ij l_i)/h||   (recurrence check)
  res     = ||b - S~ x_j|| / ||b||           true residual of the implemented operator
  res_ex  = ||b - S x_j|| / ||b||            true residual of the exact operator
  res_q   = ||Q (b - S~ x_j)|| / ||b||       part of the residual outside range P
  xq      = ||Q x_j|| / ||x_j||

Also a linear decomposition of the leakage by injection step (binned): since the leakage
obeys a linear recurrence driven by the injections (fixed Hessenberg matrix from the run),
l_{j+1} = sum_m l_{j+1}^{(m)}, where l^{(m)} is the response to the injection at step m.

Usage: OPENBLAS_NUM_THREADS=1 python leakage_diagnostics.py [--case number|parity|number3] [--maxit N]
Writes leakage_diagnostics_<case>.json (and .npz with the full per-iteration arrays).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--case", default="number", choices=["number", "parity", "number3"])
ap.add_argument("--maxit", type=int, default=1200)
ap.add_argument("--rtol", type=float, default=1e-12)
ap.add_argument("--no-decomp", action="store_true")
ap.add_argument("--bins", type=int, default=10, help="injection-step bin width for the decomposition")
args = ap.parse_args()

kw = dict(parity=dict(pair_meV=0.15, bx_meV=0.1)).get(args.case, {})
depth = 3 if args.case == "number3" else 2
solver, Hq, d = rc.build_ddot(1, depth, True, **kw)
L = rc.generator(solver); keep, last = rc.split(list(solver.ados.labels), d * d)
A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
tr = np.array([i * d + i for i in range(d)])
n = A.shape[0]

Msec = SectorBlockInverse(D, d * d).M
inverses = {
    "dense": rc.block_diag_inv(D, d * d).__matmul__,
    "spectral": SpectralDeepestInverse(D, Hq.full()).apply,
    "spectral+zeros": SpectralDeepestInverse(D, Hq.full(), preserve_zeros=True).apply,
}


def make_mv(apply):
    def mv(x):
        o = A @ x - B @ apply(C @ x); o[0] = x[tr].sum(); return o
    return mv


mv_exact = make_mv(inverses["dense"])

# ---- invariant subspace: structural reachability from b under the exact operator ---------
S = (rc.with_trace_row(A, d) - (lambda T: (T.__setitem__((0, slice(None)), 0), T)[1])((B @ Msec @ C).tolil()).tocsr())
S = sp.csr_matrix(S); S.eliminate_zeros()
G = (S != 0).T.tocsr()            # edge i -> j if S[j, i] != 0
reach = np.zeros(n, bool); reach[0] = True; dq = deque([0])
while dq:
    i = dq.popleft()
    for j in G.indices[G.indptr[i]:G.indptr[i + 1]]:
        if not reach[j]:
            reach[j] = True; dq.append(j)
Rset = np.flatnonzero(reach); Qset = np.flatnonzero(~reach)
QSP = S[Qset][:, Rset]; PSQ = S[Rset][:, Qset]
info = dict(case=args.case, depth=depth, d=d, unknowns_full=int(L.shape[0]), reduced=int(n),
            dim_P=int(Rset.size), dim_Q=int(Qset.size),
            norm_QSP=float(abs(QSP).max()) if QSP.nnz else 0.0,
            norm_PSQ_max_entry=float(abs(PSQ).max()) if PSQ.nnz else 0.0,
            nnz_PSQ=int(PSQ.nnz), norm_S_inf=float(abs(S).sum(axis=1).max()))
print(json.dumps(info), flush=True)
# exactness check of the dense matrix-free operator against the explicit S
rng = np.random.default_rng(0)
z = rng.normal(size=n) + 1j * rng.normal(size=n)
info["check_mv_vs_explicit_S"] = float(np.linalg.norm(mv_exact(z) - S @ z) / np.linalg.norm(S @ z))


def arnoldi_gmres(mv, b, maxit, rtol):
    """Unrestarted GMRES with full diagnostics.  Returns dict of arrays."""
    nb = np.linalg.norm(b)
    V = np.zeros((n, maxit + 1), complex); Hh = np.zeros((maxit + 1, maxit), complex)
    V[:, 0] = b / nb
    rec = {k: [] for k in ("lq", "lp", "qw", "pw", "h", "inj", "prop", "rec_err", "rec_err_rel", "res", "res_ex", "res_q", "xq", "est")}
    LQ = np.zeros((Qset.size, maxit + 1), complex)       # Q-parts l_j (compressed to Q coordinates)
    INJ = np.zeros((Qset.size, maxit), complex)          # Q dS v_j
    # Givens for the estimate
    cs = np.zeros(maxit, complex); sn = np.zeros(maxit, complex); g = np.zeros(maxit + 1, complex); g[0] = nb
    R = np.zeros((maxit + 1, maxit), complex)
    k_end = maxit
    for k in range(maxit):
        v = V[:, k]
        lq_vec = v[Qset]; LQ[:, k] = lq_vec
        rec["lq"].append(np.linalg.norm(lq_vec)); rec["lp"].append(np.linalg.norm(v[Rset]))
        w = mv(v)
        ex = mv_exact(v)
        inj = (w - ex)[Qset]; INJ[:, k] = inj
        for _ in range(2):
            for j in range(k + 1):
                h = np.vdot(V[:, j], w); Hh[j, k] += h; w -= h * V[:, j]
        hk = np.linalg.norm(w); Hh[k + 1, k] = hk
        qw = w[Qset]
        rec["qw"].append(np.linalg.norm(qw)); rec["pw"].append(np.linalg.norm(w[Rset])); rec["h"].append(hk)
        rec["inj"].append(np.linalg.norm(inj))
        prop = ex[Qset] - LQ[:, :k + 1] @ Hh[:k + 1, k]
        rec["prop"].append(np.linalg.norm(prop))
        if hk > 0:
            V[:, k + 1] = w / hk
            e = np.linalg.norm(V[Qset, k + 1] - (prop + inj) / hk); nl = np.linalg.norm(V[Qset, k + 1])
            rec["rec_err"].append(e); rec["rec_err_rel"].append(e / nl if nl > 0 else (0.0 if e == 0 else np.inf))
        else:
            rec["rec_err"].append(0.0); rec["rec_err_rel"].append(0.0)
        # Givens update of the least-squares problem
        R[:k + 2, k] = Hh[:k + 2, k]
        for j in range(k):
            t = np.conj(cs[j]) * R[j, k] + np.conj(sn[j]) * R[j + 1, k]
            R[j + 1, k] = -sn[j] * R[j, k] + cs[j] * R[j + 1, k]; R[j, k] = t
        a, bb = R[k, k], R[k + 1, k]; den = np.sqrt(abs(a) ** 2 + abs(bb) ** 2)
        cs[k], sn[k] = (a / den, bb / den) if den else (1.0, 0.0)
        R[k, k] = den; R[k + 1, k] = 0
        g[k + 1] = -sn[k] * g[k]; g[k] = np.conj(cs[k]) * g[k]
        rec["est"].append(abs(g[k + 1]) / nb)
        y = np.linalg.solve(np.triu(R[:k + 1, :k + 1]), g[:k + 1])
        x = V[:, :k + 1] @ y
        r = b - mv(x); rex = b - mv_exact(x)
        rec["res"].append(np.linalg.norm(r) / nb); rec["res_ex"].append(np.linalg.norm(rex) / nb)
        rec["res_q"].append(np.linalg.norm(r[Qset]) / nb)
        rec["xq"].append(np.linalg.norm(x[Qset]) / np.linalg.norm(x))
        if rec["res"][-1] <= rtol or hk == 0:
            k_end = k + 1; break
    out = {key: np.array(val) for key, val in rec.items()}
    out["iterations"] = k_end
    out["H"] = Hh[:k_end + 1, :k_end]
    out["LQ"] = LQ[:, :k_end + 1]; out["INJ"] = INJ[:, :k_end]
    return out


def injection_decomposition(run, width):
    """Leakage response to the injections of each bin of steps, via the linear recurrence
    l_{j+1} = (Q S l_j - sum_i h_ij l_i + inj_j) / h_{j+1,j}, using the run's Hessenberg matrix."""
    H = run["H"]; INJ = run["INJ"]; K = run["iterations"]
    SQ = S[Qset][:, Qset].tocsr()                     # Q S Q restricted (Q S P = 0)
    bins = list(range(0, K, width))
    resp = np.zeros((len(bins), K + 1))
    for bi, m0 in enumerate(bins):
        m1 = min(m0 + width, K)
        Lb = np.zeros((Qset.size, K + 1), complex)
        for j in range(K):
            if H[j + 1, j] == 0:
                break
            f = INJ[:, j] if m0 <= j < m1 else 0.0
            Lb[:, j + 1] = (SQ @ Lb[:, j] - Lb[:, :j + 1] @ H[:j + 1, j] + f) / H[j + 1, j]
        resp[bi] = np.linalg.norm(Lb, axis=0)
    total_check = None
    return dict(bin_starts=bins, width=width, response_norms=resp)


summary = dict(info=info, runs={})
arrays = {}
for name, f in inverses.items():
    t0 = time.perf_counter()
    run = arnoldi_gmres(make_mv(f), rtol=args.rtol, maxit=args.maxit, b=rc.rhs_vec(n))
    its = run["iterations"]
    lq = run["lq"]
    first = {th: (int(np.argmax(lq > th)) if np.any(lq > th) else None) for th in (1e-12, 1e-8, 1e-4, 1e-2, 0.5)}
    summary["runs"][name] = dict(
        iterations=its, seconds=time.perf_counter() - t0,
        final_res=float(run["res"][-1]), final_res_exact_operator=float(run["res_ex"][-1]),
        max_leak=float(lq.max()), first_step_leak_exceeds=first,
        max_rec_err_rel=float(np.max(run["rec_err_rel"])),
        max_rec_err_abs=float(np.max(run["rec_err"])),
        max_injection=float(run["inj"].max()), median_injection=float(np.median(run["inj"])),
        h_min=float(run["h"].min()), h_median=float(np.median(run["h"])), h_max=float(run["h"].max()),
    )
    print(name, json.dumps(summary["runs"][name]), flush=True)
    for key in ("lq", "lp", "qw", "pw", "h", "inj", "prop", "rec_err", "rec_err_rel", "res", "res_ex", "res_q", "xq", "est"):
        arrays[f"{name}/{key}"] = run[key]
    if name == "spectral" and not args.no_decomp:
        dec = injection_decomposition(run, args.bins)
        arrays["spectral/decomp_resp"] = dec["response_norms"]; arrays["spectral/decomp_bins"] = np.array(dec["bin_starts"])
        # check: sum of responses reproduces the observed leakage (norm of the sum, recomputed)
        summary["runs"][name]["decomposition_bins"] = dec["bin_starts"]
        # dominant bin at selected steps
        resp = dec["response_norms"]
        summary["runs"][name]["dominant_bin_at"] = {int(j): int(dec["bin_starts"][int(np.argmax(resp[:, j]))])
                                                     for j in (10, 20, 40, 60, 80, 100, 150, 200) if j < resp.shape[1]}
        summary["runs"][name]["response_first_bin_at"] = {int(j): float(resp[0, j]) for j in (10, 20, 40, 60, 80) if j < resp.shape[1]}
    np.save(HERE / f"_H_{args.case}_{name.replace('+', '_')}.npy", run["H"])
    del run

out = HERE / f"leakage_diagnostics_{args.case}.json"
out.write_text(json.dumps(summary, indent=1, default=float))
np.savez_compressed(HERE / f"leakage_diagnostics_{args.case}.npz", **arrays)
print("wrote", out)
