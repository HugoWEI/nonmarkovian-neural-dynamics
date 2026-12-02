"""Depth-5 correlated quench at Pade order Nk = 7 (3.9 million unknowns).

Requested in the manuscript review: tests directly the assumption that the
depth-truncation error at Nk = 7 matches the one measured at Nk = 3.
Prepares the correlated stationary hierarchy at mu = 0 by matrix-free GMRES on
the reduced system (restart 100, rtol 1e-12), propagates after the quench to
mu = 0.05 meV for 6 ps (DOP853, rtol 1e-10, atol 1e-12), and compares
n_up(t) with the depth-4 trajectory computed in the same run.

Needs about 20-25 GB of RAM; runtime of the order of an hour or more.
Usage (from the repository root, after `pip install -e .[research]`):
    $env:OPENBLAS_NUM_THREADS=4; python scripts/quench_depth5_nk7.py
Writes results/quench_depth5_nk7.json and .npz.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from interacting_sparse_adjoint import build, occupation_functional  # noqa: E402
from nonmarkovian_neural_dynamics.linear_adjoint import sparse_generator  # noqa: E402
from nonmarkovian_neural_dynamics.tier_elimination import (  # noqa: E402
    block_inverse, deepest_tier_split, split_generator, trace_row)

RATIO, NK = 0.3, 7
SMOKE = "--smoke" in sys.argv  # tiny run (Nk=3, depths 2,3) to check the setup
if SMOKE:
    NK = 3
TIMES = np.linspace(0.0, 6.0, 81)


def stationary_reduced_gmres(L, labels):
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, gmres
    ret, om = deepest_tier_split(labels, 16)
    A, B, C, D = (sp.csr_matrix(m) for m in split_generator(L, ret, om))
    Dinv = block_inverse(D, 16)
    nz = np.flatnonzero(trace_row(A.shape[0], 4))
    its = [0]

    def mv(x):
        out = A @ x - B @ (Dinv @ (C @ x))
        out[0] = x[nz].sum()
        return out
    S = LinearOperator(A.shape, matvec=mv, dtype=np.complex128)
    b = np.zeros(A.shape[0], dtype=np.complex128); b[0] = 1.0
    x, info = gmres(S, b, rtol=1e-12, atol=1e-14, restart=100, maxiter=200,
                    callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
    if info != 0:
        raise RuntimeError(f"GMRES did not converge (info={info})")
    y = np.zeros(L.shape[0], dtype=np.complex128)
    y[ret] = x; y[om] = -(Dinv @ (C @ x))
    return y, its[0]


def run(depth):
    rec = dict(Nk=NK, depth=depth, T_over_Gamma=RATIO)
    t0 = time.perf_counter()
    eq, op = build(RATIO, NK, depth, 0.0, 1.0)
    qs, _ = build(RATIO, NK, depth, 0.05, 1.0)
    assert list(eq.ados.labels) == list(qs.ados.labels)
    L_eq, L_q = sparse_generator(eq), sparse_generator(qs)
    labels = list(eq.ados.labels)
    del eq, qs
    rec["unknowns"] = int(L_eq.shape[0]); rec["build_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); y0, its = stationary_reduced_gmres(L_eq, labels)
    rec["stationary_s"] = time.perf_counter() - t0; rec["gmres_iterations"] = its
    r = L_eq @ y0
    rec["res_inf"] = float(np.abs(r).max())
    rec["trace_err"] = float(abs(y0[0] + y0[5] + y0[10] + y0[15] - 1))
    del L_eq
    c = occupation_functional(op, len(labels))
    t0 = time.perf_counter()
    sol = solve_ivp(lambda t, y: L_q @ y, (0.0, 6.0), y0, t_eval=TIMES,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    rec["propagation_s"] = time.perf_counter() - t0; rec["rhs_evaluations"] = int(sol.nfev)
    n_up = np.real(sol.y.T @ c.conj())
    rec["n_up_6ps"] = float(n_up[-1])
    print(json.dumps(rec), flush=True)
    return rec, n_up


def main():
    out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)
    recs, curves = [], {}
    for depth in ((2, 3) if SMOKE else (4, 5)):
        rec, n_up = run(depth)
        recs.append(rec); curves[f"d{depth}"] = n_up
        np.savez_compressed(out_dir / (("smoke_" if SMOKE else "") + "quench_depth5_nk7.npz"), times=TIMES, **curves)
        (out_dir / (("smoke_" if SMOKE else "") + "quench_depth5_nk7.json")).write_text(json.dumps(recs, indent=1))
    hi, lo = ("d3", "d2") if SMOKE else ("d5", "d4")
    diff = np.abs(curves[hi] - curves[lo])
    summary = dict(depths=f"{lo}->{hi}", Nk=NK, max_abs_diff=float(diff.max()), final_abs_diff=float(diff[-1]),
                   compare_Nk3_4to5=2.37e-6)
    recs.append(summary); print(json.dumps(summary))
    (out_dir / (("smoke_" if SMOKE else "") + "quench_depth5_nk7.json")).write_text(json.dumps(recs, indent=1))


if __name__ == "__main__":
    main()
