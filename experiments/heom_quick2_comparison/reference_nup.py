"""Reference <n_up> for the HEOM-QUICK2 comparison cases (model of run_ours.py), converged far
below both codes' tolerances: our solver with rtol 1e-16, atol 1e-18 (GMRES runs to the
rounding level), in the folded and in the unfolded representation; with --direct also a
sparse LU of the restricted reduced system with iterative refinement (small cases).
The three agree to about 4e-15 at 5:4, 7:4 and 9:4.
Usage: python reference_nup.py [--direct] NK:DEPTH ... >> reference_nup.jsonl
Then:  python compare_accuracy.py reference_nup.jsonl HQ2.jsonl OURS.jsonl"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "benchmarks" / "heom_steady_state"))
import numpy as np, scipy.sparse.linalg as spla
import bench
from nonmarkovian_neural_dynamics.compressed_heom import (CompressedHierarchy, CompressedReducedSystem,
                                                          steady_state_compressed)
from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths

G, T, U = 0.1, 0.03, 1.0
bench.GAMMA, bench.U, bench.EPS, bench.RATIO = G, U, -U / 2, T / G
a = np.array([[0, 1], [0, 0]], complex); up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1.0, -1.0]), a)
nup = up.conj().T @ up; ndn = dn.conj().T @ dn
H = (bench.EPS / bench.HBAR) * (nup + ndn) + (bench.U / bench.HBAR) * nup @ ndn
direct = "--direct" in sys.argv
for arg in [x for x in sys.argv[1:] if not x.startswith("--")]:
    nk, depth = (int(x) for x in arg.split(":"))
    ex = lorentzian_pade_baths([dict(Q=op, gamma=G / bench.HBAR, W=bench.W / bench.HBAR, mu=bench.MU / bench.HBAR,
                                     T=bench.RATIO * G / bench.HBAR, Nk=nk) for op in (up, dn)])
    rec = dict(case=f"anderson:{nk}:{depth}")
    for conj in (True, False):
        rho, info = steady_state_compressed(H, ex, depth, rtol=1e-16, atol=1e-18, maxiter=20, conjugation=conj)
        rec["folded" if conj else "unfolded"] = dict(n_up=float(np.real(np.trace(nup @ rho))),
                                                     iterations=info["iterations"], residual=info["residual"])
    rec["n_up"] = rec["folded"]["n_up"]
    if direct:
        t0 = time.perf_counter()
        h = CompressedHierarchy(H, ex, depth, conjugation=False); R = CompressedReducedSystem(h)
        S = R.explicit().tocsc(); b = R.rhs(); lu = spla.splu(S, permc_spec="COLAMD"); x = lu.solve(b)
        for _ in range(3):
            x = x + lu.solve(b - S @ x)
        rec["direct"] = dict(n_up=float(np.real(np.trace(nup @ h.rho(R.reconstruct(x))))),
                             residual=float(np.linalg.norm(b - S @ x)), seconds=time.perf_counter() - t0)
    print(json.dumps(rec), flush=True)
