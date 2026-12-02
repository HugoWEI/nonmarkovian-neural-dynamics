"""Our solvers on the same Anderson cases, one fresh process per (case, method).
Reports: assembly time (QuTiP HEOMSolver + generator), solver setup/solve, peak RSS of
the whole process (VmHWM), iterations, full-hierarchy residuals, <n_up>.
Usage: python3 run_ours.py REPO OUT.jsonl nk:depth:method[:rtol]
  method = twolevel0 | redbj | fullbj
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from pathlib import Path

repo = Path(sys.argv[1]); outp = Path(sys.argv[2]); spec = sys.argv[3].split(":")
for p in ("benchmarks/heom_steady_state", "src", "experiments/two_level", "experiments/consolidated"):
    sys.path.insert(0, str(repo / p))
import numpy as np, scipy.sparse.linalg as spla
import bench, revision_checks as rc
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, block_jacobi, gmres_right

def vm(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024

nk, depth, method = int(spec[0]), int(spec[1]), spec[2]
rtol = float(spec[3]) if len(spec) > 3 else 1e-12
kw = {k: float(v) for k, v in (x.split("=") for x in spec[4:])}          # G= T= U=
G, T, U = kw.get("G", 0.1), kw.get("T", 0.03), kw.get("U", 1.0)
bench.GAMMA, bench.U, bench.EPS, bench.RATIO = G, U, -U / 2, T / G
d = 4
rss0 = vm("VmRSS:")
t0 = time.perf_counter()
solver, nup, _ = bench.build(nk, depth)
L = bench.generator(solver); labels = solver.ados.labels
t1 = time.perf_counter()
if method == "fullbj":
    Lt = rc.with_trace_row(L, d).tocsr(); P = block_jacobi(Lt, d * d); b = rc.rhs_vec(L.shape[0])
    A = spla.aslinearoperator(Lt); t2 = time.perf_counter()
    x, its, info = gmres_right(A, b, P, rtol=rtol, atol=1e-14, restart=100, maxiter=50); y = x; size = L.shape[0]
else:
    R = ReducedSystem(L, labels, d)
    P = block_jacobi(R.explicit(), d * d) if method == "redbj" else TwoLevelPreconditioner(R, order=0, coarse_order=0).apply
    A = R.op(); b = R.rhs(); t2 = time.perf_counter()
    x, its, info = gmres_right(A, b, P, rtol=rtol, atol=1e-14, restart=100, maxiter=50)
    y = R.reconstruct(x); size = R.size
t3 = time.perf_counter()
met = rc.metrics(L, y, d)
rec = dict(case=f"anderson:{nk}:{depth}", method=method, rtol=rtol, G=G, kT=T, U=U, assembly_s=t1 - t0, setup_s=t2 - t1,
           solve_s=t3 - t2, solver_total_s=t3 - t1, end_to_end_s=t3 - t0, iterations=its, converged=info == 0,
           unknowns_full=L.shape[0], unknowns_solved=size, peak_rss_MiB=vm("VmHWM:"), baseline_rss_MiB=rss0,
           solver_res_rel=float(np.linalg.norm(b - A @ x) / np.linalg.norm(b)),
           n_up=bench.n_up_of(y, d, nup), **met)
print(json.dumps(rec), flush=True)
with open(outp, "a") as f:
    f.write(json.dumps(rec) + "\n")
