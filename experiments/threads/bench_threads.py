"""Thread scaling of the steady-state solver.  The thread counts must be set before NumPy is
imported, so each (case, threads) runs in its own process.
Usage: python bench_threads.py CASE THREADS pool|blas|both OUT.jsonl [REPEATS=3]
  CASE: anderson:NK:DEPTH  or  vib:NK:NF:NB  (vibration-assisted transport, g/omega0 = 1, V = 1.6)
  pool: our sparse-product threads (NND_NUM_THREADS); blas: BLAS/LAPACK threads; both."""
import os, sys
case, nth, kind, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
blas = str(nth) if kind in ("blas", "both") else "1"
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = blas
os.environ["NND_NUM_THREADS"] = str(nth) if kind in ("pool", "both") else "1"
import json, resource, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments" / "mixed_baths"))
import numpy as np
from nonmarkovian_neural_dynamics import steady_state_compressed, lorentzian_pade_baths, get_num_threads

warnings.filterwarnings("ignore")
spec = case.split(":")
if spec[0] == "anderson":
    nk, depth = int(spec[1]), int(spec[2])
    a = np.array([[0, 1], [0, 0]], complex); up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1., -1]), a)
    nu = up.T @ up; nd = dn.T @ dn; HB = 0.658211928
    H = (-0.5 / HB) * (nu + nd) + (1 / HB) * nu @ nd
    ex = lorentzian_pade_baths([dict(Q=o, gamma=0.1 / HB, W=10 / HB, mu=0.0, T=0.03 / HB, Nk=nk) for o in (up, dn)])
    args, kw = (H, ex, depth), {}
else:
    import vibrational_transport as vt
    nk, nf, nb = int(spec[1]), int(spec[2]), int(spec[3])
    H, ex, _ = vt.model(1.6, 1.0, nk, 1)
    args, kw = (H, ex, nf + nb), dict(max_depth_f=nf, max_depth_b=nb)
times = []
for _ in range(reps):
    t = time.perf_counter(); rho, info = steady_state_compressed(*args, **kw); times.append(time.perf_counter() - t)
i = int(np.argmin(times))
rec = dict(case=case, threads=nth, kind=kind, pool_threads=get_num_threads(), blas_threads=int(blas),
           cores=os.cpu_count(), best_s=times[i], times_s=times, iterations=info["iterations"],
           converged=info["converged"], assembly_s=info["assembly_s"], setup_s=info["setup_s"],
           solve_s=info["solve_s"], peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
with open(out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
