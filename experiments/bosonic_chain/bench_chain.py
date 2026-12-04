"""Four-spin bosonic chain of the paper (Drude-Lorentz baths on the end spins), depth N:
folded (conjugate-pair) against unfolded steady-state solve.  One run per process, so the
peak memory is that of the run.
Usage: python bench_chain.py LAMBDA folded|unfolded OUT.jsonl [DEPTH=5] [REPEATS=3]"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, resource, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import qutip as qt
from qutip.solver.heom import DrudeLorentzBath
from nonmarkovian_neural_dynamics import steady_state_compressed
from nonmarkovian_neural_dynamics.compressed_heom import exponents_from_qutip

NS = 4
site = lambda op, k: qt.tensor(*([qt.qeye(2)] * k + [op] + [qt.qeye(2)] * (NS - k - 1)))


def model(lam):
    H = sum(1.0 * site(qt.sigmaz(), i) * site(qt.sigmaz(), i + 1) for i in range(NS - 1))
    H += sum(0.7 * site(qt.sigmax(), i) + 0.3 * site(qt.sigmaz(), i) for i in range(NS))
    H += 0.25 * site(qt.sigmaz(), 0)
    baths = [DrudeLorentzBath(site(qt.sigmaz(), k), lam=lam, gamma=1.0, T=0.5, Nk=1, tag=f"b{k}")
             for k in (0, NS - 1)]
    return H.full(), exponents_from_qutip(baths)


def main():
    warnings.filterwarnings("ignore")
    lam, mode, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
    depth = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    H, ex = model(lam)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        rho, info = steady_state_compressed(H, ex, depth, conjugation=(mode == "folded"))
        times.append(time.perf_counter() - t)
    rec = dict(case=f"chain:lam={lam}:N={depth}", method=mode, best_s=min(times), times_s=times,
               iterations=info["iterations"], converged=info["converged"], residual=info["residual"],
               unknowns=info["unknowns_solved"], n_ado=info["n_ado_total"], levels=info["levels"],
               sz0=float(np.real(np.trace(site(qt.sigmaz(), 0).full() @ rho))),
               peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
