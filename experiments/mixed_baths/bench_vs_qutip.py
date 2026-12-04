"""Stationary state of a mixed fermionic + bosonic hierarchy: ours against QuTiP.

Model (Anderson-Holstein type): spinful Anderson impurity, one Lorentzian Padé lead per
spin (as the HEOM-QUICK2 comparison), and an underdamped bosonic bath (a damped
vibrational mode) coupled to the dot occupation n_up + n_dn.

Each side runs in its own process, so that times and peak memory are separate:
    python bench_vs_qutip.py prep  NK NB DEPTH CASE.pkl   # build H and exponents (QuTiP)
    python bench_vs_qutip.py ours  CASE.pkl OUT.jsonl     # ours, QuTiP not imported
    python bench_vs_qutip.py qutip CASE.pkl OUT.jsonl     # QuTiP HEOMSolver.steady_state
NK: Padé terms per lead; NB: Matsubara terms of the bosonic bath; DEPTH: max_depth.
Energies in meV, times in ps (H / hbar)."""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, pickle, sys, time
from pathlib import Path
import numpy as np
# the pickled exponents are package objects: the package must be importable in every mode
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

HBAR = 0.658211928                                  # meV ps
U, GAMMA, W, KT = 1.0, 0.1, 10.0, 0.03              # as the HEOM-QUICK2 Anderson benchmark
OMEGA0, GAMMA_B, LAM_B = 0.5, 0.05, 0.25            # vibrational mode (meV)


def vm(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024


def fock_ops():
    a = np.array([[0, 1], [0, 0]], complex)
    up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1.0, -1.0]), a)
    return up, dn, up.conj().T @ up, dn.conj().T @ dn


def qutip_model(nk, nb):
    from qutip import Qobj
    from qutip.solver.heom import LorentzianPadeBath, UnderDampedBath
    up, dn, nu, nd = fock_ops()
    dims = [[2, 2], [2, 2]]
    q = lambda X: Qobj(X, dims=dims)
    H = q((-U / 2 / HBAR) * (nu + nd) + (U / HBAR) * nu @ nd)
    baths = [LorentzianPadeBath(q(op), gamma=GAMMA / HBAR, w=W / HBAR, mu=0.0, T=KT / HBAR, Nk=nk)
             for op in (up, dn)]
    baths.append(UnderDampedBath(q(nu + nd), lam=LAM_B / HBAR, gamma=GAMMA_B / HBAR,
                                 w0=OMEGA0 / HBAR, T=KT / HBAR, Nk=nb))
    return H, baths


def main():
    mode = sys.argv[1]
    if mode == "prep":
        nk, nb, depth, out = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from nonmarkovian_neural_dynamics.compressed_heom import exponents_from_qutip
        H, baths = qutip_model(nk, nb)
        pickle.dump(dict(nk=nk, nb=nb, depth=depth, H=H.full(), ex=exponents_from_qutip(baths)),
                    open(out, "wb"))
        return
    case = pickle.load(open(sys.argv[2], "rb")); out = sys.argv[3]
    nk, nb, depth = case["nk"], case["nb"], case["depth"]
    up, dn, nu, nd = fock_ops()
    rss0 = vm("VmRSS:")
    rec = dict(case=f"AH:{nk}:{nb}:{depth}", method=mode, K=len(case["ex"]))
    if mode == "ours":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from nonmarkovian_neural_dynamics.compressed_heom import steady_state_compressed
        t0 = time.perf_counter()
        rho, info = steady_state_compressed(case["H"], case["ex"], depth)
        t1 = time.perf_counter()
        h = info["hierarchy"]
        rec.update(total_s=t1 - t0, iterations=info["iterations"], converged=bool(info["converged"]),
                   folded=h.folded, charges=h.n_charges, ados=h.n_ado_total,
                   unknowns=int(h.Nc if h.folded else h.N))
    else:
        from qutip.solver.heom import HEOMSolver
        import qutip
        t0 = time.perf_counter()
        H, baths = qutip_model(nk, nb)
        solver = HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""})
        t1 = time.perf_counter()
        rho_q, _ = solver.steady_state(use_mkl=False)        # SciPy SuperLU, as in the paper
        t2 = time.perf_counter()
        rho = rho_q.full()
        rec.update(build_s=t1 - t0, solve_s=t2 - t1, total_s=t2 - t0, ados=len(solver.ados.labels),
                   unknowns=16 * len(solver.ados.labels), qutip=qutip.__version__)
    rec.update(peak_rss_MiB=vm("VmHWM:"), baseline_rss_MiB=rss0,
               n_up=float(np.real(np.trace(nu @ rho))), n_double=float(np.real(np.trace(nu @ nd @ rho))))
    print(json.dumps(rec), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
