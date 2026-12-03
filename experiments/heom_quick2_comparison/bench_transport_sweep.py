"""Bias sweep of the two-lead Anderson model (paper Sec. "Steady-state quantum transport"):
StationarySweep against independent solves with steady_state_compressed.
Usage: python bench_transport_sweep.py NK DEPTH NPOINTS [U_meV] [VMAX_meV] [OUT.json]"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from nonmarkovian_neural_dynamics import StationarySweep, steady_state_compressed, lorentzian_pade_baths

HBAR, GAMMA, W, RATIO = 0.658211928, 0.1, 5.0, 0.3        # meV ps; as benchmarks/heom_steady_state


def model(nk, U, V):
    """H (Fock basis |n_up n_dn>) and exponents in the order of revision_checks.build_two_lead:
    spin up (L, R), spin down (L, R); Gamma_L = Gamma_R = Gamma/2."""
    a = np.array([[0, 1], [0, 0]], complex)
    up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1.0, -1.0]), a)
    nu, nd = up.conj().T @ up, dn.conj().T @ dn
    H = (-U / 2 / HBAR) * (nu + nd) + (U / HBAR) * nu @ nd
    specs, leads = [], []
    for op in (up, dn):
        for lead, mu in (("L", V / 2), ("R", -V / 2)):
            specs.append(dict(Q=op, gamma=GAMMA / 2 / HBAR, W=W / HBAR, mu=mu / HBAR,
                              T=RATIO * GAMMA / HBAR, Nk=nk))
            leads += [lead] * (2 * (nk + 1))
    return H, lorentzian_pade_baths(specs), leads, nu


def lead_current(h, y, exps, leads, lead):
    """Particle current out of lead `lead` (QuTiP-BoFiN convention), electrons per ps."""
    tot = 0.0
    for k, e in enumerate(exps):
        if leads[k] != lead:
            continue
        aux = h.ado(y, [k])
        op = e.Q if e.type == "+" else e.Q.conj().T
        tot += (1 if e.type == "+" else -1) * np.trace(op @ aux)
    return float(np.real(-1j * tot))


if __name__ == "__main__":
    nk, depth, npts = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    U = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    vmax = float(sys.argv[5]) if len(sys.argv) > 5 else 0.4
    Vs = np.linspace(0.0, vmax, npts)
    t = time.perf_counter(); ind = []
    for V in Vs:
        H, ex, leads, nu = model(nk, U, V)
        rho, info = steady_state_compressed(H, ex, depth)
        ind.append((lead_current(info["hierarchy"], info["y"], ex, leads, "R"), info["iterations"]))
    t_ind = time.perf_counter() - t
    sw = StationarySweep(depth); t = time.perf_counter(); swp = []
    for V in Vs:
        H, ex, leads, nu = model(nk, U, V)
        rho, info = sw.solve(H, ex)
        swp.append((lead_current(info["hierarchy"], info["y"], ex, leads, "R"), info["iterations"],
                    info["converged"]))
    t_sw = time.perf_counter() - t
    dI = max(abs(a[0] - b[0]) / max(abs(b[0]), 1e-30) for a, b in zip(swp[1:], ind[1:]))
    rec = dict(model=f"two-lead Anderson U={U} meV", nk=nk, depth=depth, points=npts, vmax=vmax,
               independent_s=round(t_ind, 3), sweep_s=round(t_sw, 3), speedup=round(t_ind / t_sw, 2),
               its_independent=sum(i for _, i in ind), its_sweep=sum(i for _, i, _ in swp),
               preconditioners=sw.n_preconditioner, hierarchies=sw.n_hierarchy,
               all_converged=all(c for *_, c in swp), max_rel_current_diff=dI,
               current_at_vmax=swp[-1][0])
    print(json.dumps(rec))
    if len(sys.argv) > 6:
        with open(sys.argv[6], "a") as f:
            f.write(json.dumps(rec) + "\n")
