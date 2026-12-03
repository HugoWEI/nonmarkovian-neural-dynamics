"""Vibration-assisted transport through a single level (paper, mixed hierarchies).

A spinless level eps0 between two wide Lorentzian leads (Gamma_L = Gamma_R = Gamma/2,
symmetric bias mu_L = V/2, mu_R = -V/2), coupled through its occupation n to a damped
vibrational mode of frequency omega0, represented as an underdamped bosonic bath with
J(w) = 2 g^2 omega0 gamma_b w / ((omega0^2 - w^2)^2 + gamma_b^2 w^2), i.e. QuTiP's
UnderDampedBath with lam = sqrt(2 omega0) g.  Units: meV, hbar = 1; currents in units of
e Gamma / hbar.

    python vibrational_transport.py convergence OUT.json
    python vibrational_transport.py convergence-strong OUT.json      (g/omega0 = 1)
    python vibrational_transport.py sweep G_OVER_OMEGA NPOINTS VMAX OUT.json [NK NB DEPTH [NF NBOS]]
NK: Pade terms per lead; NB: Matsubara terms of the mode; DEPTH: total depth; NF, NBOS:
separate fermionic and bosonic depth limits (DEPTH is then set to NF + NBOS).
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import json, resource, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from nonmarkovian_neural_dynamics import StationarySweep, steady_state_compressed, lorentzian_pade_baths
from nonmarkovian_neural_dynamics.compressed_heom import exponents_from_qutip

EPS0, OMEGA0, GAMMA, KT, W, GAMMA_B = 0.5, 0.5, 0.02, 0.05, 10.0, 0.05
A = np.array([[0, 1], [0, 0]], complex); NOP = A.conj().T @ A


def model(V, g_over_omega, nk, nb):
    """H, exponents (leads first, then the mode), and the lead of each fermionic exponent."""
    ex = lorentzian_pade_baths([dict(Q=A, gamma=GAMMA / 2, W=W, mu=mu, T=KT, Nk=nk)
                                for mu in (V / 2, -V / 2)])
    leads = ["L"] * (2 * (nk + 1)) + ["R"] * (2 * (nk + 1))
    if g_over_omega > 0:
        from qutip import Qobj
        from qutip.solver.heom import UnderDampedBath
        g = g_over_omega * OMEGA0
        ex = ex + exponents_from_qutip([UnderDampedBath(Qobj(NOP), lam=np.sqrt(2 * OMEGA0) * g,
                                                        gamma=GAMMA_B, w0=OMEGA0, T=KT, Nk=nb)])
    return EPS0 * NOP, ex, leads


def current(h, y, ex, leads):
    """Particle current from the left to the right lead (QuTiP-BoFiN sign convention for R)."""
    tot = 0.0
    for k, lead in enumerate(leads):
        if lead != "R":
            continue
        e = ex[k]
        op = e.Q if e.type == "+" else e.Q.conj().T
        tot += (1 if e.type == "+" else -1) * np.trace(op @ h.ado(y, [k]))
    return float(np.real(-1j * tot))


def solve(V, gw, nk, nb, depth, nf=None, nbos=None):
    H, ex, leads = model(V, gw, nk, nb)
    t0 = time.perf_counter()
    rho, info = steady_state_compressed(H, ex, depth, max_depth_f=nf, max_depth_b=nbos)
    h = info["hierarchy"]
    return dict(V=V, g_over_omega=gw, nk=nk, nb=nb, depth=depth, nf=nf, nbos=nbos,
                ados=h.n_ado_total,
                unknowns=int(h.Nc if h.folded else h.N), iterations=info["iterations"],
                converged=bool(info["converged"]), seconds=time.perf_counter() - t0,
                I_over_Gamma=current(h, info["y"], ex, leads) / GAMMA,
                n=float(np.real(np.trace(NOP @ rho))))


def main():
    warnings.filterwarnings("ignore")
    mode = sys.argv[1]
    if mode == "convergence":
        out = []
        for V in (1.0, 1.6):
            for depth in (4, 5, 6, 7):
                out.append(solve(V, 0.7, 5, 1, depth)); print(json.dumps(out[-1]), flush=True)
            for nk in (3, 7):
                out.append(solve(V, 0.7, nk, 1, 6)); print(json.dumps(out[-1]), flush=True)
            for nb in (0, 2):
                out.append(solve(V, 0.7, 5, nb, 6)); print(json.dumps(out[-1]), flush=True)
        json.dump(out, open(sys.argv[2], "w"), indent=1)
        return
    if mode == "convergence-strong":
        # g/omega0 = 1: separate limits; the fermionic side converges at depth 2 and the
        # bosonic side needs about 20 tiers (a joint limit would need a total depth of ~22)
        out = []
        for V in (1.0, 1.6):
            for nk, nb, nf, nbos in ((5, 1, 2, 20), (5, 1, 2, 16), (5, 1, 2, 24), (7, 1, 2, 20),
                                     (3, 1, 2, 20), (3, 1, 3, 20), (5, 1, 2, 14), (5, 2, 2, 14)):
                out.append(solve(V, 1.0, nk, nb, nf + nbos, nf, nbos))
                print(json.dumps(out[-1]), flush=True)
        json.dump(out, open(sys.argv[2], "w"), indent=1)
        return
    gw, npts, vmax, path = float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    nk, nb, depth = (int(x) for x in sys.argv[6:9]) if len(sys.argv) > 8 else (5, 1, 6)
    nf, nbos = (int(x) for x in sys.argv[9:11]) if len(sys.argv) > 10 else (None, None)
    if nf is not None:
        depth = nf + nbos
    Vs = np.linspace(0.0, vmax, npts)
    sw = StationarySweep(depth, max_depth_f=nf, max_depth_b=nbos); pts = []; t0 = time.perf_counter()
    for V in Vs:
        H, ex, leads = model(V, gw, nk, nb)
        rho, info = sw.solve(H, ex)
        pts.append(dict(V=float(V), I_over_Gamma=current(info["hierarchy"], info["y"], ex, leads) / GAMMA,
                        n=float(np.real(np.trace(NOP @ rho))), iterations=info["iterations"],
                        converged=bool(info["converged"])))
    h = info["hierarchy"]
    rec = dict(g_over_omega=gw, nk=nk, nb=nb, depth=depth, nf=nf, nbos=nbos, eps0=EPS0, omega0=OMEGA0, Gamma=GAMMA,
               kT=KT, W=W, gamma_b=GAMMA_B, ados=h.n_ado_total, unknowns=int(h.Nc if h.folded else h.N),
               points=pts, total_s=time.perf_counter() - t0, all_converged=all(p["converged"] for p in pts),
               preconditioners=sw.n_preconditioner, hierarchies=sw.n_hierarchy,
               peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    json.dump(rec, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "points"}))


if __name__ == "__main__":
    main()
