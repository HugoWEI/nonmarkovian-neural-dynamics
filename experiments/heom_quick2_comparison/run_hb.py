"""Anderson model with a Drude heat bath on the dot occupation: HEOM-QUICK2 against ours.

The fermionic part is the model of run_hq2.py / run_ours.py (U=1, eps=-0.5, Gamma=0.1, W=5,
kT=0.03, mu=0.05 meV, Nk Padé poles + 1 Lorentzian pole).  The heat bath is HEOM-QUICK2's
Drude bath, J(w) = Gamma_hb / Omega * w / (1 + (w / Omega)^2) on Q = n_up + n_dn, with
npade_hb Bose Padé poles (heat_bath.py).  HEOM-QUICK2 keeps one bosonic excitation on top of
the full fermionic hierarchy; we solve the same truncation with max_depth_f = depth and
max_depth_b = 1.  HEOM-QUICK2 allows the heat bath only with dense storage (lsparse=F) and
TFQMR without preconditioner (its Jacobi solver stops when lhb=T).

Usage: python3 run_hb.py SIDE OUT.jsonl nk:depth[:npade_hb[:Omega[:Gamma_hb]]] ...
  SIDE = hq2:BIN  (HEOM-QUICK2 binary)  or  ours
"""
import json, os, re, resource, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_hq2 import TEMPLATE                                    # noqa: E402

U, EPS, G, T, W, MU = 1.0, -0.5, 0.1, 0.03, 5.0, 0.05
HB_GROUP = """
$heat_bath    lhb=.true.    dinvbeta_hb={kT}d0    npade_hb={npade}    ndrude_hb=1    itype_hb=1    $end
{Omega}d0
{Gh}d0
"""


def vm(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024


def run_hq2(binary, nk, depth, npade, Omega, Gh, crit=1e-10, timeout=3600, maxit=40000):
    root = Path(os.environ.get("HQ2_RUNDIR", Path.home() / "hq2cmp" / "runs"))
    wd = root / f"hb{nk}_{depth}_{npade}_{Omega}_{Gh}_{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    text = TEMPLATE.format(ntier=depth + 1, nk=nk, maxit=maxit, crit=f"{crit:.2E}", der=".false.",
                           meth=2, G=G, T=T, U=U, E=EPS, SPA=".false.")
    (wd / "input.gr").write_text(text + HB_GROUP.format(kT=T, npade=npade, Omega=Omega, Gh=Gh))
    t0 = time.perf_counter()
    with open(wd / "input.gr") as fi, open(wd / "out.gr", "w") as fo:
        try:
            rc = subprocess.run([binary], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=wd,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    wall = time.perf_counter() - t0
    out = (wd / "out.gr").read_text(errors="replace")
    g = lambda pat, conv=float: (lambda m: conv(m[-1]) if m else None)(re.findall(pat, out))
    table = re.findall(r"(?m)^\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$",
                       out.split("icor, cb, gamma")[1].split("relative discrepancy")[0]) \
        if "icor, cb, gamma" in out else []
    return dict(side="hq2", rc=rc, wall_s=wall,
                converged=rc == 0 and "converged after" in out and "NOT converge" not in out,
                iterations=g(r"(?:converged|stopped)\s+after\s+(\d+)", int),
                n_up=g(r"occupation, spin up =\s+([-\d.Ee+]+)"),
                peak_rss_MiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
                n_unknowns_complex=(lambda v: v // 2 if v else None)(g(r"length of \w+ vector\s+(\d+)", int)),
                hb_table=[[float(x) for x in r[1:]] for r in table], workdir=str(wd))


def run_ours(nk, depth, npade, Omega, Gh, rtol=1e-12):
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from nonmarkovian_neural_dynamics.compressed_heom import steady_state_compressed
    from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths
    from heat_bath import drude_heat_bath, HBAR
    rss0 = vm("VmRSS:")
    t0 = time.perf_counter()
    a = np.array([[0, 1], [0, 0]], complex)
    up = np.kron(a, np.eye(2)); dn = np.kron(np.diag([1.0, -1.0]), a)
    nup = up.conj().T @ up; ndn = dn.conj().T @ dn
    H = (EPS / HBAR) * (nup + ndn) + (U / HBAR) * nup @ ndn
    ex = lorentzian_pade_baths([dict(Q=op, gamma=G / HBAR, W=W / HBAR, mu=MU / HBAR, T=T / HBAR, Nk=nk)
                                for op in (up, dn)])
    ex = ex + drude_heat_bath(nup + ndn, Omega, Gh, T, npade)
    rho, info = steady_state_compressed(H, ex, depth + 1, rtol=rtol, max_depth_f=depth, max_depth_b=1)
    wall = time.perf_counter() - t0
    h = info["hierarchy"]
    return dict(side="ours", wall_s=wall, converged=bool(info["converged"]), iterations=info["iterations"],
                n_up=float(np.real(np.trace(nup @ rho))), peak_rss_MiB=vm("VmHWM:"), baseline_rss_MiB=rss0,
                ados=h.n_ado_total, unknowns=int(h.Nc if h.folded else h.N), folded=h.folded,
                charges=h.n_charges)


if __name__ == "__main__":
    side, outp = sys.argv[1], Path(sys.argv[2])
    for spec in sys.argv[3:]:
        p = spec.split(":")
        nk, depth = int(p[0]), int(p[1])
        npade = int(p[2]) if len(p) > 2 else 4
        Omega = float(p[3]) if len(p) > 3 else 0.5
        Gh = float(p[4]) if len(p) > 4 else 0.2
        rec = run_hq2(side.split(":", 1)[1], nk, depth, npade, Omega, Gh) if side.startswith("hq2") \
            else run_ours(nk, depth, npade, Omega, Gh)
        rec.update(case=f"anderson+hb:{nk}:{depth}:{npade}:{Omega}:{Gh}",
                   threads=os.environ.get("OMP_NUM_THREADS"))
        print(json.dumps({k: v for k, v in rec.items() if k != "hb_table"}), flush=True)
        if rec.get("hb_table"):
            print("hq2 heat-bath table:", rec["hb_table"])
        with open(outp, "a") as f:
            f.write(json.dumps(rec) + "\n")
