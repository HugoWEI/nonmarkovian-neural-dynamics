"""Run HEOM-QUICK2 on the paper's Anderson model and record time, peak RSS, iterations,
final residual norm and <n_up>.

Model (identical to benchmarks/heom_steady_state/bench.py): U=1, eps=-0.5, one
Lorentzian lead (Gamma=0.1, W=5, kT=0.03, mu=0.05 meV) coupled spin-diagonally,
Pade decomposition with Nk poles + 1 Lorentzian pole per (sign, spin).

Usage: python3 -I run_hq2.py BIN OUT.jsonl  nk:depth:method[:crit] ...
  method = tfqmr      full hierarchy, depth `depth`            (ntier = depth+1)
         = tfqmr_der  TFQMR with ltrun_der=T: tier `depth` eliminated on the fly
                      (ntier = depth; exact Schur complement, same as ours)
         = jacobi     HEOM-QUICK2 Jacobi on the full hierarchy  (ntier = depth+1)
"""
import json, os, re, resource, subprocess, sys, time
from pathlib import Path

TEMPLATE = """     2
     {ntier}
     {nk}
     1
     2
     1
5.0d0
{G}d0
{T}d0
0.05d0  0.05d0
5000.0
0.01

$para1    eup={E}d0    edown= {E}d0    uu= {U}d0     $end

$converge    maxit0={maxit}    crit= {crit}    $end

$jobinfo    lsparse={SPA}    psdjob=T    ltrun_der={der}    $end

$method methodss={meth} $end

$field fieldtype=0 $end
1.0d-20 1.0d-20
"""

def run(binary, nk, depth, method, crit, root, G=0.1, T=0.03, U=1.0, timeout=600, EJF=None, maxit=None):
    """EJF: Jacobi damping shift e_jacobi as a multiple of HEOM-QUICK2's own suggested value
    (input option $jacobi lread_jacobi=T e_jacobi=... $end; read from a 1-iteration pre-run)."""
    E = -U / 2
    extra = ""
    if EJF is not None:
        pre = run(binary, nk, depth, "jacobi", crit, root, G, T, U, timeout, None, 1)
        ej = pre["suggested_ejac_meV"] * EJF
        extra = f"\n$jacobi lread_jacobi=.true. e_jacobi={ej:.10e} $end\n"
    der = method == "tfqmr_der"
    ntier = depth if der else depth + 1
    meth = {"jacobi": 4, "bicg": 0}.get(method, 2)
    maxit = int(maxit) if maxit else (200000 if method == "jacobi" else 40000)
    wd = root / f"a{nk}_{depth}_G{G}_T{T}_U{U}_{method}{'_ejf'+str(EJF) if EJF else ''}_{crit:.0e}_{os.getpid()}_{maxit or 0}"
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "input.gr").write_text(TEMPLATE.format(ntier=ntier, nk=nk, maxit=maxit, crit=f"{crit:.2E}",
                                                 der=".true." if der else ".false.", meth=meth, G=G, T=T, U=U, E=E,
                                                 SPA=".false." if method == "bicg" else ".true.") + extra)
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    with open(wd / "input.gr") as fi, open(wd / "out.gr", "w") as fo:
        try:
            p = subprocess.run([binary], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=wd, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    wall = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB, max over children so far
    out = (wd / "out.gr").read_text(errors="replace")
    g = lambda pat, conv=float: (lambda m: conv(m[-1]) if m else None)(re.findall(pat, out))
    rec = dict(case=f"anderson:{nk}:{depth}", method=method, crit=crit, rc=rc, G=G, kT=T, U=U, EJF=EJF,
               suggested_ejac_meV=g(r"suggested ejac\s+([-\d.Ee+]+)"),
               used_ejac_meV=g(r"ejac\s*=\s*([-\d.Ee+]+)"),
               converged=(rc == 0 and ("converged after" in out or "succesfully" in out or "converged, final norm" in out) and "NOT converge" not in out),
               wall_s=wall, peak_rss_MiB=rss / 1024, rss_is_running_max=rss <= before,
               n_up=g(r"occupation, spin up =\s+([-\d.Ee+]+)"),
               iterations=g(r"(?:converged|stopped)\s+after\s+(\d+)", int) if method != "jacobi" else g(r"residue norm\s+(\d+)", int),
               final_norm=g(r"final norm\s+([-\d.Ee+]+)") if method != "jacobi" else g(r"residue norm\s+\d+\s+([-\d.Ee+]+)"),
               matvecs=(lambda m: int(m[-1]) if m else None)(re.findall(r"(?m)^\s+\d+\s+(\d+)\s+[\d.]+E[-+]\d+\s+[\d.]+E[-+]\d+\s*$", out)),
               solver_s=g(r"leaving solve_\w+\s+([-\d.Ee+]+)"),
               n_unknowns_complex=(lambda v: v // 2 - 1 if v else None)(g(r"length of \w+ vector\s+(\d+)", int)),
               total_mem_MB_reported=g(r"Total memory used\s+([-\d.Ee+]+)"),
               threads=os.environ.get("OMP_NUM_THREADS"))
    return rec

if __name__ == "__main__":
    binary, outp = sys.argv[1], Path(sys.argv[2])
    # run directories on the native Linux filesystem: HEOM-QUICK2 flushes its output after every
    # line and writes scratch files, which is very slow on /mnt/c under WSL
    root = Path(os.environ.get("HQ2_RUNDIR", Path.home() / "hq2cmp" / "runs"))
    for spec in sys.argv[3:]:
        parts = spec.split(":")
        nk, depth, method = int(parts[0]), int(parts[1]), parts[2]
        crit = float(parts[3]) if len(parts) > 3 else 1e-10
        kw = {k: float(v) for k, v in (x.split("=") for x in parts[4:])}   # G= T= U= timeout=
        rec = run(binary, nk, depth, method, crit, root, **kw)
        print(json.dumps(rec), flush=True)
        with open(outp, "a") as f:
            f.write(json.dumps(rec) + "\n")
