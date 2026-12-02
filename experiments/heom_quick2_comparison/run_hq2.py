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
0.1d0
0.03d0
0.05d0  0.05d0
5000.0
0.01

$para1    eup=-0.5d0    edown= -0.5d0    uu= 1.0d0     $end

$converge    maxit0={maxit}    crit= {crit}    $end

$jobinfo    lsparse=.true.    psdjob=T    ltrun_der={der}    $end

$method methodss={meth} $end

$field fieldtype=0 $end
1.0d-20 1.0d-20
"""

def run(binary, nk, depth, method, crit, root):
    der = method == "tfqmr_der"
    ntier = depth if der else depth + 1
    meth = 4 if method == "jacobi" else 2
    maxit = 200000 if method == "jacobi" else 40000
    wd = root / f"a{nk}_{depth}_{method}_{crit:.0e}_{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "input.gr").write_text(TEMPLATE.format(ntier=ntier, nk=nk, maxit=maxit, crit=f"{crit:.2E}",
                                                 der=".true." if der else ".false.", meth=meth))
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    with open(wd / "input.gr") as fi, open(wd / "out.gr", "w") as fo:
        p = subprocess.run([binary], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, cwd=wd)
    wall = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB, max over children so far
    out = (wd / "out.gr").read_text(errors="replace")
    g = lambda pat, conv=float: (lambda m: conv(m[-1]) if m else None)(re.findall(pat, out))
    rec = dict(case=f"anderson:{nk}:{depth}", method=method, crit=crit, rc=p.returncode,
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
    root = outp.parent / "hq2_runs"
    for spec in sys.argv[3:]:
        parts = spec.split(":")
        nk, depth, method = int(parts[0]), int(parts[1]), parts[2]
        crit = float(parts[3]) if len(parts) > 3 else 1e-10
        rec = run(binary, nk, depth, method, crit, root)
        print(json.dumps(rec), flush=True)
        with open(outp, "a") as f:
            f.write(json.dumps(rec) + "\n")
