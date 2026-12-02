"""Python side of the paired Julia/Python validation (see bench_julia.jl for the Julia side).

Same models, same METHOD names, same settings as bench_julia.jl:
  * exact single-tier reduction with the trace functional ADDED to row 0
    (ReducedSystem(trace_mode="add"), the HEOMTierElimination.jl convention);
  * GMRES restart 100, rtol 1e-12, atol 1e-14, at most 5000 iterations, RIGHT preconditioning;
  * block Jacobi (bj) built from the explicit reduced matrix with sector inverses, identity on
    the tier-0 block (as HEOMTierElimination._block_jacobi);
  * inverses: sector (zero-preserving SectorBlockInverse) or spectral (SpectralDeepestInverse,
    preserve_zeros=True, applied matrix-free);
  * direct: SuperLU of the explicit reduced matrix (Julia: UMFPACK);
  * one BLAS thread; REPEATS runs (default 3) in one fresh child process per (case, method),
    model built in the parent; memory = peak RSS of the child minus its RSS after the
    arguments were unpickled (Linux: VmHWM after clear_refs; Windows: peak working set).

Usage: python bench_python.py CASE [CASE ...] [--methods "a;b"] [--repeats 3]
Appends one JSON line per (case, method) to results/python.jsonl."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in (ROOT / "benchmarks" / "heom_steady_state", ROOT / "src", ROOT / "experiments" / "consolidated",
          ROOT / "experiments" / "two_level"):
    sys.path.insert(0, str(p))
import bench, revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.two_level import (ReducedSystem, TwoLevelPreconditioner, block_jacobi,  # noqa: E402
                                                    gmres_right)
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse  # noqa: E402
import bench_consolidated as bc  # noqa: E402  (memory helpers)

RESTART, RTOL, ATOL, ITMAX = 100, 1e-12, 1e-14, 5000
METHODS = ["gmres:none:sector", "gmres:bj:sector", "gmres:none:spectral", "gmres:bj:spectral", "direct:none:sector",
           "gmres:twolevel:sector"]


def number_ops(dim):
    from qutip import destroy, qeye, sigmaz, tensor
    modes = int(np.log2(dim))
    ops = [tensor(*([sigmaz()] * k + [destroy(2)] + [qeye(2)] * (modes - k - 1))) for k in range(modes)]
    return [(o.dag() * o).full() for o in ops]


def build(case):
    kind, a, b = case.split(":")
    if kind == "bosonic":                                  # 4-spin chain; observables <sigma_z>
        from bench_two_level import bosonic
        from qutip import qeye, sigmaz, tensor
        solver, d = bosonic(lam=float(a), depth=int(b))
        sz = [tensor(*([qeye(2)] * k + [sigmaz()] + [qeye(2)] * (3 - k))).full() for k in range(4)]
        return rc.generator(solver).tocsr(), list(solver.ados.labels), d, None, sz   # no spectral runs
    nk, n = int(a), int(b)
    if kind == "anderson":
        solver = bench.build(nk, n)[0]; H = None; d = 4
    else:
        kw = dict(pair_meV=0.15, bx_meV=0.1) if kind == "parity" else {}
        solver, Hq, d = rc.build_ddot(nk, n, True, **kw)
        H = Hq.full()
    L = rc.generator(solver).tocsr()
    return L, list(solver.ados.labels), d, H, number_ops(d)


def solve(method, L, labels, d, H):
    kind, pc, inv = method.split(":")
    Dop = None
    if inv == "spectral":                                     # only the spectral inverse is built
        blk = d * d; tiers = np.array([sum(l) for l in labels])
        last = (np.flatnonzero(tiers == tiers.max())[:, None] * blk + np.arange(blk)).reshape(-1)
        Sinv = SpectralDeepestInverse(L[last][:, last], H, preserve_zeros=True)
        Dop = spla.LinearOperator((last.size, last.size), matvec=Sinv.apply, dtype=complex)
    R = ReducedSystem(L, labels, d, trace_mode="add", Dinv=Dop)   # default: sector D^-1
    b = R.rhs(); info = {}
    if kind == "direct":
        S = (R.A0 - R.B0 @ SectorDinv(R) @ R.C).tocsc()
        x = spla.splu(S).solve(b); info.update(iterations=0, solved=True)
    else:
        P = None
        if pc == "bj":
            S = (R.A0 - R.B0 @ SectorDinv(R) @ R.C).tocsr()
            P = block_jacobi(S, d * d)
        elif pc == "twolevel":
            P = TwoLevelPreconditioner(R, order=0, coarse_order=0).apply
        x, its, flag = gmres_right(R.op(), b, P, rtol=RTOL, atol=ATOL, restart=RESTART, maxiter=ITMAX // RESTART)
        info.update(iterations=its, solved=flag == 0)
    return R.reconstruct(x), info


def SectorDinv(R):
    """Explicit sector inverse (reused if R already holds it; built for the spectral runs,
    as HEOMTierElimination does for block Jacobi and the direct solve)."""
    if not isinstance(R.Dinv, spla.LinearOperator):
        return R.Dinv
    from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse
    return SectorBlockInverse(R.L[R.last][:, R.last], R.blk).M


def _child(conn, method, L, labels, d, H, nops, reps):
    try:
        base = bc._mem_reset_and_base()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); y, info = solve(method, L, labels, d, H); ts.append(time.perf_counter() - t0)
        peak = bc._mem_peak() - base
        rho = y[:d * d].reshape(d, d, order="F")              # column stacking, as Julia
        rec = dict(times_s=ts, median_s=float(np.median(ts)), iterations=info["iterations"], solved=info["solved"],
                   peak_increase_MiB=peak, res_inf=float(np.abs(L @ y).max()), trace_err=float(abs(np.trace(rho) - 1)),
                   rho0=[[float(z.real), float(z.imag)] for z in rho.reshape(-1, order="F")],
                   rho0_eigs=sorted(np.linalg.eigvalsh((rho + rho.conj().T) / 2).real.tolist()),
                   occupations=[float(np.trace(rho @ n).real) for n in nops],
                   exact_zeros=int(np.count_nonzero(y == 0)), length=int(y.size))
        conn.send(("ok", rec))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", {"error": repr(e)}))
    conn.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cases", nargs="+")
    ap.add_argument("--methods", default=";".join(METHODS)); ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    ctx = mp.get_context("fork" if bc.LINUX else "spawn")
    for case in a.cases:
        L, labels, d, H, nops = build(case)
        for method in a.methods.split(";"):
            if H is None and "spectral" in method:          # Anderson (diagonal D), bosonic: not run
                continue
            p_, c_ = ctx.Pipe(duplex=False)
            pr = ctx.Process(target=_child, args=(c_, method, L, labels, d, H, nops, a.repeats)); pr.start(); c_.close()
            st, rec = p_.recv() if p_.poll(3600) else ("timeout", {})
            pr.join(5)
            if pr.is_alive():
                pr.kill()
            rec = dict(case=case, method=method, language="python", unknowns=int(L.shape[0]), status=st,
                       env=rc.env_info(), **rec)
            with open(HERE / "results" / "python.jsonl", "a") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            print(f"python {case:14s} {method:20s} {st} {rec.get('median_s', float('nan')):8.3f} s it={rec.get('iterations')} "
                  f"solved={rec.get('solved')} res={rec.get('res_inf')} mem={rec.get('peak_increase_MiB', 0):.0f} MiB "
                  f"zeros={rec.get('exact_zeros')}", flush=True)


if __name__ == "__main__":
    main()
