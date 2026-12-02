"""Controlled comparison of the recursive-elimination solvers from the two investigations.

Methods (all solve the exact stationary equations; residuals are those of the reconstructed
full hierarchy):
  full GMRES + BJ        block Jacobi on the full generator (identity on tier 0), right prec.
  reduced GMRES + BJ(S)  ordinary block Jacobi on the single-tier reduction S, right prec.
  two-level (m,m)        two-level preconditioner, Neumann order m, coarse order m, GMRES
  R2 refine m            approximate second elimination + residual correction
                         (x <- x + Pc_m (b - S x)); Pc_m is the SAME operator as two-level (m,m)

Identical for every method: generator (built once per case in the parent), trace convention
(row 0 replaced by the trace functional), symmetry handling (no restriction to the reachable
subspace; every block inverse is the zero-preserving SectorBlockInverse), stopping rule
||b - S x||_2 <= max(1e-12 ||b||, 1e-14), GMRES restart 100 with at most 5000 iterations,
residual correction at most 200 steps, OPENBLAS/OMP threads = 1, and memory = increase of
peak RSS (VmHWM reset through /proc/self/clear_refs) in a fresh forked child per run.
Times: setup (reduction + preconditioner) and solve measured inside the child; model and
generator assembly excluded.  Each converged method is repeated --repeats times (fresh child
each time, methods interleaved); failed runs are not repeated.

Accuracy: full-hierarchy ||L y||_inf (trace row), relative residual, |Tr rho_0 - 1|, and the
max |difference| of rho_0 and of the whole ADO vector against the most accurate converged run
of the same case.

Usage: python bench_consolidated.py CASE [CASE ...] [--repeats 3] [--methods 'a;b'] [--tag x]
CASE examples: anderson:5:4  parity:1:3  bosonic:0.1:5   (see common.build)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, gc, json, multiprocessing as mp, sys, time
import numpy as np, scipy.sparse.linalg as spla
from common import HERE, build, rc
from nonmarkovian_neural_dynamics.two_level import (ReducedSystem, TwoLevelPreconditioner, block_jacobi,
                                                    gmres_right, residual_correction)

RTOL, ATOL, RESTART, MAXRESTARTS, RC_MAXIT, TIMEOUT = 1e-12, 1e-14, 100, 50, 200, 900


def _true_res(Aop, x, b):
    return float(np.linalg.norm(b - Aop @ x) / np.linalg.norm(b))


def m_full_bj(L, labels, d):
    t0 = time.perf_counter(); Lt = rc.with_trace_row(L, d).tocsr(); P = block_jacobi(Lt, d * d)
    t1 = time.perf_counter(); b = rc.rhs_vec(L.shape[0]); A = spla.aslinearoperator(Lt)
    x, its, info = gmres_right(A, b, P, rtol=RTOL, atol=ATOL, restart=RESTART, maxiter=MAXRESTARTS)
    t2 = time.perf_counter()
    return dict(setup_s=t1 - t0, solve_s=t2 - t1, iterations=its, converged=info == 0, solver_res=_true_res(A, x, b)), x


def m_red_bj(L, labels, d):
    t0 = time.perf_counter(); R = ReducedSystem(L, labels, d); P = block_jacobi(R.explicit(), d * d)
    t1 = time.perf_counter(); A = R.op(); b = R.rhs()
    x, its, info = gmres_right(A, b, P, rtol=RTOL, atol=ATOL, restart=RESTART, maxiter=MAXRESTARTS)
    t2 = time.perf_counter()
    return dict(setup_s=t1 - t0, solve_s=t2 - t1, iterations=its, converged=info == 0,
                solver_res=_true_res(A, x, b), reduced_size=R.size), R.reconstruct(x)


def _two_level_setup(L, labels, d, m):
    t0 = time.perf_counter(); R = ReducedSystem(L, labels, d); T2 = TwoLevelPreconditioner(R, order=m, coarse_order=m)
    return R, T2, time.perf_counter() - t0


def m_two_level(m):
    def f(L, labels, d):
        R, T2, ts = _two_level_setup(L, labels, d, m); A = R.op(); b = R.rhs(); t1 = time.perf_counter()
        x, its, info = gmres_right(A, b, T2.apply, rtol=RTOL, atol=ATOL, restart=RESTART, maxiter=MAXRESTARTS)
        t2 = time.perf_counter()
        return dict(setup_s=ts, solve_s=t2 - t1, iterations=its, converged=info == 0, solver_res=_true_res(A, x, b),
                    reduced_size=R.size, coarse_size=T2.coarse_size, coarse_lu_nnz=T2.coarse_lu_nnz), R.reconstruct(x)
    return f


def m_r2(m):
    def f(L, labels, d):
        R, T2, ts = _two_level_setup(L, labels, d, m); A = R.op(); b = R.rhs(); t1 = time.perf_counter()
        x, its, info, hist = residual_correction(A, b, T2.apply, rtol=RTOL, atol=ATOL, maxiter=RC_MAXIT)
        t2 = time.perf_counter()
        contr = float(np.median(np.array(hist[1:]) / np.array(hist[:-1]))) if len(hist) > 2 else None
        return dict(setup_s=ts, solve_s=t2 - t1, iterations=its, converged=info == 0, solver_res=hist[-1],
                    one_shot_res=hist[0], contraction=contr, reduced_size=R.size, coarse_size=T2.coarse_size,
                    coarse_lu_nnz=T2.coarse_lu_nnz), R.reconstruct(x)
    return f


METHODS = {"full GMRES + BJ": m_full_bj, "reduced GMRES + BJ(S)": m_red_bj,
           "two-level (0,0)": m_two_level(0), "two-level (1,1)": m_two_level(1), "two-level (2,2)": m_two_level(2),
           "R2 refine m=0": m_r2(0), "R2 refine m=1": m_r2(1), "R2 refine m=2": m_r2(2)}


LINUX = sys.platform.startswith("linux") and os.environ.get("BENCH_FORCE_SPAWN") != "1"


def _mem_reset_and_base():
    """Linux: reset the peak-RSS counter and return current RSS (MiB).  Elsewhere (Windows,
    macOS): fresh spawned child, so return current RSS; the peak then also covers unpickling
    the arguments, which happens before this call, so it is excluded only approximately."""
    gc.collect()
    if LINUX:
        import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return rc._vm("VmRSS:")
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def _mem_peak():
    if LINUX:
        return rc._vm("VmHWM:")
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20      # Windows: peak working set


def _child(conn, mname, L, labels, d):
    try:
        base = _mem_reset_and_base()
        info, y = METHODS[mname](L, labels, d)
        info["peak_MiB"] = _mem_peak() - base
        info["total_s"] = info["setup_s"] + info["solve_s"]
        info.update(rc.metrics(L, y, d))
        conn.send(("ok", info, y))
    except MemoryError:
        conn.send(("oom", None, None))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", {"error": repr(e)}, None))
    conn.close()


def run(mname, L, labels, d):
    ctx = mp.get_context("fork" if LINUX else "spawn"); a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(b, mname, L, labels, d)); p.start(); b.close()
    res = ("timeout", None, None)
    if a.poll(TIMEOUT):
        try:
            res = a.recv()
        except EOFError:
            res = ("killed", None, None)
    p.join(5)
    if p.is_alive():
        p.kill(); p.join()
    if res[0] in ("timeout", "killed") and p.exitcode not in (0, None):
        res = (f"killed (exit {p.exitcode}, likely out of memory)" if p.exitcode == -9 else f"died (exit {p.exitcode})", None, None)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cases", nargs="+"); ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--methods", default=";".join(METHODS), help="semicolon-separated"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); methods = a.methods.split(";")
    for case in a.cases:
        dest = HERE / "results" / f"{case.replace(':', '_')}{a.tag}.json"; dest.parent.mkdir(exist_ok=True)
        solver, d = build(case); L = rc.generator(solver).tocsr(); labels = list(solver.ados.labels); del solver
        out = dict(case=case, unknowns=L.shape[0], d=d, depth=max(sum(l) for l in labels), env=rc.env_info(),
                   settings=dict(rtol=RTOL, atol=ATOL, restart=RESTART, max_gmres_its=RESTART * MAXRESTARTS,
                                 max_rc_steps=RC_MAXIT, timeout_s=TIMEOUT, trace="replace row 0",
                                 symmetry="none imposed; SectorBlockInverse everywhere", repeats=a.repeats),
                   runs={m: [] for m in methods})
        best = {}; alive = set(methods)
        for rep in range(a.repeats):
            for m in methods:
                if m not in alive:
                    continue
                st, info, y = run(m, L, labels, d)
                rec = dict(status=st, **(info or {}))
                out["runs"][m].append(rec)
                ok = st == "ok" and rec.get("converged")
                if not ok:
                    alive.discard(m)
                if st == "ok" and y is not None and (m not in best or rec["res_rel"] < best[m][0]):
                    best[m] = (rec["res_rel"], y)
                print(f"{case:16s} rep{rep} {m:22s} {st:6s} conv={rec.get('converged')} it={rec.get('iterations')} "
                      f"setup={rec.get('setup_s', 0):.3g} solve={rec.get('solve_s', 0):.3g} mem={rec.get('peak_MiB', 0):.0f} "
                      f"res={rec.get('res_inf')}", flush=True)
                dest.write_text(json.dumps(out, indent=1, default=float))
        conv = {m: v for m, v in best.items() if out["runs"][m][0].get("converged")}
        if conv:
            ref_m = min(conv, key=lambda k: conv[k][0]); yref = conv[ref_m][1]; blk = d * d
            out["reference_method"] = ref_m
            for m, (_, y) in best.items():
                out.setdefault("accuracy_vs_reference", {})[m] = dict(
                    max_abs_diff=float(np.abs(y - yref).max()),
                    rho0_max_abs_diff=float(np.abs(y[:blk] - yref[:blk]).max()))
        dest.write_text(json.dumps(out, indent=1, default=float))
        del L, best


if __name__ == "__main__":
    main()
