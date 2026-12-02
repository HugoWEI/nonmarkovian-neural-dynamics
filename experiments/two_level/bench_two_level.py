"""Benchmark: two-level (approximate recursive elimination) preconditioner vs
  full GMRES (no preconditioner), full GMRES + block Jacobi (right), reduced GMRES (none),
  reduced GMRES + BJ(S) (right), reduced direct solve (existing single-tier reduction),
  two-level GMRES with (order, coarse order) = (0,0), (1,1), (2,2).
All GMRES: SciPy gmres, restart 100, rtol 1e-12, atol 1e-14, right preconditioning (exact
system is the target; residual reported is that of the reconstructed full hierarchy, L y with
the trace row).  Each method runs in a forked child (rc.run_measured): wall time, peak RSS
increase.  setup_s / apply_s (mean of 5 applications) / iterations reported by the method.
Usage: python bench_two_level.py [--quick] ; writes bench_two_level.json incrementally."""
import json, sys, time
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
import qutip as qt
from qutip.solver.heom import HEOMSolver, DrudeLorentzBath
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import bench, revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, block_jacobi, gmres_right  # noqa
MAXIT = 50          # restarts of 100 -> at most 5000 iterations
TIMEOUT = 1200


def t_apply(f, n, k=5):
    v = np.random.default_rng(0).standard_normal(n) + 0j
    t0 = time.perf_counter()
    for _ in range(k): f(v)
    return (time.perf_counter() - t0) / k


def m_full_none(L, labels, d):
    Lt = rc.with_trace_row(L, d).tocsr(); b = rc.rhs_vec(L.shape[0])
    x, its, info = gmres_right(spla.aslinearoperator(Lt), b, None, maxiter=MAXIT)
    return dict(setup_s=0.0, apply_s=0.0, iterations=its, converged=info == 0, **rc.metrics(L, x, d))


def m_full_bj(L, labels, d):
    t0 = time.perf_counter(); Lt = rc.with_trace_row(L, d).tocsr(); P = block_jacobi(Lt, d * d); ts = time.perf_counter() - t0
    x, its, info = gmres_right(spla.aslinearoperator(Lt), rc.rhs_vec(L.shape[0]), P, maxiter=MAXIT)
    return dict(setup_s=ts, apply_s=t_apply(lambda v: P @ v, L.shape[0]), iterations=its, converged=info == 0, **rc.metrics(L, x, d))


def m_red_none(L, labels, d):
    R = ReducedSystem(L, labels, d)
    x, its, info = gmres_right(R.op(), R.rhs(), None, maxiter=MAXIT)
    return dict(setup_s=R.setup_s, apply_s=0.0, iterations=its, converged=info == 0, **rc.metrics(L, R.reconstruct(x), d))


def m_red_bj(L, labels, d):
    R = ReducedSystem(L, labels, d); t0 = time.perf_counter(); P = block_jacobi(R.explicit(), d * d); ts = R.setup_s + time.perf_counter() - t0
    x, its, info = gmres_right(R.op(), R.rhs(), P, maxiter=MAXIT)
    return dict(setup_s=ts, apply_s=t_apply(lambda v: P @ v, R.size), iterations=its, converged=info == 0, **rc.metrics(L, R.reconstruct(x), d))


def m_red_direct(L, labels, d):
    t0 = time.perf_counter(); y, lu_nnz, s_nnz, t_inv = rc.solve_reduced_direct(L, labels, d)
    return dict(setup_s=time.perf_counter() - t0, apply_s=0.0, iterations=0, converged=True, lu_nnz=lu_nnz, **rc.metrics(L, y, d))


def m_two_level(m, co):
    def f(L, labels, d):
        R = ReducedSystem(L, labels, d); T2 = TwoLevelPreconditioner(R, order=m, coarse_order=co)
        ts = R.setup_s + T2.setup_s
        P = spla.LinearOperator((R.size, R.size), matvec=T2.apply, dtype=complex)
        x, its, info = gmres_right(R.op(), R.rhs(), P, maxiter=MAXIT)
        return dict(setup_s=ts, apply_s=t_apply(T2.apply, R.size), iterations=its, converged=info == 0,
                    coarse_size=T2.coarse_size, coarse_lu_nnz=T2.coarse_lu_nnz, **rc.metrics(L, R.reconstruct(x), d))
    return f


METHODS = {"full GMRES": m_full_none, "full GMRES + BJ": m_full_bj, "reduced GMRES": m_red_none,
           "reduced GMRES + BJ(S)": m_red_bj, "reduced direct": m_red_direct,
           "two-level (0,0)": m_two_level(0, 0), "two-level (1,1)": m_two_level(1, 1), "two-level (2,2)": m_two_level(2, 2)}


def bosonic(lam=0.5, depth=3):
    NS = 4
    site = lambda op, k: qt.tensor(*([qt.qeye(2)] * k + [op] + [qt.qeye(2)] * (NS - k - 1)))
    H = sum(1.0 * site(qt.sigmaz(), i) * site(qt.sigmaz(), i + 1) for i in range(NS - 1))
    H += sum(0.7 * site(qt.sigmax(), i) + 0.3 * site(qt.sigmaz(), i) for i in range(NS)) + 0.25 * site(qt.sigmaz(), 0)
    baths = [DrudeLorentzBath(site(qt.sigmaz(), k), lam=lam, gamma=1.0, T=0.5, Nk=1, tag=f"b{k}") for k in (0, NS - 1)]
    return HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""}), 16


def cases(quick):
    an = [(3, 3), (3, 4)] if quick else [(3, 3), (3, 4), (7, 3), (5, 4), (7, 4)]
    for nk, n in an:
        yield f"Anderson Nk={nk} n={n}", (lambda nk=nk, n=n: (bench.build(nk, n)[0], 4))
    for model, kw in (("number-cons.", {}), ("parity-only", dict(pair_meV=0.15, bx_meV=0.1))):
        for nk, n in ([(1, 2)] if quick else [(1, 2), (2, 2), (1, 3)]):
            yield f"spinful dd {model} Nk={nk} n={n}", (lambda nk=nk, n=n, kw=kw: rc.build_ddot(nk, n, True, **kw)[::2])
    yield "bosonic chain lam=0.5 n=3", bosonic


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    dest = HERE / ("bench_two_level_quick.json" if quick else "bench_two_level.json")
    out = dict(env=rc.env_info(), settings=dict(restart=100, rtol=1e-12, atol=1e-14, max_iterations=MAXIT * 100, timeout_s=TIMEOUT), cases={})
    for name, builder in cases(quick):
        solver, d = builder(); L = rc.generator(solver); labels = list(solver.ados.labels)
        rec = dict(unknowns=L.shape[0])
        for mname, f in METHODS.items():
            st, dt, mem, res = rc.run_measured(f, L, labels, d, timeout=TIMEOUT)
            rec[mname] = dict(status=st, total_s=dt, peak_MiB=mem, **(res if isinstance(res, dict) else {"error": res}))
            r = rec[mname]
            print(f"{name:38s} {mname:24s} {st:8s} total={dt if dt is None else round(dt,3)} it={r.get('iterations')} "
                  f"res={r.get('res_inf')} mem={mem if mem is None else round(mem,1)}", flush=True)
        out["cases"][name] = rec; dest.write_text(json.dumps(out, indent=1))
        del solver, L
