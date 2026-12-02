"""Numerical checks of Appendix B (approximate second elimination), regenerated.

The original analysis scripts and raw results of these checks were not archived; this
script recomputes every number quoted in the "Numerical checks" paragraph of Appendix B
with the repository's own solver code (src/nonmarkovian_neural_dynamics/two_level.py).

Per case (one process per case, so that memory figures belong to that case):
  * reference: exact solve of the trace-augmented single reduction S_E (SuperLU)
  * for each Neumann order m: approximate second elimination x_m = P_m e_x
    (TwoLevelPreconditioner with order = coarse_order = m), its relative error, the
    a-posteriori estimate ||delta_2|| / ||x_m|| with delta_2 = x_2 - x_1, x_1 = x_m,
    one-shot relative errors of <n_up>, <n_up n_dn> and (two-lead cases) the lead current
  * residual correction x_{k+1} = x_k + P_m (e_x - S_E x_k) to ||r||_2 <= 1e-12:
    steps, median contraction of the residual, max |Tr rho_0 - 1| over all steps,
    final relative agreement of the observables with the reference
  * small cases: spectral radius of I - P_m S_E (ARPACK) for comparison with the contraction
  * optionally (R2ex): the exact second Schur complement M = S_zz - S_zv T^{-1} S_vz,
    formed explicitly; wall time and peak resident-set increase (measured in a child process)

Cases: "a{Nk}_{N}" one-lead Anderson model of the manuscript (bench.build, T/Gamma = 0.3),
       "t{Nk}_{N}" two-lead model (revision_checks.build_two_lead, U = 1 meV, V = 0.2 meV).

Usage (one BLAS thread, as for all benchmarks):
  OPENBLAS_NUM_THREADS=1 python experiments/second_elimination/regenerate_appB.py CASE [CASE ...]
Results are appended to experiments/second_elimination/results.jsonl; summarise with
  python experiments/second_elimination/summarise_appB.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "heom_steady_state"))

from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner  # noqa: E402

DIM = 4
RTOL = 1e-12
ORDERS = {"a1_3": (0, 1, 3)}          # small case: the contraction check of the appendix
DEFAULT_ORDERS = (0, 1, 2)


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build(case):
    import bench
    kind, (nk, n) = case[0], map(int, case[1:].split("_"))
    from qutip import destroy, qeye, sigmaz, tensor
    if kind == "a":
        solver, nup, _ = bench.build(nk, n)
        dn = tensor(sigmaz(), destroy(2)); ndn = dn.dag() * dn
    else:
        import revision_checks as rc
        solver, (nup, ndn) = rc.build_two_lead(nk, n, bench.U, 0.2)
    L = bench.generator(solver)
    labels = [list(map(int, l)) for l in solver.ados.labels]
    return solver, L, labels, {"n_up": nup, "n_up_n_dn": nup * ndn}


def observables(case, solver, R, x, ops):
    y = R.reconstruct(x)
    rho0 = y[:DIM * DIM].reshape(DIM, DIM, order="F")
    out = {k: float(np.real(np.trace(op.full() @ rho0))) for k, op in ops.items()}
    if case[0] == "t":
        import revision_checks as rc
        out["current_L"] = rc.lead_current(solver, y, "L", DIM)
    return out


def trace_err(x):
    return abs(sum(x[i * DIM + i] for i in range(DIM)) - 1.0)


def rel(a, b):
    return abs(a - b) / abs(b)


def exact_second_schur(case, q):
    """Child process: form M = S_zz - S_zv T^{-1} S_vz explicitly; report time and memory."""
    solver, L, labels, ops = build(case)
    R = ReducedSystem(L, labels, DIM, trace_mode="add")
    S = R.explicit().tocsr()
    base = rss_mib(); t0 = time.perf_counter()
    T = S[R.iu][:, R.iu].tocsc(); Svz = S[R.iu][:, R.iz].toarray()
    lu = spla.splu(T)
    M = S[R.iz][:, R.iz].toarray() - S[R.iz][:, R.iu] @ lu.solve(Svz)
    z = np.linalg.solve(M, R.rhs()[R.iz])
    dt = time.perf_counter() - t0
    x_ref = spla.spsolve(S.tocsc(), R.rhs())
    q.put(dict(case=case, method="R2ex", seconds=dt, peak_increase_MiB=rss_mib() - base,
               full_unknowns=L.shape[0], reduced_unknowns=R.size, coarse_unknowns=len(R.iz),
               rel_err_z=float(np.linalg.norm(z - x_ref[R.iz]) / np.linalg.norm(x_ref[R.iz]))))


def run_case(case, with_r2ex):
    solver, L, labels, ops = build(case)
    R = ReducedSystem(L, labels, DIM, trace_mode="add")
    S = R.explicit().tocsr(); b = R.rhs()
    x = spla.spsolve(S.tocsc(), b)
    obs_ref = observables(case, solver, R, x, ops)
    recs = []
    for m in ORDERS.get(case, DEFAULT_ORDERS):
        P = TwoLevelPreconditioner(R, order=m, coarse_order=m)
        # approximate second elimination and the first correction
        x1 = P.apply(b)
        x2 = x1 + P.apply(b - S @ x1)
        true_rel = np.linalg.norm(x - x1) / np.linalg.norm(x)
        est_rel = np.linalg.norm(x2 - x1) / np.linalg.norm(x1)
        obs1 = observables(case, solver, R, x1, ops)
        # residual correction to convergence
        xk = x1; r = b - S @ xk; hist = [np.linalg.norm(r)]; tr = [trace_err(xk)]
        tol = RTOL * np.linalg.norm(b)
        while hist[-1] > tol and len(hist) < 200:
            xk = xk + P.apply(r); r = b - S @ xk
            hist.append(np.linalg.norm(r)); tr.append(trace_err(xk))
        obsk = observables(case, solver, R, xk, ops)
        ratios = np.array(hist[1:]) / np.array(hist[:-1])
        rec = dict(case=case, method=f"R2_m{m}", m=m, full_unknowns=L.shape[0],
                   reduced_unknowns=R.size, coarse_unknowns=len(R.iz),
                   true_rel_err=float(true_rel), est_rel_err=float(est_rel),
                   est_over_true=float(est_rel / true_rel),
                   oneshot_obs_rel_err={k: rel(obs1[k], obs_ref[k]) for k in obs_ref},
                   rc_steps=len(hist) - 1, rc_converged=bool(hist[-1] <= tol),
                   rc_contraction_median=float(np.median(ratios)) if len(ratios) else None,
                   rc_contraction_last=float(ratios[-1]) if len(ratios) else None,
                   max_trace_err=float(max(tr)),
                   final_obs_rel_err={k: rel(obsk[k], obs_ref[k]) for k in obs_ref},
                   obs_ref=obs_ref)
        if R.size <= 20000:   # predicted contraction: spectral radius of I - P S_E
            op = spla.LinearOperator((R.size,) * 2, dtype=complex,
                                     matvec=lambda v: v - P.apply(S @ v))
            ev = spla.eigs(op, k=1, which="LM", return_eigenvectors=False, tol=1e-10,
                           maxiter=20000)
            rec["rho_I_minus_PS"] = float(abs(ev[0]))
        recs.append(rec)
        print(json.dumps({k: rec[k] for k in ("case", "method", "est_over_true", "rc_steps",
                                              "rc_contraction_median", "max_trace_err")}))
    if with_r2ex:
        q = mp.get_context("fork").Queue()
        p = mp.get_context("fork").Process(target=exact_second_schur, args=(case, q))
        p.start(); recs.append(q.get()); p.join()
        print(json.dumps(recs[-1]))
    return recs


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    r2ex = "--r2ex" in sys.argv
    import platform, qutip, scipy
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               qutip=qutip.__version__, machine=platform.platform(), date=time.strftime("%Y-%m-%d"))
    with open(HERE / "results.jsonl", "a") as f:
        for case in args:
            for rec in run_case(case, r2ex):
                rec["env"] = env; f.write(json.dumps(rec) + "\n")
