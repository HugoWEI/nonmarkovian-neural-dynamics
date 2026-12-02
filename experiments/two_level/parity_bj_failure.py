"""Parity-only spinful double dot (N_k=1, n=2, 35k): why full-system GMRES + block Jacobi did not
converge (SciPy left preconditioning, 20000 its) while reduced + BJ(S) did.
Measured: rho(I - M P) for full/BJ, reduced/BJ(S), reduced/two-level; validated right-precond
GMRES iteration counts; magnitude of the tier-0 block spectrum."""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, block_jacobi, gmres_right  # noqa
def rho(op, n, which="LM"):
    return float(abs(spla.eigs(spla.LinearOperator((n, n), matvec=op, dtype=complex), k=1, which=which, tol=1e-6, maxiter=5000, return_eigenvectors=False)[0]))
out = {}
for model, kw in (("parity-only", dict(pair_meV=0.15, bx_meV=0.1)), ("number-conserving", {})):
    solver, Hq, d = rc.build_ddot(1, 2, True, **kw)
    L = rc.generator(solver); Lt = rc.with_trace_row(L, d).tocsr(); N = L.shape[0]
    R = ReducedSystem(L, list(solver.ados.labels), d); S = R.explicit(); n = R.size
    rec = dict(full=N, reduced=n)
    Pf = block_jacobi(Lt, d * d); Pr = block_jacobi(S, d * d)
    rec["rho_I_minus_L_PBJ_full"] = rho(lambda v: v - Lt @ (Pf @ v), N)
    rec["rho_I_minus_S_PBJ_reduced"] = rho(lambda v: v - S @ (Pr @ v), n)
    rec["tier0_block_norm"] = float(np.linalg.norm(Lt[:d*d, :d*d].toarray(), 2))
    b = np.zeros(N, complex); b[0] = 1
    x, its, info = gmres_right(spla.aslinearoperator(Lt), b, Pf, maxiter=100); rec["full_BJ_right"] = dict(iterations=its, res_inf=rc.metrics(L, x, d)["res_inf"])
    x, its, info = gmres_right(R.op(), R.rhs(), Pr, maxiter=100); rec["reduced_BJ_right"] = dict(iterations=its, res_inf=rc.metrics(L, R.reconstruct(x), d)["res_inf"])
    for m in (0, 1, 2):
        T2 = TwoLevelPreconditioner(R, order=m, coarse_order=m)
        rec[f"two_level_m{m}_rho"] = rho(lambda v: v - S @ T2.apply(v), n)
        x, its, info = gmres_right(R.op(), R.rhs(), spla.LinearOperator((n, n), matvec=T2.apply, dtype=complex), maxiter=100)
        rec[f"two_level_m{m}"] = dict(iterations=its, res_inf=rc.metrics(L, R.reconstruct(x), d)["res_inf"])
    print(model, rec, flush=True); out[model] = rec
(HERE / "parity_bj_failure.json").write_text(json.dumps(out, indent=1))
