"""Bosonic chain (lam sweep): rho(I - S P_BJ), rho(G) of the tier-(n-1) Neumann splitting, and
two-level GMRES.  Tests the prediction that block-Jacobi / Neumann fail when rho >= 1."""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
import qutip as qt
from qutip.solver.heom import HEOMSolver, DrudeLorentzBath
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, block_jacobi, gmres_right  # noqa
NS = 4
site = lambda op, k: qt.tensor(*([qt.qeye(2)] * k + [op] + [qt.qeye(2)] * (NS - k - 1)))
H = sum(1.0 * site(qt.sigmaz(), i) * site(qt.sigmaz(), i + 1) for i in range(NS - 1))
H += sum(0.7 * site(qt.sigmax(), i) + 0.3 * site(qt.sigmaz(), i) for i in range(NS)) + 0.25 * site(qt.sigmaz(), 0)
def rho(op, n):
    try:
        return float(abs(spla.eigs(spla.LinearOperator((n, n), matvec=op, dtype=complex), k=1, which="LM", tol=1e-6, maxiter=5000, return_eigenvectors=False)[0]))
    except Exception as e:  # noqa
        return repr(e)[:80]
out = {}
for lam in (0.05, 0.1, 0.25, 0.5):
    baths = [DrudeLorentzBath(site(qt.sigmaz(), k), lam=lam, gamma=1.0, T=0.5, Nk=1, tag=f"b{k}") for k in (0, NS - 1)]
    s = HEOMSolver(H, baths, max_depth=3, options={"progress_bar": ""}); d = 16
    L = rc.generator(s); R = ReducedSystem(L, list(s.ados.labels), d)
    n = R.size; S = R.explicit()
    P = block_jacobi(S, R.blk)
    rec = dict(lam=lam, reduced=n, rho_I_minus_S_PBJ=rho(lambda v: v - S @ (P @ v), n))
    x, its, info = gmres_right(R.op(), R.rhs(), P, maxiter=60); rec["BJ_iterations"] = its; rec["BJ_res_inf"] = rc.metrics(L, R.reconstruct(x), d)["res_inf"]
    x, its, info = gmres_right(R.op(), R.rhs(), None, maxiter=60); rec["none_iterations"] = its; rec["none_res_inf"] = rc.metrics(L, R.reconstruct(x), d)["res_inf"]
    for m, co in ((0, 0), (1, 1), (2, 2)):
        T2 = TwoLevelPreconditioner(R, order=m, coarse_order=co)
        if m == 0:
            nn = T2.Td.shape[0]
            rec["rho_G"] = rho(lambda v: -(T2.Tdinv @ (T2.T(v) - T2.Td @ v)), nn)
        Pop = spla.LinearOperator((n, n), matvec=T2.apply, dtype=complex)
        rec[f"two_level_m{m}_rho_I_minus_SP"] = rho(lambda v: v - S @ T2.apply(v), n)
        x, its, info = gmres_right(R.op(), R.rhs(), Pop, maxiter=60)
        rec[f"two_level_m{m}_iterations"] = its; rec[f"two_level_m{m}_res_inf"] = rc.metrics(L, R.reconstruct(x), d)["res_inf"]
    print(rec, flush=True); out[f"lam{lam}"] = rec
(HERE / "bosonic_two_level.json").write_text(json.dumps(out, indent=1))
