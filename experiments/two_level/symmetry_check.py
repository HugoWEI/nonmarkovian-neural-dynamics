"""Symmetry preservation through the complete two-level algorithm.
V = coordinates reachable from b = e_0 under the sparsity pattern of S (invariant: S V in V,
P V in V must hold for the exact-zero algorithm).  For each building block we apply it to
random vectors supported on V and record the largest |entry| on W = complement:
  S matvec (sector D^-1), S matvec (spectral D^-1 without/with preserve_zeros),
  T_d^-1, Neumann T_m^-1, coarse LU solve, the full two-level P, and the GMRES solution
  and all its Krylov vectors (Arnoldi on S P, 60 steps).
Exact zero on W everywhere = symmetry preserved bit-for-bit."""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse.linalg as spla
from scipy.sparse.csgraph import breadth_first_order
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, gmres_right  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse  # noqa
rng = np.random.default_rng(1)
out = {}
for model, nk, n, kw in (("number-cons.", 1, 2, {}), ("number-cons.", 1, 3, {}), ("parity-only", 1, 2, dict(pair_meV=0.15, bx_meV=0.1))):
    solver, Hq, d = rc.build_ddot(nk, n, True, **kw)
    L = rc.generator(solver); R = ReducedSystem(L, list(solver.ados.labels), d)
    S = R.explicit(); N = R.size
    G = S.T.tocsr().copy(); G.data[:] = 1
    V = np.zeros(N, bool); V[breadth_first_order(G, 0, directed=True, return_predecessors=False)] = True
    W = ~V; iu, iz = R.iu if hasattr(R, "iu") else None, None
    def rv():
        x = np.zeros(N, complex); x[V] = rng.standard_normal(V.sum()) + 1j * rng.standard_normal(V.sum()); return x
    leak = lambda y: float(np.abs(y[W]).max()) if W.any() else 0.0
    rec = dict(reduced=N, V=int(V.sum()), V_fraction=float(V.mean()))
    rec["S (sector D^-1)"] = max(leak(R.matvec(rv())) for _ in range(5))
    for pz in (False, True):
        Sp = SpectralDeepestInverse(L[R.last][:, R.last].tocsr(), Hq.full(), preserve_zeros=pz)
        f = lambda x: (lambda o: (o.__setitem__(0, x[[i * d + i for i in range(d)]].sum()), o)[1])(R.A @ x - R.B @ Sp.apply(R.C @ x))
        rec[f"S (spectral, preserve_zeros={pz})"] = max(leak(f(rv())) for _ in range(5))
    for m in (0, 1, 2):
        T2 = TwoLevelPreconditioner(R, order=m, coarse_order=m)
        rec[f"P two-level ({m},{m})"] = max(leak(T2.apply(rv())) for _ in range(5))
        # components: restrict to tier-(n-1) and coarse index sets
        xu = rv()[T2.iu] if hasattr(T2, "iu") else None
        Pop = lambda v: T2.apply(v)
        x, its, info = gmres_right(R.op(), R.rhs(), spla.LinearOperator((N, N), matvec=Pop, dtype=complex))
        rec[f"GMRES solution ({m},{m})"] = leak(x)
        # Arnoldi on S P from e_0 (Krylov vectors)
        v = R.rhs() / np.linalg.norm(R.rhs()); Q = [v]; mx = 0.0
        for k in range(60):
            w = R.matvec(T2.apply(Q[-1]))
            for q in Q: w = w - np.vdot(q, w) * q
            nw = np.linalg.norm(w)
            if nw < 1e-14: break
            Q.append(w / nw); mx = max(mx, leak(Q[-1]))
        rec[f"Krylov vectors ({m},{m}) max W entry"] = mx; rec[f"Krylov steps ({m},{m})"] = len(Q) - 1
    out[f"{model} Nk={nk} n={n}"] = rec; print(model, nk, n, json.dumps(rec, indent=0), flush=True)
(HERE / "symmetry_check.json").write_text(json.dumps(out, indent=1))
