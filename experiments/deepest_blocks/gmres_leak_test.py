"""Point 2, discriminating test of the hypothesis 'spectral D^-1 leaks rounding-level components
out of the symmetry-invariant subspace, and GMRES (which normalises every new Krylov
vector) promotes them to full basis directions'.

Predictions if the hypothesis is right:
  (a) multiplicative noise w*(1+eps*xi) (keeps exact zeros) does NOT change the count;
  (b) additive noise w + eps*||w||/sqrt(n)*xi (fills zeros) DOES increase it, even at 1e-16;
  (c) the spectral output with entries outside the dense inverse's support set to zero
      gives the dense count back;
  (d) in the spectral run, the norm of each Krylov vector outside the support reached by
      the dense run grows from ~1e-16 to O(1); in the dense run it stays exactly 0.
Same solver as gmres_discrepancy.py (validated), restart 100 and unrestarted, rtol 1e-12.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
src = (HERE / "gmres_discrepancy.py").read_text()
ns = {"np": np}; exec(src[src.index("def gmres_m"):src.index('if __name__ != "__main__"')], ns)
gmres_m = ns["gmres_m"]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse  # noqa: E402

solver, Hq, d = rc.build_ddot(1, 2, True)
L = rc.generator(solver); keep, last = rc.split(list(solver.ados.labels), d * d)
A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
Dd = rc.block_diag_inv(D, d * d); Sp = SpectralDeepestInverse(D, Hq.full())
tr = np.array([i * d + i for i in range(d)])
rng = np.random.default_rng(3)


def mv_with(apply):
    def mv(x):
        o = A @ x - B @ apply(C @ x); o[0] = x[tr].sum(); return o
    return mv


def mult(eps):
    return lambda v: (lambda w: w * (1 + eps * np.exp(2j * np.pi * rng.random(w.size))))(Dd @ v)


def addn(eps):
    def f(v):
        w = Dd @ v
        xi = rng.normal(size=w.size) + 1j * rng.normal(size=w.size)
        return w + eps * np.linalg.norm(w) / np.sqrt(w.size) * xi / np.sqrt(2)
    return f


def spectral_masked(v):
    w = Sp.apply(v)
    return w * (np.abs(Dd @ v) > 0)   # keep only entries where the exact (dense) result is nonzero


b = np.zeros(A.shape[0], complex); b[0] = 1
out = {}
for name, f in [("dense", Dd.__matmul__), ("spectral", Sp.apply), ("spectral_masked_to_dense_support", spectral_masked)]:
    its = [gmres_m(mv_with(f), b, m)[1] for m in (100, 3000)]
    out[name] = dict(restart100=its[0], unrestarted=its[1]); print(name, its, flush=True)
for eps in (1e-16, 1e-14, 1e-12):
    out[f"multiplicative eps={eps:g}"] = [gmres_m(mv_with(mult(eps)), b, 100)[1] for _ in range(3)]
    out[f"additive eps={eps:g}"] = [gmres_m(mv_with(addn(eps)), b, 100)[1] for _ in range(3)]
    print(eps, out[f"multiplicative eps={eps:g}"], out[f"additive eps={eps:g}"], flush=True)

# (d) leakage along the Krylov sequence: support of the dense run
_, _, _, _, Vd = gmres_m(mv_with(Dd.__matmul__), b, 100, keep_basis=True)
support = np.any(np.abs(Vd) > 0, axis=1)
_, _, _, _, Vs = gmres_m(mv_with(Sp.apply), b, 100, keep_basis=True)
leak = np.linalg.norm(Vs[~support, :], axis=0)
out["support_size_of_dense_krylov_space"] = int(support.sum())
out["reduced_unknowns"] = int(A.shape[0])
out["spectral_krylov_norm_outside_dense_support"] = {f"v{k}": float(leak[k]) for k in (0, 1, 2, 5, 10, 20, 40, 60, 80, 99) if k < leak.size}
out["dense_krylov_norm_outside_support"] = float(np.linalg.norm(Vd[~support, :]))
print(json.dumps(out, indent=1))
Path(__file__).with_name("gmres_leak_test.json").write_text(json.dumps(out, indent=1))
