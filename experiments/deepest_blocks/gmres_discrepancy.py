"""Point 2 (v2: complex Givens rotation fixed; v1 kept as gmres_discrepancy_v1_buggy_givens.py): why do iteration counts differ between dense, sector and spectral D^{-1}?

Observation (SciPy gmres, restart 100, rtol 1e-12, spinful double dot d = 16, N_k = 1,
depth 2): dense 323, sector 322, spectral 526 iterations; at depth 3: 723 / 713 / 750.

Here everything is controlled: a plain restarted GMRES(m) written below (Arnoldi with
modified Gram-Schmidt and one reorthogonalisation, Givens rotations), zero initial guess,
identical right-hand side, restart length, stopping test on the TRUE residual computed at
each restart and at the end, and full recording of
  * the Arnoldi residual estimate after every inner iteration,
  * the true residual ||b - S x|| at each restart,
  * the differences between the operators applied to the same vectors (random vectors and
    the first Krylov basis of the dense run).
Then: unrestarted GMRES with each operator; and the dense operator with controlled
relative perturbations eps (elementwise random phase noise on D^{-1} v), to measure how
sensitive the restarted iteration count is to perturbations of known size.
Writes gmres_discrepancy.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa: E402


def gmres_m(mv, b, m, rtol=1e-12, max_cycles=200, keep_basis=False):
    n = b.size; x = np.zeros(n, complex); nb = np.linalg.norm(b)
    est, true_res, total, basis = [], [], 0, None
    r = b - mv(x); beta = np.linalg.norm(r); true_res.append(beta / nb)
    for cycle in range(max_cycles):
        if beta <= rtol * nb:
            break
        V = np.zeros((n, m + 1), complex); Hh = np.zeros((m + 1, m), complex)
        cs = np.zeros(m, complex); sn = np.zeros(m, complex); g = np.zeros(m + 1, complex)
        V[:, 0] = r / beta; g[0] = beta; k_used = 0
        for k in range(m):
            w = mv(V[:, k])
            for _ in range(2):                                  # MGS + reorthogonalisation
                for j in range(k + 1):
                    h = np.vdot(V[:, j], w); Hh[j, k] += h; w -= h * V[:, j]
            Hh[k + 1, k] = np.linalg.norm(w)
            if Hh[k + 1, k] > 0:
                V[:, k + 1] = w / Hh[k + 1, k]
            # complex Givens rotation G = [[conj(c), conj(s)], [-s, c]], c = a/r, s = b/r
            for j in range(k):                                   # apply previous rotations
                t = np.conj(cs[j]) * Hh[j, k] + np.conj(sn[j]) * Hh[j + 1, k]
                Hh[j + 1, k] = -sn[j] * Hh[j, k] + cs[j] * Hh[j + 1, k]; Hh[j, k] = t
            a, bb = Hh[k, k], Hh[k + 1, k]; den = np.sqrt(abs(a) ** 2 + abs(bb) ** 2)
            cs[k], sn[k] = (a / den, bb / den) if den else (1.0, 0.0)
            Hh[k, k] = den; Hh[k + 1, k] = 0
            g[k + 1] = -sn[k] * g[k]; g[k] = np.conj(cs[k]) * g[k]
            total += 1; k_used = k + 1
            est.append(abs(g[k + 1]) / nb)
            if abs(g[k + 1]) <= rtol * nb:
                break
        y = np.linalg.solve(np.triu(Hh[:k_used, :k_used]), g[:k_used])
        x = x + V[:, :k_used] @ y
        if keep_basis and basis is None:
            basis = V[:, :k_used].copy()
        r = b - mv(x); beta = np.linalg.norm(r); true_res.append(beta / nb)
    return x, total, est, true_res, basis


if __name__ != "__main__":
    raise SystemExit
case = dict(nk=1, depth=2)
if "--depth3" in sys.argv:
    case["depth"] = 3
solver, Hq, d = rc.build_ddot(case["nk"], case["depth"], True)
H = Hq.full(); L = rc.generator(solver); labels = list(solver.ados.labels)
keep, last = rc.split(labels, d * d)
A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
Dd = rc.block_diag_inv(D, d * d); Sec = SectorBlockInverse(D, d * d); Sp = SpectralDeepestInverse(D, H)
tr = np.array([i * d + i for i in range(d)])


def make_mv(apply):
    def mv(x):
        o = A @ x - B @ apply(C @ x); o[0] = x[tr].sum(); return o
    return mv


rng = np.random.default_rng(7)


def perturbed(eps):
    def apply(v):
        w = Dd @ v
        return w * (1 + eps * np.exp(2j * np.pi * rng.random(w.size)))
    return apply


ops = {"dense": Dd.__matmul__, "sector": Sec.apply, "spectral": Sp.apply}
b = np.zeros(A.shape[0], complex); b[0] = 1
out = dict(case=dict(d=d, **case, unknowns=int(L.shape[0]), reduced=int(len(keep))), runs={})

# operator differences
mvs = {k: make_mv(f) for k, f in ops.items()}
X = rng.normal(size=(A.shape[0], 5)) + 1j * rng.normal(size=(A.shape[0], 5))
diff = {}
for k in ("sector", "spectral"):
    diff[k] = max(np.linalg.norm(mvs[k](X[:, j]) - mvs["dense"](X[:, j])) / np.linalg.norm(mvs["dense"](X[:, j]))
                  for j in range(5))
out["operator_rel_diff_random"] = diff

for m in (100, 10**6):                       # restarted and effectively unrestarted
    tag = "restart100" if m == 100 else "unrestarted"
    for k, f in ops.items():
        t0 = time.perf_counter()
        x, its, est, tru, basis = gmres_m(mvs[k], b, min(m, 3000), keep_basis=(k == "dense" and m == 100))
        y = np.zeros(L.shape[0], complex); y[keep] = x; y[last] = -f(C @ x)
        out["runs"][f"{tag}/{k}"] = dict(iterations=its, seconds=time.perf_counter() - t0,
                                         final_true_rel_res=tru[-1], true_res_at_restarts=tru,
                                         est_every_10=est[::10], res_inf=rc.metrics(L, y, d)["res_inf"])
        print(tag, k, its, f"{tru[-1]:.1e}", flush=True)
        if basis is not None:
            out["operator_rel_diff_on_krylov_basis"] = {
                kk: float(max(np.linalg.norm(mvs[kk](basis[:, j]) - mvs["dense"](basis[:, j])) /
                              np.linalg.norm(mvs["dense"](basis[:, j])) for j in range(basis.shape[1])))
                for kk in ("sector", "spectral")}

# controlled perturbations of the dense operator, restarted
for eps in (0.0, 1e-16, 1e-15, 1e-14, 1e-12, 1e-10):
    its_list = []
    for rep in range(3 if eps else 1):
        x, its, est, tru, _ = gmres_m(make_mv(perturbed(eps)), b, 100)
        its_list.append(its)
    out["runs"][f"restart100/dense+eps{eps:g}"] = dict(iterations=its_list)
    print("eps", eps, its_list, flush=True)
out["scipy_reference"] = "SciPy gmres(restart=100): dense 323, sector 322, spectral 526 (spectral_blocks.json)"
Path(__file__).with_name(f"gmres_discrepancy{'_depth3' if case['depth'] == 3 else ''}.json").write_text(
    json.dumps(out, indent=1, default=float))
print("done")
