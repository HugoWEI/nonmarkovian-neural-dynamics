"""Neumann expansion of the induced tier-(n-1) inverse: actual error vs spectral-radius
prediction, including non-normality, and the quality of the two-level preconditioner.

For T = T_d (I - G), G = -T_d^{-1} T_off, the order-m approximation T_m^{-1} = sum_{k<=m} G^k T_d^{-1}
has the exact error  T^{-1} - T_m^{-1} = G^{m+1} T^{-1}.  Hence for any v, with u = T^{-1} v,
    e_m(v) = ||G^{m+1} u|| / ||u||  <=  ||G^{m+1}||_2 ,
and asymptotically e_m ~ rho(G)^{m+1} only if G is close to normal.  We measure:
  * rho(G) (ARPACK), ||G^k||_2 for k = 1..4 (largest singular value, ARPACK svds), and the
    non-normality indicators ||G||_2 / rho(G) and ||G^k||^{1/k} / rho(G);
  * e_m for m = 0..3 on (a) random vectors, (b) the physically relevant u = tier-(n-1) part of
    the exact stationary solution (v = T u);
  * rho(I - S P_m) for the two-level preconditioner with coarse order 0 and with coarse order m (ARPACK, largest |1 - lambda|), and the
    GMRES iteration count with P_m (right preconditioning, rtol 1e-12).
Cases: Anderson impurity of the paper; temperature sweep T/Gamma in {3, 1, 0.3, 0.1, 0.03} at
Gamma = 0.1 meV; coupling sweep Gamma in {0.025, ..., 0.4} meV at T = 0.03 meV; depths 3-5.
(N_k = 3 for the sweeps: the solver behaviour, not Pade convergence, is studied here.)
Writes neumann_analysis.json incrementally.
"""
import gc, json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc, bench  # noqa: E402
from nonmarkovian_neural_dynamics.two_level import ReducedSystem, TwoLevelPreconditioner, gmres_right  # noqa: E402

OUT = Path(__file__).with_name("neumann_analysis.json")


def analyse(tag, nk, depth, ratio, gamma):
    bench.RATIO, bench.GAMMA = ratio, gamma
    s, _, _ = bench.build(nk, depth)
    L = rc.generator(s); labels = list(s.ados.labels); del s
    R = ReducedSystem(L, labels, 4)
    P0 = TwoLevelPreconditioner(R, 0)
    nu = len(R.iu)
    Td, Tdinv = P0.Td, P0.Tdinv
    Toff = lambda v: P0.T(v) - Td @ v
    G = spla.LinearOperator((nu, nu), matvec=lambda v: -(Tdinv @ Toff(v)),
                            rmatvec=lambda v: -(Toff_H(Tdinv.conj().T @ v)), dtype=complex)
    AuuH = P0.Auu.conj().T.tocsr(); BuH = P0.Bu.conj().T.tocsr(); CuH = P0.Cu.conj().T.tocsr(); DH = R.Dinv.conj().T.tocsr(); TdH = Td.conj().T.tocsr()

    def Toff_H(w):
        return AuuH @ w - CuH @ (DH @ (BuH @ w)) - TdH @ w
    rec = dict(tag=tag, Nk=nk, depth=depth, T_over_Gamma=ratio, Gamma_meV=gamma,
               unknowns=int(L.shape[0]), reduced=int(R.size), tier_n1=int(nu), coarse=int(P0.coarse_size))
    rng = np.random.default_rng(0)
    ev = spla.eigs(G, k=6, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-10)
    rho = float(np.abs(ev).max()); rec["rho_G"] = rho
    norms = []
    for k in range(1, 5):
        Gk = spla.LinearOperator((nu, nu), matvec=lambda v, k=k: _pow(G.matvec, v, k),
                                 rmatvec=lambda v, k=k: _pow(G.rmatvec, v, k), dtype=complex)
        norms.append(float(spla.svds(Gk, k=1, return_singular_vectors=False, maxiter=5000, tol=1e-8)[0]))
    rec["norm_G_pow"] = norms
    rec["nonnormality_norm_over_rho"] = norms[0] / rho
    rec["norm_pow_root_over_rho"] = [norms[k] ** (1 / (k + 1)) / rho for k in range(4)]
    # exact T for the error measurement
    T = (P0.Auu - P0.Bu @ R.Dinv @ P0.Cu).tocsc()
    luT = spla.splu(T)
    S = R.explicit(); x_ref = spla.splu(S.tocsc()).solve(R.rhs()); u_phys = x_ref[R.iu]
    errs = {"random": [], "physical": []}
    for kind, u in (("random", rng.normal(size=nu) + 1j * rng.normal(size=nu)), ("physical", u_phys)):
        v = T @ u
        for m in range(4):
            P0.m = m
            errs[kind].append(float(np.linalg.norm(P0.Tm_inv(v) - u) / np.linalg.norm(u)))
    P0.m = 0
    rec["neumann_rel_error"] = errs
    rec["prediction_rho_pow"] = [rho ** (m + 1) for m in range(4)]
    rec["bound_norm_pow"] = norms
    # preconditioner quality and GMRES
    rec["two_level"] = {}
    for m, co in [(m, 0) for m in range(4)] + [(m, m) for m in range(1, 4)]:
        P = TwoLevelPreconditioner(R, m, co)
        E = spla.LinearOperator((R.size,) * 2, matvec=lambda v, P=P: v - R.matvec(P.apply(v)), dtype=complex)
        try:
            evE = spla.eigs(E, k=4, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-8)
            rIE = float(np.abs(evE).max())
        except Exception as e:  # noqa: BLE001
            rIE = f"eigs failed: {e!r}"[:120]
        t0 = time.perf_counter(); x, its, info = gmres_right(R.op(), R.rhs(), P.apply); dt = time.perf_counter() - t0
        met = rc.metrics(L, R.reconstruct(x), 4)
        rec["two_level"][f"m{m}_coarse{co}"] = dict(rho_I_minus_SP=rIE, iterations=its, converged=info == 0,
                                   solve_s=dt, setup_s=P.setup_s, res_inf=met["res_inf"])
    # baselines (iterations only)
    t0 = time.perf_counter(); x, its, info = gmres_right(R.op(), R.rhs()); rec["reduced_gmres"] = dict(iterations=its, converged=info == 0, s=time.perf_counter() - t0)
    print(json.dumps({k: v for k, v in rec.items()}, default=float), flush=True)
    return rec


def _pow(f, v, k):
    for _ in range(k):
        v = f(v)
    return v


if __name__ == "__main__":
    cases = []
    for r in (3.0, 1.0, 0.3, 0.1, 0.03):
        cases.append((f"T-sweep n=3", 3, 3, r, 0.1)); cases.append((f"T-sweep n=4", 3, 4, r, 0.1))
    for g in (0.025, 0.05, 0.2, 0.4):         # T = 0.03 meV fixed
        cases.append((f"Gamma-sweep n=4", 3, 4, 0.03 / g, g))
    for r in (0.3, 0.03):
        cases.append((f"depth n=5", 3, 5, r, 0.1))
    out = json.loads(OUT.read_text()) if OUT.exists() and "--resume" in sys.argv else []
    done = {(c["tag"], c["T_over_Gamma"], c["Gamma_meV"]) for c in out}
    for tag, nk, depth, r, g in cases:
        if (tag, r, g) in done:
            continue
        out.append(analyse(tag, nk, depth, r, g)); OUT.write_text(json.dumps(out, indent=1, default=float))
        gc.collect()
