"""Is two-level (m, m) [two-level study] the same operator as the block-factorisation
preconditioner Pc_m of the second-elimination study?  Pc_m is re-implemented here densely and
independently, from the second-elimination study's own definitions:
    T = T_d + T_off, J = -T_d^{-1} T_off, P_m = sum_{l<=m} J^l T_d^{-1},
    M_m = A2 (+E) - B2 P_m C2,
    Pc_m r:  v' = P_m r_v ; z = M_m^{-1}(r_z - B2 v') ; v = P_m (r_v - C2 z).
Checks, for both trace conventions ("replace" row 0 / "add" E = e0 tau^T):
  1. ||Pc_m r - P_two-level(m,m) r|| / ||Pc_m r|| on random vectors;
  2. ||P_m - T_m^{-1}|| (Neumann operators of the two codes);
  3. spectral radius of I - Pc_m S versus rho((I + K_m) J^{m+1}), K_m = P_m C2 M_m^{-1} B2
     (the second-elimination study's convergence criterion for residual correction);
  4. GMRES / residual-correction iteration counts under both trace conventions.
Writes equivalence_check.json."""
import json
import numpy as np, scipy.linalg as sla, scipy.sparse.linalg as spla
from common import build, rc
from nonmarkovian_neural_dynamics.two_level import (ReducedSystem, TwoLevelPreconditioner,
                                                    gmres_right, residual_correction)

import sys
CASES = sys.argv[1:] or ["anderson:3:3", "parity:1:2", "number:1:2", "bosonic:0.5:3"]
rng = np.random.default_rng(1)


def rho(n, mv):
    """Spectral radius by ARPACK (largest magnitude), dense fallback for small n."""
    op = spla.LinearOperator((n, n), matvec=mv, dtype=complex)
    try:
        return float(abs(spla.eigs(op, k=3, which="LM", return_eigenvectors=False, tol=1e-10, maxiter=20000)).max())
    except spla.ArpackNoConvergence as e:
        return float(abs(e.eigenvalues).max()) if len(e.eigenvalues) else float("nan")
out = {}
T0 = __import__("time").perf_counter()
for name in CASES:
    solver, d = build(name); L = rc.generator(solver); labels = list(solver.ados.labels)
    for mode in ("replace", "add"):
        R = ReducedSystem(L, labels, d, trace_mode=mode)
        S = R.explicit().toarray(); iz, iu = R.iz, R.iu
        A2, B2, C2, T = S[np.ix_(iz, iz)], S[np.ix_(iz, iu)], S[np.ix_(iu, iz)], S[np.ix_(iu, iu)]
        blk = R.blk; Td = np.zeros_like(T)
        for s in range(0, T.shape[0], blk):
            Td[s:s + blk, s:s + blk] = T[s:s + blk, s:s + blk]
        Tdinv = np.linalg.inv(Td); J = -Tdinv @ (T - Td)
        print("  J built", __import__("time").perf_counter() - T0, flush=True)
        rhoJ = rho(J.shape[0], lambda v: J @ v)
        print("  rhoJ", rhoJ, __import__("time").perf_counter() - T0, flush=True)
        rec = dict(reduced_size=S.shape[0], tier_nm1_size=len(iu), rho_J=rhoJ)
        for m in (0, 1, 2):
            Pm = sum(np.linalg.matrix_power(J, l) for l in range(m + 1)) @ Tdinv
            Mm = A2 - B2 @ Pm @ C2; Mlu = sla.lu_factor(Mm)

            def Pc(r):
                rz, rv = r[iz], r[iu]; v1 = Pm @ rv
                z = sla.lu_solve(Mlu, rz - B2 @ v1); v = Pm @ (rv - C2 @ z)
                o = np.empty_like(r); o[iz] = z; o[iu] = v; return o
            TL = TwoLevelPreconditioner(R, order=m, coarse_order=m)
            X = rng.standard_normal((S.shape[0], 4)) + 1j * rng.standard_normal((S.shape[0], 4))
            diff = max(np.linalg.norm(Pc(x) - TL.apply(x)) / np.linalg.norm(Pc(x)) for x in X.T)
            # Neumann operators of both codes on random vectors
            Y = rng.standard_normal((len(iu), 4)) + 0j
            dPm = max(np.linalg.norm(Pm @ y - TL.Tm_inv(y)) / np.linalg.norm(Pm @ y) for y in Y.T)
            rho_it = rho(S.shape[0], lambda v: v - Pc(S @ v))
            Jm1 = np.linalg.matrix_power(J, m + 1)
            rho_pred = rho(len(iu), lambda v: (lambda w: w + Pm @ (C2 @ sla.lu_solve(Mlu, B2 @ w)))(Jm1 @ v))
            P = TL.apply
            _, its_g, info_g = gmres_right(R.op(), R.rhs(), P, maxiter=50)
            _, its_r, info_r, hist = residual_correction(R.op(), R.rhs(), P)
            rec[f"m={m}"] = dict(rel_diff_Pc_vs_two_level=float(diff), rel_diff_Pm_vs_Tm_inv=float(dPm),
                                 rho_I_minus_PcS=rho_it, rho_pred_IplusK_Jm1=rho_pred,
                                 gmres_its=its_g, gmres_conv=info_g == 0,
                                 rc_steps=its_r, rc_conv=info_r == 0,
                                 rc_contraction=float(np.median(np.array(hist[1:]) / np.array(hist[:-1]))) if len(hist) > 2 else None)
        out[f"{name} [{mode}]"] = rec
        print(name, mode, json.dumps(rec), flush=True)
(__import__("pathlib").Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1))
