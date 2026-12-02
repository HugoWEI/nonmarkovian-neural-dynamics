"""Point 3: a model with no conserved quantity diagonal in the computational basis.

Fermionic models always conserve parity (superselection), so the symmetry-poorest physical
case is bosonic: a 4-spin Ising chain in a tilted field,
    H = J sum_i sz_i sz_{i+1} + hx sum_i sx_i + hz sum_i sz_i + dz sz_1,
(the end term dz breaks the left-right reflection), d = 16, with Drude-Lorentz baths
coupled to sz of the first and the last spin.  Checks: the deepest-tier structure
D_j = L_S - g_j I for the bosonic HEOM; the sectors (expected: one of 256); the reachable
subspace; and dense / sector / spectral inverses without and with block-Jacobi
preconditioning, plus the reduced direct solve and full-system GMRES + block Jacobi.
Writes bosonic_nosym.json.
"""
import gc, json, sys, time
from pathlib import Path
import numpy as np
import qutip as qt
import scipy.sparse.linalg as spla
from qutip.solver.heom import HEOMSolver, DrudeLorentzBath
from scipy.sparse.csgraph import breadth_first_order

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse, liouvillian  # noqa: E402
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state"))
import blocks_parity_precond as bpp  # noqa: E402  (reuses solve_reduced, gmres)

NS = 4
LAM = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--lam=")), 0.5))
# lam = 0.1 was tried first: every GMRES variant (and full-system GMRES) stalled at a
# residual ~1e-2 (slow relaxation, nearly singular stationary problem); kept in
# bosonic_nosym_lam0.1_gmres_stalls.json.  lam = 0.5 is used for the solver comparison.


def site(op, k):
    return qt.tensor(*([qt.qeye(2)] * k + [op] + [qt.qeye(2)] * (NS - k - 1)))


def build(depth, nk=1, lam=LAM):
    H = sum(1.0 * site(qt.sigmaz(), i) * site(qt.sigmaz(), i + 1) for i in range(NS - 1))
    H += sum(0.7 * site(qt.sigmax(), i) + 0.3 * site(qt.sigmaz(), i) for i in range(NS))
    H += 0.25 * site(qt.sigmaz(), 0)
    baths = [DrudeLorentzBath(site(qt.sigmaz(), k), lam=lam, gamma=1.0, T=0.5, Nk=nk, tag=f"b{k}")
             for k in (0, NS - 1)]
    return HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""}), H.full()


out = dict(model="4-spin Ising chain in a tilted field, Drude-Lorentz baths on the end spins", cases=[])
for depth in ([4, 5] if "--quick" not in sys.argv else [3]):
    solver, H = build(depth)
    d = 16
    L = rc.generator(solver); labels = list(solver.ados.labels); del solver; gc.collect()
    keep, last = rc.split(labels, d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    rec = dict(depth=depth, ados=len(labels), unknowns=int(L.shape[0]), reduced=int(len(keep)), deepest=len(last) // 256)
    # structure: D_j = L_S - g_j I ?
    try:
        SpectralDeepestInverse(D, H, check=True); rec["structure_LS_minus_gI"] = True
    except ValueError as e:
        rec["structure_LS_minus_gI"] = str(e)
    sec = SectorBlockInverse(D, d * d)
    rec["sectors"] = len(sec.sectors); rec["max_sector"] = max(sec.sector_sizes)
    rec["inverse_density"] = sec.M.nnz / (D.shape[0] * 256)
    Lt = rc.with_trace_row(L, d); G = Lt.T.tocsr().copy(); G.data[:] = 1
    rec["full_reachable_fraction"] = breadth_first_order(G, 0, directed=True, return_predecessors=False).size / L.shape[0]
    v = np.random.default_rng(0).normal(size=D.shape[0]) + 0j
    for kind in ("dense", "sector", "spectral"):
        gc.collect(); t0 = time.perf_counter(); ap, _ = bpp.make_inverse(kind, D, H, d)
        rec[f"{kind}_setup_s"] = time.perf_counter() - t0; rec[f"{kind}_apply_ms"] = 1e3 * bpp.med(lambda: ap(v))
    M0 = SectorBlockInverse(D, d * d).M
    S0 = rc.with_trace_row(A - B @ M0 @ C, d).tocsc(); x0 = spla.splu(S0).solve(rc.rhs_vec(S0.shape[0]))
    ref = np.zeros(L.shape[0], complex); ref[keep] = x0; ref[last] = -(M0 @ (C @ x0))
    rec["reference"] = "reduced direct solve (sector inverse)"; rec["lam"] = LAM
    for precond in ("none", "BJ(A)", "BJ(S)"):
        for kind in ("dense", "sector", "spectral"):
            gc.collect()
            y, its, info, dt = bpp.solve_reduced(kind, precond, A, B, C, D, H, d, L.shape[0], keep, last)
            m = rc.metrics(L, y, d, ref)
            rec[f"gmres[{precond},{kind}]"] = dict(seconds=dt, iterations=its, converged=info == 0, **m)
            print(depth, precond, kind, f"{dt:.2f}s it={its} res={m['res_inf']:.1e}", flush=True)
    gc.collect(); t0 = time.perf_counter()
    P = rc.block_diag_inv(Lt, d * d, identity_first=True); x, its, info = bpp.gmres(Lt, L.shape[0], P)
    rec["gmres[full,BJ]"] = dict(seconds=time.perf_counter() - t0, iterations=its, converged=info == 0, **rc.metrics(L, x, d, ref))
    print(depth, "full+BJ", f"{rec['gmres[full,BJ]']['seconds']:.2f}s it={its}", flush=True)
    if len(keep) <= 60_000:
        for kind in ("dense", "sector"):
            gc.collect(); t0 = time.perf_counter()
            M = rc.block_diag_inv(D, d * d) if kind == "dense" else SectorBlockInverse(D, d * d).M
            S = rc.with_trace_row(A - B @ M @ C, d).tocsc(); xk = spla.splu(S).solve(rc.rhs_vec(S.shape[0]))
            y = np.zeros(L.shape[0], complex); y[keep] = xk; y[last] = -(M @ (C @ xk))
            rec[f"direct[{kind}]"] = dict(seconds=time.perf_counter() - t0, **rc.metrics(L, y, d, ref))
    out["cases"].append(rec); print(json.dumps({k: v for k, v in rec.items() if not k.startswith("gmres")}), flush=True)
    Path(__file__).with_name(f"bosonic_nosym_lam{LAM:g}.json").write_text(json.dumps(out, indent=1, default=float))
