"""Experimental: deepest-tier inverses (dense / sector / spectral) for a number-conserving and
a parity-only spinful double dot, without and with block-Jacobi preconditioning.

Models (d = 16): the serial double dot of the paper, and the same with a pairing term
0.15 meV (d1up d2dn + d2up d1dn + h.c.) and a transverse field 0.1 meV, which together
leave only fermion parity conserved (4 sectors of 64 Liouville states instead of 81 of <= 16).

For each case: setup and application times of each inverse; reduced GMRES (restart 100,
rtol 1e-12) without preconditioning and with block-Jacobi preconditioning built either
from the diagonal blocks of A alone (cheap, ignores B D^-1 C) or from those of the Schur
complement S (needs B D^-1 C); full-system GMRES with block Jacobi as the reference; and
the reduced direct solve.  All times include setup.  Writes results/blocks_parity_precond.json.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa: E402

MODELS = {"number-conserving": dict(), "parity-only": dict(pair_meV=0.15, bx_meV=0.1)}
SIZES = [(1, 2), (2, 2), (1, 3)]


def med(f, k=7):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def gmres(op, n, M=None):
    its = [0]; b = np.zeros(n, complex); b[0] = 1
    x, info = spla.gmres(op, b, rtol=1e-12, atol=1e-14, restart=100, maxiter=200, M=M,
                         callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
    return x, its[0], info


def make_inverse(kind, D, H, d):
    if kind == "dense":
        M = rc.block_diag_inv(D, d * d); return M.__matmul__, M
    if kind == "sector":
        s = SectorBlockInverse(D, d * d); return s.apply, s.M
    if kind == "spectral+zeros":
        s = SpectralDeepestInverse(D, H, check=False, preserve_zeros=True); return s.apply, None
    s = SpectralDeepestInverse(D, H, check=False); return s.apply, None


def solve_reduced(kind, precond, A, B, C, D, H, d, n_full, keep, last):
    """returns y, iterations, info, seconds (everything included)"""
    t0 = time.perf_counter()
    apply, M = make_inverse(kind, D, H, d)
    tr = np.array([i * d + i for i in range(d)])

    def mv(x):
        o = A @ x - B @ apply(C @ x); o[0] = x[tr].sum(); return o
    op = spla.LinearOperator(A.shape, matvec=mv, dtype=complex)
    P = None
    if precond == "BJ(A)":
        P = rc.block_diag_inv(rc.with_trace_row(A, d), d * d, identity_first=True)
    elif precond == "BJ(S)":
        if M is None:                                  # spectral: explicit inverse needed here
            M = SpectralDeepestInverse(D, H, check=False).explicit()
        BDC = (B @ M @ C).tolil(); BDC[0, :] = 0
        P = rc.block_diag_inv(rc.with_trace_row(A, d) - BDC.tocsr(), d * d, identity_first=True)
    x, its, info = gmres(op, A.shape[0], P)
    y = np.zeros(n_full, complex); y[keep] = x; y[last] = -apply(C @ x)
    return y, its, info, time.perf_counter() - t0


KINDS = ("dense", "sector", "spectral")


def main():
    global KINDS
    kinds = next((a.split("=")[1] for a in sys.argv if a.startswith("--kinds=")), None)
    if kinds:
        KINDS = tuple(kinds.split(","))
    only = next((a.split("=")[1] for a in sys.argv if a.startswith("--only=")), None)   # e.g. parity-only,1,3
    dest = ("blocks_parity_precond" + ("_" + only.replace(",", "_") if only else "")
            + ("_" + "_".join(k.replace("+", "") for k in KINDS) if kinds else "") + ".json")
    out = dict(env=rc.env_info(), cases=[])
    for model, kw in MODELS.items():
        for nk, depth in SIZES:
            if only and only != f"{model},{nk},{depth}":
                continue
            solver, Hq, d = rc.build_ddot(nk, depth, True, **kw)
            H = Hq.full()
            L = rc.generator(solver); labels = list(solver.ados.labels); del solver; gc.collect()
            keep, last = rc.split(labels, d * d)
            A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr()
            C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
            sec = SectorBlockInverse(D, d * d)
            rec = dict(model=model, Nk=nk, depth=depth, unknowns=int(L.shape[0]), reduced=int(len(keep)),
                       sectors=len(sec.sectors), max_sector=max(sec.sector_sizes),
                       inverse_density=sec.M.nnz / (D.shape[0] * d * d))
            v = np.random.default_rng(1).normal(size=D.shape[0]) + 0j
            for kind in KINDS:
                gc.collect(); t0 = time.perf_counter(); apply, _ = make_inverse(kind, D, H, d)
                rec[f"{kind}_setup_s"] = time.perf_counter() - t0
                rec[f"{kind}_apply_ms"] = 1e3 * med(lambda: apply(v))
            # reduced GMRES: inverse kind x preconditioner
            ref = None
            for precond in ("none", "BJ(A)", "BJ(S)"):
                for kind in KINDS:
                    gc.collect()
                    y, its, info, dt = solve_reduced(kind, precond, A, B, C, D, H, d, L.shape[0], keep, last)
                    m = rc.metrics(L, y, d, ref)
                    rec[f"gmres[{precond},{kind}]"] = dict(seconds=dt, iterations=its, converged=info == 0, **m)
                    if ref is None:
                        ref = y
                    print(model, nk, depth, precond, kind, f"{dt:.2f}s it={its} res={m['res_inf']:.1e}", flush=True)
            # full-system GMRES with block Jacobi (reference without reduction)
            if kinds:   # supplementary run of selected inverses only
                out["cases"].append(rec)
                (HERE / "results" / dest).write_text(json.dumps(out, indent=1, default=float))
                continue
            gc.collect(); t0 = time.perf_counter()
            Lt = rc.with_trace_row(L, d)
            P = rc.block_diag_inv(Lt, d * d, identity_first=True)
            x, its, info = gmres(Lt, L.shape[0], P)
            rec["gmres[full,BJ]"] = dict(seconds=time.perf_counter() - t0, iterations=its, converged=info == 0,
                                         **rc.metrics(L, x, d, ref))
            print(model, nk, depth, "full+BJ", f"{rec['gmres[full,BJ]']['seconds']:.2f}s it={its}", flush=True)
            # reduced direct solve, dense vs sector inverse
            if len(keep) <= 40_000:
                for kind in ("dense", "sector"):
                    gc.collect(); t0 = time.perf_counter()
                    M = rc.block_diag_inv(D, d * d) if kind == "dense" else SectorBlockInverse(D, d * d).M
                    S = rc.with_trace_row(A - B @ M @ C, d).tocsc()
                    xk = spla.splu(S).solve(rc.rhs_vec(S.shape[0]))
                    y = np.zeros(L.shape[0], complex); y[keep] = xk; y[last] = -(M @ (C @ xk))
                    rec[f"direct[{kind}]"] = dict(seconds=time.perf_counter() - t0, **rc.metrics(L, y, d, ref))
            out["cases"].append(rec)
            (HERE / "results" / dest).write_text(json.dumps(out, indent=1, default=float))
            del L, A, B, C, D; gc.collect()
    print("done")


if __name__ == "__main__":
    main()
