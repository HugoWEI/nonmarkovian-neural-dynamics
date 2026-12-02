"""Why does block-Jacobi (right) preconditioning stall GMRES on the bosonic chain (lam=0.5,
depth 3), while unpreconditioned GMRES converges?  Spectra of S and S P for several P, plus
validated GMRES(100) with each P.
Variants of the rho_0 (tier-0) block in P:
  BJ-id      : identity for the tier-0 block (the version that failed)
  BJ-exact0  : exact inverse of the tier-0 block of S including the trace row
  BJ-scaled  : identity scaled by 1/||S_00||_2
"""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "deepest_blocks"
src = (EXP / "gmres_discrepancy.py").read_text(); ns = {"np": np}
exec(src[src.index("def gmres_m"):src.index('if __name__ != "__main__"')], ns); gmres_m = ns["gmres_m"]
code = (EXP / "bosonic_precond_check.py").read_text()
code = code[:code.index("out = {}")]
g = {"__file__": str(EXP / "bosonic_precond_check.py")}; exec(code, g)
A, B, C, M, d, rc, tr = g["A"], g["B"], g["C"], g["M"], g["d"], g["rc"], g["tr"]
blk = d * d
S = (rc.with_trace_row(A, d) - (lambda X: (X.__setitem__((0, slice(None)), 0), X)[1])((B @ M @ C).tolil()).tocsr()).tocsr()
n = S.shape[0]; b = np.zeros(n, complex); b[0] = 1
Sd = S.toarray()
def bj(first):
    P = np.zeros_like(Sd)
    for i in range(n // blk):
        sl = slice(i * blk, (i + 1) * blk)
        P[sl, sl] = first if i == 0 else np.linalg.inv(Sd[sl, sl])
    return P
S00 = Sd[:blk, :blk]
variants = {"none": np.eye(n), "BJ-id": bj(np.eye(blk)), "BJ-exact0": bj(np.linalg.inv(S00)),
            "BJ-scaled": bj(np.eye(blk) / np.linalg.norm(S00, 2))}
out = {"n": n, "norm_S00": float(np.linalg.norm(S00, 2)),
       "norm_offdiag_blocks_max": None}
for name, P in variants.items():
    SP = Sd @ P
    ev = np.linalg.eigvals(SP)
    x, its, est, tru, _ = gmres_m(lambda z: SP @ z, b, 100, max_cycles=60)
    # does the spectrum surround the origin?  winding: fraction of angle range covered
    ang = np.sort(np.angle(ev)); gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi]); maxgap = float(gaps.max())
    out[name] = dict(iterations=its, final_true_rel_res=float(tru[-1]), eig_min_abs=float(abs(ev).min()),
                     eig_max_abs=float(abs(ev).max()), ratio=float(abs(ev).max() / abs(ev).min()),
                     n_eig_left_halfplane=int((ev.real < 0).sum()), n_eig_right_halfplane=int((ev.real > 0).sum()),
                     largest_angular_gap_rad=maxgap, cond2=float(np.linalg.cond(SP)))
    print(name, out[name], flush=True)
(HERE / "bosonic_bj_failure.json").write_text(json.dumps(out, indent=1))
