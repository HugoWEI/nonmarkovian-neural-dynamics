"""Point 4 follow-up: is the block-Jacobi stagnation in the bosonic no-symmetry model (SciPy gmres
with M = left preconditioner, residual ~0.2 after 20000 iterations) a property of the
preconditioner or of SciPy's left preconditioning?  Validated GMRES(100) from
gmres_discrepancy.py with RIGHT preconditioning (minimises the true residual), lam = 0.5,
depth 3, spectral inverse.  Also: smallest singular value of each block-Jacobi block."""
import json, sys
from pathlib import Path
import numpy as np
import qutip as qt
from qutip.solver.heom import HEOMSolver, DrudeLorentzBath
HERE = Path(__file__).resolve().parent
src = (HERE / "gmres_discrepancy.py").read_text(); ns = {"np": np}
exec(src[src.index("def gmres_m"):src.index('if __name__ != "__main__"')], ns); gmres_m = ns["gmres_m"]
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse, SectorBlockInverse  # noqa
NS = 4
site = lambda op, k: qt.tensor(*([qt.qeye(2)] * k + [op] + [qt.qeye(2)] * (NS - k - 1)))
H = sum(1.0 * site(qt.sigmaz(), i) * site(qt.sigmaz(), i + 1) for i in range(NS - 1))
H += sum(0.7 * site(qt.sigmax(), i) + 0.3 * site(qt.sigmaz(), i) for i in range(NS)) + 0.25 * site(qt.sigmaz(), 0)
baths = [DrudeLorentzBath(site(qt.sigmaz(), k), lam=0.5, gamma=1.0, T=0.5, Nk=1, tag=f"b{k}") for k in (0, NS - 1)]
s = HEOMSolver(H, baths, max_depth=3, options={"progress_bar": ""}); d = 16
L = rc.generator(s); keep, last = rc.split(list(s.ados.labels), d * d)
A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
Sp = SpectralDeepestInverse(D, H.full()); M = SectorBlockInverse(D, d * d).M
tr = np.array([i * d + i for i in range(d)])
mv = lambda x: (lambda o: (o.__setitem__(0, x[tr].sum()), o)[1])(A @ x - B @ Sp.apply(C @ x))
b = np.zeros(A.shape[0], complex); b[0] = 1
out = {}
BDC = (B @ M @ C).tolil(); BDC[0, :] = 0
for name, Mat in (("BJ(A)", rc.with_trace_row(A, d)), ("BJ(S)", rc.with_trace_row(A, d) - BDC.tocsr())):
    blocks = [Mat[i * 256:(i + 1) * 256, i * 256:(i + 1) * 256].toarray() for i in range(Mat.shape[0] // 256)]
    smin = [np.linalg.svd(bk, compute_uv=False).min() for bk in blocks[1:]]
    P = rc.block_diag_inv(Mat, 256, identity_first=True)
    x, its, est, tru, _ = gmres_m(lambda z: mv(P @ z), b, 100, max_cycles=60)
    out[name] = dict(right_precond_iterations=its, final_true_rel_res=tru[-1], min_block_singular_value=float(min(smin)),
                     median_block_singular_value=float(np.median(smin)))
    print(name, out[name], flush=True)
x, its, est, tru, _ = gmres_m(mv, b, 100, max_cycles=60)
out["none"] = dict(iterations=its, final_true_rel_res=tru[-1]); print("none", out["none"])
Path(__file__).with_name("bosonic_precond_check.json").write_text(json.dumps(out, indent=1))
