"""Point 2 follow-up: spectral D^-1 with exact sector zeros restored (preserve_zeros=True).
Prediction: iteration counts equal those of the dense/sector inverses, with and without
block-Jacobi preconditioning.  Same validated GMRES as gmres_discrepancy.py."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
src = (HERE / "gmres_discrepancy.py").read_text(); ns = {"np": np}
exec(src[src.index("def gmres_m"):src.index('if __name__ != "__main__"')], ns); gmres_m = ns["gmres_m"]
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse, SectorBlockInverse  # noqa
out = {}
for name, kw in (("number-conserving", {}), ("parity-only", dict(pair_meV=0.15, bx_meV=0.1))):
    s, Hq, d = rc.build_ddot(1, 2, True, **kw)
    L = rc.generator(s); keep, last = rc.split(list(s.ados.labels), d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    tr = np.array([i * d + i for i in range(d)])
    inv = {"sector": SectorBlockInverse(D, d * d).apply, "spectral": SpectralDeepestInverse(D, Hq.full()).apply,
           "spectral+zeros": SpectralDeepestInverse(D, Hq.full(), preserve_zeros=True).apply}
    M = SectorBlockInverse(D, d * d).M
    BDC = (B @ M @ C).tolil(); BDC[0, :] = 0
    P = rc.block_diag_inv(rc.with_trace_row(A, d) - BDC.tocsr(), d * d, identity_first=True)
    b = np.zeros(A.shape[0], complex); b[0] = 1
    for k, f in inv.items():
        mv = lambda x, f=f: (lambda o: (o.__setitem__(0, x[tr].sum()), o)[1])(A @ x - B @ f(C @ x))
        its_none = gmres_m(mv, b, 100)[1]
        mvp = lambda z, mv=mv: mv(P @ z)            # right preconditioning
        its_bj = gmres_m(mvp, b, 100, max_cycles=60)[1]
        out[f"{name}/{k}"] = dict(none=its_none, blockJacobiS_right=its_bj); print(name, k, its_none, its_bj, flush=True)
Path(__file__).with_name("spectral_preserve_zeros_test.json").write_text(json.dumps(out, indent=1))
