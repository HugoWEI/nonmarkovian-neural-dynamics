"""Prediction from the leakage diagnostics: restarted GMRES(m) is penalised by the leaking spectral
inverse only if the restart length m exceeds the number of steps the leakage needs to reach O(1)
(about 60 for the number-conserving double dot, about 165 for the parity-only one), since every
restart begins again from a residual whose Q-part is tiny.  Same validated solver as
gmres_discrepancy.py (MGS + reorthogonalisation, zero initial guess, true-residual stopping).
Writes restart_length_test.json."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
src = (HERE / "gmres_discrepancy.py").read_text(); ns = {"np": np}
exec(src[src.index("def gmres_m"):src.index('if __name__ != "__main__"')], ns); gmres_m = ns["gmres_m"]
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SpectralDeepestInverse  # noqa
out = {}
for name, kw, ms in (("number-conserving", {}, (30, 50, 60, 80, 100, 150)),
                     ("parity-only", dict(pair_meV=0.15, bx_meV=0.1), (100, 150, 200, 300))):
    s, Hq, d = rc.build_ddot(1, 2, True, **kw)
    L = rc.generator(s); keep, last = rc.split(list(s.ados.labels), d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    tr = np.array([i * d + i for i in range(d)])
    inv = {"dense": rc.block_diag_inv(D, d * d).__matmul__, "spectral": SpectralDeepestInverse(D, Hq.full()).apply,
           "spectral+zeros": SpectralDeepestInverse(D, Hq.full(), preserve_zeros=True).apply}
    b = np.zeros(A.shape[0], complex); b[0] = 1
    for m in ms:
        row = {}
        for k, f in inv.items():
            mv = lambda x, f=f: (lambda o: (o.__setitem__(0, x[tr].sum()), o)[1])(A @ x - B @ f(C @ x))
            row[k] = gmres_m(mv, b, m, max_cycles=400)[1]
        out[f"{name}/GMRES({m})"] = row; print(name, m, row, flush=True)
Path(__file__).with_name("restart_length_test.json").write_text(json.dumps(out, indent=1))
