"""Why does leakage cost ~30% more iterations in the number-conserving model but almost nothing in
the parity-only one?  Hypothesis: GMRES must additionally damp the spectral content of A_Q that the
Krylov polynomial built for A_P does not already suppress.  Compare the spectra of S restricted to
range P (sector reached by b) and to range Q: for each eigenvalue of S_Q, distance to the nearest
eigenvalue of S_P (relative to the spectral radius of S_P).  Writes sector_spectra.json."""
import json, sys
from collections import deque
from pathlib import Path
import numpy as np, scipy.sparse as sp
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse  # noqa
out = {}
for name, kw in (("number-conserving", {}), ("parity-only", dict(pair_meV=0.15, bx_meV=0.1))):
    s, Hq, d = rc.build_ddot(1, 2, True, **kw)
    L = rc.generator(s); keep, last = rc.split(list(s.ados.labels), d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    T = (B @ SectorBlockInverse(D, d * d).M @ C).tolil(); T[0, :] = 0
    S = sp.csr_matrix(rc.with_trace_row(A, d) - T.tocsr()); S.eliminate_zeros(); n = S.shape[0]; G = (S != 0).T.tocsr()
    reach = np.zeros(n, bool); reach[0] = True; dq = deque([0])
    while dq:
        i = dq.popleft()
        for j in G.indices[G.indptr[i]:G.indptr[i + 1]]:
            if not reach[j]: reach[j] = True; dq.append(j)
    P, Q = np.flatnonzero(reach), np.flatnonzero(~reach)
    eP = np.linalg.eigvals(S[P][:, P].toarray()); eQ = np.linalg.eigvals(S[Q][:, Q].toarray())
    rho = np.abs(eP).max()
    dist = np.array([np.abs(eP - z).min() for z in eQ]) / rho
    out[name] = dict(dim_P=int(P.size), dim_Q=int(Q.size), rho_P=float(rho), rho_Q=float(np.abs(eQ).max()),
                     min_abs_eig_P=float(np.abs(eP).min()), min_abs_eig_Q=float(np.abs(eQ).min()),
                     frac_Q_eigs_within_1em6=float((dist < 1e-6).mean()), frac_Q_eigs_within_1em2=float((dist < 1e-2).mean()),
                     median_rel_dist=float(np.median(dist)), max_rel_dist=float(dist.max()))
    print(name, json.dumps(out[name]), flush=True)
Path(__file__).with_name("sector_spectra.json").write_text(json.dumps(out, indent=1))
