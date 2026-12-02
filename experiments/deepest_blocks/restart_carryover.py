"""Why restarted GMRES(m) is penalised even when m is shorter than the ~60 steps the leakage needs
to reach O(1) within one Arnoldi cycle: track, at every restart, the residual r = b - S~ x split into
its parts in range P (charge-neutral sector) and range Q, and the largest leakage ||Q v_j|| reached
inside each cycle.  Number-conserving double dot GMRES(30) and GMRES(100); parity-only GMRES(100).
Writes restart_carryover.json."""
import json, sys
from collections import deque
from pathlib import Path
import numpy as np, scipy.sparse as sp
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa


def cycle(mv, r, m, nb, rtol, Qset):
    n = r.size; beta = np.linalg.norm(r)
    V = np.zeros((n, m + 1), complex); H = np.zeros((m + 1, m), complex); V[:, 0] = r / beta
    leak = [np.linalg.norm(V[Qset, 0])]; k_used = m
    for k in range(m):
        w = mv(V[:, k])
        for _ in range(2):
            for j in range(k + 1):
                h = np.vdot(V[:, j], w); H[j, k] += h; w -= h * V[:, j]
        H[k + 1, k] = np.linalg.norm(w); V[:, k + 1] = w / H[k + 1, k]; leak.append(np.linalg.norm(V[Qset, k + 1]))
        e1 = np.zeros(k + 2, complex); e1[0] = beta
        y = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)[0]
        if np.linalg.norm(e1 - H[:k + 2, :k + 1] @ y) <= rtol * nb:
            k_used = k + 1; break
    return V[:, :k_used] @ y, k_used, max(leak)


out = {}
for name, kw, ms in (("number-conserving", {}, (30, 100)), ("parity-only", dict(pair_meV=0.15, bx_meV=0.1), (100,))):
    s, Hq, d = rc.build_ddot(1, 2, True, **kw)
    L = rc.generator(s); keep, last = rc.split(list(s.ados.labels), d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    tr = np.array([i * d + i for i in range(d)]); n = A.shape[0]
    T = (B @ SectorBlockInverse(D, d * d).M @ C).tolil(); T[0, :] = 0
    S = sp.csr_matrix(rc.with_trace_row(A, d) - T.tocsr()); S.eliminate_zeros(); G = (S != 0).T.tocsr()
    reach = np.zeros(n, bool); reach[0] = True; dq = deque([0])
    while dq:
        i = dq.popleft()
        for j in G.indices[G.indptr[i]:G.indptr[i + 1]]:
            if not reach[j]: reach[j] = True; dq.append(j)
    Qset, Rset = np.flatnonzero(~reach), np.flatnonzero(reach)
    for label, f in (("dense", rc.block_diag_inv(D, d * d).__matmul__), ("spectral", SpectralDeepestInverse(D, Hq.full()).apply)):
        mv = lambda x, f=f: (lambda o: (o.__setitem__(0, x[tr].sum()), o)[1])(A @ x - B @ f(C @ x))
        for m in ms:
            b = np.zeros(n, complex); b[0] = 1; x = np.zeros(n, complex); nb = 1.0; tot = 0; rows = []
            for c in range(400):
                r = b - mv(x); rp, rq = np.linalg.norm(r[Rset]), np.linalg.norm(r[Qset])
                if np.linalg.norm(r) <= 1e-12: break
                dx, k, lk = cycle(mv, r, m, nb, 1e-12, Qset); x = x + dx; tot += k
                rows.append(dict(cycle=c, its=tot, res_P=float(rp), res_Q=float(rq), ratio_Q_P=float(rq / rp), max_leak_in_cycle=float(lk)))
            out[f"{name}/{label}/GMRES({m})"] = dict(iterations=tot, cycles=rows)
            print(name, label, m, tot, [f"{r_['ratio_Q_P']:.1e}/{r_['max_leak_in_cycle']:.1e}" for r_ in rows[:14]], flush=True)
Path(__file__).with_name("restart_carryover.json").write_text(json.dumps(out, indent=1))
