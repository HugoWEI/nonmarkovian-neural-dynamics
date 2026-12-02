"""Finding from point 2: the exact Krylov space of the stationary problem is confined to a small
subspace.  Here: the structural support reachable from the right-hand side b = e_0 under the
trace-augmented operator (edge j -> i iff M[i, j] != 0), for the full and the reduced systems.
Exactly zero ('intrinsic zero') ADO elements outside it are never touched by GMRES with an
exact-zero-preserving operator, and could be removed a priori.  (Prior art: Hou et al.,
JCP 142, 104112 (2015), screen intrinsic zero ADO elements.)
"""
import json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc, bench  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse  # noqa


def reach(M):
    G = sp.csr_matrix(M).T.tocsr(); G.data[:] = 1
    return breadth_first_order(G, 0, directed=True, return_predecessors=False).size


out = []
cases = [("Anderson (paper), Nk=3, n=3", lambda: (bench.build(3, 3)[0], 4)),
         ("Anderson (paper), Nk=7, n=3", lambda: (bench.build(7, 3)[0], 4)),
         ("Anderson (paper), Nk=5, n=4", lambda: (bench.build(5, 4)[0], 4)),
         ("spinful double dot, Nk=1, n=2", lambda: rc.build_ddot(1, 2, True)[::2]),
         ("spinful double dot, Nk=1, n=3", lambda: rc.build_ddot(1, 3, True)[::2]),
         ("spinful dd, parity only, Nk=1, n=2", lambda: rc.build_ddot(1, 2, True, pair_meV=0.15, bx_meV=0.1)[::2]),
         ("spinless double dot + pairing, Nk=3, n=4", lambda: rc.build_ddot(3, 4, False, pair_meV=0.15)[::2])]
for name, mk in cases:
    solver, d = mk()
    L = rc.generator(solver); keep, last = rc.split(list(solver.ados.labels), d * d)
    Lt = rc.with_trace_row(L, d)
    A = L[keep][:, keep]; B = L[keep][:, last]; C = L[last][:, keep]; D = L[last][:, last]
    M = SectorBlockInverse(D, d * d).M
    S = rc.with_trace_row(A - B @ M @ C, d)
    rec = dict(case=name, full=int(L.shape[0]), full_reachable=reach(Lt), reduced=int(S.shape[0]), reduced_reachable=reach(S))
    rec["full_fraction"] = rec["full_reachable"] / rec["full"]; rec["reduced_fraction"] = rec["reduced_reachable"] / rec["reduced"]
    out.append(rec); print(json.dumps(rec), flush=True)
Path(__file__).with_name("reachable_subspace.json").write_text(json.dumps(out, indent=1))
