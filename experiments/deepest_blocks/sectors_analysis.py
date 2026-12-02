"""Point 1: symmetry sectors of L_S from conserved charges, versus sectors detected from sparsity.

For a charge Q diagonal in the occupation basis with [H_S, Q] = 0, the superoperators
Q_ket X = Q X and Q_bra X = X Q commute with L_S = -i[H_S, .], so L_S is block diagonal in
their joint eigenspaces: the operator |a><b| lies in the sector labelled (q_a, q_b).
With several commuting charges, the label is the tuple of all their eigenvalues.

Candidate charges (fermionic modes in Jordan-Wigner order): total N, parity P, and the
occupations/spin projections that make sense for each model.  Each candidate is kept if
||[H, Q]|| < 1e-12.  The predicted partition of the d^2 Liouville indices
(column stacking: index i + d*j <-> |i><j|) is compared exactly, as a set partition, with
the connected components of the sparsity graph of the deepest-tier block.
"""
import json
import sys
from pathlib import Path

import numpy as np
import qutip as qt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse  # noqa: E402


def modes(n):
    return [qt.tensor(*([qt.sigmaz()] * k + [qt.destroy(2)] + [qt.qeye(2)] * (n - k - 1))) for k in range(n)]


def candidates(n, spinful):
    ops = modes(n); num = [o.dag() * o for o in ops]
    N = sum(num)
    c = {"N": N, "P": (1j * np.pi * N).expm()}
    if spinful:      # mode order (1 up, 1 dn, 2 up, 2 dn)
        c["N_up"] = num[0] + num[2]; c["N_dn"] = num[1] + num[3]
        c["S_z"] = 0.5 * (c["N_up"] - c["N_dn"])
        c["N_dot1"] = num[0] + num[1]; c["N_dot2"] = num[2] + num[3]
        for k, nk in enumerate(num):
            c[f"n_{k}"] = nk
    else:
        c["n_1"], c["n_2"] = num
    return c


def predicted_partition(H, charges):
    d = H.shape[0]
    kept = [name for name, Q in charges.items()
            if np.abs(H @ Q.full() - Q.full() @ H).max() < 1e-12 * max(1, np.abs(H).max())]
    labels = [tuple(np.round(np.real(np.diag(charges[k].full())), 8)[a] for k in kept) for a in range(d)]
    groups = {}
    for j in range(d):
        for i in range(d):
            groups.setdefault((labels[i], labels[j]), []).append(i + d * j)
    return kept, sorted(sorted(g) for g in groups.values())


def detected_partition(solver, d):
    L = rc.generator(solver); keep, last = rc.split(list(solver.ados.labels), d * d)
    s = SectorBlockInverse(L[last][:, last], d * d)
    return sorted(sorted(int(x) for x in sec) for sec in s.sectors)


MODELS = [
    ("spinless double dot", dict(spinful=False)),
    ("spinless double dot + pairing", dict(spinful=False, pair_meV=0.15)),
    ("spinful double dot", dict(spinful=True)),
    ("spinful double dot + singlet pairing", dict(spinful=True, pair_meV=0.15)),
    ("spinful double dot + transverse field", dict(spinful=True, bx_meV=0.1)),
    ("spinful double dot + pairing + transverse field", dict(spinful=True, pair_meV=0.15, bx_meV=0.1)),
]
out = []
for name, kw in MODELS:
    spinful = kw.pop("spinful")
    solver, Hq, d = rc.build_ddot(1, 2, spinful, **kw)
    H = Hq.full()
    kept, pred = predicted_partition(H, candidates(4 if spinful else 2, spinful))
    det = detected_partition(solver, d)
    rec = dict(model=name, d=d, conserved=kept, predicted_sectors=len(pred),
               predicted_sizes=sorted({len(g) for g in pred}), detected_sectors=len(det),
               detected_sizes=sorted({len(g) for g in det}), identical=pred == det,
               detected_finer=(len(det) > len(pred)) and all(any(set(g) <= set(p) for p in pred) for g in det))
    out.append(rec); print(json.dumps(rec))
# Anderson impurity (paper model): H diagonal in the occupation basis
from qutip import destroy, qeye, sigmaz, tensor  # noqa: E402
import bench  # noqa: E402
s, _, _ = bench.build(3, 2)
up = tensor(destroy(2), qeye(2)); dn = tensor(sigmaz(), destroy(2))
H = ((bench.EPS / bench.HBAR) * (up.dag() * up + dn.dag() * dn) + (bench.U / bench.HBAR) * up.dag() * up * dn.dag() * dn).full()
kept, pred = predicted_partition(H, {"n_up": up.dag() * up, "n_dn": dn.dag() * dn, "N": up.dag() * up + dn.dag() * dn})
det = detected_partition(s, 4)
rec = dict(model="Anderson impurity", d=4, conserved=kept, predicted_sectors=len(pred), detected_sectors=len(det),
           identical=pred == det, note="H diagonal: every |a><b| is its own sector, D is diagonal")
out.append(rec); print(json.dumps(rec))
(Path(__file__).with_name("sectors_analysis.json")).write_text(json.dumps(out, indent=1))
