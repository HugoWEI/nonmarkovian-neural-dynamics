"""Is the reachable (physically relevant) subspace of the reduced HEOM system a superoperator
charge sector?  Each unknown is (ADO, a, b) with |a><b| a Fock-space matrix element.  For spin
sigma define  q_sigma = n_sigma(a) - n_sigma(b) + sum over the ADO's exponents of spin sigma of
(+1 for type '+', -1 for type '-').  Prediction: reachable set == {q_up = q_dn = 0} (up to the sign
convention of the exponent types, both conventions are tested).  Writes charge_sectors_check.json."""
import json, sys
from collections import deque
from pathlib import Path
import numpy as np, scipy.sparse as sp
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(HERE.parents[1] / "src"))
import revision_checks as rc  # noqa
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse  # noqa

out = {}
for depth in (2, 3):
    s, Hq, d = rc.build_ddot(1, depth, True)
    L = rc.generator(s); labels = list(s.ados.labels); keep, last = rc.split(labels, d * d)
    A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
    M = SectorBlockInverse(D, d * d).M
    T = (B @ M @ C).tolil(); T[0, :] = 0
    S = sp.csr_matrix(rc.with_trace_row(A, d) - T.tocsr()); S.eliminate_zeros()
    n = S.shape[0]; G = (S != 0).T.tocsr()
    reach = np.zeros(n, bool); reach[0] = True; dq = deque([0])
    while dq:
        i = dq.popleft()
        for j in G.indices[G.indptr[i]:G.indptr[i + 1]]:
            if not reach[j]: reach[j] = True; dq.append(j)
    # occupations of the Fock basis states: modes (1up, 1dn, 2up, 2dn); qutip tensor order -> bit k of state index
    modes = 4
    occ = np.array([[(st >> (modes - 1 - k)) & 1 for k in range(modes)] for st in range(d)])
    nspin = np.stack([occ[:, 0] + occ[:, 2], occ[:, 1] + occ[:, 3]], 1)   # (up, dn)
    exps = s.ados.exponents
    ex_spin = np.array([e.tag[1] if isinstance(e.tag, tuple) else -1 for e in exps])
    types = [str(e.type) for e in exps]
    ex_sign = np.array([+1 if t.endswith("+") or "PLUS" in t.upper() else -1 for t in types])
    res = {}
    for conv in (+1, -1):
        sec = np.zeros(n, bool)
        kept_labels = [labels[i] for i in range(len(labels)) if sum(labels[i]) < max(map(sum, labels))]
        idx = 0
        for lab in kept_labels:
            lab = np.array(lab)
            qa = np.array([(conv * ex_sign[lab > 0] * (ex_spin[lab > 0] == sg)).sum() for sg in (0, 1)])
            for jcol in range(d):           # column-stacking: vec index i + d*j  <-> |i><j|
                for irow in range(d):
                    q = nspin[irow] - nspin[jcol] + qa
                    sec[idx] = np.all(q == 0); idx += 1
        res[f"convention{conv:+d}"] = dict(sector_size=int(sec.sum()), reachable=int(reach.sum()),
                                           identical=bool(np.array_equal(sec, reach)),
                                           reachable_subset_of_sector=bool(np.all(sec[reach])))
    out[f"depth{depth}"] = dict(reduced=int(n), exponent_types=sorted(set(types)), **res)
    print(depth, json.dumps(out[f"depth{depth}"]), flush=True)
Path(__file__).with_name("charge_sectors_check.json").write_text(json.dumps(out, indent=1))
