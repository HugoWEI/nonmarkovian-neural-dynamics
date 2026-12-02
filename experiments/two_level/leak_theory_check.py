"""Quantitative test of the Krylov-subspace explanation of the symmetry leakage.

Theory (see LOG.md, section 'Leakage: mathematical explanation'):
  * V = structurally reachable coordinate subspace of the reduced operator S from b = e_0;
    S V ⊆ V, i.e. S_WV = 0 for the complement W, and b ∈ V.
  * IEEE arithmetic keeps structural zeros exact (0*x = 0, 0 + 0 = 0), so any algorithm built
    from sparse products and structure-preserving inversions keeps all Krylov vectors in V.
  * The spectral inverse uses the eigenbasis U of H_S computed by LAPACK from the full matrix;
    U has rounding-level entries across symmetry sectors, so S~ = S + E with E_WV = O(eps).
  * Arnoldi: v_{k+1} = pi_k(S~) b / ||pi_k(S~) b||, ||pi_k(S~) b|| = ||b|| prod_{i<=k} h_{i+1,i},
    pi_k the monic minimiser.  [pi_k(S~)b]_V ~ pi_k(S_VV) b is made small by Arnoldi;
    [pi_k(S~)b]_W = sum_l c_l sum_{i+j=l-1} S_WW^i E_WV S_VV^j b + O(eps^2) is not.
    Hence the leak fraction  l_k = ||[v_{k+1}]_W||  ~  eps * c_k / prod_{i<=k} h_{i+1,i}.
Tests:
  (1) cross-sector magnitude of U (should be ~1e-16, not 0);
  (2) Arnoldi (no restart, MGS + reorthogonalisation) with the spectral and the exact-zero
      operators for 120 steps; record l_k and P_k = prod h_{i+1,i};
  (3) check that l_k * P_k stays within a few orders of magnitude of eps while l_k grows by
      many orders, i.e. that the growth of the leak is the inverse of Arnoldi's compression.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import breadth_first_order

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "heom_steady_state")); sys.path.insert(0, str(ROOT / "src"))
import revision_checks as rc  # noqa: E402
from nonmarkovian_neural_dynamics.spectral_blocks import SectorBlockInverse, SpectralDeepestInverse  # noqa: E402

solver, Hq, d = rc.build_ddot(1, 2, True)
H = Hq.full(); L = rc.generator(solver); keep, last = rc.split(list(solver.ados.labels), d * d)
A = L[keep][:, keep].tocsr(); B = L[keep][:, last].tocsr(); C = L[last][:, keep].tocsr(); D = L[last][:, last].tocsr()
Sec = SectorBlockInverse(D, d * d); Sp = SpectralDeepestInverse(D, H)
tr = np.array([i * d + i for i in range(d)])

# (1) cross-sector entries of U: Fock states grouped by conserved (N_up, N_dn)
n_up = np.array([bin(i).count("1") for i in range(16)])  # placeholder, replaced below
import qutip as qt  # noqa: E402
ops = [qt.tensor(*([qt.sigmaz()] * k + [qt.destroy(2)] + [qt.qeye(2)] * (3 - k))) for k in range(4)]
Nup = np.real(np.diag((ops[0].dag() * ops[0] + ops[2].dag() * ops[2]).full()))
Ndn = np.real(np.diag((ops[1].dag() * ops[1] + ops[3].dag() * ops[3]).full()))
label = list(zip(Nup.round(6), Ndn.round(6)))
E_, U = np.linalg.eigh(H)
# assign each eigenvector to the sector holding most of its weight
sec_of_vec = [max(set(label), key=lambda q: sum(abs(U[a, j]) ** 2 for a in range(16) if label[a] == q)) for j in range(16)]
cross = max(abs(U[a, j]) for a in range(16) for j in range(16) if label[a] != sec_of_vec[j])
out = {"U_max_cross_sector_entry": float(cross)}
print("max |U| across sectors:", cross)


def mv(apply):
    def f(x):
        o = A @ x - B @ apply(C @ x); o[0] = x[tr].sum(); return o
    return f


def arnoldi(f, b, k):
    n = b.size; V = np.zeros((n, k + 1), complex); h = np.zeros(k)
    V[:, 0] = b / np.linalg.norm(b)
    for j in range(k):
        w = f(V[:, j])
        for _ in range(2):
            for i in range(j + 1):
                w -= np.vdot(V[:, i], w) * V[:, i]
        h[j] = np.linalg.norm(w); V[:, j + 1] = w / h[j]
    return V, h


b = np.zeros(A.shape[0], complex); b[0] = 1
S_struct = (A - B @ Sec.M @ C).tolil(); S_struct[0, :] = 0; S_struct[0, tr] = 1; S_struct = S_struct.tocsr()
G = S_struct.T.tocsr().copy(); G.data[:] = 1
Vset = np.zeros(A.shape[0], bool); Vset[breadth_first_order(G, 0, directed=True, return_predecessors=False)] = True
K = 120
res = {}
for name, apply in (("exact-zero (sector)", Sec.apply), ("spectral", Sp.apply)):
    Vk, h = arnoldi(mv(apply), b, K)
    leak = np.linalg.norm(Vk[~Vset, :], axis=0)              # l_k for v_1..v_{K+1}
    P = np.cumprod(h)                                          # prod_{i<=k} h_{i+1,i}, k = 1..K
    res[name] = dict(leak=[float(x) for x in leak], prod_h=[float(x) for x in P])
    print(name, "leak v10, v40, v80, v120:", [f"{leak[k]:.1e}" for k in (10, 40, 80, 120)])
sp_ = res["spectral"]
ratio = [sp_["leak"][k] * sp_["prod_h"][k - 1] for k in range(1, K + 1)]
out["leak_times_prod_h"] = {f"k{k}": float(ratio[k - 1]) for k in (2, 5, 10, 20, 30, 40, 50, 60, 70, 80)}
out["leak"] = {f"k{k}": sp_["leak"][k] for k in (2, 5, 10, 20, 30, 40, 50, 60, 70, 80)}
out["prod_h"] = {f"k{k}": sp_["prod_h"][k - 1] for k in (2, 5, 10, 20, 30, 40, 50, 60, 70, 80)}
out["exact_zero_max_leak"] = float(max(res["exact-zero (sector)"]["leak"]))
out["V_size"] = int(Vset.sum()); out["reduced_size"] = int(A.shape[0])
print(json.dumps(out, indent=1))
Path(__file__).with_name("leak_theory_check.json").write_text(json.dumps(out, indent=1))
