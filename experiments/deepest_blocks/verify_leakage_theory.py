"""Independent check of the leakage identities of the appendix, in 60-digit arithmetic (mpmath),
on random small matrices with a prescribed invariant subspace.

Setting: n = 14, P = projector onto the first p = 5 coordinates, Q = I - P.
A has Q A P = 0 (range P invariant; P A Q != 0 allowed); b in range P; Atil = A + dA with
dA random of size eps (generic: Q dA P != 0).  Exact Arnoldi (classical Gram-Schmidt in
60 digits) on Atil, k steps.  Checks:

 (R)  l_{j+1} = (A_Q l_j + Q dA v_j - sum_i h_ij l_i) / h_{j+1,j},   A_Q = Q A Q
 (C)  l_{j+1} = sum_{m=1}^{j} chi_{m+1:j}(A_Q) Q dA v_m / prod_{i=m}^{j} h_{i+1,i},
      chi_{a:b}(z) = det(z I - H[a:b, a:b])  (chi of an empty block = 1)
 (D)  Q Atil^k v_1 = sum_{m=0}^{k-1} A_Q^{k-1-m} Q dA Atil^m v_1
 (B)  ||l_{j+1}|| <= sum_m ||chi_{m+1:j}(A_Q)|| ||Q dA v_m|| / prod h      (upper bound)
 (T)  with a symmetry-preserving implementation Ahat (Q Ahat P = 0) the leakage is exactly 0
 (S1) A invertible and Q A P = 0  =>  x = A^{-1} b lies in range P, and solves Ahat x = b for any
      Ahat with P Ahat P = P A P and Q Ahat P = 0 (e.g. Ahat = PAP + Q Atil Q)
 (S2) counter-example: if Q A P != 0, the projected operator P A P + Q A Q changes the solution
 (S3) A singular on range Q but A_P = P A P|P invertible: GMRES on range P still returns A_P^{-1} b,
      which solves A x = b.
Prints the maximal relative discrepancies; all should be ~1e-50 (or True).
"""
import json
from pathlib import Path

import mpmath as mp

mp.mp.dps = 60
rng_seed = 11
import random
random.seed(rng_seed)
n, p, k, eps = 14, 5, 10, mp.mpf("1e-16")


def rnd():
    return mp.mpc(random.gauss(0, 1), random.gauss(0, 1))


def rand_matrix(r, c):
    return mp.matrix([[rnd() for _ in range(c)] for _ in range(r)])


Pm = mp.matrix(n, n); Qm = mp.matrix(n, n)
for i in range(n):
    (Pm if i < p else Qm)[i, i] = 1
A = rand_matrix(n, n)
for i in range(p, n):
    for j in range(p):
        A[i, j] = 0                                     # Q A P = 0
dA = rand_matrix(n, n) * eps
At = A + dA
AQ = Qm * A * Qm
b = mp.matrix([rnd() if i < p else 0 for i in range(n)])


def nrm(v):
    return mp.sqrt(sum(abs(v[i]) ** 2 for i in range(v.rows)))


def dot(u, v):
    return sum(mp.conj(u[i]) * v[i] for i in range(u.rows))


def arnoldi(M, v0, k):
    V = [v0 / nrm(v0)]; H = mp.matrix(k + 1, k)
    for j in range(k):
        w = M * V[j]
        for _ in range(2):
            for i in range(j + 1):
                h = dot(V[i], w); H[i, j] += h; w = w - h * V[i]
        H[j + 1, j] = nrm(w)
        if H[j + 1, j] < mp.mpf("1e-40"):
            V.append(w * 0); break
        V.append(w / H[j + 1, j])
    return V, H


V, H = arnoldi(At, b, k)
l = [Qm * v for v in V]
out = {}

# (R)
errR = mp.mpf(0)
for j in range(k):
    rhs = (AQ * l[j] + Qm * dA * V[j] - sum((H[i, j] * l[i] for i in range(j + 1)), mp.matrix(n, 1))) / H[j + 1, j]
    errR = max(errR, nrm(l[j + 1] - rhs) / max(nrm(l[j + 1]), mp.mpf("1e-300")))
out["R_recurrence_max_rel_err"] = float(errR)


def charpoly_eval(Hsub, X, v):
    """chi(X) v for chi(z) = det(z I - Hsub), using the Hessenberg determinant recurrence
    implemented with coefficients: compute polynomial coefficients via mp.charpoly-free route:
    build chi from eigen-free Faddeev-LeVerrier in 60 digits."""
    m = Hsub.rows
    if m == 0:
        return v
    # Faddeev-LeVerrier: coefficients c_k of det(zI - H) = sum c_k z^k
    I = mp.eye(m); Mk = mp.matrix(m, m); c = [mp.mpf(0)] * (m + 1); c[m] = mp.mpf(1)
    for kk in range(1, m + 1):
        Mk = Hsub * Mk + c[m - kk + 1] * I
        c[m - kk] = -sum((Hsub * Mk)[i, i] for i in range(m)) / kk
    # Horner on vectors
    y = c[m] * v
    for kk in range(m - 1, -1, -1):
        y = X * y + c[kk] * v
    return y


def sub(Hm, a, bnd):        # rows/cols a..bnd inclusive (0-based), empty if a > bnd
    if a > bnd:
        return mp.matrix(0, 0)
    return mp.matrix([[Hm[i, j] for j in range(a, bnd + 1)] for i in range(a, bnd + 1)])


# (C) and (B): 0-based: l_{j+1} = sum_{m=0}^{j} chi_{m+1..j}(AQ) Q dA v_m / prod_{i=m}^{j} h_{i+1,i}
errC = mp.mpf(0); bound_ok = True; ratios = []
for j in range(k):
    acc = mp.matrix(n, 1); bnd = mp.mpf(0)
    for m in range(j + 1):
        pr = mp.mpf(1)
        for i in range(m, j + 1):
            pr *= H[i + 1, i]
        e = Qm * dA * V[m]
        term = charpoly_eval(sub(H, m + 1, j), AQ, e) / pr
        acc += term
        # ||chi(AQ)|| (2-norm) times ||e||
        Hs = sub(H, m + 1, j)
        Xchi = mp.matrix(n, n)
        for c_ in range(n):
            ec = mp.matrix(n, 1); ec[c_] = 1
            col = charpoly_eval(Hs, AQ, ec)
            for r_ in range(n):
                Xchi[r_, c_] = col[r_]
        sv = mp.svd_c(Xchi, compute_uv=False); s_max = max(sv[i] for i in range(sv.rows))
        bnd += s_max * nrm(e) / abs(pr)
    errC = max(errC, nrm(l[j + 1] - acc) / max(nrm(l[j + 1]), mp.mpf("1e-300")))
    bound_ok = bound_ok and (nrm(l[j + 1]) <= bnd * (1 + mp.mpf("1e-40")))
    ratios.append(float(bnd / nrm(l[j + 1])))
out["C_closed_form_max_rel_err"] = float(errC)
out["B_bound_holds"] = bool(bound_ok)
out["B_bound_over_actual"] = ratios

# (D) Duhamel
errD = mp.mpf(0); v1 = V[0]
pows = [v1]
for m in range(k):
    pows.append(At * pows[-1])
for kk in range(1, k + 1):
    lhs = Qm * pows[kk]
    rhs = mp.matrix(n, 1)
    for m in range(kk):
        y = Qm * dA * pows[m]
        for _ in range(kk - 1 - m):
            y = AQ * y
        rhs += y
    errD = max(errD, nrm(lhs - rhs) / max(nrm(lhs), mp.mpf("1e-300")))
out["D_duhamel_max_rel_err"] = float(errD)

# (T) symmetry-preserving implementation: Ahat = P Atil P + Q Atil Q + P Atil Q  (only Q Atil P removed)
Ahat = At - Qm * At * Pm
Vh, Hh = arnoldi(Ahat, b, k)
out["T_max_leak_symmetry_preserving"] = float(max(nrm(Qm * v) for v in Vh))
out["T_max_leak_perturbed"] = float(max(nrm(Qm * v) for v in V))

# (S1)
x = mp.lu_solve(A, b)
out["S1_Qx_norm"] = float(nrm(Qm * x) / nrm(x))
Ahat2 = Pm * A * Pm + Qm * At * Qm          # P A P exact, Q A P = 0, P A Q dropped as well
out["S1_residual_projected"] = float(nrm(Ahat2 * x - b) / nrm(b))
# (S2) counter-example: A2 with Q A2 P != 0
A2 = rand_matrix(n, n)
x2 = mp.lu_solve(A2, b)
x2p = mp.lu_solve(Pm * A2 * Pm + Qm * A2 * Qm, b)
out["S2_solution_change_when_QAP_nonzero"] = float(nrm(x2 - x2p) / nrm(x2))
# (S3) A_Q singular: zero out the Q-Q block of A (A singular), A_P invertible
A3 = A.copy()
for i in range(p, n):
    for j in range(p, n):
        A3[i, j] = 0
V3, H3 = arnoldi(A3, b, p)                       # Krylov space of dim p inside range P
Hs = sub(H3, 0, p - 1)
e1 = mp.matrix(p, 1); e1[0] = nrm(b)
y = mp.lu_solve(Hs, e1)                        # exact (FOM = GMRES at termination, h_{p+1,p} = 0)
x3 = sum((y[i] * V3[i] for i in range(p)), mp.matrix(n, 1))
out["S3_h_terminal"] = float(abs(H3[p, p - 1]))
out["S3_residual"] = float(nrm(A3 * x3 - b) / nrm(b))
print(json.dumps(out, indent=1))
Path(__file__).with_name("verify_leakage_theory.json").write_text(json.dumps(out, indent=1))
