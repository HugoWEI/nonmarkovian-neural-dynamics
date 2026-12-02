"""First-order (linearised) prediction of the Krylov leak, compared with the observed leak.

Exact Arnoldi with S (sector inverse, exact zeros) gives V_k in V and H.  With S~ = S + E the
W-part w_k of the computed basis vector obeys, to first order in E,
    h_{k+1,k} w_{k+1} = S_WW w_k + (E v_k)_W - sum_{i<=k} h_{ik} w_i        (*)
(with S_WV = 0 so V-parts do not feed W).  Running (*) with the exact h_{ik} and the exact
v_k gives a prediction that uses no information from the perturbed run except E.
Also computed: spectra of S_VV and S_WW, to explain why the Arnoldi polynomial, which is
small on spec(S_VV), is large on spec(S_WW).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import leak_theory_check as L0   # reuses operators (re-runs the cheap check; fine)
A,B,C,Sec,Sp,tr,Vset,b = L0.A,L0.B,L0.C,L0.Sec,L0.Sp,L0.tr,L0.Vset,L0.b
fS, fSt = L0.mv(Sec.apply), L0.mv(Sp.apply)
K = 100
n = b.size; V = np.zeros((n, K+1), complex); H = np.zeros((K+1, K), complex)
V[:,0] = b
for j in range(K):
    w = fS(V[:,j])
    for _ in range(2):
        for i in range(j+1):
            c = np.vdot(V[:,i], w); H[i,j] += c; w -= c*V[:,i]
    H[j+1,j] = np.linalg.norm(w); V[:,j+1] = w/H[j+1,j]
assert np.abs(V[~Vset]).max() == 0
Wi = ~Vset
def SWW(x):  # apply S to a vector supported on W, keep W part
    y = np.zeros(n, complex); y[Wi] = x; return fS(y)[Wi]
Wk = [np.zeros(Wi.sum(), complex)]
pred = [0.0]
for k in range(K):
    Ev = (fSt(V[:,k]) - fS(V[:,k]))[Wi]
    r = SWW(Wk[k]) + Ev - sum(H[i,k]*Wk[i] for i in range(k+1))
    Wk.append(r/H[k+1,k]); pred.append(np.linalg.norm(Wk[-1]))
# observed: perturbed Arnoldi
Vt, _ = L0.arnoldi(fSt, b, K)
obs = np.linalg.norm(Vt[Wi], axis=0)
ks = [2,5,10,20,30,40,50,60,70]
rows = {f"k{k}": dict(observed=float(obs[k]), first_order=float(pred[k]), ratio=float(obs[k]/pred[k]) if pred[k] else None) for k in ks}
for k in ks: print(k, f"{obs[k]:.2e}", f"{pred[k]:.2e}")
# spectra
S = (A - B @ Sec.M @ C).tolil(); S[0,:] = 0; S[0,tr] = 1; S = S.tocsr()
iv, iw = np.flatnonzero(Vset), np.flatnonzero(Wi)
eV = np.linalg.eigvals(S[iv][:,iv].toarray()); eW = np.linalg.eigvals(S[iw][:,iw].toarray())
Hk = H[:60,:60]; ritz = np.linalg.eigvals(Hk)
def poly_abs(z):  # |pi_60(z)| / prod h  with pi monic having roots = Ritz values (GMRES/Arnoldi poly up to scaling)
    return np.exp(np.sum(np.log(np.abs(z[:,None]-ritz[None,:])),axis=1) - np.sum(np.log(np.abs(np.diag(H[1:61,:60])))))
out = dict(rows=rows,
           spec_VV=dict(n=len(eV), max_abs=float(abs(eV).max()), min_abs=float(abs(eV).min())),
           spec_WW=dict(n=len(eW), max_abs=float(abs(eW).max()), min_abs=float(abs(eW).min())),
           arnoldi_poly_k60=dict(median_on_specVV=float(np.median(poly_abs(eV))), median_on_specWW=float(np.median(poly_abs(eW))),
                                 max_on_specWW=float(poly_abs(eW).max())))
print(json.dumps(out, indent=1))
Path(__file__).with_name("leak_theory_linearised.json").write_text(json.dumps(out, indent=1))
