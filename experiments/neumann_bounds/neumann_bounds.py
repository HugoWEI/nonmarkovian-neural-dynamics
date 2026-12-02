"""Spectral radius of the tier-wise block-Jacobi iteration after exact
deepest-tier elimination, versus analytic bounds.

Setting (recursive Schur / Neumann preconditioner):
  X_n   = D^{-1}                                  (deepest tier, exact)
  S_l   = L_ll - L_{l,l+1} X_{l+1} L_{l+1,l}      (tier-l diagonal block of the
                                                   Schur complement after exact
                                                   elimination of tiers > l)
  S_l   = M_l - E_l,  M_l = per-ADO diagonal blocks of S_l (incl. self-energy)
  T_l   = M_l^{-1} E_l ;  rho_l = rho(T_l)
Level l = n-1 is the one the preliminary bound refers to.  Tier 0 is never
Jacobi-split: its diagonal block -iL_S is singular.

Norm: Hilbert-Schmidt (Euclidean on QuTiP's Liouville vectors).
"""
from __future__ import annotations
import itertools, json, math, sys, time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, LinearOperator


# ---------------------------------------------------------------- models
def build(model: dict):
    from qutip import destroy, qeye, sigmaz, sigmax, tensor
    from qutip.solver.heom import (HEOMSolver, LorentzianPadeBath,
                                   DrudeLorentzPadeBath, UnderDampedBath)
    kind = model["kind"]
    if kind == "anderson":            # the manuscript's model (one lead)
        up = tensor(destroy(2), qeye(2)); dn = tensor(sigmaz(), destroy(2))
        nu, nd = up.dag()*up, dn.dag()*dn
        H = model.get("eps", -0.5)*(nu+nd) + model.get("U", 1.0)*nu*nd
        G, W, T = model.get("Gamma", 0.1), model.get("W", 5.0), model["T"]
        baths = [LorentzianPadeBath(c, G, W, model.get("mu", 0.05), T,
                                    model["Nk"], tag=s) for s, c in (("u", up), ("d", dn))]
    elif kind == "rlm":               # spinless resonant level
        c = destroy(2); H = model.get("eps", 0.0)*c.dag()*c
        baths = [LorentzianPadeBath(c, model.get("Gamma", 0.1), model.get("W", 5.0),
                                    model.get("mu", 0.0), model["T"], model["Nk"])]
    elif kind == "sb_drude":          # spin-boson, Drude-Lorentz, Pade
        H = 0.5*model.get("eps", 0.0)*sigmaz() + 0.5*model.get("Delta", 1.0)*sigmax()
        baths = [DrudeLorentzPadeBath(sigmaz(), model["lam"], model["gc"],
                                      model["T"], model["Nk"])]
    elif kind == "sb_ud":             # spin-boson, underdamped Brownian mode
        H = 0.5*model.get("eps", 0.0)*sigmaz() + 0.5*model.get("Delta", 1.0)*sigmax()
        baths = [UnderDampedBath(sigmaz(), model["lam"], model["gc"], model["w0"],
                                 model["T"], model["Nk"])]
    else:
        raise ValueError(kind)
    s = HEOMSolver(H, baths, max_depth=model["n"])
    L = s.rhs(0.0).data.as_scipy().tocsr().astype(np.complex128)
    labels = [tuple(l) for l in s.ados.labels]
    gam = np.array([complex(e.vk) for e in s.ados.exponents])
    fermion = kind in ("anderson", "rlm")
    d2 = L.shape[0] // len(labels)
    if not fermion:                   # rescale to symmetric sqrt(n) form (similarity)
        w = np.array([1/math.sqrt(math.prod(math.factorial(x) for x in l)) for l in labels])
        Wd = sp.diags(np.repeat(w, d2)); Wi = sp.diags(np.repeat(1/w, d2))
        L = (Wd @ L @ Wi).tocsr()
    return L, labels, gam, d2, fermion


# ---------------------------------------------------------------- helpers
def blk(Mat, i, j, d2):
    return Mat[i*d2:(i+1)*d2, j*d2:(j+1)*d2]

def opnorm(B):
    B = B.toarray() if sp.issparse(B) else B
    return float(np.linalg.norm(B, 2)) if B.size else 0.0

def spectral_radius(T):
    N = T.shape[0]
    if N <= 3000:
        return float(np.max(np.abs(la.eigvals(T))))
    v = eigs(T, k=3, which="LM", return_eigenvectors=False, tol=1e-10, maxiter=20000)
    return float(np.max(np.abs(v)))

def perron(Nmat):
    if Nmat.shape[0] == 0: return 0.0
    return float(np.max(np.abs(la.eigvals(Nmat))))


def coupling_norms(L, labels, d2, K):
    """Per-exponent sup of upward (into shallower ADO) and downward block norms,
    divided by sqrt(m_k+1) (bosonic, scaled form; = 1 for fermions)."""
    idx = {l: i for i, l in enumerate(labels)}
    a = np.zeros(K); b = np.zeros(K)
    for l in labels:
        for k in range(K):
            lp = list(l); lp[k] += 1; lp = tuple(lp)
            if lp in idx:
                i, j = idx[l], idx[lp]; f = math.sqrt(lp[k])
                a[k] = max(a[k], opnorm(blk(L, i, j, d2))/f)
                b[k] = max(b[k], opnorm(blk(L, j, i, d2))/f)
    return a, b


# ---------------------------------------------------------------- analysis
def analyse(model):
    t0 = time.time()
    L, labels, gam, d2, fermion = build(model)
    n = model["n"]; K = len(gam); g = gam.real; gmin = g.min()
    tiers = np.array([sum(l) for l in labels])
    ados = {t: np.flatnonzero(tiers == t) for t in range(n+1)}
    ex = lambda A: (A[:, None]*d2 + np.arange(d2)).reshape(-1)
    a, b = coupling_norms(L, labels, d2, K)
    kap2 = float(np.max(a*b))          # scaling-invariant uniform product
    ab_raw = float(a.max()*b.max())     # naive uniform product (normalisation dependent)
    out = dict(model=model, K=K, d2=d2, gamma_re=sorted(g.tolist()), gmin=gmin,
               a=a.tolist(), b=b.tolist(), ab_raw=ab_raw, kappa2=kap2, levels={})

    # exact recursive Schur blocks
    Lc = L.tocsr()
    X = None
    for l in range(n, 0, -1):
        I = ex(ados[l])
        Lll = Lc[I][:, I].toarray()
        if l == n:
            S = Lll
        else:
            J = ex(ados[l+1])
            S = Lll - Lc[I][:, J] @ (X @ Lc[J][:, I].toarray())
        X = la.inv(S)
        if l == n:
            continue
        nA = len(ados[l])
        Mblocks = [S[i*d2:(i+1)*d2, i*d2:(i+1)*d2] for i in range(nA)]
        Minv = [la.inv(Mb) for Mb in Mblocks]
        Mi = la.block_diag(*Minv)
        E = la.block_diag(*Mblocks) - S
        T = Mi @ E
        rho = spectral_radius(T)
        # a-posteriori block-norm (Perron) bound
        Nm = np.zeros((nA, nA))
        for i in range(nA):
            for j in range(nA):
                if i != j:
                    Bij = T[i*d2:(i+1)*d2, j*d2:(j+1)*d2]
                    if np.any(Bij): Nm[i, j] = np.linalg.norm(Bij, 2)
        # log-norm (numerical-range) margin of each diagonal block
        delta = np.array([np.linalg.eigvalsh(-(Mb+Mb.conj().T)/2).min() for Mb in Mblocks])
        NH = np.zeros((nA, nA))
        for i in range(nA):
            for j in range(nA):
                if i != j:
                    Eij = E[i*d2:(i+1)*d2, j*d2:(j+1)*d2]
                    if np.any(Eij): NH[i, j] = np.linalg.norm(Eij, 2)
        NH = NH/np.where(delta > 0, delta, np.nan)[:, None]
        okH = bool(np.all(delta > 0))
        lv = dict(tier=l, n_ados=nA, rho=rho, perron_exact=perron(Nm),
                  rowsum_exact=float(Nm.sum(1).max()),
                  delta_min=float(delta.min()),
                  gj_min=float(min(sum(lab[k]*g[k] for k in range(K)) for lab in labels if sum(lab) == l)),
                  lognorm_rowsum=float(np.nansum(NH, 1).max()) if okH else float('inf'),
                  lognorm_perron=perron(np.nan_to_num(NH)) if okH else float('inf'))
        # rigorous lower bounds rho >= |tr T^m / N|^(1/m)
        T2 = T @ T
        lv["lower_tr2"] = float(abs(np.trace(T2))/T.shape[0])**0.5
        lv["lower_tr4"] = float(abs(np.trace(T2 @ T2))/T.shape[0])**0.25
        out["levels"][l] = lv
    out["seconds"] = time.time() - t0
    out["bounds"] = bounds(model, labels, g, a, b, K, n, fermion, gmin, kap2, ab_raw)
    return out


def bounds(model, labels, g, a, b, K, n, fermion, gmin, kap2, ab_raw):
    p = n - 1                          # tier being Jacobi-split
    res = {}
    def frac(num, den): return num/den if den > 0 else float("inf")
    if fermion:
        c = (K-n+1)
        res["prelim_raw"] = frac((n-1)*c*ab_raw, n*(n-1)*gmin**2 - c*ab_raw)
        res["prelim_kappa"] = frac((n-1)*c*kap2, n*(n-1)*gmin**2 - c*kap2)
        # individual rates, a priori: max over tier-p index sets j
        best = 0.0; Nhat_rows = {}
        tierp = [l for l in labels if sum(l) == p]
        idx = {l: i for i, l in enumerate(tierp)}
        Nhat = np.zeros((len(tierp), len(tierp)))
        for l in tierp:
            occ = [k for k in range(K) if l[k]]; emp = [k for k in range(K) if not l[k]]
            gj = sum(g[k] for k in occ)
            sig = sum(a[k]*b[k]/(gj+g[k]) for k in emp)
            if gj - sig <= 0: best = float("inf"); continue
            off = 0.0
            for k in emp:
                for kp in occ:
                    v = a[k]*b[kp]/(gj+g[k])/(gj-sig); off += v
                    lq = list(l); lq[k] = 1; lq[kp] = 0
                    Nhat[idx[l], idx[tuple(lq)]] += v
            best = max(best, off)
        res["individual_rowsum"] = best
        res["individual_perron"] = perron(Nhat) if np.isfinite(best) else float("inf")
        # recursive (tier-uniform) bound for deeper levels, kappa-normalised
        theta = 1/(n*gmin); rec = {}
        for l in range(n-1, 0, -1):
            r = (K-l)*(l+1)*kap2*theta; gl = l*gmin
            rec[l] = r/gl if r < gl else float("inf")
            if l == n-1: rec[l] = min(rec[l], res["prelim_kappa"])
            theta = 1/(gl - r) if r < gl else float("inf")
        res["recursive"] = rec
    else:
        q = min(K, p)
        res["bos_uniform"] = frac(kap2*math.sqrt(K*(K+p)*q*p), n*p*gmin**2 - kap2*(K+p))
        tierp = [l for l in labels if sum(l) == p]
        idx = {l: i for i, l in enumerate(tierp)}
        Nhat = np.zeros((len(tierp), len(tierp))); best = 0.0
        for l in tierp:
            gm = sum(l[k]*g[k] for k in range(K))
            sig = sum(a[k]*b[k]*(l[k]+1)/(gm+g[k]) for k in range(K))
            if gm - sig <= 0: best = float("inf"); continue
            off = 0.0
            for k in range(K):
                for kp in range(K):
                    if kp == k or l[kp] == 0: continue
                    v = a[k]*b[kp]*math.sqrt((l[k]+1)*l[kp])/(gm+g[k])/(gm-sig); off += v
                    lq = list(l); lq[k] += 1; lq[kp] -= 1
                    Nhat[idx[l], idx[tuple(lq)]] += v
            best = max(best, off)
        res["individual_rowsum"] = best
        res["individual_perron"] = perron(Nhat) if np.isfinite(best) else float("inf")
        theta = 1/(n*gmin); rec = {}
        for l in range(n-1, 0, -1):
            r = kap2*math.sqrt(K*(K+l))*math.sqrt(min(K, l+1)*(l+1))*theta; gl = l*gmin
            rec[l] = r/gl if r < gl else float("inf")
            if l == n-1: rec[l] = min(rec[l], res["bos_uniform"])
            theta = 1/(gl - r) if r < gl else float("inf")
        res["recursive"] = rec
    return res


if __name__ == "__main__":
    models = json.load(open(sys.argv[1]))
    allout = []
    for m in models:
        try:
            o = analyse(m)
        except Exception as e:
            o = dict(model=m, error=repr(e))
        allout.append(o)
        print(json.dumps(o, default=float)[:600], flush=True)
    json.dump(allout, open(sys.argv[2], "w"), default=float, indent=1)
