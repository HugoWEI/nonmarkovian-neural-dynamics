"""Closed-form rate-weighted (Cauchy-Schwarz, Vadimov Lemma-2 style) bound at level p=n-1.
Fermions: rho <= sup_j sqrt(Ca*Gc_j*Cb*g_j) / ((g_j+gmin)*(g_j - Lam*Gc_j/(g_j+gmin)))
   with Gc_j = sum_{k not in j} g_k <= gamma_tot ; evaluated at worst case over admissible g_j.
Bosons:  rho <= sup_m sqrt(Ca*(g_m+gam)*Cb*g_m) / ((g_m+gmin)*(g_m - Lam*(g_m+gam)/(g_m+gmin)))
Ca=sum a_k^2/g_k, Cb=sum b_k^2/g_k, Lam=max a_k b_k/g_k, gam=sum g_k."""
import json, math, itertools, numpy as np
D=json.load(open("sweep_out.json"))
def cs(o):
    m=o["model"]; n=m["n"]; p=n-1; g=np.array(o["gamma_re"]); 
    # gamma_re is sorted; a,b are in exponent order -> recompute pairing-free constants
    a=np.array(o["a"]); b=np.array(o["b"])
    from neumann_bounds import build
    _,_,gam,_,ferm=build(m); gk=gam.real
    Ca=np.sum(a**2/gk); Cb=np.sum(b**2/gk); Lam=np.max(a*b/gk); gt=gk.sum(); gmin=gk.min()
    # admissible g_j values: all sums of p rates (with repetition for bosons)
    combos = itertools.combinations(range(len(gk)),p) if ferm else itertools.combinations_with_replacement(range(len(gk)),p)
    worst=0
    for c in combos:
        gj=gk[list(c)].sum()
        Gc = gt - gj if ferm else gj+gt
        den=(gj+gmin)*(gj-Lam*Gc/(gj+gmin))
        if den<=0: return float("inf")
        worst=max(worst, math.sqrt(Ca*Gc*Cb*gj)/den)
    return worst
rows=[]
for o in D:
    if "error" in o: continue
    m=o["model"]; n=m["n"]; lv=o["levels"][str(n-1)]
    v=cs(o); o["bounds"]["cauchy_schwarz"]=v
    rows.append((m, lv["rho"], v, o["bounds"]["individual_rowsum"]))
    assert v>=lv["rho"]-1e-12
json.dump(D,open("sweep_out.json","w"),default=float,indent=1)
fin=[r for r in rows if np.isfinite(r[2])]
print("finite CS bounds:",len(fin),"of",len(rows))
for r in fin: print({k:v for k,v in r[0].items()}, "rho=%.3g CS=%.3g ind=%.3g"%r[1:])
