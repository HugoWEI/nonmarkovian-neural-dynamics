import numpy as np, scipy.linalg as la, json, sys, math
from neumann_bounds import build, blk
def diag(m):
    L,labels,gam,d2,ferm=build(m); n=m["n"]; g=gam.real; K=len(gam)
    idx={l:i for i,l in enumerate(labels)}
    rows=[]
    for l in labels:
        if sum(l)!=n-1: continue
        i=idx[l]; Ljj=blk(L,i,i,d2).toarray(); gj=sum(l[k]*g[k] for k in range(K))
        Sig=np.zeros((d2,d2),complex); prodsum=0
        for k in range(K):
            lp=list(l); lp[k]+=1; lp=tuple(lp)
            if lp not in idx: continue
            q=idx[lp]; Ak=blk(L,i,q,d2).toarray(); Dq=blk(L,q,q,d2).toarray(); Ck=blk(L,q,i,d2).toarray()
            term=Ak@la.solve(Dq,Ck); Sig-=term
            prodsum+=np.linalg.norm(Ak,2)*np.linalg.norm(la.inv(Dq),2)*np.linalg.norm(Ck,2)
        M=Ljj+Sig  # S_jj = L_jj - B D^-1 C (Sig already has minus)
        H=-(M+M.conj().T)/2
        rows.append(dict(gj=gj, sig_norm=np.linalg.norm(Sig,2), sig_prodbound=prodsum,
            sig_herm_min=float(np.linalg.eigvalsh(-(Sig+Sig.conj().T)/2).min()),
            Minv=np.linalg.norm(la.inv(M),2), lognorm_margin=float(np.linalg.eigvalsh(H).min())))
    for key in rows[0]:
        v=np.array([r[key] for r in rows]); print(f"  {key:16s} min {v.min():.4g} max {v.max():.4g}")
for m in json.load(open(sys.argv[1])):
    print(m); diag(m)
