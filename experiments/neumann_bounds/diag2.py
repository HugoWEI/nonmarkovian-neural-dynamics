import numpy as np, scipy.linalg as la, json, sys
from neumann_bounds import build, blk
m=json.loads(sys.argv[1]); L,labels,gam,d2,ferm=build(m); n=m["n"]; g=gam.real; K=len(gam)
idx={l:i for i,l in enumerate(labels)}
print("gamma",np.round(gam,4))
worst=None
for l in labels:
    if sum(l)!=n-1: continue
    gj=sum(l[k]*g[k] for k in range(K))
    if worst is None or gj<worst[0]: worst=(gj,l)
gj,l=worst; i=idx[l]; print("worst j",l,"g_j",gj)
for k in range(K):
    lp=list(l); lp[k]+=1; lp=tuple(lp)
    if lp not in idx: continue
    q=idx[lp]; Ak=blk(L,i,q,d2).toarray(); Dqi=la.inv(blk(L,q,q,d2).toarray())
    for kp in range(K):
        if lp[kp]==0 or kp==k: continue
        lq=list(lp); lq[kp]-=1; r=idx[tuple(lq)]
        Ckp=blk(L,q,r,d2).toarray()
        print(f" k={k} k'={kp}  ||A D^-1 C||={np.linalg.norm(Ak@Dqi@Ckp,2):.3e}  ||A||={np.linalg.norm(Ak,2):.2f} ||D^-1||={np.linalg.norm(Dqi,2):.3g} 1/g={1/(gj+g[k]):.3g} ||C||={np.linalg.norm(Ckp,2):.3g}")
