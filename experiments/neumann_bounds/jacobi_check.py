# run the actual block-Jacobi / Neumann iteration on the tier-(n-1) Schur block
import numpy as np, scipy.linalg as la, json, sys
from neumann_bounds import build
m=json.loads(sys.argv[1]); L,labels,gam,d2,f=build(m); n=m["n"]
t=np.array([sum(l) for l in labels]); ex=lambda A:(A[:,None]*d2+np.arange(d2)).reshape(-1)
I=ex(np.flatnonzero(t==n-1)); J=ex(np.flatnonzero(t==n)); Lc=L.tocsr()
S=Lc[I][:,I].toarray()-Lc[I][:,J]@la.solve(Lc[J][:,J].toarray(),Lc[J][:,I].toarray())
nA=len(I)//d2; Mb=[S[i*d2:(i+1)*d2,i*d2:(i+1)*d2] for i in range(nA)]
Mi=la.block_diag(*[la.inv(x) for x in Mb]); E=la.block_diag(*Mb)-S
rng=np.random.default_rng(0); rhs=rng.standard_normal(len(I))+0j; xs=la.solve(S,rhs)
x=np.zeros_like(rhs); errs=[]
for it in range(12):
    x=Mi@(E@x+rhs); errs.append(np.linalg.norm(x-xs))
rates=[errs[i+1]/errs[i] for i in range(len(errs)-1)]
print("rho",max(abs(la.eigvals(Mi@E))),"observed error ratios",np.round(rates[-4:],5))
