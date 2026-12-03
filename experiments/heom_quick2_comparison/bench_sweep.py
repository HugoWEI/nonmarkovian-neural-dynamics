"""Chemical-potential sweep: StationarySweep (structure, preconditioner and solution reuse)
against independent solves, for three initial-guess options.
Usage: python bench_sweep.py NK NPOINTS   (Anderson model, depth 4, mu in [-0.6, 0.6] meV)"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from nonmarkovian_neural_dynamics.sweep import StationarySweep
from nonmarkovian_neural_dynamics.compressed_heom import steady_state_compressed
from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths
a=np.array([[0,1],[0,0]],complex); up=np.kron(a,np.eye(2)); dn=np.kron(np.diag([1.,-1]),a); nu=up.T@up; nd=dn.T@dn
HB=0.658211928; H=(-0.5/HB)*(nu+nd)+(1/HB)*nu@nd
nk=int(sys.argv[1]); npts=int(sys.argv[2])
ex=lambda mu: lorentzian_pade_baths([dict(Q=o,gamma=0.1/HB,W=5/HB,mu=mu/HB,T=0.03/HB,Nk=nk) for o in (up,dn)])
mus=np.linspace(-0.6,0.6,npts)
t=time.perf_counter(); ref=[float(np.real(np.trace(nu@steady_state_compressed(H,ex(mu),4)[0]))) for mu in mus]; tcold=time.perf_counter()-t
print(f"{nk}:4, {npts} points, step {mus[1]-mus[0]:.3f} meV: independent solves {tcold:.2f} s")
for extr in (None,"previous","linear"):
    sw=StationarySweep(4,extrapolate=extr); t=time.perf_counter(); out=[]
    for mu in mus:
        rho,info=sw.solve(H,ex(mu)); out.append((float(np.real(np.trace(nu@rho))),info))
    tsw=time.perf_counter()-t
    print(f"  guess={str(extr):8s} {tsw:.2f} s ({tcold/tsw:.1f}x)  max|dn_up| {max(abs(o[0]-r) for o,r in zip(out,ref)):.1e}  total its {sum(o[1]['iterations'] for o in out)}  P builds {sw.n_preconditioner}  conv {all(o[1]['converged'] for o in out)}")
