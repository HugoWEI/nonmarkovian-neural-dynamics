"""Write sweep.json: the 52 model configurations of the comparison."""
import json

M = []
# spinless resonant level (Gamma = 0.1, W = 5): temperature sweep x depth
for T in [3.0, 1.0, 0.3, 0.1, 0.03, 0.01]:
    for n in [2, 3, 4]:
        M.append(dict(kind="rlm", T=T, Nk=2, n=n))
# resonant level: coupling sweep at T = 0.03
for G in [0.01, 0.3, 1.0]:
    M.append(dict(kind="rlm", T=0.03, Nk=2, n=3, Gamma=G))
# manuscript Anderson model (one lead), T/Gamma = 30, 3, 0.3
for T in [3.0, 0.3, 0.03]:
    for Nk, n in [(1, 2), (1, 3), (1, 4), (2, 3), (3, 3)]:
        M.append(dict(kind="anderson", T=T, Nk=Nk, n=n))
# bosonic spin-boson, Drude-Lorentz bath (Delta = 1)
for lam in [0.02, 0.1, 0.5]:
    for T in [1.0, 0.2]:
        for n in [3, 5]:
            M.append(dict(kind="sb_drude", lam=lam, gc=0.5, T=T, Nk=2, n=n))
# bosonic spin-boson, underdamped mode (w0 = 1, gamma = 0.1)
for lam in [0.02, 0.1]:
    for n in [3, 5]:
        M.append(dict(kind="sb_ud", lam=lam, gc=0.1, w0=1.0, T=0.5, Nk=1, n=n))

if __name__ == "__main__":
    json.dump(M, open("sweep.json", "w"))
    print(len(M), "configurations")
