using HierarchicalEOM, HEOMTierElimination, LinearAlgebra, SparseArrays
const HT = HEOMTierElimination
const HBAR = 0.658211928
d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
n_up = d_up' * d_up; n_dn = d_dn' * d_dn
H = (-0.5 / HBAR) * (n_up + n_dn) + (1.0 / HBAR) * n_up * n_dn
lead(op, N) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, 0.0, 10.0 / HBAR, 0.03 / HBAR, N)
nk, depth = parse.(Int, split(ARGS[1], ":"))
M = M_Fermion(H, depth, [lead(d_up, nk), lead(d_dn, nk)]; verbose = false)
L = HT._generator(M); nado, d = HT._system_dim(M, L); lev = HT._levels(M)
for rep in 1:2
    t1 = @elapsed s = HT.physical_sector(L, nado, d)
    t2 = @elapsed R = HT.RestrictedReducedSystem(L, nado, d, lev)
    t3 = @elapsed P = HT.TwoLevelRestricted(R)
    b = HT.reduced_rhs(R)
    t4 = @elapsed y, its, ok = HT.gmres_right(v -> HT.reduced_matvec(R, v), b, v -> HT.precond_apply(P, v))
    rep == 2 && println("sector $(round(t1,digits=3))s (incl. in reduced), reduced system $(round(t2,digits=3))s, preconditioner $(round(t3,digits=3))s, GMRES $(round(t4,digits=3))s ($its its)")
end
