# Stationary state of the Anderson model: HierarchicalEOM direct solve vs this package.
# Usage: julia --project=. bench_restricted.jl NK:DEPTH ...
using HierarchicalEOM, HEOMTierElimination, LinearAlgebra, SparseArrays
const HBAR = 0.658211928
d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
n_up = d_up' * d_up; n_dn = d_dn' * d_dn
H = (-0.5 / HBAR) * (n_up + n_dn) + (1.0 / HBAR) * n_up * n_dn
lead(op, N) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, 0.0, 10.0 / HBAR, 0.03 / HBAR, N)
function bench(nk, depth; direct = true)
    t = @elapsed M = M_Fermion(H, depth, [lead(d_up, nk), lead(d_dn, nk)]; verbose = false)
    rho, info = steadystate_restricted(M)                     # warm-up (compilation)
    tr_ = minimum(@elapsed(steadystate_restricted(M)) for _ in 1:3)
    rho, info = steadystate_restricted(M)
    nr = real(tr(n_up.data * rho))
    s = "NK=$nk N=$depth ADOs=$(length(M.hierarchy.idx2nvec)) full=$(info.full) restricted=$(info.unknowns) reduced=$(info.reduced) its=$(info.iterations) levels=$(info.levels) | build M $(round(t, digits=2))s, restricted solve $(round(tr_, digits=3))s, n_up=$(round(nr, digits=12))"
    if direct
        steadystate(M; verbose = false)
        td = @elapsed a = steadystate(M; verbose = false)
        nd = real(expect(n_up, getRho(a)))
        s *= " | HierarchicalEOM direct $(round(td, digits=2))s n_up=$(round(nd, digits=12))"
    end
    println(s); flush(stdout)
end
for arg in ARGS
    nk, d, dir = split(arg, ":") .|> x -> parse(Int, x)
    bench(nk, d; direct = dir == 1)
end
