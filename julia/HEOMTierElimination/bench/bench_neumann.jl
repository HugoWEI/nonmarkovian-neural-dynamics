# Neumann order of the block-diagonal smoothing: iterations and time.
# Usage: julia --project=. bench/bench_neumann.jl anderson NK:DEPTH | vib NF:NB
using HierarchicalEOM, HEOMTierElimination, LinearAlgebra, SparseArrays
const HT = HEOMTierElimination
const HBAR = 0.658211928
function anderson(nk, depth)
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    n_up = d_up' * d_up; n_dn = d_dn' * d_dn
    H = (-0.5 / HBAR) * (n_up + n_dn) + (1.0 / HBAR) * n_up * n_dn
    lead(op) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, 0.0, 10.0 / HBAR, 0.03 / HBAR, nk)
    return M_Fermion(H, depth, [lead(d_up), lead(d_dn)]; verbose = false)
end
# vibration-assisted transport of the paper (experiments/mixed_baths/vibrational_transport.py):
# spinless level, two leads at V = 1.6 meV, one underdamped mode with g/omega0 = 1, Pade NK = 2,
# one Matsubara term; separate fermionic (NF) and bosonic (NB) tiers
function vib(nf, nb; nk = 2, V = 1.6)
    d = destroy(2); n = d' * d
    eps0, w0, Gam, kT, W, gb = 0.5, 0.5, 0.02, 0.05, 10.0, 0.05
    g = 1.0 * w0
    H = eps0 * n
    bb = Boson_Underdamped_Matsubara(n, sqrt(2 * w0) * g, gb, w0, kT, 1)
    L = Fermion_Lorentz_Pade(d, Gam / 2, V / 2, W, kT, nk)
    R = Fermion_Lorentz_Pade(d, Gam / 2, -V / 2, W, kT, nk)
    return M_Boson_Fermion(H, nb, nf, [bb], [L, R]; verbose = false)
end
kind, spec = ARGS[1], parse.(Int, split(ARGS[2], ":"))
t = @elapsed M = kind == "anderson" ? anderson(spec...) : vib(spec...)
L = HT._generator(M); nado, d = HT._system_dim(M, L)
R = HT.RestrictedReducedSystem(L, nado, d, HT._levels(M)); b = HT.reduced_rhs(R)
println("$kind $(ARGS[2]): build $(round(t, digits=1)) s, ADOs $nado, reduced $(R.nk)")
for (m, mc) in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 2))
    local P, its, ok
    tp = tg = Inf
    for rep in 1:4                          # first pass compiles; best of the other three
        GC.gc()
        t1 = @elapsed P = HT.TwoLevelRestricted(R; neumann = m, neumann_coarse = mc)
        t2 = @elapsed y, its, ok = HT.gmres_right(v -> HT.reduced_matvec(R, v), b,
                                                  v -> HT.precond_apply(P, v); maxiter = 20)
        rep > 1 && (tp = min(tp, t1); tg = min(tg, t2))
    end
    println("  m=$m m_coarse=$mc levels=$(P.levels): its $its ok=$ok, setup $(round(tp, digits=3)) s, GMRES $(round(tg, digits=3)) s, total $(round(tp + tg, digits=3)) s")
    flush(stdout)
end
