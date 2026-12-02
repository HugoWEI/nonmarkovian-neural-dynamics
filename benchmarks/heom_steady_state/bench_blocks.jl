# Experimental (branch experimental/spectral-blocks): deepest-tier inverses in Julia.
#
# Mirrors blocks_parity_precond.py: spinful serial double dot (d = 16), number-conserving and
# parity-only (pairing 0.15 meV + transverse field 0.1 meV), for (Nk, depth) in
# (1,2), (2,2), (1,3); each with block_inverse = :dense, :sector, :spectral and
# precond = :none, :blockjacobi, GMRES restart 100, rtol 1e-12.  Records end-to-end time
# (median of 3, after a warm-up), GMRES iterations, setup time of the inverse, and the full
# residual ||L y||_inf.  One line per run in results/blocks_julia.jsonl.
#
# Run from benchmarks/heom_steady_state (Best performance power mode, plugged in):
#   julia --project=julia_env -t 1 bench_blocks.jl
# (julia_env must contain the package from this branch: run setup_julia_env.jl once after
#  `git checkout experimental/spectral-blocks`, or Pkg.develop the package path again.)

using HierarchicalEOM, HEOMTierElimination, SparseArrays, LinearAlgebra, JSON, Printf
BLAS.set_num_threads(1)

const HBAR = 0.658211928
const GAMMA, W, RATIO, V = 0.1, 5.0, 0.3, 0.1

function ddot(nk, depth; pair = 0.0, bx = 0.0, U = 1.0, U12 = 0.5, t = 0.2)
    m(k) = tensor([j < k ? sigmaz() : j == k ? destroy(2) : qeye(2) for j in 1:4]...)
    ops = [m(k) for k in 1:4]                         # (1 up, 1 dn, 2 up, 2 dn)
    nn = [o' * o for o in ops]
    H = sum((-U / 2 / HBAR) * x for x in nn)
    H += (U / HBAR) * (nn[1] * nn[2] + nn[3] * nn[4])
    H += (U12 / HBAR) * (nn[1] + nn[2]) * (nn[3] + nn[4])
    H += (t / HBAR) * (ops[1]' * ops[3] + ops[3]' * ops[1] + ops[2]' * ops[4] + ops[4]' * ops[2])
    if pair != 0
        P = ops[1] * ops[4] + ops[3] * ops[2]; H += (pair / HBAR) * (P + P')
    end
    if bx != 0
        F = ops[1]' * ops[2] + ops[3]' * ops[4]; H += (bx / HBAR) * (F + F')
    end
    T = RATIO * GAMMA
    baths = [Fermion_Lorentz_Pade(ops[i], GAMMA / HBAR, mu / HBAR, W / HBAR, T / HBAR, nk)
             for (i, mu) in ((1, V / 2), (2, V / 2), (3, -V / 2), (4, -V / 2))]
    return M_Fermion(H, depth, baths; verbose = false), H
end

function generator(M)
    d = M.data
    for _ in 1:4
        d isa SparseMatrixCSC && return d
        d = hasproperty(d, :A) ? d.A : d.data
    end
end

# warm-up (compilation excluded)
let (M, H) = ddot(1, 2)
    for bi in (:dense, :sector, :spectral), pc in (:none, :blockjacobi)
        steadystate_eliminated(M; block_inverse = bi, H = H, precond = pc, restart = 100)
    end
end

mkpath("results")
for (model, kw) in (("number-conserving", (;)), ("parity-only", (pair = 0.15, bx = 0.1)))
    for (nk, depth) in ((1, 2), (2, 2), (1, 3))
        M, H = ddot(nk, depth; kw...)
        L = generator(M)
        for pc in (:none, :blockjacobi), bi in (:dense, :sector, :spectral)
            ts = Float64[]; info = Dict{Symbol, Any}(); y = nothing
            for _ in 1:3
                GC.gc()
                t = @elapsed y = steadystate_eliminated(M; block_inverse = bi, H = H, precond = pc,
                                                        restart = 100, info = info)
                push!(ts, t)
            end
            r = L * y.data
            rec = Dict("model" => model, "Nk" => nk, "depth" => depth, "unknowns" => size(L, 1),
                       "block_inverse" => string(bi), "precond" => string(pc),
                       "median_s" => sort(ts)[2], "times_s" => ts, "iterations" => info[:iterations],
                       "solved" => info[:solved], "inverse_setup_s" => info[:deepest_inverse_setup_s],
                       "res_inf" => maximum(abs, r), "peak_rss_gb" => Sys.maxrss() / 2^30,
                       "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model)
            open(joinpath("results", "blocks_julia.jsonl"), "a") do io; println(io, JSON.json(rec)) end
            @printf("%-18s Nk=%d n=%d %-11s %-8s  %7.3fs  it=%5d  setup=%.4fs  ||Ly||=%.1e\n",
                    model, nk, depth, pc, bi, sort(ts)[2], info[:iterations],
                    info[:deepest_inverse_setup_s], maximum(abs, r))
        end
    end
end
