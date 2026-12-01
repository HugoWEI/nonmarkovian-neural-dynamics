# Revision benchmark (December 2026): accuracy and memory of the Julia solves.
#
# For one case and one method per process (so that the peak resident memory,
# Sys.maxrss(), belongs to that solve alone), this script records
#   * end-to-end time: all repeats, median, min, max (generator construction and
#     JIT compilation excluded; one warm-up solve on a small case first)
#   * the full reconstructed hierarchy residual ||L y||_inf, the relative residual
#     ||L y||_inf / (||L||_inf ||y||_inf), the trace error |Tr rho_0 - 1|
#   * the relative full-vector error ||y - y_ref||_2 / ||y_ref||_2 against an exact
#     direct solve of the reduced system (UMFPACK), where that solve fits in memory
#   * GMRES iterations, bytes allocated, peak resident memory of the process
#
# Use the pinned environment next to this file so that the exact versions are
# archived in Manifest.toml:
#   cd benchmarks/heom_steady_state
#   julia --project=julia_env -e 'using Pkg;
#       Pkg.add([PackageSpec(name="HierarchicalEOM", version="2.17.0"),
#                PackageSpec(name="Krylov", version="0.10.12"), PackageSpec(name="JSON")]);
#       Pkg.develop(path="../../julia/HEOMTierElimination")'
#   git add julia_env/Project.toml julia_env/Manifest.toml
# Then, from benchmarks/heom_steady_state (PowerShell):
#   foreach ($c in "7,3","5,4","7,4","5,5") { foreach ($m in "full","reduced") {
#       julia --project=julia_env -t 1 bench_revision.jl $c $m } }
#   julia --project=julia_env -t 1 bench_revision.jl 7,5 full 100
#   julia --project=julia_env -t 1 bench_revision.jl 7,5 reduced 100
# Results are appended to results/revision_julia.jsonl, one JSON line per run.

using HierarchicalEOM, HEOMTierElimination, SparseArrays, LinearAlgebra, Krylov, JSON, Printf
import Pkg

const HBAR = 0.658211928
const GAMMA, W, U, EPS, MU, RATIO = 0.1, 5.0, 1.0, -0.5, 0.05, 0.3
const RTOL, ATOL = 1e-12, 1e-14
BLAS.set_num_threads(1)

nk, depth = parse.(Int, split(ARGS[1], ","))
method = ARGS[2]
restart = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 0
reps = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : (nk * depth >= 28 ? 3 : 5)

d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
n_up = d_up' * d_up
H = (EPS / HBAR) * (n_up + d_dn' * d_dn) + (U / HBAR) * n_up * (d_dn' * d_dn)
mkbath(op, k) = Fermion_Lorentz_Pade(op, GAMMA / HBAR, MU / HBAR, W / HBAR, RATIO * GAMMA / HBAR, k)
build(k, n) = M_Fermion(H, n, [mkbath(d_up, k), mkbath(d_dn, k)]; verbose = false)

function generator(M)
    d = M.data
    for _ in 1:4
        d isa SparseMatrixCSC && return d
        if hasproperty(d, :A); d = d.A elseif hasproperty(d, :data); d = d.data else break end
    end
    error("no assembled generator")
end
constraint(n) = sparse(ones(Int, 4), [(k - 1) * 5 + 1 for k in 1:4], ones(ComplexF64, 4), n, n)
gm(A, b) = restart > 0 ?
    gmres(A, b; rtol = RTOL, atol = ATOL, memory = restart, restart = true, itmax = 50_000) :
    gmres(A, b; rtol = RTOL, atol = ATOL)

function full_gmres(M)
    L = generator(M); n = size(L, 1)
    b = zeros(ComplexF64, n); b[1] = 1
    x, st = gm(L + constraint(n), b)
    return x, st.niter
end
reduced(M) = (r = steadystate_eliminated(M; restart = restart); (r.data, -1))

# warm-up on a small case (compilation excluded)
let M = build(3, 3); full_gmres(M); steadystate_eliminated(M); steadystate_eliminated(M; restart = 20) end

M = build(nk, depth)
L = generator(M); n = size(L, 1)
f = method == "full" ? (() -> full_gmres(M)) : (() -> reduced(M))
ts = Float64[]; y = nothing; iters = -1; alloc = 0
for _ in 1:reps
    GC.gc()
    stats = @timed f()
    push!(ts, stats.time); global alloc = stats.bytes
    global y, iters = stats.value
end
r = L * y
rec = Dict{String,Any}(
    "Nk" => nk, "depth" => depth, "method" => method, "restart" => restart, "unknowns" => n,
    "times_s" => ts, "median_s" => sort(ts)[cld(reps, 2)], "min_s" => minimum(ts), "max_s" => maximum(ts),
    "iterations" => iters, "bytes_allocated_last_run" => alloc,
    "peak_rss_gb" => round(Sys.maxrss() / 2^30, digits = 3),
    "res_inf" => maximum(abs, r),
    "res_rel" => maximum(abs, r) / (opnorm(L, Inf) * maximum(abs, y)),
    "trace_err" => abs(sum(y[(k - 1) * 5 + 1] for k in 1:4) - 1),
    "n_up" => real(sum(n_up.data[i, j] * y[(j - 1) * 4 + i] for i in 1:4, j in 1:4)))
if n <= 1_000_000   # exact reference: direct solve of the reduced system
    ref = steadystate_eliminated(M; method = :direct).data
    rec["rel_vec_err"] = norm(y - ref) / norm(ref)
    rec["max_abs_diff"] = maximum(abs, y - ref)
end
rec["environment"] = Dict("julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model,
    "ram_gb" => round(Sys.total_memory() / 2^30, digits = 1), "os" => string(Sys.KERNEL),
    "packages" => Dict(string(p.name) => string(p.version) for p in values(Pkg.dependencies())
                       if p.name in ("HierarchicalEOM", "HEOMTierElimination", "Krylov", "QuantumToolbox")))
mkpath("results")
open(joinpath("results", "revision_julia.jsonl"), "a") do io; println(io, JSON.json(rec)) end
@printf("Nk=%d depth=%d %s: median %.2fs (min %.2f, max %.2f), iters %d, ||Ly||_inf=%.1e, peak RSS %.2f GB\n",
        nk, depth, method, rec["median_s"], rec["min_s"], rec["max_s"], iters, rec["res_inf"], rec["peak_rss_gb"])
