# Julia side of the paired Julia/Python validation (experiments/julia_validation).
#
# Two modes, each in its own process (driven by run_validation.ps1 / run_validation.sh):
#   julia --project=<env> -t 1 bench_julia.jl build CASE
#       builds the HierarchicalEOM model and serialises it to cache/CASE.jls
#   julia --project=<env> -t 1 bench_julia.jl run CASE METHOD [REPEATS]
#       warm-up on a tiny model with the same METHOD (JIT excluded), loads cache/CASE.jls,
#       then times steadystate_eliminated REPEATS times (default 3) and appends one JSON
#       line to results/julia.jsonl.
#
# Settings matched to bench_python.py: right preconditioning; trace functional ADDED to row 0
# (the package convention, = Python ReducedSystem(trace_mode="add")); GMRES restart 100,
# rtol 1e-12, atol 1e-14, at most 5000 iterations; one BLAS thread.
# Memory: peak RSS of the process (Sys.maxrss) minus its RSS right after loading the cached
# model; the peak also includes the deserialisation, as the Python side's includes unpickling.
#
# CASE:   number:1:2  parity:1:2  parity:1:3  anderson:5:4  anderson:7:4  bosonic:0.5:5
# METHOD: gmres:none:sector  gmres:bj:sector  gmres:none:spectral  gmres:bj:spectral
#         gmres:twolevel:sector (two-level preconditioner, order (0,0))
#         direct:none:sector (spectral only for the double dot; the Anderson deepest tier is
#         diagonal, where every inverse is the same exact diagonal inverse)

using HierarchicalEOM, HEOMTierElimination, SparseArrays, LinearAlgebra, Serialization, JSON, Printf
BLAS.set_num_threads(1)

const HBAR = 0.658211928
const GAMMA, W, RATIO = 0.1, 5.0, 0.3
const RESTART, RTOL, ATOL, ITMAX = 100, 1e-12, 1e-14, 5000
const HERE = @__DIR__

# Anderson impurity, as benchmarks/heom_steady_state/bench_revision.jl and bench.py
function anderson(nk, depth)
    U, EPS, MU = 1.0, -0.5, 0.05
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    nup, ndn = d_up' * d_up, d_dn' * d_dn
    H = (EPS / HBAR) * (nup + ndn) + (U / HBAR) * nup * ndn
    bath(op) = Fermion_Lorentz_Pade(op, GAMMA / HBAR, MU / HBAR, W / HBAR, RATIO * GAMMA / HBAR, nk)
    return M_Fermion(H, depth, [bath(d_up), bath(d_dn)]; verbose = false), H, [nup, ndn]
end

# Spinful serial double dot, as bench_blocks.jl and revision_checks.build_ddot
function ddot(nk, depth; pair = 0.0, bx = 0.0, U = 1.0, U12 = 0.5, t = 0.2, V = 0.1)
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
    baths = [Fermion_Lorentz_Pade(ops[i], GAMMA / HBAR, mu / HBAR, W / HBAR, RATIO * GAMMA / HBAR, nk)
             for (i, mu) in ((1, V / 2), (2, V / 2), (3, -V / 2), (4, -V / 2))]
    return M_Fermion(H, depth, baths; verbose = false), H, nn
end

# Bosonic spin chain, as experiments/two_level/bench_two_level.py: bosonic (4 spins, Drude-Lorentz
# baths on the end spins, lambda = lam, gamma = 1, T = 0.5, one Matsubara term: QuTiP
# DrudeLorentzBath(Nk = 1) <-> HierarchicalEOM Boson_DrudeLorentz_Matsubara(N = 1)).
# Observables: <sigma_z> of every spin.
function bosonic(lam, depth)
    NS = 4
    site(op, k) = tensor([j == k ? op : qeye(2) for j in 0:(NS - 1)]...)
    H = sum(1.0 * site(sigmaz(), i) * site(sigmaz(), i + 1) for i in 0:(NS - 2))
    H += sum(0.7 * site(sigmax(), i) + 0.3 * site(sigmaz(), i) for i in 0:(NS - 1)) + 0.25 * site(sigmaz(), 0)
    baths = [Boson_DrudeLorentz_Matsubara(site(sigmaz(), k), lam, 1.0, 0.5, 1) for k in (0, NS - 1)]
    return M_Boson(H, depth, baths; verbose = false), H, [site(sigmaz(), k) for k in 0:(NS - 1)]
end

function build(case)
    kind, a, b = split(case, ":")
    kind == "bosonic" && return bosonic(parse(Float64, a), parse(Int, b))
    nk, n = parse(Int, a), parse(Int, b)
    kind == "anderson" && return anderson(nk, n)
    kind == "number" && return ddot(nk, n)
    kind == "parity" && return ddot(nk, n; pair = 0.15, bx = 0.1)
    error("unknown case $case")
end

function generator(M)
    d = M.data
    for _ in 1:4
        d isa SparseMatrixCSC && return d
        if hasproperty(d, :A); d = d.A elseif hasproperty(d, :data); d = d.data else break end
    end
    error("no assembled generator")
end

function solve(M, H, method; info = nothing)
    kind, pc, inv = split(method, ":")
    if kind == "direct"
        return steadystate_eliminated(M; method = :direct, block_inverse = Symbol(inv), H = H, info = info)
    end
    return steadystate_eliminated(M; method = :gmres, block_inverse = Symbol(inv), H = H,
                                  precond = pc == "bj" ? :blockjacobi : pc == "twolevel" ? :twolevel : :none,
                                  restart = RESTART, itmax = ITMAX, rtol = RTOL, atol = ATOL, info = info)
end

cachefile(case) = joinpath(HERE, "cache", replace(case, ":" => "_") * ".jls")

# timed run (a function, so that the loop variables are not soft-scope globals)
function run_case(case, method, reps)
    # warm-up: compile this method's code path (two-level needs depth >= 2)
    let (Mw, Hw, _) = occursin("twolevel", method) ? ddot(1, 2) : ddot(1, 1)
        solve(Mw, Hw, method)
    end
    M, H, nops = deserialize(cachefile(case))
    GC.gc(); GC.gc()
    base = Sys.maxrss()
    L = generator(M)
    ts = Float64[]; info = Dict{Symbol, Any}(); y = nothing; alloc = 0
    for r in 1:reps
        GC.gc()
        stats = @timed (y = solve(M, H, method; info = info))
        push!(ts, stats.time); r == 1 && (alloc = stats.bytes)
    end
    peak = Sys.maxrss()
    yv = y.data
    d = isqrt(size(L, 1) ÷ M.N)
    rho = reshape(yv[1:d^2], d, d)
    rh = (rho + rho') / 2
    rec = Dict(
        "case" => case, "method" => method, "language" => "julia", "unknowns" => size(L, 1),
        "times_s" => ts, "median_s" => sort(ts)[(length(ts) + 1) ÷ 2],
        "iterations" => get(info, :iterations, 0), "solved" => get(info, :solved, true),
        "inverse_setup_s" => get(info, :deepest_inverse_setup_s, nothing),
        "precond_setup_s" => get(info, :precond_setup_s, nothing), "coarse_size" => get(info, :coarse_size, nothing),
        "coarse_factor_s" => get(info, :coarse_factor_s, nothing),
        "coarse_kind" => string(get(info, :coarse_kind, "")), "coarse_nnz" => get(info, :coarse_nnz, nothing),
        "peak_increase_MiB" => (peak - base) / 2^20, "allocated_MiB_first_run" => alloc / 2^20,
        "res_inf" => maximum(abs, L * yv),
        "trace_err" => abs(tr(rho) - 1),
        "rho0" => [[real(z), imag(z)] for z in vec(rho)],
        "rho0_eigs" => sort(real(eigvals(Hermitian(Matrix(rh))))),
        "occupations" => [real(tr(rho * n)) for n in nops],
        "exact_zeros" => count(iszero, yv), "length" => length(yv),
        "julia" => string(VERSION), "cpu" => Sys.cpu_info()[1].model, "threads_blas" => BLAS.get_num_threads())
    mkpath(joinpath(HERE, "results"))
    open(joinpath(HERE, "results", "julia.jsonl"), "a") do io; println(io, JSON.json(rec)) end
    @printf("julia  %-14s %-20s %8.3f s  it=%5d  solved=%s  res=%.1e  mem=%.0f MiB  zeros=%d\n", case, method,
            rec["median_s"], rec["iterations"], rec["solved"], rec["res_inf"], rec["peak_increase_MiB"], rec["exact_zeros"])
end

if ARGS[1] == "build"
    case = ARGS[2]; mkpath(joinpath(HERE, "cache"))
    t = @elapsed (M, H, nops) = build(case)
    serialize(cachefile(case), (M, Matrix(H.data), [Matrix(x.data) for x in nops]))
    @printf("built %s in %.1f s: %d unknowns\n", case, t, size(generator(M), 1))
elseif ARGS[1] == "run"
    run_case(ARGS[2], ARGS[3], length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3)
else
    error("usage: bench_julia.jl build CASE | run CASE METHOD [REPEATS]")
end
