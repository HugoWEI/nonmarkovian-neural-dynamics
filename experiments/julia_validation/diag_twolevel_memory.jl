# Where does the two-level setup spend memory and time?  Runs the setup stages of
# TwoLevelPreconditioner one by one and records Sys.maxrss (peak RSS of the process) after each,
# for one coarse LU kind per process.
#   julia --project=benchmarks/heom_steady_state/julia_env -t 1 experiments/julia_validation/diag_twolevel_memory.jl CASE sparse|dense
# Needs cache/CASE.jls (bench_julia.jl build CASE).  Appends to results/twolevel_memory.jsonl.
using HierarchicalEOM, HEOMTierElimination, SparseArrays, LinearAlgebra, Serialization, JSON, Printf
BLAS.set_num_threads(1)
const H = HEOMTierElimination
const HERE = @__DIR__
case, kind = ARGS[1], Symbol(ARGS[2])
M = first(deserialize(joinpath(HERE, "cache", replace(case, ":" => "_") * ".jls")))
GC.gc()
mib() = Sys.maxrss() / 2^20
stages = Pair{String, Any}[]
base = mib()
t = time()
mark(name) = (GC.gc(); push!(stages, name => Dict("peak_MiB" => mib() - base, "t_s" => time() - t)))
L = H._generator(M); blk = size(L, 1) ÷ M.N; d = isqrt(blk)
low, top = H._split_ados(M)
keep, last = H._expand(low, blk), H._expand(top, blk)
A = L[keep, keep]; B = L[keep, last]; C = L[last, keep]
E = H._constraint(d, length(keep)); mark("blocks A,B,C")
Dexp, _ = H._block_inverse_sector(L[last, last], blk); mark("D^-1 (sector)")
levels = [H._level(nv) for nv in M.hierarchy.idx2nvec][low]
topk = maximum(levels)
iz = H._expand(findall(<(topk), levels), blk); iu = H._expand(findall(==(topk), levels), blk)
AE = A + E
Td = H._block_diag_schur(AE, B, C, Dexp, iu, blk); mark("T_d (block diagonal)")
Tdinv, _ = H._block_inverse_sector(Td, blk); mark("T_d^-1")
W = Tdinv * AE[iu, iz]; mark("T_d^-1 S_uz")
M0 = AE[iz, iz] - AE[iz, iu] * W; mark("M_0")
F, k = H._factorize(M0, kind); mark("LU of M_0 ($k)")
rec = Dict("case" => case, "kind" => string(k), "coarse_n" => size(M0, 1), "coarse_nnz" => nnz(M0),
           "nnz_W" => nnz(W), "nnz_Tdinv" => nnz(Tdinv), "nnz_Dexp" => nnz(Dexp), "stages" => stages)
mkpath(joinpath(HERE, "results"))
open(joinpath(HERE, "results", "twolevel_memory.jsonl"), "a") do io; println(io, JSON.json(rec)) end
for (name, v) in stages
    @printf("%-14s %-6s %-22s peak +%6.0f MiB   t = %6.2f s\n", case, k, name, v["peak_MiB"], v["t_s"])
end
@printf("coarse n = %d, nnz(M0) = %.3g (%.1f %%), nnz(T_d^-1 S_uz) = %.3g\n", size(M0, 1), nnz(M0),
        100 * nnz(M0) / size(M0, 1)^2, nnz(W))
