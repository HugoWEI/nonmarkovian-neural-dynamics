"""
    HEOMTierElimination

Exact deepest-tier elimination for stationary states of HierarchicalEOM.jl models.

ADOs whose total hierarchy level is maximal couple only to the level below,
never to each other. At stationarity they can therefore be eliminated exactly
(a Schur complement), leaving a smaller system with the same solution.
"""
module HEOMTierElimination

using HierarchicalEOM
using LinearAlgebra
using SparseArrays
using Krylov

export steadystate_eliminated, SpectralInverse, TwoLevelPreconditioner,
       steadystate_restricted, RestrictedSweep, solve!, physical_sector

# ---------------------------------------------------------------------------
# Access to the HEOM Liouvillian and its hierarchy
# ---------------------------------------------------------------------------

function _generator(M)
    d = M.data
    for _ in 1:4
        d isa SparseMatrixCSC && return d
        d isa AbstractMatrix && return sparse(d)
        if hasproperty(d, :A)
            d = getproperty(d, :A)
        elseif hasproperty(d, :data)
            d = getproperty(d, :data)
        else
            break
        end
    end
    error("steadystate_eliminated needs an assembled sparse HEOMLS matrix " *
          "(lazy operators are not supported); got $(typeof(M.data)).")
end

_level(n) = hasproperty(n, :level) ? n.level : sum(n.data)
_level(n::Tuple) = sum(_level, n)          # mixed boson-fermion hierarchies

# indices of ADOs below the maximal total level and at the maximal level
function _split_ados(M)
    levels = [_level(n) for n in M.hierarchy.idx2nvec]
    top = maximum(levels)
    top == 0 && error("the hierarchy has no auxiliary tier to eliminate")
    return findall(<(top), levels), findall(==(top), levels)
end

_expand(ados, blk) = vec([(i - 1) * blk + j for j in 1:blk, i in ados])

# ---------------------------------------------------------------------------
# Inverses of the block-diagonal deepest-tier block D
# ---------------------------------------------------------------------------

# Dense inverse of every blk x blk block (reference implementation).
function _block_inverse_dense(D::SparseMatrixCSC, blk::Int)
    n = size(D, 1)
    I, J, V = Int[], Int[], ComplexF64[]
    for b in 0:(n ÷ blk - 1)
        r = (b * blk + 1):((b + 1) * blk)
        Binv = inv(Matrix(D[r, r]))
        for j in 1:blk, i in 1:blk
            iszero(Binv[i, j]) && continue
            push!(I, r[i]); push!(J, r[j]); push!(V, Binv[i, j])
        end
    end
    return sparse(I, J, V, n, n)
end

# Symmetry sectors: connected components of the union of the sparsity patterns of the
# blocks (all blocks share the off-diagonal pattern of L_S).  For a charge Q diagonal in
# the basis with [H, Q] = 0, these are the (q_ket, q_bra) sectors.
function _sectors(D::SparseMatrixCSC, blk::Int)
    parent = collect(1:blk)
    findroot(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    rows = rowvals(D)
    for col in 1:size(D, 2), k in nzrange(D, col)
        r = rows[k]
        (r - 1) ÷ blk == (col - 1) ÷ blk || error("D couples different ADOs")
        a, b = findroot((r - 1) % blk + 1), findroot((col - 1) % blk + 1)
        a != b && (parent[a] = b)
    end
    groups = Dict{Int, Vector{Int}}()
    for i in 1:blk
        push!(get!(groups, findroot(i), Int[]), i)
    end
    return collect(values(groups))
end

# Sector-wise inverse: each block inverted sector by sector; exact zeros outside sectors.
function _block_inverse_sector(D::SparseMatrixCSC, blk::Int)
    n = size(D, 1); nado = n ÷ blk
    secs = _sectors(D, blk)
    I, J, V = Int[], Int[], ComplexF64[]
    for b in 0:(nado - 1)
        r = (b * blk + 1):((b + 1) * blk)
        Db = D[r, r]
        for idx in secs
            Binv = inv(Matrix(Db[idx, idx]))
            for (jj, j) in enumerate(idx), (ii, i) in enumerate(idx)
                iszero(Binv[ii, jj]) && continue
                push!(I, r[i]); push!(J, r[j]); push!(V, Binv[ii, jj])
            end
        end
    end
    return sparse(I, J, V, n, n), secs
end

"""
    SpectralInverse

Matrix-free inverse of the deepest tier under the structure D_j = L_S - g_j I,
L_S X = -i[H, X]: with H = U E U', D_j^{-1} Y = U ((U' Y U) ./ (-i(E_a - E_b) - g_j)) U'.
O(d^3) per ADO, O(d^2) storage per ADO.  With `preserve_zeros = true` the exact zeros of
the symmetry sectors are restored (strongly recommended inside Krylov solvers: without it,
rounding-level leakage into other sectors is amplified by GMRES and inflates the iteration
count, by up to two orders of magnitude with block-Jacobi preconditioning).
"""
struct SpectralInverse
    d::Int
    nado::Int
    U::Matrix{ComplexF64}
    invlam::Array{ComplexF64, 3}        # d x d x nado
    sector_of::Vector{Int}              # empty if zeros are not preserved
    nsec::Int
    X::Matrix{ComplexF64}; Y::Matrix{ComplexF64}
end

function SpectralInverse(D::SparseMatrixCSC, H::AbstractMatrix; preserve_zeros::Bool = true,
                         check::Bool = true, tol::Real = 1e-10)
    Hm = Matrix{ComplexF64}(H)
    ishermitian(Hm) || (norm(Hm - Hm') < 1e-12 * max(1, maximum(abs, Hm)) || error("H must be Hermitian"))
    d = size(Hm, 1); blk = d * d; nado = size(D, 1) ÷ blk
    Id = Matrix{ComplexF64}(LinearAlgebra.I, d, d)
    Ls = -im * (kron(Id, Hm) - kron(transpose(Hm), Id))      # column stacking, as in the ADO vectors
    dg = reshape(diag(D), blk, nado)
    g = vec(-sum(dg .- diag(Ls), dims = 1) ./ blk)
    if check
        model = kron(sparse(LinearAlgebra.I, nado, nado), sparse(Ls)) - spdiagm(0 => repeat(g, inner = blk))
        err = maximum(abs, nonzeros(D - model); init = 0.0)    # stored entries only (a generic
                                                                 # maximum visits all n^2 entries)
        err <= tol * max(1, maximum(abs, nonzeros(D))) ||
            error("deepest-tier block is not L_S - g_j I (max deviation $err): use the sector inverse")
    end
    all(real.(g) .> 0) || error("Re g_j <= 0")
    E, U = eigen(Hermitian(Hm))
    invlam = Array{ComplexF64}(undef, d, d, nado)
    for k in 1:nado, b in 1:d, a in 1:d
        invlam[a, b, k] = 1 / (-im * (E[a] - E[b]) - g[k])
    end
    sector_of = Int[]; nsec = 0
    if preserve_zeros
        secs = _sectors(D, blk); nsec = length(secs)
        sector_of = zeros(Int, blk)
        for (s, idx) in enumerate(secs), i in idx
            sector_of[i] = s
        end
    end
    return SpectralInverse(d, nado, U, invlam, sector_of, nsec, zeros(ComplexF64, d, d), zeros(ComplexF64, d, d))
end

Base.size(S::SpectralInverse) = (S.nado * S.d^2, S.nado * S.d^2)
Base.size(S::SpectralInverse, i::Int) = S.nado * S.d^2
Base.eltype(::SpectralInverse) = ComplexF64
function LinearAlgebra.mul!(y::AbstractVector, S::SpectralInverse, x::AbstractVector)
    d, blk = S.d, S.d^2
    active = falses(max(S.nsec, 1))
    for k in 1:S.nado
        r = ((k - 1) * blk + 1):(k * blk)
        # copy the ADO into a dense buffer: mul! on a reshaped view of a vector falls back to
        # the generic (non-BLAS) matrix product, 2-7x slower for d = 16
        copyto!(S.X, view(x, r))
        mul!(S.Y, S.X, S.U); mul!(S.X, S.U', S.Y)              # U' X U
        S.X .*= view(S.invlam, :, :, k)
        mul!(S.Y, S.U, S.X); mul!(S.X, S.Y, S.U')              # U X~ U'
        copyto!(view(y, r), S.X)
        if S.nsec > 0
            fill!(active, false)
            @inbounds for i in 1:blk
                x[r[i]] != 0 && (active[S.sector_of[i]] = true)
            end
            @inbounds for i in 1:blk
                active[S.sector_of[i]] || (y[r[i]] = 0)
            end
        end
    end
    return y
end
Base.:*(S::SpectralInverse, x::AbstractVector) = mul!(similar(x, ComplexF64), S, x)

# Choose the inverse.  Returns (operator to apply, explicit sparse inverse or nothing).
function _deepest_inverse(D::SparseMatrixCSC, blk::Int, kind::Symbol, H)
    if isdiag(D)
        dg = diag(D)
        any(iszero, dg) && throw(SingularException(findfirst(iszero, dg)))
        M = spdiagm(0 => 1 ./ dg)
        return M, M
    end
    kind === :auto && (kind = :sector)
    if kind === :dense
        M = _block_inverse_dense(D, blk); return M, M
    elseif kind === :sector
        M, _ = _block_inverse_sector(D, blk); return M, M
    elseif kind === :spectral
        H === nothing && throw(ArgumentError("block_inverse = :spectral needs the system Hamiltonian, H = ..."))
        return SpectralInverse(D, H isa AbstractMatrix ? H : Matrix(H.data)), nothing
    else
        throw(ArgumentError("block_inverse must be :auto, :sector, :spectral or :dense"))
    end
end

# backwards-compatible name used by older scripts
_block_inverse(D::SparseMatrixCSC, blk::Int) = first(_deepest_inverse(D, blk, :sector, nothing))

# trace condition Tr(rho) = 1, added to the first row (as HierarchicalEOM does)
_constraint(d, n) = sparse(ones(Int, d), [(k - 1) * (d + 1) + 1 for k in 1:d],
                           ones(ComplexF64, d), n, n)

# reduced operator S x = A x - B (D^-1 (C x)) + E x, applied matrix-free
struct ReducedOperator{TD}
    A::SparseMatrixCSC{ComplexF64, Int}
    B::SparseMatrixCSC{ComplexF64, Int}
    C::SparseMatrixCSC{ComplexF64, Int}
    Dinv::TD
    E::SparseMatrixCSC{ComplexF64, Int}
    t1::Vector{ComplexF64}
    t2::Vector{ComplexF64}
end
Base.size(S::ReducedOperator) = size(S.A)
Base.size(S::ReducedOperator, i::Int) = size(S.A, i)
Base.eltype(::ReducedOperator) = ComplexF64
function LinearAlgebra.mul!(y::AbstractVector, S::ReducedOperator, x::AbstractVector)
    mul!(y, S.A, x)
    mul!(S.t1, S.C, x)
    mul!(S.t2, S.Dinv, S.t1)
    mul!(y, S.B, S.t2, -1, 1)
    mul!(y, S.E, x, 1, 1)
    return y
end

# ---------------------------------------------------------------------------
# Two-level preconditioner (approximate second elimination), order (0, 0)
# ---------------------------------------------------------------------------
#
# Port of src/nonmarkovian_neural_dynamics/two_level.py (Python), orders m = c = 0, the
# recommended default (results/2026-12-02-recursive-elimination-consolidated.md).
# Split the reduced unknowns into z (tiers < n-1) and u (tier n-1):
#     S = [S_zz S_zu; S_uz T],  T = A_uu - B_u D^-1 C_u,  T_d = block diagonal of T.
# S_zz, S_zu, S_uz are the corresponding blocks of A + E (B and C only touch tier n-1).
# Coarse operator M_0 = S_zz - S_zu T_d^-1 S_uz, factorised once (sparse LU).
# Application (block LU with T replaced by T_d):
#     u1 = T_d^-1 r_u ;  z = M_0^-1 (r_z - S_zu u1) ;  u = u1 - T_d^-1 S_uz z.
# Used as a RIGHT preconditioner, so GMRES minimises the residual of the exact system.
# Every factor is a sparse product, a sector-wise inverse with exact zeros, or the LU of M_0,
# so the symmetry sectors are preserved.

# LU of a sparse matrix: dense LAPACK when it has >= 10 % nonzeros and <= 15 000 rows
# (<= 3.6 GB), UMFPACK otherwise.  UMFPACK is very slow on such dense matrices: 49 s vs ~3 s
# dense for the reduced parity double dot (n = 4352, 21 % dense) and 19 s vs 3 s for a 26 %
# dense two-level coarse operator; the Anderson matrices are ~1 % dense, where UMFPACK wins.
function _factorize(M::SparseMatrixCSC, kind::Symbol = :auto)
    n = size(M, 1)
    kind === :auto && (kind = (nnz(M) >= 0.1 * n^2 && n <= 15_000) ? :dense : :sparse)
    kind in (:sparse, :dense) || throw(ArgumentError("LU kind must be :auto, :sparse or :dense"))
    return (kind === :dense ? lu(Matrix(M)) : lu(M)), kind
end

# block-diagonal part of a sparse matrix (blocks of size blk)
function _block_diag_part(M::SparseMatrixCSC, blk::Int)
    I, J, V = findnz(M)
    keep = (I .- 1) .÷ blk .== (J .- 1) .÷ blk
    return sparse(I[keep], J[keep], V[keep], size(M)...)
end

# Block diagonal of T = AE[iu,iu] - B[iu,:] D^-1 C[:,iu].  The full product B_u D^-1 C_u (all
# intra-tier couplings) is never formed: with X = D^-1 C_u, entry (i, j) of a diagonal block is
# sum_k B[iu_i, k] X[k, j], accumulated through one dense workspace of the deepest-tier length,
# reused for every column (a sparse product per block would allocate that workspace per block:
# 10 s instead of < 1 s for the 663k Anderson model).  Exact zeros are kept.
function _block_diag_schur(AE::SparseMatrixCSC, B::SparseMatrixCSC, C::SparseMatrixCSC,
                           Dexp::SparseMatrixCSC, iu::Vector{Int}, blk::Int)
    nu = length(iu)
    I, J, V = findnz(_block_diag_part(AE[iu, iu], blk))
    BuT = sparse(transpose(B[iu, :]))              # n_last x nu, column i = row iu_i of B
    X = Dexp * C[:, iu]                            # n_last x nu
    w = zeros(ComplexF64, size(X, 1))
    rb, vb, rx, vx = rowvals(BuT), nonzeros(BuT), rowvals(X), nonzeros(X)
    for b in 0:(nu ÷ blk - 1), jj in 1:blk
        j = b * blk + jj
        for k in nzrange(X, j); w[rx[k]] = vx[k]; end
        for ii in 1:blk
            i = b * blk + ii
            acc = zero(ComplexF64)
            for k in nzrange(BuT, i)
                acc += vb[k] * w[rb[k]]
            end
            # no explicit zeros: the sector detection on T_d reads the sparsity pattern
            iszero(acc) || (push!(I, i); push!(J, j); push!(V, -acc))
        end
        for k in nzrange(X, j); w[rx[k]] = 0; end
    end
    return sparse(I, J, V, nu, nu)                 # duplicates (diagonal of A_uu) are summed
end

struct TwoLevelPreconditioner{TF}
    iz::Vector{Int}
    iu::Vector{Int}
    Tdinv::SparseMatrixCSC{ComplexF64, Int}
    Szu::SparseMatrixCSC{ComplexF64, Int}
    Suz::SparseMatrixCSC{ComplexF64, Int}
    F::TF
    n::Int
end
Base.size(P::TwoLevelPreconditioner) = (P.n, P.n)
Base.size(P::TwoLevelPreconditioner, i::Int) = P.n
Base.eltype(::TwoLevelPreconditioner) = ComplexF64
function LinearAlgebra.mul!(y::AbstractVector, P::TwoLevelPreconditioner, r::AbstractVector)
    u1 = P.Tdinv * r[P.iu]
    z = P.F \ (r[P.iz] - P.Szu * u1)
    y[P.iz] = z
    y[P.iu] = u1 - P.Tdinv * (P.Suz * z)
    return y
end
Base.:*(P::TwoLevelPreconditioner, r::AbstractVector) = mul!(similar(r, ComplexF64), P, r)

"""
    TwoLevelPreconditioner(AE, B, C, Dexp, levels_kept, blk; coarse = :auto, info = nothing)

`AE = A + E` (kept block with the trace functional), `B`, `C` the couplings to the deepest
tier, `Dexp` the explicit deepest-tier inverse, `levels_kept` the hierarchy level of every kept
ADO (in the order of the reduced vector).  Requires at least two kept tiers.

`coarse` selects the factorisation of M_0: `:sparse` (UMFPACK), `:dense` (LAPACK), or `:auto`:
dense when M_0 has at least 10 % nonzeros and at most 15 000 rows (about 3.6 GB), sparse
otherwise.  Measured: the double-dot coarse operators are 26-50 % dense, where UMFPACK took
19 s against about 3 s for a dense LU (n = 4352); the Anderson ones are about 1 % dense, where
the sparse LU is 35-45 times faster than a dense one.
"""
function TwoLevelPreconditioner(AE::SparseMatrixCSC, B::SparseMatrixCSC, C::SparseMatrixCSC,
                                Dexp::SparseMatrixCSC, levels_kept::AbstractVector{<:Integer}, blk::Int;
                                coarse::Symbol = :auto, info = nothing)
    top = maximum(levels_kept)
    top >= 1 || error("the two-level preconditioner needs at least two kept tiers (depth >= 2)")
    iz = _expand(findall(<(top), levels_kept), blk)
    iu = _expand(findall(==(top), levels_kept), blk)
    t0 = time()
    Szz = AE[iz, iz]; Szu = AE[iz, iu]; Suz = AE[iu, iz]
    Td = _block_diag_schur(AE, B, C, Dexp, iu, blk)
    Tdinv, _ = _block_inverse_sector(Td, blk)
    M0 = Szz - Szu * (Tdinv * Suz)
    t1 = time()
    F, coarse = _factorize(M0, coarse)
    t2 = time()
    if info !== nothing
        info[:coarse_size] = size(M0, 1); info[:coarse_nnz] = nnz(M0)
        info[:coarse_build_s] = t1 - t0; info[:coarse_factor_s] = t2 - t1
        info[:coarse_kind] = coarse
    end
    return TwoLevelPreconditioner(iz, iu, Tdinv, sparse(Szu), sparse(Suz), F, size(AE, 1))
end

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# block-diagonal part of a matrix (blocks of size blk), inverted block by block;
# the first block (the physical density operator, singular local block) is the identity,
# as in the preconditioner of Kaspar and Thoss.
function _block_jacobi(Mat::SparseMatrixCSC, blk::Int)
    n = size(Mat, 1)
    I, J, V = Int[], Int[], ComplexF64[]
    for b in 0:(n ÷ blk - 1)
        r = (b * blk + 1):((b + 1) * blk)
        Binv = b == 0 ? Matrix{ComplexF64}(LinearAlgebra.I, blk, blk) : inv(Matrix(Mat[r, r]))
        for j in 1:blk, i in 1:blk
            iszero(Binv[i, j]) && continue
            push!(I, r[i]); push!(J, r[j]); push!(V, Binv[i, j])
        end
    end
    return sparse(I, J, V, n, n)
end

"""
    steadystate_eliminated(M; method = :gmres, block_inverse = :auto, H = nothing,
                           precond = :none, rtol = 1e-12, atol = 1e-14,
                           restart = 0, itmax = 0, lu_kind = :auto, verbose = false,
                           info = nothing) -> ADOs

Stationary state of the HEOM Liouvillian `M` (from `M_Boson`, `M_Fermion` or
`M_Boson_Fermion`), computed after exact elimination of the deepest tier.
Drop-in alternative to `steadystate(M)`; returns an `ADOs` object.

- `method = :gmres` (default): GMRES on the reduced operator, applied matrix-free.
  Same default tolerances as `HierarchicalEOM.steadystate`.
- `method = :direct`: LU of the reduced matrix; exact to machine precision, best for small
  and medium hierarchies. `lu_kind = :auto` (default) uses a dense LAPACK LU when the reduced
  matrix has >= 10 % nonzeros and <= 15 000 rows (e.g. double dots with d = 16), UMFPACK
  otherwise; `:sparse` / `:dense` force one. The same rule and keyword select the LU of the
  two-level coarse operator. Known limitation: a coarse operator that is sparse but fills in
  strongly (bosonic chains with d = 16: 5 % -> 43 %) makes UMFPACK peak at ~4 GB at n = 8960;
  `lu_kind = :dense` lowers that to ~2.9 GB at about twice the factorisation time.
- `block_inverse`: how the deepest-tier blocks are inverted.
  `:auto`/`:sector` (default): block by block within the symmetry sectors of the system
  Liouvillian (cheap setup, exact zeros, sparse application);
  `:spectral`: matrix-free through one eigendecomposition of `H` (pass `H`, a matrix or a
  QuantumObject; cheapest setup and memory, best without conserved quantities;
  exact sector zeros are restored automatically);
  `:dense`: dense inverse of every block (reference).
  A diagonal deepest-tier block is always inverted directly.
- `precond = :blockjacobi`: right block-Jacobi preconditioner built from the diagonal
  blocks of the reduced operator (helps strongly for fermionic impurity models; it can
  prevent convergence in other models, because it leaves the tier-0 block as the identity).
- `precond = :twolevel`: right two-level preconditioner of order (0, 0) (approximate
  elimination of the second-deepest tier, exact sparse LU of the coarse operator); robust where
  block Jacobi fails and the fastest option in the Python benchmarks. Needs depth >= 2.
- `restart`: GMRES memory; `0` means no restart. Use e.g. `100` for very large
  hierarchies to bound memory.
- `itmax`: maximum number of GMRES iterations; `0` keeps the previous defaults (50 000 with
  restarts, Krylov.jl's own default without).
- `info`: optionally a `Dict` that receives the GMRES iteration count and timings.
"""
function steadystate_eliminated(M::HierarchicalEOM.AbstractHEOMLSMatrix; method::Symbol = :gmres,
                                block_inverse::Symbol = :auto, H = nothing, precond::Symbol = :none,
                                rtol::Real = 1e-12, atol::Real = 1e-14,
                                restart::Int = 0, itmax::Int = 0, lu_kind::Symbol = :auto,
                                verbose::Bool = false,
                                info = nothing)
    typeof(M.parity) == typeof(EVEN) || error("The parity of M should be EVEN.")
    L = _generator(M)
    n = size(L, 1)
    blk = n ÷ M.N
    d = isqrt(blk)
    d * d == blk || error("unexpected ADO block size $blk")

    low, top = _split_ados(M)
    keep, last = _expand(low, blk), _expand(top, blk)
    A = L[keep, keep]; B = L[keep, last]; C = L[last, keep]; Dm = L[last, last]
    t_setup = @elapsed (Dinv, Dexp) = _deepest_inverse(Dm, blk, block_inverse, H)
    E = _constraint(d, length(keep))
    b = zeros(ComplexF64, length(keep)); b[1] = 1
    verbose && println("eliminated $(length(top)) of $(M.N) ADOs; " *
                       "solving $(length(keep)) instead of $n unknowns")

    if method === :direct
        Dexp === nothing && ((Dexp, _) = _block_inverse_sector(Dm, blk))
        F, kind = _factorize(A - B * Dexp * C + E, lu_kind)
        x = F \ b
        info === nothing || (info[:lu_kind] = kind)
    elseif method === :gmres
        S = ReducedOperator(A, B, C, Dinv, E, zeros(ComplexF64, length(last)),
                            zeros(ComplexF64, length(last)))
        kw = (rtol = rtol, atol = atol)
        if precond === :blockjacobi
            Dexp === nothing && ((Dexp, _) = _block_inverse_sector(Dm, blk))
            P = _block_jacobi(A + E - B * Dexp * C, blk)
            kw = (kw..., N = P)                   # right preconditioning
        elseif precond === :twolevel
            Dexp === nothing && ((Dexp, _) = _block_inverse_sector(Dm, blk))
            levels = [_level(nv) for nv in M.hierarchy.idx2nvec]
            t_pc = @elapsed P = TwoLevelPreconditioner(A + E, B, C, Dexp, levels[low], blk;
                                                       coarse = lu_kind, info = info)
            info === nothing || (info[:precond_setup_s] = t_pc)
            kw = (kw..., N = P)                   # right preconditioning
        elseif precond !== :none
            throw(ArgumentError("precond must be :none, :blockjacobi or :twolevel"))
        end
        x, st = restart > 0 ?
            gmres(S, b; kw..., memory = restart, restart = true, itmax = itmax > 0 ? itmax : 50_000) :
            gmres(S, b; kw..., itmax = itmax)
        st.solved || @warn "GMRES did not reach the requested tolerance" st
        verbose && println("GMRES iterations: $(st.niter)")
        info === nothing || (info[:iterations] = st.niter; info[:solved] = st.solved)
    else
        throw(ArgumentError("method must be :gmres or :direct"))
    end
    info === nothing || (info[:deepest_inverse_setup_s] = t_setup)

    y = zeros(ComplexF64, n)
    y[keep] = x
    y[last] = -(Dinv * (C * x))
    # keep the system's tensor structure (e.g. two spins = [2, 2], not [4])
    return hasproperty(M, :dimensions) ? ADOs(y, M.dimensions.to, M.N, M.parity) :
                                         ADOs(y, M.N, M.parity)
end

include("restricted.jl")

end # module
