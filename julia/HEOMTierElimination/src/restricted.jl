# ---------------------------------------------------------------------------
# Restricted, multilevel stationary solver for HierarchicalEOM.jl matrices
# (port of the Python solver nonmarkovian_neural_dynamics.compressed_heom)
#
#   1. physical sector: the coupling graph of the HEOM generator splits into
#      invariant components (conserved charges); the stationary state lives in the
#      components that contain the populations of the reduced density matrix, and is
#      zero elsewhere.  Found by a breadth-first search on the sparsity pattern, so it
#      covers any U(1) charge (and every other block structure) without charge algebra.
#   2. exact elimination of the deepest total tier, S = A - B D^{-1} C, the trace row
#      replacing the first population row;
#   3. right-preconditioned restarted GMRES with the two-level preconditioner: T_d the
#      ADO-block diagonal of S on tier N-1, and the coarse operator on tiers 0..N-2
#      solved by a recursive multilevel V-cycle that ends in a dense LU.
# Works for fermionic, bosonic and mixed hierarchies (M_Fermion, M_Boson,
# M_Boson_Fermion, including separate bosonic and fermionic tiers).
# ---------------------------------------------------------------------------

using LinearAlgebra: lu!, ldiv!, norm, dot, mul!, triu, UpperTriangular

"""
    physical_sector(L, nado, d) -> Vector{Int}

Sorted indices of the entries of the HEOM generator `L` (size nado d^2) in the invariant
components that contain a population of the reduced density matrix (ADO 1).
"""
function physical_sector(L::SparseMatrixCSC, nado::Int, d::Int)
    n = size(L, 1)
    n == nado * d^2 || error("generator size $(n) is not nado * d^2 = $(nado * d^2)")
    seen = _reach(L, d)
    # the HEOM couplings come in pairs (child <-> parent, H Hermitian), so the pattern is
    # usually symmetric and one direction suffices; check closure, else search both ways
    rows = rowvals(L)
    for j in 1:n
        seen[j] && continue
        for k in nzrange(L, j)
            if seen[rows[k]] && !iszero(nonzeros(L)[k])
                return findall(_reach(abs.(L) + abs.(sparse(transpose(L))), d))
            end
        end
    end
    return findall(seen)
end

# entries reachable from the populations of rho (ADO 1) along the columns of G
function _reach(G::SparseMatrixCSC, d::Int)
    n = size(G, 1); rows = rowvals(G); vals = nonzeros(G)
    seen = falses(n); queue = Int[]
    for a in 1:d                            # populations of rho: (a, a), column-major
        i = (a - 1) * d + a
        seen[i] || (seen[i] = true; push!(queue, i))
    end
    head = 1
    while head <= length(queue)
        j = queue[head]; head += 1
        for k in nzrange(G, j)
            r = rows[k]
            (seen[r] || iszero(vals[k])) && continue
            seen[r] = true; push!(queue, r)
        end
    end
    return seen
end

# --- helpers on block structure ------------------------------------------------------

# ADO index (1-based) of every restricted entry, and the block start/size per kept ADO
function _ado_blocks(keep::Vector{Int}, d2::Int)
    ado = (keep .- 1) .÷ d2 .+ 1
    starts = Int[]; sizes = Int[]; ados = Int[]
    i = 1
    while i <= length(ado)
        j = i
        while j < length(ado) && ado[j + 1] == ado[i]
            j += 1
        end
        push!(ados, ado[i]); push!(starts, i); push!(sizes, j - i + 1)
        i = j + 1
    end
    return ado, ados, starts, sizes
end

# block-diagonal inverse of M restricted to the given contiguous blocks (dense per block),
# reading every block in one pass over the columns of M
function _block_diag_inverse(M::SparseMatrixCSC{T}, starts, sizes) where {T}
    n = size(M, 1); rows = rowvals(M); vals = nonzeros(M)
    nnzt = sum(s -> s^2, sizes; init = 0)
    I = Vector{Int}(undef, nnzt); J = similar(I); V = Vector{T}(undef, nnzt)
    p = 0
    for (s0, m) in zip(starts, sizes)
        Bk = zeros(T, m, m)
        for jj in 1:m
            c = s0 + jj - 1
            for k in nzrange(M, c)
                r = rows[k] - s0 + 1
                1 <= r <= m && (Bk[r, jj] = vals[k])
            end
        end
        Bi = inv(Bk)
        for jj in 1:m, ii in 1:m
            p += 1; I[p] = s0 + ii - 1; J[p] = s0 + jj - 1; V[p] = Bi[ii, jj]
        end
    end
    return sparse(I, J, V, n, n)
end

# keep only the entries of M inside the diagonal blocks given by the group id of rows
function _block_diag_part(M::SparseMatrixCSC{T}, gid::Vector{Int}) where {T}
    I, J, V = findnz(M)
    m = gid[I] .== gid[J]
    return sparse(I[m], J[m], V[m], size(M)...)
end

# --- multilevel coarse solver ----------------------------------------------------------

# order-m Neumann approximation of S^{-1} r with the block-diagonal inverse T^{-1}:
# sum_{j<=m} (I - T^{-1} S)^j T^{-1} r, as m Richardson steps from T^{-1} r
function _neumann(Tdinv, Smul, r, m::Int)
    x = Tdinv * r
    for _ in 1:m
        x .+= Tdinv * (r - Smul(x))
    end
    return x
end

"""
    MultilevelCoarse(M, starts, sizes, tiers; dense_bytes = 4 MiB)

Approximate inverse of a tier-structured operator M: the top tier is approximated by its
ADO-block diagonal T_d, M' = M_zz - M_zu T_d^{-1} M_uz is passed one tier down, and the
recursion ends in a dense LU once the factor fits in `dense_bytes`.  One V-cycle, so the
preconditioner is linear.
"""
mutable struct MultilevelCoarse{T}
    nz::Int
    Tdinv::SparseMatrixCSC{T, Int}
    Mzu::SparseMatrixCSC{T, Int}
    Muz::SparseMatrixCSC{T, Int}
    child::Union{Nothing, MultilevelCoarse{T}}
    dense::Any
    levels::Int
    Muu::SparseMatrixCSC{T, Int}   # top-tier block, kept only for neumann > 0
    neumann::Int
end

function MultilevelCoarse(M::SparseMatrixCSC{T}, starts::Vector{Int}, sizes::Vector{Int},
                          tiers::Vector{Int}; dense_bytes::Int = 4 * 2^20,
                          neumann::Int = 0) where {T}
    n = size(M, 1)
    top = isempty(tiers) ? 0 : maximum(tiers)
    if n^2 * sizeof(T) <= dense_bytes || top == 0 || all(==(top), tiers)
        F = lu!(Matrix(M))
        return MultilevelCoarse{T}(n, spzeros(T, 0, 0), spzeros(T, 0, 0), spzeros(T, 0, 0),
                                   nothing, F, 1, spzeros(T, 0, 0), 0)
    end
    ublk = tiers .== top
    zblk = .!ublk
    # entries are ordered by tier, so the top tier is a trailing block
    nz = sum(sizes[zblk])
    @assert all(starts[ublk] .> nz)
    Mzz = M[1:nz, 1:nz]; Mzu = M[1:nz, (nz + 1):n]; Muz = M[(nz + 1):n, 1:nz]
    Muu = M[(nz + 1):n, (nz + 1):n]
    Tdinv = _block_diag_inverse(Muu, starts[ublk] .- nz, sizes[ublk])
    M2 = Mzz - Mzu * (Tdinv * Muz)
    child = MultilevelCoarse(M2, starts[zblk], sizes[zblk], tiers[zblk];
                             dense_bytes = dense_bytes, neumann = neumann)
    return MultilevelCoarse{T}(nz, Tdinv, Mzu, Muz, child, nothing, child.levels + 1,
                               neumann > 0 ? Muu : spzeros(T, 0, 0), neumann)
end

function coarse_solve(C::MultilevelCoarse, r::AbstractVector)
    if C.child === nothing
        return C.dense \ r
    end
    nz = C.nz
    rz = r[1:nz]; ru = r[(nz + 1):end]
    Smul = v -> C.Muu * v
    u1 = _neumann(C.Tdinv, Smul, ru, C.neumann)
    z = coarse_solve(C.child, rz - C.Mzu * u1)
    return vcat(z, u1 - _neumann(C.Tdinv, Smul, C.Muz * z, C.neumann))
end

# --- reduced system and two-level preconditioner ---------------------------------------

"""
    RestrictedReducedSystem(L, nado, d, levels)

Restriction of the HEOM generator `L` to the physical sector and exact elimination of the
deepest total tier.  `levels[k]` is the total hierarchy level of ADO k.
"""
struct RestrictedReducedSystem{T}
    A::SparseMatrixCSC{T, Int}
    B::SparseMatrixCSC{T, Int}
    C::SparseMatrixCSC{T, Int}
    Dinv::SparseMatrixCSC{T, Int}
    keep::Vector{Int}          # restricted entries of the full ADO vector (kept tiers first)
    nk::Int                    # number of entries below the deepest tier
    tr::Vector{Int}            # positions of the populations among the kept entries
    tiers::Vector{Int}         # tier of each kept ADO block (tiers 0..N-1)
    starts::Vector{Int}
    sizes::Vector{Int}
    d::Int
    nado::Int
end

function RestrictedReducedSystem(L::SparseMatrixCSC{T}, nado::Int, d::Int,
                                 levels::Vector{Int}) where {T}
    d2 = d^2
    sector = physical_sector(L, nado, d)
    top = maximum(levels)
    top == 0 && error("the hierarchy has no auxiliary tier")
    # order: by tier, then by ADO, then by entry (stable sort of the sector by tier)
    lev = levels[(sector .- 1) .÷ d2 .+ 1]
    if !issorted(lev)                       # HierarchicalEOM orders ADOs by tier already
        perm = sortperm(lev; alg = Base.Sort.DEFAULT_STABLE)
        sector = sector[perm]; lev = lev[perm]
    end
    nk = count(<(top), lev)
    A, B, C, D = _split_blocks(L, sector, nk)
    _, dados, dst, dsz = _ado_blocks(sector[(nk + 1):end], d2)
    Dinv = _block_diag_inverse(D, dst, dsz)
    _, kados, kst, ksz = _ado_blocks(sector[1:nk], d2)
    tiers = levels[kados]
    pops = [(a - 1) * d + a for a in 1:d]
    tr = [something(findfirst(==(p), view(sector, 1:min(nk, d2))), 0) for p in pops]
    any(iszero, tr) && error("a population of rho is missing from the sector")
    return RestrictedReducedSystem{T}(A, B, C, Dinv, sector, nk, Int.(tr), tiers, kst, ksz, d, nado)
end

# the four blocks of L[sector, sector] split at nk, in one pass over the sector's columns
function _split_blocks(L::SparseMatrixCSC{T}, sector::Vector{Int}, nk::Int) where {T}
    n = length(sector); nu = n - nk
    pos = zeros(Int, size(L, 1))
    @inbounds for (i, s) in enumerate(sector); pos[s] = i; end
    rows = rowvals(L); vals = nonzeros(L)
    cnt = zeros(Int, 4)
    @inbounds for (j, c) in enumerate(sector), k in nzrange(L, c)
        i = pos[rows[k]]; i == 0 && continue
        cnt[(i > nk) + 2 * (j > nk) + 1] += 1
    end
    I = [Vector{Int}(undef, m) for m in cnt]; J = [Vector{Int}(undef, m) for m in cnt]
    V = [Vector{T}(undef, m) for m in cnt]; p = zeros(Int, 4)
    @inbounds for (j, c) in enumerate(sector), k in nzrange(L, c)
        i = pos[rows[k]]; i == 0 && continue
        q = (i > nk) + 2 * (j > nk) + 1; p[q] += 1
        I[q][p[q]] = i > nk ? i - nk : i; J[q][p[q]] = j > nk ? j - nk : j; V[q][p[q]] = vals[k]
    end
    A = sparse(I[1], J[1], V[1], nk, nk); C = sparse(I[2], J[2], V[2], nu, nk)
    B = sparse(I[3], J[3], V[3], nk, nu); D = sparse(I[4], J[4], V[4], nu, nu)
    return A, B, C, D
end

function reduced_matvec(R::RestrictedReducedSystem, x::AbstractVector)
    y = R.A * x - R.B * (R.Dinv * (R.C * x))
    y[1] = sum(@view x[R.tr])
    return y
end

reconstruct(R::RestrictedReducedSystem, x) = vcat(x, -(R.Dinv * (R.C * x)))

function reduced_rhs(R::RestrictedReducedSystem{T}) where {T}
    b = zeros(T, R.nk); b[1] = one(T)
    return b
end

"""
    TwoLevelRestricted(R; dense_bytes = 4 MiB, chunk = 2000)

Two-level preconditioner of the reduced system: T_d (ADO-block diagonal of S on tier N-1)
and the multilevel coarse solver on tiers 0..N-2.
"""
struct TwoLevelRestricted{T}
    nz::Int
    Tdinv::SparseMatrixCSC{T, Int}
    Szu::SparseMatrixCSC{T, Int}
    Suz::SparseMatrixCSC{T, Int}
    coarse::MultilevelCoarse{T}
    levels::Int
    Suu::Any                   # top-tier Schur block S_uu as a function, for neumann > 0
    neumann::Int
end

function TwoLevelRestricted(R::RestrictedReducedSystem{T}; dense_bytes::Int = 4 * 2^20,
                            chunk::Int = 2000, neumann::Int = 0,
                            neumann_coarse::Int = 1) where {T}
    n = R.nk
    top = maximum(R.tiers)
    ublk = R.tiers .== top
    nz = sum(R.sizes[.!ublk])
    # Szz with the trace row
    Szz = R.A[1:nz, 1:nz]
    Szz[1, :] .= zero(T)
    for t in R.tr
        t <= nz || error("population outside the coarse block")
        Szz[1, t] = one(T)
    end
    dropzeros!(Szz)
    Szu = R.A[1:nz, (nz + 1):n]; Szu[1, :] .= zero(T); dropzeros!(Szu)
    Suz = R.A[(nz + 1):n, 1:nz]
    # T_d: ADO-block diagonal of A_uu - B_u D^{-1} C_u, in row chunks
    ust = R.starts[ublk] .- nz; usz = R.sizes[ublk]
    gid = zeros(Int, n - nz)
    for (g, (s0, m)) in enumerate(zip(ust, usz))
        gid[s0:(s0 + m - 1)] .= g
    end
    Td = _block_diag_part(R.A[(nz + 1):n, (nz + 1):n], gid)
    DC = R.Dinv * R.C[:, (nz + 1):n]
    Bu = R.B[(nz + 1):n, :]
    for r0 in 1:chunk:(n - nz)
        r1 = min(r0 + chunk - 1, n - nz)
        P = Bu[r0:r1, :] * DC
        I, J, V = findnz(P)
        I .+= r0 - 1
        m = gid[I] .== gid[J]
        Td -= sparse(I[m], J[m], V[m], n - nz, n - nz)
    end
    Tdinv = _block_diag_inverse(Td, ust, usz)
    S2 = Szz - Szu * (Tdinv * Suz)
    zb = .!ublk
    coarse = MultilevelCoarse(S2, R.starts[zb], R.sizes[zb], R.tiers[zb];
                              dense_bytes = dense_bytes, neumann = neumann_coarse)
    Suu = nothing
    if neumann > 0
        Auu = R.A[(nz + 1):n, (nz + 1):n]; Cu = R.C[:, (nz + 1):n]; Dinv = R.Dinv
        Suu = v -> Auu * v - Bu * (Dinv * (Cu * v))
    end
    return TwoLevelRestricted{T}(nz, Tdinv, Szu, Suz, coarse, coarse.levels + 1, Suu, neumann)
end

function precond_apply(P::TwoLevelRestricted, r::AbstractVector)
    nz = P.nz
    rz = r[1:nz]; ru = r[(nz + 1):end]
    u1 = _neumann(P.Tdinv, P.Suu, ru, P.neumann)
    z = coarse_solve(P.coarse, rz - P.Szu * u1)
    return vcat(z, u1 - _neumann(P.Tdinv, P.Suu, P.Suz * z, P.neumann))
end

# --- GMRES -------------------------------------------------------------------------------

"""
    gmres_right(Amul, b, Pmul; rtol, atol, restart = 60, maxiter = 50, x0 = nothing)

Right-preconditioned restarted GMRES (classical Gram-Schmidt with one reorthogonalisation,
Givens rotations); stops when ||b - A x|| <= max(rtol ||b||, atol), checked on the true
residual at each restart.  Returns (x, iterations, converged).
"""
function gmres_right(Amul, b::AbstractVector{T}, Pmul; rtol = 1e-12, atol = 1e-14,
                     restart::Int = 60, maxiter::Int = 50, x0 = nothing) where {T}
    n = length(b)
    tol = max(rtol * norm(b), atol)
    x = x0 === nothing ? zeros(T, n) : Vector{T}(x0)
    r = x0 === nothing ? copy(b) : b - Amul(x)
    beta = norm(r)
    its = 0
    beta <= tol && return x, 0, true
    m = restart
    V = Matrix{T}(undef, n, m + 1)
    Hm = zeros(T, m + 1, m)
    cs = zeros(T, m); sn = zeros(T, m)
    for _ in 1:maxiter
        V[:, 1] .= r ./ beta
        g = zeros(T, m + 1); g[1] = beta
        k = 0
        for j in 1:m
            w = Amul(Pmul(V[:, j]))
            its += 1
            Vj = @view V[:, 1:j]
            h = Vj' * w; w .-= Vj * h
            h2 = Vj' * w; w .-= Vj * h2; h .+= h2
            hn = norm(w)
            col = zeros(T, m + 1); col[1:j] .= h; col[j + 1] = hn
            for i in 1:(j - 1)
                t = cs[i] * col[i] + sn[i] * col[i + 1]
                col[i + 1] = -conj(sn[i]) * col[i] + cs[i] * col[i + 1]; col[i] = t
            end
            a_, b_ = col[j], col[j + 1]
            den = hypot(abs(a_), abs(b_))
            if den == 0
                cs[j], sn[j] = one(T), zero(T)
            else
                cs[j] = abs(a_) / den
                sn[j] = abs(a_) > 0 ? (a_ / abs(a_)) * conj(b_) / den : one(T)
            end
            col[j] = cs[j] * a_ + sn[j] * b_; col[j + 1] = zero(T)
            g[j + 1] = -conj(sn[j]) * g[j]; g[j] = cs[j] * g[j]
            Hm[:, j] .= col
            hn > 0 && j < m + 1 && (V[:, j + 1] .= w ./ hn)
            k = j
            (abs(g[j + 1]) <= tol || hn == 0) && break
        end
        y = UpperTriangular(Hm[1:k, 1:k]) \ g[1:k]
        x .+= Pmul(V[:, 1:k] * y)
        r = b - Amul(x); beta = norm(r)
        beta <= tol && return x, its, true
    end
    return x, its, false
end

# --- driver --------------------------------------------------------------------------------

_levels(M) = [_level(nv) for nv in M.hierarchy.idx2nvec]

function _system_dim(M, L)
    nado = length(M.hierarchy.idx2nvec)
    d2 = size(L, 1) ÷ nado
    d = isqrt(d2)
    d^2 == d2 || error("cannot infer the system dimension")
    return nado, d
end

"""
    steadystate_restricted(M; rtol = 1e-12, atol = 1e-14, restart = 60, maxiter = 50,
                           dense_bytes = 4 MiB, neumann = 0, neumann_coarse = 1) -> (rho, info)

Stationary state of a HierarchicalEOM.jl HEOM matrix `M` (M_Fermion, M_Boson or
M_Boson_Fermion) by restriction to the physical sector, exact elimination of the deepest
tier and two-level/multilevel-preconditioned GMRES.  `rho` is the d x d reduced density
matrix; `info` holds the full ADO vector (`x`, zero outside the sector), the iteration count,
convergence flag, number of unknowns and preconditioner levels.  `neumann` and
`neumann_coarse` set the Neumann order m of the block-diagonal smoothing on the top level
and on the coarse levels (0: T_d^{-1} alone).  One coarse step is the default: it never
cost time on the benchmarks and saves 20-35 % of the iterations in deep hierarchies.
"""
function steadystate_restricted(M; rtol = 1e-12, atol = 1e-14, restart::Int = 60,
                                maxiter::Int = 50, dense_bytes::Int = 4 * 2^20,
                                neumann::Int = 0, neumann_coarse::Int = 1)
    L = _generator(M)
    nado, d = _system_dim(M, L)
    R = RestrictedReducedSystem(L, nado, d, _levels(M))
    P = TwoLevelRestricted(R; dense_bytes = dense_bytes, neumann = neumann,
                           neumann_coarse = neumann_coarse)
    b = reduced_rhs(R)
    y, its, ok = gmres_right(v -> reduced_matvec(R, v), b, v -> precond_apply(P, v);
                             rtol = rtol, atol = atol, restart = restart, maxiter = maxiter)
    xr = reconstruct(R, y)
    x = zeros(eltype(xr), size(L, 1)); x[R.keep] .= xr
    rho = reshape(x[1:(d^2)], d, d)
    return rho, (x = x, iterations = its, converged = ok, unknowns = length(R.keep),
                 reduced = R.nk, full = size(L, 1), levels = P.levels)
end

"""
    RestrictedSweep(; rtol, atol, restart, maxiter, dense_bytes, min_extra = 2)

Sequence of stationary problems with the same hierarchy structure (bias, chemical
potential, temperature, coupling sweeps): the preconditioner of an earlier point is reused
while GMRES converges within a budget of iterations (the fresh iteration count plus the
rebuild cost expressed in iterations), and each solve starts from the previous solution.
`solve!(sw, M)` returns (rho, info).
"""
mutable struct RestrictedSweep
    rtol::Float64; atol::Float64; restart::Int; maxiter::Int; dense_bytes::Int; min_extra::Int
    R::Any; P::Any; keep::Vector{Int}; y::Any; its_ref::Int; t_setup::Float64; t_iter::Float64
    n_preconditioner::Int
end

RestrictedSweep(; rtol = 1e-12, atol = 1e-14, restart = 60, maxiter = 50,
                dense_bytes = 4 * 2^20, min_extra = 2) =
    RestrictedSweep(rtol, atol, restart, maxiter, dense_bytes, min_extra, nothing, nothing,
                    Int[], nothing, 0, 0.0, 0.0, 0)

function solve!(sw::RestrictedSweep, M)
    L = _generator(M)
    nado, d = _system_dim(M, L)
    R = RestrictedReducedSystem(L, nado, d, _levels(M))
    b = reduced_rhs(R)
    Amul = v -> reduced_matvec(R, v)
    x0 = (sw.y !== nothing && R.keep == sw.keep) ? sw.y : nothing
    reused = false
    y = nothing; its = 0; ok = false
    if sw.P !== nothing && R.keep == sw.keep
        budget = sw.its_ref + max(sw.min_extra, ceil(Int, sw.t_setup / max(sw.t_iter, 1e-9)))
        P = sw.P
        y, its, ok = gmres_right(Amul, b, v -> precond_apply(P, v); rtol = sw.rtol, atol = sw.atol,
                                 restart = min(budget, sw.restart), maxiter = 1, x0 = x0)
        if !ok && budget > sw.restart
            y, its2, ok = gmres_right(Amul, b, v -> precond_apply(P, v); rtol = sw.rtol, atol = sw.atol,
                                      restart = sw.restart, maxiter = cld(budget - its, sw.restart), x0 = y)
            its += its2
        end
        reused = ok
        x0 = y
    end
    if !reused
        t = time(); P = TwoLevelRestricted(R; dense_bytes = sw.dense_bytes); sw.t_setup = time() - t
        sw.n_preconditioner += 1
        t = time()
        y, its2, ok = gmres_right(Amul, b, v -> precond_apply(P, v); rtol = sw.rtol, atol = sw.atol,
                                  restart = sw.restart, maxiter = sw.maxiter, x0 = x0)
        sw.t_iter = (time() - t) / max(its2, 1); sw.its_ref = its2; its += its2
        sw.P = P
    end
    sw.R = R; sw.keep = R.keep; sw.y = y
    xr = reconstruct(R, y)
    x = zeros(eltype(xr), size(L, 1)); x[R.keep] .= xr
    return reshape(x[1:(d^2)], d, d), (x = x, iterations = its, converged = ok, reused = reused)
end
