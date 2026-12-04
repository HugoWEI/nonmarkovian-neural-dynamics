using Test, LinearAlgebra, SparseArrays
using HierarchicalEOM
using HEOMTierElimination

@testset "HEOMTierElimination" begin
    @testset "fermionic Anderson impurity (diagonal deepest block)" begin
        HBAR = 0.658211928
        d_up = tensor(destroy(2), qeye(2))
        d_dn = tensor(sigmaz(), destroy(2))
        n_up = d_up' * d_up
        H = (-0.5 / HBAR) * (n_up + d_dn' * d_dn) + (1.0 / HBAR) * n_up * (d_dn' * d_dn)
        bath(op) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, 0.05 / HBAR, 5.0 / HBAR, 0.03 / HBAR, 2)
        M = M_Fermion(H, 3, [bath(d_up), bath(d_dn)]; verbose = false)

        ref = steadystate(M; verbose = false)
        for method in (:direct, :gmres)
            ados = steadystate_eliminated(M; method = method)
            @test real(expect(n_up, getRho(ados))) ≈ real(expect(n_up, getRho(ref))) atol = 1e-9
            @test real(tr(getRho(ados))) ≈ 1 atol = 1e-12
        end
    end

    @testset "bosonic spin-boson (block-diagonal deepest block)" begin
        H = 0.5 * sigmaz() + 0.5 * sigmax()
        bath = Boson_DrudeLorentz_Pade(sigmaz(), 0.1, 0.5, 0.5, 2)
        M = M_Boson(H, 4, bath; verbose = false)
        ref = steadystate(M; verbose = false)
        for method in (:direct, :gmres)
            ados = steadystate_eliminated(M; method = method)
            @test getRho(ados).data ≈ getRho(ref).data atol = 1e-8
        end
    end

    @testset "restarted GMRES" begin
        H = 0.5 * sigmaz() + 0.5 * sigmax()
        bath = Boson_DrudeLorentz_Pade(sigmaz(), 0.1, 0.5, 0.5, 2)
        M = M_Boson(H, 4, bath; verbose = false)
        a1 = steadystate_eliminated(M; method = :direct)
        a2 = steadystate_eliminated(M; method = :gmres, restart = 20)
        @test getRho(a2).data ≈ getRho(a1).data atol = 1e-8
    end

    @testset "deepest-tier inverses: sector, spectral, dense agree (non-diagonal H)" begin
        # spinless serial double dot with hopping and interdot interaction; with and
        # without a pairing term (then only fermion parity is conserved)
        d1 = tensor(destroy(2), qeye(2)); d2 = tensor(sigmaz(), destroy(2))
        for pair in (0.0, 0.15)
            H = 0.1 * d1' * d1 - 0.1 * d2' * d2 + 0.2 * (d1' * d2 + d2' * d1) + 0.5 * (d1' * d1) * (d2' * d2) +
                pair * (d1 * d2 + d2' * d1')
            bL = Fermion_Lorentz_Pade(d1, 0.1, 0.05, 5.0, 0.03, 2)
            bR = Fermion_Lorentz_Pade(d2, 0.1, -0.05, 5.0, 0.03, 2)
            M = M_Fermion(H, 3, [bL, bR]; verbose = false)
            L = HEOMTierElimination._generator(M)
            blk = 16
            low, top = HEOMTierElimination._split_ados(M)
            last = HEOMTierElimination._expand(top, blk)
            D = L[last, last]
            Md = HEOMTierElimination._block_inverse_dense(D, blk)
            Ms, secs = HEOMTierElimination._block_inverse_sector(D, blk)
            @test length(secs) == (pair == 0 ? 9 : 4)
            @test maximum(abs, Ms - Md) < 1e-12
            Sp = SpectralInverse(D, Matrix(H.data))
            v = randn(ComplexF64, size(D, 1))
            @test norm(Sp * v - Md * v) / norm(Md * v) < 1e-12
            ref = steadystate_eliminated(M; method = :direct, block_inverse = :dense)
            for bi in (:sector, :spectral), pc in (:none, :blockjacobi)
                info = Dict{Symbol, Any}()
                a = steadystate_eliminated(M; block_inverse = bi, H = H, precond = pc, info = info)
                @test getRho(a).data ≈ getRho(ref).data atol = 1e-9
                @test info[:solved]
            end
        end
    end

    @testset "spectral inverse keeps exact sector zeros" begin
        d1 = tensor(destroy(2), qeye(2)); d2 = tensor(sigmaz(), destroy(2))
        H = 0.1 * d1' * d1 - 0.1 * d2' * d2 + 0.2 * (d1' * d2 + d2' * d1)
        M = M_Fermion(H, 2, [Fermion_Lorentz_Pade(d1, 0.1, 0.0, 5.0, 0.03, 2)]; verbose = false)
        L = HEOMTierElimination._generator(M)
        low, top = HEOMTierElimination._split_ados(M)
        last = HEOMTierElimination._expand(top, 16)
        D = L[last, last]
        Md = HEOMTierElimination._block_inverse_dense(D, 16)
        Sp = SpectralInverse(D, Matrix(H.data))
        v = zeros(ComplexF64, size(D, 1)); v[1] = 1; v[6] = 2 - 1im
        w = Sp * v; ex = Md * v
        @test norm(w - ex) < 1e-13
        @test all(w[iszero.(ex)] .== 0)
    end

    @testset "two-level preconditioner (0,0)" begin
        # (a) the preconditioner equals the explicit block-LU formula with T replaced by T_d
        d1 = tensor(destroy(2), qeye(2)); d2 = tensor(sigmaz(), destroy(2))
        H = 0.1 * d1' * d1 - 0.1 * d2' * d2 + 0.2 * (d1' * d2 + d2' * d1) + 0.5 * (d1' * d1) * (d2' * d2) +
            0.15 * (d1 * d2 + d2' * d1')
        bL = Fermion_Lorentz_Pade(d1, 0.1, 0.05, 5.0, 0.03, 2)
        bR = Fermion_Lorentz_Pade(d2, 0.1, -0.05, 5.0, 0.03, 2)
        M = M_Fermion(H, 3, [bL, bR]; verbose = false)
        L = HEOMTierElimination._generator(M); blk = 16
        low, top = HEOMTierElimination._split_ados(M)
        keep, last = HEOMTierElimination._expand(low, blk), HEOMTierElimination._expand(top, blk)
        A = L[keep, keep]; B = L[keep, last]; C = L[last, keep]
        E = HEOMTierElimination._constraint(4, length(keep))
        Dexp = HEOMTierElimination._block_inverse_dense(L[last, last], blk)
        levels = [HEOMTierElimination._level(nv) for nv in M.hierarchy.idx2nvec][low]
        P = TwoLevelPreconditioner(A + E, B, C, Dexp, levels, blk)
        S = Matrix(A + E - B * Dexp * C)
        iz, iu = P.iz, P.iu
        T = S[iu, iu]; Td = zeros(ComplexF64, size(T))
        for s0 in 0:blk:(size(T, 1) - 1)
            r = (s0 + 1):(s0 + blk); Td[r, r] = T[r, r]
        end
        Sapprox = copy(S); Sapprox[iu, iu] = Td          # P = exact inverse of S with T -> T_d
        v = randn(ComplexF64, size(S, 1))
        @test norm(P * v - Sapprox \ v) / norm(Sapprox \ v) < 1e-10
        # block diagonal of T computed block by block == block diagonal of the full product
        Tfull = HEOMTierElimination._block_diag_part((A + E)[P.iu, P.iu] - B[P.iu, :] * Dexp * C[:, P.iu], blk)
        Tblk = HEOMTierElimination._block_diag_schur(A + E, B, C, Dexp, P.iu, blk)
        @test maximum(abs, nonzeros(Tfull - Tblk); init = 0.0) < 1e-12 * maximum(abs, nonzeros(Tfull))
        for ck in (:sparse, :dense)                      # both coarse factorisations agree
            Pk = TwoLevelPreconditioner(A + E, B, C, Dexp, levels, blk; coarse = ck)
            @test norm(Pk * v - Sapprox \ v) / norm(Sapprox \ v) < 1e-10
        end
        # (b) solutions agree with the direct solve; far fewer iterations than unpreconditioned
        ref = steadystate_eliminated(M; method = :direct)
        i0 = Dict{Symbol, Any}(); i2 = Dict{Symbol, Any}()
        a0 = steadystate_eliminated(M; info = i0)
        a2 = steadystate_eliminated(M; precond = :twolevel, info = i2)
        @test getRho(a2).data ≈ getRho(ref).data atol = 1e-9
        @test i2[:solved] && i2[:iterations] < i0[:iterations] ÷ 5
        # (c) also with the spectral deepest-tier inverse and with restarts; exact zeros kept
        a3 = steadystate_eliminated(M; precond = :twolevel, block_inverse = :spectral, H = H, restart = 20)
        @test getRho(a3).data ≈ getRho(ref).data atol = 1e-9
        @test count(iszero, a3.data) == count(iszero, ref.data)
        # (d) bosonic spin-boson and fermionic Anderson
        Hb = 0.5 * sigmaz() + 0.5 * sigmax()
        Mb = M_Boson(Hb, 4, Boson_DrudeLorentz_Pade(sigmaz(), 0.1, 0.5, 0.5, 2); verbose = false)
        @test getRho(steadystate_eliminated(Mb; precond = :twolevel)).data ≈
              getRho(steadystate_eliminated(Mb; method = :direct)).data atol = 1e-9
        # dense and sparse direct solves agree (the parity double dot is >= 10 % dense: auto -> dense)
        idir = Dict{Symbol, Any}()
        ad = steadystate_eliminated(M; method = :direct, info = idir)
        as = steadystate_eliminated(M; method = :direct, lu_kind = :sparse)
        @test getRho(ad).data ≈ getRho(as).data atol = 1e-12
        @test count(iszero, ad.data) == count(iszero, as.data)
        # (e) depth 1 has a single kept tier: clear error
        M1 = M_Fermion(H, 1, [bL, bR]; verbose = false)
        @test_throws ErrorException steadystate_eliminated(M1; precond = :twolevel)
    end
end

include("test_restricted.jl")
