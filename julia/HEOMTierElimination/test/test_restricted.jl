using Test, LinearAlgebra, SparseArrays
using HierarchicalEOM
using HEOMTierElimination

# full ADO vector of HierarchicalEOM's direct stationary solution
_ref(M) = (a = steadystate(M; verbose = false); (Vector(a.data), getRho(a).data))

@testset "restricted multilevel solver" begin
    HBAR = 0.658211928
    d_up = tensor(destroy(2), qeye(2))
    d_dn = tensor(sigmaz(), destroy(2))
    n_up = d_up' * d_up; n_dn = d_dn' * d_dn
    H = (-0.5 / HBAR) * (n_up + n_dn) + (1.0 / HBAR) * n_up * n_dn
    lead(op, mu, N) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, mu / HBAR, 5.0 / HBAR, 0.03 / HBAR, N)

    @testset "fermionic Anderson: all ADOs, sector smaller than the hierarchy" begin
        for (N, tier) in ((2, 3), (2, 4))
            M = M_Fermion(H, tier, [lead(d_up, 0.05, N), lead(d_dn, -0.05, N)]; verbose = false)
            xref, rref = _ref(M)
            rho, info = steadystate_restricted(M)
            @test info.converged
            @test info.unknowns < info.full
            @test maximum(abs.(info.x .- xref)) < 1e-9
            @test rho ≈ rref atol = 1e-10
            @test real(tr(rho)) ≈ 1 atol = 1e-12
        end
    end

    @testset "multilevel coarse levels (small dense budget)" begin
        M = M_Fermion(H, 4, [lead(d_up, 0.05, 3), lead(d_dn, -0.05, 3)]; verbose = false)
        xref, _ = _ref(M)
        rho, info = steadystate_restricted(M; dense_bytes = 2^14)
        @test info.levels >= 3
        @test info.converged
        @test maximum(abs.(info.x .- xref)) < 1e-9
    end

    @testset "bosonic spin-boson (no conserved charge)" begin
        Hb = 0.5 * sigmaz() + 0.5 * sigmax()
        M = M_Boson(Hb, 4, Boson_DrudeLorentz_Pade(sigmaz(), 0.1, 0.5, 0.5, 2); verbose = false)
        xref, rref = _ref(M)
        rho, info = steadystate_restricted(M)
        @test info.converged
        @test maximum(abs.(info.x .- xref)) < 1e-9
    end

    @testset "mixed fermionic and bosonic, joint and separate tiers" begin
        ntot = n_up + n_dn
        bb = Boson_DrudeLorentz_Pade(ntot, 0.05 / HBAR, 0.5 / HBAR, 0.03 / HBAR, 1)
        fb = [lead(d_up, 0.05, 2), lead(d_dn, -0.05, 2)]
        for (tb, tf) in ((2, 2), (3, 2), (1, 3))
            M = M_Boson_Fermion(H, tb, tf, bb, fb; verbose = false)
            xref, rref = _ref(M)
            rho, info = steadystate_restricted(M)
            @test info.converged
            @test info.unknowns < info.full
            @test maximum(abs.(info.x .- xref)) < 1e-9
        end
    end

    @testset "sweep: reuse and warm start give the independent solutions" begin
        # a fixed reuse budget (min_extra), so that the test does not depend on timings
        sw = RestrictedSweep(min_extra = 100)
        for mu in range(-0.3, 0.3; length = 7)
            M = M_Fermion(H, 3, [lead(d_up, mu, 2), lead(d_dn, mu, 2)]; verbose = false)
            rho, info = solve!(sw, M)
            rho0, _ = steadystate_restricted(M)
            @test info.converged
            @test rho ≈ rho0 atol = 1e-10
        end
        @test sw.n_preconditioner == 1
    end
end

@testset "restricted solver: Neumann smoothing orders" begin
    HBAR = 0.658211928
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    n_up = d_up' * d_up; n_dn = d_dn' * d_dn
    H = (-0.5 / HBAR) * (n_up + n_dn) + (1.0 / HBAR) * n_up * n_dn
    lead(op) = Fermion_Lorentz_Pade(op, 0.1 / HBAR, 0.0, 10.0 / HBAR, 0.03 / HBAR, 3)
    M = M_Fermion(H, 4, [lead(d_up), lead(d_dn)]; verbose = false)
    rho0, i0 = steadystate_restricted(M; dense_bytes = 2^14, neumann_coarse = 0)
    for (m, mc) in ((1, 0), (2, 0), (1, 1), (2, 2))
        rho, info = steadystate_restricted(M; dense_bytes = 2^14, neumann = m, neumann_coarse = mc)
        @test info.converged
        @test info.iterations <= i0.iterations
        @test norm(rho - rho0) < 1e-10
    end
end
