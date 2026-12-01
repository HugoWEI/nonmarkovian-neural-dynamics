# Creates the pinned Julia environment of the revision benchmarks (Project.toml + Manifest.toml).
# Run from benchmarks/heom_steady_state:  julia --project=julia_env setup_julia_env.jl
using Pkg
Pkg.add([PackageSpec(name = "HierarchicalEOM", version = "2.17.0"),
         PackageSpec(name = "Krylov", version = "0.10.12"),
         PackageSpec(name = "JSON")])
Pkg.develop(path = joinpath(@__DIR__, "..", "..", "julia", "HEOMTierElimination"))
Pkg.instantiate()
Pkg.status()
