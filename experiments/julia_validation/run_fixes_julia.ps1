# Re-measurements after the library fixes (dense LU rule, block-wise T_d), plus the bosonic chain.
# From the repository root:  powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_fixes_julia.ps1
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$e = Join-Path $here "..\..\benchmarks\heom_steady_state\julia_env"
$jl = Join-Path $here "bench_julia.jl"
julia --project=$e -t 1 $jl build bosonic:0.5:5
julia --project=$e -t 1 $jl run parity:1:2 direct:none:sector 3          # dense LU rule
julia --project=$e -t 1 $jl run parity:1:3 gmres:none:sector 3           # quiet re-measurement
foreach ($c in "number:1:2","parity:1:2","parity:1:3","anderson:5:4","anderson:7:4","bosonic:0.5:5") {
  julia --project=$e -t 1 $jl run $c gmres:twolevel:sector 3                # block-wise T_d
}
julia --project=$e -t 1 $jl run bosonic:0.5:5 gmres:none:sector 1
julia --project=$e -t 1 $jl run bosonic:0.5:5 gmres:bj:sector 1
