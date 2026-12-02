# Julia side.  From the repository root:  powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_julia.ps1
# Uses the pinned environment benchmarks\heom_steady_state\julia_env (Julia 1.13.4).
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env_ = Join-Path $here "..\..\benchmarks\heom_steady_state\julia_env"
$jl = Join-Path $here "bench_julia.jl"
$cases = "number:1:2", "parity:1:2", "parity:1:3", "anderson:5:4", "anderson:7:4"
$ddot = "gmres:none:sector", "gmres:bj:sector", "gmres:none:spectral", "gmres:bj:spectral", "direct:none:sector"
$and = "gmres:none:sector", "gmres:bj:sector", "direct:none:sector"
foreach ($c in $cases) {
  julia --project=$env_ -t 1 $jl build $c
  $methods = if ($c -like "anderson*") { $and } else { $ddot }
  foreach ($m in $methods) {
    # parity n = 3 direct solve: memory-bound (fill-in), not informative; skipped on both sides
    if ($c -eq "parity:1:3" -and $m -like "direct*") { continue }
    # one repeat where a run is known to be long (block Jacobi fails at 5000 its; 663k direct)
    $reps = if (($c -eq "parity:1:3" -and $m -like "gmres:bj*") -or ($c -eq "anderson:7:4" -and $m -like "direct*")) { 1 } else { 3 }
    julia --project=$env_ -t 1 $jl run $c $m $reps
  }
}
# two-level preconditioner (0,0), added after the port (run_twolevel section)
foreach ($c in $cases) { julia --project=$env_ -t 1 $jl run $c gmres:twolevel:sector 3 }
