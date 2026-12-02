# Python counterpart of run_fixes_julia.ps1 (bosonic chain only; the other cases are unchanged on
# the Python side).  From the repository root:
#   powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_fixes_python.ps1
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "bench_python.py"
python -u $py bosonic:0.5:5 --repeats 3 --methods "gmres:twolevel:sector"
python -u $py bosonic:0.5:5 --repeats 1 --methods "gmres:none:sector;gmres:bj:sector"
python (Join-Path $here "compare.py")
