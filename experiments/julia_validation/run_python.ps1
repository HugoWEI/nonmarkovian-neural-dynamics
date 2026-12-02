# Python side.  From the repository root:  powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_python.ps1
$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $here "bench_python.py"
python -u $py number:1:2 parity:1:2 anderson:5:4 --repeats 3
python -u $py parity:1:3 --repeats 3 --methods "gmres:none:sector;gmres:none:spectral"
python -u $py parity:1:3 --repeats 1 --methods "gmres:bj:sector;gmres:bj:spectral"
python -u $py anderson:7:4 --repeats 3 --methods "gmres:none:sector;gmres:bj:sector"
python -u $py anderson:7:4 --repeats 1 --methods "direct:none:sector"
python (Join-Path $here "compare.py")
# two-level preconditioner (0,0)
python -u $py number:1:2 parity:1:2 parity:1:3 anderson:5:4 anderson:7:4 --repeats 3 --methods "gmres:twolevel:sector"
python (Join-Path $here "compare.py")
