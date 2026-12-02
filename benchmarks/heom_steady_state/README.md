# HEOM steady-state benchmark

Compares ways of computing the correlated stationary state of the HEOM hierarchy
(spinful Anderson impurity, U = 1 meV, ε = −U/2, one Lorentzian lead per spin,
Γ = 0.1 meV, W = 5 meV, T/Γ = 0.3, μ = 0.05 meV, Padé expansion with Nk poles).

| Script | What it does |
|---|---|
| `bench.py` | QuTiP direct solve vs exact deepest-tier elimination (direct) |
| `bench.jl` | HierarchicalEOM.jl default `steadystate` vs elimination on the Julia generator; first checks the Julia bath equals QuTiP's |
| `bench_iter.jl` | Same GMRES (Krylov.jl, rtol 1e-12, atol 1e-14) on the full hierarchy vs on the eliminated system (explicit and matrix-free), plus exact direct solves |
| `bench_final.jl` | Single-thread end-to-end medians: HierarchicalEOM.jl `steadystate` vs matrix-free elimination (HEOMTierElimination.jl) |
| `bench_repeats.py` | QuTiP direct solve vs elimination, three runs each, medians; records Python/NumPy/SciPy/QuTiP versions |
| `plot_benchmark.py` | Builds `results/speed_comparison.{svg,png,pdf}` from the results |
| `reference.json` | QuTiP bath exponents and reference ⟨n↑⟩ values |
| `revision_checks.py` | Checks added in the December 2026 revision (cloud VM, Python): full residuals, forward errors, fill-in, peak memory, timing ranges (`accuracy`, `memory`); GMRES with/without block-Jacobi preconditioning and a reimplementation of the Kaspar–Thoss solver (`iterative`); two-lead transport with a U = 0 Landauer check (`transport`); non-diagonal double quantum dot (`nondiag`); initial-state vs propagation cost of the quench (`quench`). Writes `results/revision_<name>.json` |
| `rerun_revision.py` | The cases of `revision_checks.py` that exceeded the VM memory in a single long process, run one per process (663k unknowns and depth-4 transport with preconditioned reduced GMRES) |
| `bench_revision.jl` | Julia: residuals, forward error, peak memory and timing range of the HierarchicalEOM.jl comparison, one process per solve; writes `results/revision_julia.jsonl` |
| `setup_julia_env.jl` | Creates the pinned Julia environment `julia_env/` (Project.toml + Manifest.toml) |
| `requirements-cloudvm.lock.txt` | Exact Python package versions of the cloud-VM runs |

`results/laptop_2026-11-26.json` holds the numbers from the runs on Hugo's laptop
(Windows 11, 31.7 GB RAM), transcribed from the console output. `results/laptop_final_2026-11-28.json` holds the single-thread end-to-end Julia medians, and `results/cloudvm_repeats_2026-11-28.json` the repeated QuTiP runs on a 2-core cloud VM (7 GB, one OpenBLAS thread). `results/local_repeats_2026-11-28.json` holds the same repeated QuTiP runs on the local machine (one OpenBLAS thread); Table 2 and Fig. 1(a) of the paper use these two files.

## Run (PowerShell)

```
julia --project=. -e 'using Pkg; Pkg.add(string.([:HierarchicalEOM, :JSON, :Krylov]))'
julia --project=. -t auto bench.jl --big
julia --project=. -t auto bench_iter.jl --big
julia --project=. -t auto bench_iter.jl 5,5
julia --project=. -t auto bench_iter.jl 7,5 --restart=100
pip install qutip
python bench.py
```
