# Handoff: Julia side of the deepest-tier inverse experiments

For Claude Code running on Hugo's laptop (Windows, Julia installed). The Julia code was
written in the cloud session **without being able to run Julia** (downloads were blocked
there), so it is untested. Your job: make it pass, then run the benchmark.

Branch: `experimental/spectral-blocks`. Do **not** touch `paper/` (the manuscript is being
revised on another branch and the user wants the experimental results consolidated first).

## 1. What was added

`julia/HEOMTierElimination/src/HEOMTierElimination.jl`
- `_sectors(D, blk)`: union-find over the sparsity pattern of the deepest-tier blocks.
- `_block_inverse_sector(D, blk)`: invert each block sector by sector (exact zeros kept).
- `_block_inverse_dense(D, blk)`: previous behaviour (reference).
- `SpectralInverse(D, H; preserve_zeros = true)`: matrix-free `D_j^{-1} Y = U((U'YU) ./ (-i(E_a-E_b)-g_j))U'`
  with an optional structure check `D_j == L_S - g_j I` and restoration of the exact sector zeros.
- `steadystate_eliminated(M; block_inverse = :auto|:sector|:spectral|:dense, H = ..., precond = :none|:blockjacobi, info = Dict())`.
  Block-Jacobi is passed to Krylov.jl as the **right** preconditioner (`N = P`).

`julia/HEOMTierElimination/test/runtests.jl`: two new testsets (sector/spectral/dense agree on a
spinless double dot with and without pairing; spectral keeps exact zeros).

`benchmarks/heom_steady_state/bench_blocks.jl`: the benchmark.

## 2. Steps

```powershell
git fetch origin; git checkout experimental/spectral-blocks; git pull
cd benchmarks\heom_steady_state
julia --project=julia_env setup_julia_env.jl        # re-develops the package from this branch
julia --project=julia_env -e "using Pkg; Pkg.test(\"HEOMTierElimination\")"
```
Fix whatever fails, keeping the semantics. Likely trouble spots (unverified):
- `mul!(S.Y, xk, S.U)` where `xk` is a reshaped view: fine but maybe slow; copy into a buffer if needed.
- `maximum(abs, D - model; init = 0.0)` on a sparse matrix.
- QuantumToolbox operator algebra in the tests (`d1 * d2 + d2' * d1'`, `Matrix(H.data)`).
- Krylov.jl keyword for right preconditioning (`N`), and `ldiv` default.
- `Fermion_Lorentz_Pade(op, Γ, μ, W, T, N)` argument order (as used in bench_final.jl).

Then, plugged in, power mode **Best performance**:
```powershell
julia --project=julia_env -t 1 bench_blocks.jl
```
Commit `results/blocks_julia.jsonl` and any fixes, push to `experimental/spectral-blocks`.

## 3. What the Python results predict (cloud VM, see experiments/deepest_blocks/LOG.md)

- Sector and dense give identical iteration counts; sector setup is 15–60× faster.
- Spectral with zero restoration gives the same iteration counts as sector; without it,
  counts rise by 60% (unpreconditioned) to >100× (block-Jacobi).
- Parity-only model: sectors of 64, spectral application faster than sector.
If Julia disagrees with any of this, report it rather than "fixing" it.

## 4. Status (2 Dec 2026)

Done. `Pkg.test()` passes (31/31) on the laptop with Julia 1.13.4 and the pinned env; the
untested port needed no correctness fix. Two performance fixes in `SpectralInverse` and an
`itmax` keyword were added. The paired Julia/Python validation (which supersedes
`bench_blocks.jl`, whose settings did not match `blocks_parity_precond.py`: left vs right
preconditioning, trace row replaced vs added) is in `experiments/julia_validation/` and
`results/2026-12-02-julia-validation.md`. The two-level preconditioner (0,0) was ported afterwards
(`precond = :twolevel`, 40/40 tests, validated against Python: report §5).
