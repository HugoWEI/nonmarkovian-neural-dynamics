# Julia validation of HEOMTierElimination.jl (2 Dec 2026)

Branch `experimental/spectral-blocks`. The manuscript is not modified. No scientific extension
was added. Code and data: `experiments/julia_validation/`.

## 1. What is ported

| algorithm (Python reference) | Julia (`julia/HEOMTierElimination`) |
|---|---|
| exact deepest-tier reduction, matrix-free operator, reconstruction | ported (`steadystate_eliminated`, `ReducedOperator`) |
| sector-wise deepest-tier inverse with exact zeros (`SectorBlockInverse`) | ported (`_block_inverse_sector`, `_sectors`) |
| spectral deepest-tier inverse with zero restoration (`SpectralDeepestInverse`) | ported (`SpectralInverse`, `preserve_zeros = true`) |
| dense block inverse (reference) | ported (`_block_inverse_dense`) |
| block Jacobi on the reduced system, identity on tier 0, right preconditioning | ported (`precond = :blockjacobi`) |
| reduced direct solve | ported (`method = :direct`, UMFPACK; Python uses SuperLU) |
| **two-level preconditioner (m, c), residual correction (`two_level.py`)** | **not ported** (§5) |

Trace convention: Julia adds the trace functional to row 0 (E = e₀τᵀ). The Python side of this
validation uses `ReducedSystem(trace_mode="add")`, the same convention (shown in
`results/2026-12-02-recursive-elimination-consolidated.md` §2 to leave spectra and iteration
counts unchanged).

## 2. `Pkg.test()`

Julia 1.13.4, pinned environment `benchmarks/heom_steady_state/julia_env` (HierarchicalEOM
2.17.0, Krylov 0.10.12; Project.toml and Manifest.toml unchanged). **31/31 tests pass**, before
and after the changes below (`experiments/julia_validation/results/pkgtest_*.log`). The code
written in the cloud without Julia needed no correctness fix.

Changes made (no change of numerical results):
1. `steadystate_eliminated(...; itmax = 0)`: new keyword so both languages stop at the same
   iteration cap (0 keeps the previous defaults).
2. `SpectralInverse.mul!`: each ADO is copied into the d × d buffer before the products
   (BLAS path instead of the generic matmul on a reshaped view). Minor effect.
3. **`SpectralInverse` constructor: the structure check `maximum(abs, D - model)` iterated over
   all n² entries of the sparse matrix**, a constant setup cost of ~3 s at 35k unknowns and
   ~65 s at 178k, independent of the iteration count. It now checks the stored entries only,
   like the Python version. Spectral runs became 4–20× faster (number-cons. n = 2:
   3.43 → 0.26 s; parity n = 2: 3.95 → 0.57 s; parity n = 3: 105 → 6.1 s). Both trouble spots
   were flagged in `experiments/HANDOFF_julia.md`.

## 3. Paired Julia/Python benchmark (`bench_julia.jl`, `bench_python.py`, `compare.py`)

**Identical on both sides:** models (spinful serial double dot, number-conserving and
parity-only; Anderson impurity; same parameters, Jordan–Wigner basis and bath order), exact
single-tier reduction, trace functional added to row 0, right preconditioning, GMRES restart
100, rtol 10⁻¹², atol 10⁻¹⁴, at most 5000 iterations, one BLAS thread, fresh process per
(case, method), 3 repeats (median; 1 for the failing block-Jacobi runs at parity n = 3 and the
663k direct solve). The parity n = 3 direct solve was skipped on both sides (memory-bound
fill-in, known from the manuscript).

**Machine:** laptop, Intel i7-13650HX (20 logical cores), 32 GB, Windows 11; Python 3.14.3,
NumPy 2.5.3, SciPy 1.18.1, QuTiP 5.3.1. The two languages ran concurrently in separate
windows (one process each), so cross-language times carry contention noise (up to ~2×; e.g.
the Python Anderson N_k = 7 GMRES timings are 3–4× slower than the quiet-machine run of the
consolidated study). The fixed spectral runs were repeated alone.

**Memory:** peak RSS of the process minus its RSS after loading the model (Julia: `Sys.maxrss`
after deserialising the cached model; Python: peak working set after unpickling). A value of 0
means the solve stayed below the loading peak: the spectral inverse needs less memory than one
copy of the generator.

Full table: `experiments/julia_validation/results/TABLE.md` (and `comparison.json`).

| case (unknowns) | method | time J / P s | iterations J / P | ‖Ly‖∞ J / P |
|---|---|---|---|---|
| number-cons. N_k=1 n=2 (35k) | GMRES, sector / spectral | 0.21 / 0.35, 0.26 / 0.71 | 324 / 324 | 5.0e-13 / 4.8e-13 |
| | BJ, sector / spectral | 0.14 / 0.11, 0.16 / 0.15 | 51 / 51 | 4.9e-14 / 4.9e-14 |
| | direct | 0.11 / 0.09 | – | 7.1e-16 / 1.1e-16 |
| parity-only N_k=1 n=2 (35k) | GMRES, sector / spectral | 2.46 / 2.52, 0.57 / 1.59 | 689 / 689 | 2.8e-13 / 2.8e-13 |
| | BJ, sector / spectral | 2.26 / 2.42, 1.06 / 1.77 | 455 / 451, 454 / 456 | 2.5e-13 / 1.9e-13 |
| | direct | **49.4 / 2.1** | – | 1.6e-15 / 8.2e-16 |
| parity-only N_k=1 n=3 (178k) | GMRES, sector / spectral | 39.2 / 18.9, 6.1 / 15.2 | 942 / 942 | 2.4e-13 / 2.4e-13 |
| | BJ, sector / spectral | **both fail** (5000 its) | 5000 / 5000 | 2.3e-6 / 2.0e-6 |
| Anderson N_k=5 n=4 (207k) | GMRES / BJ / direct | 0.98 / 1.62, 0.29 / 0.43, 2.3 / 8.1 | 189 / 189, 38 / 38 | 1.5e-13 / 1.5e-13 |
| Anderson N_k=7 n=4 (663k) | GMRES / BJ / direct | 3.9 / 15.9, 1.06 / 2.65, 24 / 86 | 199 / 199, 39 / 39 | 2.4e-13 / 2.4e-13 |

**Validation results.**
* **Convergence decisions:** identical in 20/20 pairs, including both languages failing with
  block Jacobi on parity n = 3 at the same residual level (2×10⁻⁶): the tier-0 failure
  (consolidated report) is reproduced by an independent implementation.
* **Iteration counts:** identical in 18/20 pairs. The two exceptions (BJ on parity n = 2:
  455/451, 454/456) differ by < 1 % and come from the different GMRES implementations
  (Krylov.jl vs SciPy) where ρ(I − S P_BJ) > 1 makes the iteration sensitive to rounding.
* **Full-hierarchy residuals:** ≤ 5×10⁻¹³ on both sides for every converged GMRES run;
  ≤ 2.2×10⁻¹⁴ for the direct solves.
* **Physical observables:** for the 18 converged pairs, mode occupations ⟨n_k⟩ agree to
  ≤ 1.2×10⁻¹², the spectrum of ρ₀ to ≤ 1.6×10⁻¹², and ρ₀ entry by entry to ≤ 5.4×10⁻¹³
  (≤ 10⁻¹³ except block Jacobi on parity n = 2), i.e. at the solver tolerance.
* **Symmetry preservation:** the number of exact zeros in the reconstructed ADO vector is
  identical in Julia and Python and across all methods of a case (20/20 pairs): sector and
  spectral (with zero restoration) inverses preserve the symmetry sectors identically in both
  languages.
* **Runtime:** Julia is faster on the Anderson models (1.5–4×, all methods) and equal or
  faster with the spectral inverse (0.9–2.8× after the fix). Two gaps remain (§4).
* **Memory:** same order on both sides; Julia block Jacobi uses 1.4–2.7× more (explicit reduced
  matrix kept alongside the operator); spectral inverse lowest in both languages.

## 4. Remaining performance gaps (recorded, not fixed)

1. **Julia direct solve on the parity-only double dot: 49 s and 1.4 GB vs 2.1 s and 0.28 GB
   (SuperLU).** On the Anderson models Julia's direct solve is 3.5× *faster*. The gap is
   specific to d = 16 with large dense sector blocks: UMFPACK's ordering/fill on
   A − B D⁻¹ C + E. Not investigated further (it would mean changing the factorisation or
   ordering, outside a validation). The manuscript's Julia timings use Anderson models.
2. **Julia sector-inverse GMRES on parity n = 3 is 2× slower than Python (39 vs 19 s)** at
   identical iterations; on parity n = 2 the two are equal (2.46 vs 2.52 s). Probably
   contention (it ran concurrently with the Python parity n = 3 runs); not re-measured.

## 5. Two-level preconditioner: porting assessment (not ported)

Only order (0,0) is worth porting (consolidated report: higher orders lose on time and memory
in every case). Needed in Julia:
* split of the kept ADOs into tier n−1 and tiers < n−1 (from `_level`, ~10 lines);
* block-diagonal part T_d of T = A_uu − B_u D⁻¹ C_u (only its diagonal blocks are formed) and
  its sector inverse (reuse `_block_inverse_sector`; ~20 lines);
* coarse operator M₀ = S_zz − S_zu T_d⁻¹ S_uz and its sparse LU (`lu`, UMFPACK; ~10 lines);
* a preconditioner type with `mul!` applying the block-LU solve, passed to Krylov.jl as `N`
  (right preconditioning, ~30 lines); `precond = :twolevel` in `steadystate_eliminated`;
* tests: equality with the Python preconditioner on the number-conserving and parity models,
  convergence where block Jacobi fails (~30 lines); paired benchmark rows (scripts exist).

Estimate: ~100–130 lines, 2–3 hours including laptop test runs. Risk: gap 4.1 suggests UMFPACK
may factorise M₀ less efficiently than SuperLU on the double-dot and bosonic models, which is
exactly where the two-level preconditioner matters; it should be checked first on parity
n = 3 (M₀ factorisation alone) before the full port. **Decision needed before porting.**

## 6. Reproduce

```powershell
cd benchmarks\heom_steady_state
julia --project=julia_env setup_julia_env.jl
julia --project=julia_env -e "using Pkg; Pkg.test(string(:HEOMTierElimination))"
cd ..\..
powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_julia.ps1
powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_python.ps1   # can run in parallel
python experiments\julia_validation\compare.py
```
`results/julia.jsonl` keeps every run, including the spectral runs before the two fixes;
`compare.py` uses the latest run of each (case, method).
