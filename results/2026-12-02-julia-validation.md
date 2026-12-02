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
| reduced direct solve | ported (`method = :direct`; dense LAPACK or UMFPACK by density, `lu_kind`; Python uses SuperLU) |
| two-level preconditioner, order (0,0) (`two_level.py`) | **ported** after this validation (`precond = :twolevel`, `TwoLevelPreconditioner`; §5) |
| two-level orders ≥ 1, residual correction | not ported (not recommended: consolidated report) |

Trace convention: Julia adds the trace functional to row 0 (E = e₀τᵀ). The Python side of this
validation uses `ReducedSystem(trace_mode="add")`, the same convention (shown in
`results/2026-12-02-recursive-elimination-consolidated.md` §2 to leave spectra and iteration
counts unchanged).

## 2. `Pkg.test()`

Julia 1.13.4, pinned environment `benchmarks/heom_steady_state/julia_env` (HierarchicalEOM
2.17.0, Krylov 0.10.12; Project.toml and Manifest.toml unchanged). **31/31 tests pass** before
the changes below and **43/43** after them (12 new tests;
`experiments/julia_validation/results/pkgtest_*.log`). The code written in the cloud without
Julia needed no correctness fix.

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
4. Two-level preconditioner (0,0) ported (§5).
5. `_factorize`: dense LAPACK LU when a matrix has ≥ 10 % nonzeros and ≤ 15 000 rows, UMFPACK
   otherwise; used by the two-level coarse operator (`coarse = :auto`) and the direct solve
   (`lu_kind = :auto`). Direct solve, parity n = 2 (reduced matrix 21 % dense): 49.4 → 3.8 s,
   1.43 → 0.95 GB, identical solution and exact zeros (SuperLU took 3–4 s with any ordering, so
   the cause was density, not ordering).
6. Two-level setup computes only the diagonal blocks of T = A_uu − B_u D⁻¹ C_u (one reused
   workspace; the full intra-tier product is never formed): parity n = 3 memory 5.3 → 1.7 GB.
   A first block-wise version used one sparse product per block and slowed the Anderson setup
   (0.76 → 10.4 s at N_k = 7); replaced, now 0.81 s. Checked against the full product to
   9×10⁻¹⁶ (Python port of the loop) and by a test.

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
| | direct (dense LU after fix 5; was 49.4 s) | **3.8 / 2.1** | – | 1.7e-16 / 8.2e-16 |
| parity-only N_k=1 n=3 (178k) | GMRES, sector / spectral | 39.2 / 18.9, 6.1 / 15.2 | 942 / 942 | 2.4e-13 / 2.4e-13 |
| | BJ, sector / spectral | **both fail** (5000 its) | 5000 / 5000 | 2.3e-6 / 2.0e-6 |
| Anderson N_k=5 n=4 (207k) | GMRES / BJ / direct | 0.98 / 1.62, 0.29 / 0.43, 2.3 / 8.1 | 189 / 189, 38 / 38 | 1.5e-13 / 1.5e-13 |
| Anderson N_k=7 n=4 (663k) | GMRES / BJ / direct | 3.9 / 15.9, 1.06 / 2.65, 24 / 86 | 199 / 199, 39 / 39 | 2.4e-13 / 2.4e-13 |
| **two-level (0,0)** | number-cons. n=2 | 0.066 / 0.056 | 10 / 10 | 2.2e-14 / 2.2e-14 |
| | parity-only n=2 | 0.43 / 0.39 | 10 / 10 | 9.4e-15 / 9.4e-15 |
| | **parity-only n=3** (BJ fails) | **6.2 / 4.6** | **8 / 8** | 4.1e-14 / 4.1e-14 |
| | Anderson N_k=5 / N_k=7 | 0.29 / 0.29, 0.81 / 0.94 | 6 / 6 | 3.3e-14, 7.6e-14 (both) |
| bosonic chain λ=0.5 n=5 (32k) | **two-level (0,0)** | **8.2 / 21.1** | **15 / 15** | 2.4e-14 / 2.3e-14 |
| | GMRES, no preconditioner | 24.6 / 31.8 | 4294 / 4298 | 1.6e-13 / 1.6e-13 |
| | BJ | **both fail** (5000 its) | 5000 / 5000 | 0.19 / 0.19 |

**Validation results.**
* **Convergence decisions:** identical in 28/28 pairs (with the bosonic chain), including both languages failing with
  block Jacobi on parity n = 3 at the same residual level (2×10⁻⁶): the tier-0 failure
  (consolidated report) is reproduced by an independent implementation.
* **Iteration counts:** identical in 25/28 pairs (all 6 two-level pairs); the others differ by
  < 1 % (BJ parity n = 2; unpreconditioned bosonic 4294/4298). The two exceptions (BJ on parity n = 2:
  455/451, 454/456) differ by < 1 % and come from the different GMRES implementations
  (Krylov.jl vs SciPy) where ρ(I − S P_BJ) > 1 makes the iteration sensitive to rounding.
* **Full-hierarchy residuals:** ≤ 5×10⁻¹³ on both sides for every converged GMRES run;
  ≤ 2.2×10⁻¹⁴ for the direct solves.
* **Physical observables:** for the 25 converged pairs, mode occupations ⟨n_k⟩ agree to
  ≤ 1.2×10⁻¹², the spectrum of ρ₀ to ≤ 1.6×10⁻¹², and ρ₀ entry by entry to ≤ 5.4×10⁻¹³
  (≤ 10⁻¹³ except block Jacobi on parity n = 2; two-level ≤ 9.8×10⁻¹⁴), i.e. at the solver
  tolerance.
* **Symmetry preservation:** the number of exact zeros in the reconstructed ADO vector is
  identical in Julia and Python and across all methods of a case (28/28 pairs): sector and
  spectral (with zero restoration) inverses preserve the symmetry sectors identically in both
  languages.
* **Runtime:** Julia is faster on the Anderson models (1.5–4×, all methods) and equal or
  faster with the spectral inverse (0.9–2.8× after the fix). Two gaps remain (§4).
* **Memory:** same order on both sides; Julia block Jacobi uses 1.4–2.7× more (explicit reduced
  matrix kept alongside the operator), Julia two-level 1.4–2.8× more (§4); spectral inverse
  lowest in both languages.

## 4. Performance gaps found, and their status

| gap (first measurement) | cause | status |
|---|---|---|
| spectral inverse 2–7× slower than Python | O(n²) structure check on a sparse matrix | **fixed** (fix 3): equal or faster |
| direct solve, parity n = 2: 49.4 s vs 2.1 s | reduced matrix 21 % dense; UMFPACK slow there | **fixed** (fix 5): 3.8 s |
| two-level coarse LU, parity n = 3: 19.4 s | coarse operator 26 % dense; same cause | **fixed** (fix 5): 3.2 s |
| two-level memory, parity n = 3: 5.3 GB vs 1.9 GB | full product B_u D⁻¹ C_u formed for its diagonal blocks | **fixed** (fix 6): 1.7 GB |
| sector GMRES, parity n = 3: 39 s vs 19 s | CPU contention (runs were concurrent) | **not a gap**: 16.3 s alone |
| **two-level memory, bosonic chain: 5.4 GB vs 1.6 GB** | UMFPACK workspace on a coarse operator that is 5 % dense but fills to 43 % | **known limitation** (below); time 2.6× better than Python (8.2 vs 21.1 s) |

**Bosonic memory, diagnosed** (`diag_twolevel_memory.jl`, `results/twolevel_memory.jsonl`; peak
RSS after each setup stage, laptop). Everything before the coarse LU (D⁻¹, T_d, T_d⁻¹, M₀) peaks
at 410 MiB. The UMFPACK factorisation of M₀ (n = 8960, 5.0 % nonzeros, LU fill 43 %) raises the
peak to 4.05 GB; a dense LAPACK LU to 2.86 GB but takes 2.2× longer (35.8 vs 16.6 s in this
diagnostic, which includes first-call compilation). SciPy's SuperLU needs 1.6 GB in total but is
slower. Closing the gap would need another sparse direct solver (new dependency), so the
default stays UMFPACK (fastest) and `lu_kind = :dense` is documented as the lower-memory option.
For parity n = 3 the setup peaks at 1.26 GB before the LU and 1.84 GB after: the earlier memory
problem there (fix 6) is solved. **None of this affects the manuscript**, whose Julia timings are
for the Anderson models.

## 5. Two-level preconditioner (0,0): port

Ported after the validation above, at order (0,0) only (the recommended default; higher
orders lose on time and memory, consolidated report). `steadystate_eliminated(M; precond =
:twolevel)` builds `TwoLevelPreconditioner`: split of the kept ADOs into tier n−1 and lower
tiers, sector-wise inverse of the block diagonal T_d of T = A_uu − B_u D⁻¹ C_u, coarse operator
M₀ = S_zz − S_zu T_d⁻¹ S_uz and its LU, block-LU application as Krylov.jl right preconditioner.
About 90 lines. `info` records the coarse size, nnz, build and factorisation times and kind.

Tests (9 new): the preconditioner equals the exact inverse of S with T replaced by T_d (dense
check, sparse and dense coarse LU); solution equals the direct solve; ≥ 5× fewer iterations
than unpreconditioned GMRES; spectral deepest-tier inverse with restarts keeps the exact
zeros; bosonic model; clear error at depth 1.

**Coarse factorisation.** The first laptop run used UMFPACK throughout: parity n = 3 took 23.9 s,
19.4 s of it in UMFPACK. Measured coarse operators (Python, same matrices):

| case | size of M₀ | density | SuperLU | dense LU |
|---|---|---|---|---|
| parity n = 2 / n = 3 | 256 / 4352 | 50 % / 26 % | – / 2.9 s | – / 3.0 s |
| number-cons. n = 2 | 256 | 7.5 % | – | – |
| Anderson N_k = 5 / 7 | 4816 / 8464 | 1.0 % / 0.8 % | 0.12 / 0.47 s | 4.2 / 21.6 s |

Hence `coarse = :auto`: dense LAPACK LU when nnz(M₀) ≥ 0.1 n² and n ≤ 15 000 (≤ 3.6 GB),
UMFPACK otherwise. Parity n = 3: 23.9 → 7.0 s (factorisation 19.4 → 3.2 s), then 6.2 s and
1.7 GB with fix 6; Anderson unchanged (sparse). The bosonic chain's M₀ (n = 8960) stays below
the threshold before factorisation (its LU fills to 40 %) and takes the sparse path: 8.2 s,
5.4 GB (§4).

Validation against Python (table in §3): identical iterations (10, 10, 8, 6, 6, 15), identical
full-hierarchy residuals, identical exact-zero counts, ρ₀ within 9.8×10⁻¹⁴, and convergence on
parity n = 3 where block Jacobi fails in both languages.

## 6. Reproduce

```powershell
cd benchmarks\heom_steady_state
julia --project=julia_env setup_julia_env.jl
julia --project=julia_env -e "using Pkg; Pkg.test(string(:HEOMTierElimination))"   # 40/40
cd ..\..
powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_julia.ps1      # includes two-level
powershell -ExecutionPolicy Bypass -File experiments\julia_validation\run_python.ps1   # can run in parallel
python experiments\julia_validation\compare.py
```
`results/julia.jsonl` keeps every run, including the spectral runs before the two fixes;
`compare.py` uses the latest run of each (case, method).
