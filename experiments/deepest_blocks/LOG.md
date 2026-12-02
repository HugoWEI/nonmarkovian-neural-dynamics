# Experiment log: inverting the deepest tier, symmetry sectors, recursive elimination

Branch `experimental/spectral-blocks`, 1–2 December 2026, cloud VM (2 cores, 7 GB, one
BLAS thread) unless stated. The manuscript is **not** modified; these are working results
to be consolidated later. Failed and superseded attempts are kept and marked.

Code: `src/nonmarkovian_neural_dynamics/spectral_blocks.py` (`SectorBlockInverse`,
`SpectralDeepestInverse`), tests `tests/test_spectral_blocks.py` (6 pass). Julia port in
`julia/HEOMTierElimination` (untested here, see `experiments/HANDOFF_julia.md`).

Models: Anderson impurity of the paper (d = 4, H diagonal); serial double quantum dot of
the revision (spinless d = 4, spinful d = 16), optionally with a pairing term
(0.15 meV) and/or a transverse field (0.1 meV); a 4-spin Ising chain in a tilted field
with Drude–Lorentz baths (bosonic, d = 16).

---

## 0. Structure of the deepest-tier blocks (verified)

Every deepest-tier block equals `L_S − g_j I`, `L_S = −i[H_S, ·]`, `g_j` = sum of the
decay rates of ADO j, to ≤ 2e-15 in all QuTiP generators tested, fermionic and bosonic
(no terminator). File: `benchmarks/heom_steady_state/results/spectral_blocks.json` and
`bosonic_nosym_lam0.5.json` (`structure_LS_minus_gI: true`).

## 1. Symmetry sectors are fixed by conserved charges (point 1) — `sectors_analysis.py/json`

If a charge Q diagonal in the occupation basis satisfies [H_S, Q] = 0, the superoperators
X ↦ QX and X ↦ XQ commute with L_S, so L_S (hence every D_j and D_j^{-1}) is block diagonal
in their joint eigenspaces: `|a⟩⟨b|` lies in sector (q_a, q_b). With several charges the
label is the tuple. Sector sizes are products of the Fock-space multiplicities.

| model | conserved (diagonal) charges | sectors | sizes | = detected? |
|---|---|---|---|---|
| spinless double dot | N, P | 9 | 1, 2, 4 | identical |
| + pairing | P | 4 | 4 | identical |
| spinful double dot | N↑, N↓ (⇒ N, S_z, P) | 81 | 1–16 | identical |
| + singlet pairing | S_z, P | 25 | 1–36 | identical |
| + transverse field | N, P | 25 | 1–36 | identical |
| + pairing + field | P | 4 | 64 | identical |
| Anderson impurity | n↑, n↓ | 16 | 1 | identical (D diagonal) |
| bosonic Ising chain, tilted field | none | 1 | 256 | (bosonic_nosym) |

The predicted partition equals the detected one exactly (as a set partition) in every
case. Fermion parity always survives (superselection), so for fermions the coarsest
possible partition is the 4 parity sectors. Limitation: only charges diagonal in the
working basis are visible; symmetries that are not (total spin S², reflection of the
dots) would split the sectors further in an adapted basis and are not used.

## 2. Three inverses: dense, sector, spectral

`results/2026-12-02-deepest-block-inverse.md` (first comparison) and
`benchmarks/heom_steady_state/results/spectral_blocks.json`.

* The "dense" approach was assumed to cost O(d⁴) per application. **Wrong premise:** with
  conserved charges the inverse inherits the sector sparsity (2 % dense for d = 16,
  number-conserving); the dense code already applied a sparse inverse. Its real cost is the
  O(d⁶) dense inversion at setup.
* **Failed attempt (fixed):** the first explicit spectral inverse turned the exact zeros into
  ~1e-17 rounding, which made `B D^-1 C` dense and the direct solve 10× slower (235 s vs 24 s).
  Fixed by dropping entries below 1e-13 of the maximum.
* **First spectral `apply` was slow** (thousands of tiny batched products); rewritten as two
  large GEMMs; still 2–5× slower than the sparse sector inverse when sectors are small.

## 3. GMRES iteration-count discrepancy (point 2) — `gmres_discrepancy.py/json`, `gmres_leak_test.py/json`, `spectral_preserve_zeros_test.py/json`

Observation: SciPy GMRES(100), spinful double dot, N_k = 1, depth 2: dense 323, sector 322,
spectral 526 iterations; operators agree to 8e-16 on random vectors.

* **Failed attempt (kept):** `gmres_discrepancy_v1_buggy_givens.py` — my own GMRES used a
  real-only Givens rotation; with complex data it diverged for some operators (true residual
  up to 1e31). Do not use. Fixed version validated on random complex systems (error vs direct
  solve ≤ 1e-12, estimate = true residual).
* With the validated solver (zero initial guess, same b, restart, stopping on the true
  residual): restarted 322 / 323 / 526, **unrestarted 194 / 194 / 254** → not a restart effect.
* Multiplicative perturbations of the dense operator (`w(1+εξ)`, keep zeros): ε ≤ 1e-14
  → 322–323; 1e-12 → 316–328; 1e-10 → 357–389. The spectral operator differs by 8e-16, so
  **ordinary rounding does not explain the gap** (my earlier claim was wrong).
* Hypothesis: the spectral inverse does not reproduce the exact zeros outside the symmetry
  sectors; GMRES normalises each Krylov vector and promotes the leak. Four predictions, all
  confirmed (`gmres_leak_test.json`):
  1. multiplicative noise (keeps zeros), ε up to 1e-12: no effect (317–329);
  2. additive noise (fills zeros), ε = 1e-16: **590** iterations (+83 %); 1e-14: 620; 1e-12: 630;
  3. spectral output masked to the dense support: **322 / 194**, identical to dense;
  4. norm of the spectral Krylov vectors outside the dense support: 1.6e-17 (v2), 1e-15 (v10),
     4e-13 (v20), 5e-8 (v40), 0.09 (v60), 0.85 (v80); the dense run stays exactly 0.
* Remedy: `SpectralDeepestInverse(..., preserve_zeros=True)` zeroes each (ADO, sector) part of
  the output whose input part is exactly zero (D^{-1} maps each sector into itself). Result
  (`spectral_preserve_zeros_test.json`, right block-Jacobi(S) preconditioning, validated GMRES):

  | model | sector | spectral | spectral + zeros |
  |---|---|---|---|
  | number-conserving, none / BJ(S) | 323 / 51 | 526 / 70 | **322 / 51** |
  | parity-only, none / BJ(S) | 684 / 474 | 685 / 975 | **683 / 472** |

* Residual observation, not explained in detail: under SciPy's (left) preconditioned GMRES,
  dense and sector — identical operators with identical zero patterns — gave 77 vs 97
  iterations (BJ(A), N_k = 1, depth 2) and 723 vs 713 (none, depth 3). Rounding-level
  differences that preserve zeros can still shift preconditioned/restarted counts by up to
  ~25 %, far less than the leak (up to ×100). Future comparisons should use the validated
  solver with right preconditioning.

### Finding: the stationary problem lives in a small invariant subspace — `reachable_subspace.py/json`

The exact Krylov space touched only 420 of 4352 reduced unknowns. Structural reachability
from b = e₀ under the trace-augmented operator:

| case | full: reachable / total | reduced: reachable / total |
|---|---|---|
| Anderson, N_k = 3, n = 3 | 932 / 11,152 (8.4 %) | 228 / 2,192 (10.4 %) |
| Anderson, N_k = 7, n = 3 | 6,724 / 87,824 (7.7 %) | 836 / 8,464 (9.9 %) |
| Anderson, N_k = 5, n = 4 | 14,236 / 207,216 (6.9 %) | 2,932 / 37,200 (7.9 %) |
| spinful dd, N_k = 1, n = 2 | 2,740 / 35,072 (7.8 %) | 420 / 4,352 (9.7 %) |
| spinful dd, N_k = 1, n = 3 | 11,956 / 178,432 (6.7 %) | 2,740 / 35,072 (7.8 %) |
| spinful dd, parity only | 50 % | 50 % |
| spinless dd + pairing | 50 % | 50 % |
| bosonic Ising chain (no symmetry) | 100 % | – |

Verified: the full direct solution is exactly 0 outside the reachable set, and solving only
the reachable equations gives a bit-identical solution (Anderson N_k = 3, n = 3: 932 instead
of 11,152 unknowns; n = 4: 3,012 instead of 40,272; residual 3e-16). **Prior art:** Hou et al.,
JCP 142, 104112 (2015) screen "intrinsic zero ADO elements". Combined with the tier
elimination, the Anderson N_k = 5, n = 4 problem shrinks from 207,216 to 2,932 unknowns (70×).
Not yet exploited in the solvers.

## 4. Fewer symmetries and preconditioning (points 3 and 4) — `benchmarks/heom_steady_state/results/blocks_parity_precond.json`, `bosonic_nosym_lam0.5.json`, `bosonic_precond_check.json`

Spinful double dot, all times end to end (setup included), SciPy GMRES(100), BJ = block
Jacobi (SciPy left preconditioning), BJ(A): blocks of A only; BJ(S): blocks of the Schur
complement. "spectral" here is **without** zero preservation (see the supplementary table below for
`spectral+zeros`).

| case | sectors | setup dense / sector / spectral | none: dense / sector / spectral | BJ(S): dense / sector / spectral | full + BJ |
|---|---|---|---|---|---|
| number-cons., N_k=1, n=2 (35k) | 81 ≤16 | 0.88 / 0.020 / 0.003 s | 1.31/323, 0.47/322, 0.98/526 | 0.99/51, **0.22/51**, 0.73/96 | 1.8 s/282 |
| number-cons., N_k=2, n=2 (77k) | 81 ≤16 | 1.78 / 0.031 / 0.002 s | 2.64/382, 0.71/382, 1.85/619 | 2.35/52, **0.50/52**, 2.06/123 | 8.4 s/358 |
| number-cons., N_k=1, n=3 (178k) | 81 ≤16 | 3.56 / 0.059 / 0.003 s | 9.28/723, 6.74/713, 6.86/750 | 9.78/295, **5.99/358**, 167/13773 | 20.7 s/371 |
| parity-only, N_k=1, n=2 (35k) | 4 × 64 | 0.81 / 0.14 / 0.002 s | 2.89/683, 2.18/683, **0.95/686** | 3.93/516, 2.90/499, 3.66/1000 | **no conv.** (20000) |
| parity-only, N_k=2, n=2 (77k) | 4 × 64 | 2.01 / 0.37 / 0.004 s | 15.4/891, 13.3/891, **3.18/897** | 18.1/772, 16.8/778, 9.79/1469 | **no conv.** (20000) |

BJ(A) is much weaker than BJ(S) for parity-only (3,473–7,200 vs 499–778 iterations); with
the leaking spectral inverse BJ(A) hits the 20,000 cap (number-cons. n = 3, parity N_k = 2).

Observations:
* **Sector** is the best choice whenever sectors are small (number-conserving): fastest in
  every preconditioned run, identical iterations to dense.
* With large sectors (parity-only: 4 × 64, inverse 25 % dense) the **spectral** application
  is 3.5–6× cheaper than the sparse one and spectral is fastest without preconditioning.
* **Full-system GMRES + block Jacobi did not converge** in 20,000 iterations for both
  parity-only cases, whereas the reduced system with BJ(S) converged in ~500–800: the
  reduction improves robustness, not only speed (to be checked with the validated solver).
* Bosonic Ising chain (no symmetry, one sector of 256): spectral setup 100× faster and
  application 22× faster than dense/sector. λ = 0.1 (**failed setting, kept:**
  `bosonic_nosym_lam0.1_gmres_stalls.json`): every solver, including full-system GMRES,
  stalled at residual ~1e-2; direct solve fine. λ = 0.5, depth 3: unpreconditioned GMRES
  converges (3054 iterations for all three inverses; spectral 2.4 s vs 8.2 s dense), but
  **block Jacobi prevents convergence** (stalls at ~0.2), with SciPy's left and with right
  preconditioning (validated solver: true residual 0.65 after 6000 iterations). The blocks
  are well conditioned (σ_min = 1.0). Block Jacobi is therefore not a universal
  improvement; why it fails here is open (one hypothesis, untested: the coherent part L_S
  dominates the local blocks in this model).

### Supplementary: spectral inverse with exact zeros restored, same benchmark — `blocks_parity_precond_*_spectralzeros.json`

| case | none | BJ(A) | BJ(S) |
|---|---|---|---|
| number-cons., N_k=1, n=2 | 0.80 s / 322 | 0.42 s / 110 | 0.85 s / 51 |
| number-cons., N_k=2, n=2 | 1.40 s / 382 | 0.46 s / 79 | 1.58 s / 52 |
| number-cons., N_k=1, n=3 | 9.74 s / 724 | 5.38 s / 369 | 7.18 s / 295 |
| parity-only, N_k=1, n=2 | **1.32 s** / 684 | 9.16 s / 3494 | **2.69 s** / 524 |
| parity-only, N_k=2, n=2 | **4.25 s** / 891 | **37.1 s** / 6969 | **6.12 s** / 767 |

Iteration counts now match dense/sector (up to the ±25 % SciPy left-preconditioning
variation noted above), the 20,000-iteration failures disappear, and with large sectors
(parity-only) spectral + zeros is the fastest variant, 2.7–3.1× faster than sector. With
small sectors (number-conserving) sector stays faster.

The last case, parity-only N_k = 1, n = 3 (178k unknowns), was stopped after its first
block-Jacobi run took 1044 s and stalled (BJ(A), dense, residual 6e-7 after 20,000
iterations); the partial console output is in `blocks_parity_precond_partial_parity13.log`
(unpreconditioned: dense 36.8 s, sector 35.2 s, spectral 10.2 s, all 906–907 iterations).

## 5. Recursive elimination: structure of the induced couplings (point 5) — `recursive_structure.py/json`

**Analytic.** After eliminating tier n, the block of S on tier n−1 is
`T = A_{n−1,n−1} − B D^{-1} C`, with A_{n−1,n−1} block diagonal (no same-tier couplings).
`(B D^{-1} C)[i,i'] = Σ_k B[i,k] D_k^{-1} C[k,i']` over tier-n ADOs k adjacent to both. For
fermions k = i ∪ {a}; containing both i and i' forces k = i ∪ i' with |i ∪ i'| = n. Hence

* T[i,i'] ≠ 0 for i ≠ i' **iff |i ∩ i'| = n − 2** (i' obtained from i by exchanging one exponent),
  with the single term `−𝒜_a D_{i∪i'}^{-1} 𝒞_b`, a = i' \ i, b = i \ i';
* T[i,i] = A[i,i] − Σ_{a∉i} 𝒜_a D_{i+a}^{-1} 𝒞_a;
* every tier-(n−1) ADO has exactly (n−1)(K−n+1) neighbours (Johnson-graph adjacency J(K, n−1)).

**Numerical** (all cases: predicted pattern = observed pattern exactly, degree exact):

| case | K, n | degree | block-Jacobi row sum max / median | ρ(T_d⁻¹ T_off) | nnz(T): total / block-diag | LU(T) / LU(S) nnz | tier n−1 share of S |
|---|---|---|---|---|---|---|---|
| Anderson N_k=3, n=3, T/Γ=0.3 | 16, 3 | 28 | 0.62 / 0.23 | **0.099** | 47k / 3.8k | 0.16M / 0.22M | 0.88 |
| Anderson N_k=3, n=4, 0.3 | 16, 4 | 39 | 0.49 / 0.10 | **0.065** | 0.30M / 18k | 2.2M / 3.5M | 0.80 |
| Anderson N_k=7, n=3, 0.3 | 32, 3 | 60 | 1.13 / 0.31 | **0.098** | 0.40M / 16k | 2.9M / 3.3M | 0.94 |
| Anderson N_k=5, n=4, 0.3 | 24, 4 | 63 | 0.76 / 0.17 | **0.064** | 1.7M / 65k | 26M / 35M | 0.87 |
| same four at T/Γ = 3 | | | 0.09–0.22 / 0.02–0.05 | **0.009–0.011** | | | |
| spinful dd N_k=1, n=3 | 16, 3 | 28 | 0.72 / 0.10 | **0.086** | 4.5M / 0.43M | 32M / 41M | 0.88 |
| spinful dd parity-only N_k=1, n=3 | 16, 3 | 28 | 0.67 / 0.10 | **0.067** | 52M / 3.9M | (not computed: memory) | 0.88 |

(Parity-only: first two attempts killed by the 7 GB memory limit while other runs were
active, LU factorisations then skipped, `--no-lu`. The number-conserving double-dot line was printed by the run but lost from the JSON
because the run was cut off before the final write; values above are transcribed from the
console output and saved in `recursive_structure_doubledot_transcribed.json`.)

Interpretation (no strategy chosen yet):
* The induced couplings are **dense in the ADO graph** (28–63 neighbours per ADO, 12–26×
  more nonzeros than the block diagonal) but **weak**: the block-Jacobi iteration matrix of
  T has spectral radius 0.06–0.10 at T/Γ = 0.3 and ≈ 0.01 at T/Γ = 3, although the row-sum
  bound exceeds 1 in one case (N_k = 7). Weaker at high temperature, as expected from the
  larger decay rates in D_{i∪i'}^{-1}.
* An **exact** second elimination means factorising T, which already accounts for 75–94 %
  of the LU fill of the whole reduced system (tier n−1 holds 80–94 % of its unknowns), so
  exact recursive elimination cannot reduce the direct-solve cost appreciably.
* The small spectral radius instead suggests **approximate** elimination of tier n−1 with
  its block diagonal (error contracting by ~10× per Neumann term), i.e. a two-level
  preconditioner, or a truncated Neumann correction. To be decided with you.

## 6. Open items

* Julia port to be tested on the laptop (`experiments/HANDOFF_julia.md`).
* Use the reachable-subspace restriction in the solvers (prior art: Hou et al. 2015).
* Why block Jacobi fails for the bosonic chain; why full-system BJ GMRES fails for
  parity-only (check with the validated right-preconditioned solver).
* Parity-only N_k = 1, n = 3 preconditioned runs (stopped, see above).
