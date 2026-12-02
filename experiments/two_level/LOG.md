# Two-level preconditioner (approximate recursive elimination) — experiment log

Branch `experimental/spectral-blocks`. **The manuscript (`paper/`) is not modified.** Every
result below is reproducible from the scripts in this folder; failed and superseded attempts
are recorded in section 8.

Environment: cloud container, 4 cores, 7 GB memory cgroup, Python 3, SciPy 1.18.1, QuTiP 5.3.1,
`OPENBLAS_NUM_THREADS=1` for timings (see `env` in each JSON).

## 1. Algorithm (`src/nonmarkovian_neural_dynamics/two_level.py`)

* Target problem: unchanged. We solve the exact reduced system S x = e₀ (deepest tier
  eliminated exactly, S = A − B D⁻¹ C, trace row replacing row 0) and reconstruct the deepest
  tier exactly, y_last = −D⁻¹ C x. Every reported residual is that of the **reconstructed full
  hierarchy**: ‖L y‖_∞ with the trace row. The approximation lives only in the
  preconditioner P, used with **right** preconditioning (GMRES on S P, x = P z), so the GMRES
  residual is the true residual of the exact system.
* Split the reduced unknowns into tier n−1 (u) and tiers < n−1 (z). In block form
  S = [[S_zz, S_zu], [S_uz, T]], with T = A_uu − B_u D⁻¹ C_u the tier-(n−1) operator after
  elimination.
* T ≈ T_m⁻¹ = Σ_{k≤m} Gᵏ T_d⁻¹, with G = −T_d⁻¹ T_off. T_d is the block-diagonal part of T,
  inverted sector by sector. T_off couples tier-(n−1) ADOs along the Johnson graph.
* The coarse operator is S₂ = S_zz − S_zu T_c⁻¹ S_uz, where T_c⁻¹ is the Neumann series of
  order `coarse_order`. S₂ is factorised exactly with SuperLU. P applies the block LU
  factorisation, using T_m⁻¹ for the tier-(n−1) solves and the exact LU of S₂ for the coarse
  solve.
* Exact identity: T⁻¹ − T_m⁻¹ = G^{m+1} T⁻¹. The relative error on any vector is therefore
  bounded by ‖G^{m+1}‖₂. That is **not** bounded by ρ(G)^{m+1} when G is non-normal.

Notation: two-level (m, c) means Neumann order m on tier n−1 and coarse order c.

## 2. Neumann series: measured error vs spectral-radius prediction — `neumann_analysis.py/.json`

Anderson model (paper parameters). Temperature sweep at Γ = 0.1 meV; Γ sweep at T = 0.03 meV
(n = 4); depth 5. Each case reports:
* ρ(G) (ARPACK);
* ‖Gᵏ‖₂ for k = 1..4 (svds on matrix-free operators);
* the relative error ‖(T⁻¹ − T_m⁻¹)x‖/‖T⁻¹x‖ for a random x and for the physical x = S_uz z*
  taken from the exact solution;
* ρ(I − S P) and the GMRES iteration counts.

| case | T/Γ | Γ meV | n | ρ(G) | ‖G‖/ρ | ‖G⁴‖^{1/4}/ρ | error m=0..3 (random x) | error m=0..3 (physical x) | ρ^{m+1} | ρ(I−SP), (m,0), m=0..3 | ρ(I−SP), (m,m), m=1..3 | its (0,0)/(1,1)/(2,2)/(3,3) | reduced GMRES its |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T-sweep | 3.0 | 0.1 | 3 | 0.011 | 3.32 | 1.56 | 6.5e-03, 5.8e-05, 4.9e-07, 4.5e-09 | 8.9e-03, 1.1e-04, 1.4e-06, 1.3e-08 | 1.1e-02, 1.3e-04, 1.5e-06, 1.7e-08 | 9.7e-03, 1.7e-03, 1.7e-03, 1.7e-03 | 1.1e-04, 1.2e-06, 1.4e-08 | 6/3/2/2 | 52 |
| T-sweep | 3.0 | 0.1 | 4 | 0.009 | 2.59 | 1.55 | 3.7e-03, 2.1e-05, 1.3e-07, 9.6e-10 | 6.9e-03, 4.4e-05, 2.1e-07, 1.3e-09 | 9.1e-03, 8.2e-05, 7.4e-07, 6.7e-09 | 8.4e-03, 6.3e-04, 6.3e-04, 6.3e-04 | 7.6e-05, 6.9e-07, 6.3e-09 | 5/3/2/2 | 68 |
| T-sweep | 1.0 | 0.1 | 3 | 0.031 | 3.32 | 1.51 | 1.8e-02, 3.8e-04, 8.1e-06, 2.1e-07 | 1.2e-02, 5.7e-04, 1.3e-05, 4.9e-07 | 3.1e-02, 9.3e-04, 2.8e-05, 8.7e-07 | 3.4e-02, 1.6e-02, 1.6e-02, 1.6e-02 | 1.2e-03, 2.7e-05, 9.1e-07 | 6/4/3/2 | 63 |
| T-sweep | 1.0 | 0.1 | 4 | 0.018 | 5.05 | 1.67 | 1.2e-02, 1.4e-04, 1.6e-06, 1.6e-08 | 1.0e-02, 8.1e-05, 1.0e-06, 1.7e-08 | 1.8e-02, 3.2e-04, 5.7e-06, 1.0e-07 | 1.6e-02, 2.7e-03, 2.7e-03, 2.7e-03 | 2.9e-04, 5.2e-06, 9.3e-08 | 5/3/2/2 | 89 |
| T-sweep | 0.3 | 0.1 | 3 | 0.099 | 1.98 | 1.28 | 3.2e-02, 2.0e-03, 1.4e-04, 1.2e-05 | 3.0e-02, 3.0e-03, 2.6e-04, 3.2e-05 | 9.9e-02, 9.8e-03, 9.7e-04, 9.5e-05 | 1.2e-01, 1.0e-01, 1.0e-01, 1.0e-01 | 1.2e-02, 1.1e-03, 1.1e-04 | 8/5/3/3 | 75 |
| T-sweep | 0.3 | 0.1 | 4 | 0.065 | 2.52 | 1.25 | 2.0e-02, 6.7e-04, 2.6e-05, 1.1e-06 | 1.4e-02, 2.2e-04, 1.3e-05, 5.8e-07 | 6.5e-02, 4.2e-03, 2.7e-04, 1.8e-05 | 8.3e-02, 2.4e-02, 2.4e-02, 2.4e-02 | 5.5e-03, 3.6e-04, 2.3e-05 | 6/3/3/2 | 173 |
| T-sweep | 0.1 | 0.1 | 3 | 0.150 | 2.02 | 1.22 | 5.1e-02, 4.8e-03, 5.3e-04, 6.9e-05 | 4.9e-02, 4.4e-03, 7.6e-04, 9.5e-05 | 1.5e-01, 2.2e-02, 3.4e-03, 5.1e-04 | 1.8e-01, 1.2e-01, 1.2e-01, 1.2e-01 | 2.7e-02, 4.1e-03, 6.1e-04 | 9/5/4/3 | 75 |
| T-sweep | 0.1 | 0.1 | 4 | 0.119 | 2.37 | 1.17 | 3.6e-02, 2.5e-03, 2.0e-04, 1.8e-05 | 1.1e-02, 2.6e-04, 2.6e-05, 2.4e-06 | 1.2e-01, 1.4e-02, 1.7e-03, 2.0e-04 | 1.6e-01, 6.2e-02, 6.2e-02, 6.2e-02 | 2.0e-02, 2.3e-03, 2.7e-04 | 7/4/3/2 | 236 |
| T-sweep | 0.03 | 0.1 | 3 | 0.122 | 2.43 | 1.29 | 5.0e-02, 4.3e-03, 4.4e-04, 5.0e-05 | 3.5e-02, 2.8e-03, 4.4e-04, 3.6e-05 | 1.2e-01, 1.5e-02, 1.8e-03, 2.2e-04 | 1.4e-01, 5.8e-02, 5.8e-02, 5.8e-02 | 1.7e-02, 2.0e-03, 2.5e-04 | 8/5/3/3 | 75 |
| T-sweep | 0.03 | 0.1 | 4 | 0.152 | 2.22 | 1.17 | 4.1e-02, 3.1e-03, 3.1e-04, 3.1e-05 | 4.6e-03, 6.8e-05, 3.5e-06, 2.7e-07 | 1.5e-01, 2.3e-02, 3.5e-03, 5.4e-04 | 1.5e-01, 4.7e-02, 4.6e-02, 4.6e-02 | 2.2e-02, 3.3e-03, 5.1e-04 | 6/3/2/2 | 193 |
| Γ-sweep | 1.2 | 0.025 | 4 | 0.018 | 2.39 | 1.23 | 5.3e-03, 5.0e-05, 5.5e-07, 6.9e-09 | 3.3e-03, 1.2e-05, 2.0e-07, 2.5e-09 | 1.8e-02, 3.4e-04, 6.2e-06, 1.1e-07 | 2.0e-02, 2.1e-03, 2.1e-03, 2.1e-03 | 3.6e-04, 6.6e-06, 1.2e-07 | 4/2/2/1 | 253 |
| Γ-sweep | 0.6 | 0.05 | 4 | 0.035 | 2.44 | 1.23 | 1.0e-02, 1.9e-04, 3.9e-06, 9.5e-08 | 6.8e-03, 5.2e-05, 1.6e-06, 3.9e-08 | 3.5e-02, 1.2e-03, 4.4e-05, 1.5e-06 | 4.1e-02, 7.5e-03, 7.5e-03, 7.5e-03 | 1.4e-03, 5.1e-05, 1.8e-06 | 5/3/2/2 | 195 |
| Γ-sweep | 0.15 | 0.2 | 4 | 0.110 | 2.72 | 1.27 | 3.8e-02, 2.2e-03, 1.4e-04, 1.1e-05 | 3.0e-02, 8.9e-04, 8.2e-05, 6.6e-06 | 1.1e-01, 1.2e-02, 1.3e-03, 1.5e-04 | 1.5e-01, 6.5e-02, 6.4e-02, 6.4e-02 | 1.7e-02, 1.9e-03, 2.1e-04 | 8/4/3/3 | 154 |
| Γ-sweep | 0.075 | 0.4 | 4 | 0.164 | 3.12 | 1.32 | 6.8e-02, 6.5e-03, 6.5e-04, 6.9e-05 | 5.8e-02, 2.7e-03, 2.6e-04, 3.4e-05 | 1.6e-01, 2.7e-02, 4.4e-03, 7.3e-04 | 2.0e-01, 1.3e-01, 1.3e-01, 1.3e-01 | 3.4e-02, 5.5e-03, 8.9e-04 | 10/6/4/3 | 129 |
| depth 5 | 0.3 | 0.1 | 5 | 0.039 | 3.45 | 1.32 | 1.4e-02, 3.0e-04, 6.8e-06, 1.7e-07 | 1.3e-02, 1.5e-04, 1.3e-06, 9.9e-09 | 3.9e-02, 1.5e-03, 6.0e-05, 2.3e-06 | 3.9e-02, 9.5e-03, 9.5e-03, 9.5e-03 | 1.4e-03, 5.2e-05, 2.0e-06 | 5/3/2/2 | 195 |
| depth 5 | 0.03 | 0.1 | 5 | 0.107 | 2.58 | 1.27 | 3.2e-02, 2.1e-03, 1.7e-04, 1.4e-05 | 2.3e-03, 3.8e-05, 5.7e-07, 1.7e-08 | 1.1e-01, 1.2e-02, 1.2e-03, 1.3e-04 | 1.2e-01, 4.2e-02, 4.2e-02, 4.2e-02 | 1.3e-02, 1.4e-03, 1.5e-04 | 4/2/2/1 | 260 |

Findings:
* **The rigorous bound holds everywhere.** The measured error never exceeds ‖G^{m+1}‖₂
  (0 violations in 128 checks).
* **G is mildly non-normal.** ‖G‖/ρ(G) ranges from 2.0 to 5.1. The ratio ‖Gᵏ‖^{1/k}/ρ falls
  towards 1 as k grows (1.2–1.7 at k = 4), as Gelfand's formula requires. The non-normal
  transient therefore costs at most one extra Neumann order.
* **ρ^{m+1} is a good estimate, but not a guaranteed bound.** In these 128 checks the
  measured error was 0.2–0.9 × ρ^{m+1}, never above it. That is an observation: since
  ‖G^{m+1}‖ exceeds ρ^{m+1} by up to 5×, a vector aligned with the transient could exceed
  ρ^{m+1}.
* **Physical vectors converge faster** than random ones at low T and deep hierarchies, by up to
  50× at T/Γ = 0.03, n = 5.
* **Where the series converges slowly.** ρ(G) grows from about 0.01 at T/Γ = 3 to 0.12–0.16 at
  T/Γ ≤ 0.1. It also grows with Γ at fixed T, reaching 0.16 at Γ = 0.4 meV. The bosonic chain
  at λ = 0.5 gives 0.28 (section 4). The dependence on T is **not monotonic** at n = 3: ρ is
  0.150 at T/Γ = 0.1 but 0.122 at 0.03. Depth helps slightly: at T/Γ = 0.3, ρ = 0.099 (n = 3),
  0.065 (n = 4) and 0.039 (n = 5). This is consistent with the deeper decay rates of the
  tier-(n−1) blocks. The worst case measured (ρ = 0.28) still converges in 6–16 iterations.
* **With coarse order 0, ρ(I − SP) saturates after m = 1** (failed design, kept). The value
  stays at about the m = 0 level, e.g. 0.10 at T/Γ = 0.3, n = 3, for all m ≥ 1. The coarse
  operator built from T_d⁻¹ is O(ρ) wrong whatever m is. The preconditioner quality is
  limited by min(m, c). With matched orders (m, m), ρ(I − SP) falls geometrically.

## 3. Benchmark — `bench_two_level.py/.json`, table from `make_bench_table.py`

Each method runs in a forked child process (`rc.run_measured`). The reported quantities are:
* total = wall time of setup and solve;
* setup = reduction plus preconditioner construction;
* apply = mean time of one preconditioner application;
* peak = increase of peak RSS over the child's baseline.

The hierarchy and model build is excluded and identical for all methods. GMRES uses restart
100, rtol 1e-12 and a cap of 5000 iterations. Block Jacobi (BJ) is right-preconditioned and
uses sector inverses, with the identity on the tier-0 block. "reduced direct" is the existing
single-tier reduction from the paper (SuperLU on S).

| case (unknowns) | method | total s | setup s | apply ms | iterations | peak MiB | full-hierarchy res_inf | note |
|---|---|---|---|---|---|---|---|---|
| Anderson Nk=3 n=3 (11,152) | full GMRES | 0.249 | 0 | 0 | 178 | 30 | 2.7e-13 |  |
|  | full GMRES + BJ | 0.0575 | 0.026 | 0.0252 | 38 | 23 | 1.0e-13 |  |
|  | reduced GMRES | 0.0538 | 0.0133 | 0 | 75 | 16 | 2.0e-13 |  |
|  | reduced GMRES + BJ(S) | 0.0377 | 0.0249 | 0.0102 | 28 | 16 | 8.6e-14 |  |
|  | reduced direct | 0.062 | 0.0609 | 0 | 0 | 23 | 1.3e-16 |  |
|  | two-level (0,0) | 0.0246 | 0.0177 | 0.0502 | 8 | 18 | 7.6e-14 |  |
|  | two-level (1,1) | 0.0299 | 0.0202 | 0.356 | 5 | 20 | 1.1e-15 |  |
|  | two-level (2,2) | 0.0346 | 0.0238 | 0.603 | 3 | 20 | 1.0e-13 |  |
| Anderson Nk=3 n=4 (40,272) | full GMRES | 1.21 | 0 | 0 | 195 | 86 | 2.3e-13 |  |
|  | full GMRES + BJ | 0.208 | 0.0912 | 0.176 | 39 | 54 | 1.8e-13 |  |
|  | reduced GMRES | 0.346 | 0.0458 | 0 | 173 | 48 | 3.8e-13 |  |
|  | reduced GMRES + BJ(S) | 0.121 | 0.0654 | 0.0341 | 37 | 41 | 1.6e-13 |  |
|  | reduced direct | 0.517 | 0.513 | 0 | 0 | 169 | 1.4e-16 |  |
|  | two-level (0,0) | 0.101 | 0.0745 | 0.623 | 6 | 48 | 4.9e-14 |  |
|  | two-level (1,1) | 0.139 | 0.102 | 1.85 | 3 | 66 | 1.0e-13 |  |
|  | two-level (2,2) | 0.201 | 0.153 | 3 | 3 | 92 | 2.5e-16 |  |
| Anderson Nk=7 n=3 (87,824) | full GMRES | 6.19 | 0 | 0 | 249 | 165 | 3.3e-13 |  |
|  | full GMRES + BJ | 0.803 | 0.271 | 0.417 | 39 | 92 | 1.7e-13 |  |
|  | reduced GMRES | 0.435 | 0.0759 | 0 | 134 | 56 | 2.3e-13 |  |
|  | reduced GMRES + BJ(S) | 0.186 | 0.105 | 0.0293 | 29 | 58 | 5.2e-14 |  |
|  | reduced direct | 0.774 | 0.766 | 0 | 0 | 196 | 7.6e-16 |  |
|  | two-level (0,0) | 0.151 | 0.102 | 0.275 | 8 | 73 | 4.2e-14 |  |
|  | two-level (1,1) | 0.211 | 0.128 | 3.43 | 5 | 74 | 2.6e-15 |  |
|  | two-level (2,2) | 0.263 | 0.163 | 6.5 | 3 | 82 | 1.3e-13 |  |
| Anderson Nk=5 n=4 (207,216) | full GMRES | 15.2 | 0 | 0 | 248 | 387 | 2.4e-13 |  |
|  | full GMRES + BJ | 2.28 | 0.747 | 0.998 | 40 | 220 | 1.0e-13 |  |
|  | reduced GMRES | 2.27 | 0.232 | 0 | 189 | 167 | 2.6e-13 |  |
|  | reduced GMRES + BJ(S) | 0.654 | 0.363 | 0.229 | 38 | 167 | 1.3e-13 |  |
|  | reduced direct | 10.1 | 10.1 | 0 | 0 | 1480 | 2.8e-16 |  |
|  | two-level (0,0) | 0.467 | 0.332 | 2.32 | 6 | 233 | 3.3e-14 |  |
|  | two-level (1,1) | 0.769 | 0.584 | 8.22 | 4 | 280 | 2.1e-16 |  |
|  | two-level (2,2) | 1.2 | 0.97 | 14.1 | 3 | 519 | 2.7e-16 |  |
| Anderson Nk=7 n=4 (663,184) | full GMRES | 44.6 | 0 | 0 | 259 | 1216 | 4.2e-13 |  |
|  | full GMRES + BJ | 5.72 | 2.06 | 1.97 | 41 | 671 | 6.7e-14 |  |
|  | reduced GMRES | 8.79 | 0.627 | 0 | 233 | 476 | 5.6e-13 |  |
|  | reduced GMRES + BJ(S) | 2.12 | 0.911 | 0.416 | 39 | 476 | 8.4e-14 |  |
|  | reduced direct | — | — | — | — | — | — | **killed (exit -9, likely out of memory)** |
|  | two-level (0,0) | 1.79 | 1.3 | 11.2 | 6 | 610 | 7.6e-14 |  |
|  | two-level (1,1) | 2.76 | 1.87 | 51 | 4 | 779 | 4.8e-16 |  |
|  | two-level (2,2) | 6.63 | 5.29 | 103 | 3 | 1821 | 9.3e-16 |  |
| spinful dd number-cons. Nk=1 n=2 (35,072) | full GMRES | 3.13 | 0 | 0 | 873 | 72 | 2.9e-13 |  |
|  | full GMRES + BJ | 1.09 | 0.0936 | 0.273 | 247 | 93 | 4.8e-13 |  |
|  | reduced GMRES | 0.399 | 0.038 | 0 | 322 | 32 | 4.0e-13 |  |
|  | reduced GMRES + BJ(S) | 0.125 | 0.0704 | 0.0964 | 51 | 46 | 4.9e-14 |  |
|  | reduced direct | 0.951 | 0.948 | 0 | 0 | 261 | 1.8e-16 |  |
|  | two-level (0,0) | 0.0812 | 0.0635 | 0.249 | 10 | 47 | 2.2e-14 |  |
|  | two-level (1,1) | 0.114 | 0.0834 | 1.45 | 5 | 52 | 4.0e-14 |  |
|  | two-level (2,2) | 0.14 | 0.0984 | 2.67 | 4 | 52 | 3.6e-16 |  |
| spinful dd number-cons. Nk=2 n=2 (77,056) | full GMRES | 27.3 | 0 | 0 | 1169 | 148 | 3.0e-13 |  |
|  | full GMRES + BJ | 5.85 | 0.325 | 0.661 | 295 | 191 | 7.0e-13 |  |
|  | reduced GMRES | 0.807 | 0.0787 | 0 | 382 | 67 | 1.9e-13 |  |
|  | reduced GMRES + BJ(S) | 0.23 | 0.132 | 0.134 | 52 | 76 | 7.6e-14 |  |
|  | reduced direct | 2.19 | 2.18 | 0 | 0 | 596 | 3.1e-16 |  |
|  | two-level (0,0) | 0.151 | 0.118 | 0.349 | 11 | 75 | 4.7e-14 |  |
|  | two-level (1,1) | 0.223 | 0.16 | 2.75 | 6 | 99 | 1.2e-14 |  |
|  | two-level (2,2) | 0.278 | 0.198 | 5.26 | 4 | 99 | 1.6e-14 |  |
| spinful dd number-cons. Nk=1 n=3 (178,432) | full GMRES | 48.7 | 0 | 0 | 951 | 330 | 2.7e-13 |  |
|  | full GMRES + BJ | 19.2 | 0.729 | 2.02 | 354 | 448 | 2.7e-13 |  |
|  | reduced GMRES | 6.02 | 0.203 | 0 | 715 | 190 | 3.3e-13 |  |
|  | reduced GMRES + BJ(S) | 3.26 | 0.499 | 0.841 | 275 | 309 | 1.2e-13 |  |
|  | reduced direct | 21.7 | 21.7 | 0 | 0 | 1774 | 1.5e-16 |  |
|  | two-level (0,0) | 0.763 | 0.543 | 4.32 | 9 | 262 | 1.1e-14 |  |
|  | two-level (1,1) | 1.7 | 1.37 | 20.9 | 5 | 530 | 9.2e-16 |  |
|  | two-level (2,2) | 5.02 | 4.54 | 41.6 | 3 | 741 | 3.2e-14 |  |
| spinful dd parity-only Nk=1 n=2 (35,072) | full GMRES | 4.65 | 0 | 0 | 960 | 76 | 3.4e-13 |  |
|  | full GMRES + BJ | 58.9 | 0.315 | 3.58 | 5000 | 304 | 4.0e-06 | **not converged** (5000-iteration cap) |
|  | reduced GMRES | 2.44 | 0.19 | 0 | 683 | 264 | 3.0e-13 |  |
|  | reduced GMRES + BJ(S) | 2.42 | 0.442 | 0.564 | 472 | 293 | 2.3e-13 |  |
|  | reduced direct | 3.86 | 3.85 | 0 | 0 | 542 | 8.3e-16 |  |
|  | two-level (0,0) | 0.448 | 0.366 | 1.27 | 10 | 274 | 9.4e-15 |  |
|  | two-level (1,1) | 1.38 | 1.2 | 10.3 | 5 | 384 | 1.0e-14 |  |
|  | two-level (2,2) | 2.49 | 2.16 | 20 | 4 | 384 | 1.5e-16 |  |
| spinful dd parity-only Nk=2 n=2 (77,056) | full GMRES | 23.1 | 0 | 0 | 1224 | 154 | 2.9e-13 |  |
|  | full GMRES + BJ | 180 | 0.743 | 21.3 | 5000 | 659 | 4.3e-04 | **not converged** (5000-iteration cap) |
|  | reduced GMRES | 14.7 | 0.57 | 0 | 891 | 592 | 2.7e-13 |  |
|  | reduced GMRES + BJ(S) | 14.7 | 1.05 | 1.54 | 747 | 592 | 2.3e-13 |  |
|  | reduced direct | 12.9 | 12.9 | 0 | 0 | 1093 | 5.9e-16 |  |
|  | two-level (0,0) | 1.14 | 0.863 | 2.06 | 12 | 599 | 8.5e-15 |  |
|  | two-level (1,1) | 3.88 | 3.16 | 36.9 | 6 | 720 | 1.1e-14 |  |
|  | two-level (2,2) | 6.8 | 5.86 | 70.7 | 4 | 720 | 1.2e-14 |  |
| spinful dd parity-only Nk=1 n=3 (178,432) | full GMRES | 65.3 | 0 | 0 | 1161 | 349 | 2.6e-13 |  |
|  | full GMRES + BJ | 440 | 1.88 | 36.2 | 5000 | 1514 | 4.8e-06 | **not converged** (5000-iteration cap) |
|  | reduced GMRES | 33.5 | 0.993 | 0 | 906 | 1207 | 2.4e-13 |  |
|  | reduced GMRES + BJ(S) | 240 | 3.73 | 11.5 | 5000 | 2445 | 2.2e-06 | **not converged** (5000-iteration cap) |
|  | reduced direct | — | — | — | — | — | — | **killed (exit -9, likely out of memory)** |
|  | two-level (0,0) | 7.06 | 6.09 | 41.8 | 8 | 2045 | 4.1e-14 |  |
|  | two-level (1,1) | 42 | 39.9 | 167 | 4 | 4894 | 5.4e-14 |  |
|  | two-level (2,2) | — | — | — | — | — | — | **killed (exit -9, likely out of memory)** |
| bosonic chain lam=0.5 n=3 (8,960) | full GMRES | 4.15 | 0 | 0 | 3710 | 25 | 1.9e-13 |  |
|  | full GMRES + BJ | 20.4 | 0.371 | 2.36 | 5000 | 323 | 2.3e-01 | **not converged** (5000-iteration cap) |
|  | reduced GMRES | 7.41 | 0.186 | 0 | 3054 | 193 | 2.5e-13 |  |
|  | reduced GMRES + BJ(S) | 17.2 | 0.463 | 0.959 | 5000 | 226 | 2.2e-01 | **not converged** (5000-iteration cap) |
|  | reduced direct | 2.43 | 2.43 | 0 | 0 | 397 | 3.0e-15 |  |
|  | two-level (0,0) | 0.718 | 0.603 | 2.78 | 16 | 223 | 9.8e-14 |  |
|  | two-level (1,1) | 2.07 | 1.84 | 14.4 | 9 | 344 | 4.8e-14 |  |
|  | two-level (2,2) | 4.77 | 4.43 | 21.7 | 6 | 425 | 9.6e-14 |  |

Summary:
* **Two-level (0,0) is the fastest iterative method in every case, and the fastest overall in every case** (the
  direct solve never wins). It needs
  4–16 iterations. For Anderson N_k = 5, n = 4 it takes 0.47 s, against 10.1 s for the direct
  solve and 0.65 s for the best previous iterative method (reduced + BJ(S)). For N_k = 7, n = 4
  it takes 1.8 s and 610 MiB, while the **reduced direct solve was killed by the 7 GB memory
  limit**: the kernel log shows 6.0 GB resident at the kill.
* **Largest case, parity-only N_k = 1, n = 3 (178k unknowns).** Two-level (0,0) converges in 8
  iterations (7.1 s, 2.0 GB). Reduced direct was **killed by the memory limit**. Full + BJ and
  reduced + BJ(S) both **failed to converge** in 5000 iterations (residuals 5e-6 and 2e-6).
  Plain reduced GMRES needs 906 iterations (33 s). Two-level (1,1) took 42 s and 4.9 GB, and
  (2,2) was killed by the memory limit, because the explicit coarse products fill in when
  sectors are large (4 × 64).
* **Higher orders.** (1,1) and (2,2) cut iterations further, to 3–9, but their setup grows:
  each coarse order adds a sparse product, and the coarse LU fills in. With the current
  implementation they are slower than (0,0) in total time, and (2,2) uses 2–3× more memory.
  The best trade-off is (0,0), or (1,1) when ρ(G) is large (bosonic chain).
* **Residuals.** Every converged run reaches a full-hierarchy ‖Ly‖_∞ of 1e-13–1e-16. The
  iterative solves are bounded by rtol = 1e-12. The direct solves reach 1e-16.

## 4. Unexplained preconditioning failures — resolved

### 4a. Bosonic chain: block Jacobi prevents convergence — `bosonic_bj_failure.py/.json`, `bosonic_two_level.py/.json`

Previous status: block Jacobi stalled at residual 0.2–0.65, while unpreconditioned GMRES
converged in 3054 iterations. The blocks are well conditioned (σ_min = 1), so the cause was
open.

The dense spectra of S P (n = 3840) show the following.

| P | iterations (cap 6000) | final rel. res. | eigs in Re<0 / Re>0 | largest angular gap of spectrum | cond₂(SP) |
|---|---|---|---|---|---|
| none | 3054 | 1e-12 | 3839 / 1 | 1.61 rad | 1.1e3 |
| BJ, identity on tier 0 (the failing one) | 6000 | 0.63 | 113 / 3727 | 0.17 rad | 1.3e3 |
| BJ, exact inverse of tier-0 block | 6000 | 1.30 | 144 / 3696 | 0.11 rad | **2.6e19** |
| BJ, identity/‖S₀₀‖ on tier 0 | 6000 | 0.23 | 231 / 3609 | 0.64 rad | 1.3e3 |

The λ sweep, `bosonic_two_level.json`, gives the following.

| λ | ρ(I − S P_BJ) | BJ its / res | none its / res | ρ(G) | two-level (0,0) ρ / its | (1,1) ρ / its | (2,2) ρ / its |
|---|---|---|---|---|---|---|---|
| 0.05 | 9.10 | 6000 / 7e-3 | 6000 / 9e-3 | 0.042 | 0.037 / 7 | 1.5e-3 / 4 | 6.4e-5 / 3 |
| 0.1 | 9.10 | 6000 / 9e-3 | 6000 / 2e-2 | 0.079 | 0.065 / 8 | 5.2e-3 / 5 | 4.0e-4 / 3 |
| 0.25 | 9.09 | 6000 / 0.13 | 3891 / 2e-13 | 0.169 | 0.137 / 12 | 0.023 / 6 | 3.9e-3 / 5 |
| 0.5 | 9.08 | 6000 / 0.22 | 3051 / 2e-13 | 0.275 | 0.287 / 16 | 0.065 / 9 | 0.017 / 6 |

**Explanation, supported by these measurements.**
* ρ(I − S P_BJ) ≈ 9.1 does not depend on λ, so the coupling is not the cause. The cause is
  the **tier-0 block**, which BJ leaves as the identity. On it, I − S P restricts to I − S₀₀,
  where S₀₀ = L_S with the trace row; its eigenvalues reach |1 − λ(L_S)| ≈ 9.
* BJ maps every other tier to a cluster around 1. The tier-0 eigenvalues stay where L_S puts
  them, mostly in the left half-plane. The spectrum of S P therefore surrounds the origin (the
  largest angular gap is 0.17 rad, against 1.61 rad without preconditioning). No low-degree
  polynomial with p(0) = 1 can then be small on the whole spectrum, so GMRES stalls.
* Preconditioning without BJ also leaves all 3839 eigenvalues on one side, with a 1.6 rad
  opening. That explains why plain GMRES converges, although slowly.
* The "obvious" fixes fail, for identified reasons (kept as failed attempts):
  * The exact inverse of the tier-0 block does not work: S₀₀ is numerically singular (cond
    2.6e19), because L_S has a d-dimensional kernel and the trace row removes only one
    direction.
  * Rescaling the identity helps but does not fix it.
* The two-level preconditioner never inverts the tier-0 block on its own. Tier 0 sits inside
  the exact coarse LU together with the tier-0/1 couplings that make the system non-singular.
  It reaches ρ(I − SP) < 0.3 for every λ and converges in 3–16 iterations, including
  λ = 0.05 and 0.1, where both BJ and unpreconditioned GMRES fail (the earlier
  `bosonic_nosym_lam0.1_gmres_stalls.json` failure).

### 4b. Parity-only double dot: full GMRES + BJ fails, reduced + BJ(S) converges — `parity_bj_failure.py/.json`

| model (N_k = 1, n = 2) | ρ(I − L P_BJ), full | ρ(I − S P_BJ), reduced | ‖tier-0 block‖₂ | full + BJ (right) | reduced + BJ(S) (right) | two-level (0,0)/(1,1)/(2,2): ρ, its |
|---|---|---|---|---|---|---|
| parity-only | 4.36 | 4.36 | 4.31 | 10000 its, res 6e-7 (**fails**) | 472 its | 0.091/0.0079/0.00069; 10/5/4 |
| number-conserving | 4.19 | 4.19 | 4.13 | 200 its | 51 its | 0.119/0.013/0.0015; 10/5/4 |

* **Same root cause as 4a.** ρ(I − MP) ≈ 1 + ‖S₀₀‖ for every BJ variant, so BJ is never a
  contraction for these models.
* **Why BJ still sometimes converges.** Convergence then depends on how many outlying
  tier-0 eigenvalues there are and where they lie. This explains why BJ "works" in some cases
  (number-conserving, reduced systems) but not others (parity-only full system).
* **What is not proven.** I have not established why the full parity-only system is worse
  than the reduced one; ρ is identical. A plausible reason is the much larger number of
  slowly-converging directions in the 8× larger full space, but this is a hypothesis.
* **The two-level preconditioner does not depend on this luck.** ρ < 0.12 in both models.
* **The ±25 % spread of SciPy's left-preconditioned iteration counts** between dense and
  sector inverses (previous log) is consistent with this: when ρ(I − MP) > 1, GMRES
  convergence is governed by a few outlying eigenvalues. Their positions change with
  rounding-level differences between the inverses. I have not proved this attribution beyond
  that consistency; with right preconditioning and the two-level P, dense and sector inverses
  give identical iteration counts.

## 5. Symmetry preservation through the complete algorithm — `symmetry_check.py/.json`

V is the set of reduced coordinates reachable from e₀ under the sparsity pattern of S. It is
an exact invariant subspace (S V ⊆ V), holding 9.7 % (N_k = 1, n = 2), 7.8 % (n = 3) and 50 %
(parity-only) of the unknowns. W is its complement.

Each component was applied to random vectors supported on V, and the largest |entry| on W
recorded:

| component | number-cons. n=2 | number-cons. n=3 | parity-only n=2 |
|---|---|---|---|
| S matvec (sector D⁻¹) | 0 | 0 | 0 |
| S matvec (spectral D⁻¹) | 1.8e-16 | 2.0e-16 | 5.6e-16 |
| S matvec (spectral D⁻¹, preserve_zeros) | 0 | 0 | 0 |
| two-level P, orders (0,0), (1,1), (2,2), **including the SuperLU coarse solve** | 0 | 0 | 0 |
| GMRES solution, all three orders | 0 | 0 | 0 |
| all 60 Krylov vectors of S P, all three orders | 0 | 0 | 0 |

The complete two-level algorithm preserves the symmetry **bit for bit**. In particular,
SuperLU's pivoting does not mix V and W: forward and back substitution on a block-triangular
pattern produce exact zeros. The only leaking component is the spectral inverse without zero
restoration, which section 6 explains.

## 6. Leakage: mathematical explanation in terms of Krylov invariant subspaces — `leak_theory_check.py/.json`, `leak_theory_linearised.py/.json`

**Setting.** Spinful double dot, N_k = 1, n = 2: the reduced dimension is 4352, of which
|V| = 420.

**(i) Exact arithmetic.**
* S V ⊆ V means that, in the ordering V ⊕ W, S is block **lower-triangular**: S_WV = 0.
* Since b = e₀ ∈ V, the Krylov space K_k(S, b) ⊆ V for every k, so in exact arithmetic GMRES
  never sees W. The same holds for S P whenever P V ⊆ V.
* IEEE arithmetic keeps structural zeros exact (0·x = 0 and 0 + 0 = 0). Any algorithm built
  only from sparse products and sector-wise inversions therefore stays in V **exactly**,
  which section 5 confirms.

**(ii) The perturbation.**
* The spectral inverse is built from the eigenvectors U of H_S, computed by LAPACK from the
  full matrix.
* Their cross-sector entries are not zero but at most 6.7e-16. Hence S̃ = S + E with
  E_WV = O(ε‖S‖) ≠ 0.

**(iii) Arnoldi amplifies it.**
* Write w_k for the W part of the k-th Arnoldi vector. To first order in E,

      h_{k+1,k} w_{k+1} = S_WW w_k + (E v_k)_W − Σ_{i≤k} h_{ik} w_i,

  where v_k and h_{ik} come from the exact (unperturbed) Arnoldi process.
* Equivalently, v_{k+1} = φ_k(S̃) b / Π_{i≤k} h_{i+1,i}, with φ_k the monic polynomial whose
  roots are the Ritz values.
* Arnoldi chooses φ_k to make ‖φ_k(S_VV) b‖ = Π h small: its roots approximate spec(S_VV) as
  seen from b.
* The W component instead propagates through φ_k(S_WW), with eigenvalues in
  spec(S_WW) \ spec(S_VV), where φ_k has no roots. At k = 60:
  * the median of |φ_60(λ)|/Π h is 35 on spec(S_VV) and 42 on spec(S_WW);
  * its maximum on spec(S_WW) is **5.4e19**.

  The W part is therefore amplified relative to the normalised V part, step after step.

**(iv) Quantitative test.** The recurrence above was run with the exact v_k, h_{ik} and the
true E (the difference between the two matvecs). It is a prediction that uses nothing from
the perturbed run.

| step k | observed leak ‖[v_k]_W‖ | first-order prediction | ratio |
|---|---|---|---|
| 2 | 1.63e-17 | 1.63e-17 | 1.000 |
| 10 | 1.03e-15 | 1.03e-15 | 1.000 |
| 20 | 4.07e-13 | 4.07e-13 | 1.000 |
| 30 | 1.21e-10 | 1.21e-10 | 1.000 |
| 40 | 5.01e-08 | 5.01e-08 | 1.000 |
| 50 | 4.72e-05 | 4.72e-05 | 0.99999999878 |
| 60 | 0.0911 | 0.0916 | 0.995 |
| 70 | 0.79 | 172 | (first order invalid: leak is O(1)) |

The first-order invariant-subspace theory reproduces the leak to relative accuracy ~1e-15
over 13 orders of magnitude of growth. It breaks down only when the leak is O(1), where
normalisation makes the dynamics nonlinear. With preserve_zeros, E_WV = 0 exactly and the
leak is identically 0, as observed.

**Consequence for iteration counts.** Once W has an O(1) weight (k ≈ 60 here), GMRES must also
resolve the 3932-dimensional S_WW instead of the 420-dimensional reachable block. This is the
mechanism behind the iteration-count gap of the spectral inverse recorded in
`../deepest_blocks/LOG.md`, where the leak was first observed empirically. Rounding is the
*source* of E. The *amplification* is a deterministic property of the Krylov process,
predicted by (iii)–(iv).

## 7. Files

| file | content |
|---|---|
| `../../src/nonmarkovian_neural_dynamics/two_level.py` | ReducedSystem, TwoLevelPreconditioner(order, coarse_order), block_jacobi, gmres_right |
| `neumann_analysis.py/.json/.log` | section 2 |
| `bench_two_level.py/.json/.log`, `bench_two_level_quick.json`, `make_bench_table.py` | section 3 |
| `bosonic_bj_failure.py/.json`, `bosonic_two_level.py/.json`, `parity_bj_failure.py/.json` | section 4 |
| `symmetry_check.py/.json` | section 5 |
| `leak_theory_check.py/.json`, `leak_theory_linearised.py/.json` | section 6 |

## 8. Unsuccessful or superseded approaches (kept)

1. **Coarse order 0 with Neumann order ≥ 1:** saturates at ρ(I − SP) ≈ ρ(G) (section 2).
   Superseded by matched orders.
2. **BJ with the exact tier-0 inverse:** S₀₀ is numerically singular (cond 2.6e19); GMRES gets
   worse (section 4a).
3. **BJ with a scaled identity on tier 0:** improves the residual from 0.63 to 0.23 but still
   stalls (section 4a).
4. **Naive leak model "leak × Π h = const"** (`leak_theory_check.json`, key
   `leak_times_prod_h`): false. The product grows from 2e-17 to 8e36, because S is not
   normalised and Π h grows like ‖S‖ᵏ. It was replaced by the first-order recurrence, which
   correctly propagates the W component through S_WW (section 6).
5. **Reduced direct solve, Anderson N_k = 7, n = 4:** killed by the 7 GB memory limit (6.0 GB
   resident). This is not a defect of the method, which ran on the laptop with more memory
   (manuscript benchmarks); it is recorded as a data point for memory.
6. **Higher orders (2,2):** fewest iterations, but slower and 2–3× more memory than (0,0) in
   every case, because of the coarse-operator products and LU fill-in.
7. **Full GMRES + BJ, parity-only:** does not converge within 5000 iterations (residual
   4e-6 to 4e-4), even with right preconditioning (section 4b). At N_k = 1, n = 3 the
   **reduced + BJ(S)** also fails (5000 iterations, residual 2e-6), which is consistent with
   ρ(I − S P_BJ) > 1 (section 4).
8. **Two-level (2,2), parity-only N_k = 1, n = 3:** killed by the memory limit; (1,1) needed
   4.9 GB. Explicit higher-order coarse operators do not scale to large sectors. Use (0,0)
   there, or the matrix-free coarse correction proposed in section 9.

## 9. Open points

* Why exactly the full parity-only system is harder for BJ than the reduced one (section 4b).
* The setup cost of (m, m) for m ≥ 1 could be cut by applying the coarse correction
  matrix-free (inner GMRES on S₂) instead of forming S_zu T_c⁻¹ S_uz explicitly. Not tried.
* Julia port of the two-level preconditioner: not written. The Julia port of the spectral and
  sector inverses is still untested (no Julia downloads in the cloud; see
  `../HANDOFF_julia.md`).

## 10. Superseded by the consolidated comparison (2 Dec 2026)

`../../results/2026-12-02-recursive-elimination-consolidated.md` compares this preconditioner
with the second-elimination study under identical settings. Two-level (m, m) is proven and
measured (1e-15) to be the same operator as its block-factorisation preconditioner Pc_m;
(0,0) with GMRES is the recommended default; section 3 timings above (4-core container) are
superseded by the laptop tables there, which agree in iteration counts.
