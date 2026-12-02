# Recursive elimination: consolidation of the two investigations (2 Dec 2026)

Branch `experimental/spectral-blocks`. The manuscript is not modified. Code:
`src/nonmarkovian_neural_dynamics/two_level.py`, `experiments/consolidated/`.

Sources reconciled:
* **Two-level study** — `experiments/two_level/LOG.md` (commit 54b1419): two-level GMRES
  preconditioner, orders (m, c); resolution of the block-Jacobi failures; leakage theory §6.
* **Second-elimination study** — report §11 and draft appendix A.5 / Prop. B.1 of the
  convergence-bound investigation. Its code (`second_elim.py`, `bench_second.py`) was never
  pushed; the method is re-implemented here from its written definitions (below) and
  checked against its reported contraction factors.
* **Symmetry-leakage study** — `results/2026-12-02-symmetry-leakage.md`, `paper/drafts/` (82d087c).

## 1. Why the two studies seemed to disagree

| | two-level study | second-elimination study |
|---|---|---|
| headline | two-level (0,0) fastest everywhere; BJ fails on parity-only/bosonic | R2 (m = 1) + refinement ≈ BJ GMRES in time, 2× memory; "no speed-up" |
| methods actually compared | GMRES with (0,0), (1,1), (2,2) | refinement with m = 0, 1, 3; GMRES with Pc_m mentioned (3–5 its) |
| baseline | reduced GMRES + BJ(S) **and** full + BJ, right prec. | "existing block-Jacobi GMRES" |
| models | Anderson, number-cons./parity-only double dot, bosonic chain | Anderson incl. two-lead transport, T/Γ = 0.3 only (fermionic) |
| machine | 4 cores, 7 GB, 1 BLAS thread | 2 cores, 7 GB, 1 BLAS thread, medians of 3 |
| trace condition | row 0 **replaced** by the trace functional | trace functional **added** to row 0 (E = e₀τᵀ) |

The headlines are not contradictory once orders are matched: the second-elimination study
compared its **m = 1** variant (= two-level (1,1), which the two-level study also found slower
than BJ-level timings at 207k: 0.77 s vs 0.65 s) against BJ, on fermionic models only, where BJ
happens to converge. The two-level study's winner, (0,0), was never run in the second study,
and the second study never ran the bosonic or parity-only models, where BJ fails.

## 2. Mathematical equivalence (`equivalence_check.py/.json`)

Notation map (the two codes use different letters for the same objects):

| object | two-level study | second-elimination study | proposed common notation |
|---|---|---|---|
| single-tier reduction (with trace) | S | S_E | S |
| unknowns: tiers 0..n−2 / tier n−1 | z / u | z / v | z / u |
| blocks of S | S_zz, S_zu, S_uz, T | A₂ (+E), B₂, C₂, T | S_zz, S_zu, S_uz, T |
| block-diagonal / off-diagonal of T | T_d / T_off | T_d / T_off | T_d / T_off |
| Jacobi iteration matrix | G = −T_d⁻¹T_off | J = −T_d⁻¹T_off | J (G clashes with Green's functions) |
| Neumann approximation of T⁻¹ | T_m⁻¹ = Σ_{k≤m} Gᵏ T_d⁻¹ | P_m = Σ_{l≤m} Jˡ T_d⁻¹ | P_m |
| coarse operator | S₂ = S_zz − S_zu T_c⁻¹ S_uz (order c) | M_m = A₂ + E − B₂P_mC₂ | M_m |
| preconditioner | P (two-level, (m, c)) | 𝒫_m (block factorisation) | 𝒫_m (requires c = m) |
| outer solver | right-preconditioned GMRES | residual correction ("R2 refine") or GMRES | either |

**Result.** For c = m the two preconditioners are the same operator. Algebraically,
two-level computes u₁ = P_m r_u, z = M_m⁻¹(r_z − S_zu u₁), u = u₁ − P_m S_uz z
= P_m(r_u − S_uz z), which is 𝒫_m line by line. Numerically (independent dense implementation
of 𝒫_m from the second study's definitions vs. `TwoLevelPreconditioner(m, m)`), relative
differences on random vectors are 8×10⁻¹⁶–2.6×10⁻¹⁴ for m = 0, 1, 2 on four models
(Anderson N_k = 2, 3, n = 3; parity-only double dot n = 2; bosonic chain n = 3), under both
trace conventions. The second study's convergence criterion is confirmed independently:
ρ(I − 𝒫_m S) = ρ((I + K_m)J^{m+1}) to 12–14 digits in all 24 (case, convention, m) combinations.

Consequences:
* "Approximate second elimination + residual correction" and "two-level (m, m) GMRES" differ
  **only in the outer iteration** (Richardson vs. GMRES). The one-shot second elimination is
  the first Richardson step x₁ = 𝒫_m e₀.
* The two-level study's (m, 0) variants (Neumann order ≠ coarse order) have no counterpart in
  the second study; they saturate at ρ ≈ ρ(J) (two-level LOG §2, §8.1) and are dropped.
* Trace convention: replacing or adding the trace functional gives the same ρ(I − 𝒫_m S),
  GMRES iteration counts and refinement step counts in every case tested. It is immaterial;
  this report uses "replace" (the existing `ReducedSystem` default).
* Right-preconditioned GMRES minimises the residual over the same Krylov space in which
  refinement takes fixed steps, so at equal cost per step it needs at most as many iterations
  (up to restarts). Measured: equal or one fewer when ρ(I − 𝒫S) ≲ 0.12 (Anderson 6 vs 7,
  parity 8 vs 8, 10 vs 10), clearly fewer when ρ is larger (bosonic λ = 0.5, n = 3: 16 vs 25 at
  m = 0; n = 5, m = 1: 8 vs 9).

## 3. Controlled benchmark (`bench_consolidated.py`, tables in `results/TABLE.md`)

**Identical for every method:** generator assembled once per case; trace row replaces row 0;
no restriction to the reachable subspace, every block inverse the zero-preserving
`SectorBlockInverse`; stop at ‖b − Sx‖₂ ≤ 10⁻¹² (‖b‖ = 1); GMRES restart 100, cap 5000
iterations; refinement cap 200 steps; one BLAS thread; a fresh child process per run, timed
from the assembled generator (reduction + preconditioner = setup, then solve); memory = peak
RSS increase of that child (Linux: VmHWM after `clear_refs`; Windows: peak working set minus
start-up RSS); 3 repeats, median, methods interleaved; failed runs not repeated.

**Machine.** All tables: laptop, Windows 11, Intel 20 logical cores, 32 GB, Python 3.14, NumPy
2.5.3, SciPy 1.18.1, QuTiP 5.3.1. Up to six cases ran concurrently, one process each. Within a
case all methods share the same load (interleaved repeats), so comparisons inside a case are
controlled; absolute times carry up to ~2× contention noise. Anderson N_k = 7 was therefore
rerun alone (`anderson_7_4_laptop_solo.json`, repeats within 3 %); its row below is that run.
The concurrent run (`anderson_7_4_laptop.json`) gives the same ranking with (0,0) 2.0× faster
than reduced + BJ(S), the larger ratio being contention. Cloud runs of parity n = 2 and both bosonic cases (Linux, 2 cores, sequential,
`results/cloud/`) agree within ~30 % in time and exactly in everything else (§4).
Parity n = 3: one full repeat (`parity_1_3_laptop.json`), then three repeats of the four
competitive methods (`parity_1_3_laptop_fast.json`); orders 2 were not repeated (≥ 6 min each).

Medians; "fail" = not converged in 5000 GMRES iterations.

| case (unknowns) | full + BJ | reduced + BJ(S) | **two-level (0,0)** | **R2 m=0** | (1,1) / R2 m=1 | (2,2) / R2 m=2 |
|---|---|---|---|---|---|---|
| parity-only N_k=1 n=2 (35k) | fail (res 4e-6), 100 s | 472 its, 4.8 s, 252 MB | 10 its, **0.47 s**, 252 MB | 10, **0.47 s**, 252 MB | 5, 1.25 / 1.27 s, 297 MB | 4, 3.3 / 3.2 s, 298 MB |
| parity-only N_k=1 n=3 (178k) | fail (4.8e-6), 528 s | fail (2.2e-6), 223 s | 8 its, **9.1 s**, 1.9 GB | 8, **9.0 s**, 1.9 GB | 4, 76 / 77 s, 4.7 GB | 3, 365 / 365 s, 7.0 GB |
| bosonic λ=0.1 n=5 (32k) | fail (0.05), 184 s | fail (0.05), 75 s | 7 its, **37 s**, 1.5 GB | 7, **38 s**, 1.5 GB | 4, 98 / 98 s, 2.7 GB | 3, 175 / 180 s, 3.5 GB |
| bosonic λ=0.5 n=5 (32k) | fail (0.23), 182 s | fail (0.23), 76 s | 15 its, **40 s**, 1.5 GB | 15, **41 s**, 1.5 GB | 8/9, 126 / 121 s, 2.9 GB | 6, 216 / 210 s, 3.8 GB |
| Anderson N_k=5 n=4 (207k) | 40 its, 1.90 s, 203 MB | 38 its, 0.55 s, 138 MB | 6 its, **0.39 s**, 154 MB | 7, **0.37 s**, 152 MB | 4, 0.56 / 0.50 s, 232 MB | 3, 1.02 / 0.99 s, 472 MB |
| Anderson N_k=7 n=4 (663k), run alone | 41 its, 5.8 s, 657 MB | 39 its, 1.71 s, 424 MB | 6 its, **1.17 s**, 467 MB | 7, **1.17 s**, 467 MB | 4, 1.71 / 1.62 s, 733 MB | 3, 3.74 / 3.65 s, 1.77 GB |

**Accuracy.** Every converged run reaches a full-hierarchy ‖Ly‖_∞ of 1.3×10⁻¹⁶–1.5×10⁻¹³ and
agrees with the most accurate run of its case to ≤ 4.5×10⁻¹² in every ADO (≤ 7×10⁻¹³ for
orders 1–2), i.e. at the solver tolerance. The failed block-Jacobi runs are off by 3×10⁻⁵
(parity n = 2) to 0.9 (bosonic) in ρ₀.

**Findings.**
1. **Order 0 wins on total time in every case**: 1.4× (Anderson N_k = 5) to 1.5× (N_k = 7, run alone)
   faster than reduced + BJ(S), 10× on parity n = 2, and it converges where block Jacobi fails
   (parity n = 3, both bosonic chains). Memory: +10–12 % vs reduced + BJ(S) on Anderson, equal
   on parity n = 2; below the failing BJ runs on parity n = 3.
2. **Higher orders never pay.** They save 1–9 iterations, but the solve is already ≤ 2.6 s;
   the explicit coarse operator M_m (products with T_off through near-dense sector inverses)
   and its LU dominate. Setup grows 1.4–5× (Anderson) to 8–50× (parity n = 3); memory 1.2–3.8×.
3. **GMRES vs refinement at order 0: same cost** (identical setup; refinement saves Arnoldi
   work per step, GMRES saves steps). Total times within 4 % in every case.
4. **Bosonic setup is the remaining cost driver**: (0,0) spends ~36 s of 37 s in setup; the
   coarse LU has 3.2×10⁷ nonzeros for the 8960-dimensional M₀ (d = 16, one 256-dimensional
   sector), i.e. it is 40 % dense (4.4–5.0×10⁷ at orders 1–2). Not pursued here (no new directions); recorded as the limitation.
5. **Why the second-elimination study saw "no speed-up".** It benchmarked m = 1 only, on
   fermionic models. Here m = 1 vs reduced + BJ(S) is 0.50 vs 0.55 s (N_k = 5) and 1.62 vs
   1.71 s (N_k = 7) with 1.7× memory: consistent with its "about the same time, 2× memory".
   Its BJ timing (0.44 s, 187 MB, 38 its at N_k = 5) matches this table's 0.55 s, 138 MB, 38 its
   within machine differences.

### Recommended default

**Two-level preconditioner of order (0,0) inside right-preconditioned GMRES** (restart 100) on
the exactly reduced system. Reasons: fastest or tied-fastest in all six cases; the only cheap
method robust on the bosonic and parity-only models; memory close to block Jacobi; residual
of the exact equations minimised directly. GMRES rather than refinement because it never needs
more steps and needs fewer when ρ(I − 𝒫S) is large; refinement (R2 m = 0) is an equivalent,
simpler alternative whose first correction ‖δ₁‖ gives the a-posteriori error estimate of the
second-elimination study. Orders ≥ 1 are not recommended with an explicitly formed coarse
operator. Ordinary block Jacobi should not be the default: its tier-0 block makes
ρ(I − S P_BJ) ≈ 1 + ‖L_S‖ > 1 (two-level LOG §4), so its convergence is model-dependent.

## 4. Reproducibility (`reproducibility_check.py/.json`)

The three cases run on both machines (cloud Linux 2-core sequential; laptop Windows 20-core,
concurrent) give **identical iteration counts and bit-identical full-hierarchy residuals for
all 24 (case, method) pairs**, failures included, and the same convergence decisions. Repeat-
to-repeat iteration counts and residuals are identical on each machine. Timings vary
(contention); conclusions use ratios within a case. The 663k Anderson case was rerun alone: identical iterations and residuals, times within
3 % between repeats; use that run for any absolute numbers.

## 5. The two symmetry-leakage analyses

Sources: two-level LOG §5–6 (`leak_theory_check`, `leak_theory_linearised`, `symmetry_check`)
and `results/2026-12-02-symmetry-leakage.md` + `paper/drafts/symmetry_leakage_*.tex`.

| | two-level LOG §6 | symmetry-leakage study | common notation |
|---|---|---|---|
| invariant / complementary subspace | V / W (reachable from e₀) | range P / range Q | V, W; projectors Π_V, Π_W (P is the preconditioner) |
| invariance | S_WV = 0 (block lower-triangular) | QAP = 0 | S_WV = 0 |
| perturbation | E (spectral D⁻¹ minus sector D⁻¹) | ΔA | ΔS (E is the trace functional) |
| recurrence | h_{k+1,k} w_{k+1} = S_WW w_k + (E v_k)_W − Σ h_ik w_i | ℓ_{j+1} = [A_Q ℓ_j + QΔA v_j − Σ h_ij ℓ_i]/h_{j+1,j} | identical (A_Q ≡ S_WW) |

**They agree** and are complementary:
* Same recurrence, same assumption (only S_WV = 0 needed), same model (spinful double dot,
  number-conserving, N_k = 1, n = 2, |V| = 420 of 4352), same onset (leak O(10⁻¹) at step
  ≈ 60, O(1) at 63–70).
* The leakage study verifies the recurrence as an **exact identity** using the perturbed run's
  own v_j, h_ij (rel. error ≤ 5×10⁻¹⁵) and in 60-digit arithmetic; the two-level study uses
  it as a **first-order prediction** from the unperturbed Arnoldi data (rel. error ~10⁻¹⁵ until
  the leak is O(1), then invalid). The appendix should state the exact identity and mention the
  first-order prediction as a check.
* Mechanism: two-level phrases it through the Arnoldi polynomial (|φ_k|/Πh up to 5.4×10¹⁹ on
  spec(S_WW)); the leakage study through per-step gains (‖Qw‖/‖Qv‖ ≈ 5.2 vs h ≈ 2.8 → 1.86 per
  step, observed 1.87) and shows h is **not** small. These are the same statement (v_{k+1} =
  φ_k(S)b/Πh); the per-step form is the one to print because it rules out the small-h
  explanation. The two-level phrase "Arnoldi amplifies" should not suggest small h.
* Scope additions to keep: restarts do not reset the leak and parity-only barely suffers (leakage
  study); every component of the two-level preconditioner, SuperLU coarse solve included, leaves
  exactly 0 on W (two-level §5).
* **Important separation:** the block-Jacobi failures on parity-only and bosonic models are
  **not** leakage (all runs use zero-preserving inverses; leak is exactly 0). They come from the
  tier-0 block (two-level LOG §4). The manuscript text must not merge the two stories.
* Remaining numerical discrepancy: none found. Different quoted magnitudes measure different
  things (two-level: largest cross-sector eigenvector entry 6.7×10⁻¹⁶; leakage study: median
  injection per matvec 5.5×10⁻¹⁷).

## 6. Status of earlier claims

| claim | source | status after consolidation |
|---|---|---|
| two-level (0,0) fastest | two-level §3 | **confirmed** (6/6 cases, tied with R2 m=0) |
| R2 (m=1) ≈ BJ time, ~2× memory, no speed-up | second-elim. §11 | **confirmed for m = 1**; superseded as a conclusion about the method, since m = 0 is faster |
| Pc_m exact inverse of S with T → P_m⁻¹; contraction = ρ((I+K_m)J^{m+1}) | second-elim. Prop. B.1 | **confirmed** to 12–14 digits, 24 combinations |
| Tr ρ₀ = 1 exactly at every refinement step | second-elim. | consistent (|Tr ρ₀ − 1| ≤ 4×10⁻¹⁴ in every converged run here, trace-row convention) |
| BJ fails because of the tier-0 block | two-level §4 | consistent: fails on all four bosonic/parity runs at n=3,5; converges on Anderson |
| higher orders not worth it | two-level §3 | **confirmed**, stronger: 7–46× slower in total at parity n = 3 |
| exact second Schur complement impractical | second-elim., LOG §5 | not re-tested (outside the requested comparison) |

## 7. Files

| file | content |
|---|---|
| `src/nonmarkovian_neural_dynamics/two_level.py` | `ReducedSystem(trace_mode=)`, `TwoLevelPreconditioner`, `residual_correction`, `block_jacobi`, `gmres_right` |
| `experiments/consolidated/equivalence_check.py/.json/.log` | §2 |
| `experiments/consolidated/bench_consolidated.py`, `common.py`, `make_table.py`, `run_all.sh` | §3 harness |
| `experiments/consolidated/results/*_laptop*.json`, `results/TABLE.md` | §3 data (laptop; `anderson_7_4_laptop_solo.json` = quiet-machine rerun) |
| `experiments/consolidated/results/cloud/` | cloud runs (bosonic λ=0.5 has 2 of 3 repeats for R2 m=2; stopped) |
| `experiments/consolidated/reproducibility_check.py/.json` | §4 |

Reproduce: `cd experiments/consolidated; python -u bench_consolidated.py CASE --repeats 3 --tag _x`
(cases: `parity:1:2 parity:1:3 bosonic:0.1:5 bosonic:0.5:5 anderson:5:4 anderson:7:4`), then
`python make_table.py`. Allow ~45 min for parity n = 3 with all methods, ~10 min per bosonic case.

