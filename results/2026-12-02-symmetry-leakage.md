# Symmetry leakage in GMRES: investigation notes (2 Dec 2026)

Branch `experimental/spectral-blocks`. The manuscript has not been modified. Drafts are in `paper/drafts/`:
`symmetry_leakage_main.tex` (main-text subsection and figure), `symmetry_leakage_appendix.tex`
(self-contained appendix), `symmetry_leakage_bib.tex` (new bibitems), `symmetry_leakage_preview.pdf`
(both drafts compiled standalone), `plot_symmetry_leakage.py` → `symmetry_leakage.pdf`.

## 1. Literature: what is established, and what is ours

All references below were checked online (publisher, ETNA or arXiv pages) on 2 Dec 2026.

| Topic | Reference | Relevance |
|---|---|---|
| Finite-precision Lanczos: loss of orthogonality tied to Ritz convergence | Paige, LAA 34, 235 (1980) | Classic amplification of rounding in directions the Krylov process has resolved |
| Perturbed Lanczos recurrences, characteristic polynomials of trailing blocks | Greenbaum, LAA 113, 7 (1989); Greenbaum & Strakoš, SIMAX 13, 121 (1992) | Same algebraic form as our closed formula (Prop. 2) |
| Review | Meurant & Strakoš, Acta Numer. 15, 471 (2006) | Standard reference |
| MGS-GMRES backward stable despite loss of orthogonality | Paige, Rozložník & Strakoš, SIMAX 28, 264 (2006) | Why orthogonalisation rounding is normally harmless for the residual |
| Inexact matrix–vector products in Krylov methods | Simoncini & Szyld, SISC 25, 454 (2003); van den Eshof & Sleijpen, SIMAX 26, 125 (2004) | General framework for ΔA; considers attainable residual and relaxation, not invariant subspaces |
| Invariant-subspace perturbation | Stewart, SIAM Rev. 15, 727 (1973) | The *solution* leaves the sector only at O(‖QΔAP‖/sep) |
| Exact Lanczos/Arnoldi in IEEE arithmetic from zero structure | Šimonová & Tichý, ETNA 55, 547 (2022) | Closest to our "coordinate sectors are preserved exactly in floating point" observation |
| **Escape of finite-precision Lanczos vectors from the exact Krylov space / symmetry sector** | Eckseler, Pieper & Schnack, PRE 112, 025306 (2025) | **Closest prior art.** Physics setting (operator Lanczos, Krylov complexity). Escaped components grow exponentially; reorthogonalisation does not remove them; remedy: work in the smallest symmetry sector. No GMRES and no iteration counts |
| Intrinsic zeros of ADOs | Hou et al., JCP 142, 104112 (2015) (already cited) | Prior art for restricting the HEOM to the neutral sector |

**Established:** amplification of rounding-level components by Krylov processes; escape from invariant
subspaces/symmetry sectors (Lanczos); symmetry-adapted representations as the remedy; inexact-matvec theory.

**Ours (modest):** (i) in the HEOM, the physical stationary problem lives in a coordinate-aligned charge sector,
which floating-point Arnoldi with sparse operators preserves *exactly*; (ii) leakage is therefore caused by an
exactly-equivalent operator implementation (the spectral D⁻¹), not by orthogonalisation; (iii) its cost appears as extra
GMRES iterations at unchanged accuracy, depends on how much the complementary spectrum differs from the physical
one, and survives restarts; (iv) a cheap zero-restoring mask removes it completely.

## 2. Derivation: status

The recurrence ℓ_{j+1} = [A_Q ℓ_j + QΔA v_j − Σ h_ij ℓ_i]/h_{j+1,j} is correct as stated, under the
assumption **QAP = 0** (range P invariant) and Pb = b. PAQ = 0 is not needed (it does hold in the HEOM).
It was checked three ways:
* algebraically (appendix, Eq. app-rec);
* in 60-digit arithmetic on random matrices (`verify_leakage_theory.json`): recurrence 3e-61, closed form 2e-60,
  Duhamel identity 3e-61, bound holds (1–17× above actual), projection → leakage exactly 0, solution-preservation
  statements hold, counterexample when QAP ≠ 0 changes the solution by 144 %;
* in the double-precision HEOM GMRES runs: relative error ≤ 5e-15 at every step (`leakage_diagnostics_*.json`).

Operator perturbation vs floating-point orthogonalisation: for a general P the Gram–Schmidt and matvec rounding
enter exactly like injections (O(u) per step). For the HEOM's coordinate sector and zero-preserving sparse operators, IEEE
arithmetic keeps the out-of-sector entries exactly zero, so orthogonalisation contributes nothing (observed:
leakage identically 0 for dense/sector and for spectral+zeros).

Bound: a closed form (Prop. 2: injections filtered by characteristic polynomials of trailing Hessenberg blocks
divided by products of h) and a crude geometric bound follow. The bound is valid but not quantitatively useful. The
useful statements are the exact one-step identities: absolute growth = (‖Qw‖/‖ℓ‖)/h, and relative growth =
(‖Qw‖/‖Qv‖)/(‖Pw‖/‖Pv‖), in which h cancels.

## 3. Numerical results (validated MGS-GMRES, zero initial guess, rtol 1e-12, true residual)

Spinful double dot, N_k = 1.

| case | sector / reduced | unrestarted: sparse / spectral / spectral+zeros | leak > 1e-12 at step | leak > 0.5 at step |
|---|---|---|---|---|
| number-conserving, n = 2 | 420 / 4,352 | 194 / 254 / 194 | 22 | 63 |
| number-conserving, n = 3 | 2,740 / 35,072 | 374 / 434 / 374 | 75 | 144 |
| parity only, n = 2 | 2,176 / 4,352 | 426 / 480 / 425 | 88 | 168 |

Restarted (`restart_length_test.json`), sparse / spectral / spectral+zeros:
number-conserving GMRES(30) 559/933/559, (50) 428/688/428, (60) 402/622/401, (80) 369/554/368, (100) 322/526/322,
(150) 262/420/262; parity-only (100) 683/685/683, (150) 631/635/632, (200) 596/624/595, (300) 544/568/544.

What explains the amplification (number-conserving, n = 2):
* **Not small normalisation coefficients**: h_{j+1,j} ≥ 0.78, geometric mean 2.8 in the growth phase.
* **Repeated propagation through Q**: per-step gain ‖Qw_j‖/‖Qv_j‖ ≈ 5.2 (geometric mean) against h ≈ 2.8 →
  predicted 1.86 per step, observed 1.87. Orthogonalisation removes the resolved in-sector directions (‖S v_j‖ ≈ 5.7
  vs h ≈ 2.8) but almost nothing from the leakage.
* **Source**: the injection (median 5.5e-17 per matvec) matters only at the start. By linearity of the recurrence,
  injections in steps 0–9 account for the leakage at every later step to a relative 4e-4.
* Small h would amplify further (shown in the 60-digit toy: once the Krylov space exhausts the invariant subspace,
  h ≈ 1e-14 and the next vector is pure leakage), but this is not what happens in the HEOM runs.

Restarts (`restart_carryover.json`): a restart does not reset the leakage. With GMRES(30), the out-of-sector
fraction of the restart residual is 3e-11 after cycle 1, 1e-3 after cycle 2 and ~0.1–0.2 afterwards. This is why
my earlier prediction (no penalty when m is below the ~60-step onset) was **falsified**.

Why parity-only barely suffers (`sector_spectra.json`): eigenvalues of S on the complementary sector lie within
2.4 % (relative to the spectral radius) of those of the physical sector, and ρ_Q < ρ_P. For the number-conserving model, they reach 21 %
away and ρ_Q > ρ_P. This is consistent with "leakage costs iterations only if the complementary spectrum adds
something GMRES must resolve". It is supporting evidence, not a proof.

Sector identification (`charge_sectors_check.json`): the structurally reachable set equals the spin-resolved charge-
neutral sector exactly at n = 2 and n = 3 (with exponent type '+' carrying −1).

## Files

`experiments/deepest_blocks/`: `leakage_diagnostics.py` (+ `_number`, `_number3`, `_parity` .json/.npz),
`verify_leakage_theory.py/json`, `charge_sectors_check.py/json`, `restart_length_test.py/json`,
`restart_carryover.py/json`, `sector_spectra.py/json`. (`_H_*.npy` are scratch Hessenberg matrices, not needed.)
