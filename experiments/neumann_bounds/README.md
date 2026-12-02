# Convergence bounds for the inner Neumann approximation (52-case comparison)

The scripts and results behind the comparison of the measured spectral radius
rho(J) of the tier-(n-1) block-Jacobi matrix with its analytic bounds, after exact
elimination of the deepest tier. Here J = -T_d^{-1} T_off, where T is the tier-(n-1)
diagonal block of the reduced operator S = A - B D^{-1} C. The manuscript is not
modified by anything in this folder.

## Rerunning the full 52-case sweep

From this folder (about 2.5 min on one core):

```bash
export OPENBLAS_NUM_THREADS=1
python make_sweep.py                              # writes sweep.json (52 configurations)
python neumann_bounds.py sweep.json sweep_out.json > sweep.log
python cs_bound.py                                # adds the closed-form bound to sweep_out.json (in place)
python validate.py                                # every upper bound >= rho, every lower bound <= rho
python summary_stats.py                           # the counts and median overestimates
python summarise.py sweep_out.json                # per-case table, all levels
```

`cs_bound.py` must run after `neumann_bounds.py`, because `summary_stats.py` reads the
`cauchy_schwarz` field it adds. A fresh rerun of these steps reproduced the committed
`sweep_out.json` exactly: all 3,129 numeric fields are bit-identical (timing fields
excluded).

Versions used: Python 3, QuTiP 5.3.1, NumPy 2.5.3, SciPy 1.18.1.

## Files

| File | What it does |
| --- | --- |
| `make_sweep.py` | Writes `sweep.json`, the 52 configurations: 21 resonant-level cases (temperature and coupling sweeps), 15 cases of the manuscript's one-lead Anderson model (T/Gamma = 30, 3, 0.3), 12 Drude spin-boson cases and 4 underdamped spin-boson cases. |
| `neumann_bounds.py` | Core analysis. Builds each generator with QuTiP's HEOMSolver and forms the exact recursive Schur blocks for every level l = n-1, ..., 1. Measures rho(J) and computes the a-posteriori certificates (exact block Perron root, log-norm margin), the trace lower bounds, and all a-priori bounds: preliminary/uniform, individual rates (row sum and Perron), recursive. Usage: `python neumann_bounds.py sweep.json sweep_out.json`. |
| `cs_bound.py` | Adds the closed-form, rate-weighted (Cauchy-Schwarz) bound "D" at level n-1 to `sweep_out.json`, and asserts that it is >= rho. |
| `validate.py` | Checks every upper bound against rho and every lower bound against rho, at every level of every case: 1,032 checks, 0 violations. |
| `summary_stats.py` | Prints the counts and the median bound/rho over the 52 cases for each bound, plus the trace-lower-bound range and the recursive-bound count. Source of the summary numbers below. |
| `summarise.py` | Prints a per-case table of rho and all bounds, for every level. |
| `table.md` | The 16-row representative table used in the report (generated from `sweep_out.json`). |
| `jacobi_check.py` | Runs the actual Jacobi/Neumann iteration on the tier-(n-1) block and checks that the error contracts at rate rho(J). Usage: `python jacobi_check.py '<model JSON>'`. |
| `diag.py` | Diagnostics of the Schur self-energy per tier-(n-1) ADO: actual norms against their estimates. Usage: `python diag.py <file with a JSON list of models>`. Note: its `Sig` is minus the self-energy, so the column `sig_herm_min` is the most negative eigenvalue of the self-energy's Hermitian part (about -1e-3). It is not the size of that Hermitian part, which is close to the full norm. Reading it as the size caused the "predominantly anti-Hermitian" statement in round 1 of the report, which was later corrected. |
| `diag2.py` | For the ADO with the smallest dissipation, compares each off-diagonal Schur block norm with its product estimate. Usage: `python diag2.py '<model JSON>'`. |
| `sweep.json`, `sweep_out.json`, `sweep.log` | Configurations, full results (rho, certificates and bounds per level; bound "D" added by `cs_bound.py`) and the run log. |

Model parameters follow the report. The resonant level and the Anderson model use
Gamma = 0.1, W = 5 (meV; the Anderson model has eps = -0.5, U = 1, mu = 0.05). The
spin-boson models use Delta = 1, eps = 0, coupling through sigma_z, with N_k = 2 Padé
terms for the Drude bath (cutoff 0.5) and N_k = 1 for the underdamped mode
(omega_0 = 1, gamma = 0.1). Norms are Hilbert-Schmidt-induced. Bosonic generators are
rescaled to the symmetric sqrt(n) form by a per-ADO similarity, which leaves rho
unchanged.

## A-priori bound used for the bosonic (spin-boson) configurations

For the 16 spin-boson configurations, the "preliminary/uniform" column is not the
fermionic formula: that formula (`prelim_kappa`) is computed only for fermionic models.
It is the bosonic analogue `bos_uniform` (`neumann_bounds.py`, function `bounds`, bosonic
branch). With p = n-1, K exponents, kappa^2 = max_k a_k b_k (a_k, b_k the
upward/downward coupling norms in the sqrt(n)-scaled form) and gamma_min = min_k Re gamma_k:

    rho(J) <= kappa^2 sqrt(K (K+p) min(K,p) p) / (n p gamma_min^2 - (K+p) kappa^2),

which applies when the denominator is positive. The bosonic "A"/"B" bounds use the same
individual-rate construction with the occupation factors (m_k+1) (self-energy) and
sqrt((m_k+1) m_k') (couplings). `summary_stats.py` selects `prelim_kappa` when it
exists and otherwise `bos_uniform`.

## Where the summary numbers are computed

The counts 19/36/50/52 (bound below 1, over 52 cases) and the median overestimates
32/6/3.8/3.3 (median of bound/rho over the cases where the bound is finite) are printed
by `summary_stats.py` from `sweep_out.json`. In the report they were first computed by
an unsaved inline snippet; `summary_stats.py` reproduces them exactly:

| Bound | Below 1 | Median bound/rho |
| --- | --- | --- |
| Preliminary/uniform, kappa^2 (bosonic analogue for spin-boson) | 19/52 | 31.9 |
| B: individual rates, Perron | 36/52 | 6.28 |
| C: log-norm margin, Perron | 50/52 | 3.81 |
| Exact block Perron (certificate) | 52/52 | 3.33 |

It also prints the secondary numbers quoted in the report: the closed form is below 1
in 17/52; A (row sum) in 35/52; the trace lower bound lies between 0.18 rho and 0.66 rho;
the recursive bound is below 1 at 15 of 68 deeper levels; and rho ranges from 3.6e-4 to
0.50 over all 120 levels.
