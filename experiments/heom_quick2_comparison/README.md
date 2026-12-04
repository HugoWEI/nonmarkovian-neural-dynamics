# HEOM-QUICK2 vs two-level GMRES (Anderson model)

Same model, bath and truncation in both codes. The model is U=1, ε=−0.5, Γ=0.1, W=5,
kT=0.03, μ=0.05 meV, with Nk Padé poles plus one Lorentzian pole, at tier depth n.
The bath coefficients are identical to QuTiP's, and ⟨n↑⟩ agrees to ≤3e-12.

- `setup_wsl.sh`: one-time setup in WSL Ubuntu. Installs gfortran and a Python virtual
  environment (QuTiP 5.3.1, MKL 2024.2). Builds HEOM-QUICK2 at commit 45f92ac with
  gfortran + MKL; `patch_gfortran.py` makes portability-only edits.
- `run_all.sh`: runs the speed comparison in parallel. It uses the `JOBS`, `THREADS`,
  `REPEATS` and `CASES` environment variables, and writes `results_laptop/` plus a
  Markdown table.
- `run_hq2.py` / `run_ours.py`: one run each, in a fresh process. They record
  end-to-end time, solver time, peak RSS, iterations, residual and ⟨n↑⟩.
- `results_cloud/`: first single-thread pass on a 2-core cloud Xeon (one run each).

HEOM-QUICK2 settings:
- `methodss=2` is TFQMR (no preconditioner); `methodss=4` is Jacobi.
- `lsparse=T` and `psdjob=T`; `crit=1e-10`. Its residual is the 2-norm of its
  compressed real system, with ‖b‖=1.
- `ltrun_der=T` (`tfqmr_der` in the scripts) is the exact deepest-tier elimination.
  It is the same Schur complement as ours, but slower in their code.

## Heat bath (bosonic environment): HEOM-QUICK2 gives no stationary reference

`heat_bath.py` reproduces HEOM-QUICK2's Drude heat bath (`$heat_bath`, itype_hb=1, coupling
to n_up + n_dn) as exponents for our solver; the coefficients and rates agree with the table
that HEOM-QUICK2 prints to all printed digits. Its equations keep one bosonic excitation on
top of the full fermionic hierarchy (its changelog: "complete second-order perturbative
level"), which is our `max_depth_f = N`, `max_depth_b = 1`. `run_hb.py` runs both sides.

Findings with commit 45f92ac (cloud, gfortran + MKL, 1 thread; `results_cloud/heat_bath_hq2_vs_ours.jsonl`):
- The heat bath requires `lsparse=F` and TFQMR (`solve_jacobi` stops when `lhb=T`).
- TFQMR does not reduce the residual: at Nk=2, depth 3 it stays at 2.86 for 40,000
  iterations (195 s); at depth 2 likewise (2.69). Ours: 8 iterations, 0.03 s.
- Decisive check, HEOM-QUICK2 alone: with the heat bath switched on at exactly zero coupling
  (Gamma_hb = 0, Nk=2, depth 3), TFQMR does not converge (residual 2.14 -> 3.02 in 3,000
  iterations, n_up = 0.5007), whereas without the heat bath it converges in 200 iterations to
  n_up = 0.4959948 (= ours). The failure is in its heat-bath stationary solve.
- Time propagation (`init=4`) does not call the heat-bath terms (`lhb` appears in `td/`
  only in `resumejob.f90`): it relaxes to the steady state without the bath (n_up equal to
  ours without the bath in all six digits it prints).
- Unrelated to the heat bath: with `lsparse=F` at depth 2 (Nk=2) HEOM-QUICK2 gives
  n_up = 0.478541 against 0.493338 from its own sparse mode and from ours (and QuTiP);
  at depth 3 the dense and sparse modes agree. The paper's comparison uses `lsparse=T`.
