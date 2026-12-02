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
