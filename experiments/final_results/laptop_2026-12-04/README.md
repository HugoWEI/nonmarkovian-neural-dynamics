# Final benchmark runs, laptop, 4 December 2026

Intel i7-13650HX (14 cores, 20 threads), 16 GB RAM; WSL Ubuntu with 15 GiB visible.
Python 3.14.4, NumPy 2.5.3, SciPy 1.18.1, QuTiP 5.3.1 (venv of setup_wsl.sh); Julia 1.13.4
on Windows (HierarchicalEOM 2.17). Commit 3cf9a10 (368eb25 for the QuTiP and thread steps).
`ENVIRONMENT_1517.txt` and `ENVIRONMENT_1518.txt` report "1 cores" for the first two groups: `nproc` honoured
OMP_NUM_THREADS=1 (fixed in 368eb25); the machine had all 20 threads throughout.

Run with `experiments/final_runs.sh` in three groups:
- concurrently (15:17-15:30): `hq2` (2 runs at a time), `robust` (4 at a time),
  `sweeps chain vib` (one at a time); every timing of this group was taken with other runs
  on the machine;
- alone (15:30-15:58): `qutip` (SciPy SuperLU, 6 GB cap), `threads`;
- Julia on Windows, alone (16:06-16:12): `julia_windows.txt` (bench_restricted.jl,
  bench_neumann.jl, one thread).

Files: TABLE_t1_j2.md, hq2_t1_j2.jsonl, ours_t1_j2.jsonl (HEOM-QUICK2 comparison, 3 repeats);
ROBUST_5_4.md, robust_5_4.jsonl (robustness grid; the .jsonl also holds earlier runs of the
twolevel0 and redbj methods appended by run_robust.sh, the "compressed" rows are from this
run); sweeps.log, bias_sweep_3_{4,5}.json; chain.jsonl; vib_*.json, vib.log; vs_qutip.jsonl,
TABLE_vs_qutip.txt; threads.jsonl, TABLE_threads.md; julia_windows.txt. Accuracy against a
converged reference: ../../heom_quick2_comparison/reference_nup.jsonl and
compare_accuracy.py. Figure paper/vibrational_transport.pdf was made from vib_iv_g*.json.
