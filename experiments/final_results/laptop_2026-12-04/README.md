# Final benchmark runs, laptop, 4 December 2026

Intel i7-13650HX (14 cores, 20 threads), 32 GB RAM; WSL Ubuntu with 15 GiB visible.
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

## Isolated reruns (16:15-16:25), used in the paper

Because the concurrent group slowed HEOM-QUICK2 much more than our solver (7:5: 35.9 s
against 19.9 s alone), the timing-sensitive runs were repeated one at a time:
- `run_all.sh` with JOBS=1 REPEATS=5: ours (compressed) at 5:4 7:4 9:4 5:5 7:5 and
  HEOM-QUICK2 at 5:5 7:5, merged into ../../heom_quick2_comparison/results_laptop/
  {hq2,ours}_t1_j1.jsonl (HEOM-QUICK2 at depth four and the unrestricted runs are from the
  earlier isolated session) and summarised in results_laptop_summary.json
  (isolated_summary.py), from which Table tab:hq2 and Fig. hq2_comparison are made;
- `final_runs.sh` STEPS="sweeps chain vib" alone: `isolated/` (sweeps, bosonic chain,
  vibrational sweeps and convergence studies, figure).
The QuTiP, thread and Julia runs above were already made alone.
