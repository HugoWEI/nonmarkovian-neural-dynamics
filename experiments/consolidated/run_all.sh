#!/usr/bin/env bash
# Reproduces results/*_laptop*.json (same commands also work in PowerShell, one per window).
# The six cases are independent; they were run concurrently, one process each.
# Single BLAS thread is set by the script itself.  Expect ~45 min for parity:1:3 (all methods),
# ~10 min per bosonic case, < 5 min for the others.
set -u
cd "$(dirname "$0")"
for c in parity:1:2 parity:1:3 bosonic:0.1:5 bosonic:0.5:5 anderson:5:4 anderson:7:4; do
  python3 -u bench_consolidated.py "$c" --repeats 3 --tag _laptop
done
# parity n = 3: repeats of the competitive methods only (orders 2 take >= 6 min each)
python3 -u bench_consolidated.py parity:1:3 --repeats 3 --tag _laptop_fast \
  --methods "two-level (0,0);R2 refine m=0;two-level (1,1);R2 refine m=1"
python3 make_table.py > results/TABLE.md
python3 reproducibility_check.py
