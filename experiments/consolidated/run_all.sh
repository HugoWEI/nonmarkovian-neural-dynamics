#!/usr/bin/env bash
# Full consolidated benchmark (single BLAS thread; ~1-2 h on a 2-core / 7 GB container).
# Order = priority: models where ordinary block Jacobi fails first, then large Anderson models.
set -u
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for c in parity:1:2 bosonic:0.1:5 bosonic:0.5:5 anderson:5:4 parity:1:3 anderson:7:4; do
  python3 -u bench_consolidated.py "$c" --repeats 3 2>&1 | grep -v -i warning
done
python3 make_table.py > results/TABLE.md
