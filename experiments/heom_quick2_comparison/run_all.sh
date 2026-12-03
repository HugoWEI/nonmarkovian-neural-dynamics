#!/bin/bash
# Speed comparison HEOM-QUICK2 (TFQMR, Jacobi) vs ours (two-level (0,0), reduced BJ) on the
# Anderson model, both in the same WSL Linux.  Independent runs go in parallel.
#   JOBS     runs at the same time        (default 4)
#   THREADS  threads per run (OpenMP / BLAS) (default 1)
#   REPEATS  repeats per (case, method)   (default 3)
#   OURS_METHODS default "compressed twolevel0 redbj"
#   CASES    default "5:4 7:4 9:4"   (add 7:5 for a big one: ours needs ~6 GB per run)
# Run from the repository root:  bash experiments/heom_quick2_comparison/run_all.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
WORK=$HOME/hq2cmp; PY=$WORK/venv/bin/python; BIN=$WORK/hq2_build/bin/heom_quick2
JOBS=${JOBS:-4}; THREADS=${THREADS:-1}; REPEATS=${REPEATS:-3}; CASES=${CASES:-"5:4 7:4 9:4"}
TAG=t${THREADS}_j${JOBS}
OUT=$HERE/results_laptop; mkdir -p "$OUT"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
SIDES=${SIDES:-"hq2 ours"}
if [[ $SIDES == *hq2* && -f $OUT/hq2_$TAG.jsonl ]]; then mv "$OUT/hq2_$TAG.jsonl" "$OUT/hq2_$TAG.old_$(date +%s).jsonl"; fi
if [[ $SIDES == *ours* && -f $OUT/ours_$TAG.jsonl ]]; then mv "$OUT/ours_$TAG.jsonl" "$OUT/ours_$TAG.old_$(date +%s).jsonl"; fi
jobs_file=$(mktemp)
for r in $(seq "$REPEATS"); do for c in $CASES; do
  [[ $SIDES == *hq2* ]] && for m in tfqmr jacobi; do echo "$PY -I $HERE/run_hq2.py $BIN $OUT/hq2_$TAG.jsonl $c:$m:1e-10" >> "$jobs_file"; done
  [[ $SIDES == *ours* ]] && for m in ${OURS_METHODS:-compressed twolevel0 redbj}; do echo "$PY $HERE/run_ours.py $REPO $OUT/ours_$TAG.jsonl $c:$m" >> "$jobs_file"; done
done; done
echo "$(wc -l < "$jobs_file") runs, $JOBS at a time, $THREADS thread(s) each"
xargs -P "$JOBS" -I{} bash -c '{} > /dev/null && echo -n . || echo " FAILED: {}"' < "$jobs_file"
echo; rm -f "$jobs_file"
PYTHONWARNINGS=ignore $PY "$HERE/summarize.py" "$OUT/hq2_$TAG.jsonl" "$OUT/ours_$TAG.jsonl" | tee "$OUT/TABLE_$TAG.md"
