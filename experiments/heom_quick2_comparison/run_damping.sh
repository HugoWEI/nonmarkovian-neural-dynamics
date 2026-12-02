#!/bin/bash
# Give HEOM-QUICK2 every chance on the robustness grid, using input options only:
#   Jacobi with the damping shift e_jacobi = EJF x (its own suggested value), EJF in $EJFS
#   BiCG (methodss=0; needs dense ADO storage, lsparse=F)
# Same grid/case as run_robust.sh.  Results go to results_laptop/robust_<case>_tuned.jsonl and the
# table combines them with the run_robust.sh results.
#   JOBS (10)  CASE (5:4)  TIMEOUT (180)  EJFS ("2 5 10")
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$HOME/hq2cmp; PY=$WORK/venv/bin/python; BIN=$WORK/hq2_build/bin/heom_quick2
JOBS=${JOBS:-10}; CASE=${CASE:-5:4}; TIMEOUT=${TIMEOUT:-180}; EJFS=${EJFS:-"2 5 10"}
GAMMAS=${GAMMAS:-"0.1 0.5 1 2"}; TEMPS=${TEMPS:-"0.03 0.005"}; US=${US:-"1 3"}
OUT=$HERE/results_laptop; mkdir -p "$OUT"; F=$OUT/robust_${CASE/:/_}_tuned.jsonl
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
jobs_file=$(mktemp)
for G in $GAMMAS; do for T in $TEMPS; do for U in $US; do
  P="G=$G:T=$T:U=$U:timeout=$TIMEOUT"
  for e in $EJFS; do echo "$PY -I $HERE/run_hq2.py $BIN $F $CASE:jacobi:1e-10:$P:EJF=$e" >> "$jobs_file"; done
  echo "$PY -I $HERE/run_hq2.py $BIN $F $CASE:bicg:1e-10:$P" >> "$jobs_file"
done; done; done
echo "$(wc -l < "$jobs_file") runs, $JOBS at a time (timeout ${TIMEOUT}s each)"
xargs -P "$JOBS" -I{} bash -c '{} > /dev/null; echo -n .' < "$jobs_file"
echo; rm -f "$jobs_file"
$PY "$HERE/robust_summary.py" "$OUT/robust_${CASE/:/_}.jsonl" "$F" | tee "$OUT/ROBUST_${CASE/:/_}_tuned.md"
