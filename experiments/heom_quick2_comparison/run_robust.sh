#!/bin/bash
# Robustness sweep within HEOM-QUICK2's existing input options (no code changes):
# Anderson model, Gamma x kT x U grid, symmetric eps = -U/2, at one (Nk, depth).
# A run "fails" if it does not converge, stagnates until maxit, or exceeds TIMEOUT seconds.
#   JOBS (default 8)  THREADS (1)  CASE (5:4)  TIMEOUT (300)
#   GAMMAS ("0.1 0.5 1 2")  TEMPS ("0.03 0.005")  US ("1 3")
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
WORK=$HOME/hq2cmp; PY=$WORK/venv/bin/python; BIN=$WORK/hq2_build/bin/heom_quick2
JOBS=${JOBS:-8}; THREADS=${THREADS:-1}; CASE=${CASE:-5:4}; TIMEOUT=${TIMEOUT:-300}
GAMMAS=${GAMMAS:-"0.1 0.5 1 2"}; TEMPS=${TEMPS:-"0.03 0.005"}; US=${US:-"1 3"}
OUT=$HERE/results_laptop; mkdir -p "$OUT"; F=$OUT/robust_${CASE/:/_}.jsonl
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
jobs_file=$(mktemp)
for G in $GAMMAS; do for T in $TEMPS; do for U in $US; do
  P="G=$G:T=$T:U=$U"
  for m in tfqmr jacobi; do echo "$PY -I $HERE/run_hq2.py $BIN $F $CASE:$m:1e-10:$P:timeout=$TIMEOUT" >> "$jobs_file"; done
  for m in ${OURS_METHODS:-compressed twolevel0 redbj}; do
    echo "timeout $TIMEOUT $PY $HERE/run_ours.py $REPO $F $CASE:$m:1e-12:$P || echo '{\"case\":\"anderson:$CASE\",\"method\":\"$m\",\"G\":$G,\"kT\":$T,\"U\":$U,\"converged\":false,\"status\":\"timeout/crash\"}' >> $F" >> "$jobs_file"
  done
done; done; done
echo "$(wc -l < "$jobs_file") runs, $JOBS at a time"
xargs -P "$JOBS" -I{} bash -c '{} > /dev/null; echo -n .' < "$jobs_file"
echo; rm -f "$jobs_file"
$PY "$HERE/robust_summary.py" "$F" | tee "$OUT/ROBUST_${CASE/:/_}.md"
