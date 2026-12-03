#!/bin/bash
# Ours vs QuTiP on mixed (Anderson + vibrational mode) hierarchies, one process at a time.
#   CASES   "NK:NB:DEPTH ..."   REPEATS (default 3)   OUT (default results_<host>.jsonl)
#   QuTiP runs: TIMEOUT seconds (default 900), virtual-memory cap MEMKB (default 6 GB)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}
CASES=${CASES:-"2:0:3 3:0:3 5:0:3 2:0:4 3:0:4 5:0:4 3:1:4 7:0:4"}
REPEATS=${REPEATS:-3}; TIMEOUT=${TIMEOUT:-900}; MEMKB=${MEMKB:-6000000}
OUT=${OUT:-$HERE/results_$(hostname).jsonl}; TMP=$(mktemp -d)
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for c in $CASES; do
  IFS=: read nk nb dp <<< "$c"; pkl=$TMP/${nk}_${nb}_${dp}.pkl
  $PY "$HERE/bench_vs_qutip.py" prep "$nk" "$nb" "$dp" "$pkl"
  for r in $(seq "$REPEATS"); do $PY "$HERE/bench_vs_qutip.py" ours "$pkl" "$OUT" > /dev/null; done
  for r in $(seq "$REPEATS"); do
    ( ulimit -v "$MEMKB"; timeout "$TIMEOUT" $PY "$HERE/bench_vs_qutip.py" qutip "$pkl" "$OUT" > /dev/null ) \
      || { echo "{\"case\": \"AH:$nk:$nb:$dp\", \"method\": \"qutip\", \"failed\": true}" >> "$OUT"; break; }
  done
  echo "done $c"
done
rm -rf "$TMP"
