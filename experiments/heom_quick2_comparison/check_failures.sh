#!/bin/bash
# Show the residual history (first, last 3) of HEOM-QUICK2 runs that did not finish,
# to tell divergence / stagnation from slow convergence.  Usage: bash check_failures.sh [pattern]
HERE=$(cd "$(dirname "$0")" && pwd)
PAT=${1:-""}
for d in "$HOME"/hq2cmp/runs/*"$PAT"* "$HERE"/results_laptop/hq2_runs/*"$PAT"*; do
  f=$d/out.gr; [ -f "$f" ] || continue
  grep -qE "converged after|converged succesfully|converged, final norm" "$f" && continue      # finished runs: skip
  echo "== $(basename "$d")"
  grep -E "residue norm|iter_tfqmr" "$f" | head -2
  echo "   ..."
  grep -E "residue norm|iter_tfqmr" "$f" | tail -3
  echo "   ($(grep -cE "residue norm|iter_tfqmr" "$f") residual checks, every 50 iterations)"
done
