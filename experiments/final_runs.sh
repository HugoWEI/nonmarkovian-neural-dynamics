#!/bin/bash
# All benchmark runs for the paper, in one go, on the laptop's WSL Ubuntu.
#
# Once:   bash experiments/heom_quick2_comparison/setup_wsl.sh     (gfortran, venv, HEOM-QUICK2)
# Then:   bash experiments/final_runs.sh            (from the repository root; several hours)
#
# Each step writes its results and log to experiments/final_results/<host>_<date>/ and the
# script goes on if a step fails.  Choose steps with STEPS (default: all but heatbath), e.g.
#   STEPS="hq2 robust" bash experiments/final_runs.sh
# Steps:
#   hq2       speed and memory vs HEOM-QUICK2, Anderson 5:4 7:4 9:4 5:5 7:5 (run_all.sh)
#   robust    Gamma x kT x U robustness grid vs HEOM-QUICK2 at 5:4 (run_robust.sh)
#   sweeps    mu sweep (7:4, 49 points) and bias sweeps (3:4 and 3:5, 41 points)
#   chain     four-spin bosonic chain, depth 5, lambda 0.1 and 0.5, folded vs unfolded
#   qutip     mixed baths, ours vs QuTiP (run_vs_qutip.sh)
#   vib       vibration-assisted transport: four I-V sweeps, two convergence studies, figure
#   threads   thread scaling, Anderson 7:5 and the deep vibrational case, 1-8 threads
#   julia     Julia port: restricted solver vs HierarchicalEOM, Neumann orders
#   heatbath  (optional) Drude heat bath, ours vs HEOM-QUICK2 (HEOM-QUICK2 stagnates)
# Settings: JOBS (parallel HEOM-QUICK2 comparison runs, default 2), MEMKB (QuTiP memory cap,
# default 12 GB), THREADS_LIST (default "1 2 4 8"), JULIA (default: julia on PATH).
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
WORK=$HOME/hq2cmp; PY=${PY:-$WORK/venv/bin/python}; BIN=$WORK/hq2_build/bin/heom_quick2
[ -x "$PY" ] || PY=python3
STEPS=${STEPS:-"hq2 robust sweeps chain qutip vib threads julia"}
JOBS=${JOBS:-2}; MEMKB=${MEMKB:-12000000}; THREADS_LIST=${THREADS_LIST:-"1 2 4 8"}
JULIA=${JULIA:-julia}
OUT=$REPO/experiments/final_results/$(hostname)_$(date +%Y%m%d_%H%M); mkdir -p "$OUT"
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HQ=$REPO/experiments/heom_quick2_comparison; MB=$REPO/experiments/mixed_baths

{
  echo "host $(hostname), $(nproc --all) cores, $(free -g | awk '/Mem/{print $2}') GiB, $(date)"
  grep -m1 "model name" /proc/cpuinfo
  echo "commit $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) uncommitted changes"
  $PY -c "import sys, numpy, scipy; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
  $PY -c "import qutip; print('qutip', qutip.__version__)" 2>/dev/null || echo "qutip missing"
} | tee "$OUT/ENVIRONMENT.txt"

step() {   # step NAME COMMAND...: runs if NAME is in STEPS, logs, never stops the script
  local name=$1; shift
  [[ " $STEPS " == *" $name "* ]] || return 0
  echo "=== $name: started $(date +%H:%M)"
  local t0=$SECONDS
  if ( "$@" ) > "$OUT/$name.log" 2>&1; then echo "=== $name: done in $(( (SECONDS - t0) / 60 )) min"
  else echo "=== $name: FAILED after $(( (SECONDS - t0) / 60 )) min, see $OUT/$name.log"; fi
}

run_hq2() {
  [ -x "$BIN" ] || { echo "HEOM-QUICK2 not built: run setup_wsl.sh first"; return 1; }
  JOBS=$JOBS CASES="5:4 7:4 9:4 5:5 7:5" OURS_METHODS=compressed bash "$HQ/run_all.sh"
  cp "$HQ"/results_laptop/TABLE_t1_j${JOBS}.md "$HQ"/results_laptop/*_t1_j${JOBS}.jsonl "$OUT/"
}

run_robust() {
  [ -x "$BIN" ] || { echo "HEOM-QUICK2 not built: run setup_wsl.sh first"; return 1; }
  OURS_METHODS=compressed bash "$HQ/run_robust.sh"
  cp "$HQ"/results_laptop/robust_5_4.jsonl "$HQ"/results_laptop/ROBUST_5_4.md "$OUT/"
}

run_sweeps() {
  $PY "$HQ/bench_sweep.py" 7 49
  $PY "$HQ/bench_transport_sweep.py" 3 4 41 1.0 0.4 "$OUT/bias_sweep_3_4.json"
  $PY "$HQ/bench_transport_sweep.py" 3 5 41 1.0 0.4 "$OUT/bias_sweep_3_5.json"
}

run_chain() {
  for lam in 0.1 0.5; do for mode in folded unfolded; do
    $PY experiments/bosonic_chain/bench_chain.py "$lam" "$mode" "$OUT/chain.jsonl" 5 3
  done; done
}

run_qutip() {
  OUT="$OUT/vs_qutip.jsonl" MEMKB=$MEMKB PY=$PY bash "$MB/run_vs_qutip.sh"
  $PY "$MB/summarize_vs_qutip.py" "$OUT/vs_qutip.jsonl" | tee "$OUT/TABLE_vs_qutip.txt"
}

run_vib() {
  for g in 0 0.5 0.7; do
    $PY "$MB/vibrational_transport.py" sweep "$g" 61 3.0 "$OUT/vib_iv_g$g.json"
  done
  $PY "$MB/vibrational_transport.py" sweep 1.0 61 3.0 "$OUT/vib_iv_g1.0.json" 5 1 18 2 16
  $PY "$MB/vibrational_transport.py" convergence "$OUT/vib_convergence.json"
  $PY "$MB/vibrational_transport.py" convergence-strong "$OUT/vib_convergence_strong.json"
  $PY -c "import matplotlib" 2>/dev/null || $PY -m pip install -q matplotlib
  $PY "$MB/plot_vibrational.py" "$OUT"
}

run_threads() {
  local f=$OUT/threads.jsonl
  for c in anderson:7:5 vib:5:2:20; do for kind in pool blas both; do for n in $THREADS_LIST; do
    [ "$n" -gt "$(nproc --all)" ] && continue
    $PY experiments/threads/bench_threads.py "$c" "$n" "$kind" "$f" 3
  done; done; done
  $PY experiments/threads/summarize_threads.py "$f" | tee "$OUT/TABLE_threads.md"
}

run_julia() {
  command -v "$JULIA" > /dev/null || { echo "julia not found (set JULIA=/path/to/julia)"; return 1; }
  local P=$REPO/julia/HEOMTierElimination
  "$JULIA" --project="$P" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
  "$JULIA" --project="$P" -e 'using Pkg; Pkg.test()'
  "$JULIA" --project="$P" "$P/bench/bench_restricted.jl" 5:4:1 7:4:1 9:4:0 5:5:0
  for c in "anderson 7:4" "anderson 9:4" "vib 2:10" "vib 2:20"; do
    "$JULIA" --project="$P" "$P/bench/bench_neumann.jl" $c
  done
}

run_heatbath() {
  [ -x "$BIN" ] || { echo "HEOM-QUICK2 not built"; return 1; }
  $PY "$HQ/run_hb.py" ours "$OUT/heat_bath.jsonl" 2:3
  timeout 3600 $PY "$HQ/run_hb.py" "hq2:$BIN" "$OUT/heat_bath.jsonl" 2:3
}

step hq2 run_hq2
step robust run_robust
step sweeps run_sweeps
step chain run_chain
step qutip run_qutip
step vib run_vib
step threads run_threads
step julia run_julia
step heatbath run_heatbath
echo "all results in $OUT"
