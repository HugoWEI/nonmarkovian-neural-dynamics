#!/bin/bash
# One-time setup inside WSL Ubuntu: gfortran, a Python venv (QuTiP + MKL), and a
# gfortran/MKL build of HEOM-QUICK2 at the commit we compared against.
# Run from the repository root:   bash experiments/heom_quick2_comparison/setup_wsl.sh
set -e
HQ2_COMMIT=45f92ac
WORK=$HOME/hq2cmp
mkdir -p "$WORK"
sudo apt-get update -q
sudo apt-get install -y -q gfortran git python3-venv python3-pip
python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install -q numpy==2.5.3 scipy==1.18.1 qutip==5.3.1 mkl==2024.2.2 intel-openmp==2024.2.1
MKLLIB=$("$WORK/venv/bin/python" -c "import sys,pathlib; print(pathlib.Path(sys.prefix)/'lib')")
for f in libmkl_gf_lp64 libmkl_gnu_thread libmkl_core; do ln -sf "$MKLLIB/$f.so.2" "$MKLLIB/$f.so"; done

# HEOM-QUICK2 source (public repo), pinned
if [ ! -d "$WORK/hq2" ]; then git clone -q https://github.com/zdcwork/HEOM-QUICK2 "$WORK/hq2"; fi
cd "$WORK/hq2" && git checkout -q $HQ2_COMMIT && cd - >/dev/null
SRC="$WORK/hq2_build"; rm -rf "$SRC"; cp -r "$WORK/hq2" "$SRC"; rm -rf "$SRC/.git"
python3 -I "$(dirname "$0")/patch_gfortran.py" "$SRC"

# compile: modules in dependency passes, everything else in parallel
cd "$SRC"; mkdir -p objects objmod bin
FF="gfortran -fopenmp -O3 -march=native -ffree-line-length-none -fallow-argument-mismatch -std=legacy -w -fno-range-check -I../objmod -J ../objmod"
for pass in 1 2 3 4 5 6; do
  for f in module/*.f90; do b=$(basename "$f" .f90); [ -f objects/$b.o ] && continue
    (cd module && $FF -c $b.f90 -o ../objects/$b.o 2>/dev/null) || true; done
done
(cd prony && $FF -c fft_module.f90 -o ../objects/fft_module.o && $FF -c interpolation_module.f90 -o ../objects/interpolation_module.o)
export FF
ls main/*.f90 td/*.f90 bicg/*.f90 tfqmr_double/*.f90 jacobi/*.f90 utility/*.f90 fermion/*.f90 \
   openmp/*.f90 corrfunc/*.f90 qubits/*.f90 heat_bath/*.f90 prony/*.f90 \
 | xargs -P "$(nproc)" -I{} bash -c 'd=$(dirname {}); b=$(basename {} .f90); cd $d && $FF -c $b.f90 -o ../objects/$b.o || echo "FAILED {}"'
gfortran -fopenmp objects/*.o -L"$MKLLIB" -Wl,-rpath,"$MKLLIB" -Wl,--no-as-needed \
  -lmkl_gf_lp64 -lmkl_gnu_thread -lmkl_core -lgomp -lpthread -lm -ldl -o bin/heom_quick2
echo "built $SRC/bin/heom_quick2"
