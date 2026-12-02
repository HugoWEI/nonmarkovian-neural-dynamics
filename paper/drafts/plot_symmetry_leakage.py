"""Figure for the symmetry-leakage discussion (draft).  Reads
experiments/deepest_blocks/leakage_diagnostics_{number,parity}.npz and writes symmetry_leakage.pdf.
(a) leakage ||Q v_j|| of the Krylov vectors, spectral inverse (dense and zero-preserving: exactly 0);
(b) per-step factors in the growth phase: propagation ||Q w_j||/||Q v_j|| and normalisation h_{j+1,j};
(c) true residual ||b - S x_j||/||b|| of the exact operator for the three inverses."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "experiments" / "deepest_blocks"
num = np.load(E / "leakage_diagnostics_number.npz"); par = np.load(E / "leakage_diagnostics_parity.npz")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35), constrained_layout=True)

a = ax[0]
for z, c, ls, lab in ((num, BLUE, "-", "number-conserving"), (par, ORANGE, "--", "parity only")):
    lq = z["spectral/lq"]; j = np.arange(lq.size); m = lq > 0
    a.semilogy(j[m], lq[m], color=c, ls=ls, lw=1.2, label=lab)
a.axhline(1.1e-16, color="0.6", lw=0.6, ls=":"); a.text(300, 2.2e-16, "unit roundoff", color="0.4", fontsize=7, ha="right")
a.set_xlabel("Arnoldi step $j$"); a.set_ylabel(r"$\|Qv_j\|_2$"); a.set_ylim(1e-18, 3); a.set_xlim(0, 300)
a.set_title("(a) leakage, spectral inverse", loc="left", fontsize=8)
a.legend(loc="center right", fontsize=7)

b = ax[1]
lq, qw, h = num["spectral/lq"], num["spectral/qw"], num["spectral/h"]
j = np.arange(2, 62)
b.plot(j, qw[j] / lq[j], color=BLUE, lw=1.2, label=r"$\|Qw_j\|/\|Qv_j\|$ (propagation)")
b.plot(j, h[j], color=ORANGE, lw=1.2, ls="--", label=r"$h_{j+1,j}$ (normalisation)")
b.set_xlabel("Arnoldi step $j$"); b.set_ylim(0, 10); b.set_xlim(2, 61)
b.set_title("(b) per-step factors, number-cons.", loc="left", fontsize=8)
b.legend(loc="upper left", fontsize=7)

c = ax[2]
for key, col, ls, lab in (("dense", BLUE, "-", "sector-sparse (dense) $D^{-1}$"), ("spectral", ORANGE, "--", "spectral $D^{-1}$"),
                          ("spectral+zeros", AQUA, ":", "spectral, sector zeros kept")):
    r = num[f"{key}/res_ex"]; c.semilogy(np.arange(1, r.size + 1), r, color=col, ls=ls, lw=1.4 if ls == ":" else 1.2, label=lab)
c.set_xlabel("GMRES iteration"); c.set_ylabel(r"$\|b-Sx_j\|_2/\|b\|_2$"); c.set_ylim(1e-13, 1)
c.set_title("(c) residual, number-cons.", loc="left", fontsize=8)
c.legend(loc="lower left", fontsize=7)
fig.savefig(Path(__file__).with_name("symmetry_leakage.pdf")); fig.savefig(Path(__file__).with_name("symmetry_leakage.png"), dpi=200)
print("ok")
