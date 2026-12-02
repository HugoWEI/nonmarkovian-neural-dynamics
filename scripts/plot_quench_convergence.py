"""Figure 2 of the paper: (a) low-T quench at Nk = 7 for depths 2-4, (b) maximum change
between successive depths.

(a) is recomputed here (correlated initial state by matrix-free reduced GMRES, DOP853
propagation, as in quench_depth5_nk7.py).  (b) plots the values of the paper's depth
table: the earlier convergence runs (tier_elimination_convergence.py) and, for the
4->5 step at Nk = 7, results/quench_depth5_nk7.json (laptop run).
Usage: python scripts/plot_quench_convergence.py  -> paper/tier_elimination_convergence.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from interacting_sparse_adjoint import build, occupation_functional  # noqa: E402
from nonmarkovian_neural_dynamics.linear_adjoint import sparse_generator  # noqa: E402
from quench_depth5_nk7 import stationary_reduced_gmres  # noqa: E402

TIMES = np.linspace(0.0, 6.0, 81)
CACHE = ROOT / "results" / "quench_nk7_depths2-4.npz"


def trajectory(depth):
    eq, op = build(0.3, 7, depth, 0.0, 1.0)
    qs, _ = build(0.3, 7, depth, 0.05, 1.0)
    L_eq, L_q = sparse_generator(eq), sparse_generator(qs)
    y0, _ = stationary_reduced_gmres(L_eq, list(eq.ados.labels))
    c = occupation_functional(op, len(eq.ados.labels))
    sol = solve_ivp(lambda t, y: L_q @ y, (0, 6), y0, t_eval=TIMES, method="DOP853",
                    rtol=1e-10, atol=1e-12)
    return np.real(sol.y.T @ c.conj())


if CACHE.exists():
    curves = dict(np.load(CACHE))
else:
    curves = {f"d{d}": trajectory(d) for d in (2, 3, 4)}
    np.savez_compressed(CACHE, times=TIMES, **curves)
print({k: float(v[-1]) for k, v in curves.items() if k.startswith("d")})

# (b) max_t |Delta n_up| between successive depths (paper, depth table)
DEPTH = {  # (T/Gamma, Nk): {step: value}
    (3.0, 3): {3: 6.04e-5, 4: 1.80e-6, 5: 1.04e-8},
    (0.3, 3): {3: 1.66e-3, 4: 1.75e-4, 5: 2.37e-6},
    (0.3, 5): {3: 1.59e-3, 4: 1.62e-4},
    (0.3, 7): {3: 1.59e-3, 4: 1.61e-4},
}
d5 = ROOT / "results" / "quench_depth5_nk7.json"
DEPTH[(0.3, 7)][5] = (next(r["max_abs_diff"] for r in json.loads(d5.read_text()) if r.get("depths") == "d4->d5")
                      if d5.exists() else 2.458544860473033e-06)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(1, 2, figsize=(7.7, 3.3), constrained_layout=True)
for d, c, ls in ((2, BLUE, "-"), (3, ORANGE, "--"), (4, AQUA, ":")):
    ax[0].plot(TIMES, curves[f"d{d}"], color=c, lw=2, ls=ls, label=f"depth {d}")
ax[0].set(xlabel="time after quench (ps)", ylabel=r"$\langle n_\uparrow\rangle$",
          title="(a) Low-T quench, Padé order $N_{\mathrm{P}} = 7$")
ax[0].legend(loc="lower right")
for (key, c, m, ms, lab) in (((3.0, 3), BLUE, "o", 7, "$T_{\mathrm{bath}}/\Gamma$ = 3, $N_{\mathrm{P}}$ = 3"),
                             ((0.3, 3), ORANGE, "s", 9, "$T_{\mathrm{bath}}/\Gamma$ = 0.3, $N_{\mathrm{P}}$ = 3"),
                             ((0.3, 5), AQUA, "^", 7, "$T_{\mathrm{bath}}/\Gamma$ = 0.3, $N_{\mathrm{P}}$ = 5"),
                             ((0.3, 7), YELLOW, "D", 5, "$T_{\mathrm{bath}}/\Gamma$ = 0.3, $N_{\mathrm{P}}$ = 7")):
    x, y = zip(*sorted(DEPTH[key].items()))
    ax[1].semilogy(x, y, color=c, marker=m, ms=ms, lw=2, label=lab, mec="white", mew=1)
ax[1].set_xticks([3, 4, 5], ["2→3", "3→4", "4→5"])
ax[1].set(xlabel="hierarchy depth step", ylabel=r"max $|\Delta \langle n_\uparrow\rangle|$ over 6 ps",
          title="(b) Hierarchy convergence")
ax[1].text(4.1, 2.5e-4, "low-T curves overlap:\ndepth error barely\ndepends on $N_{\mathrm{P}}$",
           color=INK, fontsize=8, va="center")
ax[1].legend(loc="lower left")
fig.savefig(ROOT / "paper" / "tier_elimination_convergence.pdf")
fig.savefig(ROOT / "results" / "figures" / "tier_elimination_convergence.png", dpi=180)
print("saved")
