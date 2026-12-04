"""Figure for the vibration-assisted transport example (paper, mixed hierarchies).
Reads results_cloud/vib_iv_g{0,0.5,0.7,1.0}.json (vibrational_transport.py sweep ...) and
writes paper/vibrational_transport.pdf.  Usage: python plot_vibrational.py [RESULTS_DIR]"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SERIES = [("0", "#8c8c8c", "o"), ("0.5", "#6aaed6", "s"), ("0.7", "#2171b5", "D"),
          ("1.0", "#08306b", "v")]


def load(res):
    out = {}
    for g, _, _ in SERIES:
        d = json.load(open(res / f"vib_iv_g{g}.json"))
        V = np.array([p["V"] for p in d["points"]]); I = np.array([p["I_over_Gamma"] for p in d["points"]])
        out[g] = (d, V, I)
    return out


def make_figure(res=HERE / "results_cloud"):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False,
                         "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42})
    data = load(res)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(wspace=0.32))
    for g, col, mk in SERIES:
        d, V, I = data[g]
        lab = r"$g/\omega_0 = $" + g.rstrip("0").rstrip(".") if "." in g else r"$g/\omega_0 = $" + g
        a.plot(V, I, color=col, marker=mk, ms=2.4, lw=1.2, label=lab)
        b.plot(V, np.gradient(I, V), color=col, marker=mk, ms=2.4, lw=1.2, label=lab)
        eps_t = d["eps0"] - (float(g) * d["omega0"]) ** 2 / d["omega0"]     # polaron-shifted level
        nmax = 4 if float(g) > 0 else 1
        pos = [p for p in (2 * (eps_t + j * d["omega0"]) for j in range(nmax)) if p <= V[-1] + 1e-9]
        b.plot(pos, [-0.06] * len(pos), ls="none", marker="^", ms=4.5, color=col, clip_on=False,
               markeredgecolor="white", markeredgewidth=0.4)
    a.axhline(0.25, color="#bdbdbd", lw=0.8, ls=":", zorder=0)
    a.text(3.0, 0.252, r"$1/4$", ha="right", va="bottom", fontsize=8, color="#6e6e6e")
    a.set_xlabel("Chemical-potential bias $V$ (meV)"); a.set_ylabel(r"Normalised current $I_{\mathrm{el}}/(e\Gamma/\hbar)$")
    a.set_title("Current rises in vibrational side steps")
    a.legend(loc="lower right"); a.set_ylim(0, 0.27); a.margins(x=0.02)
    b.set_xlabel("Chemical-potential bias $V$ (meV)"); b.set_ylabel(r"$dI/dV$ ($e\Gamma/\hbar$ per meV)")
    b.set_title(r"Peaks at $V = 2(\tilde\varepsilon + j\omega_0)$ ($\blacktriangle$)")
    b.set_ylim(-0.06, None); b.margins(x=0.02)
    b.spines["bottom"].set_position(("data", -0.06))
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.2, 1.06, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    return fig


if __name__ == "__main__":
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_cloud"
    fig = make_figure(res)
    out = HERE.parents[1] / "paper" / "vibrational_transport.pdf"
    fig.savefig(out, bbox_inches="tight"); print("wrote", out)
