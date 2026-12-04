"""Figure for the HEOM-QUICK2 comparison (paper Sec. "Comparison with HEOM-QUICK2").

(a) solver phase (ours: reduction + preconditioner set-up + GMRES; HEOM-QUICK2: its
    solver routine) on the Anderson model, N_P/N = 5/4, 7/4, 9/4, 5/5, 7/5 (the unrestricted
    version at depth 4 only), 1 thread, isolated runs, median of 5
    (whiskers: min-max); log scale.
(b) end-to-end time, including the preparation of the hierarchy.
(c) peak resident memory of the process.
(d) iterations on the 16-point stress grid (Anderson N_P=5, N=4); failures on the top band.
    The restricted and unrestricted two-level solvers take identical iteration counts.

Usage: python plot_hq2.py  -> hq2_comparison.{pdf,png} next to this file
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).parent
D = json.load(open(HERE / "results_laptop_summary.json"))
# fixed categorical order (validated palette): ours first
OURS, TFQMR, JAC, JAC2, BICG = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "legend.frameon": False, "hatch.linewidth": 0.6})

fig = plt.figure(figsize=(7.2, 6.9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[1, :])]
OURS0 = "#9cc3f0"     # uncompressed two-level (lighter shade of ours)
cases = ["anderson:5:4", "anderson:7:4", "anderson:9:4", "anderson:5:5", "anderson:7:5"]
clab = ["5/4", "7/4", "9/4", "5/5", "7/5"]
get = lambda c, m: next((r for r in D["speed"] if r["case"] == c and r["method"] == m), None)
series = [("ours compressed", "two-level, restricted (ours)", OURS),
          ("ours twolevel0", "two-level, unrestricted", OURS0),
          ("HEOM-QUICK2 tfqmr", "HEOM-QUICK2 TFQMR", TFQMR),
          ("HEOM-QUICK2 jacobi", "HEOM-QUICK2 Jacobi", JAC)]
x = np.arange(len(cases)); w = 0.2
pos = lambda i: x + (i - 1.5) * w


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# (a) solver phase
ax = axes[0]
for i, (m, lab, col) in enumerate(series):
    k = [j for j, c in enumerate(cases) if get(c, m)]; q = [get(cases[j], m) for j in k]
    v = [r["solver_s"] for r in q]
    ax.bar(pos(i)[k], v, w - 0.03, color=col, label=lab)
    ax.errorbar(pos(i)[k], v, yerr=[[r["solver_s"] - r["solver_min"] for r in q],
                [r["solver_max"] - r["solver_s"] for r in q]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)


def speedup(ax, key):
    for j, c in enumerate(cases):
        o = get(c, "ours compressed")[key]
        best = min(get(c, "HEOM-QUICK2 tfqmr")[key], get(c, "HEOM-QUICK2 jacobi")[key])
        top = max(get(c, m)[key.replace("_s", "_max")] for m, _, _ in series if get(c, m))
        ax.text(x[j], top * 1.6, f"{best / o:.0f}×", ha="center", va="bottom", fontsize=7, color=INK)


speedup(ax, "solver_s")
ax.set_yscale("log"); ax.set_ylim(0.01, 200)
ax.set_xticks(x, clab, fontsize=7); style(ax, "(a) solver phase", "time (s), 1 thread")

# (b) end-to-end (plain bars: stacked segments are misleading on a log axis)
ax = axes[1]
for i, (m, lab, col) in enumerate(series):
    k = [j for j, c in enumerate(cases) if get(c, m)]; r = [get(cases[j], m) for j in k]
    ax.bar(pos(i)[k], [q["end_to_end_s"] for q in r], w - 0.03, color=col)
    ax.errorbar(pos(i)[k], [q["end_to_end_s"] for q in r],
                yerr=[[q["end_to_end_s"] - q["end_to_end_min"] for q in r],
                      [q["end_to_end_max"] - q["end_to_end_s"] for q in r]],
                fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
speedup(ax, "end_to_end_s")
ax.set_yscale("log"); ax.set_ylim(0.01, 300)
ax.set_xticks(x, clab, fontsize=7); style(ax, "(b) end to end", "time (s), 1 thread")

# (c) peak memory
ax = axes[2]
for i, (m, lab, col) in enumerate(series):
    k = [j for j, c in enumerate(cases) if get(c, m)]
    ax.bar(pos(i)[k], [get(cases[j], m)["peak_MiB"] for j in k], w - 0.03, color=col)
ax.set_yscale("log"); ax.set_ylim(10, 2e4)
ax.set_xticks(x, clab, fontsize=7); style(ax, "(c) peak memory", "resident set (MiB)")
for a in axes[:3]:
    a.set_xlabel(r"$N_{\mathrm{P}}$ / $N$", fontsize=7.5, color=MUTED)

# (d) robustness grid
ax = axes[3]
R = D["robustness"]
pts = [f"{r['G']:g}/{r['kT']:g}/{r['U']:g}" for r in R]
FAIL = 2.2e4
rob = [("ours two-level (0,0)", "two-level GMRES (ours, both representations)", OURS, "o"),
       ("HEOM-QUICK2 TFQMR", "TFQMR", TFQMR, "s"),
       ("HEOM-QUICK2 Jacobi (default)", "Jacobi (default)", JAC, "D"),
       ("HEOM-QUICK2 Jacobi x2 damping", "Jacobi, 2× damping (tuned)", JAC2, "^"),
       ("HEOM-QUICK2 BiCG", "BiCG", BICG, "v")]
xx = np.arange(len(R))
for k, (key, lab, col, mk) in enumerate(rob):
    off = (k - 2) * 0.12
    ok = [(i, r[key]) for i, r in enumerate(R) if isinstance(r[key], int)]
    conv_nocount = [i for i, r in enumerate(R) if isinstance(r[key], str)]
    bad = [i for i, r in enumerate(R) if r[key] is None]
    if ok:
        ax.plot([i + off for i, _ in ok], [v for _, v in ok], mk, color=col, ms=6.5,
                mec="white", mew=0.8, ls="none")
    if bad:
        ax.plot([i + off for i in bad], [FAIL] * len(bad), "x", color=col, ms=7, mew=2)
ax.axhspan(1.3e4, 4e4, color="#f6f6f6", zorder=0)
ax.text(-0.5, 5.5e4, "not converged (default settings)", ha="left", va="bottom", fontsize=7.5, color=MUTED)
ax.set_yscale("log"); ax.set_ylim(2.5, 2.5e5)
ax.set_xticks(xx, [f"{r['kT']:g}\n{r['U']:g}" for r in R], fontsize=7)
ax.set_xlim(-0.6, len(R) - 0.4)
for sep in (3.5, 7.5, 11.5):
    ax.axvline(sep, color=GRID, lw=0.8, zorder=0)
from matplotlib.transforms import blended_transform_factory
tr = blended_transform_factory(ax.transData, ax.transAxes)
ax.text(-0.75, -0.035, r"$T_{\mathrm{bath}}$", transform=tr, ha="right", va="top", fontsize=7, color=MUTED)
ax.text(-0.75, -0.085, r"$U$", transform=tr, ha="right", va="top", fontsize=7, color=MUTED)
for g, G in enumerate(sorted({r["G"] for r in R})):
    ax.text(4 * g + 1.5, -0.16, rf"$\Gamma = {G:g}$", transform=tr, ha="center", va="top", fontsize=8, color=INK)
    ax.plot([4 * g - 0.3, 4 * g + 3.3], [-0.145, -0.145], transform=tr, color=MUTED, lw=0.8, clip_on=False)
ax.set_xlabel("all energies in meV", labelpad=22, fontsize=7.5, color=MUTED)
style(ax, r"(d) stress grid, $N_{\mathrm{P}}=5$, $N=4$", "iterations")
handles = [Line2D([], [], marker=mk, color=col, ls="none", ms=6, label=lab) for _, lab, col, mk in rob]
handles.append(Line2D([], [], marker="x", color=MUTED, ls="none", ms=6, mew=2, label="failed"))
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.66), fontsize=7.5, ncol=3, columnspacing=1.0, handletextpad=0.3)

fig.legend(handles=[Patch(color=c, label=l) for _, l, c in series], loc="upper center", ncol=4,
           fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.965))
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"hq2_comparison.{ext}", dpi=200)
print("wrote", HERE / "hq2_comparison.pdf")
