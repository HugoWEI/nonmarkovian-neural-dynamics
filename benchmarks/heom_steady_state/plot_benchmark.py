"""Speed comparison figure for the HEOM steady-state benchmark (local-machine results).

(a) exact (direct) solves, QuTiP vs deepest-tier elimination (local machine).
(b) iterative GMRES with HierarchicalEOM.jl's default settings, full hierarchy
    vs eliminated (matrix-free) system, same tolerance (local machine).
(c) iterative solvers on the cloud VM: GMRES with and without block-Jacobi
    preconditioning, and the reimplemented Kaspar-Thoss iteration (CGNE + block
    Jacobi), each on the full and on the reduced system (revision_checks.py).
(d) speed-up of the reduced direct solve over the full direct solve for the
    four models of the paper (cloud VM).

Usage: python plot_benchmark.py   -> results/speed_comparison.{svg,png,pdf}
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BASE, OURS = "#f47230", "#257de0"   # orange = existing solver, blue = elimination
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 2, figsize=(11, 8.8))
axes = axes.ravel()


def style(ax, title, ylabel="Steady-state solve time (s)"):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Unknowns in the full hierarchy")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")


# ---- left: exact solves (medians of three runs, one BLAS thread) -------
ax = axes[0]
L = json.loads((HERE / "results" / "local_repeats_2026-11-28.json").read_text())["cases"]
done = [r for r in L if "qutip_median_s" in r]
ax.plot([r["unknowns"] for r in done], [r["qutip_median_s"] for r in done], "-o",
        color=BASE, lw=2, ms=8, mec="white", mew=1.5, label="QuTiP direct solve")
ax.plot([r["unknowns"] for r in L], [r["eliminated_median_s"] for r in L], "-o",
        color=OURS, lw=2, ms=8, mec="white", mew=1.5, label="Exact elimination (direct)")
STOP_N = 207216   # QuTiP stopped after 25 min in an earlier single run
ax.annotate("", xy=(STOP_N, 4000), xytext=(STOP_N, 1500),
            arrowprops=dict(arrowstyle="-|>", color=BASE, lw=2))
ax.plot(STOP_N, 1500, "o", color="white", mec=BASE, mew=2, ms=8)
ax.text(STOP_N * 0.85, 1500, "not finished\nafter 25 min", ha="right",
        va="center", color=INK, fontsize=9)
for r in done:
    s = r["qutip_median_s"] / r["eliminated_median_s"]
    ax.text(r["unknowns"] * 1.08, r["eliminated_median_s"] / 2.6, f"{s:.0f}× faster",
            color=INK, fontsize=9, ha="left", va="top")
t = next(r for r in L if r["unknowns"] == STOP_N)["eliminated_median_s"]
ax.text(STOP_N * 0.95, t / 2.6, f"> {1500 / t:.0f}× faster",
        color=INK, fontsize=9, ha="left", va="top")
style(ax, "(a) Comparison with QuTiP")
ax.set_ylim(0.004, 8000); ax.set_xlim(8000, 1.2e6)
ax.legend(frameon=False, loc="lower right")

# ---- right: end-to-end, same GMRES, one thread, medians -----------------
ax = axes[1]
F = json.loads((HERE / "results" / "laptop_final_2026-11-28.json").read_text())
cases = F["cases"]
x = [c["unknowns"] for c in cases]
base = [c.get("package_steadystate_s", c["full_gmres_end_to_end_s"]) for c in cases]
ax.plot(x, base, "-o", color=BASE, lw=2, ms=8, mec="white", mew=1.5,
        label="HierarchicalEOM.jl steadystate (GMRES, full)")
ax.plot(x, [c["eliminated_end_to_end_s"] for c in cases], "-o", color=OURS, lw=2, ms=8,
        mec="white", mew=1.5, label="HEOMTierElimination.jl (same GMRES)")
for c, b in zip(cases, base):
    s_ = b / c["eliminated_end_to_end_s"]
    ax.text(c["unknowns"], c["eliminated_end_to_end_s"] / 2.0, f"{s_:.1f}×",
            color=INK, fontsize=9, ha="center", va="top")
style(ax, "(b) Comparison with HierarchicalEOM.jl")
ax.set_ylim(0.03, 2000); ax.set_xlim(6e4, 6e6)
ax.legend(frameon=False, loc="upper left")

# ---- (c) iterative solvers and preconditioning, cloud VM -----------------
ax = axes[2]
R = HERE / "results"
IT = json.loads((R / "revision_iterative.json").read_text())["cases"]
SET = {(c["Nk"], c["depth"]): c["reduction_setup_median_s"]
       for c in json.loads((R / "revision_setup.json").read_text())}
A74 = json.loads((R / "revision_acc74.json").read_text())
x = [c["unknowns"] for c in IT]


def total(c, key):
    t = c[key]["seconds"]
    if "reduced" in key:
        t += SET[(c["Nk"], c["depth"])]
    if "BJ" in key:
        t += c["preconditioner_setup_s"]["reduced" if "reduced" in key else "full"]
    return t


VARIANTS = [  # (key, colour, line style, marker, label)
    ("full", BASE, "-", "o", "GMRES, full"),
    ("reduced", OURS, "-", "o", "GMRES, reduced"),
    ("full+BJ", BASE, "--", "s", "GMRES + block Jacobi, full"),
    ("reduced+BJ", OURS, "--", "s", "GMRES + block Jacobi, reduced"),
    ("CGNE+BJ full (Kaspar-Thoss, no closure)", BASE, ":", "^", "CGNE + block Jacobi, full"),
    ("CGNE+BJ reduced (Kaspar-Thoss, with closure)", OURS, ":", "^",
     "CGNE + block Jacobi, reduced (Kaspar–Thoss)"),
]
for key, col, ls, mk, lab in VARIANTS:
    xs, ys = list(x), [total(c, key) for c in IT]
    if key == "reduced+BJ":            # largest case: reduced only (direct full infeasible)
        xs.append(A74["unknowns"]); ys.append(A74["seconds"])
    ax.plot(xs, ys, ls, marker=mk, color=col, lw=2, ms=7, mec="white", mew=1.2, label=lab)
style(ax, "(c) Preconditioning and Kaspar–Thoss (cloud VM)")
ax.set_xlim(3e4, 1e6); ax.set_ylim(0.1, 2000)
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter())
ax.legend(frameon=False, loc="upper left", fontsize=8.5)

# ---- (d) speed-up of the reduced direct solve, all models, cloud VM -------
ax = axes[3]
ACC = json.loads((R / "revision_accuracy.json").read_text())["cases"]
ND = json.loads((R / "revision_nondiag.json").read_text())["cases"]
TR = [json.loads(l) for l in (R / "revision_transport_rerun.jsonl").read_text().splitlines()]
models = [
    ("Anderson impurity, one lead per spin", "#257de0", "o",
     [(c["unknowns"], c["full"]["median"] / c["reduced"]["median"]) for c in ACC if "full" in c]),
    ("Anderson impurity, two leads, bias", "#00b894", "D",
     [(c["unknowns"], c["full_s"] / c["reduced_s"]) for c in TR if c["V_meV"] == 0.1 and "full_s" in c]),
    ("Double dot, d = 4 (non-diagonal)", "#6a4ce2", "s",
     [(c["unknowns"], c["speedup"]) for c in ND if not c["spinful"] and "speedup" in c]),
    ("Double dot, d = 16 (non-diagonal)", "#008a17", "^",
     sorted((c["unknowns"], c["speedup"]) for c in ND if c["spinful"] and "speedup" in c)),
]
for lab, col, mk, pts in models:
    pts = sorted(pts)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", marker=mk, color=col, lw=2,
            ms=8, mec="white", mew=1.2, label=lab)
    xe, ye = pts[-1]
    ax.text(xe * 1.15, ye, f"{ye:.0f}×", color=INK, fontsize=9, va="center")
ax.axhline(1, color=MUTED, lw=1, ls="-")
style(ax, "(d) Reduced vs full direct solve, all models (cloud VM)",
      ylabel="Speed-up (full time / reduced time)")
ax.set_xlim(5e3, 3e5); ax.set_ylim(0.8, 1000)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)

fig.tight_layout()
out = HERE / "results"
for ext in ("svg", "png", "pdf"):
    fig.savefig(out / f"speed_comparison.{ext}", dpi=200)
print("saved", out / "speed_comparison.svg")
