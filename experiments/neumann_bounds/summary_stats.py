"""Counts and median overestimates of the level-(n-1) bounds over the 52-case sweep.

Reads sweep_out.json (after cs_bound.py has added the closed-form bound) and prints, for
each bound: in how many cases it is finite, in how many it is below 1, and the median
and range of bound/rho over the cases where it is finite. Also prints the range of the
trace lower bound relative to rho and the share of deeper levels certified by the
recursive bound.

For the bosonic (spin-boson) configurations, "preliminary / uniform" is the bosonic
analogue bos_uniform, since prelim_kappa exists only for fermionic configurations:
    kappa^2 sqrt(K(K+p) min(K,p) p) / (n p gamma_min^2 - (K+p) kappa^2),  p = n - 1.
"""
import json
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "sweep_out.json"
D = json.load(open(path))
top = lambda o: o["levels"][str(o["model"]["n"] - 1)]

BOUNDS = {
    "preliminary / uniform (kappa^2; bosonic analogue for spin-boson)":
        lambda o: o["bounds"].get("prelim_kappa", o["bounds"].get("bos_uniform")),
    "D: closed form (Cauchy-Schwarz)": lambda o: o["bounds"]["cauchy_schwarz"],
    "A: individual rates, row sum": lambda o: o["bounds"]["individual_rowsum"],
    "B: individual rates, Perron": lambda o: o["bounds"]["individual_perron"],
    "C: log-norm margin, Perron": lambda o: top(o)["lognorm_perron"],
    "exact block Perron (certificate)": lambda o: top(o)["perron_exact"],
}

print(f"{len(D)} configurations\n")
for name, f in BOUNDS.items():
    ratios, below1 = [], 0
    for o in D:
        v, rho = f(o), top(o)["rho"]
        if np.isfinite(v):
            ratios.append(v / rho)
        if v < 1:
            below1 += 1
    print(f"{name:66s} finite {len(ratios):2d}/{len(D)}  below 1: {below1:2d}/{len(D)}  "
          f"bound/rho median {np.median(ratios):.3g} (range {min(ratios):.3g}-{max(ratios):.3g})")

lb = [max(l["lower_tr2"], l["lower_tr4"]) / l["rho"] for o in D for l in o["levels"].values()]
print(f"\ntrace lower bound / rho over all {len(lb)} levels: "
      f"{min(lb):.2f}-{max(lb):.2f} (median {np.median(lb):.2f})")
deep = [(o["bounds"]["recursive"][l] < 1) for o in D for l in o["levels"] if int(l) < o["model"]["n"] - 1]
print(f"recursive bound below 1 at deeper levels: {sum(deep)}/{len(deep)}")
rhos = [l["rho"] for o in D for l in o["levels"].values()]
print(f"measured rho range over all levels: {min(rhos):.2g}-{max(rhos):.2g}")
