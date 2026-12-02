"""Converged / failed table for run_robust.sh.  Cell: time in s (iterations), or FAIL.
<n_up> spread across converged methods is shown to catch wrong answers."""
import json, sys
from collections import defaultdict

cells = defaultdict(dict)
for line in open(sys.argv[1]):
    r = json.loads(line)
    key = (r["G"], r["kT"], r["U"])
    m = ("HQ2 " if "wall_s" in r else "ours ") + r["method"]
    if not r.get("converged"):
        why = r.get("status") or (f"rc={r.get('rc')}" if r.get("rc") not in (0, None) else
                                  f"res {r.get('final_norm') or r.get('res_rel') or float('nan'):.0e}")
        cells[key][m] = (f"**FAIL** ({why})", None)
    else:
        t = r.get("wall_s") or r.get("end_to_end_s")
        cells[key][m] = (f"{t:.1f} s ({r.get('iterations')})", r.get("n_up"))
methods = ["HQ2 tfqmr", "HQ2 jacobi", "ours twolevel0", "ours redbj"]
print("| Γ | kT | U | " + " | ".join(methods) + " | max Δ<n_up> |")
print("|---" * (4 + len(methods)) + "|")
fails = defaultdict(int)
for key in sorted(cells):
    row = cells[key]; vals = [v[1] for v in row.values() if v[1] is not None]
    spread = f"{max(vals) - min(vals):.1e}" if len(vals) > 1 else "–"
    for m in methods:
        if m in row and row[m][1] is None: fails[m] += 1
    print(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(row.get(m, ("–",))[0] for m in methods) + f" | {spread} |")
print("\nfailures: " + ", ".join(f"{m}: {fails[m]}/{len(cells)}" for m in methods))
