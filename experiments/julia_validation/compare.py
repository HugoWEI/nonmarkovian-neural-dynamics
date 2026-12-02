"""Pairs results/julia.jsonl and results/python.jsonl by (case, method); prints a markdown table
and writes comparison.json.  Observables are basis-independent where possible:
occupations <n_k> of every fermion mode and the sorted spectrum of rho_0; rho_0 itself is also
compared entry by entry (both sides use the same Jordan-Wigner basis and column stacking).
'zeros' counts exact 0.0 entries of the full ADO vector: equal counts on both sides, at the
same values on all methods, mean the symmetry sectors are preserved identically."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / "results"
load = lambda f: [json.loads(l) for l in open(R / f)] if (R / f).exists() else []
J = {(r["case"], r["method"]): r for r in load("julia.jsonl")}
P = {(r["case"], r["method"]): r for r in load("python.jsonl") if r.get("status") == "ok"}
cases = ["number:1:2", "parity:1:2", "parity:1:3", "anderson:5:4", "anderson:7:4", "bosonic:0.5:5"]
out = []
print("| case | method | time J / P s | its J / P | solved J / P | full ‖Ly‖∞ J / P | mem J / P MiB | max Δ⟨n_k⟩ | max Δ eig ρ₀ | max |Δρ₀| | zeros J / P |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (c, m) in sorted(set(J) | set(P), key=lambda k: (cases.index(k[0]) if k[0] in cases else 99, k[1])):
    j, p = J.get((c, m)), P.get((c, m))
    if not (j and p):
        print(f"| {c} | {m} | missing {'julia' if not j else 'python'} |"); continue
    do = float(np.max(np.abs(np.subtract(j["occupations"], p["occupations"]))))
    de = float(np.max(np.abs(np.subtract(j["rho0_eigs"], p["rho0_eigs"]))))
    dr = float(np.max(np.abs(np.array(j["rho0"]) @ [1, 1j] - np.array(p["rho0"]) @ [1, 1j])))
    row = dict(case=c, method=m, julia=j, python=p, d_occ=do, d_eig=de, d_rho0=dr)
    out.append({k: v for k, v in row.items() if k not in ("julia", "python")} |
               {f"{s}_{k}": r[k] for s, r in (("julia", j), ("python", p))
                for k in ("median_s", "iterations", "solved", "res_inf", "peak_increase_MiB", "exact_zeros", "length")})
    print(f"| {c} | {m} | {j['median_s']:.3g} / {p['median_s']:.3g} | {j['iterations']} / {p['iterations']} | "
          f"{j['solved']} / {p['solved']} | {j['res_inf']:.1e} / {p['res_inf']:.1e} | "
          f"{j['peak_increase_MiB']:.0f} / {p['peak_increase_MiB']:.0f} | {do:.1e} | {de:.1e} | {dr:.1e} | "
          f"{j['exact_zeros']} / {p['exact_zeros']} |")
(R.parent / "comparison.json").write_text(json.dumps(out, indent=1, default=float))
