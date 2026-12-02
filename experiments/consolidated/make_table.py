"""Markdown tables from results/*.json (medians over repeats; failed runs shown once)."""
import json, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
import sys
ORDER = ["parity_1_2", "parity_1_3", "bosonic_0.1_5", "bosonic_0.5_5", "anderson_5_4", "anderson_7_4"]
key = lambda p: (next((i for i, o in enumerate(ORDER) if p.stem.startswith(o + "_") or p.stem == o), 99), p.stem)
folder = HERE / "results" / (sys.argv[1] if len(sys.argv) > 1 else "")
files = sorted(folder.glob("*.json"), key=key)
med = lambda v: st.median(v) if v else None
fmt = lambda x, p=3: "–" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))
for f in files:
    D = json.loads(f.read_text())
    print(f"\n### {D['case']} [{f.stem}]  ({D['unknowns']:,} unknowns, depth {D['depth']}, d = {D['d']})\n")
    print("| method | status | runs | total s | setup s | solve s | its | peak MiB | full res_inf | Δρ₀ vs ref | Δ all ADOs vs ref |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    acc = D.get("accuracy_vs_reference", {})
    for m, runs in D["runs"].items():
        if not runs:
            continue
        ok = [r for r in runs if r["status"] == "ok" and r.get("converged")]
        if ok:
            status, R = "converged", ok
        else:
            r0 = runs[0]; R = [r0] if r0["status"] == "ok" else []
            status = "**not converged**" if r0["status"] == "ok" else f"**{r0['status']}**"
        g = lambda k: med([r[k] for r in R if r.get(k) is not None])
        a = acc.get(m, {})
        print(f"| {m}{' (ref)' if D.get('reference_method') == m else ''} | {status} | {len(R) or 1} | {fmt(g('total_s'))} | {fmt(g('setup_s'))} | "
              f"{fmt(g('solve_s'))} | {fmt(g('iterations'))} | {fmt(g('peak_MiB'), 4)} | {fmt(max((r['res_inf'] for r in R if 'res_inf' in r), default=None), 2)} | "
              f"{fmt(a.get('rho0_max_abs_diff'), 2)} | {fmt(a.get('max_abs_diff'), 2)} |")
