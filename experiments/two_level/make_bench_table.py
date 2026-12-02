"""Render bench_two_level.json as a markdown table (one row per case and method)."""
import json, sys
from pathlib import Path
J = json.loads((Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else "bench_two_level.json")).read_text())
print("| case (unknowns) | method | total s | setup s | apply ms | iterations | peak MiB | full-hierarchy res_inf | note |")
print("|---|---|---|---|---|---|---|---|---|")
for case, rec in J["cases"].items():
    first = True
    for m, r in rec.items():
        if not isinstance(r, dict): continue
        c = f"{case} ({rec['unknowns']:,})" if first else ""; first = False
        if r["status"] != "ok":
            print(f"| {c} | {m} | — | — | — | — | — | — | **{r['status']}** |"); continue
        note = "" if r.get("converged", True) else "**not converged** (5000-iteration cap)"
        if r.get("res_inf", 0) > 1e-10: note = note or "**inaccurate**"
        print(f"| {c} | {m} | {r['total_s']:.3g} | {r['setup_s']:.3g} | {1e3*r['apply_s']:.3g} | {r['iterations']} | {r['peak_MiB']:.0f} | {r['res_inf']:.1e} | {note} |")
