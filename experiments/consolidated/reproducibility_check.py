"""Cross-machine reproducibility: cases run both in the cloud (Linux, 2 cores) and on the laptop
(Windows 11, 20 logical cores), same NumPy/SciPy/QuTiP versions.  Compares iteration counts,
convergence and full-hierarchy residuals method by method.  Writes reproducibility_check.json."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
out = {}
for c in (R / "cloud").glob("*.json"):
    lap = R / f"{c.stem}_laptop.json"
    if not lap.exists():
        continue
    A, B = json.loads(c.read_text()), json.loads(lap.read_text())
    rows = {}
    for m in A["runs"]:
        a = [r for r in A["runs"][m] if r["status"] == "ok"]; b = [r for r in B["runs"][m] if r["status"] == "ok"]
        if not a or not b:
            continue
        rows[m] = dict(its=(a[0]["iterations"], b[0]["iterations"]), converged=(a[0]["converged"], b[0]["converged"]),
                       res_inf=(a[0]["res_inf"], b[0]["res_inf"]),
                       res_rel_diff=abs(a[0]["res_inf"] - b[0]["res_inf"]) / max(a[0]["res_inf"], 1e-300),
                       its_equal_within_machine=len({r["iterations"] for r in a + b}) == 1)
    out[c.stem] = rows
    for m, r in rows.items():
        print(f"{c.stem:14s} {m:22s} its {r['its']} conv {r['converged']} res {r['res_inf'][0]:.3e} / {r['res_inf'][1]:.3e} rel diff {r['res_rel_diff']:.1e}")
(R.parent / "reproducibility_check.json").write_text(json.dumps(out, indent=1))
