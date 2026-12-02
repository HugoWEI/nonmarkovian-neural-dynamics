"""Summarise results.jsonl into the numbers quoted in Appendix B.

Usage: python experiments/second_elimination/summarise_appB.py
"""
import json
from pathlib import Path

R = [json.loads(l) for l in open(Path(__file__).with_name("results.jsonl"))]
R2 = [r for r in R if r["method"].startswith("R2_m")]
EX = [r for r in R if r["method"] == "R2ex"]

ratios = [r["est_over_true"] for r in R2]
print(f"a-posteriori estimate / true error: {min(ratios):.3f}-{max(ratios):.3f} over {len(R2)} one-shot runs")
for r in R2:
    if "rho_I_minus_PS" in r:
        print(f"{r['case']} m={r['m']}: contraction (last step) {r['rc_contraction_last']:.3g}, "
              f"median {r['rc_contraction_median']:.3g}, rho(I-P S_E) {r['rho_I_minus_PS']:.4g}")
print(f"max |Tr rho_0 - 1| over every step of every run: {max(r['max_trace_err'] for r in R2):.1e}")
one = [v for r in R2 for k, v in r["oneshot_obs_rel_err"].items() if k != "current_L"]
print(f"one-shot relative errors of <n_up>, <n_up n_dn>: {min(one):.1e}-{max(one):.1e}")
for r in R2:
    if "current_L" in r["oneshot_obs_rel_err"]:
        print(f"{r['case']} m={r['m']}: one-shot current error {100 * r['oneshot_obs_rel_err']['current_L']:.3g}%")
steps = [r["rc_steps"] for r in R2]
fin = [v for r in R2 for v in r["final_obs_rel_err"].values()]
print(f"residual-correction steps: {min(steps)}-{max(steps)}; all converged: {all(r['rc_converged'] for r in R2)}; "
      f"final observables vs direct: max rel {max(fin):.1e}")
for r in EX:
    print(f"exact second Schur complement {r['case']} ({r['full_unknowns']} unknowns): "
          f"{r['seconds']:.2f} s, +{r['peak_increase_MiB']:.0f} MiB, rel err z {r['rel_err_z']:.1e}")
