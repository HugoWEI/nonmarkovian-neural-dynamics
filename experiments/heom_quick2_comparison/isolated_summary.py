"""Rebuild the 'speed' entries of results_laptop_summary.json from the isolated runs
(run_all.sh with JOBS=1 REPEATS=5: results_laptop/{hq2,ours}_t1_j1.jsonl).
Keeps the earlier concurrent (JOBS=4, 3 repeats) medians as 'speed_concurrent'.
Usage: python isolated_summary.py"""
import json, statistics as st
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).parent; OUT = HERE / "results_laptop"
S = json.load(open(HERE / "results_laptop_summary.json"))
if "speed_concurrent" not in S:
    S["speed_concurrent"] = S["speed"]
R = defaultdict(list)
for f, side in (("hq2_t1_j1.jsonl", "HEOM-QUICK2 "), ("ours_t1_j1.jsonl", "ours ")):
    for line in open(OUT / f):
        r = json.loads(line)
        assert r["converged"], r
        R[(r["case"], side + r["method"])].append(r)
speed = []
for (case, method), rs in sorted(R.items()):
    hq = method.startswith("HEOM")
    sol = [r["solver_s"] if hq else r["solver_total_s"] for r in rs]
    e2e = [r["wall_s"] if hq else r["end_to_end_s"] for r in rs]
    asm = None if hq else [r["assembly_s"] for r in rs]
    speed.append(dict(case=case, method=method, runs=len(rs),
        solver_s=st.median(sol), solver_min=min(sol), solver_max=max(sol),
        end_to_end_s=st.median(e2e), end_to_end_min=min(e2e), end_to_end_max=max(e2e),
        assembly_s=None if hq else st.median(asm),
        iterations=rs[0]["iterations"], peak_MiB=st.median(r["peak_rss_MiB"] for r in rs),
        unknowns=rs[0]["n_unknowns_complex"] if hq else rs[0]["unknowns_solved"],
        residual=max(r["final_norm"] for r in rs) if hq else max(r["res_rel"] for r in rs),
        n_up=rs[0]["n_up"]))
S["speed"] = speed
S["note_speed"] = ("speed: isolated runs (one at a time, 1 thread, 5 repeats, WSL2 local machine); "
                   "speed_concurrent: earlier runs with four executing concurrently, 3 repeats.")
json.dump(S, open(HERE / "results_laptop_summary.json", "w"), indent=1)
for r in speed:
    print(r["case"], r["method"], "%.2f (%.2f-%.2f)" % (r["solver_s"], r["solver_min"], r["solver_max"]),
          "%.2f (%.2f-%.2f)" % (r["end_to_end_s"], r["end_to_end_min"], r["end_to_end_max"]), r["assembly_s"], r["peak_MiB"])
