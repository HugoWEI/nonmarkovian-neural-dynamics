"""Error of <n_up> of each code against the reference of reference_nup.py, per case and method
(mean over repeats).  Usage: python compare_accuracy.py REF.jsonl RUNS.jsonl ..."""
import json, sys
from collections import defaultdict
ref = {json.loads(l)["case"]: json.loads(l)["n_up"] for l in open(sys.argv[1]) if l.strip()}
err = defaultdict(list)
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if r.get("case") in ref and r.get("n_up") is not None and r.get("G", 0.1) == 0.1:
            err[(r["case"], r["method"])].append(abs(r["n_up"] - ref[r["case"]]))
print("| case | method | |<n_up> - reference| |")
print("|---|---|---|")
for (c, m), v in sorted(err.items()):
    print(f"| {c} | {m} | {max(v):.1e} |")
