"""Median-of-repeats speed table from run_hq2.py / run_ours.py JSONL files.
Usage: python summarize.py HQ2.jsonl OURS.jsonl"""
import json, statistics as st, sys
from collections import defaultdict

rows = defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        if "wall_s" in r:   # HEOM-QUICK2
            key = (r["case"], "HEOM-QUICK2 " + r["method"])
            rows[key].append(dict(e2e=r["wall_s"], solver=r["solver_s"], its=r["iterations"], mem=r["peak_rss_MiB"],
                                  res=r["final_norm"], nup=r["n_up"], n=r["n_unknowns_complex"]))
        else:
            key = (r["case"], "ours " + r["method"])
            rows[key].append(dict(e2e=r["end_to_end_s"], solver=r["solver_total_s"], asm=r["assembly_s"],
                                  its=r["iterations"], mem=r["peak_rss_MiB"], res=r["res_rel"], nup=r["n_up"],
                                  n=r["unknowns_solved"]))
med = lambda v: st.median(v) if v else float("nan")
print("| case | method | runs | end-to-end s | solver s | assembly s | iterations | peak MiB | unknowns | residual | <n_up> |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
ref = {}
for (case, m), rs in sorted(rows.items(), key=lambda kv: (int(kv[0][0].split(":")[1]) * 100 + int(kv[0][0].split(":")[2]), kv[0][1])):
    g = lambda k: [x[k] for x in rs if x.get(k) is not None]
    asm = g("asm")
    print(f"| {case} | {m} | {len(rs)} | {med(g('e2e')):.2f} | {med(g('solver')):.2f} | "
          f"{(f'{med(asm):.2f}' if asm else '–')} | {rs[0]['its']} | {med(g('mem')):.0f} | {rs[0]['n']:,} | "
          f"{rs[0]['res']:.1e} | {rs[0]['nup']:.13f} |")
