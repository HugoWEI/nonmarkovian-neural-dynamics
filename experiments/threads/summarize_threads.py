"""Table of thread scaling from bench_threads.py output.  Usage: python summarize_threads.py IN.jsonl"""
import json, sys
from collections import defaultdict
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
base = {(r["case"], r["kind"]): r["best_s"] for r in rows if r["threads"] == 1}
print("| case | threads | kind | best s | speed-up | assembly / setup / solve s | its | peak MiB |")
print("|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (r["case"], r["kind"], r["threads"])):
    b = base.get((r["case"], r["kind"]))
    sp = f"{b / r['best_s']:.2f}x" if b else "-"
    print(f"| {r['case']} | {r['threads']} | {r['kind']} | {r['best_s']:.3f} | {sp} | "
          f"{r['assembly_s']:.2f} / {r['setup_s']:.2f} / {r['solve_s']:.2f} | {r['iterations']} | {r['peak_MiB']:.0f} |")
