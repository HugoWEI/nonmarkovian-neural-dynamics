"""Table of run_vs_qutip.sh results: best of the repeats per (case, side).
Usage: python summarize_vs_qutip.py RESULTS.jsonl"""
import json, sys, collections
R = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l); R[(r['case'], r['method'])].append(r)
cases = list(dict.fromkeys(k[0] for k in R))
print(f"{'case':12s} {'ADOs':>7s} {'ours unk':>9s} {'its':>4s} {'ours s':>8s} {'QuTiP s':>9s} {'speed-up':>8s} {'ours MiB':>9s} {'QuTiP MiB':>10s} {'|dn_up|':>8s}")
for c in cases:
    o = R.get((c, 'ours'), []); q = R.get((c, 'qutip'), [])
    if not o: continue
    ob = min(o, key=lambda r: r['total_s'])
    qok = [r for r in q if not r.get('failed')]
    if qok:
        qb = min(qok, key=lambda r: r['total_s'])
        qs = f"{qb['total_s']:9.2f}"; sp = f"{qb['total_s']/ob['total_s']:7.0f}x"; qm = f"{qb['peak_rss_MiB']:10.0f}"
        dn = f"{abs(qb['n_up']-ob['n_up']):8.0e}"
    else:
        qs = '   failed' if q else '      ...'; sp = '       '; qm = ' ' * 10; dn = ''
    print(f"{c:12s} {ob['ados']:7d} {ob['unknowns']:9d} {ob['iterations']:4d} {ob['total_s']:8.3f} {qs} {sp} {ob['peak_rss_MiB']:9.0f} {qm} {dn}")
