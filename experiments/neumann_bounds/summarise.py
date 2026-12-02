import json, sys
def f(x):
    return "  inf " if x == float("inf") or x is None else (f"{x:.3g}" if x < 100 else ">100")
for o in json.load(open(sys.argv[1])):
    m = o["model"]
    tag = " ".join(f"{k}={v}" for k, v in m.items())
    if "error" in o:
        print(tag, "ERROR", o["error"][:120]); continue
    B = o["bounds"]; n = m["n"]; top = o["levels"][str(n-1)] if str(n-1) in o["levels"] else o["levels"][n-1]
    lv = o["levels"]
    first = B.get("prelim_raw", B.get("bos_uniform"))
    kap = B.get("prelim_kappa", B.get("bos_uniform"))
    print(f"{tag:55s} K={o['K']:2d} gmin={o['gmin']:.3g} k2={o['kappa2']:.3g} | "
          f"rho={f(top['rho'])} LB={f(max(top['lower_tr2'],top['lower_tr4']))} "
          f"Pex={f(top['perron_exact'])} logP={f(top['lognorm_perron'])} logR={f(top['lognorm_rowsum'])} | uni={f(first)} uni_k={f(kap)} "
          f"ind={f(B['individual_rowsum'])} indP={f(B['individual_perron'])}")
    for l in sorted(lv, key=lambda s: -int(s)):
        if int(l) == n-1: continue
        r = B["recursive"].get(l, B["recursive"].get(int(l)))
        print(f"{'':55s}    level {l}: rho={f(lv[l]['rho'])} Pex={f(lv[l]['perron_exact'])} logP={f(lv[l]['lognorm_perron'])} rec_bound={f(r)}")
