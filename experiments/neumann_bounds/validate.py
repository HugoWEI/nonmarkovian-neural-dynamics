import json, numpy as np
D=json.load(open("sweep_out.json")); bad=0; checks=0
for o in D:
    if "error" in o: print("ERR",o["model"]); continue
    n=o["model"]["n"]; B=o["bounds"]
    for l,lv in o["levels"].items():
        r=lv["rho"]; tol=1e-9
        ub={"Pex":lv["perron_exact"],"rowsum":lv["rowsum_exact"],"logP":lv["lognorm_perron"],"logR":lv["lognorm_rowsum"],
            "rec":B["recursive"].get(l, np.inf)}
        if int(l)==n-1:
            for k in ["prelim_raw","prelim_kappa","bos_uniform","individual_rowsum","individual_perron"]:
                if k in B: ub[k]=B[k]
        for k,v in ub.items():
            checks+=1
            if v < r-tol: bad+=1; print("VIOLATION",o["model"],l,k,v,r)
        for k in ["lower_tr2","lower_tr4"]:
            checks+=1
            if lv[k]>r+tol: bad+=1; print("LB VIOLATION",o["model"],l,k,lv[k],r)
        # ordering logP >= Pex (should hold: ||M^-1 E|| <= ||E||/delta)
        if lv["lognorm_perron"] < lv["perron_exact"]-1e-9: print("order?",o["model"],l)
print("checks",checks,"violations",bad)
