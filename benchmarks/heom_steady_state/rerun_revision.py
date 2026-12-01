"""Re-runs of revision_checks cases that were killed by the 7 GB memory limit when
run in one long process, each case now in its own process (see revision_checks.py)."""
import gc, json, sys, time
import numpy as np
sys.path.insert(0, ".")
import revision_checks as rc, bench

what = sys.argv[1]


def reduced_gmres_bj(L, labels, dim=4):
    """Matrix-free reduced GMRES (restart 100, rtol 1e-12) with block-Jacobi blocks of S."""
    import scipy.sparse.linalg as spla
    t0 = time.perf_counter()
    keep, last, A, B, C, Dinv, _ = rc.reduced_parts(L, labels, dim)
    BDC = (B @ Dinv @ C).tolil(); BDC[0, :] = 0
    P = rc.block_diag_inv(rc.with_trace_row(A, dim) - BDC.tocsr(), dim * dim, identity_first=True)
    del BDC
    op = rc.reduced_operator(A, B, C, Dinv, dim)
    x, info, its = rc.gmres_solve(op, A.shape[0], M=P)
    y = np.zeros(L.shape[0], dtype=complex); y[keep] = x; y[last] = -(Dinv @ (C @ x))
    return y, its, info, time.perf_counter() - t0

if what == "acc74it":
    s, nup, _ = bench.build(7, 4); lab = list(s.ados.labels); L = rc.generator(s); del s; gc.collect()
    y, its, info, dt = reduced_gmres_bj(L, lab)
    rec = dict(Nk=7, depth=4, unknowns=int(L.shape[0]), method="reduced GMRES + block Jacobi",
               seconds=dt, iterations=its, converged=info == 0, n_up=bench.n_up_of(y, 4, nup), **rc.metrics(L, y, 4))
    print(json.dumps(rec)); open("results/revision_acc74.json", "w").write(json.dumps(rec, indent=1))
elif what == "acc74":
    s, nup, _ = bench.build(7, 4); lab = list(s.ados.labels); L = rc.generator(s); del s; gc.collect()
    t0 = time.perf_counter(); y, lu, Snnz, tinv = rc.solve_reduced_direct(L, lab, 4); dt = time.perf_counter() - t0
    rec = dict(Nk=7, depth=4, unknowns=int(L.shape[0]), reduced_s=dt, lu_nnz=lu, S_nnz=Snnz, block_inverse_s=tinv,
               n_up=bench.n_up_of(y, 4, nup), **rc.metrics(L, y, 4))
    print(json.dumps(rec)); open("results/revision_acc74.json", "w").write(json.dumps(rec, indent=1))
elif what == "transport":
    V, depth = float(sys.argv[2]), int(sys.argv[3])
    s, (nup, ndn) = rc.build_two_lead(3, depth, bench.U, V)
    L = rc.generator(s); lab = list(s.ados.labels)
    if depth >= 4:
        y, its, info, dt = reduced_gmres_bj(L, lab); extra = dict(method="reduced GMRES + block Jacobi", iterations=its)
    else:
        t0 = time.perf_counter(); y, *_ = rc.solve_reduced_direct(L, lab, 4); dt = time.perf_counter() - t0; extra = {}
    rec = dict(U_meV=bench.U, V_meV=V, Nk=3, depth=depth, unknowns=int(L.shape[0]), reduced_s=dt, **extra,
               I_L=rc.lead_current(s, y, "L", 4), I_R=rc.lead_current(s, y, "R", 4), **rc.metrics(L, y, 4))
    if depth <= 3:
        t0 = time.perf_counter(); yf, *_ = rc.solve_full_direct(L, 4); rec["full_s"] = time.perf_counter() - t0
        rec["I_L_full"] = rc.lead_current(s, yf, "L", 4); rec["current_abs_diff"] = abs(rec["I_L"] - rec["I_L_full"])
        rec["rel_vec_err"] = float(np.linalg.norm(y - yf) / np.linalg.norm(yf))
    print(json.dumps(rec))
    with open("results/revision_transport_rerun.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
elif what == "setup":
    out = []
    for nk, depth in [(3, 4), (7, 3), (5, 4)]:
        s, _, _ = bench.build(nk, depth); lab = list(s.ados.labels); L = rc.generator(s)
        ts = []
        for _ in range(5):
            gc.collect(); t0 = time.perf_counter(); rc.reduced_parts(L, lab, 4); ts.append(time.perf_counter() - t0)
        out.append(dict(Nk=nk, depth=depth, reduction_setup_median_s=float(np.median(ts)), all=ts)); print(out[-1])
    open("results/revision_setup.json", "w").write(json.dumps(out, indent=1))
