"""Additional checks requested in the manuscript review (December 2026).

Subcommands (each writes results/revision_<name>.json, saved after every case):

  accuracy   full-hierarchy residuals, trace error, relative full-vector error,
             timing dispersion (5 repeats), peak memory and LU fill-in,
             QuTiP direct solve vs reduced direct solve.
  iterative  GMRES (restart 100) on the full and the reduced system, without
             and with a block-Jacobi preconditioner (the local-block
             preconditioner of Kaspar and Thoss), plus a reimplementation of
             the Kaspar--Thoss iteration (preconditioned CG on the normal
             equations) on both systems; iterations, time per iteration,
             residuals, peak memory.
  transport  two-lead geometry with a bias: stationary currents and
             occupations, full vs reduced, depth convergence, and a U = 0
             check against the exact Landauer current.
  nondiag    serial double quantum dot with interdot hopping (system
             Hamiltonian not diagonal in the occupation basis): spinless
             (d = 4) and spinful (d = 16) variants.
  quench     cost of the correlated initial state (full direct vs reduced)
             against the cost of the subsequent 6 ps propagation.

Peak memory is measured in a forked child process as the increase of the
resident-set high-water mark (Linux VmHWM, reset through /proc/self/clear_refs
after malloc_trim) over the resident size just before the solve, so it excludes the generator,
which stays resident in all variants.  Times exclude generator construction.

Usage: OPENBLAS_NUM_THREADS=1 python revision_checks.py <subcommand> [--quick]
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (model definition shared with the paper benchmarks)

HBAR = bench.HBAR
RESULTS = HERE / "results"


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def generator(solver):
    return solver.rhs(0.0).data.as_scipy().tocsr().astype(np.complex128)


def split(labels, block):
    tiers = np.array([sum(l) for l in labels])
    top = tiers.max()
    keep, last = np.flatnonzero(tiers < top), np.flatnonzero(tiers == top)
    ex = lambda a: (a[:, None] * block + np.arange(block)).reshape(-1)
    return ex(keep), ex(last)


def block_diag_inv(M, block, identity_first=False):
    """Inverse of the block-diagonal part of M (blocks of size ``block``).
    identity_first: use the identity for the first block (the physical density
    operator), as in the Kaspar-Thoss preconditioner, whose tier-0 block
    -i[H_S, .] is singular."""
    M = sp.csr_matrix(M)
    n = M.shape[0] // block
    coo = M.tocoo()
    m = (coo.row // block) == (coo.col // block)
    dense = np.zeros((n, block, block), dtype=complex)
    dense[coo.row[m] // block, coo.row[m] % block, coo.col[m] % block] = coo.data[m]
    if identity_first:
        dense[0] = np.eye(block)
    inv = np.linalg.inv(dense)
    return sp.block_diag([sp.csr_array(b) for b in inv], format="csr")


def with_trace_row(M, dim):
    """Replace row 0 by the trace functional (Tr rho_0 = 1)."""
    M = sp.lil_matrix(M)
    M[0, :] = 0
    for i in range(dim):
        M[0, i * dim + i] = 1.0
    return M.tocsr()


def rhs_vec(n):
    b = np.zeros(n, dtype=complex)
    b[0] = 1.0
    return b


def metrics(L, y, dim, y_ref=None):
    r = L @ y
    out = dict(res_inf=float(np.abs(r).max()),
               # relative residual: ||L y||_inf / (||L||_inf ||y||_inf)
               res_rel=float(np.abs(r).max() / (spla.norm(L, np.inf) * np.abs(y).max())),
               trace_err=float(abs(sum(y[i * dim + i] for i in range(dim)) - 1.0)))
    if y_ref is not None:
        out["rel_vec_err"] = float(np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref))
        out["max_abs_diff"] = float(np.abs(y - y_ref).max())
    return out


def _vm(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024.0  # MiB
    return float("nan")


def _child(conn, fn, args):
    try:
        gc.collect()
        import ctypes  # return freed heap pages to the OS so that new allocations show in RSS
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        base = _vm("VmRSS:")
        t0 = time.perf_counter()
        out = fn(*args)
        dt = time.perf_counter() - t0
        conn.send(("ok", dt, _vm("VmHWM:") - base, out))
    except MemoryError:
        conn.send(("oom", None, None, None))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", None, None, repr(e)))
    conn.close()


def run_measured(fn, *args, timeout=3600):
    """Run fn(*args) in a forked child; return (status, seconds, peak_MiB, result)."""
    ctx = mp.get_context("fork")
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(b, fn, args))
    p.start()
    res = ("timeout", None, None, None)
    if a.poll(timeout):
        try:
            res = a.recv()
        except EOFError:
            res = ("killed", None, None, None)
    p.join(5)
    if p.is_alive():
        p.kill()
    elif p.exitcode and res[0] == "timeout":
        res = ("killed (exit %d, likely out of memory)" % p.exitcode, None, None, None)
    return res


def env_info():
    import qutip
    return dict(machine=platform.platform(), processor=platform.processor(),
                cores=os.cpu_count(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, qutip=qutip.__version__,
                OPENBLAS_NUM_THREADS=os.environ.get("OPENBLAS_NUM_THREADS"),
                date=time.strftime("%Y-%m-%d"))


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"revision_{name}.json").write_text(json.dumps(data, indent=1, default=float))


# --------------------------------------------------------------------------- #
# solvers
# --------------------------------------------------------------------------- #
def solve_full_direct(L, dim):
    Lt = with_trace_row(L, dim).tocsc()
    lu = spla.splu(Lt)
    y = lu.solve(rhs_vec(L.shape[0]))
    return y, int(lu.L.nnz + lu.U.nnz), int(Lt.nnz)


def reduced_parts(L, labels, dim):
    block = dim * dim
    keep, last = split(labels, block)
    A = L[keep][:, keep]; B = L[keep][:, last]
    C = L[last][:, keep]; D = L[last][:, last]
    t0 = time.perf_counter()
    Dinv = block_diag_inv(D, block)
    t_inv = time.perf_counter() - t0
    return keep, last, A.tocsr(), B.tocsr(), C.tocsr(), Dinv, t_inv


def solve_reduced_direct(L, labels, dim):
    keep, last, A, B, C, Dinv, t_inv = reduced_parts(L, labels, dim)
    S = with_trace_row((A - B @ Dinv @ C), dim).tocsc()
    lu = spla.splu(S)
    x = lu.solve(rhs_vec(S.shape[0]))
    y = np.zeros(L.shape[0], dtype=complex)
    y[keep] = x
    y[last] = -(Dinv @ (C @ x))
    return y, int(lu.L.nnz + lu.U.nnz), int(S.nnz), t_inv


class Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, _):
        self.n += 1


def gmres_solve(op, n, M=None, rtol=1e-12, atol=1e-14, restart=100, maxiter=60):
    cnt = Counter()
    x, info = spla.gmres(op, rhs_vec(n), rtol=rtol, atol=atol, restart=restart,
                         maxiter=maxiter, M=M, callback=cnt, callback_type="pr_norm")
    return x, info, cnt.n


def full_operator(L, dim):
    Lt = with_trace_row(L, dim)
    return Lt


def reduced_operator(A, B, C, Dinv, dim):
    tr = np.array([i * dim + i for i in range(dim)])

    def mv(x):
        out = A @ x - B @ (Dinv @ (C @ x))
        out[0] = x[tr].sum()           # trace condition replaces row 0
        return out
    return spla.LinearOperator(A.shape, matvec=mv, dtype=complex)


def cgls(op, opH, b, Minv=None, MinvH=None, rtol=1e-12, maxiter=20000, tmax=900):
    """Preconditioned CG on the normal equations (CGLS form), right preconditioning:
    solve min ||A M^{-1} z - b||, x = M^{-1} z.  Mirrors Kaspar & Thoss (CGNE with
    a block-local preconditioner).  Stops on ||b - A x|| <= rtol ||b||."""
    Ap = (lambda v: op(Minv @ v)) if Minv is not None else op
    ApH = (lambda v: MinvH @ opH(v)) if Minv is not None else opH
    z = np.zeros_like(b); r = b.copy(); s = ApH(r); p = s.copy()
    gamma = np.vdot(s, s).real; nb = np.linalg.norm(b); t0 = time.perf_counter()
    k = 0
    for k in range(1, maxiter + 1):
        q = Ap(p)
        alpha = gamma / np.vdot(q, q).real
        z += alpha * p; r -= alpha * q
        if np.linalg.norm(r) <= rtol * nb or time.perf_counter() - t0 > tmax:
            break
        s = ApH(r); g2 = np.vdot(s, s).real
        p = s + (g2 / gamma) * p; gamma = g2
    x = Minv @ z if Minv is not None else z
    return x, k, float(np.linalg.norm(r) / nb)


# --------------------------------------------------------------------------- #
# 1. accuracy, memory, timing dispersion
# --------------------------------------------------------------------------- #
def cmd_accuracy(quick):
    plan = [(3, 3, True), (3, 4, True), (7, 3, True), (5, 4, False), (7, 4, False)]
    if quick:
        plan = plan[:2]
    out = dict(env=env_info(), T_over_Gamma=bench.RATIO, mu_meV=bench.MU,
               repeats=5, cases=[])
    for nk, depth, do_full in plan:
        solver, nup, _ = bench.build(nk, depth)
        labels = list(solver.ados.labels)
        L = generator(solver)
        rec = dict(Nk=nk, depth=depth, unknowns=int(L.shape[0]), nnz_L=int(L.nnz))
        reps = 1 if L.shape[0] > 300_000 else 5
        # reduced: timing repeats in-process, memory in a forked child
        ts = []
        for _ in range(reps):
            gc.collect(); t0 = time.perf_counter()
            y_red, lu_nnz_red, S_nnz, t_inv = solve_reduced_direct(L, labels, 4)
            ts.append(time.perf_counter() - t0)
        rec["reduced"] = dict(times=ts, median=float(np.median(ts)),
                              min=float(min(ts)), max=float(max(ts)),
                              S_nnz=S_nnz, lu_nnz=lu_nnz_red, block_inverse_s=t_inv)
        st, _, peak, _ = run_measured(lambda: (solve_reduced_direct(L, labels, 4), None)[1])
        rec["reduced"]["peak_MiB"] = peak
        y_ref = None
        if do_full:
            ts = []
            for _ in range(reps):
                gc.collect(); t0 = time.perf_counter()
                y_full, lu_nnz_full, Lt_nnz = solve_full_direct(L, 4)
                ts.append(time.perf_counter() - t0)
            st, _, peak, _ = run_measured(lambda: (solve_full_direct(L, 4), None)[1])
            rec["full"] = dict(times=ts, median=float(np.median(ts)), min=float(min(ts)),
                               max=float(max(ts)), lu_nnz=lu_nnz_full, peak_MiB=peak,
                               **metrics(L, y_full, 4))
            y_ref = y_full
            rec["speedup_median"] = rec["full"]["median"] / rec["reduced"]["median"]
            rec["memory_ratio"] = (rec["full"]["peak_MiB"] / rec["reduced"]["peak_MiB"]
                                   if rec["reduced"]["peak_MiB"] else None)
        rec["reduced"].update(metrics(L, y_red, 4, y_ref))
        rec["n_up_reduced"] = bench.n_up_of(y_red, 4, nup)
        out["cases"].append(rec)
        print(json.dumps(rec, default=float), flush=True)
        save("accuracy", out)
        del L, solver; gc.collect()


# --------------------------------------------------------------------------- #
# 2. iterative solvers and preconditioning
# --------------------------------------------------------------------------- #
def cmd_iterative(quick):
    plan = [(3, 4), (7, 3), (5, 4)] if not quick else [(3, 3)]
    out = dict(env=env_info(), T_over_Gamma=bench.RATIO, mu_meV=bench.MU,
               gmres=dict(restart=100, rtol=1e-12, atol=1e-14),
               cg_normal=dict(rtol=1e-10, maxiter=20000, time_limit_s=300), cases=[])
    for nk, depth in plan:
        solver, nup, _ = bench.build(nk, depth)
        labels = list(solver.ados.labels)
        L = generator(solver)
        n = L.shape[0]
        y_ref, *_ = solve_reduced_direct(L, labels, 4)  # exact reference
        rec = dict(Nk=nk, depth=depth, unknowns=int(n))
        keep, last, A, B, C, Dinv, _ = reduced_parts(L, labels, 4)
        m = len(keep)
        rec["reduced_unknowns"] = int(m)
        Lt = full_operator(L, 4)

        def recon(x):
            y = np.zeros(n, dtype=complex); y[keep] = x; y[last] = -(Dinv @ (C @ x)); return y

        # preconditioners: block-Jacobi on each ADO's local block (Kaspar-Thoss)
        t0 = time.perf_counter(); Pf = block_diag_inv(Lt, 16, identity_first=True); tpf = time.perf_counter() - t0
        t0 = time.perf_counter()
        BDC = (B @ Dinv @ C).tolil(); BDC[0, :] = 0
        S_blocks = with_trace_row(A, 4) - BDC.tocsr()   # only its block diagonal is kept
        Pr = block_diag_inv(S_blocks, 16, identity_first=True); tpr = time.perf_counter() - t0
        Sop = reduced_operator(A, B, C, Dinv, 4)

        variants = {
            "full": lambda: gmres_solve(Lt, n),
            "full+BJ": lambda: gmres_solve(Lt, n, M=Pf),
            "reduced": lambda: gmres_solve(Sop, m),
            "reduced+BJ": lambda: gmres_solve(Sop, m, M=Pr),
        }
        for name, fn in variants.items():
            gc.collect(); t0 = time.perf_counter(); x, info, its = fn(); dt = time.perf_counter() - t0
            y = x if name.startswith("full") else recon(x)
            st, _, peak, _ = run_measured(lambda: (fn(), None)[1])
            rec[name] = dict(seconds=dt, iterations=its, converged=(info == 0),
                             s_per_iteration=dt / max(its, 1), peak_MiB=peak,
                             **metrics(L, y, 4, y_ref))
            print(name, json.dumps(rec[name], default=float), flush=True)
        rec["preconditioner_setup_s"] = dict(full=tpf, reduced=tpr)

        # Kaspar-Thoss style: preconditioned CG on normal equations
        LtH = Lt.conj().T.tocsr()
        PfH = Pf.conj().T.tocsr()

        # remove row-0 contribution of A in mv/adjoint consistently
        A0 = A.tolil(); A0[0, :] = 0; A0 = A0.tocsr()
        B0 = B.tolil(); B0[0, :] = 0; B0 = B0.tocsr()

        def Smv(x):
            o = A0 @ x - B0 @ (Dinv @ (C @ x)); o[0] = x[[0, 5, 10, 15]].sum(); return o

        def SmvH(v):
            w0 = v[0]; o = A0.conj().T @ v - C.conj().T @ (Dinv.conj().T @ (B0.conj().T @ v))
            o[[0, 5, 10, 15]] += w0; return o
        PrH = Pr.conj().T.tocsr()
        cg_variants = {
            "CGNE+BJ full (Kaspar-Thoss, no closure)": (lambda v: Lt @ v, lambda v: LtH @ v, Pf, PfH, n, False),
            "CGNE+BJ reduced (Kaspar-Thoss, with closure)": (Smv, SmvH, Pr, PrH, m, True),
        }
        for name, (mv, mvH, P, PH, size, red) in cg_variants.items():
            gc.collect(); t0 = time.perf_counter()
            x, its, rr = cgls(mv, mvH, rhs_vec(size), P, PH, rtol=1e-10, tmax=300)
            dt = time.perf_counter() - t0
            y = recon(x) if red else x
            rec[name] = dict(seconds=dt, iterations=its, final_rel_res=rr,
                             s_per_iteration=dt / max(its, 1), **metrics(L, y, 4, y_ref))
            print(name, json.dumps(rec[name], default=float), flush=True)
        out["cases"].append(rec)
        save("iterative", out)
        del L, solver; gc.collect()


# --------------------------------------------------------------------------- #
# 3. two-lead transport
# --------------------------------------------------------------------------- #
def build_two_lead(nk, depth, U_meV, V_meV, ratio=bench.RATIO, eps_meV=None):
    from qutip import destroy, qeye, sigmaz, tensor
    from qutip.solver.heom import HEOMSolver, LorentzianPadeBath
    up = tensor(destroy(2), qeye(2)); dn = tensor(sigmaz(), destroy(2))
    nup, ndn = up.dag() * up, dn.dag() * dn
    eps = -U_meV / 2 if eps_meV is None else eps_meV
    H = (eps / HBAR) * (nup + ndn) + (U_meV / HBAR) * nup * ndn
    G = bench.GAMMA / 2  # Gamma_L = Gamma_R = Gamma/2, total broadening as one-lead model
    baths = []
    for s, op in (("up", up), ("dn", dn)):
        for lead, mu in (("L", V_meV / 2), ("R", -V_meV / 2)):
            baths.append(LorentzianPadeBath(op, G / HBAR, bench.W / HBAR, mu / HBAR,
                                            ratio * bench.GAMMA / HBAR, nk, tag=(lead, s)))
    solver = HEOMSolver(H, baths, max_depth=depth,
                        options={"progress_bar": "", "normalize_output": False})
    return solver, (nup, ndn)


def lead_current(solver, y, lead, dim):
    """Particle current out of lead ``lead`` (QuTiP-BoFiN tutorial convention),
    from the first-tier ADOs.  Returns electrons per ps."""
    ados = solver.ados
    total = 0.0
    for idx, label in enumerate(ados.labels):
        if sum(label) != 1:
            continue
        (exp,) = ados.exps(label)
        if exp.tag[0] != lead:
            continue
        aux = y[idx * dim * dim:(idx + 1) * dim * dim].reshape(dim, dim, order="F")
        sign = 1 if exp.type == exp.types["+"] else -1
        op = exp.Q.full() if exp.type == exp.types["+"] else exp.Q.dag().full()
        total += sign * np.trace(op @ aux)
    return float(np.real(-1j * total))


def landauer_current(V_meV, ratio=bench.RATIO, eps=0.0):
    """Exact U = 0 particle current per spin (electrons/ps) for the same Lorentzian leads."""
    from scipy.integrate import quad
    G = bench.GAMMA / 2; W = bench.W; T = ratio * bench.GAMMA
    muL, muR = V_meV / 2, -V_meV / 2

    def f(w, mu):
        return 0.5 * (1 - np.tanh((w - mu) / (2 * T)))

    def integrand(w):
        GL = G * W**2 / ((w - muL)**2 + W**2); GR = G * W**2 / ((w - muR)**2 + W**2)
        sig = G * W / 2 / (w - muL + 1j * W) + G * W / 2 / (w - muR + 1j * W)
        g = 1.0 / (w - eps - sig)
        return GL * GR * abs(g)**2 * (f(w, muL) - f(w, muR))
    lo, hi = min(muL, muR) - 60 * T, max(muL, muR) + 60 * T  # f_L - f_R vanishes outside
    val, _ = quad(integrand, lo, hi, points=[muL, muR, eps], limit=2000, epsabs=0, epsrel=1e-12)
    return val / (2 * np.pi) / HBAR  # meV/hbar -> 1/ps


def cmd_transport(quick):
    out = dict(env=env_info(), T_over_Gamma=bench.RATIO, Gamma_L=bench.GAMMA / 2,
               Gamma_R=bench.GAMMA / 2, W_meV=bench.W, checks=[], cases=[])
    # (a) U = 0: depth 2 is exact for a noninteracting level; compare with Landauer
    for nk in ([3] if quick else [3, 5, 7]):
        solver, (nup, ndn) = build_two_lead(nk, 2, 0.0, 0.1, eps_meV=0.0)
        L = generator(solver); labels = list(solver.ados.labels)
        y, *_ = solve_reduced_direct(L, labels, 4)
        IL = lead_current(solver, y, "L", 4); IR = lead_current(solver, y, "R", 4)
        exact = 2 * landauer_current(0.1, eps=0.0)
        # lead_current is the particle current out of the system into lead L
        # (QuTiP-BoFiN convention), so the transmitted current from L to R is -I_L.
        chk = dict(U=0.0, V_meV=0.1, Nk=nk, depth=2, I_L=IL, I_R=IR, I_exact=exact,
                   rel_err=abs(-IL - exact) / abs(exact), conservation=abs(IL + IR) / abs(IL))
        out["checks"].append(chk); print(json.dumps(chk), flush=True); save("transport", out)
    # (b) interacting Anderson impurity under bias: full vs reduced, depth convergence
    Vs = [0.05, 0.2] if quick else [0.05, 0.1, 0.2, 0.4]
    plan = [(3, 2, True), (3, 3, True), (3, 4, False)] if not quick else [(3, 2, True), (3, 3, True)]
    for V in Vs:
        for nk, depth, do_full in plan:
            solver, (nup, ndn) = build_two_lead(nk, depth, bench.U, V)
            L = generator(solver); labels = list(solver.ados.labels)
            t0 = time.perf_counter(); y, *_ = solve_reduced_direct(L, labels, 4)
            t_red = time.perf_counter() - t0
            rec = dict(U_meV=bench.U, V_meV=V, Nk=nk, depth=depth, unknowns=int(L.shape[0]),
                       reduced_s=t_red, I_L=lead_current(solver, y, "L", 4),
                       I_R=lead_current(solver, y, "R", 4),
                       n_up=float(np.real(np.trace(nup.full() @ y[:16].reshape(4, 4, order="F")))))
            if do_full:
                t0 = time.perf_counter(); y_full, *_ = solve_full_direct(L, 4)
                rec["full_s"] = time.perf_counter() - t0
                rec["I_L_full"] = lead_current(solver, y_full, "L", 4)
                rec["n_up_full"] = float(np.real(np.trace(nup.full() @ y_full[:16].reshape(4, 4, order="F"))))
                rec.update({k: v for k, v in metrics(L, y, 4, y_full).items()})
                rec["current_abs_diff"] = abs(rec["I_L"] - rec["I_L_full"])
            else:
                rec.update(metrics(L, y, 4))
            out["cases"].append(rec); print(json.dumps(rec), flush=True); save("transport", out)
            del L, solver; gc.collect()


# --------------------------------------------------------------------------- #
# 4. non-diagonal system Hamiltonian: serial double quantum dot
# --------------------------------------------------------------------------- #
def build_ddot(nk, depth, spinful, V_meV=0.1, t_meV=0.2, U12_meV=0.5, U_meV=1.0, pair_meV=0.0, bx_meV=0.0):
    """pair_meV: pairing term pair*(d1 d2 + h.c.) (spinless) or pair*(d1up d2dn + d2up d1dn + h.c.)
    (spinful), which breaks particle-number conservation but keeps fermion parity.
    bx_meV: transverse field bx*sum_i (d_i,up^dag d_i,dn + h.c.) (spinful), which breaks S_z;
    with pairing, only fermion parity is conserved."""
    from qutip import destroy, qeye, sigmaz, tensor
    from qutip.solver.heom import HEOMSolver, LorentzianPadeBath
    modes = 4 if spinful else 2
    ops = []
    for k in range(modes):  # Jordan-Wigner
        ops.append(tensor(*([sigmaz()] * k + [destroy(2)] + [qeye(2)] * (modes - k - 1))))
    n = [o.dag() * o for o in ops]
    if spinful:   # modes: (1 up, 1 dn, 2 up, 2 dn)
        d1, d2 = [ops[0], ops[1]], [ops[2], ops[3]]
        H = sum(((-U_meV / 2) / HBAR) * n[k] for k in range(4))
        H += (U_meV / HBAR) * (n[0] * n[1] + n[2] * n[3])
        H += (U12_meV / HBAR) * (n[0] + n[1]) * (n[2] + n[3])
        H += (t_meV / HBAR) * sum(a.dag() * b + b.dag() * a for a, b in zip(d1, d2))
        if pair_meV:
            P = ops[0] * ops[3] + ops[2] * ops[1]
            H += (pair_meV / HBAR) * (P + P.dag())
        if bx_meV:
            F = ops[0].dag() * ops[1] + ops[2].dag() * ops[3]
            H += (bx_meV / HBAR) * (F + F.dag())
        coupled = [("L", d1, V_meV / 2), ("R", d2, -V_meV / 2)]
    else:
        d1, d2 = [ops[0]], [ops[1]]
        H = (0.1 / HBAR) * n[0] - (0.1 / HBAR) * n[1] + (U12_meV / HBAR) * n[0] * n[1]
        H += (t_meV / HBAR) * (ops[0].dag() * ops[1] + ops[1].dag() * ops[0])
        if pair_meV:
            P = ops[0] * ops[1]
            H += (pair_meV / HBAR) * (P + P.dag())
        coupled = [("L", d1, V_meV / 2), ("R", d2, -V_meV / 2)]
    baths = []
    for lead, dops, mu in coupled:
        for j, op in enumerate(dops):
            baths.append(LorentzianPadeBath(op, bench.GAMMA / HBAR, bench.W / HBAR, mu / HBAR,
                                            bench.RATIO * bench.GAMMA / HBAR, nk, tag=(lead, j)))
    solver = HEOMSolver(H, baths, max_depth=depth,
                        options={"progress_bar": "", "normalize_output": False})
    return solver, H, 2 ** modes


def cmd_nondiag(quick):
    out = dict(env=env_info(), T_over_Gamma=bench.RATIO, V_meV=0.1, t_meV=0.2, cases=[])
    plan = [(False, 3, 3, True), (False, 3, 4, True), (False, 3, 5, False),
            (True, 1, 2, True), (True, 1, 3, False), (True, 2, 2, True)]
    if quick:
        plan = plan[:1] + plan[3:4]
    for spinful, nk, depth, do_full in plan:
        solver, H, dim = build_ddot(nk, depth, spinful)
        L = generator(solver); labels = list(solver.ados.labels)
        block = dim * dim
        keep, last = split(labels, block)
        D = L[last][:, last]
        Dc = D.tocoo()
        rec = dict(spinful=spinful, d=dim, Nk=nk, depth=depth, ados=len(labels),
                   unknowns=int(L.shape[0]), reduced_unknowns=int(len(keep)),
                   H_offdiag_norm=float(np.abs(H.full() - np.diag(np.diag(H.full()))).max()),
                   D_scalar_diagonal=bool(np.all(Dc.row == Dc.col)),
                   D_intra_ADO_only=bool(np.all(Dc.row // block == Dc.col // block)))
        gc.collect(); t0 = time.perf_counter()
        y, lu_nnz, S_nnz, t_inv = solve_reduced_direct(L, labels, dim)
        rec["reduced"] = dict(seconds=time.perf_counter() - t0, block_inverse_s=t_inv,
                              S_nnz=S_nnz, lu_nnz=lu_nnz)
        st, _, peak, _ = run_measured(lambda: (solve_reduced_direct(L, labels, dim), None)[1])
        rec["reduced"]["peak_MiB"] = peak
        rec["I_L"] = lead_current(solver, y, "L", dim)
        rec["I_R"] = lead_current(solver, y, "R", dim)
        y_ref = None
        if do_full:
            st, dt, peak, res = run_measured(lambda: solve_full_direct(L, dim)[1:], timeout=1800)
            if st == "ok":
                gc.collect(); t0 = time.perf_counter()
                y_full, lu_full, _ = solve_full_direct(L, dim)
                rec["full"] = dict(seconds=time.perf_counter() - t0, lu_nnz=lu_full, peak_MiB=peak,
                                   **metrics(L, y_full, dim))
                rec["I_L_full"] = lead_current(solver, y_full, "L", dim)
                y_ref = y_full
                rec["speedup"] = rec["full"]["seconds"] / rec["reduced"]["seconds"]
            else:
                rec["full"] = dict(status=st)
        rec["reduced"].update(metrics(L, y, dim, y_ref))
        out["cases"].append(rec); print(json.dumps(rec, default=float), flush=True); save("nondiag", out)
        del L, solver; gc.collect()


# --------------------------------------------------------------------------- #
# 5. quench workflow: initial state vs propagation
# --------------------------------------------------------------------------- #
def cmd_quench(quick):
    from scipy.integrate import solve_ivp
    plan = [(3, 3, True), (3, 4, True), (7, 3, True), (5, 4, False)]
    if quick:
        plan = plan[:1]
    out = dict(env=env_info(), T_over_Gamma=bench.RATIO, t_final_ps=6.0,
               integrator="DOP853 rtol=1e-10 atol=1e-12", cases=[])
    old_mu = bench.MU
    for nk, depth, do_full in plan:
        bench.MU = 0.0
        eq, nup, _ = bench.build(nk, depth)
        bench.MU = 0.05
        qs, _, _ = bench.build(nk, depth)
        bench.MU = old_mu
        L_eq, L_q = generator(eq), generator(qs)
        labels = list(eq.ados.labels)
        rec = dict(Nk=nk, depth=depth, unknowns=int(L_eq.shape[0]))
        t0 = time.perf_counter(); y0, *_ = solve_reduced_direct(L_eq, labels, 4)
        rec["init_reduced_s"] = time.perf_counter() - t0
        if do_full:
            t0 = time.perf_counter(); solve_full_direct(L_eq, 4)
            rec["init_full_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        sol = solve_ivp(lambda t, y: L_q @ y, (0.0, 6.0), y0, t_eval=np.linspace(0, 6, 81),
                        method="DOP853", rtol=1e-10, atol=1e-12)
        rec["propagation_s"] = time.perf_counter() - t0
        rec["rhs_evaluations"] = int(sol.nfev)
        if do_full:
            rec["workflow_speedup"] = ((rec["init_full_s"] + rec["propagation_s"])
                                       / (rec["init_reduced_s"] + rec["propagation_s"]))
        out["cases"].append(rec); print(json.dumps(rec), flush=True); save("quench", out)
        del L_eq, L_q, eq, qs; gc.collect()


def cmd_memory(quick):
    """Peak memory of the direct solves (re-measured with malloc_trim, see header)."""
    plan = [(3, 3, True), (3, 4, True), (7, 3, True), (5, 4, False)]
    out = dict(env=env_info(), cases=[])
    for nk, depth, do_full in (plan[:1] if quick else plan):
        solver, nup, _ = bench.build(nk, depth)
        labels = list(solver.ados.labels); L = generator(solver)
        rec = dict(Nk=nk, depth=depth, unknowns=int(L.shape[0]),
                   generator_MiB=(L.data.nbytes + L.indices.nbytes + L.indptr.nbytes) / 2**20)
        st, dt, peak, _ = run_measured(lambda: (solve_reduced_direct(L, labels, 4), None)[1])
        rec["reduced_peak_MiB"], rec["reduced_status"] = peak, st
        if do_full:
            st, dt, peak, _ = run_measured(lambda: (solve_full_direct(L, 4), None)[1])
            rec["full_peak_MiB"], rec["full_status"] = peak, st
        out["cases"].append(rec); print(json.dumps(rec), flush=True); save("memory", out)
        del L, solver; gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["accuracy", "iterative", "transport", "nondiag", "quench", "memory"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    {"accuracy": cmd_accuracy, "iterative": cmd_iterative, "transport": cmd_transport,
     "nondiag": cmd_nondiag, "quench": cmd_quench, "memory": cmd_memory}[a.cmd](a.quick)


if __name__ == "__main__":
    main()
