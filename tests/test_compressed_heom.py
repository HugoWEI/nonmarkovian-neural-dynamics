"""The charge-compressed fermionic HEOM equals QuTiP's generator on the allowed entries,
never couples to the dropped ones, and gives the same stationary state."""
import warnings
import numpy as np
import pytest

qutip = pytest.importorskip("qutip")
from qutip import destroy, qeye, sigmaz, tensor                       # noqa: E402
from qutip.solver.heom import HEOMSolver, LorentzianPadeBath          # noqa: E402

from nonmarkovian_neural_dynamics.compressed_heom import (            # noqa: E402
    CompressedHierarchy, charge_gradings, exponents_from_qutip, steady_state_compressed)


def anderson(nk):
    up = tensor(destroy(2), qeye(2)); dn = tensor(sigmaz(), destroy(2))
    nu, nd = up.dag() * up, dn.dag() * dn
    H = -0.8 * (nu + nd) + 1.5 * nu * nd
    baths = [LorentzianPadeBath(op, 0.15, 7.0, 0.07, 0.3, nk, tag=s)
             for s, op in (("up", up), ("down", dn))]
    return H, baths


def two_orbital(nk, pairing=0.0):
    """Spinless two-orbital dot with hopping (total charge only) and an optional pairing
    term, which leaves no U(1) charge."""
    c1 = tensor(destroy(2), qeye(2)); c2 = tensor(sigmaz(), destroy(2))
    n1, n2 = c1.dag() * c1, c2.dag() * c2
    H = -0.3 * n1 + 0.4 * n2 + 0.25 * (c1.dag() * c2 + c2.dag() * c1) + 0.9 * n1 * n2
    if pairing:
        H = H + pairing * (c1 * c2 + c2.dag() * c1.dag())
    baths = [LorentzianPadeBath(c1, 0.2, 6.0, 0.1, 0.4, nk, tag="L"),
             LorentzianPadeBath(c2, 0.12, 6.0, -0.05, 0.4, nk, tag="R")]
    return H, baths


def compare(H, baths, depth, odd_parity=False):
    solver = HEOMSolver(H, baths, max_depth=depth, odd_parity=odd_parity,
                        options={"progress_bar": ""})
    Lq = solver.rhs(0.0).data.as_scipy().tocsr()
    h = CompressedHierarchy(H.full(), exponents_from_qutip(baths), depth,
                            odd_parity=odd_parity, conjugation=False)
    d2 = h.d ** 2
    qidx = np.array([solver.ados.idx(lab) for lab in h.labels()])
    full = np.concatenate([qidx[i] * d2 + h.class_idx[h.cls[i]] for i in range(len(qidx))])
    L = h.generator()
    assert abs(Lq[full][:, full] - L).max() <= 1e-13 * abs(Lq).max()
    mask = np.zeros(Lq.shape[0], bool); mask[full] = True
    assert Lq[~mask][:, mask].nnz == 0                       # the kept entries are invariant
    return solver, h


def test_charges_detected():
    H, baths = anderson(2)
    C, delta, _ = charge_gradings(H.full(), [e.Q for e in exponents_from_qutip(baths)])
    assert C.shape[1] == 2                                   # N_up and N_down
    H, baths = two_orbital(2)
    assert charge_gradings(H.full(), [e.Q for e in exponents_from_qutip(baths)])[0].shape[1] == 1
    H, baths = two_orbital(2, pairing=0.3)
    assert charge_gradings(H.full(), [e.Q for e in exponents_from_qutip(baths)])[0].shape[1] == 0


@pytest.mark.parametrize("nk,depth", [(1, 2), (2, 3), (3, 3)])
def test_anderson_generator(nk, depth):
    _, h = compare(*anderson(nk), depth)
    assert h.n_charges == 2 and h.N < 16 * h.n_ado_total


@pytest.mark.parametrize("odd", [False, True])
def test_two_orbital_generator(odd):
    _, h = compare(*two_orbital(2), 3, odd_parity=odd)
    assert h.n_charges == 1


def test_no_charge_is_uncompressed():
    _, h = compare(*two_orbital(1, pairing=0.3), 2)
    assert h.n_charges == 0 and h.N == 16 * h.n_ado_total


@pytest.mark.parametrize("model,nk,depth", [("anderson", 2, 3), ("two_orbital", 2, 3),
                                            ("pairing", 1, 2), ("anderson", 1, 1)])
def test_steady_state_matches_qutip(model, nk, depth):
    H, baths = {"anderson": lambda: anderson(nk), "two_orbital": lambda: two_orbital(nk),
                "pairing": lambda: two_orbital(nk, pairing=0.3)}[model]()
    solver = HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""})
    rho_q, ados_q = solver.steady_state()
    rho, info = steady_state_compressed(H.full(), exponents_from_qutip(baths), depth)
    assert info["converged"]
    assert np.allclose(rho, rho_q.full(), atol=1e-10)
    h, y = info["hierarchy"], info["y"]
    for lab in [(0,), (1,), (0, 2)][:depth]:                  # a few higher ADOs as well
        occ = [0] * h.K
        for k in lab:
            occ[k] = 1
        assert np.allclose(h.ado(y, lab), ados_q.extract(tuple(occ)).full(), atol=1e-10)


@pytest.mark.parametrize("nk", [0, 1, 4, 9])
@pytest.mark.parametrize("params", [(0.1, 5.0, 0.05, 0.03), (2.0, 7.0, -0.3, 0.005)])
def test_native_pade_exponents_match_qutip(nk, params):
    from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths
    g, W, mu, T = params
    H, _ = anderson(1)
    ops = [tensor(destroy(2), qeye(2)), tensor(sigmaz(), destroy(2))]
    ref = exponents_from_qutip([LorentzianPadeBath(o, g, W, mu, T, nk) for o in ops])
    ours = lorentzian_pade_baths([dict(Q=o.full(), gamma=g, W=W, mu=mu, T=T, Nk=nk) for o in ops])
    assert [(e.type, e.partner) for e in ours] == [(e.type, e.partner) for e in ref]
    for a, b in zip(ours, ref):
        assert np.array_equal(a.Q, b.Q)
        assert abs(a.ck - b.ck) <= 1e-14 * max(abs(b.ck), 1e-300)
        assert abs(a.vk - b.vk) <= 1e-14 * abs(b.vk)


def test_steady_state_without_qutip_exponents():
    from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths
    H, baths = anderson(2)
    ops = [tensor(destroy(2), qeye(2)), tensor(sigmaz(), destroy(2))]
    rho_q, _ = HEOMSolver(H, baths, max_depth=3, options={"progress_bar": ""}).steady_state()
    ex = lorentzian_pade_baths([dict(Q=o.full(), gamma=0.15, W=7.0, mu=0.07, T=0.3, Nk=2)
                                for o in ops])
    rho, info = steady_state_compressed(H.full(), ex, 3)
    assert info["converged"] and np.allclose(rho, rho_q.full(), atol=1e-10)


# --- conjugate-pair folding ---------------------------------------------------------------
@pytest.mark.parametrize("model,nk,depth", [("anderson", 2, 3), ("anderson", 3, 2),
                                            ("two_orbital", 2, 3)])
def test_folded_matches_qutip_all_ados(model, nk, depth):
    H, baths = anderson(nk) if model == "anderson" else two_orbital(nk)
    solver = HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""})
    rho_q, ados_q = solver.steady_state()
    ex = exponents_from_qutip(baths)
    rho, info = steady_state_compressed(H.full(), ex, depth, conjugation=True)
    assert info["folded"] and info["converged"]
    assert np.allclose(rho, rho_q.full(), atol=1e-10)
    h, y = info["hierarchy"], info["y"]
    for lab in solver.ados.labels:                          # every ADO, dropped ones too
        mem = [k for k, v in enumerate(lab) if v]
        assert np.allclose(h.ado(y, mem), ados_q.extract(lab).full(), atol=1e-10)


def test_folded_equals_unfolded_and_halves_unknowns():
    H, baths = anderson(3)
    ex = exponents_from_qutip(baths)
    r0, i0 = steady_state_compressed(H.full(), ex, 3, conjugation=False)
    r1, i1 = steady_state_compressed(H.full(), ex, 3, conjugation=True)
    assert np.abs(i0["y"] - i1["y"]).max() < 1e-12
    assert i1["unknowns_solved"] < 0.6 * i0["unknowns_solved"]
    assert abs(i1["iterations"] - i0["iterations"]) <= 1


@pytest.mark.parametrize("case", ["pairing", "odd_parity", "depth1"])
def test_folding_falls_back_when_symmetry_absent(case):
    from nonmarkovian_neural_dynamics.compressed_heom import conjugation_applies
    if case == "pairing":
        H, baths = two_orbital(1, pairing=0.3); depth, odd = 2, False
    else:
        H, baths = anderson(1); depth, odd = (1, False) if case == "depth1" else (2, True)
    ex = exponents_from_qutip(baths)
    applies = conjugation_applies(H.full(), ex, depth, odd)
    if case == "pairing":
        assert applies                                     # parity-only models still fold
    else:
        assert not applies
    solver = HEOMSolver(H, baths, max_depth=depth, odd_parity=odd, options={"progress_bar": ""})
    rho_q, _ = solver.steady_state()
    rho, info = steady_state_compressed(H.full(), ex, depth, odd_parity=odd)
    assert info["folded"] == applies and info["converged"]
    assert np.allclose(rho, rho_q.full(), atol=1e-10)


# --- recursive multilevel coarse solve ---------------------------------------------------
@pytest.mark.parametrize("conj", [True, False])
def test_multilevel_coarse_matches_dense(conj):
    from nonmarkovian_neural_dynamics import compressed_heom as ch
    H, baths = anderson(2)
    ex = exponents_from_qutip(baths)
    h = ch.CompressedHierarchy(H.full(), ex, 4, conjugation=conj)
    if conj:
        R = ch.ConjugateReducedSystem(h); P1 = ch.ConjugateTwoLevel(R, dense_bytes=2 ** 30)
        P3 = ch.ConjugateTwoLevel(R, dense_bytes=1)            # recurse down to tier 0
    else:
        R = ch.CompressedReducedSystem(h); P1 = ch.CompressedTwoLevel(R, dense_bytes=2 ** 30)
        P3 = ch.CompressedTwoLevel(R, dense_bytes=1)
    assert P1.levels == 2 and P3.levels == 4
    xs = []
    for P in (P1, P3):
        x, its, flag = ch._gmres_right(R.op(), R.rhs(), P.apply, 1e-13, 1e-15, 30, 100)
        assert flag == 0
        xs.append(R.reconstruct(x))
    assert np.abs(xs[0] - xs[1]).max() < 1e-11
    solver = HEOMSolver(H, baths, max_depth=4, options={"progress_bar": ""})
    rho_q, _ = solver.steady_state()
    assert np.allclose(h.rho(xs[1]), rho_q.full(), atol=1e-10)


# --- parameter sweeps ---------------------------------------------------------------------
@pytest.mark.parametrize("conj", [True, False])
def test_update_equals_fresh_assembly(conj):
    from nonmarkovian_neural_dynamics.baths import lorentzian_pade_baths
    ops = [tensor(destroy(2), qeye(2)), tensor(sigmaz(), destroy(2))]
    nu = (ops[0].dag() * ops[0]).full(); nd = (ops[1].dag() * ops[1]).full()
    mk = lambda mu, U: ((-U / 2) * (nu + nd) + U * nu @ nd,
                        lorentzian_pade_baths([dict(Q=o.full(), gamma=0.2, W=6.0, mu=mu, T=0.3, Nk=2)
                                               for o in ops]))
    H0, e0 = mk(0.1, 1.0); H1, e1 = mk(-0.4, 2.3)
    h = CompressedHierarchy(H0, e0, 3, conjugation=conj, keep_plan=True)
    h.update(H1, e1)
    ref = CompressedHierarchy(H1, e1, 3, conjugation=conj)
    for q in ([x + t for x in "ABC" for t in "PQ"] if conj else ["A", "B", "C"]):
        assert abs(getattr(h, q) - getattr(ref, q)).max() < 1e-13


def test_sweep_matches_independent_solves_and_rebuilds_on_structure_change():
    from nonmarkovian_neural_dynamics.sweep import StationarySweep
    H, _ = anderson(2)
    up = tensor(destroy(2), qeye(2)); dn = tensor(sigmaz(), destroy(2))
    sweep = StationarySweep(3)
    for mu in np.linspace(-0.5, 0.5, 7):
        baths = [LorentzianPadeBath(op, 0.15, 7.0, mu, 0.3, 2) for op in (up, dn)]
        ex = exponents_from_qutip(baths)
        rho, info = sweep.solve(H.full(), ex)
        ref, _ = steady_state_compressed(H.full(), ex, 3)
        assert info["converged"] and np.allclose(rho, ref, atol=1e-10)
    assert sweep.n_hierarchy == 1 and sweep.n_points == 7
    H2, baths2 = two_orbital(2)                       # different structure: new hierarchy
    rho, info = sweep.solve(H2.full(), exponents_from_qutip(baths2))
    assert info["rebuilt_hierarchy"] and sweep.n_hierarchy == 2
    qrho, _ = HEOMSolver(H2, baths2, max_depth=3, options={"progress_bar": ""}).steady_state()
    assert np.allclose(rho, qrho.full(), atol=1e-10)


# --- bosonic baths ---------------------------------------------------------------------------
from qutip import sigmax                                                   # noqa: E402
from qutip.solver.heom import DrudeLorentzBath, UnderDampedBath            # noqa: E402


def _bosonic_models():
    H1 = 0.5 * sigmaz() + 0.3 * sigmax()
    sz1, sz2 = tensor(sigmaz(), qeye(2)), tensor(qeye(2), sigmaz())
    sx1, sx2 = tensor(sigmax(), qeye(2)), tensor(qeye(2), sigmax())
    H2 = sz1 * sz2 + 0.7 * (sx1 + sx2) + 0.3 * (sz1 + sz2) + 0.25 * sz1
    return {
        "drude": (H1, [DrudeLorentzBath(sigmaz(), lam=0.2, gamma=0.5, T=0.7, Nk=2)], 3),
        "underdamped": (H1, [UnderDampedBath(sigmaz(), lam=0.15, gamma=0.3, w0=1.0, T=0.6, Nk=1)], 3),
        "chain": (H2, [DrudeLorentzBath(sz1, lam=0.1, gamma=1.0, T=0.5, Nk=1),
                       DrudeLorentzBath(sz2, lam=0.1, gamma=1.0, T=0.5, Nk=1)], 3),
    }


@pytest.mark.parametrize("name", ["drude", "underdamped", "chain"])
def test_bosonic_generator_and_all_ados(name):
    H, baths, depth = _bosonic_models()[name]
    solver = HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""})
    Lq = solver.rhs(0.0).data.as_scipy().tocsr()
    ex = exponents_from_qutip(baths)
    h = CompressedHierarchy(H.full(), ex, depth, conjugation=False)
    d2 = h.d ** 2
    qidx = np.array([solver.ados.idx(lab) for lab in h.labels()])
    full = np.concatenate([qidx[i] * d2 + h.class_idx[h.cls[i]] for i in range(len(qidx))])
    assert abs(Lq[full][:, full] - h.generator()).max() <= 1e-13 * abs(Lq).max()
    rho_q, ados_q = solver.steady_state()
    for conj in (False, True):
        rho, info = steady_state_compressed(H.full(), ex, depth, conjugation=conj)
        assert info["converged"] and info["folded"] == conj
        hh, y = info["hierarchy"], info["y"]
        for lab in solver.ados.labels:
            mem = [k for k, v in enumerate(lab) for _ in range(v)]
            assert np.allclose(hh.ado(y, mem), ados_q.extract(lab).full(), atol=1e-10)


def test_bosonic_partners_and_folding_conditions():
    from nonmarkovian_neural_dynamics.compressed_heom import bosonic_partners, conjugation_applies
    H, baths, depth = _bosonic_models()["underdamped"]
    ex = exponents_from_qutip(baths)
    part = bosonic_partners(ex)
    assert part is not None and all(part[part[k]] == k for k in range(len(ex)))
    assert part[0] == 1 and part[2] == 2                 # conjugate pair and a real exponent
    assert conjugation_applies(H.full(), ex, depth)
    H, baths, depth = _bosonic_models()["drude"]
    assert bosonic_partners(exponents_from_qutip(baths)) == list(range(3))


def test_bosonic_sweep_update_equals_fresh():
    H, _, depth = _bosonic_models()["drude"]
    b0 = exponents_from_qutip([DrudeLorentzBath(sigmaz(), lam=0.2, gamma=0.5, T=0.7, Nk=2)])
    b1 = exponents_from_qutip([DrudeLorentzBath(sigmaz(), lam=0.35, gamma=0.8, T=0.4, Nk=2)])
    for conj in (False, True):
        h = CompressedHierarchy(H.full(), b0, depth, conjugation=conj, keep_plan=True)
        h.update(H.full() * 1.3, b1)
        ref = CompressedHierarchy(H.full() * 1.3, b1, depth, conjugation=conj)
        for q in ([x + t for x in "ABC" for t in "PQ"] if conj else ["A", "B", "C"]):
            assert abs(getattr(h, q) - getattr(ref, q)).max() < 1e-13


# --- mixed fermionic and bosonic baths ---------------------------------------------------------
from qutip import destroy                                                    # noqa: E402
from qutip.solver.heom import LorentzianPadeBath                             # noqa: E402


def _mixed_models():
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    n_up = d_up.dag() * d_up; n_dn = d_dn.dag() * d_dn; ntot = n_up + n_dn
    H = -0.4 * ntot + 0.8 * n_up * n_dn
    fl = lambda Q, mu: LorentzianPadeBath(Q, gamma=0.1, w=5.0, mu=mu, T=0.3, Nk=2)
    leads = [fl(d_up, 0.1), fl(d_dn, -0.1)]
    Hx = H + 0.2 * (d_up * d_dn + d_dn.dag() * d_up.dag()) + 0.15 * (d_up.dag() * d_dn + d_dn.dag() * d_up)
    return {
        # Anderson-Holstein type: leads + a bath on the dot occupation
        "drude": (H, leads + [DrudeLorentzBath(ntot, lam=0.1, gamma=0.5, T=0.3, Nk=1)], 3, 2),
        "underdamped": (H, leads + [UnderDampedBath(ntot, lam=0.1, gamma=0.2, w0=0.6, T=0.3, Nk=0)], 3, 2),
        # bosonic exponents first in the list, depth 4
        "bosons_first": (H, [DrudeLorentzBath(n_up, lam=0.05, gamma=0.5, T=0.3, Nk=0),
                             DrudeLorentzBath(n_dn, lam=0.05, gamma=0.5, T=0.3, Nk=0)]
                         + [LorentzianPadeBath(Q, gamma=0.1, w=5.0, mu=0.0, T=0.3, Nk=1)
                            for Q in (d_up, d_dn)], 4, 2),
        # pairing and spin flip: no conserved charge, only parity
        "no_charge": (Hx, leads + [DrudeLorentzBath(ntot, lam=0.1, gamma=0.5, T=0.3, Nk=1)], 3, 0),
    }


@pytest.mark.parametrize("name", ["drude", "underdamped", "bosons_first", "no_charge"])
def test_mixed_generator_and_all_ados(name):
    H, baths, depth, ncharges = _mixed_models()[name]
    solver = HEOMSolver(H, baths, max_depth=depth, options={"progress_bar": ""})
    Lq = solver.rhs(0.0).data.as_scipy().tocsr()
    ex = exponents_from_qutip(baths)
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # no bosonic-charge warning when mixed
        h = CompressedHierarchy(H.full(), ex, depth, conjugation=False)
    assert h.mixed and h.n_charges == ncharges
    d2 = h.d ** 2
    qidx = np.array([solver.ados.idx(lab) for lab in h.labels()])
    full = np.concatenate([qidx[i] * d2 + h.class_idx[h.cls[i]] for i in range(len(qidx))])
    mask = np.zeros(Lq.shape[0], bool); mask[full] = True
    assert abs(Lq[full][:, full] - h.generator()).max() <= 1e-13 * abs(Lq).max()
    assert Lq[~mask][:, mask].nnz == 0
    rho_q, ados_q = solver.steady_state()
    for conj in (False, True):
        rho, info = steady_state_compressed(H.full(), ex, depth, conjugation=conj)
        assert info["converged"] and info["folded"] == conj
        hh, y = info["hierarchy"], info["y"]
        for lab in solver.ados.labels:
            mem = [k for k, v in enumerate(lab) for _ in range(v)]
            assert np.allclose(hh.ado(y, mem), ados_q.extract(lab).full(), atol=1e-10)


def test_mixed_update_equals_fresh_and_fold_conditions():
    from nonmarkovian_neural_dynamics.compressed_heom import conjugation_applies
    H, baths, depth, _ = _mixed_models()["drude"]
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    ntot = d_up.dag() * d_up + d_dn.dag() * d_dn
    b1 = [LorentzianPadeBath(d_up, gamma=0.15, w=5.0, mu=0.2, T=0.3, Nk=2),
          LorentzianPadeBath(d_dn, gamma=0.15, w=5.0, mu=-0.2, T=0.3, Nk=2),
          DrudeLorentzBath(ntot, lam=0.2, gamma=0.7, T=0.3, Nk=1)]
    ex0, ex1 = exponents_from_qutip(baths), exponents_from_qutip(b1)
    for conj in (False, True):
        h = CompressedHierarchy(H.full(), ex0, depth, conjugation=conj, keep_plan=True)
        h.update(H.full() * 1.2, ex1)
        ref = CompressedHierarchy(H.full() * 1.2, ex1, depth, conjugation=conj)
        for q in ([x + t for x in "ABC" for t in "PQ"] if conj else ["A", "B", "C"]):
            assert abs(getattr(h, q) - getattr(ref, q)).max() < 1e-13
    assert conjugation_applies(H.full(), ex0, depth)
    # a non-Hermitian bosonic coupling operator disables the folding
    nh = exponents_from_qutip([DrudeLorentzBath(d_up, lam=0.1, gamma=0.5, T=0.3, Nk=0)])
    assert not conjugation_applies(H.full(), ex0[:12] + nh, depth)


# --- separate fermionic and bosonic depth limits ----------------------------------------------
@pytest.mark.parametrize("n,nf,nb", [(4, 2, 2), (4, 3, 1), (10, 2, 4), (3, 1, None)])
def test_separate_depth_limits_are_a_principal_submatrix(n, nf, nb):
    import scipy.sparse.linalg as spl
    d_up = tensor(destroy(2), qeye(2)); d_dn = tensor(sigmaz(), destroy(2))
    nt = d_up.dag() * d_up + d_dn.dag() * d_dn
    H = (-0.4 * nt + 0.8 * d_up.dag() * d_up * d_dn.dag() * d_dn).full()
    baths = [LorentzianPadeBath(Q, gamma=0.1, w=5.0, mu=m, T=0.3, Nk=1) for Q, m in ((d_up, .1), (d_dn, -.1))]
    baths.append(UnderDampedBath(nt, lam=0.3, gamma=0.2, w0=0.6, T=0.3, Nk=0))
    ex = exponents_from_qutip(baths)
    isb = np.array([not hasattr(e, "partner") or e.type in ("R", "I", "RI") for e in ex])
    big = CompressedHierarchy(H, ex, 6, conjugation=False)
    pos = {lab: i for i, lab in enumerate(big.labels())}
    h = CompressedHierarchy(H, ex, n, conjugation=False, max_depth_f=nf, max_depth_b=nb)
    labs = h.labels()
    nfer = lambda l: sum(v for v, b in zip(l, isb) if not b)
    expected = [l for l in big.labels() if sum(l) <= h.max_depth and nfer(l) <= h.max_depth_f
                and sum(l) - nfer(l) <= h.max_depth_b]
    assert sorted(labs) == sorted(expected)
    idx = np.concatenate([big.offset[pos[l]] + np.arange(big.size[pos[l]]) for l in labs])
    assert abs(big.generator().tocsr()[idx][:, idx] - h.generator()).max() == 0
    # stationary state: direct solve of the truncated generator vs ours, folded and unfolded
    L = h.generator().tolil(); d = h.d; L[0, :] = 0
    for a in range(d):
        j = np.flatnonzero(h.class_idx[h.cls[0]] == a * d + a)
        if j.size:
            L[0, h.offset[0] + j[0]] = 1.0
    b = np.zeros(L.shape[0], complex); b[0] = 1.0
    y = spl.spsolve(L.tocsc(), b)
    for conj in (False, True):
        rho, info = steady_state_compressed(H, ex, n, conjugation=conj, max_depth_f=nf, max_depth_b=nb)
        hh = info["hierarchy"]
        for l in labs:
            mem = [k for k, v in enumerate(l) for _ in range(v)]
            assert np.allclose(hh.ado(info["y"], mem), h.ado(y, mem), atol=1e-10)
