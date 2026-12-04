"""Stationary states along a parameter sweep, reusing work between neighbouring points.

Transport curves and chemical-potential, bias, temperature or interaction sweeps solve
many nearby stationary problems.  ``StationarySweep`` reuses, from one point to the next:

* the hierarchy structure (ADOs, charge classes, conjugate pairs, sparsity patterns),
  refreshing only the values (``CompressedHierarchy.update``), whenever the new point has
  the same structure; otherwise it rebuilds the hierarchy;
* the preconditioner.  A solve with a preconditioner from an earlier point gets an
  iteration budget equal to the iterations of the last fresh solve plus the number of
  iterations that cost as much as a rebuild (both timed on the run); if it has not
  converged within the budget, the preconditioner is rebuilt and GMRES continues from the
  current iterate.  GMRES always solves the exact equations of the current point, so an
  older preconditioner changes the iteration count, never the solution;
* the solution, as the initial guess (the previous solution, or a linear extrapolation
  from the last two).
"""
from __future__ import annotations

import time

import numpy as np

from .compressed_heom import (CompressedHierarchy, CompressedReducedSystem, CompressedTwoLevel,
                              ConjugateReducedSystem, ConjugateTwoLevel, _gmres_right)

__all__ = ["StationarySweep"]


class StationarySweep:
    """Solve a sequence of stationary fermionic HEOM problems.

    sweep = StationarySweep(max_depth=4)
    for mu in mus:
        rho, info = sweep.solve(H, exponents(mu))

    extrapolate: initial guess, "previous" (default), "linear" (from the last two) or None
    (cold start); min_extra: smallest iteration allowance above the fresh count before a
    rebuild.  Other options as in steady_state_compressed."""

    def __init__(self, max_depth, *, odd_parity=False, conjugation=None, rtol=1e-12,
                 atol=1e-14, restart=60, maxiter=50, dense_bytes=4 * 2 ** 20,
                 min_extra=2, extrapolate="previous", max_depth_f=None, max_depth_b=None):
        self.max_depth = max_depth; self.odd_parity = odd_parity
        self.max_depth_f = max_depth_f; self.max_depth_b = max_depth_b
        self.conjugation = conjugation; self.rtol = rtol; self.atol = atol
        self.restart = restart; self.maxiter = maxiter; self.dense_bytes = dense_bytes
        self.min_extra = min_extra; self.extrapolate = extrapolate
        self.h = None; self.P = None; self._xs = []; self._its_ref = None
        self._t_setup = None; self._t_iter = None
        self.n_hierarchy = 0; self.n_preconditioner = 0; self.n_points = 0

    def _new_preconditioner(self, R):
        self.n_preconditioner += 1; t = time.perf_counter()
        P = (ConjugateTwoLevel if self.h.folded else CompressedTwoLevel)(R, dense_bytes=self.dense_bytes)
        self._t_setup = time.perf_counter() - t
        return P

    def _budget(self):
        extra = self.min_extra
        if self._t_setup is not None and self._t_iter:
            extra = max(extra, int(self._t_setup / self._t_iter))
        return self._its_ref + extra

    def _guess(self):
        if self.extrapolate is None or not self._xs:
            return None
        if self.extrapolate == "linear" and len(self._xs) == 2:
            return 2 * self._xs[1] - self._xs[0]
        return self._xs[-1]

    def solve(self, H, exponents):
        t0 = time.perf_counter()
        H = np.asarray(H, complex)
        if self.h is not None and self.h.compatible(H, exponents):
            self.h.update(H, exponents); rebuilt_h = False
        else:
            self.h = CompressedHierarchy(H, exponents, self.max_depth, odd_parity=self.odd_parity,
                                         conjugation=self.conjugation, keep_plan=True,
                                         max_depth_f=self.max_depth_f, max_depth_b=self.max_depth_b)
            self.n_hierarchy += 1; rebuilt_h = True
            self.P = None; self._xs = []; self._its_ref = None
        h = self.h
        R = ConjugateReducedSystem(h) if h.folded else CompressedReducedSystem(h)
        t1 = time.perf_counter()
        fresh = self.P is None
        if fresh:
            self.P = self._new_preconditioner(R)
        t2 = time.perf_counter()
        A = R.op(); b = R.rhs(); x0 = self._guess()
        args = (self.rtol, self.atol)
        total_its = 0; rebuilt_p = fresh
        if not fresh:                           # older preconditioner: capped attempt
            cap = self._budget()
            ts = time.perf_counter()
            x, its, flag = _gmres_right(A, b, self.P.apply, *args, cap, 1, x0=x0)
            total_its += its
            if flag != 0:
                self.P = self._new_preconditioner(R); rebuilt_p = True; x0 = x
        if rebuilt_p:
            ts = time.perf_counter()
            x, its, flag = _gmres_right(A, b, self.P.apply, *args, self.restart, self.maxiter, x0=x0)
            total_its += its
            self._its_ref = its
            if its:
                self._t_iter = (time.perf_counter() - ts) / its
        t3 = time.perf_counter()
        self._xs = (self._xs + [x])[-2:]
        y = R.reconstruct(x)
        self.n_points += 1
        res = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
        info = dict(iterations=total_its, converged=flag == 0, residual=res,
                    rebuilt_hierarchy=rebuilt_h, rebuilt_preconditioner=rebuilt_p,
                    warm_start=x0 is not None, assembly_s=t1 - t0, setup_s=t2 - t1,
                    solve_s=t3 - t2, y=y, hierarchy=h)
        return h.rho(y), info
