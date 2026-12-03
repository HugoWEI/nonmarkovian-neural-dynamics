"""Fermionic bath exponents without QuTiP.

``lorentzian_pade_exponents`` reproduces QuTiP's ``LorentzianPadeBath`` (Padé spectrum
decomposition of the Fermi function, Hu, Xu and Yan, J. Chem. Phys. 134, 244106 (2011)):
the same coefficients, rates, order (+, -, +, -, ...) and sigma-bar pairing, so that a
hierarchy built from them equals QuTiP's.  Importing QuTiP costs about 70 MiB of resident
memory, which dominates the footprint of small stationary solves.
"""
from __future__ import annotations

import numpy as np

from .compressed_heom import FermionicExponent

__all__ = ["pade_poles", "lorentzian_pade_exponents"]


def pade_poles(Nk):
    """Padé poles epsilon_l and residues kappa_l (l = 1..Nk) of the Fermi function,
    f(x) = 1/2 - sum_l 2 kappa_l x / (x^2 + epsilon_l^2)."""
    # as QuTiP: eps from a 2Nk x 2Nk tridiagonal matrix, chi from a (2Nk-1) x (2Nk-1) one
    eps = _eig_poles_size(Nk, 2 * Nk, 0)
    chi = _eig_poles_size(Nk - 1, 2 * Nk - 1, 1)
    kappa = np.empty(Nk)
    pref = 0.5 * Nk * (2 * (Nk + 1) - 1)
    for j in range(Nk):
        t = pref
        for k in range(Nk - 1):
            t *= (chi[k] ** 2 - eps[j] ** 2) / (eps[k] ** 2 - eps[j] ** 2 + (j == k))
        t /= eps[Nk - 1] ** 2 - eps[j] ** 2 + (j == Nk - 1)
        kappa[j] = t
    return eps, kappa


def _eig_poles_size(n, size, shift):
    """-2/lambda for the n smallest eigenvalues of the tridiagonal Padé matrix."""
    if n <= 0:
        return np.zeros(0)
    k = np.arange(size - 1)
    off = 1.0 / np.sqrt((2 * k + 3 + 2 * shift) * (2 * k + 1 + 2 * shift))
    ev = np.linalg.eigvalsh(np.diag(off, 1) + np.diag(off, -1))
    return -2.0 / ev[:n]


def _corr(gamma, W, mu, T, Nk, sigma, omega0, eps, kappa):
    beta = 1.0 / T
    x = beta * sigma * (omega0 - mu) + beta * 1j * W
    f = 0.5 - np.sum(2 * kappa * x / (x ** 2 + eps ** 2)) if Nk else 0.5
    ck = [0.5 * gamma * W * f]
    vk = [W - sigma * 1j * omega0]
    for l in range(Nk):
        ck.append(-1j * (kappa[l] / beta) * gamma * W ** 2
                  / ((mu - omega0 + sigma * 1j * eps[l] / beta) ** 2 + W ** 2))
        vk.append(eps[l] / beta - sigma * 1j * mu)
    return ck, vk


def lorentzian_pade_exponents(Q, gamma, W, mu, T, Nk, *, omega0=None, offset=0):
    """Exponents of a Lorentzian fermionic bath (spectral density
    gamma W^2 / ((w - omega0)^2 + W^2)) with an Nk-pole Padé expansion, coupled through
    the operator Q (d x d array).  ``offset`` is the index of the first exponent in the
    full exponent list (needed for the partner indices when several baths are joined);
    ``lorentzian_pade_baths`` handles it automatically."""
    if T <= 0:
        raise ValueError("T must be positive")
    omega0 = mu if omega0 is None else omega0
    Q = np.asarray(Q, complex)
    eps, kappa = pade_poles(Nk)
    cp, vp = _corr(gamma, W, mu, T, Nk, +1, omega0, eps, kappa)
    cm, vm = _corr(gamma, W, mu, T, Nk, -1, omega0, eps, kappa)
    out = []
    for i in range(Nk + 1):
        k = offset + 2 * i
        out.append(FermionicExponent("+", Q, complex(cp[i]), complex(vp[i]), k + 1))
        out.append(FermionicExponent("-", Q, complex(cm[i]), complex(vm[i]), k))
    return out


def lorentzian_pade_baths(specs):
    """Join several baths: specs is a list of dicts with the arguments of
    lorentzian_pade_exponents (Q, gamma, W, mu, T, Nk[, omega0])."""
    out = []
    for s in specs:
        out += lorentzian_pade_exponents(offset=len(out), **s)
    return out
