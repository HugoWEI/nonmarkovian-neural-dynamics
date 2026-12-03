"""HEOM-QUICK2's heat bath (bosonic environment) as exponents for our solver.

HEOM-QUICK2 (heat_bath/, input group $heat_bath) couples a bosonic bath to the occupation of
each orbital, Q = sum_s a_s^dag a_s, with C(t) = sum_k b_k exp(gamma_k t).  For the Drude form
(itype_hb = 1), J(w) = Gamma_hb / Omega * w / (1 + (w / Omega)^2), the terms are npade_hb
[N-1/N] Padé poles of the Bose function plus one Drude pole.  Its equations carry, for every
fermionic ADO and every k, two bosonic ADOs A_k, B_k coupled to the fermionic one through
(1/2){Q, .} and -(i/2)[Q, .] and fed back through -[Q, 2i Im(b_k) A_k + 2i Re(b_k) B_k].
rho_k = 2 Im(b_k) A_k + 2 Re(b_k) B_k obeys QuTiP's equation for an RI exponent with
c_R = Re b_k, c_I = Im b_k and nu_k = -gamma_k, so the heat bath is the standard hierarchy
truncated at one bosonic excitation on top of the full fermionic hierarchy: in our solver,
max_depth_f = N (fermionic depth) and max_depth_b = 1.

Everything here follows heat_bath/zpout_psd_bose.f90, bosefunc.f90, calc_spectral_hb.f90 and
prelude_hb.f90 of HEOM-QUICK2 (commit 45f92ac).  Energies in meV; rates in 1/ps (E / hbar)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nonmarkovian_neural_dynamics.compressed_heom import BosonicExponent  # noqa: E402

HBAR = 0.658211928


def bose_pade(m):
    """[N-1/N] Padé (PSD) of 1/(1 - e^-z) = 1/2 + 1/z + sum_j eta_j [1/(z - p_j) + 1/(z + p_j)]
    (zpout_psd_bose): returns eta (real) and poles p (pure imaginary, -i |xi|)."""
    d0, d1 = 2 * m, 2 * m - 1
    A = np.zeros((d0, d0)); B = np.zeros((d1, d1))
    for i in range(1, d0 + 1):
        for j in range(1, d0 + 1):
            if abs(i - j) == 1:
                A[i - 1, j - 1] = 1 / np.sqrt((2 * i + 1) * (2 * j + 1))
    for i in range(1, d1 + 1):
        for j in range(1, d1 + 1):
            if abs(i - j) == 1:
                B[i - 1, j - 1] = 1 / np.sqrt((2 * i + 3) * (2 * j + 3))
    e0 = 4 / np.linalg.eigvalsh(A)[:m] ** 2            # eigXi (dsyev: ascending)
    e1 = 4 / np.linalg.eigvalsh(B)[:m - 1] ** 2 if m > 1 else np.zeros(0)
    tmpa = np.ones(m)
    for j in range(m):
        for k in range(j):
            tmpa[j] *= (e1[k] - e0[j]) / (e0[k] - e0[j])
        for k in range(j + 1, m):
            tmpa[j] *= (e1[k - 1] - e0[j]) / (e0[k] - e0[j])
    eta = 0.5 * m * (2 * m + 3) * tmpa
    return eta, -1j * np.abs(np.sqrt(e0))


def bose(z, eta, p):
    return 0.5 + 1 / z + sum(e * (1 / (z - q) + 1 / (z + q)) for e, q in zip(eta, p))


def drude_heat_bath(Q, Omega, Gamma_hb, kT, npade):
    """BosonicExponents (RI type, rates in 1/ps) of HEOM-QUICK2's Drude heat bath on Q."""
    invb = kT / HBAR; beta = 1 / invb; W = Omega / HBAR; G = Gamma_hb / HBAR
    J = lambda z: z * G / W / (1 + (z / W) ** 2)
    eta, p = bose_pade(npade)
    b, g = [], []
    for e, q in zip(eta, p):
        z = q * invb
        b.append(-2j * invb * e * J(z)); g.append(-1j * q * invb)
    b.append(-1j * G * W * bose(-1j * W * beta, eta, p)); g.append(-W + 0j)
    Q = np.asarray(Q, complex)
    return [BosonicExponent("RI", Q, complex(bk.real), complex(-gk), complex(bk.imag))
            for bk, gk in zip(b, g)]


def table(Omega, Gamma_hb, kT, npade):
    """(Re b, Im b, Re gamma, Im gamma) in HEOM-QUICK2's printed units (b hbar^2, gamma hbar),
    to compare with the 'prelude_hb: icor, cb, gamma' table of its output."""
    ex = drude_heat_bath(np.eye(1), Omega, Gamma_hb, kT, npade)
    return [(e.ck.real * HBAR ** 2, e.ck2.real * HBAR ** 2, -e.vk.real * HBAR, -e.vk.imag * HBAR)
            for e in ex]


if __name__ == "__main__":
    Om, Gh, kT = (float(x) for x in sys.argv[1:4]) if len(sys.argv) > 3 else (0.5, 0.2, 0.03)
    npd = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    for k, row in enumerate(table(Om, Gh, kT, npd), 1):
        print(f"{k:4d}  " + "  ".join(f"{v:14.8f}" for v in row))
