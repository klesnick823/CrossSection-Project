"""Reference tests for the excitation equations.

Anchors are the published H(1s->2p) BEf table of Stone, Kim, and Desclaux (2002) and independent quadrature of the analytic hydrogen GOS.
"""

import numpy as np
from scipy import integrate

import excitation as ex
from physconst import A02_TO_A2, HARTREE_EV

# H(1s->2p), atomic units
_W_AU = 0.375  # 3/8 hartree = 10.2043 eV
_W_EV = _W_AU * HARTREE_EV
_F0 = 0.4162  # optical oscillator strength
_B_EV = 13.6057  # binding energy of the 1s electron
# |eps(K)|^2 = C K^2/(K^2+9/4)^6 summed over the 2p m-sublevels; C is fixed by the K->0
# dipole limit  f(K) = 2W |eps|^2 / K^2 -> f0
_C = (3.0 * _F0 / (2.0 * _W_AU) / 3.0) * (9.0 / 4.0) ** 6


def _exact_born(T_eV):
    """Exact first-Born 1s->2p cross section (A^2) by direct quadrature of the analytic
    GOS: sigma = (8 pi / k_i^2) Int_{ki-kf}^{ki+kf} |eps(K)|^2 / K^3 dK (a.u.)."""
    T = T_eV / HARTREE_EV
    ki, kf = np.sqrt(2.0 * T), np.sqrt(2.0 * (T - _W_AU))
    val, _ = integrate.quad(
        lambda k: _C * k * k / (k * k + 2.25) ** 6 / k**3, ki - kf, ki + kf, limit=200
    )
    return 8.0 * np.pi / ki**2 * val * A02_TO_A2


# ------------------------------------------------------------------ published BEf table
# Stone, Kim & Desclaux (2002), Table 1: BE-scaled Born for H(1s->2p), sigma in A^2
_NIST_BEF_H_2P = {
    20.0: 0.52779,
    30.0: 0.63189,
    40.0: 0.65315,
    50.0: 0.64520,
    100.0: 0.53369,
    200.0: 0.37771,
}


def test_bef_reproduces_published_nist_hydrogen_table():
    """The BEf implementation reproduces the published NIST H(1s->2p) table (including the
    0.653 A^2 peak at 40 eV) to <0.5% at every tabulated energy. The paper shows this curve
    agrees with CCC theory and experiment -- so passing here inherits that validation.
    """
    T = np.array(sorted(_NIST_BEF_H_2P))
    sig = ex._bef(T, _W_EV, _F0, _B_EV)
    for t, s in zip(T, sig):
        ref = _NIST_BEF_H_2P[t]
        assert (
            abs(s - ref) / ref < 5e-3
        ), f"BEf H(1s->2p) at {t:.0f} eV: {s:.5f} vs published {ref:.5f}"


def test_bef_hydrogen_peak_position_and_height():
    """Peak of the BEf H(1s->2p) curve: 0.65 A^2 near 40 eV (published table maximum)."""
    T = np.logspace(np.log10(10.5), 3, 400)
    sig = ex._bef(T, _W_EV, _F0, _B_EV)
    i = int(np.argmax(sig))
    assert 0.62 <= sig[i] <= 0.68
    assert 30.0 <= T[i] <= 55.0


# ------------------------------------------------------------------ exact-Born cross-checks
def test_gos_born_matches_exact_analytic_born():
    """The numerical GOS-Born integrator (log-K trapezoid + interpolation, the same code
    path used for TDDFT transition densities) matches an independent quadrature of the
    exact analytic H(1s->2p) GOS to <1% from near threshold to 1 keV."""
    K = np.logspace(-2, np.log10(60.0), 200)
    m2 = _C * K * K / (K * K + 2.25) ** 6
    T = np.array([15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0])
    num = ex._born_gos(T, _W_EV, K, m2)
    exact = np.array([_exact_born(t) for t in T])
    assert np.max(np.abs(num / exact - 1.0)) < 0.01


def test_gos_k_to_zero_limit_reproduces_oscillator_strength():
    """The K->0 limit of the GOS convention used throughout, f(K) = 2W |M|^2/K^2, recovers
    the optical oscillator strength from the analytic form factor."""
    K0 = 1e-2
    m2 = _C * K0 * K0 / (K0 * K0 + 2.25) ** 6
    assert abs(2.0 * _W_AU * m2 / K0**2 - _F0) < 2e-3


def test_one_term_envelope_matches_exact_born_in_bethe_regime():
    """The one-term Vriens envelope (_born_pwb) and the exact Born share the Bethe
    asymptote: at >= 200 eV they agree to <2% for H(1s->2p). Validates the fast 'dipole'
    path against the same exact reference as the GOS path."""
    T = np.array([200.0, 500.0, 1000.0])
    pwb = ex._born_pwb(T, _W_EV, _F0, _B_EV)
    exact = np.array([_exact_born(t) for t in T])
    assert np.max(np.abs(pwb / exact - 1.0)) < 0.02
