"""Reference tests for the ionization equations.

Checks use the exact hydrogen dipole distribution, measured hydrogen ionization, the RBEB nonrelativistic limit, the Bethe tail, and an analytic Maxwellian-rate case.
"""

import numpy as np
import pytest
from scipy import integrate

from physconst import EV_J, ME_KG
from rate_coeffs import maxwell_rate
from calculate import IonizationResult
from calculate.constants import R_EV
from calculate.beb import beb_orbital, rbeb_orbital
from calculate.bed import (
    _discretize_dfdw,
    bed_orbital,
    bed_orbital_smooth,
    dfdw_hydrogen,
    make_dipole_cumulative,
    smooth_dipole_cumulative,
)

# H(1s): binding energy = kinetic energy scale = Rydberg, one electron
_B = _U = R_EV
_N = 1


# ------------------------------------------------------------------ exact sum rule
def test_stobbe_dfdw_satisfies_continuum_sum_rule():
    """Int_0^inf df/dw for H(1s) = 0.4350, the continuum share of the TRK sum rule
    (Bethe & Salpeter). Anchors the dipole ingredient of BED to exact QM."""
    S, _ = integrate.quad(dfdw_hydrogen, 0, np.inf, limit=400)
    assert (
        abs(S - 0.4350) < 0.002
    ), f"continuum oscillator-strength sum {S:.4f} != 0.4350"


def test_stobbe_dfdw_positive_and_decaying():
    w = np.logspace(-3, 2, 200)
    d = dfdw_hydrogen(w)
    assert np.all(d > 0)
    assert d[-1] < d[0] * 1e-4  # ~ (w+1)^-4 falloff


# ------------------------------------------------------------------ H benchmark
def test_bed_hydrogen_reproduces_measured_peak():
    """BED with the exact Stobbe dipole for H(1s): peak within ~10% of the measured
    0.60 A^2 (Shah et al. 1987), at 40-80 eV. This is the constant-free prediction that
    established the BED model (Kim & Rudd 1994)."""
    T = np.logspace(np.log10(14.0), 3, 200)
    sig = np.array([bed_orbital(t, _B, _U, _N, dfdw_hydrogen) for t in T]) * 1e20
    i = int(np.argmax(sig))
    assert 0.55 <= sig[i] <= 0.70, f"BED H peak {sig[i]:.3f} A^2 outside [0.55, 0.70]"
    assert 40.0 <= T[i] <= 80.0, f"BED H peak at {T[i]:.0f} eV outside [40, 80]"


def test_beb_hydrogen_close_to_bed():
    """BEB (the Q=1 simplification) must stay within 20% of the exact-dipole BED for H
    over 20-1000 eV -- they share the binary-encounter backbone. Observed deviation is
    ~12% near threshold and ~15% at 1 keV (the Q=1 dipole approximation in the tail)."""
    T = np.logspace(np.log10(20.0), 3, 50)
    bed = np.array([bed_orbital(t, _B, _U, _N, dfdw_hydrogen) for t in T])
    beb = np.array([beb_orbital(t, _B, _U, _N) for t in T])
    assert np.max(np.abs(beb - bed) / bed) < 0.20


def test_rbeb_reduces_to_beb_nonrelativistically():
    """RBEB -> BEB for T,B,U << mc^2: <0.1% below 200 eV, <1% at 1 keV (the relativistic
    rise only matters at keV+)."""
    for t, tol in ((50.0, 1e-3), (100.0, 1e-3), (200.0, 1e-3), (1000.0, 1e-2)):
        b = beb_orbital(t, _B, _U, _N)
        r = rbeb_orbital(t, _B, _U, _N)
        assert (
            abs(r - b) / b < tol
        ), f"RBEB deviates {abs(r-b)/b:.1e} from BEB at {t} eV"


# ------------------------------------------------------------------ model structure
def test_all_models_zero_at_and_below_threshold():
    for T in (0.5 * _B, _B):
        assert bed_orbital(T, _B, _U, _N, dfdw_hydrogen) == 0.0
        assert beb_orbital(T, _B, _U, _N) == 0.0
        assert rbeb_orbital(T, _B, _U, _N) == 0.0


def test_beb_bethe_tail_scaling():
    """High-energy falloff follows sigma ~ ln(T)/T: doubling T from 500 to 1000 eV
    multiplies sigma by ~(ln1000/1000)/(ln500/500) = 0.556."""
    s500 = beb_orbital(500.0, _B, _U, _N)
    s1000 = beb_orbital(1000.0, _B, _U, _N)
    expect = (np.log(1000.0 / _B) / 1000.0) / (np.log(500.0 / _B) / 500.0)
    assert abs(s1000 / s500 - expect) < 0.05


# ------------------------------------------------------------------ dipole reconstruction
def _hydrogen_pseudospectrum():
    return _discretize_dfdw(dfdw_hydrogen, wmax=8.0, n=24, seed=0)


@pytest.mark.parametrize(
    "maker",
    [make_dipole_cumulative, smooth_dipole_cumulative],
    ids=["pchip", "stieltjes"],
)
def test_dipole_cumulative_conserves_strength(maker):
    """Both cumulative reconstructions conserve the captured oscillator-strength sum Ni
    EXACTLY and converge to the exact discrete dipole sum sum f/(w+1) at large w."""
    states = _hydrogen_pseudospectrum()
    G, Ni = maker(states)
    f = np.array([fk for _, fk in states])
    w = np.array([wk for wk, _ in states])
    assert abs(Ni - f.sum()) < 1e-12
    assert abs(G(1e6) - np.sum(f / (w + 1.0))) < 1e-6


@pytest.mark.parametrize(
    "maker",
    [make_dipole_cumulative, smooth_dipole_cumulative],
    ids=["pchip", "stieltjes"],
)
def test_degenerate_nodes_merged_not_dropped(maker):
    """Coincident nodes (symmetry-degenerate excitations) must SUM their strength, not be
    dropped -- dropping silently suppressed BED for atomic/linear species (Xe, CO, N2O).
    """
    states = [(1.0, 0.1), (1.0, 0.1), (3.0, 0.2)]
    G, Ni = maker(states)
    assert abs(Ni - 0.4) < 1e-12
    assert abs(G(1e6) - (0.2 / 2.0 + 0.2 / 4.0)) < 1e-9


def test_discretized_hydrogen_reconstruction_matches_continuous_bed():
    """Check the pseudostate BED reconstruction against exact hydrogen df/dw."""
    states = _hydrogen_pseudospectrum()
    T = np.logspace(np.log10(20.0), 3, 60)
    truth = np.array([bed_orbital(t, _B, _U, _N, dfdw_hydrogen) for t in T])
    for maker in (make_dipole_cumulative, smooth_dipole_cumulative):
        G, Ni = maker(states)
        rec = np.array([bed_orbital_smooth(t, _B, _U, _N, G, Ni) for t in T])
        err = np.max(np.abs(rec - truth) / truth)
        assert err < 0.06, f"{maker.__name__}: reconstruction error {err:.1%} > 6%"


# ------------------------------------------------------------------ rate coefficient
def test_ionization_rate_matches_step_function_closed_form():
    """IonizationResult.rate reproduces the closed form for a step cross section:
    k = sigma0 * vbar * exp(-W/kTe) * (1 + W/kTe), vbar = sqrt(8 kTe / (pi m_e))."""
    W, s0 = 15.0, 1.2  # eV, A^2
    E = np.linspace(W, W + 4000.0, 400000)
    sig = np.where(E >= W, s0, 0.0)
    res = IonizationResult(T_eV=E, sigma=sig, level="beb")
    for Te in (2.0, 5.0, 10.0, 20.0):
        k = res.rate(Te)
        vbar = np.sqrt(8.0 * (Te * EV_J) / (np.pi * ME_KG))
        k_ana = s0 * 1e-20 * vbar * np.exp(-W / Te) * (1.0 + W / Te)
        assert abs(k - k_ana) / k_ana < 1e-2


def test_ionization_rate_consistent_with_shared_integrator():
    """IonizationResult.rate uses the shared rate_coeffs implementation --
    they must agree to numerical precision on an arbitrary cross section."""
    T = np.logspace(1, 3, 300)
    sig = 2.0 * np.exp(-0.5 * (np.log(T / 80.0)) ** 2) * (T > 14.0)
    res = IonizationResult(T_eV=T, sigma=sig, level="beb")
    Te = np.array([3.0, 8.0, 25.0])
    assert np.allclose(res.rate(Te), maxwell_rate(T, sig, Te), rtol=1e-10)


@pytest.mark.parametrize(
    "E,sigma,Te,match",
    [
        ([2.0, 1.0], [0.0, 1.0], 5.0, "strictly increasing"),
        ([1.0, 2.0], [0.0], 5.0, "match E_eV"),
        ([1.0, 2.0], [0.0, -0.1], 5.0, "non-negative"),
        ([1.0, 2.0], [0.0, 1.0], 0.0, "positive"),
    ],
)
def test_maxwell_rate_rejects_invalid_inputs(E, sigma, Te, match):
    with pytest.raises(ValueError, match=match):
        maxwell_rate(E, sigma, Te)
