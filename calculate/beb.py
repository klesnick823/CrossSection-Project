"""Binary-Encounter-Bethe and relativistic RBEB formulas."""

import numpy as np

from .constants import R_EV, A0, S0, MC2_EV, ALPHA


def beb_orbital(T, B, U, N):
    """BEB (Q=1) cross section (m^2) of one orbital."""
    t = T / B
    if t <= 1.0:
        return 0.0
    u = U / B
    S = S0 * N * (R_EV / B) ** 2
    lt = np.log(t)
    return S / (t + u + 1.0) * (0.5 * (1 - 1 / t**2) * lt + (1 - 1 / t) - lt / (t + 1))


def rbeb_orbital(T, B, U, N):
    """Relativistic BEB cross section for one orbital, in m^2.

    The correction is negligible at valence energies but matters for
    inner shells and relativistic incident energies.
    """
    t = T / B
    if t <= 1.0:
        return 0.0
    tp, bp, up = T / MC2_EV, B / MC2_EV, U / MC2_EV
    bt2 = 1.0 - 1.0 / (1.0 + tp) ** 2
    bb2 = 1.0 - 1.0 / (1.0 + bp) ** 2
    bu2 = 1.0 - 1.0 / (1.0 + up) ** 2
    pref = (4 * np.pi * A0**2 * ALPHA**4 * N) / (2 * bp * (bt2 + bb2 + bu2))
    lt = np.log(t)
    term1 = (
        0.5 * (np.log(bt2 / (1.0 - bt2)) - bt2 - np.log(2 * bp)) * (1.0 - 1.0 / t**2)
    )
    term2 = 1.0 - 1.0 / t - lt / (t + 1.0) * (1.0 + 2 * tp) / (1.0 + tp / 2.0) ** 2
    term3 = bp**2 / (1.0 + tp / 2.0) ** 2 * (t - 1.0) / 2.0
    return pref * (term1 + term2 + term3)
