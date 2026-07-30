"""Binary-Encounter-Dipole formulas and dipole reconstruction."""

import numpy as np
from scipy import integrate
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

from .constants import R_EV, S0


def _bed_closed_form(t, u, S, Dt, Ni, N):
    lt = np.log(t)
    return (
        S
        / (t + u + 1.0)
        * (Dt * lt + (2.0 - Ni / N) * ((1.0 - 1.0 / t) - lt / (t + 1.0)))
    )


def _merge_degenerate_states(states):
    w = np.array([wk for wk, _ in states], float)
    f = np.array([fk for _, fk in states], float)
    order = np.argsort(w)
    w, f = w[order], f[order]
    merged_w, merged_f = [], []
    for wk, fk in zip(w.tolist(), f.tolist()):
        if merged_w and wk - merged_w[-1] <= 1e-6:
            merged_f[-1] += fk
        else:
            merged_w.append(wk)
            merged_f.append(fk)
    return np.array(merged_w), np.array(merged_f)


def bed_orbital(T, B, U, N, dfdw):
    """BED cross section (m^2) of one orbital from a *continuous* df/dw callable."""
    t = T / B
    if t <= 1.0:
        return 0.0
    u = U / B
    S = S0 * N * (R_EV / B) ** 2
    Ni, _ = integrate.quad(dfdw, 0, np.inf, limit=400)
    Dt, _ = integrate.quad(lambda w: dfdw(w) / (w + 1.0), 0, (t - 1) / 2, limit=400)
    return _bed_closed_form(t, u, S, Dt / N, Ni, N)


def make_dipole_cumulative(states, tail=False, tail_exp=3.5):
    """Build a monotone dipole cumulative from discrete pseudo-states.

    Returns ``(G, Ni)`` or ``None`` when fewer than two usable nodes remain.
    ``tail=True`` extrapolates only the dipole integral, not captured strength.
    """
    if len(states) < 2:
        return None
    w, f = _merge_degenerate_states(states)
    if len(w) < 2 or f.sum() <= 0.0:
        return None
    Gn = np.cumsum(f / (w + 1.0))  # exact discrete dipole cumulative at the nodes
    Gspl = PchipInterpolator(np.concatenate(([0.0], w)), np.concatenate(([0.0], Gn)))
    w_end, G_end = float(w[-1]), float(Gn[-1])
    Ni = float(f.sum())  # captured strength for (2 - Ni/N); not tail-extrapolated
    A = max(f[-1] / (w[-1] - w[-2]), 0.0) * (w_end + 1.0) ** tail_exp if tail else 0.0

    def G(wmax):
        if wmax <= 0.0:
            return 0.0
        if wmax <= w_end:
            return float(Gspl(wmax))
        if not tail:  # clamp: old asymptote (no pseudo-states beyond the last node)
            return G_end
        return G_end + A / tail_exp * (
            (w_end + 1.0) ** -tail_exp - (wmax + 1.0) ** -tail_exp
        )

    return G, Ni


def smooth_dipole_cumulative(states, broaden=1.0, floor_frac=0.05, strength_c=0.5):
    """Build a Gaussian-smoothed dipole cumulative from pseudo-states.

    Kernel widths follow local spacing and concentrated oscillator strength. The
    reconstruction preserves captured strength and total dipole weight.
    """
    if len(states) < 2:
        return None
    w, f = _merge_degenerate_states(states)
    if len(w) < 2 or f.sum() <= 0.0:
        return None
    Ni = float(f.sum())  # captured strength -> (2 - Ni/N); conserved exactly
    p = f / f.sum()  # per-node strength fraction
    dip = f / (
        w + 1.0
    )  # per-node dipole weight; sum(dip) = total dipole sum, conserved
    gap = np.empty_like(w)  # local level spacing
    gap[1:-1] = 0.5 * (w[2:] - w[:-2])
    gap[0] = w[1] - w[0]
    gap[-1] = w[-1] - w[-2]
    sig = np.maximum.reduce(
        [
            broaden * 0.5 * gap,  # spreads isolated lumps in sparse spectra
            floor_frac * (w + 1.0),  # small physical floor
            strength_c
            * p
            * (w + 1.0),  # widens over-concentrated nodes (dense-lump case: Xe)
        ]
    )

    def G(wmax):
        if wmax <= 0.0:
            return 0.0
        return float(np.sum(dip * ndtr((wmax - w) / sig)))  # smooth ramp -> sum(dip)

    return G, Ni


def bed_orbital_smooth(T, B, U, N, dipole_cum, Ni):
    """BED cross section (m^2) of one orbital from a smoothed dipole cumulative
    (output of make_dipole_cumulative). Replaces the raw discrete delta-sum."""
    t = T / B
    if t <= 1.0:
        return 0.0
    u = U / B
    S = S0 * N * (R_EV / B) ** 2
    Dt = dipole_cum((t - 1.0) / 2.0) / N
    return _bed_closed_form(t, u, S, Dt, Ni, N)


def dfdw_hydrogen(w):
    """Exact Stobbe df/dw for H(1s); w = ejected energy / B, B = R = 13.6 eV."""
    w = np.asarray(w, float)
    eps = w + 1.0
    k = np.sqrt(np.clip(w, 1e-12, None))
    num = np.exp(-(4.0 / k) * np.arctan(k))
    den = 1.0 - np.exp(-2 * np.pi / k)
    return (2**7 / 3.0) * eps**-4 * num / den


def _discretize_dfdw(dfdw, wmax=8.0, n=24, seed=0):
    rng = np.random.default_rng(seed)
    edges = np.sort(np.concatenate(([0.0], rng.uniform(0, wmax, n - 1), [wmax])))
    return [
        (0.5 * (a + b), integrate.quad(dfdw, a, b, limit=100)[0])
        for a, b in zip(edges[:-1], edges[1:])
    ]
