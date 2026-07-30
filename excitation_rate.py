"""Maxwellian excitation rates and inelastic electron-energy accounting.

Channel rates are weighted by their thresholds to obtain energy-loss coefficients. ``energy_allocation`` can combine excitation, ionization, and additional inelastic channels in a frozen-flow budget.
"""

from __future__ import annotations

import numpy as np

# Keep maxwell_rate available here for existing excitation-rate callers.
from physconst import ME_KG as _ME, EV_J as _EV, A2_M2 as _A2
from rate_coeffs import maxwell_rate  # noqa: F401


def _grid_ok(T_eV, Te_eV, factor=10.0):
    return float(np.max(T_eV)) >= factor * float(np.max(np.atleast_1d(Te_eV)))


# ------------------------------------------------------------------------------------------
# unpack an ExcitationResult into (W_eV, sigma_A2, kind) channels
# ------------------------------------------------------------------------------------------
def channels(res):
    """Return dipole, forbidden, and triplet channel curves from a solved result."""
    out = []
    curves = getattr(res, "channel_curves", None)
    if len(res.transitions) and not curves:
        raise ValueError("excitation result has no per-channel curves")
    for (W, f, B), curve in zip(res.transitions, curves or []):
        out.append(dict(W_eV=float(W), sigma=np.asarray(curve, float), kind="dipole"))
    for c in getattr(res, "forbidden", []) or []:
        out.append(
            dict(
                W_eV=float(c["W_eV"]),
                sigma=np.asarray(c["sigma"], float),
                kind="forbidden",
            )
        )
    for c in getattr(res, "triplets", []) or []:
        out.append(
            dict(
                W_eV=float(c["W_eV"]),
                sigma=np.asarray(c["sigma"], float),
                kind="triplet",
            )
        )
    return out


# ------------------------------------------------------------------------------------------
# rate coefficients and energy-loss rate
# ------------------------------------------------------------------------------------------
def channel_rates(res, Te_eV, warn=True):
    """Per-channel Maxwellian excitation rate coefficients.
    Returns (chan_meta, k) where chan_meta is the channels(res) list and k has shape
    (n_channels, n_Te) in m^3/s."""
    Te = np.atleast_1d(np.asarray(Te_eV, float))
    ch = channels(res)
    if warn and not _grid_ok(res.T_eV, Te):
        print(
            f"  warning: energy grid max {np.max(res.T_eV):.0f} eV < 10*max(Te) "
            f"{10*Te.max():.0f} eV -- high-Te rates are truncated; extend the T grid."
        )
    k = (
        np.array([maxwell_rate(res.T_eV, c["sigma"], Te) for c in ch])
        if ch
        else np.zeros((0, Te.size))
    )
    return ch, k


def energy_loss_rate(res, Te_eV, warn=True):
    """Electron energy-loss rate to electronic excitation, L(Te) = sum_j W_j k_j(Te)
    [eV m^3/s], with a breakdown by channel class.
    Returns a dict of arrays over Te: 'total', 'dipole', 'forbidden', 'triplet',
    plus 'k_total' (summed rate, m^3/s) and 'Te_eV'."""
    Te = np.atleast_1d(np.asarray(Te_eV, float))
    ch, k = channel_rates(res, Te, warn=warn)
    W = np.array([c["W_eV"] for c in ch])[:, None] if ch else np.zeros((0, 1))
    kinds = np.array([c["kind"] for c in ch]) if ch else np.array([])
    L = W * k  # per-channel eV m^3/s
    out = dict(
        Te_eV=Te,
        total=L.sum(axis=0) if ch else np.zeros_like(Te),
        k_total=k.sum(axis=0) if ch else np.zeros_like(Te),
    )
    for kind in ("dipole", "forbidden", "triplet"):
        sel = kinds == kind
        out[kind] = L[sel].sum(axis=0) if sel.any() else np.zeros_like(Te)
    return out


def excitation_power(res, Te_eV, n_e, n_M, warn=True):
    """Volumetric electron power lost to excitation, P = n_e n_M L(Te) e  [W/m^3].
    n_e, n_M in m^-3."""
    L = energy_loss_rate(res, Te_eV, warn=warn)["total"]  # eV m^3/s
    return n_e * n_M * L * _EV


# ------------------------------------------------------------------------------------------
# energy allocation / frozen-flow cost per ion
# ------------------------------------------------------------------------------------------
def energy_allocation(res, Te_eV, ionization=None, extra=None, warn=True):
    """Calculate inelastic power fractions and energy cost per ion.

    ``ionization`` is ``(E, sigma, threshold)`` and ``extra`` accepts additional labeled channels in the same units. Returned arrays include rates, losses, fractions, and ``eps_c`` when ionization is supplied.
    """
    Te = np.atleast_1d(np.asarray(Te_eV, float))
    loss = energy_loss_rate(res, Te_eV, warn=warn)
    out = dict(
        Te_eV=Te,
        L_exc=loss["total"],
        L_dipole=loss["dipole"],
        L_forbidden=loss["forbidden"],
        L_triplet=loss["triplet"],
    )

    L_terms = {"excitation": loss["total"]}
    k_ion = None
    if ionization is not None:
        Ti, Si, IP = ionization
        k_ion = maxwell_rate(Ti, Si, Te)
        out["k_ion"] = k_ion
        L_terms["ionization"] = IP * k_ion  # eV m^3/s

    out["extra"] = {}
    if extra:
        for label, Tx, Sx, thr in extra:
            kx = maxwell_rate(Tx, Sx, Te)
            Lx = thr * kx
            out["extra"][label] = dict(k=kx, L=Lx, threshold_eV=thr)
            L_terms[label] = Lx

    L_tot = np.sum(list(L_terms.values()), axis=0)
    out["L_inelastic"] = L_tot
    with np.errstate(divide="ignore", invalid="ignore"):
        for label, L in L_terms.items():
            out[f"frac_{label}"] = np.where(L_tot > 0, L / L_tot, 0.0)
        if k_ion is not None:
            # collisional energy cost per electron-ion pair (numerator = all inelastic loss)
            out["eps_c"] = np.where(k_ion > 0, L_tot / k_ion, np.inf)
    return out


# ------------------------------------------------------------------------------------------
# convenience plot
# ------------------------------------------------------------------------------------------
def plot_allocation(
    alloc, path="excitation_allocation.png", title="electron energy allocation"
):
    """Stacked-fraction plot of inelastic electron power vs Te from an energy_allocation()
    result, with eps_c on a twin axis if present. Returns the path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Te = alloc["Te_eV"]
    labels = [k[len("frac_") :] for k in alloc if k.startswith("frac_")]
    order = (
        ["ionization"]
        + [l for l in labels if l not in ("ionization", "excitation")]
        + (["excitation"] if "excitation" in labels else [])
    )
    order = [l for l in order if f"frac_{l}" in alloc]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    ax.stackplot(Te, *[alloc[f"frac_{l}"] for l in order], labels=order, alpha=0.85)
    ax.set_xlabel("electron temperature  Te  (eV)")
    ax.set_ylabel("fraction of inelastic electron power")
    ax.set_xlim(Te.min(), Te.max())
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(title)
    if "eps_c" in alloc:
        ax2 = ax.twinx()
        ax2.plot(Te, alloc["eps_c"], "k--", lw=1.8, label=r"$\varepsilon_c$")
        ax2.set_ylabel(r"energy cost per ion  $\varepsilon_c$  (eV)")
        finite = np.isfinite(alloc["eps_c"])
        if finite.any():
            ax2.set_ylim(0, np.percentile(alloc["eps_c"][finite], 95) * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------
# self-test: numerical rate vs the closed-form step-cross-section Maxwellian rate
# ------------------------------------------------------------------------------------------
def _selftest():
    W, sigma0 = 9.0, 0.3  # eV, A^2
    E = np.linspace(W, W + 4000.0, 400000)  # fine, far past 10*Te
    sig = np.where(E >= W, sigma0, 0.0)
    Te = np.array([2.0, 5.0, 10.0, 20.0, 40.0])
    k_num = maxwell_rate(E, sig, Te)
    kT = Te
    vbar = np.sqrt(8.0 * (Te * _EV) / (np.pi * _ME))
    k_ana = sigma0 * _A2 * vbar * np.exp(-W / kT) * (1.0 + W / kT)
    rel = np.abs(k_num - k_ana) / k_ana
    print("  step-cross-section rate check (sigma0=0.3 A^2, W=9 eV):")
    print("    Te(eV)   k_num(m^3/s)   k_analytic     rel.err")
    for te, kn, ka, r in zip(Te, k_num, k_ana, rel):
        print(f"   {te:6.1f}   {kn:.4e}   {ka:.4e}   {r:.2e}")
    assert rel.max() < 5e-3, f"integrator off by {rel.max():.1%}"

    # energy-loss self-consistency via a duck-typed result with one dipole channel
    class _R:
        T_eV = E
        transitions = [(W, 0.1, 15.0)]
        channel_curves = [sig]
        forbidden, triplets = [], []
        sigma = sig

    loss = energy_loss_rate(_R(), Te, warn=False)
    assert np.allclose(loss["total"], W * k_num, rtol=1e-9), "energy weighting mismatch"
    print("  energy_loss_rate = W * k  : OK")
    print("  ALL CHECKS PASSED")


if __name__ == "__main__":
    _selftest()
