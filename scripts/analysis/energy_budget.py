#!/usr/bin/env python3
"""Estimate Maxwellian electron-energy allocation from saved cross sections.

The script combines excitation, ionization, and optional dissociation rates into inelastic power fractions and energy cost per ion pair. A Maxwellian EEDF is assumed.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import argparse
import os
import re

import numpy as np

import excitation_rate as xr


# ------------------------------------------------------------------------------------------
# a minimal ExcitationResult stand-in reconstructed from an excitation CSV
# ------------------------------------------------------------------------------------------
class _CsvResult:
    """Duck-typed ExcitationResult exposing exactly the fields excitation_rate.channels()
    reads: T_eV, transitions [(W,f,B)], channel_curves, forbidden/triplets [{W_eV, sigma}].
    """

    def __init__(self, T_eV, transitions, channel_curves, forbidden, triplets, sigma):
        self.T_eV = T_eV
        self.transitions = transitions
        self.channel_curves = channel_curves
        self.forbidden = forbidden
        self.triplets = triplets
        self.sigma = sigma


def _read_csv(path):
    """(names, T_eV, {col: array}) from a header-rowed numeric CSV."""
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    if data.ndim == 1:
        data = data[None, :]
    cols = {n: data[:, i] for i, n in enumerate(names)}
    return names, data[:, 0], cols


def load_excitation(path):
    """Rebuild the minimal excitation result needed for energy accounting.

    Channel thresholds and classes are parsed from ``save_csv`` headers.
    """
    names, T, cols = _read_csv(path)
    transitions, curves, forbidden, triplets = [], [], [], []
    for n in names:
        m = re.match(r"ch\d+_([\d.]+)eV", n)
        if m:
            transitions.append((float(m.group(1)), 0.0, 0.0))
            curves.append(cols[n])
            continue
        m = re.match(r"x\d+_([\d.]+)eV", n)
        if m:
            forbidden.append(dict(W_eV=float(m.group(1)), sigma=cols[n]))
            continue
        m = re.match(r"t\d+_([\d.]+)eV", n)
        if m:
            triplets.append(dict(W_eV=float(m.group(1)), sigma=cols[n]))
    sigma = cols.get("sigma_dipole_A2")
    if sigma is None and curves:
        sigma = np.sum(curves, axis=0)
    if not (transitions or forbidden or triplets):
        raise ValueError(
            f"{path}: no ch*/x*/t* channel columns found -- is this an "
            "excitation.save_csv output?"
        )
    return _CsvResult(T, transitions, curves, forbidden, triplets, sigma)


def load_sigma(path, prefer="sigma"):
    """Read an energy grid and cross section from a model CSV.

    Use ``prefer`` when that column exists; otherwise use the first non-energy column.
    """
    names, E, cols = _read_csv(path)
    if prefer in cols:
        return E, cols[prefer]
    key = next((n for n in names[1:]), None)
    if key is None:
        raise ValueError(f"{path}: expected at least two columns (E, sigma)")
    return E, cols[key]


# ------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="electron energy allocation from computed cross-section CSVs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--exc", required=True, help="excitation CSV (excitation.save_csv output)"
    )
    p.add_argument(
        "--ion",
        default=None,
        help="ionization CSV (python -m xsec output)",
    )
    p.add_argument(
        "--ion-ip",
        type=float,
        default=None,
        dest="ion_ip",
        help="ionization threshold IP (eV) charged per ionization event",
    )
    p.add_argument("--diss", default=None, help="dissociation CSV (E_eV,sigma_A2)")
    p.add_argument(
        "--diss-threshold",
        type=float,
        default=None,
        dest="diss_thr",
        help="dissociation energy charged per event (eV), e.g. 1.54 for I2",
    )
    p.add_argument(
        "--te", default="1,40,40", help="Te sweep 'lo,hi,n' (eV); default 1,40,40"
    )
    p.add_argument(
        "--ne", type=float, default=None, help="n_e (m^-3) for absolute power W/m^3"
    )
    p.add_argument(
        "--nM", type=float, default=None, help="n_neutral (m^-3) for absolute power"
    )
    p.add_argument(
        "--name", default=None, help="output label (default: excitation filename)"
    )
    p.add_argument("--out", default=".", help="output directory")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    name = a.name or os.path.splitext(os.path.basename(a.exc))[0].replace(
        "_excitation", ""
    )
    lo, hi, n = a.te.split(",")
    Te = np.linspace(float(lo), float(hi), int(n))

    res = load_excitation(a.exc)
    if res.T_eV.max() < 10 * Te.max():
        print(
            f"  warning: excitation grid max {res.T_eV.max():.0f} eV < 10*max(Te) "
            f"{10*Te.max():.0f} eV -- rates truncated; recompute sigma on a wider grid."
        )

    ionization = None
    if a.ion:
        if a.ion_ip is None:
            raise SystemExit(
                "--ion given but --ion-ip missing (the ionization threshold, eV)"
            )
        Ei, Si = load_sigma(a.ion, prefer="sigma_ionization_A2")
        ionization = (Ei, Si, a.ion_ip)

    extra = []
    if a.diss:
        if a.diss_thr is None:
            raise SystemExit("--diss given but --diss-threshold missing (eV)")
        Ed, Sd = load_sigma(a.diss)
        extra.append(("dissociation", Ed, Sd, a.diss_thr))

    alloc = xr.energy_allocation(
        res, Te, ionization=ionization, extra=extra or None, warn=False
    )

    # ---- report -------------------------------------------------------------------------
    classes = [k[len("frac_") :] for k in alloc if k.startswith("frac_")]
    print(f"\n{name}: electron energy allocation (Maxwellian EEDF)")
    print(
        f"  excitation channels: {len(res.transitions)} dipole, "
        f"{len(res.forbidden)} forbidden, {len(res.triplets)} triplet"
    )
    print(f"  inelastic channels in budget: {', '.join(classes)}")
    hdr = "   Te(eV) " + "".join(f"{c[:9]:>10}" for c in classes)
    if "eps_c" in alloc:
        hdr += f"{'eps_c(eV)':>11}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for i in range(len(Te)):
        row = f"  {Te[i]:6.1f} " + "".join(
            f"{alloc['frac_'+c][i]:10.3f}" for c in classes
        )
        if "eps_c" in alloc:
            ec = alloc["eps_c"][i]
            row += f"{ec:11.1f}" if np.isfinite(ec) else f"{'inf':>11}"
        print(row)

    # ---- outputs ------------------------------------------------------------------------
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, f"{name}_allocation.csv")
    cols = {"Te_eV": Te, "L_exc_eV_m3_s": alloc["L_exc"]}
    for c in classes:
        cols[f"frac_{c}"] = alloc[f"frac_{c}"]
    if "eps_c" in alloc:
        cols["eps_c_eV"] = alloc["eps_c"]
    if a.ne and a.nM:
        cols["P_exc_W_m3"] = a.ne * a.nM * alloc["L_exc"] * xr._EV
    np.savetxt(
        csv,
        np.column_stack(list(cols.values())),
        delimiter=",",
        header=",".join(cols),
        comments="",
        fmt="%.6e",
    )

    png = os.path.join(a.out, f"{name}_allocation.png")
    xr.plot_allocation(
        alloc, png, title=f"{name}: electron energy allocation (Maxwellian)"
    )
    print(f"\n  wrote {csv}\n  wrote {png}")
    return alloc


if __name__ == "__main__":
    main()
