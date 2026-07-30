#!/usr/bin/env python3
"""Compare the CO A1Pi model channel with optical-emission measurements.

The independent reference is Mumma, Stone, and Zipf (1970/1971). Emission includes cascade feeding, so it bounds rather than isolates direct A1Pi excitation.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import re
import sys

import numpy as np

CM2_TO_A2 = 1e16  # cm^2 -> Angstrom^2
CHAN_RE = re.compile(r"^ch\d+_([0-9.]+)eV(?:_f([0-9.]+))?$")

# ---- reference values (see docstring for provenance) -------------------------------
MSZ = dict(
    peak=dict(
        E=25.0,
        sigma=5.0e-17 * CM2_TO_A2,
        unc=0.15,
        note="MSZ70 total A1Pi (emission, incl. cascade), peak",
    ),
    e300=dict(
        E=300.0,
        sigma=2.13e-17 * CM2_TO_A2,
        unc=0.15,
        note="MSZ70 total A1Pi (emission, incl. cascade), 300 eV",
    ),
)
F_VALUES = [
    ("Mumma-Stone-Zipf 1970 (lifetime, Re-corrected)", 0.15),
    ("Lassettre & Skerbele 1970 (EELS GOS)", 0.195),
    ("Hesser 1968 (lifetime, constant Re)", 0.094),
]
F_MODEL = 0.176  # the F_EXPT override applied to the model's A1Pi channel
W_A1PI = 8.02  # model channel threshold after the f-override W-shift (eV)


def model_a1pi(path, W0=W_A1PI, tol=0.15):
    """(T, sigma_A1Pi) summed over the degenerate A1Pi channel columns of the CSV."""
    with open(path) as fh:
        names = fh.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    T = data[:, names.index("T_eV")]
    cols = []
    for j, n in enumerate(names):
        m = CHAN_RE.match(n)
        if m and abs(float(m.group(1)) - W0) < tol:
            cols.append(j)
    if not cols:
        sys.exit(f"no A1Pi channel (ch*_{W0}eV_*) found in {path}")
    return T, data[:, cols].sum(axis=1), len(cols)


def main():
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "validation_data/excitation data/CO_excitation.csv"
    )
    T, sig, ncols = model_a1pi(path)
    print(f"model A1Pi channel: {ncols} degenerate columns from {path}")
    print(f"  model peak: {sig.max():.3f} A^2 at {T[np.argmax(sig)]:.0f} eV\n")

    print(f"{'reference':>55} {'E(eV)':>6} {'expt':>7} {'model':>7} {'ratio':>6}")
    for key in ("peak", "e300"):
        r = MSZ[key]
        mod = float(np.interp(r["E"], T, sig))
        print(
            f"{r['note']:>55} {r['E']:>6.0f} {r['sigma']:>7.3f} {mod:>7.3f} "
            f"{mod / r['sigma']:>6.2f}  (+-{r['unc']:.0%} expt; emission >= direct)"
        )

    print("\noscillator strength f(A1Pi <- X):")
    for src, f in F_VALUES:
        print(f"  {src:>50}: {f:.3f}")
    print(f"  {'model (F_EXPT override in use)':>50}: {F_MODEL:.3f}")
    print(
        "\nInterpretation: the model's A1Pi curve should sit at or slightly BELOW the"
        "\nMSZ emission values (they include cascade), within the stated ~15% plus"
        "\nthe 1970 calibration uncertainty. A model/emission ratio in ~0.8-1.2 at"
        "\n300 eV is corroboration independent of the JPCRD/EELS data; a large"
        "\ndeviation at 25 eV only would point at the near-threshold BEf shape."
    )


if __name__ == "__main__":
    main()
