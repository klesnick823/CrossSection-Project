#!/usr/bin/env python3
"""Create base-set versus model-excitation plots for available species.

Species without both required inputs are skipped.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import os
import sys

from scripts.plots import (
    base_vs_model as pbvm,
)  # reuses the LXCat parser + overlay plotter

LABELS = ["H2O", "CO", "CO2", "CH4", "NO", "NO2", "N2O", "NH3", "Xe"]
BASE_DIRS = [
    "experimental/excited",
    "experimental/excitation",
    "experimental",
    "excited",
    "excitation",
    ".",
]
MODEL_DIRS = [
    "model_output/data",
    os.path.join("validation_data", "excitation data"),
    ".",
]
OUT = "comparison_plots"


def _find(fnames, dirs):
    for d in dirs:
        for fn in fnames:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                return p
    return None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    sel = set(argv) or None
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for lab in LABELS:
        if sel and lab not in sel:
            continue
        base = _find([f"{lab}_base.txt", f"LXCat_{lab}_base.txt"], BASE_DIRS)
        model = _find([f"{lab}_excitation.csv"], MODEL_DIRS)
        if not base:
            print(f"{lab:>5}: no base set found -- skipped")
            continue
        if not model:
            print(
                f"{lab:>5}: no model CSV (run: python -m scripts.generate.excitation {lab}) -- skipped"
            )
            continue
        out = os.path.join(OUT, f"{lab}_base_vs_model.png")
        try:
            pbvm.main(
                [
                    "--base",
                    base,
                    "--model",
                    model,
                    "--out",
                    out,
                    "--title",
                    f"{lab}: base set vs model excitation",
                ]
            )
            n += 1
        except Exception as e:
            print(f"{lab:>5}: FAILED ({type(e).__name__}: {str(e)[:60]})")
    print(f"\nwrote {n} comparison plot(s) to '{OUT}/'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
