#!/usr/bin/env python3
"""Generate excitation data and plots for registered species.

Run as ``python -m scripts.generate.excitation [SPECIES ...]``.
"""

import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Input set + model settings: re-exported from xsec.species for programmatic use
# (for example, `from scripts.generate.excitation import TRIPLET_BOOST`).
from xsec.species import (  # noqa: F401
    BORN,
    DEFAULT_T_EV,
    F_OVERRIDE_KW,
    FC_WIDTH,
    FORBIDDEN_OFF,
    GEOM,
    INCLUDE_FORBIDDEN,
    INCLUDE_TRIPLETS,
    MOLECULES,
    NSTATES,
    SINGLET_EXCHANGE,
    SPECIES,
    TRIPLET_BOOST,
    USE_LIT_F,
    XC,
)

T = DEFAULT_T_EV  # incident-energy grid (eV): 5 eV -> 1 keV
MOL_BY_LABEL = {m[0]: m for m in MOLECULES}
OUT = os.path.join(PROJECT_ROOT, "model_output")


def run_one(label, T_eV=None):
    """Run the BEf/Ochkur excitation model for one species (by label) with the shared
    settings, returning an ExcitationResult. pyscf/rdkit are imported at call time, not at
    module load, so importing the config above stays lightweight."""
    if label not in SPECIES:
        raise KeyError(f"unknown species {label!r}; known: {', '.join(SPECIES)}")
    from xsec.pipeline import excitation_cross_section

    return excitation_cross_section(label, T if T_eV is None else T_eV)


# ============================================================================================
# generate + plot driver
# ============================================================================================
def _overview(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for label, res in results:
        ax.plot(
            T,
            res.sigma_total,
            lw=1.9,
            label=f"{label}  ({res.sigma_total.max():.2f} $\\rm\\AA^2$)",
        )
    ax.set_xscale("log")
    ax.set_xlim(T.min(), T.max())
    ax.set_ylim(0, None)
    ax.set_xlabel("incident electron energy  T  (eV)")
    ax.set_ylabel(r"excitation cross section  $\sigma$  ($\rm\AA^2$)")
    ax.set_title("Electron-impact excitation cross sections (BEf/Ochkur model)")
    ax.legend(fontsize=8, ncol=2, framealpha=0.9)
    ax.grid(which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "plots", "overview.png"), dpi=150)
    plt.close(fig)


def main(selection=None):
    from excitation import save_csv, plot_cross_section

    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
    rows = [m for m in MOLECULES if selection is None or m[0] in selection]
    print(
        f"{'species':>6} {'IP(eV)':>7} {'chans':>6} {'peak(A^2)':>10} {'@E(eV)':>7}  status"
    )
    print("-" * 52)
    results = []
    for label, *_ in rows:
        try:
            res = run_one(label)
            if res.n_channels == 0:
                print(
                    f"{label:>6} {res.IP_eV:>7.2f} {0:>6} {'-':>10} {'-':>7}  "
                    "no sub-IP channels"
                )
                continue
            save_csv(res, os.path.join(OUT, "data", f"{label}_excitation.csv"))
            plot_cross_section(
                res, os.path.join(OUT, "plots", f"{label}_excitation.png")
            )
            pk = float(res.sigma_total.max())
            pe = T[int(np.argmax(res.sigma_total))]
            print(
                f"{label:>6} {res.IP_eV:>7.2f} {res.n_channels:>6} {pk:>10.3f} {pe:>7.0f}  ok"
            )
            results.append((label, res))
        except Exception as e:
            print(
                f"{label:>6} {'-':>7} {'-':>6} {'-':>10} {'-':>7}  "
                f"FAILED: {type(e).__name__}: {str(e)[:45]}"
            )
    if results:
        _overview(results)
        print(
            f"\nwrote {len(results)}/{len(rows)} species to '{OUT}/data' and '{OUT}/plots'"
        )
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("species", nargs="*", choices=sorted(SPECIES))
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    try:
        import rdkit, pyscf  # noqa: F401
    except ImportError as e:
        sys.exit(
            f"missing dependency: {e.name}. Activate your venv and/or pip install rdkit pyscf."
        )
    main(set(args.species) or None)
