"""Assemble orbital ionization curves into totals."""

import numpy as np
from .constants import HYBRID_COVER_THRESH
from .beb import beb_orbital
from .bed import bed_orbital_smooth


def orbital_sigma(T, orbital, method="auto"):
    """Return one orbital's BEB or BED cross section in m^2."""
    if method == "beb":
        return beb_orbital(T, orbital["B"], orbital["U"], orbital["N"])

    use_bed = method == "bed" or (method == "auto" and orbital["covered"])
    if use_bed and orbital.get("dipole_cum") is not None:
        return bed_orbital_smooth(
            T,
            orbital["B"],
            orbital["U"],
            orbital["N"],
            orbital["dipole_cum"],
            orbital["Ni_bed"],
        )
    return beb_orbital(T, orbital["B"], orbital["U"], orbital["N"])


def total_cross_section(T, orbitals, method="auto", gross=False):
    """Sum occupied-orbital curves; ``gross=True`` applies charge weights."""
    T = np.atleast_1d(T)
    weights = [orbital.get("q", 1.0) if gross else 1.0 for orbital in orbitals]
    return np.array(
        [
            sum(
                weight * orbital_sigma(energy, orbital, method)
                for weight, orbital in zip(weights, orbitals)
            )
            for energy in T
        ]
    )


def assign_auger_charges(orbitals, double_ion_eV):
    """Assign q=2 above the double-ionization threshold, otherwise q=1."""
    for orbital in orbitals:
        orbital["q"] = 2.0 if orbital["B"] >= double_ion_eV else 1.0
    return orbitals


def bed_coverage_fraction(orbitals):
    """Return the fraction of orbitals with a usable BED reconstruction."""
    return (
        sum(1 for orbital in orbitals if orbital["covered"]) / len(orbitals)
        if orbitals
        else 0.0
    )


def use_gos_bed(orbitals, has_gos, thresh=HYBRID_COVER_THRESH):
    """Use GOS-BED when available and ordinary BED coverage is below ``thresh``."""
    return bool(has_gos) and bed_coverage_fraction(orbitals) < thresh
