"""Public interface for electron-impact ionization cross sections.

See ``calculate/README.md`` for the calculation flow and model levels.
"""

from dataclasses import dataclass

import numpy as np

from rate_coeffs import maxwell_rate

from .aggregate import total_cross_section, use_gos_bed
from .bed_inputs import all_orbital_inputs
from .gos import gos_born_cross_section

__all__ = ["IonizationResult", "ionization_cross_section"]


@dataclass
class IonizationResult:
    """Cross section and diagnostics on an incident-energy grid.

    ``sigma`` is in 1e-20 m^2, numerically equal to Angstrom^2.
    """

    T_eV: np.ndarray
    sigma: np.ndarray
    level: str
    bed: np.ndarray = None
    gos_bed: np.ndarray = None
    orbitals: list = None
    info: dict = None

    def rate(self, Te_eV):
        """Return the Maxwellian rate coefficient in m^3/s."""
        out = maxwell_rate(self.T_eV, self.sigma, Te_eV)
        return float(out[0]) if np.ndim(Te_eV) == 0 else out


def _gos_bed_curve(smiles, T_eV, options):
    return gos_born_cross_section(smiles, T_eV, exchange="bed", **options)


def ionization_cross_section(
    smiles,
    T_eV,
    level="hybrid",
    *,
    basis="aug-cc-pVTZ",
    ecp=None,
    spin=None,
    seed=1,
    ip_method="koopmans",
    ip_eV=None,
    n_diffuse=4,
    sphere_L=6,
    nstates=None,
    xc=None,
    reference="uhf",
    verbose=False,
):
    """Calculate a total ionization cross section from SMILES.

    ``level`` may be ``beb``, ``bed``, ``gos-bed``, or ``hybrid``. The result is
    returned in 1e-20 m^2 on ``T_eV``.
    """
    T = np.atleast_1d(np.asarray(T_eV, float))
    lv = level.lower().replace("_", "-")
    if ecp is not None and lv == "hybrid":
        lv = "bed"
    if ecp is not None and lv in ("gos-bed", "gosbed"):
        raise ValueError("GOS-BED does not support ECP targets; use BEB or BED")

    if lv in ("beb", "bed"):
        orbitals, info = all_orbital_inputs(
            smiles,
            basis=basis,
            ecp=ecp,
            spin=spin,
            seed=seed,
            ip_method=ip_method,
        )
        method = "beb" if lv == "beb" else "auto"
        sigma = total_cross_section(T, orbitals, method=method) * 1e20
        return IonizationResult(
            T,
            sigma,
            lv,
            bed=sigma if lv == "bed" else None,
            orbitals=orbitals,
            info=info,
        )

    gos_options = {
        "basis": basis,
        "n_diffuse": n_diffuse,
        "sphere_L": sphere_L,
        "nstates": nstates,
        "ip_method": ip_method,
        "ip_eV": ip_eV,
        "xc": xc,
        "spin": spin,
        "seed": seed,
        "reference": reference,
        "verbose": verbose,
    }

    if lv in ("gos-bed", "gosbed"):
        gos_bed, info = _gos_bed_curve(smiles, T, gos_options)
        return IonizationResult(T, gos_bed, "gos-bed", gos_bed=gos_bed, info=info)

    if lv == "hybrid":
        orbitals, bed_info = all_orbital_inputs(
            smiles,
            basis=basis,
            ecp=ecp,
            spin=spin,
            seed=seed,
            ip_method=ip_method,
        )
        bed = total_cross_section(T, orbitals, method="auto") * 1e20

        gos_bed, gos_info = _gos_bed_curve(smiles, T, gos_options)
        pick_gos = use_gos_bed(orbitals, True)
        sigma = gos_bed if pick_gos else bed
        return IonizationResult(
            T,
            sigma,
            "gos-bed" if pick_gos else "bed",
            bed=bed,
            gos_bed=gos_bed,
            orbitals=orbitals,
            info=gos_info if pick_gos else bed_info,
        )

    raise ValueError(f"unknown level {level!r}; choose beb / bed / gos-bed / hybrid")
