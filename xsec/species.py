"""Species definitions and shared solver settings.

Registry entries contain the geometry, ionization potential, basis, spin, and
per-species overrides used by both generation and validation.
"""

from dataclasses import dataclass, field

import numpy as np

# ============================================================================================
# model-wide excitation settings (formerly module constants of scripts.generate.excitation)
# ============================================================================================
XC = "camb3lyp"  # range-separated hybrid, good for Rydberg states
NSTATES = 40  # TDDFT roots requested per species
INCLUDE_TRIPLETS = (
    True  # Ochkur-Rudge spin-forbidden channels (closed-shell species only)
)
USE_LIT_F = True  # rescale matched channels to literature oscillator strengths
BORN = "gos"  # numerical generalized-oscillator-strength Born (accurate shape)
FC_WIDTH = 0.35  # eV: Franck-Condon threshold broadening of dipole channels
SINGLET_EXCHANGE = True  # Ochkur-Rudge exchange interference on spin-allowed channels
INCLUDE_FORBIDDEN = True  # dipole-forbidden singlets via GOS (e.g. N2O B1Delta)

# shared incident-energy grid (eV): 5 eV -> 1 keV, covers excitation and ionization
DEFAULT_T_EV = np.logspace(np.log10(5.0), 3.0, 200)


@dataclass(frozen=True)
class Species:
    """Inputs and solver overrides for one target.

    Missing geometry or ionization-potential values are calculated by the solvers.
    """

    label: str
    smiles: str
    ip_ev: float = None  # experimental first IP (eV, NIST); sub-IP cutoff + BE scale
    geometry: str = None  # pyscf atom spec (Angstrom, NIST CCCBDB); None -> RDKit/MMFF
    basis: str = "aug-cc-pvtz"
    ecp: str = None  # effective core potential for heavy atoms
    spin: int = None  # 2S override; None -> electron-count parity
    # --- per-species excitation refinements --------------------------------------------------
    # Empirical near-threshold triplet enhancement (A, s): 1 + A*exp(-(T/W-1)/s), applied to
    # triplet channels below 8 eV. Calibrated on the CO a3Pi deficit (first-order exchange runs
    # ~2-3x low); not universal, so it is scoped per species. A species with a boost is
    # calibrated rather than predicted there.
    triplet_boost: tuple = None
    # Dipole-forbidden singlet channels via the numerical GOS. For open-shell radicals the
    # forbidden-channel normalization is unreliable and inflates the total (NO: ~4 A^2), so
    # those species disable it.
    include_forbidden: bool = INCLUDE_FORBIDDEN
    solve_kwargs: dict = field(
        default_factory=dict
    )  # extra excitation.solve() overrides
    # --- per-species ionization refinements ---------------------------------------------------
    ion_kwargs: dict = field(
        default_factory=dict
    )  # extra ionization_cross_section() kwargs
    fullname: str = ""  # human-readable name (chemistry-file export); label if empty
    notes: str = ""

    def excitation_kwargs(self, use_literature_f=None):
        """Return excitation solver options for this species."""
        kw = dict(
            basis=self.basis,
            xc=XC,
            ip_ev=self.ip_ev,
            ecp=self.ecp,
            spin=self.spin,
            nstates=NSTATES,
            include_triplets=INCLUDE_TRIPLETS,
            atoms=self.geometry,
            born=BORN,
            triplet_boost=self.triplet_boost,
            fc_width=FC_WIDTH,
            singlet_exchange=SINGLET_EXCHANGE,
            include_forbidden=self.include_forbidden,
        )
        lit = USE_LIT_F if use_literature_f is None else use_literature_f
        if lit:
            import excitation_experiment as xdata

            kw["f_override"] = xdata.f_overrides(self.label)  # None when no data exists
        kw.update(self.solve_kwargs)
        return kw

    def ionization_kwargs(self):
        """Return ionization solver options for this species."""
        kw = dict(basis=self.basis, spin=self.spin)
        if self.ecp:
            kw["ecp"] = self.ecp
        if self.ip_ev:
            kw["ip_eV"] = self.ip_ev  # experimental IP feeds the GOS dipole threshold
        kw.update(self.ion_kwargs)
        return kw


# ============================================================================================
# the validated input set
# (IPs: NIST WebBook; geometries: NIST CCCBDB. rdkit/MMFF badly stretches the cumulated
# triatomics -- N2O, CO2 bonds ~0.25 A too long, corrupting the whole spectrum -- so every
# registry species carries an explicit experimental geometry.)
# ============================================================================================
REGISTRY = [
    Species(
        "H2O",
        "O",
        12.62,
        "O 0 0 0; H 0.7572 0 0.5865; H -0.7572 0 0.5865",  # r 0.9572, 104.52 deg
        fullname="Water",
    ),
    Species(
        "CO",
        "[C-]#[O+]",
        14.01,
        "C 0 0 0; O 0 0 1.1283",
        triplet_boost=(3.0, 1.2),  # calibrated a3Pi enhancement, scoped to CO only
        fullname="Carbon Monoxide",
    ),
    Species(
        "CO2",
        "O=C=O",
        13.78,
        "O 0 0 -1.1600; C 0 0 0; O 0 0 1.1600",
        fullname="Carbon Dioxide",
    ),
    Species(
        "CH4",
        "C",
        12.61,
        (
            "C 0 0 0; H 0.6276 0.6276 0.6276; H 0.6276 -0.6276 -0.6276; "
            "H -0.6276 0.6276 -0.6276; H -0.6276 -0.6276 0.6276"
        ),  # r 1.087
        ion_kwargs={"ip_eV": 13.60},  # vertical IP for the ionization dipole threshold
        fullname="Methane",
    ),
    Species(
        "NO",
        "[N]=O",
        9.26,
        "N 0 0 0; O 0 0 1.1508",
        include_forbidden=False,  # doublet radical: forbidden-GOS norm unreliable
        # The reference f values represent nu'=0-3 band fractions, so they normalize the
        # ab initio channels without replacing their electronic excitation energies.
        solve_kwargs={"override_W": False},
        fullname="Nitric Oxide",
        notes="doublet radical; nu'=0-3 effective oscillator strengths",
    ),
    Species(
        "NO2",
        "[O-][N+]=O",
        9.59,
        "N 0 0 0; O 1.0989 0 0.4653; O -1.0989 0 0.4653",  # r 1.1934, 134.1 deg
        include_forbidden=False,  # doublet radical: forbidden-GOS norm unreliable
        ion_kwargs={"reference": "rohf"},  # spin-pure open-shell reference
        fullname="Nitrogen Dioxide",
        notes="doublet radical",
    ),
    Species(
        "N2O",
        "[N-]=[N+]=O",
        12.89,
        "N 0 0 -1.1282; N 0 0 0; O 0 0 1.1842",
        fullname="Nitrous Oxide",
    ),
    Species(
        "NH3",
        "N",
        10.07,
        (
            "N 0 0 0; H 0.9372 0 0.3809; H -0.4686 0.8116 0.3809; "
            "H -0.4686 -0.8116 0.3809"
        ),  # r 1.0116, 106.7 deg
        fullname="Ammonia",
    ),
    Species(
        "Xe",
        "[Xe]",
        12.13,
        "Xe 0 0 0",
        basis="def2-tzvpd",
        ecp="def2-tzvp",
        spin=0,
        fullname="Xenon",
        notes="heavy atom: diffuse basis + ECP; ionization GOS unavailable -> BED; "
        "4d Auger double-ionization threshold 33.10 eV for gross weighting",
    ),
]

SPECIES = {s.label: s for s in REGISTRY}

# --------------------------------------------------------------------------------------------
# legacy views (the shapes scripts.generate.excitation / scripts.validation.excitation historically exposed)
# --------------------------------------------------------------------------------------------
MOLECULES = [(s.label, s.smiles, s.ip_ev, s.basis, s.ecp, s.spin) for s in REGISTRY]
GEOM = {s.label: s.geometry for s in REGISTRY}
TRIPLET_BOOST = {s.label: s.triplet_boost for s in REGISTRY if s.triplet_boost}
F_OVERRIDE_KW = {s.label: s.solve_kwargs for s in REGISTRY if s.solve_kwargs}
FORBIDDEN_OFF = {s.label for s in REGISTRY if not s.include_forbidden}


def _safe(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_") or "mol"


def resolve(molecule):
    """Resolve a registry label or SMILES string to a :class:`Species` record."""
    if molecule in SPECIES:
        return SPECIES[molecule]
    for s in REGISTRY:
        if s.label.lower() == molecule.lower() or s.smiles == molecule:
            return s
    return Species(label=_safe(molecule), smiles=molecule)
