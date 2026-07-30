"""Coordinate excitation and ionization calculations on a shared energy grid.

The numerical methods remain in ``excitation.py`` and ``calculate/``. This module
validates inputs, runs the requested calculations, and assembles the result.
"""

from dataclasses import dataclass, field

import numpy as np

from .result import CrossSections
from .species import DEFAULT_T_EV, Species, resolve

PROCESSES = ("excitation", "ionization")
IONIZATION_LEVELS = ("beb", "bed", "gos-bed", "hybrid")


def _energy_grid(T_eV):
    grid = np.asarray(DEFAULT_T_EV if T_eV is None else T_eV, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("T_eV must be a one-dimensional grid with at least two points")
    if not np.all(np.isfinite(grid)) or np.any(grid <= 0.0):
        raise ValueError("T_eV must contain only finite, positive energies")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError("T_eV must be strictly increasing")
    return np.array(grid, copy=True)


def _process_selection(processes):
    if isinstance(processes, str):
        requested = PROCESSES if processes == "both" else (processes,)
    else:
        requested = tuple(processes)
    if not requested:
        raise ValueError(f"at least one process is required; choose from {PROCESSES}")
    unknown = set(requested) - set(PROCESSES)
    if unknown:
        raise ValueError(
            f"unknown process(es) {sorted(unknown)}; choose from {PROCESSES}"
        )
    return tuple(process for process in PROCESSES if process in requested)


def _ionization_level(level):
    if not isinstance(level, str):
        raise TypeError("level must be a string")
    normalized = level.lower().replace("_", "-")
    if normalized not in IONIZATION_LEVELS:
        raise ValueError(
            f"unknown ionization level {level!r}; choose from {IONIZATION_LEVELS}"
        )
    return normalized


@dataclass(frozen=True)
class CrossSectionRequest:
    """Resolved and validated inputs for one cross-section generation run."""

    molecule: str
    species: Species
    T_eV: np.ndarray
    processes: tuple[str, ...]
    ionization_level: str = "hybrid"
    verbose: bool = False
    excitation_overrides: dict = field(default_factory=dict)
    ionization_overrides: dict = field(default_factory=dict)

    def includes(self, process):
        return process in self.processes


def prepare_request(
    molecule,
    T_eV=None,
    *,
    processes=PROCESSES,
    level="hybrid",
    verbose=False,
    excitation_kwargs=None,
    ionization_kwargs=None,
):
    """Resolve and validate all inputs before either expensive solver starts."""
    if not isinstance(molecule, str) or not molecule.strip():
        raise ValueError("molecule must be a non-empty registry label or SMILES string")
    return CrossSectionRequest(
        molecule=molecule,
        species=resolve(molecule),
        T_eV=_energy_grid(T_eV),
        processes=_process_selection(processes),
        ionization_level=_ionization_level(level),
        verbose=bool(verbose),
        excitation_overrides=dict(excitation_kwargs or {}),
        ionization_overrides=dict(ionization_kwargs or {}),
    )


@dataclass
class CrossSectionPipeline:
    """Run the configured physics stages and assemble a :class:`CrossSections` result."""

    request: CrossSectionRequest

    @classmethod
    def from_input(
        cls,
        molecule,
        T_eV=None,
        *,
        processes=PROCESSES,
        level="hybrid",
        verbose=False,
        excitation_kwargs=None,
        ionization_kwargs=None,
    ):
        return cls(
            prepare_request(
                molecule,
                T_eV,
                processes=processes,
                level=level,
                verbose=verbose,
                excitation_kwargs=excitation_kwargs,
                ionization_kwargs=ionization_kwargs,
            )
        )

    def excitation_options(self):
        """Species defaults plus explicit overrides passed to ``excitation.solve``."""
        options = self.request.species.excitation_kwargs()
        options.update(self.request.excitation_overrides)
        return options

    def ionization_options(self):
        """Species defaults plus explicit overrides passed to the ionization solver."""
        options = self.request.species.ionization_kwargs()
        options.update(self.request.ionization_overrides)
        return options

    def run_excitation(self):
        """Run only the excitation generation stage."""
        if not self.request.includes("excitation"):
            raise ValueError("excitation is not enabled in this pipeline request")
        from excitation import solve

        return solve(
            self.request.species.smiles,
            self.request.T_eV,
            verbose=self.request.verbose,
            **self.excitation_options(),
        )

    def run_ionization(self):
        """Run only the ionization generation stage."""
        if not self.request.includes("ionization"):
            raise ValueError("ionization is not enabled in this pipeline request")
        from calculate import ionization_cross_section as solve

        return solve(
            self.request.species.smiles,
            self.request.T_eV,
            level=self.request.ionization_level,
            verbose=self.request.verbose,
            **self.ionization_options(),
        )

    def run(self):
        """Run the requested calculations and combine their results."""
        excitation = (
            self.run_excitation() if self.request.includes("excitation") else None
        )
        ionization = (
            self.run_ionization() if self.request.includes("ionization") else None
        )
        return CrossSections(
            molecule=self.request.molecule,
            species=self.request.species,
            T_eV=self.request.T_eV,
            excitation=excitation,
            ionization=ionization,
        )


def excitation_cross_section(molecule, T_eV=None, verbose=False, **overrides):
    """Generate excitation cross sections for a registry label or SMILES string."""
    pipeline = CrossSectionPipeline.from_input(
        molecule,
        T_eV,
        processes=("excitation",),
        verbose=verbose,
        excitation_kwargs=overrides,
    )
    return pipeline.run_excitation()


def ionization_cross_section(
    molecule, T_eV=None, level="hybrid", verbose=False, **overrides
):
    """Generate ionization cross sections for a registry label or SMILES string."""
    pipeline = CrossSectionPipeline.from_input(
        molecule,
        T_eV,
        processes=("ionization",),
        level=level,
        verbose=verbose,
        ionization_kwargs=overrides,
    )
    return pipeline.run_ionization()


def cross_sections(
    molecule,
    T_eV=None,
    processes=PROCESSES,
    level="hybrid",
    verbose=False,
    excitation_kwargs=None,
    ionization_kwargs=None,
):
    """Generate the requested cross sections.

    Use :class:`CrossSectionPipeline` directly to inspect the prepared request or run
    one calculation at a time.
    """
    return CrossSectionPipeline.from_input(
        molecule,
        T_eV,
        processes=processes,
        level=level,
        verbose=verbose,
        excitation_kwargs=excitation_kwargs,
        ionization_kwargs=ionization_kwargs,
    ).run()
