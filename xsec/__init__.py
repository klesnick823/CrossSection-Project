"""Electron-impact excitation and ionization cross sections.

Use ``cross_sections()`` from Python or ``python -m xsec`` from the shell. Species
settings are defined in ``xsec.species``; results are returned as ``CrossSections``.
"""

from rate_coeffs import maxwell_rate
from .species import (
    DEFAULT_T_EV,
    REGISTRY,
    SPECIES,
    Species,
    resolve,
)
from .pipeline import (
    CrossSectionPipeline,
    CrossSectionRequest,
    cross_sections,
    excitation_cross_section,
    ionization_cross_section,
    prepare_request,
)
from .result import CrossSections

__all__ = [
    "cross_sections",
    "excitation_cross_section",
    "ionization_cross_section",
    "prepare_request",
    "CrossSectionRequest",
    "CrossSectionPipeline",
    "CrossSections",
    "Species",
    "SPECIES",
    "REGISTRY",
    "resolve",
    "DEFAULT_T_EV",
    "maxwell_rate",
    "export_chemistry",
]


def __getattr__(name):
    # lazy: `python -m xsec.chemistry` would otherwise re-execute a module already
    # imported by this package (runpy RuntimeWarning)
    if name == "export_chemistry":
        from .chemistry import export_chemistry

        return export_chemistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
