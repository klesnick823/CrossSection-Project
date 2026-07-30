# `calculate`: ionization calculations

This package turns a molecular SMILES string and an incident-energy grid into an
electron-impact ionization cross section.

## Calculation routes

```text
SMILES -> structure.py
             |
             +-> bed_inputs.py -> beb.py/bed.py -------+
             |                                         +-> aggregate.py
             +-> gos.py -> GOS-Born/GOS-BED -----------+-> IonizationResult
```

`structure.py` builds one shared RDKit geometry. `bed_inputs.py` then uses PySCF to produce each occupied orbital's binding energy
`B`, kinetic energy `U`, occupation `N`, and dipole pseudo-spectrum. The selected model
then calculates an orbital or molecular curve. `aggregate.py` sums orbital curves and
applies the hybrid coverage rule.

The public entry point is `ionization_cross_section()` in `__init__.py`.

```python
import numpy as np
from calculate import ionization_cross_section

energy_eV = np.geomspace(10.0, 1000.0, 200)
result = ionization_cross_section("O", energy_eV, level="hybrid")

print(result.level)
print(result.sigma)       # 1e-20 m^2, numerically equal to Angstrom^2
print(result.rate(10.0))  # m^3/s
```

`"O"` is the SMILES representation used here for water; RDKit adds its implicit
hydrogens.

## Cross-section types

- `beb`: analytic Binary-Encounter-Bethe calculation from `B`, `U`, and `N`.
- `bed`: Binary-Encounter-Dipole calculation using the reconstructed orbital dipole.
- `gos-bed`: molecular generalized oscillator strength inserted into the BED formula.
- `hybrid`: calculates BED and GOS-BED, then selects one using BED coverage.

Use `beb` for a quick check and `hybrid` for the normal production calculation.

## Files by model

- `beb.py`: BEB and relativistic RBEB formulas.
- `bed.py`: BED formulas and dipole reconstruction.
- `gos.py`: GOS-Born, Born-Ochkur, and GOS-BED calculations.
- `bed_inputs.py`: RDKit/PySCF orbital inputs for BEB and BED.

Shared files:

- `__init__.py`: public API and model selection.
- `aggregate.py`: totals, hybrid selection, and Auger weights.
- `constants.py`: physical constants and coverage thresholds.
- `structure.py`: shared SMILES embedding and spin detection.
- `validation.py`: production Bethe-sum diagnostic.

For the complete excitation-plus-ionization pipeline, run:

```bash
python -m xsec H2O --process ionization --level hybrid
```
