"""Physical constants and model thresholds for the ionization cross-section package."""

import numpy as np

R_EV = 13.605693  # Rydberg, eV
A0 = 5.29177211e-11  # Bohr radius, m
HARTREE = 27.211386  # eV per hartree
S0 = 4 * np.pi * A0**2  # 4 pi a0^2 = 3.519e-20 m^2 (BED/BEB magnitude scale)
MC2_EV = 510998.95  # electron rest energy, eV (relativistic RBEB)
ALPHA = 7.2973525693e-3  # fine-structure constant; R = alpha^2 mc^2 / 2

# An orbital is treated with BED only if its projected continuum is 'covered' this far in
# scaled ejected energy w (and by at least N_COVER states); otherwise BEB (Q=1) is used.
W_COVER = 1.5
N_COVER = 3

# Molecular hybrid selector: if fewer than this fraction of channels are BED-'covered', the
# per-orbital dipole reconstruction has degenerated toward BEB and the molecular GOS-BED
# dipole is used instead. Physical, experiment-free criterion (reads the calculation).
HYBRID_COVER_THRESH = 0.30
