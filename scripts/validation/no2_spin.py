#!/usr/bin/env python3
"""Diagnose NO2's UHF reference: spin contamination + stability.
Run:  python -m scripts.validation.no2_spin   (activate the venv first)"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto, scf

m = Chem.AddHs(Chem.MolFromSmiles("[O]N=O"))
AllChem.EmbedMolecule(m, randomSeed=1)
try:
    AllChem.MMFFOptimizeMolecule(m)
except Exception:
    AllChem.UFFOptimizeMolecule(m)
conf = m.GetConformer()
atom = "; ".join(
    f"{a.GetSymbol()} {conf.GetAtomPosition(a.GetIdx()).x:.6f} "
    f"{conf.GetAtomPosition(a.GetIdx()).y:.6f} {conf.GetAtomPosition(a.GetIdx()).z:.6f}"
    for a in m.GetAtoms()
)
mol = gto.M(atom=atom, basis="aug-cc-pVTZ", spin=1, unit="Angstrom", verbose=0)
print(f"geometry:\n  {atom}\n")

mf = scf.UHF(mol).run()
s2_uhf = mf.spin_square()[0]
print(f"UHF      E = {mf.e_tot:.6f}   <S^2> = {s2_uhf:.4f}   (ideal doublet = 0.75)")

# follow any internal instability to the genuine lower solution.
# build a density matrix from the stabilized MOs and restart UHF from it.
mo = mf.stability()[0]
if not np.allclose(mo, mf.mo_coeff):
    dm = mf.make_rdm1(mo, mf.mo_occ)  # DM from the stabilized orbitals
    mf3 = scf.UHF(mol)
    mf3.kernel(dm0=dm)  # restart from that DM (correct API)
    s2_stab = mf3.spin_square()[0]
    print(
        f"Stable   E = {mf3.e_tot:.6f}   <S^2> = {s2_stab:.4f}   "
        f"(E shift {mf3.e_tot - mf.e_tot:+.6f})"
    )
else:
    s2_stab = s2_uhf
    print("Stable   UHF is internally stable (stability found no lower solution)")

try:
    mfr = scf.ROHF(mol).run()
    print(
        f"ROHF     E = {mfr.e_tot:.6f}   <S^2> = {mfr.spin_square()[0]:.4f}  (pure: 0.75)"
    )
except Exception as ex:
    print(f"ROHF     skipped: {type(ex).__name__}: {ex}")

print("\n--- verdict ---")
if s2_uhf < 0.80:
    print("clean UHF -> fix = non-Hermitian RPA solver (recover Y block)")
elif s2_stab < 0.80:
    print("contaminated saddle point; stability-following lands ~0.75 ->")
    print("  fix = stability-follow the UHF before TDHF")
else:
    print("genuinely contaminated even after stability ->")
    print("  fix = ROHF reference feeding the GOS path")
