"""Bethe sum-rule diagnostic used by convergence runs."""

import numpy as np
from .gos import _augment_diffuse, form_factors
from .structure import geometry_from_smiles, molecular_spin


def validate_bethe_sum_mol(
    smiles="O",
    basis="aug-cc-pVTZ",
    n_diffuse=3,
    seed=1,
    Kmags=(0.1, 0.5, 1.0, 2.0, 4.0),
):
    """Evaluate the molecular Bethe sum rule on a momentum grid.

    The returned ratio should remain near one when the response basis
    captures the relevant generalized oscillator strength.
    """
    from pyscf import gto, scf

    m, atom = geometry_from_smiles(smiles, seed)
    elems = sorted({a.GetSymbol() for a in m.GetAtoms()})
    bset = (
        {e: _augment_diffuse(e, basis, n_diffuse) for e in elems}
        if n_diffuse > 0
        else basis
    )
    spin = molecular_spin(m)
    mol = gto.M(atom=atom, basis=bset, unit="Angstrom", spin=spin, verbose=0)
    open_shell = mol.spin != 0
    mf = (scf.UHF(mol) if open_shell else scf.RHF(mol)).run()
    if open_shell:
        na, nb = mol.nelec
        nmo = mf.mo_coeff.shape[-1]
        ncap = na * (nmo - na) + nb * (nmo - nb)  # alpha + beta ov pairs
    else:
        nocc = mol.nelectron // 2
        ncap = nocc * (mf.mo_coeff.shape[1] - nocc)
    td = mf.TDHF()
    td.nstates = min(ncap, 400)  # full spectrum (capped) for a meaningful f-sum
    try:
        td.kernel()
    except (
        np.linalg.LinAlgError
    ):  # UHF RPA instability (radicals) -> TDA for the diagnostic
        td = mf.TDA()
        td.nstates = min(ncap, 400)
        td.kernel()
    E, N = td.e, mol.nelectron

    label = f"{basis}+{n_diffuse}diffuse" if n_diffuse > 0 else basis
    print(f"\nBethe sum rule on '{smiles}' / {label}  (N = {N}, {len(E)} states):")
    print("    K(1/a0)    sum_n f_n(K)    /N")
    Ks, ratios = [], []
    for Km in Kmags:
        Kvecs = Km * np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        eps = form_factors(mol, mf.mo_coeff, td.xy, Kvecs)
        fK = (2 * E[:, None] / Km**2) * np.abs(eps) ** 2
        S = float(np.mean(np.sum(fK, axis=0)))  # sum over states, avg over 3 axes
        print(f"   {Km:7.3f}    {S:10.4f}    {S / N:6.3f}")
        Ks.append(float(Km))
        ratios.append(S / N)
    return np.array(Ks), np.array(ratios)
