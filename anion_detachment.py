"""Electron-impact detachment estimates for molecular anions.

Thresholds come from delta-DFT. The cross-section magnitude and shape use an O- calibration, with the anion HOMO size as a diagnostic. Results are estimates rather than first-principles scattering data.
"""

from dataclasses import dataclass, field

import numpy as np

from physconst import HARTREE_EV as _HARTREE, A02_TO_A2 as _A02_TO_A2

# ---- O- calibration anchor (Peart, Forrest & Dolder 1979; fit MAPE ~5%) ----------------------
_EA_O = 1.461  # electron affinity of O, eV
_SMAX_O = 6.21  # O- peak cross section, A^2
_EHALF_O = 8.70  # rise half-width above threshold, eV
_P_O = 6.64  # rise sharpness
_BETHE_A, _BETHE_B = 229.0, -499.0  # O- Bethe tail: (a lnE + b)/E, A^2


@dataclass
class DetachmentResult:
    smiles: str
    charge: int
    VDE_eV: float  # computed vertical detachment energy (threshold)
    r2_bohr2: float  # HOMO spatial variance (loosely-bound electron size)
    sigma_max_size: float  # magnitude from orbital-extent route (primary), A^2
    sigma_max_bind: float  # magnitude from 1/EA binding route (cross-check), A^2
    T_eV: np.ndarray = field(repr=False)
    sigma: np.ndarray = field(
        repr=False
    )  # detachment cross section, A^2 (primary route)

    @property
    def route_agreement(self):
        """size/bind ratio. ~1 => normal anion, high confidence. >>1 => diffuse (H--like),
        trust the size route. <1 => unusually compact."""
        return (
            self.sigma_max_size / self.sigma_max_bind
            if self.sigma_max_bind > 0
            else float("inf")
        )

    @property
    def confidence(self):
        r = self.route_agreement
        if 0.6 <= r <= 1.7:
            return "high (routes agree; compact anion, well inside calibration)"
        if 1.7 < r <= 4.0:
            return "moderate (diffuse anion; size route trusted, ~factor 2-3)"
        return "low (routes diverge strongly; diffuse/anomalous -- treat as order-of-magnitude)"


def _shape(E, VDE, sigma_max):
    E = np.atleast_1d(np.asarray(E, float))
    x = np.clip(E - VDE, 0.0, None)
    hill = sigma_max * x**_P_O / (x**_P_O + _EHALF_O**_P_O)
    bethe = np.clip(
        (sigma_max / _SMAX_O) * (_BETHE_A * np.log(E) + _BETHE_B) / E, 0.0, None
    )
    return np.where(E > VDE, np.minimum(hill, bethe), 0.0)


def _structure_and_energies(smiles, basis, xc, spin_anion):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyscf import gto, dft

    m0 = Chem.MolFromSmiles(smiles)
    if m0 is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    q = Chem.GetFormalCharge(m0)
    if q >= 0:
        raise ValueError(
            f"{smiles!r} has net charge {q} >= 0: not an anion. Detachment is "
            "defined for negative ions; use a BEB ionization pipeline instead."
        )
    m = Chem.AddHs(m0)
    if AllChem.EmbedMolecule(m, randomSeed=1) != 0:
        raise ValueError("could not generate a 3D geometry for this SMILES")
    AllChem.MMFFOptimizeMolecule(m)
    conf = m.GetConformer()
    atoms = [
        (a.GetSymbol(), tuple(conf.GetAtomPosition(i)))
        for i, a in enumerate(m.GetAtoms())
    ]
    nelec = sum(a.GetAtomicNum() for a in m.GetAtoms()) - q
    sa = (nelec % 2) if spin_anion is None else spin_anion

    if not isinstance(xc, str):
        raise TypeError("xc must name one density functional")
    mol_a = gto.M(atom=atoms, basis=basis, charge=q, spin=sa)
    mf_a = dft.UKS(mol_a)
    mf_a.xc = xc
    mf_a.kernel()
    if not mf_a.converged:
        raise RuntimeError("anion SCF did not converge")
    mol_n = gto.M(atom=atoms, basis=basis, charge=q + 1, spin=abs(sa - 1))
    mf_n = dft.UKS(mol_n)
    mf_n.xc = xc
    mf_n.kernel()
    if not mf_n.converged:
        raise RuntimeError("neutral SCF did not converge")
    VDE = (mf_n.e_tot - mf_a.e_tot) * _HARTREE
    if VDE <= 0:
        raise ValueError(
            f"computed VDE = {VDE:.2f} eV <= 0: not a bound anion at {xc}/{basis}; "
            "try a larger diffuse basis (e.g. d-aug-cc-pvtz)"
        )

    # HOMO spatial variance <r^2>-<r>^2 (origin-independent size of the least-bound electron)
    r1 = mol_a.intor("int1e_r", comp=3)
    r2 = mol_a.intor("int1e_r2")
    best = None
    for sp in (0, 1):
        occ, en, C = mf_a.mo_occ[sp], mf_a.mo_energy[sp], mf_a.mo_coeff[sp]
        idx = np.where(occ > 0)[0]
        if len(idx):
            h = idx[np.argmax(en[idx])]
            if best is None or en[h] > best[0]:
                best = (en[h], C[:, h])
    c = best[1]
    rx, ry, rz = (float(c @ r1[k] @ c) for k in range(3))
    var = float(c @ r2 @ c) - (rx**2 + ry**2 + rz**2)
    return VDE, max(var, 0.0), q, xc


def solve(
    smiles,
    T_eV,
    basis="aug-cc-pvtz",
    xc="camb3lyp",
    spin_anion=None,
    C_r2=0.586,
    verbose=True,
):
    """Calculate an anion detachment curve from SMILES.

    ``C_r2`` sets the orbital-size calibration. Returns sigma in A^2.
    """
    VDE, r2, q, used_xc = _structure_and_energies(smiles, basis, xc, spin_anion)
    smax_size = C_r2 * r2  # primary: orbital-extent route
    smax_bind = _SMAX_O * (_EA_O / VDE)  # cross-check: 1/EA binding route
    T = np.asarray(T_eV, float)
    sigma = _shape(T, VDE, smax_size)
    res = DetachmentResult(
        smiles=smiles,
        charge=q,
        VDE_eV=VDE,
        r2_bohr2=r2,
        sigma_max_size=smax_size,
        sigma_max_bind=smax_bind,
        T_eV=T,
        sigma=sigma,
    )
    if verbose:
        print(
            f"  {smiles}: VDE={VDE:.2f} eV  <r^2>_HOMO={r2:.2f} bohr^2  [{used_xc}/{basis}]"
        )
        print(
            f"    sigma_max  size-route {smax_size:.2f} A^2 | bind-route {smax_bind:.2f} A^2 "
            f"| ratio {res.route_agreement:.2f}"
        )
        print(f"    peak sigma {sigma.max():.2f} A^2   confidence: {res.confidence}")
    return res


def _demo(anions=("[OH-]",)):
    T = np.logspace(0, 3, 200)  # 1 eV .. 1 keV
    print("=" * 62)
    print(" general anion electron-detachment solver  (e + A- -> A + 2e)")
    print("=" * 62)
    print("\n[1] calibrating orbital-extent constant C_r2 on O- ...")
    o = solve("[O-]", T, C_r2=0.586)
    C = _SMAX_O / o.r2_bohr2  # C_r2 = 6.21 / <r^2>_O
    print(f"    -> C_r2 = 6.21 / {o.r2_bohr2:.2f} = {C:.4f}  A^2/bohr^2\n")
    print("[2] solving requested anions with the calibrated C_r2:")
    for smi in anions:
        r = solve(smi, T, C_r2=C)
        print(
            f"      sigma@20eV = {np.interp(20, T, r.sigma):.2f} A^2,  "
            f"peak = {r.sigma.max():.2f} A^2\n"
        )


if __name__ == "__main__":
    import sys

    try:
        import rdkit, pyscf  # noqa: F401
    except ImportError as e:
        sys.exit(
            f"missing dependency: {e.name}. Activate your venv (source venv/bin/activate) "
            f"and/or `pip install rdkit pyscf`, then re-run."
        )
    # anions to solve can be passed on the command line, e.g.  python -m anion_detachment "[OH-]" "[SH-]"
    _demo(tuple(sys.argv[1:]) or ("[OH-]",))
