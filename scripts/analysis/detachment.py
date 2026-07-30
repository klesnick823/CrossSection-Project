"""Calibrated electron-impact detachment curves for negative ions.

H- follows Walton, Peart, and Dolder (1971); compact first-row anions use an O- calibration from Peart, Forrest, and Dolder (1979). These curves are estimates and are separate from the BED ionization model.
"""

# --- repo root on sys.path (script relocated under scripts/) ---
import os as _os, sys as _sys

_sys.path.insert(
    0,
    _os.path.abspath(_os.path.join(_os.path.dirname(__file__), _os.pardir, _os.pardir)),
)
# --- end path shim ---

import numpy as np

from physconst import A02_TO_A2

_R = 13.606  # Rydberg, eV


def _bethe_H(E):
    """Kim & Inokuti 1971 asymptotic total detachment cross section for H- (A^2)."""
    return np.clip(
        4 * np.pi * A02_TO_A2 * (_R / E) * (7.484 * np.log(E / _R) + 25.3), 0.0, None
    )


def detachment_hill(E_eV, EA_eV, sigma_max, E_half, p=4.0):
    """Saturating (Hill) rise to a plateau: sigma = sigma_max * x^p/(x^p + E_half^p),
    x = E - EA. This is the shape the measured H- data actually follows. Returns A^2."""
    E = np.atleast_1d(np.asarray(E_eV, float))
    x = np.clip(E - EA_eV, 0.0, None)
    sig = sigma_max * x**p / (x**p + E_half**p)
    sig = np.where(E > EA_eV, sig, 0.0)
    return sig if np.ndim(E_eV) else float(sig[0])


def detachment_H_minus(E_eV):
    """e + H- -> H + 2e, calibrated to Walton-Peart-Dolder 1971 + Kim-Inokuti Bethe tail (A^2).
    Good to ~20-25% (the data's own scatter) over ~3-1000 eV. Does not include the narrow H2-
    resonance near 14.2 eV, which washes out in any rate coefficient."""
    E = np.atleast_1d(np.asarray(E_eV, float))
    hill = detachment_hill(
        E, 0.754, sigma_max=36.4, E_half=6.54, p=4.28
    )  # fit to Table 1
    sig = np.where(E > 0.754, np.minimum(hill, _bethe_H(E)), 0.0)  # Bethe tail splice
    return sig if np.ndim(E_eV) else float(sig[0])


def fit_detachment(E_data, sigma_data, EA_eV, sigma_err=None, p0=(30.0, 6.0, 4.0)):
    """Calibrate (sigma_max, E_half, p) of the Hill form to a measured reference curve. Pass
    sigma_err (same units as sigma_data) to weight by experimental error. Returns the fitted
    params and the RMS relative residual. Use this on O- data, then transfer to OH-."""
    from scipy.optimize import curve_fit

    E = np.asarray(E_data, float)
    s = np.asarray(sigma_data, float)
    f = lambda E, smax, Eh, p: detachment_hill(E, EA_eV, smax, Eh, p)
    kw = dict(p0=p0, maxfev=40000)
    if sigma_err is not None:
        kw.update(sigma=np.asarray(sigma_err, float), absolute_sigma=True)
    popt, _ = curve_fit(f, E, s, **kw)
    rms = float(np.sqrt(np.mean(((f(E, *popt) - s) / s) ** 2)) * 100)
    return dict(sigma_max=popt[0], E_half=popt[1], p=popt[2], rms_percent=rms)


def detachment_O_minus(E_eV):
    """e + O- -> O + 2e, calibrated to Peart, Forrest & Dolder 1979 (J. Phys. B 12, 847),
    Table 2 (peak 6.5 A^2 at ~28 eV). Hill rise capped by a data-fit Bethe tail. MAPE ~5%
    over 10-990 eV. Excludes the weak O2- structure near 18 eV."""
    E = np.atleast_1d(np.asarray(E_eV, float))
    hill = detachment_hill(E, 1.461, sigma_max=6.21, E_half=8.70, p=6.64)
    bethe = np.clip((229.0 * np.log(E) - 499.0) / E, 0.0, None)
    sig = np.where(E > 1.461, np.minimum(hill, bethe), 0.0)
    return sig if np.ndim(E_eV) else float(sig[0])


def detachment_OH_minus(E_eV):
    """Estimate OH- detachment by scaling the measured O- analogue.

    No direct OH- dataset is used; treat the magnitude as uncertain by roughly a factor of two.
    """
    s = 1.461 / 1.828  # EA_O / EA_OH size scaling
    E = np.atleast_1d(np.asarray(E_eV, float))
    hill = detachment_hill(E, 1.828, sigma_max=6.21 * s, E_half=8.70, p=6.64)
    bethe = np.clip(s * (229.0 * np.log(E) - 499.0) / E, 0.0, None)
    sig = np.where(E > 1.828, np.minimum(hill, bethe), 0.0)
    return sig if np.ndim(E_eV) else float(sig[0])


EA_TABLE = {"H-": 0.754, "D-": 0.754, "O-": 1.461, "OH-": 1.828, "C-": 1.262}


# ---------------------------------------------------------------------------------------------
# SMILES interface for calibrated anion estimates: detachment has
# no first-principles model here, so a new anion is handled by transferring the O- calibration
# (shape) and scaling the magnitude by electron affinity (sigma_max ~ 1/EA, the orbital-size
# argument).  Good to ~factor 2 for anions with the extra electron on a first-row atom; can be
# several x off for anomalously diffuse anions (H- is ~3x above this scaling).  The EA must come
# from experiment or a CORRELATED calculation (CCSD/good DFT) -- HF badly under-binds anions.
# ---------------------------------------------------------------------------------------------

# experimental electron affinities (eV), keyed by the RDKit Hill formula of the NEUTRAL
EA_EXPT = {
    "H": 0.754,
    "O": 1.461,
    "HO": 1.828,
    "C": 1.262,
    "F": 3.401,
    "Cl": 3.613,
    "Br": 3.364,
    "CN": 3.862,
    "O2": 0.448,
    "NO2": 2.273,
    "H2N": 0.771,
    "HS": 2.314,
    "CH": 1.238,
    "HO2": 1.078,
    "O3": 2.103,
    "CHO": 0.313,
    "NCO": 3.609,
}
_REF_EA, _REF_SMAX = 1.461, 6.21  # O- anchor (Peart-Forrest-Dolder 1979)


def detachment_from_smiles(smiles, T_eV, ea_eV=None):
    """Estimate detachment for a negatively charged SMILES target.

    The electron affinity is supplied or looked up, and the O- calibrated shape is scaled by binding energy. Returns sigma in A^2.
    """
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    q = Chem.GetFormalCharge(m)
    if q >= 0:
        raise ValueError(
            f"{smiles!r} has net charge {q} >= 0: not an anion. Electron detachment "
            "is defined for negative ions; use the BEB ionization pipeline instead."
        )
    if ea_eV is None:
        neutral = CalcMolFormula(m)
        neutral = neutral.rstrip("+-")  # drop charge sign
        neutral = "".join(c for c in neutral if c not in "+-")
        if neutral not in EA_EXPT:
            raise ValueError(
                f"no tabulated EA for neutral {neutral!r}; pass ea_eV=<experimental "
                f"or CCSD electron affinity in eV> (do not use an HF EA for anions)."
            )
        ea_eV = EA_EXPT[neutral]
    if ea_eV <= 0:
        raise ValueError(
            f"electron affinity {ea_eV} eV <= 0: species is not a stable anion."
        )
    s = _REF_EA / ea_eV  # orbital-size magnitude scaling
    E = np.atleast_1d(np.asarray(T_eV, float))
    hill = detachment_hill(E, ea_eV, sigma_max=_REF_SMAX * s, E_half=8.70, p=6.64)
    bethe = np.clip(s * (229.0 * np.log(E) - 499.0) / E, 0.0, None)
    sig = np.where(E > ea_eV, np.minimum(hill, bethe), 0.0)
    return sig if np.ndim(T_eV) else float(sig[0])


# ---------------------------------------------------------------------------------------------
# Structure-based detachment estimate for a general anion.  Computes the two structure-
# derived inputs ab initio -- the vertical detachment energy (threshold) and the HOMO spatial
# extent <r^2> (magnitude scale) -- then applies the O--calibrated detachment shape.  This is
# the honest analog of BEB: real computed inputs, one constant (C_r2) calibrated to data.  The
# THRESHOLD is a genuine correlated calculation; the MAGNITUDE is <r^2>-scaled and still
# ~factor-2 (a true first-principles magnitude needs R-matrix).  Runs pyscf + rdkit (WSL).
# ---------------------------------------------------------------------------------------------


def detachment_solve(
    smiles,
    T_eV,
    basis="aug-cc-pvtz",
    xc="wb97x-d",
    spin_anion=None,
    C_r2=0.586,
    verbose=True,
):
    """Estimate detachment using a delta-DFT threshold and anion HOMO size.

    ``C_r2`` controls the O- orbital-size calibration. Returns sigma in A^2.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from pyscf import gto, dft

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    q = Chem.GetFormalCharge(m)
    if q >= 0:
        raise ValueError(f"{smiles!r} has net charge {q} >= 0: not an anion.")
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=1) != 0:
        raise ValueError("could not generate 3D geometry")
    AllChem.MMFFOptimizeMolecule(m)
    conf = m.GetConformer()
    atoms = [
        (a.GetSymbol(), tuple(conf.GetAtomPosition(i)))
        for i, a in enumerate(m.GetAtoms())
    ]
    nelec = sum(a.GetAtomicNum() for a in m.GetAtoms()) - q  # q<0 -> extra electrons
    sa = (nelec % 2) if spin_anion is None else spin_anion  # anion 2S (assume low spin)

    mol_a = gto.M(atom=atoms, basis=basis, charge=q, spin=sa)
    mf_a = dft.UKS(mol_a)
    mf_a.xc = xc
    mf_a.kernel()
    mol_n = gto.M(
        atom=atoms, basis=basis, charge=q + 1, spin=abs(sa - 1)
    )  # remove 1 e-, vertical
    mf_n = dft.UKS(mol_n)
    mf_n.xc = xc
    mf_n.kernel()
    VDE = (mf_n.e_tot - mf_a.e_tot) * 27.211386
    if VDE <= 0:
        raise ValueError(
            f"computed VDE = {VDE:.2f} eV <= 0: not a bound anion at {xc}/{basis}"
        )

    # <r^2> of the anion HOMO (least-bound electron), origin-independent variance
    r1 = mol_a.intor("int1e_r", comp=3)
    r2 = mol_a.intor("int1e_r2")
    # highest-energy occupied MO across both spins:
    best = None
    for sp in (0, 1):
        occ = mf_a.mo_occ[sp]
        en = mf_a.mo_energy[sp]
        C = mf_a.mo_coeff[sp]
        idx = np.where(occ > 0)[0]
        if len(idx):
            h = idx[np.argmax(en[idx])]
            if best is None or en[h] > best[0]:
                best = (en[h], C[:, h])
    c = best[1]
    rx, ry, rz = (c @ r1[k] @ c for k in range(3))
    r2exp = float(c @ r2 @ c)
    var = r2exp - (rx**2 + ry**2 + rz**2)  # bohr^2
    sigma_max = C_r2 * var

    if verbose:
        print(
            f"  {smiles}: VDE={VDE:.2f} eV  <r^2>_HOMO={var:.2f} bohr^2  -> sigma_max={sigma_max:.2f} A^2"
        )
        print(f"    (calibrate C_r2: run '[O-]', set C_r2 = 6.21/<r^2>_O)")

    E = np.atleast_1d(np.asarray(T_eV, float))
    hill = detachment_hill(E, VDE, sigma_max=sigma_max, E_half=8.70, p=6.64)
    bethe = np.clip((sigma_max / 6.21) * (229.0 * np.log(E) - 499.0) / E, 0.0, None)
    sig = np.where(E > VDE, np.minimum(hill, bethe), 0.0)
    return sig if np.ndim(T_eV) else float(sig[0])


if __name__ == "__main__":
    print(
        "e + A- -> A + 2e   (A^2)   [H-: Walton 1971 | O-: Peart 1979 | OH-: O- analog]"
    )
    print(f"  {'E(eV)':>6} {'H-':>7} {'O-':>7} {'OH-':>7}")
    for e in (10, 20, 30, 50, 100, 200, 500, 990):
        print(
            f"  {e:6d} {detachment_H_minus(float(e)):7.1f} {detachment_O_minus(float(e)):7.2f} {detachment_OH_minus(float(e)):7.2f}"
        )
    print(
        "  peaks:  H- ~36 (28 eV) | O- ~6.5 (28 eV) | OH- ~5.0 (est) -- H- is anomalously diffuse"
    )
