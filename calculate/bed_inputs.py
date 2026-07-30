"""Build the occupied-orbital inputs used by BEB and BED."""

import numpy as np

from .bed import smooth_dipole_cumulative
from .constants import HARTREE, W_COVER, N_COVER
from .structure import geometry_from_smiles, molecular_spin


def _build_molecule(atom, basis, ecp, charge, spin):
    from pyscf import gto

    return gto.M(
        atom=atom,
        basis=basis,
        ecp=ecp,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=0,
    )


def _run_scf(molecule):
    from pyscf import scf

    solver = scf.RHF if molecule.spin == 0 else scf.UHF
    mean_field = solver(molecule).run()
    if not mean_field.converged:
        raise RuntimeError("SCF did not converge")
    return mean_field


def _occupied_orbitals(molecule, mean_field):
    kinetic_ao = molecule.intor("int1e_kin")
    if molecule.spin == 0:
        count = molecule.nelectron // 2
        coefficients = mean_field.mo_coeff[:, :count]
        bindings = -mean_field.mo_energy[:count] * HARTREE
        kinetics = (
            np.einsum("pi,pq,qi->i", coefficients, kinetic_ao, coefficients) * HARTREE
        )
        return [
            dict(
                spin=None,
                idx=index,
                B=float(bindings[index]),
                U=float(kinetics[index]),
                N=2,
            )
            for index in range(count)
        ]

    orbitals = []
    for spin_block in (0, 1):
        energies = mean_field.mo_energy[spin_block]
        coefficients = mean_field.mo_coeff[spin_block]
        occupations = mean_field.mo_occ[spin_block]
        for index in np.where(occupations > 0)[0]:
            coefficient = coefficients[:, index]
            orbitals.append(
                dict(
                    spin=spin_block,
                    idx=int(index),
                    B=float(-energies[index] * HARTREE),
                    U=float(coefficient @ kinetic_ao @ coefficient) * HARTREE,
                    N=1,
                )
            )
    return orbitals


def _refine_bindings(
    molecule,
    mean_field,
    orbitals,
    method,
    n_ip,
    ip_max_eV,
    charge,
    spin,
):
    if method == "koopmans":
        return

    if method == "delta_scf":
        cation = molecule.copy()
        cation.charge = charge + 1
        cation.spin = abs(spin - 1)
        cation.build()
        cation_mf = _run_scf(cation)
        homo = min(range(len(orbitals)), key=lambda index: orbitals[index]["B"])
        orbitals[homo]["B"] = (cation_mf.e_tot - mean_field.e_tot) * HARTREE
        return

    if method != "eom":
        raise ValueError(f"unknown ip_method {method!r}")
    if molecule.spin != 0:
        raise NotImplementedError(
            "ip_method='eom' is closed-shell only; use 'delta_scf' for open-shell"
        )

    from pyscf import cc

    bindings = np.array([orbital["B"] for orbital in orbitals])
    roots = n_ip if n_ip else int(np.sum(bindings < ip_max_eV))
    roots = max(1, min(roots, len(orbitals)))
    eom = cc.CCSD(mean_field).run().EOMIP()
    ionization_energies, vectors = eom.kernel(nroots=roots, koopmans=True)
    ionization_energies = np.atleast_1d(ionization_energies)
    vectors = [vectors] if roots == 1 else list(vectors)

    assigned = set()
    for energy, vector in zip(ionization_energies, vectors):
        single_amplitudes, _ = eom.vector_to_amplitudes(vector)
        orbital_index = int(np.argmax(np.abs(np.ravel(single_amplitudes))))
        if orbital_index not in assigned:
            orbitals[orbital_index]["B"] = float(energy * HARTREE)
            assigned.add(orbital_index)


def _run_response(mean_field, nstates):
    open_shell = mean_field.mol.spin != 0

    def solve(method):
        response = mean_field.TDA() if method == "TDA" else mean_field.TDHF()
        response.nstates = min(nstates, 80) if open_shell else nstates
        response.max_cycle = 100
        response.kernel()
        oscillator_strength = response.oscillator_strength(gauge="length")
        return response, oscillator_strength, method

    return solve("TDA" if open_shell else "TDHF")


def _state_share(state, orbital):
    amplitudes = state[0]
    if orbital["spin"] is None:
        total = float(np.sum(amplitudes**2))
        part = float(np.sum(amplitudes[orbital["idx"]] ** 2))
    else:
        alpha, beta = amplitudes
        total = float(np.sum(alpha**2) + np.sum(beta**2))
        block = alpha if orbital["spin"] == 0 else beta
        part = float(np.sum(block[orbital["idx"]] ** 2))
    return part / total if total > 0 else 0.0


def _assemble_orbitals(occupied, response, oscillator_strength):
    excitation_eV = response.e * HARTREE
    output = []
    for orbital in occupied:
        binding = orbital["B"]
        states = []
        for index, state in enumerate(response.xy):
            strength = float(oscillator_strength[index] * _state_share(state, orbital))
            if excitation_eV[index] > binding:
                states.append(((excitation_eV[index] - binding) / binding, strength))

        captured_strength = sum(strength for _, strength in states)
        w_max = max((energy for energy, _ in states), default=0.0)
        reconstruction = smooth_dipole_cumulative(states)
        dipole, bed_strength = (
            reconstruction if reconstruction is not None else (None, captured_strength)
        )
        output.append(
            dict(
                i=len(output),
                B=float(binding),
                U=float(orbital["U"]),
                N=orbital["N"],
                states=states,
                Ni=captured_strength,
                Ni_bed=bed_strength,
                dipole_cum=dipole,
                w_max=w_max,
                covered=len(states) >= N_COVER and w_max >= W_COVER,
                spin=orbital["spin"],
            )
        )
    return output, excitation_eV


def all_orbital_inputs(
    smiles,
    basis="aug-cc-pVTZ",
    ecp=None,
    nstates=200,
    seed=1,
    ip_method="koopmans",
    n_ip=None,
    ip_max_eV=60.0,
    charge=0,
    spin=None,
):
    """Return orbital records and diagnostics for the BEB/BED path."""
    rdkit_molecule, atom = geometry_from_smiles(smiles, seed)
    spin = molecular_spin(rdkit_molecule, spin)
    heavy = any(atom.GetAtomicNum() > 36 for atom in rdkit_molecule.GetAtoms())
    if ecp is None and heavy and "def2" in basis.lower():
        ecp = basis

    molecule = _build_molecule(atom, basis, ecp, charge, spin)

    mean_field = _run_scf(molecule)
    occupied = _occupied_orbitals(molecule, mean_field)
    _refine_bindings(
        molecule,
        mean_field,
        occupied,
        ip_method,
        n_ip,
        ip_max_eV,
        charge,
        spin,
    )
    response, oscillator_strength, response_method = _run_response(mean_field, nstates)
    orbitals, excitation_eV = _assemble_orbitals(
        occupied, response, oscillator_strength
    )

    return orbitals, dict(
        nocc=len(orbitals),
        e_tot=mean_field.e_tot,
        n_td=nstates,
        basis=basis,
        ecp=ecp,
        ip_method=ip_method,
        spin=spin,
        charge=charge,
        open_shell=spin != 0,
        td_method=response_method,
        td_max_eV=float(excitation_eV.max()),
    )
