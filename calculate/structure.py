"""Shared molecular setup for the ionization models."""


def geometry_from_smiles(smiles, seed=1):
    """Return an RDKit molecule and a PySCF atom string."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES {smiles!r}")
    molecule = Chem.AddHs(molecule)

    if molecule.GetNumAtoms() == 1:
        symbol = molecule.GetAtomWithIdx(0).GetSymbol()
        return molecule, f"{symbol} 0 0 0"

    if AllChem.EmbedMolecule(molecule, randomSeed=seed) != 0:
        AllChem.EmbedMolecule(molecule, randomSeed=seed, useRandomCoords=True)
    optimizer = (
        AllChem.MMFFOptimizeMolecule
        if AllChem.MMFFHasAllMoleculeParams(molecule)
        else AllChem.UFFOptimizeMolecule
    )
    optimizer(molecule)

    conformer = molecule.GetConformer()
    atoms = []
    for atom in molecule.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        atoms.append(
            f"{atom.GetSymbol()} {position.x:.6f} {position.y:.6f} {position.z:.6f}"
        )
    return molecule, "\n".join(atoms)


def molecular_spin(molecule, spin=None):
    """Return 2S, using the SMILES radical count when no override is supplied."""
    if spin is not None:
        return int(spin)
    return sum(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms())
