"""Convert electron bags back to RDKit molecules and SMILES."""

import logging

from rdkit import Chem, rdBase

from .mech import ElectronBag, Structure

logger = logging.getLogger(__name__)

_BOND_TYPES = {2: Chem.rdchem.BondType.SINGLE, 4: Chem.rdchem.BondType.DOUBLE, 6: Chem.rdchem.BondType.TRIPLE}


def structure_and_electrons_to_mol(structure: Structure, electron_bag: ElectronBag) -> Chem.Mol | None:
    """Sanitized, atom-mapped molecule for the state, or None if it is not a valid molecule."""
    try:
        emol = Chem.RWMol()
        atom_map: dict[int, int] = {}
        for atom_idx in sorted(structure.atoms.keys()):
            atom = Chem.Atom(structure.atoms[atom_idx])
            atom.SetIntProp("molAtomMapNumber", atom_idx)
            atom_map[atom_idx] = emol.AddAtom(atom)

        bond_electron_count: dict[frozenset[int], int] = {}
        for electron in electron_bag.iter_electrons():
            if electron.a2 is not None:
                key = frozenset([electron.a1, electron.a2])
                bond_electron_count[key] = bond_electron_count.get(key, 0) + 1

        for bond_atoms, electron_count in bond_electron_count.items():
            a1, a2 = sorted(bond_atoms)
            if electron_count not in _BOND_TYPES:
                raise ValueError(f"Unexpected electron count {electron_count} for bond {a1}-{a2}")
            emol.AddBond(atom_map[a1], atom_map[a2], _BOND_TYPES[electron_count])

        mol = emol.GetMol()
        tbl = Chem.GetPeriodicTable()
        for atom_idx in structure.atoms.keys():
            n_lone, n_bond = electron_bag.count_by_atom(atom_idx)
            valence = tbl.GetNOuterElecs(structure.get_atomic_number(atom_idx))
            mol.GetAtomWithIdx(atom_map[atom_idx]).SetFormalCharge(int(valence - n_lone - n_bond / 2))

        with rdBase.BlockLogs():
            Chem.SanitizeMol(mol)
        return mol
    except Exception as e:
        logger.debug("Error converting structure to molecule: %s", e)
        return None


def format_mol_to_smiles(mol: Chem.Mol | None) -> str | None:
    """Canonical SMILES without atom maps (modifies ``mol``)."""
    if mol is None:
        return None
    try:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.CanonSmiles(Chem.MolToSmiles(mol, kekuleSmiles=False, allHsExplicit=False))
    except Exception as e:
        logger.debug("Error converting molecule to SMILES: %s", e)
        return None
