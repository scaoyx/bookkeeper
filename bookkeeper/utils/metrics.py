"""SMILES matching for the benchmarks (criterion described in docs/evaluation.md)."""

from rdkit import Chem, rdBase

rdBase.DisableLog("rdApp.*")


def canonicalize_smiles(smiles: str) -> str:
    """Canonical SMILES (handles different kekulization patterns); empty string on failure."""
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return ""
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            try:
                mol.UpdatePropertyCache(strict=False)
            except Exception:
                pass
        return Chem.MolToSmiles(mol, kekuleSmiles=False)
    except Exception:
        return ""


def strip_hydrogens(smiles: str) -> str:
    """Canonical SMILES with all hydrogens removed and all formal charges zeroed."""
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return ""
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            try:
                mol.UpdatePropertyCache(strict=False)
            except Exception:
                pass
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            atom.SetNumExplicitHs(0)
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
        if rw.GetNumAtoms() == 0:
            return ""
        for idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1], reverse=True):
            rw.RemoveAtom(idx)
        if rw.GetNumAtoms() == 0:
            return ""
        try:
            Chem.SanitizeMol(rw)
        except Exception:
            try:
                rw.UpdatePropertyCache(strict=False)
            except Exception:
                pass
        return Chem.MolToSmiles(rw, kekuleSmiles=False)
    except Exception:
        return ""


class SmilesMatcher:
    """Tests candidate SMILES against one ground truth."""

    def __init__(self, ground_truth: str, exact: bool = False) -> None:
        self.exact = exact
        self.canonical = canonicalize_smiles(ground_truth)
        self.stripped = "" if exact else strip_hydrogens(ground_truth)

    def __call__(self, smiles: str | None) -> bool:
        if not smiles or not self.canonical:
            return False
        if canonicalize_smiles(smiles) == self.canonical:
            return True
        return bool(self.stripped) and strip_hydrogens(smiles) == self.stripped


def canon_smiles_equal(smi1: str, smi2: str) -> bool:
    """RDKit ``CanonSmiles`` equality (sanitizing); False if either fails to parse."""
    try:
        return Chem.CanonSmiles(smi1) == Chem.CanonSmiles(smi2)
    except Exception:
        return False


def topk_hits(ranked_matches: list[bool], max_k: int) -> list[bool]:
    """``out[k-1]`` is True if any of the first k ranked candidates matches."""
    out: list[bool] = []
    hit = False
    for k in range(max_k):
        hit = hit or (k < len(ranked_matches) and ranked_matches[k])
        out.append(hit)
    return out
