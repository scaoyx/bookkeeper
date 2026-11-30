"""Load a released model and predict on SMILES (see docs/examples.md)."""

import dataclasses
import pathlib
from collections import Counter

import torch
from omegaconf import DictConfig, OmegaConf
from rdkit import Chem

from .chem.mech import Arrow, ElectronBag, Structure, get_atom_and_electron_bags
from .chem.to_mol import format_mol_to_smiles, structure_and_electrons_to_mol
from .models.bookkeeper import BookkeeperModel
from .samplers import Sampler, SampleResult
from .utils.download import download


def load_checkpoint(path: str | pathlib.Path, map_location: str | torch.device = "cpu") -> BookkeeperModel:
    """Load a weights-only release checkpoint."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = BookkeeperModel(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


class AllInOneLoader:
    """Loads the model of a config in ``data/trained_models/`` (path or URL), downloading the checkpoint if missing."""

    def __init__(self, config: str | pathlib.Path) -> None:
        config = str(config)
        if config.startswith(("http://", "https://")):
            local = pathlib.Path("data/trained_models/remote") / config.rsplit("/", 1)[-1]
            if not local.exists():
                download(config, local, desc="Model config")
            config = str(local)
        cfg = OmegaConf.load(config)
        assert isinstance(cfg, DictConfig)
        self.cfg = cfg
        self._model: BookkeeperModel | None = None

    @property
    def checkpoint_path(self) -> pathlib.Path:
        path = pathlib.Path(self.cfg.checkpoint_path)
        if not path.exists():
            remote = self.cfg.get("remote", {})
            url = remote.get("checkpoint_url")
            if not url:
                raise FileNotFoundError(f"{path} not found and no remote.checkpoint_url is configured.")
            download(url, path, desc=f"Downloading {path.name}", sha256=remote.get("sha256"))
        return path

    def model(self) -> BookkeeperModel:
        if self._model is None:
            self._model = load_checkpoint(self.checkpoint_path)
        return self._model


def load_model(config: str | None = None, checkpoint: str | None = None) -> BookkeeperModel:
    """Load from a checkpoint file if given, otherwise from a model config."""
    if checkpoint is not None:
        return load_checkpoint(checkpoint)
    if config is None:
        raise ValueError("Pass either a model config (YAML) or a checkpoint path.")
    return AllInOneLoader(config).model()


def prepare_input(smiles: str) -> tuple[Structure, ElectronBag]:
    """Structure and electron bag of a SMILES, adding explicit hydrogens and atom maps where missing."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")
    mapped = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    if any(a.GetTotalNumHs() > 0 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol)
    if not all(mapped):
        for i, atom in enumerate(mol.GetAtoms()):
            atom.SetAtomMapNum(i + 1)
    else:
        next_idx = max(mapped) + 1
        for atom in mol.GetAtoms():
            if atom.GetAtomMapNum() == 0:
                atom.SetAtomMapNum(next_idx)
                next_idx += 1
    Chem.Kekulize(mol, clearAromaticFlags=False)
    return get_atom_and_electron_bags(mol)


def to_smiles(structure: Structure, electron_bag: ElectronBag, keep_atom_map: bool = False) -> str | None:
    """SMILES of a state, or None if it is not a valid molecule."""
    mol = structure_and_electrons_to_mol(structure, electron_bag)
    if mol is None:
        return None
    if keep_atom_map:
        return Chem.MolToSmiles(mol)
    return format_mol_to_smiles(mol)


@dataclasses.dataclass
class Candidate:
    """A unique predicted outcome and how many samples gave it."""

    smiles: str
    mapped_smiles: str
    count: int
    score: float
    arrows: list[Arrow]


def candidates_to_json(candidates: list[Candidate]) -> list[dict]:
    return [
        {
            "rank": i + 1,
            "count": c.count,
            "score": c.score,
            "smiles": c.smiles,
            "mapped_smiles": c.mapped_smiles,
            "arrows": [f"{a.src}->{a.dst}" for a in c.arrows],
        }
        for i, c in enumerate(candidates)
    ]


def _group_by_product(structure: Structure, results: list[SampleResult]) -> list[Candidate]:
    """Group valid samples by resulting molecule, most frequent first."""
    counts: Counter[str] = Counter()
    first: dict[str, SampleResult] = {}
    for r in results:
        smi = to_smiles(structure, r.electron_bag)
        if smi is None:
            continue
        counts[smi] += 1
        first.setdefault(smi, r)
    cands = [
        Candidate(
            smiles=smi,
            mapped_smiles=to_smiles(structure, first[smi].electron_bag, keep_atom_map=True) or "",
            count=n,
            score=first[smi].avg_score,
            arrows=first[smi].arrows,
        )
        for smi, n in counts.items()
    ]
    cands.sort(key=lambda c: (-c.count, -c.score))
    return cands


class StepPredictor:
    """Ranked candidates for the next elementary step."""

    def __init__(self, model: BookkeeperModel, num_samples: int = 64, temperature: float = 1.0, max_arrows: int = 8):
        self.sampler = Sampler(model, temperature=temperature)
        self.num_samples = num_samples
        self.max_arrows = max_arrows

    def one(self, smiles: str) -> list[Candidate]:
        structure, ebag = prepare_input(smiles)
        results = self.sampler.sample_steps(structure, ebag, num_samples=self.num_samples, max_len=self.max_arrows)
        return _group_by_product(structure, results)


class PathwayPredictor:
    """Ranked final states of sampled complete pathways."""

    def __init__(
        self, model: BookkeeperModel, num_pathways: int = 64, temperature: float = 0.7, max_arrows: int = 100
    ):
        self.sampler = Sampler(model, temperature=temperature)
        self.num_pathways = num_pathways
        self.max_arrows = max_arrows

    def one(self, smiles: str) -> list[Candidate]:
        structure, ebag = prepare_input(smiles)
        results = self.sampler.sample_pathways(
            structure, ebag, num_pathways=self.num_pathways, max_len=self.max_arrows
        )
        return _group_by_product(structure, results)
