"""LMDB storage of parsed elementary steps."""

import dataclasses
import pathlib
import pickle
from typing import cast

import lmdb
import torch

from ..chem.mech import Arrow, ElectronBag, Structure, parse_mechanistic_step
from ..featurizers import Featurizer

MAP_SIZE = 1024**4


@dataclasses.dataclass(slots=True)
class MechanisticData:
    """One elementary step ``S_t -> S_{t+1}`` with its ground-truth arrows."""

    reaction_id: str
    step_index: int
    structure: Structure
    electron_bag: ElectronBag
    arrows: list[Arrow]
    trajectories: list[list[Arrow]]


def parse_mechanistic_data(reaction_id: str, step_index: int, mech_str: str) -> MechanisticData | None:
    """Parse ``state_t>>state_t+1``; None (with a message) if no arrows can be derived."""
    try:
        state_0, state_1 = mech_str.split(">>")
        structure, eb_0, arrows, trajectories = parse_mechanistic_step(state_0, state_1)
        return MechanisticData(
            reaction_id=reaction_id,
            step_index=step_index,
            structure=structure,
            electron_bag=eb_0,
            arrows=arrows,
            trajectories=trajectories,
        )
    except ValueError as e:
        print(f"Error parsing mechanistic data for reaction {reaction_id} step {step_index}: {e}")
        return None


class MechanisticDataset(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
    """LMDB of pickled ``MechanisticData``; key order comes from the sibling ``.keys`` file."""

    def __init__(self, lmdb_path: pathlib.Path | str, featurizer: Featurizer | None = None) -> None:
        super().__init__()
        self.lmdb_path = pathlib.Path(lmdb_path)
        self.featurizer = featurizer

    @property
    def db(self) -> lmdb.Environment:
        if not hasattr(self, "_db"):
            self._db = lmdb.open(str(self.lmdb_path), map_size=MAP_SIZE, subdir=False, readonly=True, lock=False)
        return self._db

    @property
    def keys(self) -> tuple[str, ...]:
        if not hasattr(self, "_keys"):
            with self.lmdb_path.with_suffix(".keys").open("r") as f:
                self._keys = tuple(line.strip() for line in f)
        return self._keys

    def __len__(self) -> int:
        return len(self.keys)

    def get_raw_data(self, index: int | str) -> MechanisticData:
        key = self.keys[index] if isinstance(index, int) else index
        with self.db.begin(write=False) as txn:
            byte_data = cast(bytes, txn.get(key.encode()))
        return pickle.loads(byte_data)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.featurizer is None:
            raise ValueError("A featurizer is required to index the dataset; use get_raw_data instead.")
        data = self.get_raw_data(index)
        return self.featurizer(data.structure, data.electron_bag, data.arrows, data.trajectories)
