"""Lightning data module."""

import pathlib

import pytorch_lightning as pl
import torch

from ..featurizers import PrefixArrowFeaturizer
from ..utils.lmdb_dataset import MechanisticDataset


class MechanisticDataModule(pl.LightningDataModule):
    """Training and validation loaders with shuffled-prefix featurization."""

    def __init__(
        self,
        train_db_path: str | pathlib.Path,
        val_db_path: str | pathlib.Path,
        num_atoms: int,
        num_electrons: int,
        batch_size: int,
        num_workers: int,
        featurizer_seed: int = 2026,
        shuffle_arrows: bool = True,
    ) -> None:
        super().__init__()
        self.train_db_path = pathlib.Path(train_db_path)
        self.val_db_path = pathlib.Path(val_db_path)
        self.num_atoms = num_atoms
        self.num_electrons = num_electrons
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.featurizer_seed = featurizer_seed
        self.shuffle_arrows = shuffle_arrows

    def setup(self, stage: str | None = None) -> None:
        self.featurizer = PrefixArrowFeaturizer(
            num_atoms=self.num_atoms,
            num_electrons=self.num_electrons,
            shuffle_arrows=self.shuffle_arrows,
            seed=self.featurizer_seed,
        )

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            MechanisticDataset(self.train_db_path, featurizer=self.featurizer),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=False,
            drop_last=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            MechanisticDataset(self.val_db_path, featurizer=self.featurizer),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )
