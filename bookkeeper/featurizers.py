"""Convert mechanistic states to model tensors and model outputs back to arrows."""

import copy
import random
from collections.abc import Sequence
from typing import Protocol

import torch

from .chem.mech import Arrow, Electron, ElectronBag, Structure


class Featurizer(Protocol):
    """Maps a training step to model input tensors."""

    def __call__(
        self,
        structure: Structure,
        electron_bag: ElectronBag,
        arrows: Sequence[Arrow],
        trajectories: Sequence[Sequence[Arrow]],
    ) -> dict[str, torch.Tensor]: ...


class PrefixArrowFeaturizer:
    """Training features with shuffled-prefix supervision: a random prefix of the step's arrows is applied
    to the input, and the remaining arrows are the targets."""

    def __init__(self, num_atoms: int, num_electrons: int, shuffle_arrows: bool, seed: int = 2026) -> None:
        self.num_atoms = num_atoms
        self.num_electrons = num_electrons
        self.shuffle_arrows = shuffle_arrows
        self.rng = random.Random(seed)

    def _merge_trajectories(self, trajs: Sequence[Sequence[Arrow]]) -> list[Arrow]:
        trajs = [list(copy.deepcopy(t)) for t in trajs]
        total = sum(len(t) for t in trajs)
        merged: list[Arrow] = []
        while len(merged) < total:
            available = [i for i, t in enumerate(trajs) if len(t) > 0]
            t_idx = self.rng.choice(available)
            merged.append(trajs[t_idx].pop(0))
        return merged

    def __call__(
        self,
        structure: Structure,
        electron_bag: ElectronBag,
        arrows: Sequence[Arrow],
        trajectories: Sequence[Sequence[Arrow]],
    ):
        core_atoms: set[int] = set()
        for arrow in arrows:
            core_atoms.update(arrow.src.atoms())
            core_atoms.update(arrow.dst.atoms())

        if self.num_atoms < structure.count_atoms():
            nbh = list(structure.get_neighborhood(core_atoms, self.num_atoms))
        else:
            nbh = list(structure.atoms.keys())
        self.rng.shuffle(nbh)

        index_map: dict[int, int] = {}
        atomic_number = torch.zeros(self.num_atoms, dtype=torch.long)
        for i, idx in enumerate(nbh):
            index_map[idx] = i
            atomic_number[i] = structure.get_atomic_number(idx)

        traj = self._merge_trajectories(trajectories)
        if self.shuffle_arrows:
            self.rng.shuffle(traj)

        prefix_arrows: list[Arrow] = []
        arrow_mapping: dict[Electron, list[Electron]] = {}
        if len(traj) > 0:
            prefix_length = self.rng.randint(0, len(traj) - 1)
            prefix_arrows = traj[:prefix_length]
            for arrow in traj[prefix_length:]:
                arrow_mapping.setdefault(arrow.src, []).append(arrow.dst)

        electron_bag = electron_bag.copy()
        for arrow in prefix_arrows:
            electron_bag.push(arrow)

        electron_count: dict[Electron, int] = {}
        electron_src = torch.full([self.num_electrons, 3], -1, dtype=torch.long)
        electron_dst = torch.full([self.num_electrons, 2], -1, dtype=torch.long)
        i = 0
        for electron in electron_bag.iter_electrons():
            if i >= self.num_electrons:
                break
            a1 = electron.a1
            a2 = electron.a2 if electron.a2 is not None else electron.a1
            if a1 not in index_map or a2 not in index_map:
                continue

            if self.rng.random() < 0.5:
                a1, a2 = a2, a1

            electron_src[i, 0] = index_map.get(a1, -1)
            electron_src[i, 1] = index_map.get(a2, -1)
            electron_src[i, 2] = electron_count.get(electron, 0)  # copy index among identical electrons
            electron_count[electron] = electron_count.get(electron, 0) + 1

            if len(arrow_mapping.get(electron, [])) > 0:
                dst_electron = arrow_mapping[electron].pop()
                b1 = dst_electron.a1
                b2 = dst_electron.a2 if dst_electron.a2 is not None else dst_electron.a1

                if self.rng.random() < 0.5:
                    b1, b2 = b2, b1

                electron_dst[i, 0] = index_map.get(b1, -1)
                electron_dst[i, 1] = index_map.get(b2, -1)
            else:
                electron_dst[i, 0] = index_map.get(a1, -1)
                electron_dst[i, 1] = index_map.get(a2, -1)

            i += 1

        features = {
            "atomic_number": atomic_number,
            "electron_src": electron_src,
            "electron_dst": electron_dst,
        }
        return features


class InferenceFeaturizer:
    """Sampling features: all atoms in structure order, no augmentation."""

    def __call__(self, structure: Structure, electron_bag: ElectronBag) -> dict[str, torch.Tensor]:
        index_map: dict[int, int] = {}
        atom_index = torch.full([structure.count_atoms()], -1, dtype=torch.long)
        atomic_number = torch.zeros(structure.count_atoms(), dtype=torch.long)
        for i, idx in enumerate(structure.atoms.keys()):
            index_map[idx] = i
            atom_index[i] = idx
            atomic_number[i] = structure.get_atomic_number(idx)

        electron_count: dict[Electron, int] = {}
        electron_src = torch.full([electron_bag.count(), 3], -1, dtype=torch.long)
        for i, electron in enumerate(electron_bag.iter_electrons()):
            a1 = electron.a1
            a2 = electron.a2 if electron.a2 is not None else electron.a1
            electron_src[i, 0] = index_map[a1]
            electron_src[i, 1] = index_map[a2]
            electron_src[i, 2] = electron_count.get(electron, 0)  # copy index among identical electrons
            electron_count[electron] = electron_count.get(electron, 0) + 1

        return {"atom_index": atom_index, "atomic_number": atomic_number, "electron_src": electron_src}


def _decode_arrows_single(
    atom_index: torch.Tensor,
    electron_src: torch.Tensor,
    electron_dst: torch.Tensor,
) -> list[Arrow]:
    arrows: list[Arrow] = []
    for i in range(electron_src.size(0)):
        src_i, src_j = electron_src[i, :2].tolist()
        dst_i, dst_j = electron_dst[i, :2].tolist()
        if src_i < 0 or src_j < 0:
            continue
        src_a = int(atom_index[src_i].item())
        src_b = int(atom_index[src_j].item())
        dst_a = int(atom_index[dst_i].item())
        dst_b = int(atom_index[dst_j].item())
        src_electron = Electron(a1=src_a, a2=src_b if src_a != src_b else None)
        dst_electron = Electron(a1=dst_a, a2=dst_b if dst_a != dst_b else None)
        if src_electron != dst_electron:
            arrows.append(Arrow(src=src_electron, dst=dst_electron))

    return arrows


def decode_arrows(
    atom_index: torch.Tensor,
    electron_src: torch.Tensor,
    electron_dst: torch.Tensor,
) -> list[list[Arrow]]:
    """Arrows for every electron whose sampled destination differs from its source, per batch element."""
    if atom_index.ndim != 2:
        raise ValueError("atom_index must be a 2-dimensional tensor")
    if electron_src.ndim != 3 or electron_dst.ndim != 3:
        raise ValueError("electron_src and electron_dst must be 3-dimensional tensors")

    electron_src = electron_src.cpu()
    electron_dst = electron_dst.cpu()

    batch_arrows: list[list[Arrow]] = []
    for b in range(electron_src.size(0)):
        arrows = _decode_arrows_single(atom_index[b], electron_src[b], electron_dst[b])
        batch_arrows.append(arrows)

    return batch_arrows
