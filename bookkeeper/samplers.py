"""Stochastic sampling of elementary steps and pathways (paper Sec. 3.4)."""

import dataclasses

import torch

from .chem.mech import Arrow, ElectronBag, Structure
from .featurizers import InferenceFeaturizer, decode_arrows
from .models.bookkeeper import BookkeeperModel


def check_electron_integrity(structure: Structure, ebag: ElectronBag, arrows: list[Arrow]) -> bool:
    """Every touched atom has electrons, an even number of bonding electrons and at most a full valence shell."""
    atom_idx: set[int] = set()
    for arrow in arrows:
        atom_idx.update(arrow.src.atoms())
        atom_idx.update(arrow.dst.atoms())
    for idx in atom_idx:
        n_lone, n_bond = ebag.count_by_atom(idx)
        n_total = n_lone + n_bond
        if n_total == 0:
            return False
        if n_bond % 2 != 0:
            return False
        if n_total > structure.get_valence_shell_capacity(idx):
            return False
    return True


def has_trivial_loops(arrows: list[Arrow]) -> bool:
    """True if some arrow is later followed by its exact reverse."""
    arrow_set: set[Arrow] = set()
    for arrow in arrows:
        arrow_rev = Arrow(src=arrow.dst, dst=arrow.src)
        if arrow_rev in arrow_set:
            return True
        arrow_set.add(arrow)
    return False


@dataclasses.dataclass
class SampleResult:
    """Electron bag after the sampled arrows, with the summed raw logits of the moves."""

    electron_bag: ElectronBag
    arrows: list[Arrow] = dataclasses.field(default_factory=list)
    score: float = 0.0

    def update(self, other: "SampleResult") -> None:
        self.electron_bag = other.electron_bag
        self.arrows.extend(other.arrows)
        self.score += other.score

    @property
    def avg_score(self) -> float:
        if len(self.arrows) == 0:
            return self.score
        return self.score / len(self.arrows)


class Sampler:
    def __init__(self, model: BookkeeperModel, temperature: float = 1.0, device: str | torch.device | None = None):
        self.model = model.eval()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.featurizer = InferenceFeaturizer()
        self.temperature = temperature

    @torch.no_grad()
    def step(self, structures: list[Structure], electron_bags: list[ElectronBag]) -> list[SampleResult]:
        """Sample a single electron movement (or stop) for each state in the batch."""
        electron_bags = [item.copy() for item in electron_bags]

        atom_index_l: list[torch.Tensor] = []
        atomic_number_l: list[torch.Tensor] = []
        electron_src_l: list[torch.Tensor] = []
        for structure, electron_bag in zip(structures, electron_bags):
            data_dict = self.featurizer(structure, electron_bag)
            atom_index_l.append(data_dict["atom_index"])
            atomic_number_l.append(data_dict["atomic_number"])
            electron_src_l.append(data_dict["electron_src"])

        pad = torch.nn.utils.rnn.pad_sequence
        atom_index = pad(atom_index_l, batch_first=True, padding_value=-1).to(self.device)
        atomic_number = pad(atomic_number_l, batch_first=True, padding_value=0).to(self.device)
        electron_src = pad(electron_src_l, batch_first=True, padding_value=-1).to(self.device)

        electron_dst, score = self.model.sample(
            atomic_number=atomic_number, electron_src=electron_src, temperature=self.temperature
        )
        arrowss = decode_arrows(atom_index, electron_src, electron_dst)

        for electron_bag, arrows in zip(electron_bags, arrowss):
            for arrow in arrows:
                electron_bag.push(arrow)

        score_l: list[float] = score.cpu().tolist()
        return [
            SampleResult(electron_bag=eb, arrows=arrows, score=s)
            for eb, arrows, s in zip(electron_bags, arrowss, score_l)
        ]

    def sample_steps(
        self,
        structure: Structure,
        electron_bag: ElectronBag,
        num_samples: int = 64,
        max_len: int = 8,
    ) -> list[SampleResult]:
        """Sample elementary steps; each ends at the first valid state within ``max_len`` arrows.

        Duplicates are kept so outcomes can be ranked by frequency.
        """
        results: list[SampleResult] = []
        states = [SampleResult(electron_bag.copy()) for _ in range(num_samples)]

        for _ in range(max_len):
            if len(states) == 0:
                break
            out_list = self.step([structure] * len(states), [s.electron_bag for s in states])
            for state, out in zip(states, out_list):
                state.update(out)

            next_states: list[SampleResult] = []
            for state in states:
                if has_trivial_loops(state.arrows):
                    continue
                elif check_electron_integrity(structure, state.electron_bag, state.arrows):
                    results.append(state)
                else:
                    next_states.append(state)
            states = next_states

        results.sort(key=lambda r: r.avg_score, reverse=True)
        return results

    def sample_pathway(self, structure: Structure, electron_bag: ElectronBag, max_len: int = 100) -> SampleResult:
        """Sample one trajectory until the model predicts stop or ``max_len`` arrows."""
        pathway = SampleResult(electron_bag.copy())
        for _ in range(max_len):
            step_result = self.step([structure], [pathway.electron_bag])[0]
            pathway.update(step_result)
            if len(step_result.arrows) == 0:
                break
            # Sees only the current move, as for the reported results (see docs/evaluation.md).
            if has_trivial_loops(step_result.arrows):
                break
        return pathway

    def sample_pathways(
        self, structure: Structure, electron_bag: ElectronBag, num_pathways: int = 64, max_len: int = 100
    ) -> list[SampleResult]:
        pathways = [self.sample_pathway(structure, electron_bag, max_len=max_len) for _ in range(num_pathways)]
        pathways.sort(key=lambda p: p.avg_score, reverse=True)
        return pathways
