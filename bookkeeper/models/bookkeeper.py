"""BOOKKEEPER model (paper Sec. 3.2)."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from torch.nn import functional as F

from .attention import PositionalEncoding, TransformerLayer


class IndexEmbedding(nn.Module):
    """Sinusoidal embedding of integer indices; negative (padding) indices map to zeros."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.inv_freq = nn.Parameter(
            torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim)),
            requires_grad=False,
        )

    def forward(self, index: torch.Tensor):
        mask = index >= 0
        position = index.unsqueeze(-1).float()
        y = torch.cat(
            [torch.sin(position * self.inv_freq), torch.cos(position * self.inv_freq)],
            dim=-1,
        ) * mask.unsqueeze(-1)
        return y


class BookkeeperModel(nn.Module):
    """Transformer over atom and electron tokens that predicts one electron move at a time."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        nhead: int,
        dim_feedforward: int,
    ) -> None:
        super().__init__()
        self.atom_embedding = nn.Embedding(200, dim)
        self.pe = PositionalEncoding()

        self.index_embedding = IndexEmbedding(dim)
        self.elec_proj = nn.Linear(dim * 3, dim)

        self.layers = cast(
            Sequence[TransformerLayer],
            nn.ModuleList(
                [
                    TransformerLayer(
                        d_model=dim,
                        nhead=nhead,
                        dim_feedforward=dim_feedforward,
                    )
                    for _ in range(n_layers)
                ]
            ),
        )

        self.out_gate = nn.Linear(dim, 1)
        self.stop_logit = nn.Parameter(torch.zeros([1]), requires_grad=True)

        self.out_atom_i = nn.Linear(dim, dim)
        self.out_elec_i = nn.Linear(dim, dim)

        self.out_atom_j = nn.Linear(dim, dim)
        self.out_elec_j = nn.Linear(dim * 2, dim)

    def stage_1(self, atomic_number: torch.Tensor, electron_src: torch.Tensor):
        """Encode the state: hidden states, gate logits (B, N_elec + 1; last = stop) and first-destination logits."""
        h_atom = self.pe(self.atom_embedding(atomic_number))
        atom_mask = torch.where(atomic_number > 0, 0.0, -100.0)

        elec_i, elec_j, elec_n = electron_src.unbind(dim=-1)
        h_elec = torch.cat(
            [
                self.index_embedding(elec_i),
                self.index_embedding(elec_j),
                self.index_embedding(elec_n),
            ],
            dim=-1,
        )
        h_elec = self.elec_proj(h_elec)
        elec_padding_mask = torch.where(torch.logical_or(elec_i >= 0, elec_j >= 0), 0.0, -100.0)

        h = torch.cat([h_atom, h_elec], dim=-2)
        padding_mask = torch.cat([atom_mask, elec_padding_mask], dim=-1)

        for layer in self.layers:
            h = layer(h, padding_mask)

        h_atom = h[:, : atomic_number.size(1), :]
        h_elec = h[:, atomic_number.size(1) :, :]

        elec_pred_mask = torch.logical_and(elec_i >= 0, elec_j >= 0)
        gate_logits = torch.where(elec_pred_mask, self.out_gate(h_elec).squeeze(-1), -100.0)
        stop_logit = self.stop_logit[None, :].expand(gate_logits.size(0), 1)
        gate_logits = torch.cat([gate_logits, stop_logit], dim=-1)

        h_atom_i = self.out_atom_i(h_atom)
        h_elec_i = self.out_elec_i(h_elec)
        assign_logits_i = h_elec_i @ h_atom_i.transpose(-1, -2)

        return {
            "h_atom": h_atom,
            "h_elec": h_elec,
            "gate_logits": gate_logits,
            "assign_logits_i": assign_logits_i,
        }

    def stage_2(self, h_atom: torch.Tensor, h_elec: torch.Tensor, electron_dst_i: torch.Tensor):
        """Second-destination logits given the first destination atom."""
        h_atom_j = self.out_atom_j(h_atom)
        h_elec_j_atom_i = torch.gather(
            h_atom,
            dim=1,
            index=electron_dst_i[..., None].clamp_min(0).expand(-1, -1, h_atom.size(-1)),
        )
        h_elec_j = self.out_elec_j(torch.cat([h_elec, h_elec_j_atom_i], dim=-1))
        assign_logits_j = h_elec_j @ h_atom_j.transpose(-1, -2)
        return assign_logits_j

    if TYPE_CHECKING:

        def __call__(
            self,
            atomic_number: torch.Tensor,
            electron_src: torch.Tensor,
            electron_dst_i: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        atomic_number: torch.Tensor,
        electron_src: torch.Tensor,
        electron_dst_i: torch.Tensor,
    ):
        """Teacher-forced gate and destination logits."""
        out_1 = self.stage_1(atomic_number, electron_src)
        h_atom = out_1["h_atom"]
        h_elec = out_1["h_elec"]
        gate_logits = out_1["gate_logits"]
        assign_logits_i = out_1["assign_logits_i"]

        assign_logits_j = self.stage_2(h_atom, h_elec, electron_dst_i)

        assign_logits = torch.stack([assign_logits_i, assign_logits_j], dim=-1)
        return gate_logits, assign_logits

    def _sample_electron_assignments(
        self,
        atomic_number: torch.Tensor,
        assign_logits: torch.Tensor,
        inv_t: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one destination atom per electron; return it and its logit."""
        atom_bias = torch.where(atomic_number > 0, 0.0, float("-inf"))
        assign_logits = assign_logits + atom_bias.unsqueeze(-2)
        assign_probs = torch.softmax(assign_logits * inv_t, dim=-1)
        electron_dst = torch.multinomial(assign_probs.flatten(0, 1), num_samples=1)
        electron_dst = electron_dst.reshape(assign_probs.shape[:2])
        score = assign_logits.gather(-1, electron_dst.unsqueeze(-1)).squeeze(-1)
        return electron_dst, score

    def sample(
        self,
        atomic_number: torch.Tensor,
        electron_src: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one move (or stop): destinations (B, N_elec, 2), unchanged for unmoved electrons, and score (B,)."""
        inv_t = 1.0 / temperature

        out_1 = self.stage_1(atomic_number, electron_src)
        gate_probs = torch.softmax(out_1["gate_logits"] * inv_t, dim=-1)
        move_index = torch.multinomial(gate_probs, num_samples=1).squeeze(-1)
        move_mask = F.one_hot(move_index, num_classes=electron_src.size(1) + 1)[..., :-1].bool()
        score_gate = out_1["gate_logits"].gather(-1, move_index.unsqueeze(-1)).squeeze(-1)

        electron_dst_i, score_i = self._sample_electron_assignments(
            atomic_number, out_1["assign_logits_i"], inv_t=inv_t
        )
        score_i = torch.where(move_mask, score_i, torch.zeros_like(score_i)).sum(dim=-1)

        assign_logits_j = self.stage_2(out_1["h_atom"], out_1["h_elec"], electron_dst_i)
        electron_dst_j, score_j = self._sample_electron_assignments(atomic_number, assign_logits_j, inv_t=inv_t)
        score_j = torch.where(move_mask, score_j, torch.zeros_like(score_j)).sum(dim=-1)

        electron_dst_i = torch.where(move_mask, electron_dst_i, electron_src[..., 0])
        electron_dst_j = torch.where(move_mask, electron_dst_j, electron_src[..., 1])
        pred = torch.stack([electron_dst_i, electron_dst_j], dim=-1)
        score = torch.stack([score_gate, score_i, score_j], dim=-1).sum(dim=-1)
        return pred, score

    def get_loss(
        self,
        gate_logits: torch.Tensor,
        assign_logits: torch.Tensor,
        electron_src: torch.Tensor,
        electron_dst: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Multi-positive gate loss and destination loss averaged over moved electrons."""
        src_i, src_j = electron_src[..., :2].unbind(dim=-1)
        dst_i, dst_j = electron_dst.unbind(dim=-1)
        mask = torch.logical_and(src_i >= 0, src_j >= 0)

        moved = torch.logical_and(
            torch.logical_and(
                torch.logical_or(dst_i != src_i, dst_j != src_j),
                torch.logical_or(dst_i != src_j, dst_j != src_i),
            ),
            mask,
        )
        not_moved = torch.logical_not(moved.any(dim=-1, keepdim=True))
        moved_m = torch.cat([moved, not_moved], dim=-1)
        loss_gate = F.cross_entropy(gate_logits, moved_m.float(), reduction="mean")

        moved = moved.flatten()
        moved_count = moved.sum().float().clamp_min(1.0)
        dst_i = dst_i.flatten().clamp_min(0)
        dst_j = dst_j.flatten().clamp_min(0)

        logits_i = assign_logits[..., 0].flatten(0, -2)
        logits_j = assign_logits[..., 1].flatten(0, -2)

        loss_assign_i = F.cross_entropy(logits_i, dst_i, reduction="none")
        loss_assign_j = F.cross_entropy(logits_j, dst_j, reduction="none")
        loss_assign = ((loss_assign_i + loss_assign_j) * moved).sum() / moved_count

        return loss_gate, loss_assign
