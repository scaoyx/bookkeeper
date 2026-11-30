from typing import TYPE_CHECKING

import torch
from torch import nn

from .mha import MultiheadAttention


class TransformerLayer(nn.Module):
    """Pre-LayerNorm transformer encoder layer (self-attention + ReLU feed-forward)."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)  # name kept for checkpoint compatibility
        self.dropout1 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    if TYPE_CHECKING:

        def __call__(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor: ...

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout1(self.self_attn(self.norm1(x), key_padding_mask))
        h = self.linear2(self.dropout(nn.functional.relu(self.linear1(self.norm3(x)))))
        return x + self.dropout3(h)
