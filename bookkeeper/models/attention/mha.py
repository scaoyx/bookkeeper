import math
from typing import TYPE_CHECKING

import torch
from torch import nn


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5

        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.0)

    if TYPE_CHECKING:

        def __call__(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor: ...

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Self-attention. ``key_padding_mask`` (bsz, len) is additive: 0 to keep, large negative to mask."""
        bsz, seq_len, embed_dim = x.size()

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        mask = key_padding_mask[:, None, :].repeat(1, seq_len, 1)[:, None, :, :]
        out = nn.functional.scaled_dot_product_attention(
            query=heads(self.q_proj(x)),
            key=heads(self.k_proj(x)),
            value=heads(self.v_proj(x)),
            attn_mask=mask,
            dropout_p=(self.dropout if self.training else 0.0),
            scale=self.scaling,
        )
        return self.out_proj(out.transpose(1, 2).reshape(bsz, seq_len, embed_dim))
