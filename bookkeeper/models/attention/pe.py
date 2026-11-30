import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Adds sinusoidal encodings of the sequence position to ``x`` (batch, len, dim)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seqlen, d_model = x.size()
        position = torch.arange(seqlen, device=x.device)[None, :, None].expand(batch_size, seqlen, 1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / d_model)
        )
        return x + torch.cat([torch.sin(position * div_term), torch.cos(position * div_term)], dim=-1)
