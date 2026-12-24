"""Deep Sets (Zaheer et al., arXiv:1703.06114) as a reference floor for the attention models.

    logits = rho( pool_i phi(token_i) )

phi and rho are small MLPs; ``pool`` is a masked mean, max or sum over the real tokens, or
several of them concatenated (``aggregation: [mean, max]``). No token ever sees another token
before the pooling, so the cost is O(N) and the model is the "no interactions" baseline: what
attention adds is measured against it.

Follows the backbone API of efficient_common.py. The shared tokenizer projects each object type
(particles, jets, leptons, ...) with its own linear layer, so phi can tell the types apart.

Padding mask: phi acts per token and the pooling counts real tokens only, so padded tokens
cannot change the logits. With ``sum`` the output scales with the number of real tokens.
"""
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn

from .efficient_common import activation, full_mask, masked_max, masked_mean, zero_pad

_POOLS = ("mean", "max", "sum")


def _mlp(in_dim: int, hidden: Sequence[int], act: str, dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    width = in_dim
    for h in hidden:
        layers += [nn.Linear(width, h), activation(act)]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = h
    return nn.Sequential(*layers)


class DeepSets(nn.Module):
    needs_coords = False

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,  # unused (any N)
        phi_hidden: Sequence[int] = (256, 256, 256),
        rho_hidden: Sequence[int] = (256, 128),
        aggregation: Union[str, Sequence[str]] = "mean",
        act: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        phi_hidden, rho_hidden = list(phi_hidden), list(rho_hidden)
        if not phi_hidden:
            raise ValueError("phi_hidden needs at least one layer")
        self.aggregation = [aggregation] if isinstance(aggregation, str) else list(aggregation)
        bad = [a for a in self.aggregation if a not in _POOLS]
        if bad or not self.aggregation:
            raise ValueError(f"aggregation must be one or more of {_POOLS}, got {aggregation!r}")
        self.phi = _mlp(in_dim, phi_hidden, act, dropout)
        self.rho = _mlp(phi_hidden[-1] * len(self.aggregation), rho_hidden, act, dropout)
        self.out = nn.Linear(rho_hidden[-1] if rho_hidden else phi_hidden[-1] * len(self.aggregation), num_classes)

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None,
                coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = full_mask(tokens)
        h = self.phi(tokens)
        pooled = []
        for how in self.aggregation:
            if how == "mean":
                pooled.append(masked_mean(h, mask))
            elif how == "max":
                pooled.append(masked_max(h, mask))
            else:
                pooled.append(zero_pad(h, mask).sum(1))
        return self.out(self.rho(torch.cat(pooled, dim=-1)))
