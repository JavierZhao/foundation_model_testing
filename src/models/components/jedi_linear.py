"""PyTorch port of JEDI-Linear (PHAT-JeT/models/JEDI_Linear.py).

variant="classifier" (build_jedi_linear_classifier; the small/medium/large presets):
    Dense(embedding_dim, relu) -> BatchNorm                    [TF input embedding]
    num_blocks x JEDILinearBlock:
        x = x + GlobalInteraction(x)   GI(x)_i = BN(Dense1(mean_j x_j) + Dense2(x_i))
        x = x + ChannelMixing(x)       CM(x)   = BN(Dense(Dense(x, relu)))
    mean (or max) over particles -> [Dense(h, relu) (+Dropout)] x head -> Dense(num_classes)
variant="matched" (build_jedi_linear_matched):
    Dense(latent, relu) -> GI(latent) -> relu -> mean -> 4-layer relu MLP -> Dense(num_classes)

Presets (TF): small  = emb 16, 1 block, channel_hidden 16, head [16], dropout 0
              medium = emb 16, 2 blocks, channel_hidden 64, head [64, 32], dropout 0.1 (script default)
              large  = emb 32, 3 blocks, channel_hidden 128, head [128, 64, 32], dropout 0.1
token_hidden (GI width) defaults to embedding_dim (needed for the residual), channel_hidden to 4x.

Complexity is O(N): the only cross-token operation is the global mean. No fixed N, no sort key.

Padding mask: the global mean in GI and the final pooling count real tokens only; BatchNorm is
``MaskedBatchNorm`` (Keras eps 1e-3 / momentum 0.99), whose training-mode statistics are taken
over real tokens only (Keras BN would include padded particles in its batch statistics; that is
the one intentional deviation, needed so padding cannot leak in training). Eval mode is exact.
"""
from typing import List, Optional

import torch
import torch.nn as nn

from .efficient_common import MaskedBatchNorm, full_mask, masked_mean, pool, zero_pad


class GlobalInteractionLayer(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.dense1 = nn.Linear(in_dim, latent_dim)  # on the global (mean) context
        self.dense2 = nn.Linear(in_dim, latent_dim)  # per particle
        self.norm = MaskedBatchNorm(latent_dim)

    def forward(self, x, mask):
        g = self.dense1(masked_mean(x, mask)).unsqueeze(1)
        return self.norm(g + self.dense2(x), mask)


class ChannelMixingLayer(nn.Module):
    def __init__(self, feature_dim: int, hidden: int):
        super().__init__()
        self.dense1 = nn.Linear(feature_dim, hidden)
        self.dense2 = nn.Linear(hidden, feature_dim)
        self.norm = MaskedBatchNorm(feature_dim)

    def forward(self, x, mask):
        return self.norm(self.dense2(torch.relu(self.dense1(x))), mask)


class JEDILinearBlock(nn.Module):
    def __init__(self, feature_dim: int, token_hidden: Optional[int] = None, channel_hidden: Optional[int] = None):
        super().__init__()
        self.global_interaction = GlobalInteractionLayer(feature_dim, token_hidden or feature_dim)
        self.channel_mixing = ChannelMixingLayer(feature_dim, channel_hidden or feature_dim * 4)

    def forward(self, x, mask):
        x = x + self.global_interaction(x, mask)
        return x + self.channel_mixing(x, mask)


class JEDILinear(nn.Module):
    needs_coords = False

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,  # unused (any N)
        variant: str = "classifier",
        embedding_dim: int = 16,
        num_blocks: int = 2,
        token_hidden: Optional[int] = None,
        channel_hidden: Optional[int] = 64,
        aggregation: str = "mean",
        dropout: float = 0.1,
        head_hidden_dims: Optional[List[int]] = None,
        latent_dim: int = 64,
    ):
        super().__init__()
        self.variant = variant
        if variant == "classifier":
            if token_hidden not in (None, embedding_dim):
                raise ValueError("token_hidden must equal embedding_dim (residual connection)")
            head_hidden_dims = [64, 32] if head_hidden_dims is None else list(head_hidden_dims)
            self.aggregation = aggregation
            self.input = nn.Sequential(nn.Linear(in_dim, embedding_dim), nn.ReLU())
            self.input_norm = MaskedBatchNorm(embedding_dim)
            self.blocks = nn.ModuleList(
                JEDILinearBlock(embedding_dim, token_hidden, channel_hidden) for _ in range(num_blocks)
            )
            width = embedding_dim
            head = []
            for h in head_hidden_dims:
                head += [nn.Linear(width, h), nn.ReLU()]
                if dropout > 0:
                    head.append(nn.Dropout(dropout))
                width = h
        elif variant == "matched":
            if head_hidden_dims is None:
                head_hidden_dims = [latent_dim, latent_dim, latent_dim // 2, latent_dim // 4]
            self.aggregation = "mean"
            self.input = nn.Sequential(nn.Linear(in_dim, latent_dim), nn.ReLU())
            self.global_interaction = GlobalInteractionLayer(latent_dim, latent_dim)
            width = latent_dim
            head = []
            for h in head_hidden_dims:
                head += [nn.Linear(width, h), nn.ReLU()]
                width = h
        else:
            raise ValueError("variant must be 'classifier' or 'matched'")
        head.append(nn.Linear(width, num_classes))
        self.head = nn.Sequential(*head)

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None,
                coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = full_mask(tokens)
        x = self.input(tokens)
        if self.variant == "classifier":
            x = zero_pad(self.input_norm(x, mask), mask)
            for blk in self.blocks:
                x = zero_pad(blk(x, mask), mask)
        else:
            x = zero_pad(x, mask)
            x = zero_pad(torch.relu(self.global_interaction(x, mask)), mask)
        return self.head(pool(x, mask, self.aggregation))
