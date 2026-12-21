import torch
import torch.nn as nn
import json
from typing import Dict, Any, List, Optional

# The tokenizer (and these helpers) used to live here; re-exported for existing imports.
from .tokenizer import COLLIDE2VTokenizer, denormalize_count, type_id_safe  # noqa: F401


class TinyTransformer(COLLIDE2VTokenizer):
    """
    A dynamic transformer classifier for physics event data.

    - Builds tokens from the flat feature vector using feature_map.json
    - Each object group contributes top-k tokens
    - If count=True, the last scalar in the slice is extracted as an event-level count feature
    - One event-level metadata token collects all count features
    - Each group has its own linear projection to d_model
    - All tokens get a type embedding
    - No positional embeddings
    - A standard TransformerEncoder processes the tokens
    - Index-encoded columns (feature map "categorical": {column: table size}) are embedded
      and added to the projection of the continuous columns
    - Optional padding mask (use_padding_mask=True): slot j of a group is real iff
      j < count, with the count de-normalized via ``count_norm``; padded tokens are excluded
      from attention and from the mean pooling. Default off, which keeps the old behaviour.

    Tokenization (tokenize / token_mask / token_coords) is inherited from COLLIDE2VTokenizer,
    so the tokenizer's parameters sit at the top level and state_dict keys are unchanged.
    """

    def __init__(
        self,
        feature_map: Dict[str, Any],
        d_model: int = 128,
        n_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2,
        use_padding_mask: bool = False,
        count_norm: Optional[Dict[str, Any]] = None,
    ):
        # tokenizer: group projections / embeddings, event token, type embedding (in this order)
        super().__init__(feature_map, d_model=d_model, use_padding_mask=use_padding_mask,
                         count_norm=count_norm)

        # ---- Transformer Encoder ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.input_norm = nn.LayerNorm(d_model)

        # ---- Classification head ----
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward_tokens(self, tokens: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encoder + pooling + head on already-built tokens (B, N, d_model).

        ``valid`` (B, N) bool, True = real token; None = no padding mask (plain mean pooling).
        """
        tokens = self.input_norm(tokens)
        if valid is None:
            enc = self.encoder(tokens)
            # Take the mean over all tokens for classification
            cls_token = enc.mean(dim=1)
        else:
            enc = self.encoder(tokens, src_key_padding_mask=~valid)
            w = valid.unsqueeze(-1).to(enc.dtype)
            cls_token = (enc * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        logits = self.cls_head(cls_token)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenize(x)
        valid = self.token_mask(x) if self.use_padding_mask else None
        return self.forward_tokens(tokens, valid)
