import torch
import torch.nn as nn
import json
from typing import Dict, Any, List, Optional


def denormalize_count(x: torch.Tensor, norm_type: str, params: Dict[str, float]) -> torch.Tensor:
    """Invert the count normalization written by preprocessing and round to whole objects.

    Mirrors src/preprocessing/normalization.py: minmax uses (x - min) / (max - min + 1e-6);
    robust and standard leave exact zeros untouched, so a zero maps back to zero.
    """
    if norm_type in (None, "none"):
        raw = x
    elif norm_type == "minmax":
        raw = x * (params["max"] - params["min"] + 1e-6) + params["min"]
    elif norm_type == "robust":
        raw = torch.where(x != 0, x * params["iqr"] + params["median"], torch.zeros_like(x))
    elif norm_type == "standard":
        raw = torch.where(x != 0, x * params["std"] + params["mean"], torch.zeros_like(x))
    else:
        raise ValueError(f"Cannot invert count normalization '{norm_type}'")
    return torch.round(raw).clamp_min(0)


def type_id_safe(name: str) -> str:
    """Group name usable as an attribute suffix."""
    return "".join(ch if ch.isalnum() else "_" for ch in name)


class TinyTransformer(nn.Module):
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
        super().__init__()
        self.feature_map = feature_map
        self.d_model = d_model

        # ---- Build tokenization config ----
        self.group_names = list(feature_map.keys())

        # For each group: compute token_dim and number of tokens
        self.group_configs = []
        event_count_features = []

        for gname in self.group_names:
            cfg = feature_map[gname]
            start = cfg["start"]
            end = cfg["end"]
            topk = cfg["topk"]
            use_count = cfg.get("count", False)
            columns = cfg["columns"]
            token_dim = len(columns)
            categorical = cfg.get("categorical", {}) or {}
            cat_pos = [i for i, c in enumerate(columns) if c in categorical]
            cont_pos = [i for i, c in enumerate(columns) if c not in categorical]

            if topk is None:
                # single object
                num_tokens = 1
            else:
                num_tokens = topk

            group_entry = {
                "name": gname,
                "start": start,
                "end": end,
                "token_dim": token_dim,
                "num_tokens": num_tokens,
                "use_count": use_count,
                "cat_pos": cat_pos,
                "cat_sizes": [int(categorical[columns[i]]) for i in cat_pos],
                "cont_pos": cont_pos,
            }
            self.group_configs.append(group_entry)

            if use_count:
                # we will extract the last scalar in this slice later
                event_count_features.append(gname)

        # Save count feature names internally
        self.count_feature_groups = event_count_features

        # ---- Projection layers ----
        # For each group, build a Linear(token_dim → d_model)
        self.group_projections = nn.ModuleDict()
        self.group_embeddings = nn.ModuleDict()
        for cfg in self.group_configs:
            n_cont = len(cfg["cont_pos"])
            self.group_projections[cfg["name"]] = nn.Linear(n_cont, d_model)
            for j, size in zip(cfg["cat_pos"], cfg["cat_sizes"]):
                # index 0 = padding (zero vector, not trained)
                self.group_embeddings[f"{cfg['name']}__{j}"] = nn.Embedding(size, d_model, padding_idx=0)
            if cfg["cat_pos"]:
                self.register_buffer(f"_cont_idx_{type_id_safe(cfg['name'])}",
                                     torch.tensor(cfg["cont_pos"], dtype=torch.long), persistent=False)

        # ---- Padding mask ----
        self.use_padding_mask = use_padding_mask
        self.count_norm = count_norm or {}
        if use_padding_mask:
            missing = [g for g in self.count_feature_groups if g not in self.count_norm]
            if missing:
                raise ValueError(f"use_padding_mask needs count_norm for groups {missing}")

        # ---- Event token projection ----
        # Number of count scalars = number of groups with count=True
        self.event_token_dim = len(self.count_feature_groups)
        if self.event_token_dim > 0:
            self.event_token_proj = nn.Linear(self.event_token_dim, d_model)
        else:
            # if no count features, still create learnable event token
            self.event_token_proj = nn.Linear(1, d_model)

        # ---- Type embeddings ----
        # One type embedding for each group + event token
        self.num_types = len(self.group_configs) + 1  # last type = event token
        self.type_embedding = nn.Embedding(self.num_types, d_model)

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

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convert (B, feature_dim) into (B, total_tokens, d_model)
        """

        B = x.shape[0]
        all_tokens = []
        all_type_ids = []

        # Collect count scalars for event token
        count_values = []

        # ---- Process groups ----
        for type_id, cfg in enumerate(self.group_configs):
            start, end = cfg["start"], cfg["end"]
            num_tokens = cfg["num_tokens"]
            token_dim = cfg["token_dim"]
            use_count = cfg["use_count"]

            slice_raw = x[:, start:end]  # (B, slice_dim)

            if use_count:
                # last scalar = count
                topk_part = slice_raw[:, :-1]
                count_val = slice_raw[:, -1].unsqueeze(-1)
                count_values.append(count_val)
            else:
                topk_part = slice_raw

            # reshape top-k features to tokens
            # raw top-k part must be exactly num_tokens * token_dim
            topk_tokens = topk_part.reshape(B, num_tokens, token_dim)

            # project to d_model (continuous columns) + embeddings of index-encoded columns
            if cfg["cat_pos"]:
                cont_idx = getattr(self, f"_cont_idx_{type_id_safe(cfg['name'])}")
                proj = self.group_projections[cfg["name"]](topk_tokens.index_select(-1, cont_idx))
                for j in cfg["cat_pos"]:
                    idx = topk_tokens[..., j].round().long()
                    proj = proj + self.group_embeddings[f"{cfg['name']}__{j}"](idx)
            else:
                proj = self.group_projections[cfg["name"]](topk_tokens)

            # add type embedding
            type_emb = self.type_embedding(
                torch.full((B, num_tokens), type_id, device=x.device, dtype=torch.long)
            )
            #proj = proj + 0.1 * type_emb

            all_tokens.append(proj)

            # type ids stored only for debugging (optional)
            all_type_ids.append(type_id)

        # ---- Build event token ----
        if len(count_values) > 0:
            event_vec = torch.cat(count_values, dim=-1)  # (B, num_counts)
        else:
            # fallback: dummy scalar 0
            event_vec = torch.zeros(B, 1, device=x.device)

        event_token = self.event_token_proj(event_vec).unsqueeze(1)  # (B,1,d_model)

        # event token type id = last index
        event_type_id = len(self.group_configs)
        event_type_emb = self.type_embedding(
            torch.full((B, 1), event_type_id, device=x.device, dtype=torch.long)
        )
        #event_token = event_token + 0.1 * event_type_emb

        # ---- Concatenate tokens ----
        tokens = torch.cat([event_token] + all_tokens, dim=1)  # (B, total_tokens, d_model)
        return tokens

    def token_mask(self, x: torch.Tensor) -> torch.Tensor:
        """(B, total_tokens) bool, True for real tokens, in the same order as tokenize()."""
        B = x.shape[0]
        parts = [torch.ones(B, 1, dtype=torch.bool, device=x.device)]  # event token
        for cfg in self.group_configs:
            n = cfg["num_tokens"]
            if cfg["use_count"]:
                spec = self.count_norm[cfg["name"]]
                count = denormalize_count(x[:, cfg["end"] - 1], spec["type"], spec.get("params", {}))
                slots = torch.arange(n, device=x.device).unsqueeze(0)
                parts.append(slots < count.unsqueeze(1))
            else:
                parts.append(torch.ones(B, n, dtype=torch.bool, device=x.device))
        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenize(x)
        tokens = self.input_norm(tokens)
        if not self.use_padding_mask:
            enc = self.encoder(tokens)
            # Take the mean over all tokens for classification
            cls_token = enc.mean(dim=1)
        else:
            valid = self.token_mask(x)
            enc = self.encoder(tokens, src_key_padding_mask=~valid)
            w = valid.unsqueeze(-1).to(enc.dtype)
            cls_token = (enc * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        logits = self.cls_head(cls_token)
        return logits
