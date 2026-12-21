"""PyTorch port of PHAT-JeT (Patch Hierarchical Attention Transformer, PHAT-JeT/models/PHAT_JeT.py).

    Dense(enc_dims[0], relu)                               [TF input embedding]
    for each stage i: enc_layers[i] x PHATBlock(enc_dims[i], heads, patch_size, d_ff = 4 d):
        x = GMP(x, eta, phi)                               (use_cpe)
        x = x + PatchedAttention(LN1(x))                   exact MHSA inside patches of P tokens
        x = x + PatchMessageBroadcast(LN1(x))              (use_patch_messages; LN1 reused, as in TF)
              patch token = mean/max/flatten_dense/learned_pool of each patch -> MHSA over patch
              tokens -> Dense (message_proj) -> broadcast to the patch's tokens (x sigmoid gate)
        x = x + FFN(LN2(x))                                FFN = Dense(4d, gelu) -> Dropout -> Dense(d)
      between stages: GeometricPooling (sort by eta, max-pool groups of `stride`, Dense + LN), or
      Dense(enc_dims[i+1]) when use_pool=False
    max (or mean) over tokens -> Dense(enc_dims[-1], relu) -> Dropout -> Dense(num_classes)

GeometricMessagePassing (GMP / "CPE"): scatter-add token features onto an (eta, phi) grid of cell
size ``grid_size`` (per event, shifted so the event's minimum eta/phi is cell 0; grid extent =
max over the batch), depthwise Conv2D(k x k, padding same), gather back per token, Dense, LN,
residual. Patches are contiguous runs of the input order: in the TF code the jets are kt / morton
sorted, here tokens are [event token, groups in feature_map order], each group pT-sorted.

Coordinates: ``coords`` (B, N, 2) = (eta, phi) per token (COLLIDE2VTokenizer.token_coords: eta is
the *preprocessed* (robust-normalized) value, phi in radians), needed when use_cpe or use_pool.

Padding mask (True = real): padded tokens are excluded from the GMP grid (and from its min-shift
and extent), masked as keys in patch attention, excluded from patch tokens, patch-level attention
only attends to patches with >= 1 real token, pooling sorts padded tokens last and pools real
tokens only (pooled token real iff its group has a real token), final pooling is masked. Tail
padding to a multiple of P / stride is treated as padding too.

Deviations from TF (all only matter when there is padding, or N % patch_size / N % stride != 0):
  * TF has no mask; its tail padding (zeros appended to reach a multiple of P or stride) takes
    part in attention (k = bias), in patch means (divides by P) and in pooling max (max with 0).
    Here tail padding is masked like data padding.
  * GMP grid: per-axis extent capped at ``max_grid_cells`` (cells beyond are clamped onto the
    edge) so an outlier cannot allocate a huge grid. TF has no cap. Default 1024.
  * argsort for GeometricPooling is stable; TF's is not (only matters for exactly equal eta).
  * use_flash_attention (Keras MultiHeadAttention) path not ported: same maths as the custom path,
    which is what is ported (scaled_dot_product_attention, so fused kernels are used anyway).
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .efficient_common import (activation, full_mask, masked_attention, masked_max, masked_mean,
                               pad_to_multiple, pool, tf_same_pad2d, zero_pad)


def _expand_list(v, n, name):
    v = [v] if isinstance(v, (int, float)) else [int(e) for e in v]  # also Hydra ListConfig
    if len(v) == 1 and n > 1:
        v = v * n
    if len(v) != n:
        raise ValueError(f"{name} has length {len(v)}, expected {n}")
    return v


class GeometricMessagePassing(nn.Module):
    """Depthwise conv on a per-event (eta, phi) occupancy grid; see module docstring."""

    def __init__(self, channels: int, kernel_size: int = 8, grid_size: float = 0.05, max_grid_cells: int = 1024):
        super().__init__()
        self.channels, self.k, self.grid_size, self.max_cells = channels, kernel_size, grid_size, max_grid_cells
        self.conv2d = nn.Conv2d(channels, channels, kernel_size, groups=channels, bias=True)
        self.pointwise = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        eta, phi = coords[..., 0], coords[..., 1]
        big = torch.finfo(coords.dtype).max
        eta_min = torch.where(mask, eta, big).amin(1, keepdim=True)
        phi_min = torch.where(mask, phi, big).amin(1, keepdim=True)
        # TF casts the (non-negative) offset to int32, i.e. floor
        ge = ((eta - eta_min) / self.grid_size).clamp(0, self.max_cells - 1).long()
        gp = ((phi - phi_min) / self.grid_size).clamp(0, self.max_cells - 1).long()
        ge = torch.where(mask, ge, 0)
        gp = torch.where(mask, gp, 0)
        H = int(ge.max()) + 1
        W = int(gp.max()) + 1
        flat = (torch.arange(B, device=x.device).unsqueeze(1) * H + ge) * W + gp  # (B, N)
        # scatter-add (tf.scatter_nd sums duplicates); padded tokens add 0
        grid = x.new_zeros(B * H * W, C).index_add_(0, flat.reshape(-1), zero_pad(x, mask).reshape(-1, C))
        grid = grid.view(B, H, W, C).permute(0, 3, 1, 2)
        grid = self.conv2d(tf_same_pad2d(grid, self.k, self.k))  # (B, C, H, W)
        grid = grid.permute(0, 2, 3, 1).reshape(B * H * W, C)
        out = grid.index_select(0, flat.reshape(-1)).view(B, N, C)
        return x + self.norm(self.pointwise(out))


class _MHA(nn.Module):
    """Dense q/k/v/o with bias + softmax attention with a key mask (TF custom attention path)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model, self.h, self.dh, self.dropout = d_model, num_heads, d_model // num_heads, dropout
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_mask: Optional[torch.Tensor]) -> torch.Tensor:  # (M, T, D)
        M, T, _ = x.shape
        sp = lambda t: t.view(M, T, self.h, self.dh).transpose(1, 2)
        q, k, v = sp(self.wq(x)), sp(self.wk(x)), sp(self.wv(x))
        km = None if key_mask is None else key_mask.unsqueeze(1)  # (M, 1, T)
        out = masked_attention(q, k, v, km, self.dropout if self.training else 0.0)
        return self.wo(out.transpose(1, 2).reshape(M, T, self.d_model))


class PatchedAttention(nn.Module):
    """Exact MHSA within contiguous patches of ``patch_size`` tokens."""

    def __init__(self, d_model: int, num_heads: int, patch_size: int, dropout: float = 0.0):
        super().__init__()
        self.P = patch_size
        self.mha = _MHA(d_model, num_heads, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xp, mp, pad = pad_to_multiple(x, mask, self.P)
        NP = xp.shape[1] // self.P
        out = self.mha(xp.reshape(B * NP, self.P, D), mp.reshape(B * NP, self.P))
        return out.reshape(B, NP * self.P, D)[:, :T]


class PatchTokenizer(nn.Module):
    """[B, NP, P, D] -> [B, NP, D]: masked mean / max / flatten_dense / learned_pool."""

    def __init__(self, d_model: int, patch_size: int, mode: str = "mean"):
        super().__init__()
        self.mode = mode
        if mode == "flatten_dense":
            self.flat_dense = nn.Linear(patch_size * d_model, d_model)
        elif mode == "learned_pool":
            self.pool_logits = nn.Linear(d_model, 1)
        elif mode not in ("mean", "max"):
            raise ValueError("PatchTokenizer mode must be one of: mean, max, flatten_dense, learned_pool")

    def forward(self, xp: torch.Tensor, mp: torch.Tensor) -> torch.Tensor:
        if self.mode == "mean":
            return masked_mean(xp, mp, dim=2)
        if self.mode == "max":
            return masked_max(xp, mp, dim=2)
        if self.mode == "flatten_dense":
            B, NP, P, D = xp.shape
            return self.flat_dense(zero_pad(xp, mp).reshape(B, NP, P * D))
        logits = self.pool_logits(xp).squeeze(-1)  # (B, NP, P)
        logits = logits.masked_fill(~mp, torch.finfo(logits.dtype).min)
        w = torch.softmax(logits, dim=2).unsqueeze(-1)
        return (w * zero_pad(xp, mp)).sum(2)


class PatchMessageBroadcast(nn.Module):
    def __init__(self, d_model: int, num_heads: int, patch_size: int, tokenizer_mode: str = "mean",
                 dropout: float = 0.0, message_proj: bool = True, gated: bool = False):
        super().__init__()
        self.P = patch_size
        self.tokenizer = PatchTokenizer(d_model, patch_size, tokenizer_mode)
        self.patch_attn = _MHA(d_model, num_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model) if message_proj else None
        self.gate_dense = nn.Linear(d_model, d_model) if gated else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xp, mp, pad = pad_to_multiple(x, mask, self.P)
        NP = xp.shape[1] // self.P
        xp, mp = xp.view(B, NP, self.P, D), mp.view(B, NP, self.P)
        p = self.tokenizer(xp, mp)  # (B, NP, D)
        p_out = self.dropout(self.patch_attn(p, mp.any(-1)))
        if self.proj is not None:
            p_out = self.proj(p_out)
        msg = p_out.unsqueeze(2).expand(B, NP, self.P, D).reshape(B, NP * self.P, D)[:, :T]
        if self.gate_dense is not None:
            msg = msg * torch.sigmoid(self.gate_dense(x))
        return msg


class GeometricPooling(nn.Module):
    """Sort tokens by eta (padded last), max-pool consecutive groups of ``stride`` real tokens,
    mean-pool their coords, Dense(out_dim) + LayerNorm. Returns (x, coords, mask)."""

    def __init__(self, in_dim: int, out_dim: int, stride: int = 2):
        super().__init__()
        self.stride = stride
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim, eps=1e-6)

    def forward(self, x, coords, mask):
        B, N, C = x.shape
        key = torch.where(mask, coords[..., 0], torch.finfo(coords.dtype).max)
        idx = torch.argsort(key, dim=1, stable=True)
        x = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, C))
        coords = torch.gather(coords, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
        mask = torch.gather(mask, 1, idx)
        x, mask_p, _ = pad_to_multiple(x, mask, self.stride)
        coords, _, _ = pad_to_multiple(coords, mask, self.stride)
        No = x.shape[1] // self.stride
        xg = x.view(B, No, self.stride, C)
        cg = coords.view(B, No, self.stride, 2)
        mg = mask_p.view(B, No, self.stride)
        xo = masked_max(xg, mg, dim=2)
        co = masked_mean(cg, mg, dim=2)
        mo = mg.any(-1)
        return self.norm(self.proj(xo)), co, mo


class PHATBlock(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, patch_size, cpe_k=8, grid_size=0.05, dropout=0.0,
                 use_cpe=True, ffn_activation="gelu", use_patch_messages=True, patch_tokenizer_mode="mean",
                 message_proj=True, message_gated=False, max_grid_cells=1024):
        super().__init__()
        self.cpe = GeometricMessagePassing(d_model, cpe_k, grid_size, max_grid_cells) if use_cpe else None
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.attn = PatchedAttention(d_model, num_heads, patch_size, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.patch_msg = (PatchMessageBroadcast(d_model, num_heads, patch_size, patch_tokenizer_mode, dropout,
                                                message_proj, message_gated) if use_patch_messages else None)
        self.drop_msg = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), activation(ffn_activation), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, coords, mask):
        if self.cpe is not None:
            x = self.cpe(x, coords, mask)
        x = x + self.drop1(self.attn(self.norm1(x), mask))
        if self.patch_msg is not None:
            x = x + self.drop_msg(self.patch_msg(self.norm1(x), mask))
        return x + self.drop2(self.ffn(self.norm2(x)))


class _Hierarchical(nn.Module):
    """Stage loop + pooling + head shared by PHAT-JeT and the sliding-window (PTv3) model."""

    needs_coords = True

    def _build_common(self, in_dim, num_classes, enc_dims, enc_strides, use_pool, dropout, aggregation):
        n = len(enc_dims)
        self.enc_dims, self.use_pool, self.aggregation = list(enc_dims), use_pool, aggregation
        self.input = nn.Sequential(nn.Linear(in_dim, enc_dims[0]), nn.ReLU())
        strides = [int(s) for s in enc_strides] if enc_strides is not None else []
        if n > 1 and len(strides) < n - 1:
            raise ValueError(f"need {n - 1} enc_strides for {n} stages, got {strides}")
        self.downs = nn.ModuleList(
            GeometricPooling(enc_dims[i], enc_dims[i + 1], strides[i]) if use_pool
            else nn.Linear(enc_dims[i], enc_dims[i + 1])
            for i in range(n - 1)
        )
        self.head = nn.Sequential(nn.Linear(enc_dims[-1], enc_dims[-1]), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(enc_dims[-1], num_classes))

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None,
                coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = full_mask(tokens)
        if coords is None:
            if self.uses_coords:
                raise ValueError(f"{type(self).__name__} with use_cpe/use_pool needs coords (B, N, 2)")
            coords = tokens.new_zeros(*tokens.shape[:2], 2)
        coords = zero_pad(coords, mask)
        x = zero_pad(self.input(tokens), mask)
        for i, stage in enumerate(self.stages):
            for blk in stage:
                x = zero_pad(blk(x, coords, mask), mask)
            if i < len(self.downs):
                if self.use_pool:
                    x, coords, mask = self.downs[i](x, coords, mask)
                    x = zero_pad(x, mask)
                else:
                    x = zero_pad(self.downs[i](x), mask)
        return self.head(pool(x, mask, self.aggregation))


class PHATJeT(_Hierarchical):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,  # unused (any N)
        enc_dims: Sequence[int] = (16,),
        enc_layers: Sequence[int] = (1,),
        enc_heads: Sequence[int] = (4,),
        enc_patch_sizes: Sequence[int] = (25,),
        enc_strides: Optional[Sequence[int]] = (2,),
        cpe_k: int = 8,
        grid_size: float = 0.05,
        use_cpe: bool = True,
        use_pool: bool = True,
        dropout: float = 0.0,
        aggregation: str = "max",
        ffn_activation: str = "gelu",
        use_patch_messages: bool = True,
        patch_tokenizer_mode: str = "mean",
        message_proj: bool = True,
        message_gated: bool = False,
        max_grid_cells: int = 1024,
    ):
        super().__init__()
        enc_dims = [int(d) for d in enc_dims]
        n = len(enc_dims)
        enc_layers = _expand_list(enc_layers, n, "enc_layers")
        enc_heads = _expand_list(enc_heads, n, "enc_heads")
        enc_patch_sizes = _expand_list(enc_patch_sizes, n, "enc_patch_sizes")
        self.uses_coords = use_cpe or (use_pool and n > 1)
        self._build_common(in_dim, num_classes, enc_dims, enc_strides, use_pool, dropout, aggregation)
        self.stages = nn.ModuleList(
            nn.ModuleList(
                PHATBlock(enc_dims[i], enc_dims[i] * 4, enc_heads[i], enc_patch_sizes[i], cpe_k, grid_size,
                          dropout, use_cpe, ffn_activation, use_patch_messages, patch_tokenizer_mode,
                          message_proj, message_gated, max_grid_cells)
                for _ in range(enc_layers[i])
            )
            for i in range(n)
        )
