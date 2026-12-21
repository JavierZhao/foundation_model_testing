"""PyTorch port of the sliding-window (PTv3-inspired, log-linear window attention) jet classifier,
PHAT-JeT/models/SlidingWindow.py ``build_ptv3_jet_classifier`` (the default path of
scripts/train_sliding_window.py).

Same hierarchy, GMP ("GeometricCPE", identical maths), patch messages, GeometricPooling and head
as PHAT-JeT (see phat_jet.py); the block's local attention is replaced by
LogLinearWindowAttention inside Swin-style shifted windows:

    PTv3LogLinearBlock:
        x = GMP(x)                                             (use_cpe)
        h = roll(LN1(x), +W//2)  ->  y = WindowAttn(h)  ->  roll(y, -W//2)   (use_shifted_windows)
        x = x + y
        x = x + PatchMessageBroadcast(LN1(x))                  (use_patch_messages)
        x = x + FFN(LN2(x))
    WindowAttn: contiguous windows of W tokens, kernelized (linear) attention within each window,
        phi(t) = elu(t) + 1, q scaled by 1/sqrt(d_head):
        out_i = phi(q_i) (sum_j phi(k_j) v_j^T) / max(phi(q_i) . sum_j phi(k_j), eps)

The roll is cyclic over the whole sequence (tf.roll), so the first window after the shift holds
the last W//2 and first W//2 tokens.

Padding mask: the mask is rolled with the tokens; phi(k) and v of padded tokens are zeroed (elu+1
is positive, so padded keys would otherwise contribute), fully padded windows give 0. Patch
messages, GMP, pooling and the final aggregation are masked as in phat_jet.py. Tail padding to a
multiple of W is masked (TF lets those zero tokens take part as keys: phi(bias)).

Not ported: QuantizedRPE (use_rpe; every preset in train_sliding_window.py sets it False), the
non-log-linear PTv3Block, the JEDI-PTv3 hybrid and the serialized variant (separate code paths
selected by other flags; the serialized one's module is missing from the repo).
Presets (train_sliding_window.py): small = enc_dims [16], heads [4], patch 25, window 20 (default).
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .efficient_common import activation, pad_to_multiple
from .phat_jet import GeometricMessagePassing, PatchMessageBroadcast, _expand_list, _Hierarchical


class LogLinearWindowAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, window_size: int, dropout: float = 0.0, eps: float = 1e-6):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model, self.h, self.dh, self.W, self.eps = d_model, num_heads, d_model // num_heads, window_size, eps
        self.drop = nn.Dropout(dropout)
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        xp, mp, _ = pad_to_multiple(x, mask, self.W)
        NW = xp.shape[1] // self.W
        xw = xp.reshape(B * NW, self.W, D)
        mw = mp.reshape(B * NW, self.W, 1, 1).transpose(1, 2)  # (BNW, 1, W, 1)
        sp = lambda t: t.view(B * NW, self.W, self.h, self.dh).transpose(1, 2)  # (BNW, H, W, dh)
        q, k, v = sp(self.wq(xw)), sp(self.wk(xw)), sp(self.wv(xw))
        q = q / (self.dh ** 0.5)
        q_phi = F.elu(q) + 1.0
        zero = torch.zeros((), dtype=x.dtype, device=x.device)
        k_phi = torch.where(mw, F.elu(k) + 1.0, zero)
        v = torch.where(mw, v, zero)
        kv = torch.einsum("bhwd,bhwe->bhde", k_phi, v)
        z = k_phi.sum(2)
        num = torch.einsum("bhwd,bhde->bhwe", q_phi, kv)
        den = torch.einsum("bhwd,bhd->bhw", q_phi, z).clamp_min(self.eps)
        out = self.drop(num / den.unsqueeze(-1))
        out = out.transpose(1, 2).reshape(B * NW, self.W, D)
        out = self.wo(out).reshape(B, NW * self.W, D)
        return out[:, :T]


class PTv3LogLinearBlock(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, window_size, cpe_k=8, grid_size=0.05, dropout=0.0,
                 use_shifted_windows=True, ffn_activation="gelu", use_cpe=True, use_patch_messages=True,
                 patch_size=25, patch_tokenizer_mode="mean", message_proj=True, message_gated=False,
                 max_grid_cells=1024):
        super().__init__()
        self.cpe = GeometricMessagePassing(d_model, cpe_k, grid_size, max_grid_cells) if use_cpe else None
        self.shift = (window_size // 2) if use_shifted_windows else 0
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.attn = LogLinearWindowAttention(d_model, num_heads, window_size, dropout)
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
        h = self.norm1(x)
        if self.shift:
            y = self.attn(torch.roll(h, self.shift, 1), torch.roll(mask, self.shift, 1))
            y = torch.roll(y, -self.shift, 1)
        else:
            y = self.attn(h, mask)
        x = x + self.drop1(y)
        if self.patch_msg is not None:
            x = x + self.drop_msg(self.patch_msg(self.norm1(x), mask))
        return x + self.drop2(self.ffn(self.norm2(x)))


class SlidingWindowPTv3(_Hierarchical):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,  # unused (any N)
        enc_dims: Sequence[int] = (16,),
        enc_layers: Sequence[int] = (1,),
        enc_heads: Sequence[int] = (4,),
        enc_window_sizes: Sequence[int] = (20,),
        enc_patch_sizes: Sequence[int] = (25,),
        enc_strides: Optional[Sequence[int]] = (2,),
        cpe_k: int = 8,
        grid_size: float = 0.05,
        use_cpe: bool = True,
        use_pool: bool = True,
        use_shifted_windows: bool = True,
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
        enc_window_sizes = _expand_list(enc_window_sizes, n, "enc_window_sizes")
        enc_patch_sizes = _expand_list(enc_patch_sizes, n, "enc_patch_sizes")
        self.uses_coords = use_cpe or (use_pool and n > 1)
        self._build_common(in_dim, num_classes, enc_dims, enc_strides, use_pool, dropout, aggregation)
        self.stages = nn.ModuleList(
            nn.ModuleList(
                PTv3LogLinearBlock(enc_dims[i], enc_dims[i] * 4, enc_heads[i], enc_window_sizes[i], cpe_k,
                                   grid_size, dropout, use_shifted_windows, ffn_activation, use_cpe,
                                   use_patch_messages, enc_patch_sizes[i], patch_tokenizer_mode, message_proj,
                                   message_gated, max_grid_cells)
                for _ in range(enc_layers[i])
            )
            for i in range(n)
        )
