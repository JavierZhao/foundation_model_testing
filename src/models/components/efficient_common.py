"""Shared pieces for the efficient-attention backbones ported from SAL-T4HEP / PHAT-JeT (TF/Keras).

Backbone API (all ports):
    __init__(in_dim, num_classes, seq_len=None, ...)   seq_len only used by Linformer-type models
    forward(tokens (B, N, in_dim), mask (B, N) bool or None, coords (B, N, 2) or None) -> logits
    class attribute ``needs_coords``: True if the model uses (eta, phi) coordinates.

``mask`` True = real token. The CONTENT of padded tokens never influences the logits (they are
excluded from every cross-token operation and pooled out); ``mask=None`` means all tokens are real.
Their POSITION can: Linformer / SAL-T (E/F rows and partitions), PHAT-JeT (patches) and the sliding
window (windows) are defined on the slot index, so the logits change when padded slots sit between
real tokens instead of after them (the tokenizer pads after each group, so a different topk is a
different layout). Appending padded slots at the end changes nothing, except for the sliding
window with shifted windows, whose cyclic shift needs at least window_size // 2 padded slots at
the end (per stage) to be independent of their number. Deep Sets, JEDI-Linear and full attention
depend on neither. Tests: test_padding_invariance, test_padding_position_matters_only_where_documented.
The TF models end in softmax/sigmoid; the ports return logits (CrossEntropyLoss applies it).
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Keras activations by name. Keras "gelu" is the exact (erf) GELU, like torch's default.
_ACTS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "swish": nn.SiLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "linear": nn.Identity,
    None: nn.Identity,
}


def activation(name: Optional[str]) -> nn.Module:
    if name not in _ACTS:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(k for k in _ACTS if k)}")
    return _ACTS[name]()


def full_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)


def zero_pad(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Set padded tokens to exactly 0 (torch.where, so NaN/inf in padded slots cannot leak)."""
    return torch.where(mask.unsqueeze(-1), x, torch.zeros((), dtype=x.dtype, device=x.device))


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Mean of x over ``dim`` counting only mask=True entries (0 if none). mask has x.shape[:-1]."""
    w = mask.unsqueeze(-1)
    s = zero_pad(x, mask).sum(dim)
    n = w.sum(dim).clamp_min(1).to(x.dtype)
    return s / n


def masked_max(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Max over ``dim`` of mask=True entries (0 if none)."""
    neg = torch.finfo(x.dtype).min
    out = torch.where(mask.unsqueeze(-1), x, torch.full((), neg, dtype=x.dtype, device=x.device)).amax(dim)
    anyv = mask.any(dim).unsqueeze(-1)
    return torch.where(anyv, out, torch.zeros((), dtype=x.dtype, device=x.device))


def pool(x: torch.Tensor, mask: torch.Tensor, how: str) -> torch.Tensor:
    if how == "mean":
        return masked_mean(x, mask)
    if how == "max":
        return masked_max(x, mask)
    raise ValueError("aggregation must be 'mean' or 'max'")


def pad_to_multiple(x: torch.Tensor, mask: torch.Tensor, m: int):
    """Right-pad the token axis (dim 1) to a multiple of m; new slots are zero and masked."""
    n = x.shape[1]
    pad = (m - n % m) % m
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        mask = F.pad(mask, (0, pad), value=False)
    return x, mask, pad


def tf_same_pad2d(x: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
    """Zero padding equal to TF/Keras padding='same' for stride 1 on (..., H, W):
    total k-1 per axis, the extra row/column (even kernels) goes to the bottom/right."""
    ph, pw = kh - 1, kw - 1
    return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


class DynamicTanh(nn.Module):
    """SAL-T's DynamicTanh: tanh(alpha * x + beta) with scalar alpha (init 1), beta (init 0)."""

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.tanh(self.alpha * x + self.beta)


class MaskedBatchNorm(nn.Module):
    """Keras BatchNormalization over the channel (last) axis with statistics over (B, N), but only
    over real tokens in training mode, so padding cannot leak through the batch statistics.

    Keras defaults: eps=1e-3, momentum 0.99 (moving = 0.99 * moving + 0.01 * batch); the moving
    variance is updated with the biased batch variance, as Keras does. In eval mode this is the
    plain per-token affine map and identical to Keras inference.
    """

    def __init__(self, num_features: int, eps: float = 1e-3, momentum: float = 0.01):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.training:
            if mask is None:
                flat = x.reshape(-1, x.shape[-1])
                mean = flat.mean(0)
                var = flat.var(0, unbiased=False)
            else:
                w = mask.unsqueeze(-1).to(x.dtype)
                n = w.sum().clamp_min(1.0)
                xz = zero_pad(x, mask)
                mean = xz.sum(dim=tuple(range(x.dim() - 1))) / n
                var = (zero_pad((x - mean) ** 2, mask)).sum(dim=tuple(range(x.dim() - 1))) / n
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


def masked_attention(q, k, v, key_mask: Optional[torch.Tensor], dropout_p: float = 0.0):
    """Softmax attention q,k,v (..., T, Dh) with boolean key_mask (..., T) (True = attend).

    Rows whose keys are all masked (fully padded patches / windows) are switched to attend to
    every key instead, which keeps them finite (no all -inf softmax, no NaN gradients); such rows
    only ever belong to padded queries, whose outputs are discarded downstream.
    """
    if key_mask is None:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
    km = key_mask | ~key_mask.any(-1, keepdim=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=km.unsqueeze(-2), dropout_p=dropout_p)
