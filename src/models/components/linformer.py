"""PyTorch port of the (clustered) Linformer classifier from SAL-T4HEP / PHAT-JeT.

Sources: SAL-T4HEP/models/Linformer.py, LinformerBig.py (num_layers > 1) and
PHAT-JeT/models/Linformer.py (same layers plus use_layer_norm / ffn_activation / aggregation).
SAL-T is this model with cluster_E = cluster_F = True and convolution = True (see salt.py).

Architecture (faithful to the TF code):
    Dense(d_model, act)                               [TF input embedding; here on tokenizer output]
    num_layers x LinformerTransformerBlock:
        a  = ClusteredLinformerAttention(x)           (no residual inside)
        o1 = DyT(x + a)          [or LayerNorm, use_layer_norm=True]   (post-norm)
        o2 = DyT(o1 + FFN(o1))   FFN = Dense(d_ff, act) -> Dense(d_model)
    max (or mean) over tokens
    max(1, num_layers - 1) x Dense(d_model, act) -> Dense(num_classes)   (logits, no softmax)

ClusteredLinformerAttention: q, k, v = x Wq, x Wk, x Wv (no bias), split into heads.
  - Plain Linformer (cluster_E/F False): k' = E^T k, v' = F^T v with learned E, F of shape
    (heads, seq_len, proj_dim). E/F index absolute token position, so seq_len is fixed at build
    time (``seq_len``); inputs with N < seq_len use E[:, :N] (identical to appending padded
    tokens), N > seq_len raises.
  - SAL-T partitioning (cluster_E/F True): the (zero-padded) sequence is cut into proj_dim
    contiguous chunks of ceil(seq_len / proj_dim) tokens; chunk c is reduced to one key/value by
    a learned per-head weight vector over its positions: k'_c = sum_l W[h, c, l] k_{c, l}.
    The TF code relies on the input being sorted (kt / deltaR / pt) so that a chunk is a
    "spatial" region. Here tokens arrive [event token, groups in feature_map order], each group
    pT-sorted with its padding after its real objects, so chunks are pT-rank bins of whatever
    group occupies those positions (the chunk boundaries depend on seq_len, i.e. on the topk
    layout, not on the event).
  - scores = q k'^T / sqrt(d_head): (B, H, N, proj_dim); optional AttentionConvLayer (SAL-T
    "convolution"): Conv2D(1 filter, kernel (h, proj_dim), padding same) over the (N, proj_dim)
    score map for each h in conv_filter_heights, averaged. Kernel height h > 1 mixes the scores
    of neighbouring *queries*.
  - softmax over proj_dim, @ v', merge heads, Dense(d_model) (with bias).

Padding mask: q, k and v of padded tokens are set to 0 before the projections, so padded tokens
add nothing to k' / v' and their score rows are 0 going into the attention conv (the same value
the conv's own 'same' zero padding uses). Pooling is masked. With masking the output does not
depend on padded values nor on how many padded slots follow the last real token (padded slots
BETWEEN real tokens do matter: E/F rows and partitions belong to slot indices).

Not ported: the shuffle_all / shuffle_234 / shuffle_34 ablations (random chunk permutations),
vertical_stride > 1 (bilinear resize; all training scripts use 1), and PHAT-JeT Linformer's
use_cpe option (its TF code references an undefined ``GeometricCPE`` and cannot run).
"""
import math
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .efficient_common import DynamicTanh, activation, full_mask, pool, tf_same_pad2d, zero_pad


def _glorot_(t: torch.Tensor) -> torch.Tensor:
    """Keras glorot_uniform fan convention for an N-d weight: receptive field = prod(shape[:-2])."""
    rf = math.prod(t.shape[:-2]) if t.dim() > 2 else 1
    fan_in, fan_out = t.shape[-2] * rf, t.shape[-1] * rf
    lim = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        return t.uniform_(-lim, lim)


class AttentionConvLayer(nn.Module):
    """Conv2D(filters=1, kernel (h, proj_dim), stride 1, padding 'same') on each head's
    (N, proj_dim) score map, averaged over ``filter_heights``.

    The parameters are one nn.Conv2d per height (as in TF). ``forward`` evaluates the average
    exactly but cheaply: the mean of the convs is a single conv whose kernel is the mean of the
    kernels (each placed at its 'same'-padding offset inside the tallest one), and a
    single-channel conv of width r with 'same' padding is, per kernel row, a matmul of the score
    rows with an (r x r) banded matrix. So the cost is Hmax small matmuls instead of
    len(filter_heights) single-channel cuDNN convs. ``forward_reference`` is the direct version.
    """

    def __init__(self, proj_dim: int, filter_heights: Sequence[int] = (1,), vertical_stride: int = 1):
        super().__init__()
        if vertical_stride != 1:
            raise NotImplementedError("vertical_stride > 1 (bilinear resize) is not ported")
        self.proj_dim = proj_dim
        self.filter_heights = [int(h) for h in filter_heights]
        self.convs = nn.ModuleList(nn.Conv2d(1, 1, (h, proj_dim)) for h in self.filter_heights)

    def forward_reference(self, s: torch.Tensor) -> torch.Tensor:  # (B, H, N, r)
        B, H, N, r = s.shape
        x = s.reshape(B * H, 1, N, r)
        outs = [conv(tf_same_pad2d(x, h, r)) for h, conv in zip(self.filter_heights, self.convs)]
        out = outs[0] if len(outs) == 1 else torch.stack(outs, -1).mean(-1)
        return out.reshape(B, H, N, r)

    def forward(self, s: torch.Tensor) -> torch.Tensor:  # (B, H, N, r)
        B, H, N, r = s.shape
        n = len(self.convs)
        hmax = max(self.filter_heights)
        top = (hmax - 1) // 2
        kern = s.new_zeros(hmax, r)
        for h, conv in zip(self.filter_heights, self.convs):
            off = top - (h - 1) // 2
            kern = kern + F.pad(conv.weight[0, 0], (0, 0, off, hmax - h - off)) / n
        bias = sum(conv.bias for conv in self.convs) / n
        # banded (r x r) matrix per kernel row: T[j, c_in, c_out] = kern[j, c_in - c_out + left]
        left = (r - 1) // 2
        c = torch.arange(r, device=s.device)
        idx = c.view(r, 1) - c.view(1, r) + left
        valid = (idx >= 0) & (idx < r)
        T = kern[:, idx.clamp(0, r - 1)] * valid  # (hmax, r, r)
        sp = F.pad(s, (0, 0, top, hmax - 1 - top))
        out = sum(torch.matmul(sp[:, :, j:j + N], T[j]) for j in range(hmax))
        return out + bias


class ClusteredLinformerAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        proj_dim: int,
        seq_len: int,
        cluster_E: bool = False,
        cluster_F: bool = False,
        share_EF: bool = False,
        convolution: bool = False,
        conv_filter_heights: Sequence[int] = (1, 3, 5),
        vertical_stride: int = 1,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        if seq_len is None:
            raise ValueError("Linformer needs a fixed seq_len (E/F / chunk weights index token position)")
        self.d_model, self.num_heads, self.depth = d_model, num_heads, d_model // num_heads
        self.proj_dim, self.seq_len = proj_dim, seq_len
        self.cluster_E, self.cluster_F, self.share_EF = cluster_E, cluster_F, share_EF
        self.chunk = (seq_len + proj_dim - 1) // proj_dim
        if share_EF and cluster_E != cluster_F:
            # TF would fail too: with share_EF only E's kind of weight exists
            raise ValueError("share_EF requires cluster_E == cluster_F")

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        for lin in (self.wq, self.wk, self.wv):
            nn.init.xavier_uniform_(lin.weight)

        if cluster_E:
            self.cluster_E_W = nn.Parameter(_glorot_(torch.empty(num_heads, proj_dim, self.chunk)))
        else:
            self.E = nn.Parameter(_glorot_(torch.empty(num_heads, seq_len, proj_dim)))
        if not share_EF:
            # TF: with share_EF the F side reuses E's weight of E's kind (cluster_E decides)
            if cluster_F:
                self.cluster_F_W = nn.Parameter(_glorot_(torch.empty(num_heads, proj_dim, self.chunk)))
            else:
                self.F = nn.Parameter(_glorot_(torch.empty(num_heads, seq_len, proj_dim)))

        self.attn_conv = (
            AttentionConvLayer(proj_dim, conv_filter_heights, vertical_stride) if convolution else None
        )
        self.dense = nn.Linear(d_model, d_model)

    def _split(self, t):
        B, N, _ = t.shape
        return t.view(B, N, self.num_heads, self.depth).transpose(1, 2)  # (B, H, N, dh)

    def _project(self, t: torch.Tensor, clustered: bool, W: torch.Tensor) -> torch.Tensor:
        B, H, N, d = t.shape
        if clustered:
            pad = self.chunk * self.proj_dim - N
            t = F.pad(t, (0, 0, 0, pad)).view(B, H, self.proj_dim, self.chunk, d)
            return torch.einsum("bhcld,hcl->bhcd", t, W)
        return torch.einsum("bhnd,hnr->bhrd", t, W[:, :N])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = x.shape
        if N > self.seq_len:
            raise ValueError(f"sequence length {N} > seq_len {self.seq_len} the Linformer was built for")
        q, k, v = self.wq(x), self.wk(x), self.wv(x)
        if mask is not None:
            q, k, v = zero_pad(q, mask), zero_pad(k, mask), zero_pad(v, mask)
        q, k, v = self._split(q), self._split(k), self._split(v)

        if self.cluster_E:
            k_proj = self._project(k, True, self.cluster_E_W)
        else:
            k_proj = self._project(k, False, self.E)
        if self.share_EF:
            f_clustered, Fw = (True, self.cluster_E_W) if self.cluster_E else (False, self.E)
        else:
            f_clustered, Fw = (True, self.cluster_F_W) if self.cluster_F else (False, self.F)
        v_proj = self._project(v, f_clustered, Fw)

        scores = torch.matmul(q, k_proj.transpose(-1, -2)) / math.sqrt(self.depth)  # (B,H,N,r)
        if self.attn_conv is not None:
            scores = self.attn_conv(scores)
        w = torch.softmax(scores, dim=-1)
        out = torch.matmul(w, v_proj)  # (B,H,N,dh)
        out = out.transpose(1, 2).reshape(B, N, self.d_model)
        return self.dense(out)


class LinformerTransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, proj_dim, seq_len, cluster_E=False, cluster_F=False,
                 share_EF=False, convolution=False, conv_filter_heights=(1, 3, 5), vertical_stride=1,
                 use_layer_norm=False, ffn_activation="relu"):
        super().__init__()
        self.attn = ClusteredLinformerAttention(d_model, num_heads, proj_dim, seq_len, cluster_E,
                                                cluster_F, share_EF, convolution, conv_filter_heights,
                                                vertical_stride)
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
            self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        else:
            self.act1 = DynamicTanh()
            self.act2 = DynamicTanh()
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), activation(ffn_activation), nn.Linear(d_ff, d_model))

    def forward(self, x, mask=None):
        a = self.attn(x, mask)
        n1, n2 = (self.norm1, self.norm2) if self.use_layer_norm else (self.act1, self.act2)
        o1 = n1(x + a)
        return n2(o1 + self.ffn(o1))


class LinformerClassifier(nn.Module):
    """Linformer / SAL-T classifier on (tokens, mask). See module docstring."""

    needs_coords = False

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,
        d_model: int = 16,
        d_ff: int = 16,
        num_heads: int = 4,
        proj_dim: int = 4,
        num_layers: int = 1,
        cluster_E: bool = False,
        cluster_F: bool = False,
        share_EF: bool = False,
        convolution: bool = False,
        conv_filter_heights: Optional[List[int]] = None,
        vertical_stride: int = 1,
        aggregation: str = "max",
        use_layer_norm: bool = False,
        ffn_activation: str = "relu",
    ):
        super().__init__()
        if conv_filter_heights is None:
            # what the training scripts pass
            conv_filter_heights = [1, 3, 5] if num_layers == 1 else [1, 3, 5, 7, 9]
        self.aggregation = aggregation
        self.input = nn.Sequential(nn.Linear(in_dim, d_model), activation(ffn_activation))
        self.blocks = nn.ModuleList(
            LinformerTransformerBlock(d_model, d_ff, num_heads, proj_dim, seq_len, cluster_E, cluster_F,
                                      share_EF, convolution, conv_filter_heights, vertical_stride,
                                      use_layer_norm, ffn_activation)
            for _ in range(num_layers)
        )
        head = []
        for _ in range(max(1, num_layers - 1)):
            head += [nn.Linear(d_model, d_model), activation(ffn_activation)]
        head.append(nn.Linear(d_model, num_classes))
        self.head = nn.Sequential(*head)

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None,
                coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = full_mask(tokens)
        x = zero_pad(self.input(tokens), mask)
        for blk in self.blocks:
            x = zero_pad(blk(x, mask), mask)
        return self.head(pool(x, mask, self.aggregation))
