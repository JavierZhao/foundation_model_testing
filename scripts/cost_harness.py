"""Cost scaling of the efficient backbones vs. full attention on long token sequences.

For each model (TinyTransformer full attention as baseline + the SAL-T / Linformer / PHAT-JeT /
JEDI-Linear / sliding-window ports) at matched width (d_model, heads, layers) and each sequence
length N, measures on synthetic tokens (the tokenizer is bypassed, so no data is needed):

  * forward latency (eval mode, torch.no_grad) and forward+backward latency (train mode, dropout
    0, loss = logits.sum()): warmup, then the median of --repeats timed runs
    (torch.cuda.synchronize around each run on GPU)
  * peak memory above the pre-call baseline (torch.cuda.max_memory_allocated; GPU only -- on CPU
    it is left empty, torch's CPU allocator is not visible to tracemalloc)
  * FLOPs with torch.utils.flop_counter.FlopCounterMode (forward, and forward+backward, both in
    train mode so nn.TransformerEncoder's inference fast path cannot hide its matmuls). Only
    matmul / conv / attention kernels are counted: sort, scatter/gather, softmax, norms and
    elementwise ops are not. The counter reports 2 FLOPs per multiply-accumulate. The fused attention
    kernel (F.scaled_dot_product_attention: full attention, PHAT-JeT's patch attention) is counted
    the same on CPU and GPU (see _cpu_attention_formulas; torch alone counts 0 for it on CPU).
  * parameter count (per N: the Linformer's E/F grow with N; the TinyTransformer count excludes its
    tokenizer, which is not used here)

An OOM (or a point slower than --time-cap) is recorded and larger N are skipped for that model.

Examples:
    python scripts/cost_harness.py --out /tmp/cost --plot
    python scripts/cost_harness.py --device cpu --n-max 4096 --batch-size 1 --repeats 3 --out /tmp/cost_cpu
    python scripts/cost_harness.py --from-json /tmp/cost/cost_results.json --plot --out /tmp/cost
"""
import argparse
import csv
import gc
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.models.components.jedi_linear import JEDILinear  # noqa: E402
from src.models.components.linformer import LinformerClassifier  # noqa: E402
from src.models.components.phat_jet import PHATJeT  # noqa: E402
from src.models.components.salt import SALT  # noqa: E402
from src.models.components.sliding_window import SlidingWindowPTv3  # noqa: E402
from src.models.components.transformer import TinyTransformer  # noqa: E402

ALL_MODELS = ["tinytransformer", "linformer", "salt", "phat_jet", "sliding_window", "jedi_linear"]
LABELS = {"tinytransformer": "TinyTransformer (full attn)", "linformer": "Linformer", "salt": "SAL-T",
          "phat_jet": "PHAT-JeT", "sliding_window": "Sliding window", "jedi_linear": "JEDI-Linear"}


class TinyTransformerTokens(nn.Module):
    """TinyTransformer's encoder + masked mean + head on synthetic tokens (forward_tokens)."""

    needs_coords = False

    def __init__(self, d_model, n_heads, num_layers, d_ff, num_classes):
        super().__init__()
        dummy_fm = {"tok": {"start": 0, "end": 1, "columns": ["x"], "topk": None, "count": False}}
        self.tt = TinyTransformer(dummy_fm, d_model=d_model, n_heads=n_heads, num_layers=num_layers, d_ff=d_ff,
                                  dropout=0.0, num_classes=num_classes)
        self.tokenizer_params = sum(p.numel() for n, p in self.tt.named_parameters()
                                    if n.split(".")[0] in ("group_projections", "group_embeddings",
                                                           "event_token_proj", "type_embedding"))

    def forward(self, tokens, mask=None, coords=None):
        return self.tt.forward_tokens(tokens, mask)


def build(name, a, N):
    d, H, L, C = a.d_model, a.heads, a.layers, a.num_classes
    if name == "tinytransformer":
        return TinyTransformerTokens(d, H, L, a.ff_mult * d, C)
    if name == "linformer":
        return LinformerClassifier(d, C, seq_len=N, d_model=d, d_ff=a.ff_mult * d, num_heads=H,
                                   proj_dim=a.proj_dim, num_layers=L)
    if name == "salt":
        return SALT(d, C, seq_len=N, d_model=d, d_ff=a.ff_mult * d, num_heads=H, proj_dim=a.proj_dim,
                    num_layers=L)
    if name == "phat_jet":
        return PHATJeT(d, C, enc_dims=[d], enc_layers=[L], enc_heads=[H], enc_patch_sizes=[a.patch_size],
                       use_pool=False, grid_size=a.grid_size)
    if name == "sliding_window":
        return SlidingWindowPTv3(d, C, enc_dims=[d], enc_layers=[L], enc_heads=[H],
                                 enc_window_sizes=[a.window_size], enc_patch_sizes=[a.patch_size],
                                 use_pool=False, grid_size=a.grid_size)
    if name == "jedi_linear":
        return JEDILinear(d, C, embedding_dim=d, num_blocks=L, channel_hidden=a.ff_mult * d, dropout=0.0,
                          head_hidden_dims=[d])
    raise KeyError(name)


def n_params(m):
    total = sum(p.numel() for p in m.parameters())
    return total - getattr(m, "tokenizer_params", 0)


def synthetic(a, N, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    B, d = a.batch_size, a.d_model
    tokens = torch.randn(B, N, d, generator=g)
    eta = (torch.rand(B, N, generator=g) * 2 - 1) * 2.5        # ~robust-normalized eta range
    phi = (torch.rand(B, N, generator=g) * 2 - 1) * math.pi
    coords = torch.stack([eta, phi], -1)
    mask = torch.zeros(B, N, dtype=torch.bool)
    mask[:, : max(1, int(round(a.valid_frac * N)))] = True      # real tokens first, padding after
    return tokens.to(device), mask.to(device), coords.to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def timed(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def peak_mb(fn, device):
    if device.type != "cuda":
        return None
    sync(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    fn()
    sync(device)
    return (torch.cuda.max_memory_allocated(device) - base) / 2**20


def _cpu_attention_formulas():
    """FLOP formulas for the CPU's fused attention kernel. torch's counter has formulas for the CUDA
    kernels behind F.scaled_dot_product_attention (and their backward) but none for the CPU one
    (aten::_scaled_dot_product_flash_attention_for_cpu), which it counts as 0: full attention then
    looks linear in N on a CPU run. The same formulas apply (the argument order is the same)."""
    import torch.utils.flop_counter as fc
    ops = {"_scaled_dot_product_flash_attention_for_cpu": getattr(fc, "sdpa_flop", None),
           "_scaled_dot_product_flash_attention_for_cpu_backward": getattr(fc, "sdpa_backward_flop", None)}

    def as_is(formula):  # torch's formulas already take tensors; tell the counter not to wrap them again
        def f(*args, **kwargs):
            return formula(*args, **kwargs)
        f._get_raw = True
        return f

    return {getattr(torch.ops.aten, name): as_is(formula) for name, formula in ops.items()
            if formula is not None and hasattr(torch.ops.aten, name)}


def flops(fn):
    with FlopCounterMode(display=False, custom_mapping=_cpu_attention_formulas()) as fc:
        fn()
    return fc.get_total_flops()


def measure(name, a, N, device):
    row = {"model": name, "N": N, "batch": a.batch_size, "d_model": a.d_model, "heads": a.heads,
           "layers": a.layers, "params": None, "fwd_ms": None, "fwdbwd_ms": None, "fwd_peak_MB": None,
           "fwdbwd_peak_MB": None, "fwd_GFLOP": None, "fwdbwd_GFLOP": None, "status": "ok"}
    m = tokens = mask = coords = co = None

    def fwd():
        with torch.no_grad():
            m(tokens, mask, co)

    def fwdbwd():
        m.zero_grad(set_to_none=True)
        m(tokens, mask, co).sum().backward()

    stage = "build"
    try:
        m = build(name, a, N).to(device)
        row["params"] = n_params(m)
        tokens, mask, coords = synthetic(a, N, device)
        co = coords if getattr(m, "needs_coords", False) else None
        stage = "fwd"
        m.eval()
        t0 = time.perf_counter()
        fwd()
        sync(device)
        first = time.perf_counter() - t0
        row["fwd_ms"] = timed(fwd, device, a.warmup, a.repeats)
        row["fwd_peak_MB"] = peak_mb(fwd, device)
        stage = "fwdbwd"
        m.train()
        row["fwdbwd_ms"] = timed(fwdbwd, device, a.warmup, a.repeats)
        row["fwdbwd_peak_MB"] = peak_mb(fwdbwd, device)
        stage = "flops"
        row["fwd_GFLOP"] = flops(lambda: m(tokens, mask, co)) / 1e9
        row["fwdbwd_GFLOP"] = flops(fwdbwd) / 1e9
        if first > a.time_cap:
            row["status"] = f"slow(first fwd {first:.1f}s > time cap)"
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        row["status"] = f"OOM({stage})"
    finally:
        if m is not None:
            m.zero_grad(set_to_none=True)
        del m, tokens, mask, coords, co
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


# ---------------------------------------------------------------------------------- plotting
# Categorical slots in fixed order (one per model, never cycled); recessive chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
METRICS = [("fwd_ms", "Forward latency (ms)", "latency_fwd"),
           ("fwdbwd_ms", "Forward + backward latency (ms)", "latency_fwdbwd"),
           ("fwdbwd_peak_MB", "Peak memory, forward + backward (MB)", "memory_fwdbwd"),
           ("fwd_peak_MB", "Peak memory, forward (MB)", "memory_fwd"),
           ("fwd_GFLOP", "Forward GFLOP (matmul/conv/attention)", "flops_fwd")]


def plot(rows, meta, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in ALL_MODELS if any(r["model"] == m for r in rows)]
    paths = []
    for key, ylabel, fname in METRICS:
        pts = {m: [(r["N"], r.get(key)) for r in rows if r["model"] == m and r.get(key) is not None] for m in models}
        if not any(pts.values()):
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
        ends = []
        for i, m in enumerate(models):
            if not pts[m]:
                continue
            xs, ys = zip(*pts[m])
            ax.plot(xs, ys, color=SERIES[i], lw=2, marker=MARKERS[i], ms=5, label=LABELS[m])
            ends.append((ys[-1], xs[-1], LABELS[m]))
            ooms = [r["N"] for r in rows if r["model"] == m and r.get("status", "").startswith("OOM")]
            if ooms:  # mark where the model stopped fitting
                ax.annotate("OOM", (xs[-1], ys[-1]), xytext=(4, -10), textcoords="offset points",
                            fontsize=7, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Sequence length N (tokens)", color=INK2)
        ax.set_ylabel(ylabel, color=INK2)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_title(f"{ylabel} vs N", color=INK, fontsize=11, loc="left", pad=16)
        sub = (f"{meta['device_name']}, batch {meta['args']['batch_size']}, d_model {meta['args']['d_model']}, "
               f"{meta['args']['heads']} heads, {meta['args']['layers']} layers, valid frac {meta['args']['valid_frac']}, "
               f"SDPA {meta['args'].get('sdpa_backend', 'auto')}")
        ax.text(0, 1.01, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
        fig.tight_layout()
        p = os.path.join(out, f"cost_{fname}.png")
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--n-min", type=int, default=128)
    ap.add_argument("--n-max", type=int, default=16384)
    ap.add_argument("--n-list", type=int, nargs="+", default=None, help="explicit N values (overrides min/max)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ff-mult", type=int, default=4, help="d_ff = ff_mult * d_model (PHAT/sliding window fix 4)")
    ap.add_argument("--num-classes", type=int, default=18)
    ap.add_argument("--proj-dim", type=int, default=64, help="Linformer / SAL-T projected length")
    ap.add_argument("--patch-size", type=int, default=64, help="PHAT-JeT / sliding-window patch size")
    ap.add_argument("--window-size", type=int, default=64, help="sliding-window size")
    ap.add_argument("--grid-size", type=float, default=0.1, help="GMP grid cell (coords: eta in [-2.5,2.5], phi)")
    ap.add_argument("--valid-frac", type=float, default=1.0, help="fraction of real (unpadded) tokens")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--time-cap", type=float, default=30.0, help="s; skip larger N once a first forward exceeds it")
    ap.add_argument("--sdpa-backend", default="auto", choices=["auto", "math"],
                    help="math: force the unfused attention kernel (materializes the N x N scores, like a naive "
                         "implementation); auto lets PyTorch pick flash / memory-efficient kernels")
    ap.add_argument("--salt-conv", default="fused", choices=["fused", "reference"],
                    help="SAL-T attention-score conv: fused banded matmuls (default) or one Conv2d per height (TF form)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mem-fraction", type=float, default=0.9,
                    help="torch.cuda.set_per_process_memory_fraction (clean OOMs instead of WSL2 shared-memory spill)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--from-json", default=None, help="skip measuring; re-plot / re-export an earlier JSON")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.from_json:
        with open(a.from_json) as f:
            res = json.load(f)
        rows, meta = res["rows"], res["meta"]
    else:
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
        if device.type == "cuda":
            device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
            torch.cuda.set_per_process_memory_fraction(a.mem_fraction, device)
        ns = a.n_list or [2**k for k in range(int(math.log2(a.n_min)), int(math.log2(a.n_max)) + 1)]
        meta = {"time": datetime.now().isoformat(timespec="seconds"), "torch": torch.__version__,
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "args": vars(a),
                "notes": "FLOPs count matmul/conv/attention only; peak MB is above the pre-call baseline "
                         "(GPU only); fwd in eval+no_grad, fwdbwd in train mode with loss=logits.sum()."}
        if a.salt_conv == "reference":
            from src.models.components.linformer import AttentionConvLayer
            AttentionConvLayer.forward = AttentionConvLayer.forward_reference
        if a.sdpa_backend == "math":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            global _SDPA_CTX  # keep a reference: a collected generator would restore the backends
            _SDPA_CTX = sdpa_kernel(SDPBackend.MATH)
            _SDPA_CTX.__enter__()  # for the whole run
        rows = []
        for name in a.models:
            stop = None
            for N in ns:
                if stop:
                    rows.append({"model": name, "N": N, "batch": a.batch_size, "status": f"skipped({stop})"})
                    continue
                torch.manual_seed(0)
                r = measure(name, a, N, device)
                rows.append(r)
                print(f"{name:16s} N={N:6d} params={r['params']} fwd={r['fwd_ms']} ms fwdbwd={r['fwdbwd_ms']} ms "
                      f"peak={r['fwdbwd_peak_MB']} MB GFLOP={r['fwd_GFLOP']} [{r['status']}]", flush=True)
                if r["status"] != "ok":
                    stop = "after " + r["status"].split("(")[0]
        with open(os.path.join(a.out, "cost_results.json"), "w") as f:
            json.dump({"meta": meta, "rows": rows}, f, indent=1)

    cols = ["model", "N", "batch", "d_model", "heads", "layers", "params", "fwd_ms", "fwdbwd_ms", "fwd_peak_MB",
            "fwdbwd_peak_MB", "fwd_GFLOP", "fwdbwd_GFLOP", "status"]
    with open(os.path.join(a.out, "cost_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    print(f"wrote {a.out}/cost_results.csv and .json")
    if a.plot:
        for p in plot(rows, meta, a.out):
            print("plot:", p)


if __name__ == "__main__":
    main()
