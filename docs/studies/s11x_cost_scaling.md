# S11x: cost scaling on real GPUs, paper figures (Version A)

**Goal.** The cost-versus-sequence-length figure for the paper: forward and forward+backward latency, peak
memory and FLOPs at N = 128 … 16,384 tokens for full attention and each efficient model, on the GPUs the
paper will cite (A100, L40/L40S), with realistic padding.

**Why it is independent.** Synthetic inputs only (`scripts/cost_harness.py`); no data, no EOS.

## What exists
`scripts/cost_harness.py` (see its `--help`) and a first RTX 3080 run in Zihan's outputs
(`cost_harness_rtx3080_2026-12-21`). Lesson from that run: with PyTorch's fused attention, full attention's
memory grows linearly in N, so the figure must state the kernel (`--sdpa-backend`) and lean on time and FLOPs.

## Steps
1. Wrap the harness in a k8s Job (one GPU, `--gpu-resource nvidia.com/a100` or the generic resource with
   `--gpu-product`), writing CSV/JSON to `/data/results/s11x/<gpu>/`.
2. Sweep: every model at matched width; N up to 16k; batch 1 and a training batch; `--valid-frac` at the real
   fractions (T2-weighted: about 0.2 to 0.35 of k = 512 is real; T2-all: about 0.7 of k = 8192, median 5,873
   candidates per event on HH_4b); both SDPA backends for the baseline.
3. Paper figure: log-log, one panel per metric, vector PDF, Arial, no chart junk (ask Zihan for the lab figure
   guide). Table of FLOPs and parameters at N = 512, 2k, 8k.
4. Log in `docs/studies/s11x.md`.

## Done when
The figure and table exist for at least A100 and one other GPU, reproducible from one command per GPU.
Plan window: Feb 8 to Mar 5 (can start earlier).
