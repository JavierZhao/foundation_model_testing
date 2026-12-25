"""Build tests/golden/*.npz for tests/test_reference_parity.py from the ORIGINAL TensorFlow/Keras
models (SAL-T4HEP and PHAT-JeT repos). Needs TensorFlow; the tests themselves do not.

Run (from the repo root; the two reference repos are expected next to it, or pass their paths):

    CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1 \
        python scripts/make_parity_golden.py [--salt-dir ../SAL-T4HEP] [--phat-dir ../PHAT-JeT] \
                                             [--out tests/golden] [--deviations FILE.npz]

Written with Python 3.10, tensorflow 2.22.0 (CPU), keras 3.12.4, numpy 2.2.6; reference commits
SAL-T4HEP 15ea103, PHAT-JeT 28f4e59. The versions and commits actually used are stored in every
file ("meta"). PYTHONDONTWRITEBYTECODE keeps Python from writing __pycache__ into the reference
repos. This script imports neither torch nor the PyTorch ports: every reference tensor comes from
a TensorFlow forward pass of the original code.

What one golden file holds (tiny models, few tokens). To keep the files small every tensor sits in
one float32 vector "data"; meta["index"] maps a name to (offset, shape). The names:
    sd/<key>            the port's state_dict, filled from the TF variables. Weights go ONE way,
                        TF -> PyTorch, layer by layer (see Export): Dense kernel (in, out) ->
                        nn.Linear.weight (out, in); Conv2D kernel (kh, kw, in/groups, out) ->
                        nn.Conv2d.weight (out, in/groups, kh, kw); LayerNorm gamma/beta -> weight/bias;
                        BatchNorm gamma/beta/moving_mean/moving_variance -> weight/bias/running_*.
    in/<set>/x, mask    inputs: tokens (B, N, 3) = (pt, eta, phi) and, for padded sets, the mask
                        (True = real token). Padded slots of x hold garbage on purpose.
    ref/<set>/<path>    TF reference for the output of the port submodule <path> (e.g. "blocks.0"),
                        and ref/<set>/logits for the model output. NaN = not comparable there
                        (a padded slot).
    after/<set>/<key>   BatchNorm running statistics after one training-mode forward (JEDI).
    meta                JSON: port class + kwargs, TF file + builder, per-set description, versions,
                        commits, seed, index.

Shims (the reference repos are never edited):
  S1  Weights: Keras starts biases / norm parameters / BatchNorm statistics at 0 or 1; all of them
      are overwritten with seeded random values after the build so a wrong transfer cannot hide.
  S2  Logits: the TF models end in softmax and the ports return logits. The reference logits are
      (input of the last Dense) @ kernel + bias, taken from the TF model; softmax of them is
      asserted to equal the model's own output.
  S3  PHAT-JeT / sliding window: Keras 3 cannot trace build_phat_jet_classifier /
      build_ptv3_jet_classifier as functional models (PatchedAttention / PatchMessageBroadcast
      use `if pad_len > 0` on a symbolic tensor). EagerBuilder runs the builder's own code object
      eagerly on a concrete batch: inside the builder `layers.Input(...)` returns the batch,
      `Model(inputs, outputs)` returns the outputs, and the layers the builder creates are kept
      and reused on later calls. No layer code is changed and the wiring is the builder's.
  S4  sw_noshift only: build_ptv3_jet_classifier hard-codes use_shifted_windows=True; the keyword
      is overridden to False when the builder creates PTv3LogLinearBlock (the class supports it).
  S5  JEDI-Linear: num_particles=None is passed to the builders so one model accepts any N.
  S6  Two `models` packages: PHAT-JeT is put on sys.path (its Linformer.py imports
      models.PHAT_JeT); the SAL-T4HEP files and SlidingWindow.py are loaded by file path.
  S7  "partial" sets only: the patch_size / window_size attribute of the original attention layer
      is set to the number of real tokens of the patch / window for that call, so the original
      adds no zero tokens; patch messages are put together from the original sublayers.

Padded sets ("pad"): the originals have no padding mask, so the reference is the original run on
what it shares with the port:
  * JEDI-Linear, PHAT-JeT, sw_noshift: the original run on each event's real tokens only (the
    padded slots removed). For PHAT-JeT / sliding window this is only equivalent when the padding
    is patch / window / stride aligned at every stage, which the pad sets are.
  * Linformer / SAL-T (fixed seq_len, cannot be truncated): the original LAYERS composed with the
    port's documented masking, done here in numpy: padded rows set to 0 after the input Dense and
    after every block, pooling over real tokens only (linformer_masked). This is layer parity
    under the port's masking, not parity with the original model on padded input.
Set "zeropad" (every model): the pad batch with zeros in the padded slots and NO mask, which is how
the originals' own pipelines feed padded jets (zero padding in SAL-T4HEP/scripts/process_qg.py,
training "without using masks"). Reference = the original model, unchanged.
Set "ragged" (PHAT-JeT, sliding window; N % patch_size != 0): the port masks the tail padding the
original lets take part, so only the input embedding and the first GMP are comparable.
Set "partial" (PHAT-JeT, sliding window): patches / windows that are only partly real, which is
what real events look like and what the original model cannot be run on. Layer parity under the
port's masking for the first block's attention and patch-message layers: in/partial/x is the
LAYER input (B, T, d_model) and the reference is the original layer applied to the real tokens
of each patch / window alone (hier_partial; shim S7).

--deviations FILE.npz additionally stores what the original gives where the port deviates on
purpose (not part of the tests; used to put numbers on the deviations).
"""
import argparse
import functools
import importlib.util
import json
import os
import subprocess
import sys
import types
import zlib

import numpy as np
import tensorflow as tf
import keras

SEED = 20261225
B, C = 3, 5  # events per input set, classes
ZEROPAD = ("the pad batch with zeros in the padded slots and NO mask, as the originals' own pipelines feed padded "
           "jets; reference = the original model")


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_head(path):
    return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def randomize(variables, rng):
    """S1. Kernels (ndim >= 2) keep their random Glorot init."""
    for v in variables:
        a = v.numpy()
        if "moving_variance" in v.name:
            v.assign(rng.uniform(0.5, 2.0, a.shape).astype("float32"))
        elif a.ndim == 1:  # bias, beta, gamma, moving_mean, DynamicTanh alpha / beta
            v.assign((a + rng.normal(0, 0.3, a.shape)).astype("float32"))
    for v in variables:
        a = v.numpy()
        assert not np.all(a == 0) and not np.all(a == 1), f"{v.path} still at its trivial init"


class Export:
    """The port's state_dict, filled layer by layer from TF variables (TF -> PyTorch)."""

    def __init__(self):
        self.sd, self.used = {}, set()

    def put(self, key, var, transform=None):
        a = var.numpy()
        self.sd[key] = np.ascontiguousarray(transform(a) if transform else a, dtype=np.float32)
        self.used.add(id(var))

    def matrix(self, key, var):  # x @ W with W (in, out)  ->  nn.Linear(bias=False).weight (out, in)
        self.put(key + ".weight", var, lambda a: a.T)

    def dense(self, key, layer):  # Dense kernel (in, out)  ->  nn.Linear.weight (out, in)
        self.put(key + ".weight", layer.kernel, lambda a: a.T)
        self.put(key + ".bias", layer.bias)

    def conv(self, key, layer):  # Conv2D kernel (kh, kw, in/groups, out) -> (out, in/groups, kh, kw)
        self.put(key + ".weight", layer.kernel, lambda a: a.transpose(3, 2, 0, 1))
        self.put(key + ".bias", layer.bias)

    def ln(self, key, layer):
        self.put(key + ".weight", layer.gamma)
        self.put(key + ".bias", layer.beta)

    def bn(self, key, layer):
        self.ln(key, layer)
        self.put(key + ".running_mean", layer.moving_mean)
        self.put(key + ".running_var", layer.moving_variance)

    def finish(self, variables):
        """Every TF variable was transferred exactly once."""
        missed = [v.path for v in variables if id(v) not in self.used]
        assert not missed and len(self.used) == len(variables), missed
        assert sum(a.size for a in self.sd.values()) == sum(int(np.prod(v.shape)) for v in variables)
        return {f"sd/{k}": a for k, a in self.sd.items()}


def nan_rows(a, keep):
    """Copy of a (B, N, D) with NaN where keep (B, N) is False."""
    return np.where(keep[..., None], a, np.nan).astype("float32")


def check_logits(logits):
    """The comparison must not be vacuous: logits of order 1 and different across classes / events."""
    assert np.isfinite(logits).all() and np.abs(logits).max() < 50, logits
    assert logits.std(-1).min() > 0.02 and logits.std(0).max() > 0.01, logits


# ----------------------------------------------------------------------------- functional models

def taps_model(model, stage_layers):
    """S2. One call returns the outputs of ``stage_layers``, the input of the last (softmax)
    Dense and the model output."""
    return keras.Model(model.input, [l.output for l in stage_layers] + [model.layers[-1].input, model.output])


def run_taps(taps, model, paths, x, training=False):
    outs = [o.numpy() for o in taps(x, training=training)]
    last = model.layers[-1]
    logits = outs[-2] @ last.kernel.numpy() + last.bias.numpy()
    assert np.allclose(softmax(logits), outs[-1], atol=1e-6)
    ref = dict(zip(paths, outs[:-2]))
    ref["logits"] = logits
    return ref


def linformer_layers(model):
    blocks = [l for l in model.layers if type(l).__name__ == "LinformerTransformerBlock"]
    dense = [l for l in model.layers if isinstance(l, keras.layers.Dense)]
    return dense[0], blocks, dense[1:]


def linformer_export(model, kw):
    dense0, blocks, head = linformer_layers(model)
    ex = Export()
    ex.dense("input.0", dense0)
    for i, tb in enumerate(blocks):
        p, ta = f"blocks.{i}", tb.attn
        ex.matrix(f"{p}.attn.wq", ta.wq)
        ex.matrix(f"{p}.attn.wk", ta.wk)
        ex.matrix(f"{p}.attn.wv", ta.wv)
        # E / F (heads, seq_len, proj_dim) and the cluster weights (heads, proj_dim, chunk): same layout
        ex.put(f"{p}.attn.cluster_E_W" if kw.get("cluster_E") else f"{p}.attn.E",
               ta.cluster_E_W if kw.get("cluster_E") else ta.E)
        if not kw.get("share_EF"):
            ex.put(f"{p}.attn.cluster_F_W" if kw.get("cluster_F") else f"{p}.attn.F",
                   ta.cluster_F_W if kw.get("cluster_F") else ta.F)
        if kw.get("convolution"):
            for j, conv in enumerate(ta.attn_conv.conv_layers):
                ex.conv(f"{p}.attn.attn_conv.convs.{j}", conv)
        ex.dense(f"{p}.attn.dense", ta.dense)
        if kw.get("use_layer_norm"):
            ex.ln(f"{p}.norm1", tb.norm1)
            ex.ln(f"{p}.norm2", tb.norm2)
        else:
            for n in ("act1", "act2"):
                ex.put(f"{p}.{n}.alpha", getattr(tb, n).alpha)
                ex.put(f"{p}.{n}.beta", getattr(tb, n).beta)
        ex.dense(f"{p}.ffn.0", tb.ffn.layers[0])
        ex.dense(f"{p}.ffn.2", tb.ffn.layers[1])
    for i, d in enumerate(head):  # port head: [Linear, act] * k + [Linear]
        ex.dense(f"head.{2 * i}", d)
    return ex.finish(model.weights)


def linformer_masked(model, x, mask, aggregation):
    """Original layers + the port's masking in numpy (see module docstring, 'Padded sets')."""
    dense0, blocks, head = linformer_layers(model)
    m = mask[..., None]
    ref = {}
    h = dense0(x).numpy()
    ref["input"] = nan_rows(h, mask)
    h = h * m
    for i, blk in enumerate(blocks):
        if i == 0:
            ref["blocks.0.attn"] = nan_rows(blk.attn(h).numpy(), mask)
        h = blk(h).numpy()
        ref[f"blocks.{i}"] = nan_rows(h, mask)
        h = h * m
    if aggregation == "max":
        pooled = np.where(m, h, -np.inf).max(1)
    else:
        pooled = (h * m).sum(1) / m.sum(1)
    for d in head[:-1]:
        pooled = d(pooled).numpy()
    ref["logits"] = pooled @ head[-1].kernel.numpy() + head[-1].bias.numpy()
    return ref


def case_linformer(rng, builder, tf_kw, port_cls, port_kw, dev):
    N = tf_kw["num_particles"]
    model = builder(**tf_kw)
    randomize(model.weights, rng)
    arrays = linformer_export(model, tf_kw)
    dense0, blocks, _ = linformer_layers(model)
    taps = taps_model(model, [dense0] + blocks)
    paths = ["input"] + [f"blocks.{i}" for i in range(len(blocks))]
    sets = {}

    def original(x):
        ref = run_taps(taps, model, paths, x)
        attn = blocks[0].attn(ref["input"]).numpy()
        return {"input": ref.pop("input"), "blocks.0.attn": attn, **ref}  # forward order

    x = rng.normal(size=(B, N, 3)).astype("float32")
    ref = original(x)
    check_logits(ref["logits"])
    sets["full"] = (x, None, ref, f"all {N} tokens real (N == seq_len, N % proj_dim = {N % tf_kw['proj_dim']}); "
                                  "reference = the original model")

    # padding as the tokenizer makes it: in the middle of the sequence, not chunk aligned
    mask = np.ones((B, N), bool)
    mask[1, [3, 4, 7, 8]] = False
    mask[2, 2:] = False
    xz = rng.normal(size=(B, N, 3)).astype("float32") * mask[..., None]
    ref = linformer_masked(model, xz, mask, tf_kw.get("aggregation", "max"))
    check_logits(ref["logits"])
    xp = np.where(mask[..., None], xz, rng.normal(0, 5, xz.shape)).astype("float32")
    sets["pad"] = (xp, mask, ref, "real tokens per event 10 / 6 (padding mid-sequence) / 2; reference = original "
                                  "layers + the port's masking in numpy (layer parity, not the original model)")
    sets["zeropad"] = (xz, None, original(xz), ZEROPAD)
    dev["pad_unmasked"] = dict(x=xp, mask=mask, logits=sets["zeropad"][2]["logits"],
                               note="original model on the zero-padded batch, no mask")
    return arrays, sets, dict(cls=port_cls, kwargs=dict(in_dim=3, num_classes=C, seq_len=N, **port_kw))


def jedi_export(model, variant):
    get = {l.name: l for l in model.layers}
    ex = Export()

    def gi(key, layer):
        ex.dense(f"{key}.dense1", layer.dense1)  # on the global mean
        ex.dense(f"{key}.dense2", layer.dense2)  # per particle
        ex.bn(f"{key}.norm", layer.norm)

    if variant == "classifier":
        ex.dense("input.0", get["input_embedding"])
        ex.bn("input_norm", get["input_norm"])
        blocks = [l for l in model.layers if type(l).__name__ == "JEDILinearBlock"]
        for i, tb in enumerate(blocks):
            gi(f"blocks.{i}.global_interaction", tb.global_interaction)
            cm = tb.channel_mixing
            ex.dense(f"blocks.{i}.channel_mixing.dense1", cm.dense1)
            ex.dense(f"blocks.{i}.channel_mixing.dense2", cm.dense2)
            ex.bn(f"blocks.{i}.channel_mixing.norm", cm.norm)
        stages = [(get["input_embedding"], "input"), (get["input_norm"], "input_norm")]
        stages += [(tb, f"blocks.{i}") for i, tb in enumerate(blocks)]
    else:
        ex.dense("input.0", get["input_projection"])
        gi("global_interaction", get["global_interaction"])
        stages = [(get["input_projection"], "input"), (get["global_interaction"], "global_interaction")]
    i = 0
    while f"head_dense_{i}" in get:  # port head (dropout 0): [Linear, ReLU] * k + [Linear]
        ex.dense(f"head.{2 * i}", get[f"head_dense_{i}"])
        i += 1
    ex.dense(f"head.{2 * i}", get["output"])
    return ex, stages


def case_jedi(rng, builder, tf_kw, port_kw, dev):
    variant = port_kw["variant"]
    model = builder(num_particles=None, feature_dim=3, output_dim=C, **tf_kw)  # S5
    randomize(model.weights, rng)
    ex, stages = jedi_export(model, variant)
    arrays = ex.finish(model.weights)  # before any training-mode call (it updates the BN statistics)
    taps = taps_model(model, [l for l, _ in stages])
    paths = [p for _, p in stages]
    N, sets = 9, {}

    x = rng.normal(size=(B, N, 3)).astype("float32")
    ref = run_taps(taps, model, paths, x)
    check_logits(ref["logits"])
    sets["full"] = (x, None, ref, f"all {N} tokens real; reference = the original model")

    mask = np.ones((B, N), bool)
    mask[1, [0, 3, 4, 7]] = False
    mask[2] = False
    mask[2, 5] = True
    xr = rng.normal(size=(B, N, 3)).astype("float32")
    ref = {}
    for b in range(B):
        idx = np.flatnonzero(mask[b])
        for p, a in run_taps(taps, model, paths, xr[b:b + 1, idx]).items():
            if p == "logits":
                ref.setdefault(p, np.zeros((B, C), "float32"))[b] = a[0]
            else:
                ref.setdefault(p, np.full((B, N, a.shape[-1]), np.nan, "float32"))[b, idx] = a[0]
    check_logits(ref["logits"])
    xp = np.where(mask[..., None], xr, rng.normal(0, 5, xr.shape)).astype("float32")
    sets["pad"] = (xp, mask, ref, "real tokens per event 9 / 5 (scattered) / 1; reference = the original model "
                                  "on each event's real tokens only")
    xz = xr * mask[..., None]
    sets["zeropad"] = (xz, None, run_taps(taps, model, paths, xz), ZEROPAD)
    dev["pad_unmasked"] = dict(x=xp, mask=mask, logits=sets["zeropad"][2]["logits"],
                               note="original model on the zero-padded batch, no mask (inference)")

    # LAST: one training-mode forward (batch statistics; updates the moving statistics in place)
    x = rng.normal(size=(B, N, 3)).astype("float32")
    ref = run_taps(taps, model, paths, x, training=True)
    moved = jedi_export(model, variant)[0].sd
    after = {k: moved[k] for k in moved if k.endswith((".running_mean", ".running_var"))}
    assert after and not any(np.allclose(a, ex.sd[k]) for k, a in after.items())
    sets["train"] = (x, None, ref, f"training mode (BatchNorm batch statistics), all {N} tokens real; also the "
                                   "running statistics after this one forward", after)
    return arrays, sets, dict(cls="JEDILinear", kwargs=dict(in_dim=3, num_classes=C, **port_kw))


# ----------------------------------------------------------------- PHAT-JeT / sliding window (S3)

class EagerBuilder:
    """S3: run an original functional builder eagerly. Stands in for ``layers`` inside the builder
    only (the layer classes keep the real one)."""

    def __init__(self, module, builder, block_cls, force=None):
        g = dict(vars(module))
        g["layers"] = self
        g["Model"] = lambda inputs, outputs: outputs
        for cls in (block_cls, "GeometricPooling"):
            g[cls] = functools.partial(self._layer, getattr(module, cls))
        fn = getattr(module, builder)
        self.fn = types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__)
        self.block_cls, self.force = getattr(module, block_cls), force or {}
        self.made, self.calls, self.kw = [], [], None

    def Input(self, shape, name=None):
        return self.x

    def Dense(self, *a, **kw):
        return self._layer(keras.layers.Dense, *a, **kw)

    def Dropout(self, *a, **kw):
        return self._layer(keras.layers.Dropout, *a, **kw)

    def _layer(self, cls, *a, **kw):
        if self.replay:
            layer = self.made[self.i]
            assert type(layer) is cls
        else:
            if cls is self.block_cls:
                kw.update(self.force)  # S4
            layer = cls(*a, **kw)
            self.made.append(layer)
        self.i += 1

        def call(inp):
            out = layer(inp)
            self.calls.append((layer, inp, out))
            return out
        return call

    def __call__(self, x, **kw):
        """Returns the builder's output (class probabilities) for the batch x; ``self.calls`` then
        holds (layer, input, output) of every layer the builder applied, in order."""
        assert self.kw in (None, kw)
        self.kw, self.x, self.replay, self.i, self.calls = kw, tf.constant(x), bool(self.made), 0, []
        out = self.fn(**kw).numpy()
        assert self.i == len(self.made)
        return out

    def variables(self):
        return [v for layer in self.made for v in layer.weights]


def hier_refs(eb, x, kw):
    """Reference tensors of one eager run, keyed by the port's submodule paths."""
    prob = eb(x, **kw)
    calls = iter(eb.calls)
    ref = {"input": next(calls)[2].numpy()}
    for i, n in enumerate(kw["enc_layers"]):
        for j in range(n):
            blk, (xin, cin), out = next(calls)
            if i == 0 and j == 0 and kw["use_cpe"]:
                cpe = blk.cpe if hasattr(blk, "cpe") else blk.cpe_layer
                ref["stages.0.0.cpe"] = cpe(xin, cin[..., 0], cin[..., 1]).numpy()
            ref[f"stages.{i}.{j}"] = out[0].numpy()
        if i < len(kw["enc_layers"]) - 1:
            out = next(calls)[2]
            ref[f"downs.{i}"] = (out[0] if kw["use_pool"] else out).numpy()
    next(calls), next(calls)  # head Dense, Dropout
    last, pen, out = next(calls)
    logits = pen.numpy() @ last.kernel.numpy() + last.bias.numpy()  # S2
    assert np.allclose(softmax(logits), prob, atol=1e-6) and np.array_equal(out.numpy(), prob)
    ref["logits"] = logits
    return ref


def hier_export(eb, kw, kind):
    calls = iter(eb.calls)
    ex = Export()

    def mha(key, layer):
        for n in ("wq", "wk", "wv", "wo"):
            ex.dense(f"{key}.{n}", getattr(layer, n))

    ex.dense("input.0", next(calls)[0])
    for i, n in enumerate(kw["enc_layers"]):
        for j in range(n):
            tb, p = next(calls)[0], f"stages.{i}.{j}"
            if kw["use_cpe"]:
                cpe = tb.cpe if kind == "phat" else tb.cpe_layer
                ex.conv(f"{p}.cpe.conv2d", cpe.conv2d)  # depthwise: (k, k, 1, C) -> (C, 1, k, k)
                ex.dense(f"{p}.cpe.pointwise", cpe.pointwise)
                ex.ln(f"{p}.cpe.norm", cpe.norm)
            ex.ln(f"{p}.norm1", tb.norm1)
            ex.ln(f"{p}.norm2", tb.norm2)
            mha(f"{p}.attn.mha" if kind == "phat" else f"{p}.attn", tb.attn)
            if kw["use_patch_messages"]:
                tm = tb.patch_msg
                if kw["patch_tokenizer_mode"] == "flatten_dense":
                    ex.dense(f"{p}.patch_msg.tokenizer.flat_dense", tm.tokenizer.flat_dense)
                if kw["patch_tokenizer_mode"] == "learned_pool":
                    ex.dense(f"{p}.patch_msg.tokenizer.pool_logits", tm.tokenizer.pool_logits)
                mha(f"{p}.patch_msg.patch_attn", tm.patch_attn)
                if kw["message_proj"]:
                    ex.dense(f"{p}.patch_msg.proj", tm.proj)
                if kw["message_gated"]:
                    ex.dense(f"{p}.patch_msg.gate_dense", tm.gate_dense)
            ex.dense(f"{p}.ffn.0", tb.ffn.layers[0])
            ex.dense(f"{p}.ffn.3", tb.ffn.layers[2])
        if i < len(kw["enc_layers"]) - 1:
            down = next(calls)[0]
            if kw["use_pool"]:
                ex.dense(f"downs.{i}.proj", down.proj)
                ex.ln(f"downs.{i}.norm", down.norm)
            else:
                ex.dense(f"downs.{i}", down)
    ex.dense("head.0", next(calls)[0])
    next(calls)  # Dropout
    ex.dense("head.3", next(calls)[0])
    return ex.finish(eb.variables())


def jets(rng, n_events, N):
    """(pt, eta, phi) with (eta, phi) in a 0.8 x 0.8 window: several occupied grid cells, neighbours
    within the conv kernel, and tokens 0 and 1 of every event in the same cell."""
    x = np.stack([rng.exponential(1.0, (n_events, N)), rng.uniform(-0.4, 0.4, (n_events, N)),
                  rng.uniform(-0.4, 0.4, (n_events, N))], -1)
    x[:, 1, 1:] = x[:, 0, 1:] + 0.0005
    return x.astype("float32")


def hier_truncated(eb, kw, xr, mask):
    """Original model on each event's real tokens only, put back at the port's positions: the
    slots of the real tokens before the first pooling, the first rows after it (the port's
    GeometricPooling sorts padded tokens last)."""
    Bn, N = mask.shape
    ref = {}
    for b in range(Bn):
        idx = np.flatnonzero(mask[b])
        pooled, n_port = False, N
        for p, a in hier_refs(eb, xr[b:b + 1, idx], kw).items():
            if p == "logits":
                ref.setdefault(p, np.zeros((Bn, C), "float32"))[b] = a[0]
                continue
            if p.startswith("downs.") and kw["use_pool"]:
                pooled, stride = True, kw["enc_strides"][int(p.split(".")[1])]
                n_port = -(-n_port // stride)
            rows = np.arange(a.shape[1]) if pooled else idx
            ref.setdefault(p, np.full((Bn, n_port, a.shape[-1]), np.nan, "float32"))[b, rows] = a[0]
    return ref


def hier_partial(rng, eb, kw, kind):
    """Set "partial" (see module docstring): first block's attention and patch messages on a layer
    input with partly padded patches / windows, a fully padded patch and a ragged tail (T = 10)."""
    blk = eb.calls[1][0]
    D, P, T = kw["enc_dims"][0], kw["enc_patch_sizes"][0], 10
    W = kw["enc_window_sizes"][0] if kind == "sw" else P
    mask = np.array([[1] * T, [1, 1, 0, 1, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1, 1, 0, 0, 0]], bool)
    x = rng.normal(size=(B, T, D)).astype("float32")
    no_coords = lambda n: np.zeros((1, n, 2), "float32")  # the layers take coords but do not use them
    attn, msg = np.full((B, T, D), np.nan, "float32"), np.full((B, T, D), np.nan, "float32")
    tm = blk.patch_msg
    for b in range(B):
        for s in range(0, T, W):  # attention among the real tokens of one patch / window
            idx = s + np.flatnonzero(mask[b, s:s + W])
            if len(idx) and kind == "phat":
                blk.attn.patch_size = len(idx)  # S7
                attn[b, idx] = blk.attn(x[b:b + 1, idx], no_coords(len(idx))).numpy()[0]
                blk.attn.patch_size = P
            elif len(idx):
                blk.attn.window_size = len(idx)  # S7
                attn[b, idx] = blk.attn(x[b:b + 1, idx]).numpy()[0]
                blk.attn.window_size = W
        # patch messages: one token per patch with a real token (from its real tokens only; for
        # flatten_dense the port zero-fills the padded slots), attention among those patch tokens
        tokens, members = [], []
        for s in range(0, T, P):
            idx = s + np.flatnonzero(mask[b, s:s + P])
            if len(idx) == 0:
                continue
            if kw["patch_tokenizer_mode"] == "flatten_dense":
                patch = np.zeros((1, 1, P, D), "float32")
                patch[0, 0, idx - s] = x[b, idx]
            else:
                patch = x[b, idx][None, None]
            tokens.append(tm.tokenizer(patch).numpy()[0, 0])
            members.append(idx)
        out = tm.patch_attn(np.stack(tokens)[None], no_coords(len(tokens)))
        out = (tm.proj(out) if tm.proj is not None else out).numpy()[0]
        for i, idx in enumerate(members):
            gate = 1.0 if tm.gate_dense is None else 1.0 / (1.0 + np.exp(-tm.gate_dense(x[b, idx]).numpy()))
            msg[b, idx] = out[i] * gate
    xp = np.where(mask[..., None], x, rng.normal(0, 30, x.shape)).astype("float32")
    return (xp, mask, {"stages.0.0.attn": attn, "stages.0.0.patch_msg": msg},
            "LAYER input (B, 10, d_model); real tokens per event 10 / 4 / 4 in partly padded patches / windows; "
            "reference = the original attention / patch-message layers on the real tokens of each patch / window")


def case_hier(rng, eb, kind, tf_kw, port_kw, dev, pad=True, ragged=False, N=16, pad_slots=((8, 16), (4, 8))):
    sets = {}
    x = jets(rng, B, N)
    eb(x, **tf_kw)  # creates the layers and their weights
    randomize(eb.variables(), rng)
    ref = hier_refs(eb, x, tf_kw)
    check_logits(ref["logits"])
    arrays = hier_export(eb, tf_kw, kind)
    if tf_kw["use_cpe"]:  # the grid test is not vacuous: shared cells and more than one cell per axis
        cells = np.floor((x[..., 1:] - x[..., 1:].min(1, keepdims=True)) / tf_kw["grid_size"]).astype(int)
        for b in range(B):
            uniq = {tuple(c) for c in cells[b]}
            assert len(uniq) < N and len(uniq) >= 6 and cells[b].max() >= 3, (len(uniq), cells[b].max())
    sets["full"] = (x, None, ref, f"all {N} tokens real, a multiple of the patch / window / stride of every stage; "
                                  "reference = the original builder (run eagerly)")

    # padding aligned to patches / windows / strides: none, a tail, a block in the middle. The real
    # tokens of event 1 / 2 have only positive / negative (eta, phi), so a padded slot (the port
    # zeroes its coords) would move the grid origin / extent if it were not excluded.
    (a1, b1), (a2, b2) = pad_slots
    mask = np.ones((B, N), bool)
    mask[1, a1:b1] = False
    mask[2, a2:b2] = False
    xr = jets(rng, B, N)
    xr[1, :, 1:] += 0.6
    xr[2, :, 1:] -= 0.6
    xp = np.where(mask[..., None], xr, rng.normal(0, 30, xr.shape)).astype("float32")
    desc = (f"real tokens per event {N} / {mask[1].sum()} (slots {a1}-{b1 - 1} padded) / {mask[2].sum()} "
            f"(slots {a2}-{b2 - 1} padded), patch / window / stride aligned")
    if pad:
        ref = hier_truncated(eb, tf_kw, xr, mask)
        check_logits(ref["logits"])
        sets["pad"] = (xp, mask, ref, desc + "; reference = the original builder on each event's real tokens only")
    else:
        dev["pad_truncated"] = dict(x=xp, mask=mask, logits=hier_truncated(eb, tf_kw, xr, mask)["logits"],
                                    note=desc + "; original builder on each event's real tokens only")
    xz = xr * mask[..., None]
    sets["zeropad"] = (xz, None, hier_refs(eb, xz, tf_kw), ZEROPAD)
    dev["pad_unmasked"] = dict(x=xp, mask=mask, logits=sets["zeropad"][2]["logits"],
                               note="original builder on the zero-padded batch, no mask")
    if ragged:
        x = jets(rng, B, 10)
        ref = hier_refs(eb, x, tf_kw)
        sets["ragged"] = (x, None, {k: ref[k] for k in ("input", "stages.0.0.cpe")},
                          "all 10 tokens real, 10 % patch_size != 0: only the input embedding and the first GMP "
                          "are comparable (the port masks the tail padding, the original does not)")
        dev["ragged"] = dict(x=x, logits=ref["logits"],
                             note="original builder, N = 10 not a multiple of the patch size")
    hier_refs(eb, sets["full"][0], tf_kw)  # eb.calls: the layers again, for hier_partial
    sets["partial"] = hier_partial(rng, eb, tf_kw, kind)
    cls = "PHATJeT" if kind == "phat" else "SlidingWindowPTv3"
    return arrays, sets, dict(cls=cls, kwargs=dict(in_dim=3, num_classes=C, **port_kw))


# ------------------------------------------------------------------------------------------ main

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ws = os.path.dirname(os.path.dirname(here))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--salt-dir", default=os.path.join(ws, "SAL-T4HEP"))
    ap.add_argument("--phat-dir", default=os.path.join(ws, "PHAT-JeT"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(here), "tests", "golden"))
    ap.add_argument("--deviations", default=None)
    args = ap.parse_args()

    sys.path.insert(0, args.phat_dir)  # S6
    import models.JEDI_Linear as JEDI
    import models.Linformer as PHAT_LIN
    import models.PHAT_JeT as PHAT
    SW = load_file("phat_jet_sliding_window", os.path.join(args.phat_dir, "models", "SlidingWindow.py"))
    SALT_LIN = load_file("salt_linformer", os.path.join(args.salt_dir, "models", "Linformer.py"))
    SALT_BIG = load_file("salt_linformer_big", os.path.join(args.salt_dir, "models", "LinformerBig.py"))

    lin = dict(num_particles=10, feature_dim=3, d_model=8, d_ff=12, output_dim=C, num_heads=2, proj_dim=4)
    lin_port = dict(d_model=8, d_ff=12, num_heads=2, proj_dim=4)
    salt = dict(cluster_E=True, cluster_F=True, convolution=True)
    hier = dict(output_dim=C, enc_dims=[6, 8], enc_layers=[1, 1], enc_heads=[2, 2], enc_patch_sizes=[4, 2],
                enc_strides=[2], cpe_k=8, grid_size=0.1, use_cpe=True, use_pool=True, dropout=0.0,
                aggregation="max", ffn_activation="gelu", use_patch_messages=True, patch_tokenizer_mode="mean",
                message_proj=True, message_gated=False)
    one_stage = dict(enc_dims=[6], enc_layers=[1], enc_heads=[2], enc_patch_sizes=[4])

    def port_hier(kw):
        return {k: v for k, v in kw.items() if k not in ("output_dim", "use_rpe")}

    def phat(ragged=False, **over):
        kw = dict(hier, **over)
        return lambda rng, dev: case_hier(rng, EagerBuilder(PHAT, "build_phat_jet_classifier", "PHATBlock"),
                                          "phat", kw, port_hier(kw), dev, ragged=ragged)

    def sw(shift, **over):
        kw = dict(hier, use_rpe=False, **over)
        eb = EagerBuilder(SW, "build_ptv3_jet_classifier", "PTv3LogLinearBlock",
                          force=None if shift else {"use_shifted_windows": False})
        # shifted: N = 18 -> 9 tokens, windows of 6 and 3. The odd window makes the direction of the
        # roll matter (+W//2 and -W//2 give the same windows when W is even and divides N).
        size = dict(N=18, pad_slots=((12, 18), (6, 12))) if shift else {}
        return lambda rng, dev: case_hier(rng, eb, "sw", kw, dict(port_hier(kw), use_shifted_windows=shift), dev,
                                          pad=not shift, ragged=shift, **size)

    def linformer(module, builder, port_cls, tf_over, port_over):
        return lambda rng, dev: case_linformer(rng, getattr(module, builder), dict(lin, **tf_over), port_cls,
                                               dict(lin_port, **port_over), dev)

    def jedi(builder, tf_kw, port_kw):
        return lambda rng, dev: case_jedi(rng, getattr(JEDI, builder), tf_kw, port_kw, dev)

    opts = dict(cluster_E=True, cluster_F=True, share_EF=True, convolution=True, conv_filter_heights=[2, 3],
                aggregation="mean", use_layer_norm=True, ffn_activation="gelu", proj_dim=6)
    cases = {
        # name: (original file, builder, case function)
        "salt_1layer": ("SAL-T4HEP/models/Linformer.py", "build_linformer_transformer_classifier", linformer(
            SALT_LIN, "build_linformer_transformer_classifier", "SALT",
            dict(salt, conv_filter_heights=[1, 3, 5]), dict(num_layers=1))),
        "salt_2layer": ("SAL-T4HEP/models/LinformerBig.py", "build_linformer_transformer_classifier_big", linformer(
            SALT_BIG, "build_linformer_transformer_classifier_big", "SALT",
            dict(salt, conv_filter_heights=[1, 3, 5, 7, 9], num_layers=2), dict(num_layers=2))),
        "linformer_2layer": ("SAL-T4HEP/models/LinformerBig.py", "build_linformer_transformer_classifier_big",
                             linformer(SALT_BIG, "build_linformer_transformer_classifier_big", "LinformerClassifier",
                                       dict(num_layers=2), dict(num_layers=2))),
        "linformer_mixed": ("SAL-T4HEP/models/Linformer.py", "build_linformer_transformer_classifier", linformer(
            SALT_LIN, "build_linformer_transformer_classifier", "LinformerClassifier",
            dict(cluster_E=True), dict(cluster_E=True, num_layers=1))),
        "linformer_phat_opts": ("PHAT-JeT/models/Linformer.py", "build_linformer_transformer_classifier", linformer(
            PHAT_LIN, "build_linformer_transformer_classifier", "SALT", opts,
            dict({k: v for k, v in opts.items() if k not in ("cluster_E", "cluster_F", "convolution")}, num_layers=1))),
        "jedi_classifier": ("PHAT-JeT/models/JEDI_Linear.py", "build_jedi_linear_classifier", jedi(
            "build_jedi_linear_classifier",
            dict(embedding_dim=8, num_blocks=2, channel_hidden=16, aggregation="mean", dropout_rate=0.0,
                 head_hidden_dims=[8, 6]),
            dict(variant="classifier", embedding_dim=8, num_blocks=2, channel_hidden=16, aggregation="mean",
                 dropout=0.0, head_hidden_dims=[8, 6]))),
        "jedi_max": ("PHAT-JeT/models/JEDI_Linear.py", "build_jedi_linear_classifier", jedi(
            "build_jedi_linear_classifier",
            dict(embedding_dim=8, num_blocks=1, channel_hidden=None, aggregation="max", dropout_rate=0.0,
                 head_hidden_dims=[8]),
            dict(variant="classifier", embedding_dim=8, num_blocks=1, channel_hidden=None, aggregation="max",
                 dropout=0.0, head_hidden_dims=[8]))),
        "jedi_matched": ("PHAT-JeT/models/JEDI_Linear.py", "build_jedi_linear_matched", jedi(
            "build_jedi_linear_matched", dict(latent_dim=8), dict(variant="matched", latent_dim=8))),
        "phat": ("PHAT-JeT/models/PHAT_JeT.py", "build_phat_jet_classifier", phat(ragged=True, enc_layers=[1, 2])),
        "phat_nopool": ("PHAT-JeT/models/PHAT_JeT.py", "build_phat_jet_classifier", phat(
            use_pool=False, enc_patch_sizes=[4, 4], cpe_k=3, grid_size=0.05,
            patch_tokenizer_mode="learned_pool", message_gated=True, ffn_activation="relu", aggregation="mean")),
        "phat_flat": ("PHAT-JeT/models/PHAT_JeT.py", "build_phat_jet_classifier", phat(
            **one_stage, cpe_k=4, patch_tokenizer_mode="flatten_dense")),
        "phat_maxtok": ("PHAT-JeT/models/PHAT_JeT.py", "build_phat_jet_classifier", phat(
            **one_stage, use_cpe=False, patch_tokenizer_mode="max", message_proj=False)),
        "sliding_window": ("PHAT-JeT/models/SlidingWindow.py", "build_ptv3_jet_classifier", sw(
            True, enc_layers=[1, 2], enc_window_sizes=[6, 3], enc_patch_sizes=[6, 3])),
        "sw_noshift": ("PHAT-JeT/models/SlidingWindow.py", "build_ptv3_jet_classifier", sw(
            False, enc_window_sizes=[4, 2], message_gated=True)),
    }

    versions = dict(python=sys.version.split()[0], tensorflow=tf.__version__, keras=keras.__version__,
                    numpy=np.__version__, salt_commit=git_head(args.salt_dir), phat_commit=git_head(args.phat_dir))
    os.makedirs(args.out, exist_ok=True)
    deviations, total = {}, 0
    for name, (tf_file, builder, make) in cases.items():
        seed = SEED + zlib.crc32(name.encode()) % 10000
        keras.utils.set_random_seed(seed)
        dev = {}
        arrays, sets, port = make(np.random.default_rng(seed), dev)
        meta = dict(port=port, tf=dict(file=tf_file, builder=builder), seed=seed, versions=versions, sets={})
        for s, (x, mask, ref, note, *after) in sets.items():
            arrays[f"in/{s}/x"] = x
            if mask is not None:
                arrays[f"in/{s}/mask"] = mask  # stored as 0 / 1
            for p, a in ref.items():
                arrays[f"ref/{s}/{p}"] = a
            for k, a in (after[0] if after else {}).items():
                arrays[f"after/{s}/{k}"] = a
            meta["sets"][s] = dict(note=note, stages=list(ref), layers=(s == "partial"))
        meta["index"], offset = {}, 0
        for k, a in arrays.items():
            meta["index"][k] = (offset, list(a.shape))
            offset += a.size
        data = np.concatenate([np.asarray(a, "float32").ravel() for a in arrays.values()])
        path = os.path.join(args.out, f"{name}.npz")
        np.savez_compressed(path, data=data, meta=np.array(json.dumps(meta)))
        total += os.path.getsize(path)
        print(f"{name:20s} {os.path.getsize(path):6d} B  sets {list(sets)}  "
              f"{sum(k.startswith('sd/') for k in arrays)} tensors / "
              f"{sum(a.size for k, a in arrays.items() if k.startswith('sd/'))} weights")
        for s, d in dev.items():
            for k, a in d.items():
                deviations[f"{name}/{s}/{k}"] = np.array(a)
    print(f"total {total} B in {args.out}")
    if args.deviations:
        np.savez_compressed(args.deviations, **deviations)
        print("deviations ->", args.deviations)


if __name__ == "__main__":
    main()
