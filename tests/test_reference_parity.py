"""Forward parity of every model with a reference implementation.

1. Ports of TensorFlow/Keras models (SAL-T, Linformer, JEDI-Linear, PHAT-JeT, sliding window):
   the reference is the ORIGINAL code (SAL-T4HEP / PHAT-JeT repos) run in TensorFlow by
   scripts/make_parity_golden.py, which stores weights, inputs and reference tensors in
   tests/golden/<case>.npz. Weights go one way, TF -> PyTorch, and are loaded with
   load_state_dict(strict=True), so every parameter and buffer of the port comes from TF. Read the
   docstring of that script for the file layout, the shims and how to regenerate.

   Compared, in forward order so that the first failure names the layer: the output of port
   submodules (forward hooks; "blocks.0", "stages.0.0.cpe", ...) and the logits. The ports take
   tokens (B, N, in_dim) from the COLLIDE-2V tokenizer; here in_dim = 3 = (pt, eta, phi), the
   originals' input, and the geometric models get coords = tokens[..., 1:3] as the originals do.

   Input sets (what the reference is, per set, is in each file's meta and in TF_CASES below):
     full    every token real. Reference = the original model.
     pad     different numbers of real tokens per event (one event full), garbage in padded
             slots. The originals have no mask, so the reference is the original on what it
             shares with the port: JEDI-Linear / PHAT-JeT / sw_noshift = the original on each
             event's real tokens only (PHAT-JeT / sliding window: padding aligned to patches,
             windows and strides); Linformer / SAL-T = the original layers composed with the
             port's masking in numpy (layer parity under that masking).
     zeropad the pad batch with zeros in the padded slots and NO mask, which is how the originals'
             own pipelines feed padded jets. Reference = the original model. So with mask=None
             the port is the original also on padded input; what differs on padded input comes
             from the mask alone.
     train   JEDI-Linear in training mode (BatchNorm batch statistics and their update), full length.
     ragged  PHAT-JeT / sliding window with N % patch_size != 0: only the input embedding and the
             first GMP are compared; after that the port masks the tail padding on purpose.
     partial PHAT-JeT / sliding window, patches / windows that are only partly real (as in real
             events): LAYER parity under the port's masking. The first block's attention and
             patch-message layers are called on a stored layer input; reference = the original
             layer on the real tokens of each patch / window alone.

   NOT covered by TF parity (the mask is the ports' addition; the originals have none):
     * the tokenizer and event token (not in the originals; naive reference below);
     * Linformer / SAL-T with a mask: only layer parity under the port's masking (set "pad");
     * the PHAT-JeT / sliding-window MODEL with a mask whose padding is not patch / window /
       stride aligned, or with N not a multiple of patch / window / stride (the port masks the
       tail padding, TF lets it take part). Of its layers, attention and patch messages are
       covered (set "partial"); GeometricPooling with a partly padded group and the GMP of a
       later stage on such input are not;
     * sliding window with shifted windows and a mask (the roll runs over all N slots, so there
       is no equivalent run of the original on the real tokens);
     * JEDI-Linear training-mode BatchNorm with a mask (statistics over real tokens only);
     * options: dropout > 0, max_grid_cells clamping, use_patch_messages=False,
       use_shifted_windows=False through the original builder (shim S4), three or more stages,
       N < seq_len for Linformer / SAL-T; and autocast / torch.compile.
   Softmax-invariant parameters cannot be checked through outputs at all (the key bias of softmax
   attention, the bias of SAL-T's attention convs, the bias of the learned_pool logits): for
   those only the strict load checks name and shape.

2. Models without a TensorFlow original (Deep Sets, TinyMLP, the tokenizer, the full-attention
   TinyTransformer): the reference is a naive implementation written here from the definition
   (numpy float64, explicit loops over events / tokens / heads, real tokens only), sharing the
   model's weights through its state_dict and using none of the model's code.

Tolerance: |port - reference| <= TOL + TOL * |reference| with TOL = 2e-5 (float32; the largest
difference observed is 2.6e-6 against TensorFlow and 3.9e-6, on values up to 83, against the
naive references). Smaller effects are not reliably detected, e.g. a LayerNorm eps of 1e-6
instead of 1e-5.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.components.deep_sets import DeepSets
from src.models.components.jedi_linear import JEDILinear
from src.models.components.linformer import LinformerClassifier
from src.models.components.mlp import TinyMLP
from src.models.components.phat_jet import PHATJeT
from src.models.components.salt import SALT
from src.models.components.sliding_window import SlidingWindowPTv3
from src.models.components.tokenizer import COLLIDE2VTokenizer
from src.models.components.transformer import TinyTransformer

GOLDEN = Path(__file__).parent / "golden"
TOL = 2e-5
PORTS = {c.__name__: c for c in (SALT, LinformerClassifier, JEDILinear, PHATJeT, SlidingWindowPTv3)}

# (golden file, input set): original TF file -> port options exercised
TF_CASES = [
    # SAL-T4HEP/models/Linformer.py: cluster_E/F + attention conv [1, 3, 5], 1 layer, DynamicTanh, max
    ("salt_1layer", "full"), ("salt_1layer", "zeropad"), ("salt_1layer", "pad"),
    # SAL-T4HEP/models/LinformerBig.py: same with 2 layers, conv [1, 3, 5, 7, 9] (configs/model/salt.yaml)
    ("salt_2layer", "full"), ("salt_2layer", "zeropad"), ("salt_2layer", "pad"),
    # LinformerBig.py, plain E / F projections, 2 layers (configs/model/linformer.yaml)
    ("linformer_2layer", "full"), ("linformer_2layer", "zeropad"), ("linformer_2layer", "pad"),
    # Linformer.py with cluster_E only (keys clustered, values through F)
    ("linformer_mixed", "full"), ("linformer_mixed", "zeropad"), ("linformer_mixed", "pad"),
    # PHAT-JeT/models/Linformer.py: share_EF, LayerNorm, gelu, mean pooling, conv heights [2, 3], proj_dim 6
    ("linformer_phat_opts", "full"), ("linformer_phat_opts", "zeropad"), ("linformer_phat_opts", "pad"),
    # PHAT-JeT/models/JEDI_Linear.py: classifier (2 blocks, mean), classifier (1 block, max), matched
    ("jedi_classifier", "full"), ("jedi_classifier", "zeropad"), ("jedi_classifier", "pad"),
    ("jedi_classifier", "train"),
    ("jedi_max", "full"), ("jedi_max", "zeropad"), ("jedi_max", "pad"), ("jedi_max", "train"),
    ("jedi_matched", "full"), ("jedi_matched", "zeropad"), ("jedi_matched", "pad"), ("jedi_matched", "train"),
    # PHAT-JeT/models/PHAT_JeT.py: 2 stages + GeometricPooling, GMP k=8, mean patch tokens (phat_jet.yaml)
    ("phat", "full"), ("phat", "zeropad"), ("phat", "pad"), ("phat", "ragged"), ("phat", "partial"),
    # use_pool=False (Dense between stages), learned_pool tokens, gated messages, relu FFN, mean pooling, GMP k=3
    ("phat_nopool", "full"), ("phat_nopool", "zeropad"), ("phat_nopool", "pad"), ("phat_nopool", "partial"),
    # 1 stage: flatten_dense patch tokens, GMP k=4 / max patch tokens, no GMP, no message projection
    ("phat_flat", "full"), ("phat_flat", "zeropad"), ("phat_flat", "pad"), ("phat_flat", "partial"),
    ("phat_maxtok", "full"), ("phat_maxtok", "zeropad"), ("phat_maxtok", "pad"), ("phat_maxtok", "partial"),
    # PHAT-JeT/models/SlidingWindow.py: 2 stages, shifted windows of 6 and 3 tokens (sliding_window.yaml)
    ("sliding_window", "full"), ("sliding_window", "zeropad"), ("sliding_window", "ragged"),
    ("sliding_window", "partial"),
    # the same without the shift (with it a masked, padded batch has no TF counterpart), gated messages
    ("sw_noshift", "full"), ("sw_noshift", "zeropad"), ("sw_noshift", "pad"), ("sw_noshift", "partial"),
]


def _golden(case):
    """(meta, {name: array}) of tests/golden/<case>.npz. A missing file is an error, not a skip."""
    with np.load(GOLDEN / f"{case}.npz") as f:
        meta, data = json.loads(str(f["meta"])), f["data"]
    arrays = {k: data[o:o + math.prod(shape)].reshape(shape) for k, (o, shape) in meta["index"].items()}
    return meta, arrays


def _assert_close(what, got, ref):
    """Compare where the reference is finite (NaN = padded slot); returns the largest difference."""
    got, ref = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    assert got.shape == ref.shape, f"{what}: shape {got.shape} != reference {ref.shape}"
    ok = np.isfinite(ref)
    assert ok.any(), f"{what}: empty reference"
    assert np.isfinite(got[ok]).all(), f"{what}: non-finite output"
    diff = np.abs(got[ok] - ref[ok])
    worst = int(diff.argmax())
    assert (diff <= TOL + TOL * np.abs(ref[ok])).all(), (
        f"{what}: max |port - reference| = {diff.max():.3e} (reference value {ref[ok][worst]:.4f}), tolerance {TOL:g}")
    return float(diff.max())


def _check_tf_case(case, set_name):
    """Load the TF weights into the port, run it on the stored input, compare every stored stage.
    Returns {stage: max abs difference}."""
    meta, arrays = _golden(case)
    model = PORTS[meta["port"]["cls"]](**meta["port"]["kwargs"])
    model.load_state_dict({k[3:]: torch.from_numpy(a.copy()) for k, a in arrays.items() if k.startswith("sd/")},
                          strict=True)
    model.train(set_name == "train")

    x = torch.from_numpy(arrays[f"in/{set_name}/x"].copy())
    mask = arrays.get(f"in/{set_name}/mask")
    mask = None if mask is None else torch.from_numpy(mask > 0.5)
    coords = x[..., 1:3] if model.needs_coords else None

    stages = meta["sets"][set_name]["stages"]  # forward order; "logits" = the model output
    got, hooks = {}, []
    if meta["sets"][set_name]["layers"]:  # layer parity: x is the input of each listed submodule
        with torch.no_grad():
            got = {path: model.get_submodule(path)(x, mask) for path in stages}
    else:
        for path in (p for p in stages if p != "logits"):
            def keep(module, args, out, path=path):
                got[path] = (out[0] if isinstance(out, tuple) else out).detach()
            hooks.append(model.get_submodule(path).register_forward_hook(keep))
        with torch.no_grad():
            got["logits"] = model(x, mask, coords)
        for h in hooks:
            h.remove()

    diffs = {p: _assert_close(f"{case}/{set_name}: {p}", got[p], arrays[f"ref/{set_name}/{p}"]) for p in stages}
    state = model.state_dict()
    for k, a in arrays.items():  # BatchNorm running statistics after the training-mode forward
        if k.startswith(f"after/{set_name}/"):
            key = k.split("/", 2)[2]
            diffs[f"after:{key}"] = _assert_close(f"{case}/{set_name}: {key} after one training step", state[key], a)
    return diffs


@pytest.mark.parametrize("case,set_name", TF_CASES)
def test_port_matches_tensorflow_original(case, set_name):
    _check_tf_case(case, set_name)


def test_every_golden_set_is_tested():
    stored = {(p.stem, s) for p in GOLDEN.glob("*.npz") for s in _golden(p.stem)[0]["sets"]}
    assert stored == set(TF_CASES)


# ----------------------------------------------------------------- naive references (numpy float64)

def _weights(model):
    return {k: v.detach().double().numpy() for k, v in model.state_dict().items()}


def _randomize_1d(model, seed):
    """Biases start at 0 and LayerNorm at (1, 0): give every 1-d parameter random values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.add_(0.3 * torch.randn(p.shape, generator=g))
    return model


def _gelu(v):
    return np.array([0.5 * t * (1.0 + math.erf(t / math.sqrt(2.0))) for t in v])


def _relu(v):
    return np.array([max(t, 0.0) for t in v])


def _softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


def _layer_norm(v, w, prefix, eps=1e-5):
    mean = v.sum() / len(v)
    var = ((v - mean) ** 2).sum() / len(v)
    return (v - mean) / math.sqrt(var + eps) * w[prefix + ".weight"] + w[prefix + ".bias"]


def _token_batch(B=4, N=7, D=5, seed=0):
    """Tokens with garbage in padded slots; events: full, padding in the middle, a tail, one real token."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[1, 2:5] = False
    mask[2, 3:] = False
    mask[3] = False
    mask[3, 4] = True
    tokens = torch.where(mask.unsqueeze(-1), torch.randn(B, N, D, generator=g), 40 * torch.randn(B, N, D, generator=g))
    return tokens, mask


def _naive_deep_sets(w, tokens, mask, aggregation, act):
    """logits = rho(pool_i phi(token_i)) over the real tokens of each event."""
    def mlp(prefix, v):
        for k in w:
            if k.startswith(prefix) and k.endswith(".weight"):
                v = act(w[k] @ v + w[k[:-len("weight")] + "bias"])
        return v

    out = []
    for toks, real in zip(tokens.double().numpy(), mask.numpy()):
        h = [mlp("phi.", t) for t, r in zip(toks, real) if r]
        pooled = []
        for how in aggregation:
            if how == "mean":
                pooled.append(sum(h) / len(h))
            elif how == "max":
                pooled.append(np.array([max(v[c] for v in h) for c in range(len(h[0]))]))
            else:
                pooled.append(sum(h))
        out.append(w["out.weight"] @ mlp("rho.", np.concatenate(pooled)) + w["out.bias"])
    return np.stack(out)


@pytest.mark.parametrize("kwargs,act", [
    (dict(phi_hidden=[8, 6], rho_hidden=[7, 5], aggregation=["mean", "max"], act="gelu", dropout=0.1), _gelu),
    (dict(phi_hidden=[8], rho_hidden=[], aggregation="sum", act="relu"), _relu),
    (dict(phi_hidden=[6, 6], rho_hidden=[4], aggregation="max", act="relu"), _relu),
])
def test_deep_sets_matches_naive_reference(kwargs, act):
    torch.manual_seed(0)
    model = _randomize_1d(DeepSets(5, 3, **kwargs), 1).eval()  # eval: dropout off
    tokens, mask = _token_batch()
    agg = [kwargs["aggregation"]] if isinstance(kwargs["aggregation"], str) else kwargs["aggregation"]
    ref = _naive_deep_sets(_weights(model), tokens, mask, agg, act)
    with torch.no_grad():
        _assert_close("deep sets, padded batch", model(tokens, mask), ref)
        full = torch.ones_like(mask)
        ref = _naive_deep_sets(_weights(model), tokens, full, agg, act)
        _assert_close("deep sets, mask=None", model(tokens, None), ref)


def test_tiny_mlp_matches_naive_reference():
    torch.manual_seed(0)
    model = _randomize_1d(TinyMLP(in_dim=9, hidden_dim=8, out_dim=3), 1).eval()
    x = torch.randn(5, 9)
    w = _weights(model)
    ref = []
    for v in x.double().numpy():
        v = _relu(w["net.0.weight"] @ v + w["net.0.bias"])
        v = _relu(w["net.2.weight"] @ v + w["net.2.bias"])
        ref.append(w["net.4.weight"] @ v + w["net.4.bias"])
    with torch.no_grad():
        _assert_close("TinyMLP", model(x), np.stack(ref))


# feature map with two padded (counted) groups, so padding sits in the middle of the sequence
K_PART, K_JET = 5, 3
FM = {
    "particles": {"start": 0, "end": 26, "topk": K_PART, "count": True, "categorical": {"Part_PID_idx": 7},
                  "columns": ["Part_PT", "Part_Eta", "Part_Phi_sin", "Part_Phi_cos", "Part_PID_idx"]},
    "jets": {"start": 26, "end": 36, "topk": K_JET, "count": True, "columns": ["Jet_PT", "Jet_Eta", "Jet_Phi"]},
    "met": {"start": 36, "end": 38, "topk": None, "count": False, "columns": ["MET_MET", "MET_Phi"]},
}
COUNT_NORM = {"particles": {"type": "minmax", "params": {"min": 0.0, "max": 5.0}},
              "jets": {"type": "minmax", "params": {"min": 0.0, "max": 3.0}}}
N_TOKENS = 1 + K_PART + K_JET + 1


def _event_batch(seed=0):
    """Flat feature vectors; (particles, jets) per event: (5, 3) = every slot real, (2, 1), (0, 0), (4, 3).
    Padded slots hold garbage (a valid PID index)."""
    g = torch.Generator().manual_seed(seed)
    counts = [(5, 3), (2, 1), (0, 0), (4, 3)]
    x = torch.zeros(len(counts), 38)
    for b, (n_part, n_jet) in enumerate(counts):
        part, jet = x[b, 0:25].view(K_PART, 5), x[b, 26:35].view(K_JET, 3)
        phi = (torch.rand(K_PART, generator=g) * 2 - 1) * math.pi
        part[:, 0] = torch.rand(K_PART, generator=g) + 0.1
        part[:, 1] = torch.randn(K_PART, generator=g)
        part[:, 2], part[:, 3] = torch.sin(phi), torch.cos(phi)
        part[:, 4] = torch.randint(1, 7, (K_PART,), generator=g).float()
        part[n_part:, :4] *= 30.0
        jet.copy_(torch.randn(K_JET, 3, generator=g))
        jet[n_jet:] *= 30.0
        x[b, 25] = n_part / (5.0 + 1e-6)  # minmax-normalized counts, as preprocessing writes them
        x[b, 35] = n_jet / (3.0 + 1e-6)
        x[b, 36:38] = torch.randn(2, generator=g)
    return x


def _naive_tokenize(w, x):
    """Per event: [event token] + the slots of every group in feature-map order (tokenizer
    docstring). Returns tokens, real flags and (eta, phi) as lists over events of lists over tokens."""
    tokens, real, coords = [], [], []
    for ev in x.double().numpy():
        counts = np.array([ev[g["end"] - 1] for g in FM.values() if g["count"]])
        toks, flags, co = [w["event_token_proj.weight"] @ counts + w["event_token_proj.bias"]], [True], [(0.0, 0.0)]
        for name, g in FM.items():
            cols, cat = g["columns"], g.get("categorical", {})
            n_real = 1
            if g["count"]:
                p = COUNT_NORM[name]["params"]
                n_real = round(ev[g["end"] - 1] * (p["max"] - p["min"] + 1e-6) + p["min"])
            for j in range(g["topk"] or 1):
                slot = dict(zip(cols, ev[g["start"] + j * len(cols):g["start"] + (j + 1) * len(cols)]))
                t = w[f"group_projections.{name}.weight"] @ np.array([slot[c] for c in cols if c not in cat])
                t = t + w[f"group_projections.{name}.bias"]
                for i, c in enumerate(cols):
                    if c in cat:
                        t = t + w[f"group_embeddings.{name}__{i}.weight"][int(round(slot[c]))]
                toks.append(t)
                flags.append(j < n_real)
                low = {c.lower(): v for c, v in slot.items()}
                eta = next((v for c, v in low.items() if c.endswith("_eta")), 0.0)
                sin = next((v for c, v in low.items() if c.endswith("_phi_sin")), None)
                cos = next((v for c, v in low.items() if c.endswith("_phi_cos")), None)
                phi = math.atan2(sin, cos) if sin is not None and cos is not None else \
                    next((v for c, v in low.items() if c.endswith("_phi")), 0.0)
                co.append((eta, phi))
        tokens.append(toks), real.append(flags), coords.append(co)
    return tokens, real, coords


def test_tokenizer_matches_naive_reference():
    torch.manual_seed(0)
    tz = _randomize_1d(COLLIDE2VTokenizer(FM, d_model=8, use_padding_mask=True, count_norm=COUNT_NORM), 1).eval()
    x = _event_batch()
    ref_tokens, ref_real, ref_coords = _naive_tokenize(_weights(tz), x)
    with torch.no_grad():
        tokens, mask = tz(x)
        coords = tz.token_coords(x)
    assert tz.num_tokens == N_TOKENS
    assert mask.tolist() == ref_real
    assert mask.sum(1).tolist() == [10, 5, 2, 9]  # event token + particles + jets + met
    _assert_close("tokens", tokens, np.array(ref_tokens))
    _assert_close("coords", coords, np.array(ref_coords))


def _naive_transformer(w, tokens, n_heads, num_layers):
    """input LayerNorm -> post-norm encoder layers (self-attention, relu FFN) -> mean over the
    tokens -> LayerNorm -> Linear, for ONE event given as a list of token vectors."""
    t = [_layer_norm(v, w, "input_norm") for v in tokens]
    d = len(t[0])
    dh = d // n_heads
    for layer in range(num_layers):
        p = f"encoder.layers.{layer}."
        w_in, b_in = w[p + "self_attn.in_proj_weight"], w[p + "self_attn.in_proj_bias"]  # rows: q, k, v
        q = [w_in[:d] @ v + b_in[:d] for v in t]
        k = [w_in[d:2 * d] @ v + b_in[d:2 * d] for v in t]
        val = [w_in[2 * d:] @ v + b_in[2 * d:] for v in t]
        attn = []
        for i in range(len(t)):
            heads = []
            for h in range(n_heads):
                s = slice(h * dh, (h + 1) * dh)
                a = _softmax(np.array([q[i][s] @ k[j][s] / math.sqrt(dh) for j in range(len(t))]))
                heads.append(sum(a[j] * val[j][s] for j in range(len(t))))
            attn.append(w[p + "self_attn.out_proj.weight"] @ np.concatenate(heads) + w[p + "self_attn.out_proj.bias"])
        t = [_layer_norm(v + a, w, p + "norm1") for v, a in zip(t, attn)]
        hidden = [_relu(w[p + "linear1.weight"] @ v + w[p + "linear1.bias"]) for v in t]
        ff = [w[p + "linear2.weight"] @ h + w[p + "linear2.bias"] for h in hidden]
        t = [_layer_norm(v + f, w, p + "norm2") for v, f in zip(t, ff)]
    pooled = sum(t) / len(t)
    return w["cls_head.1.weight"] @ _layer_norm(pooled, w, "cls_head.0") + w["cls_head.1.bias"]


@pytest.mark.parametrize("use_padding_mask", [True, False])
def test_tiny_transformer_matches_naive_reference(use_padding_mask):
    """Tokenizer + full-attention encoder + pooling + head. With the padding mask the naive
    reference simply drops the padded tokens of each event; without it every slot is a token."""
    torch.manual_seed(0)
    net = TinyTransformer(FM, d_model=8, n_heads=2, num_layers=2, d_ff=16, dropout=0.1, num_classes=4,
                          use_padding_mask=use_padding_mask, count_norm=COUNT_NORM)
    net = _randomize_1d(net, 1).eval()  # eval: dropout off
    x = _event_batch()
    w = _weights(net)
    tokens, real, _ = _naive_tokenize(w, x)
    ref = np.stack([_naive_transformer(w, [t for t, r in zip(toks, flags) if r or not use_padding_mask], 2, 2)
                    for toks, flags in zip(tokens, real)])
    with torch.no_grad():  # nn.TransformerEncoder's inference fast path
        _assert_close("TinyTransformer, no_grad", net(x), ref)
    _assert_close("TinyTransformer, grad enabled", net(x).detach(), ref)  # the path training uses
