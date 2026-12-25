"""Tests for the efficient-attention backbones (ports of SAL-T / Linformer / PHAT-JeT /
JEDI-Linear / sliding window) and the shared COLLIDE-2V tokenizer."""
import math

import pytest
import torch

from src.models.collide2v_efficient import COLLIDE2VEfficientNet
from src.models.components.deep_sets import DeepSets
from src.models.components.jedi_linear import JEDILinear
from src.models.components.linformer import LinformerClassifier
from src.models.components.phat_jet import PHATJeT
from src.models.components.salt import SALT
from src.models.components.sliding_window import SlidingWindowPTv3
from src.models.components.tokenizer import COLLIDE2VTokenizer
from src.models.components.transformer import TinyTransformer

D_IN, C, SEQ = 12, 5, 96


def _build(name):
    if name == "linformer":
        return LinformerClassifier(D_IN, C, seq_len=SEQ, d_model=16, d_ff=32, num_heads=4, proj_dim=8, num_layers=2)
    if name == "salt":
        return SALT(D_IN, C, seq_len=SEQ, d_model=16, d_ff=32, num_heads=4, proj_dim=6, num_layers=2)
    if name == "salt_1layer_shared":
        return SALT(D_IN, C, seq_len=SEQ, proj_dim=4, share_EF=True, use_layer_norm=True, aggregation="mean")
    if name == "jedi":
        return JEDILinear(D_IN, C, embedding_dim=16, num_blocks=2, channel_hidden=32, dropout=0.0)
    if name == "jedi_matched":
        return JEDILinear(D_IN, C, variant="matched", latent_dim=16)
    if name == "phat":
        return PHATJeT(D_IN, C, enc_dims=[16, 24], enc_layers=[1, 1], enc_heads=[4, 4], enc_patch_sizes=[7, 5],
                       enc_strides=[3], grid_size=0.3, patch_tokenizer_mode="learned_pool", message_gated=True)
    if name == "phat_flat":
        return PHATJeT(D_IN, C, enc_dims=[16], enc_patch_sizes=[8], patch_tokenizer_mode="flatten_dense",
                       aggregation="mean", grid_size=0.3)
    if name == "sliding_window":
        return SlidingWindowPTv3(D_IN, C, enc_dims=[16, 24], enc_layers=[2, 1], enc_heads=[4, 4],
                                 enc_window_sizes=[6, 4], enc_patch_sizes=[9, 5], enc_strides=[2], grid_size=0.3)
    if name == "deep_sets":
        return DeepSets(D_IN, C, phi_hidden=[16, 16], rho_hidden=[16], aggregation=["mean", "max"])
    if name == "deep_sets_sum":
        return DeepSets(D_IN, C, phi_hidden=[16], rho_hidden=[], aggregation="sum", act="relu", dropout=0.1)
    raise KeyError(name)


MODELS = ["linformer", "salt", "salt_1layer_shared", "jedi", "jedi_matched", "phat", "phat_flat", "sliding_window",
          "deep_sets", "deep_sets_sum"]


def _inputs(B, N, seed=0, pad_frac=None):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randn(B, N, D_IN, generator=g)
    coords = torch.stack([torch.randn(B, N, generator=g), (torch.rand(B, N, generator=g) * 2 - 1) * math.pi], -1)
    mask = torch.ones(B, N, dtype=torch.bool)
    if pad_frac is None:
        # varied padding: none, a middle block (fully padded patches/windows), a long tail, almost all
        if B > 1:
            mask[1, N // 4: 3 * N // 4] = False
        if B > 2:
            mask[2, max(1, N // 5):] = False
        if B > 3:
            mask[3, 1:] = False
    else:
        mask[:, int(N * (1 - pad_frac)):] = False
    return tok, coords, mask


def _no_dropout(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    return m


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("N", [1, 5, 37, SEQ])
def test_forward_shape_and_finite(name, N):
    """Small N and N not divisible by patch / window / stride / chunk sizes."""
    torch.manual_seed(0)
    m = _build(name).eval()
    tok, coords, mask = _inputs(4, N)
    out = m(tok, mask, coords)
    assert out.shape == (4, C) and torch.isfinite(out).all()
    out_nomask = m(tok, None, coords)
    assert out_nomask.shape == (4, C) and torch.isfinite(out_nomask).all()


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_padding_invariance(name, mode):
    """Changing token features and coordinates in padded slots leaves the logits unchanged
    (train mode with dropout 0: BatchNorm statistics must ignore padding too)."""
    torch.manual_seed(0)
    m = _no_dropout(_build(name))
    m.train(mode == "train")
    tok, coords, mask = _inputs(4, 61)
    tok2, coords2 = tok.clone(), coords.clone()
    n_pad = int((~mask).sum())
    tok2[~mask] = torch.randn(n_pad, D_IN) * 50
    coords2[~mask] = torch.randn(n_pad, 2) * 50
    state = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        out = m(tok, mask, coords)
        m.load_state_dict(state)  # undo running-stat updates of the first train-mode call
        out2 = m(tok2, mask, coords2)
    assert torch.allclose(out, out2, atol=1e-5), (out - out2).abs().max()


@pytest.mark.parametrize("name", MODELS)
def test_padding_length_invariance(name):
    """Appending more padded slots after existing trailing padding does not change the logits.
    (Not the same as independence of k_max: see test_padding_position_matters_only_where_documented.)"""
    torch.manual_seed(0)
    m = _build(name).eval()
    tok, coords, mask = _inputs(3, 60, pad_frac=0.25)
    extra = 30
    tok_l = torch.cat([tok, torch.randn(3, extra, D_IN)], 1)
    coords_l = torch.cat([coords, torch.randn(3, extra, 2)], 1)
    mask_l = torch.cat([mask, torch.zeros(3, extra, dtype=torch.bool)], 1)
    with torch.no_grad():
        assert torch.allclose(m(tok, mask, coords), m(tok_l, mask_l, coords_l), atol=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_backward_finite(name):
    torch.manual_seed(0)
    m = _no_dropout(_build(name)).train()
    tok, coords, mask = _inputs(4, 45)
    tok.requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(m(tok, mask, coords), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    assert torch.isfinite(tok.grad).all()
    # padded tokens receive no gradient
    assert tok.grad[~mask].abs().max() == 0


def test_linformer_rejects_too_long_sequence():
    m = _build("linformer")
    tok, coords, mask = _inputs(2, SEQ + 1)
    with pytest.raises(ValueError):
        m(tok, mask, coords)


def test_geometric_models_need_coords():
    tok, _, mask = _inputs(2, 20)
    with pytest.raises(ValueError):
        _build("phat")(tok, mask, None)
    # without GMP and pooling no coordinates are needed
    m = PHATJeT(D_IN, C, enc_dims=[16], enc_patch_sizes=[8], use_cpe=False)
    assert m(tok, mask, None).shape == (2, C)


# ------------------------------------------------------------------ tokenizer / end-to-end

def _fm(k=8):
    pcols = ["FullReco_PUPPIPart_PT", "FullReco_PUPPIPart_Eta", "FullReco_PUPPIPart_Phi_sin",
             "FullReco_PUPPIPart_Phi_cos", "FullReco_PUPPIPart_PID_idx"]
    return {
        "particles": {"start": 0, "end": k * 5 + 1, "columns": pcols, "topk": k, "count": True,
                      "categorical": {"FullReco_PUPPIPart_PID_idx": 22}},
        "met": {"start": k * 5 + 1, "end": k * 5 + 3, "columns": ["FullReco_PUPPIMET_MET", "FullReco_PUPPIMET_Phi"],
                "topk": None, "count": False},
    }


def _event_batch(k=8, counts=(0, 3, 8, 11)):
    x = torch.zeros(len(counts), k * 5 + 3)
    for i, c in enumerate(counts):
        c = min(c, k)
        tok = x[i, :k * 5].view(k, 5)
        phi = (torch.rand(c) * 2 - 1) * math.pi
        tok[:c, 0] = torch.rand(c) + 0.1
        tok[:c, 1] = torch.randn(c)
        tok[:c, 2], tok[:c, 3] = torch.sin(phi), torch.cos(phi)
        tok[:c, 4] = torch.randint(1, 22, (c,)).float()
    x[:, k * 5] = torch.tensor(counts, dtype=torch.float) / 11.0
    x[:, k * 5 + 1] = torch.rand(len(counts))
    x[:, k * 5 + 2] = 0.7
    return x


CN = {"particles": {"type": "minmax", "params": {"min": 0.0, "max": 11.0}}}


def test_tokenizer_coords_and_mask():
    k = 8
    tz = COLLIDE2VTokenizer(_fm(k), d_model=16, use_padding_mask=True, count_norm=CN)
    x = _event_batch(k)
    tokens, mask = tz(x)
    assert tokens.shape == (4, 1 + k + 1, 16) and tz.num_tokens == 1 + k + 1
    assert mask[:, 1:1 + k].sum(1).tolist() == [0, 3, 8, 8] and mask[:, 0].all() and mask[:, -1].all()
    co = tz.token_coords(x)
    sl = x[:, :k * 5].view(4, k, 5)
    assert torch.allclose(co[:, 1:1 + k, 0], sl[..., 1])
    real = mask[:, 1:1 + k]
    assert torch.allclose(co[:, 1:1 + k, 1][real], torch.atan2(sl[..., 2], sl[..., 3])[real])
    assert torch.allclose(co[:, -1], torch.tensor([0.0, 0.7]).expand(4, 2))  # MET: no eta, raw phi
    assert (co[:, 0] == 0).all()
    _, mask_off = COLLIDE2VTokenizer(_fm(k), d_model=16)(x)
    assert mask_off.all()


@pytest.mark.parametrize("name", ["salt", "phat", "jedi", "sliding_window"])
def test_end_to_end_padded_slots_ignored(name):
    """Tokenizer + backbone on raw feature vectors: values in padded particle slots don't matter."""
    torch.manual_seed(0)
    k = 8
    tz = COLLIDE2VTokenizer(_fm(k), d_model=D_IN, use_padding_mask=True, count_norm=CN)
    bb = {"salt": lambda: SALT(D_IN, C, seq_len=tz.num_tokens, proj_dim=3),
          "phat": lambda: PHATJeT(D_IN, C, enc_dims=[16], enc_patch_sizes=[4], grid_size=0.3),
          "jedi": lambda: JEDILinear(D_IN, C, embedding_dim=16, dropout=0.0),
          "sliding_window": lambda: SlidingWindowPTv3(D_IN, C, enc_dims=[16], enc_window_sizes=[4],
                                                      enc_patch_sizes=[3], grid_size=0.3)}[name]()
    net = COLLIDE2VEfficientNet(tz, bb).eval()
    x = _event_batch(k)
    out = net(x)
    assert out.shape == (4, C) and torch.isfinite(out).all()
    x2 = x.clone()
    x2[1, 3 * 5:k * 5] = 5.0  # event 1 has 3 particles; fill the padded slots (incl. PID index)
    ev0 = x2[0, 0:k * 5].view(k, 5)  # event 0 has none
    ev0[:, :4] = -3.0
    ev0[:, 4] = 7.0               # PID index must stay a valid embedding index
    assert torch.allclose(net(x2)[:2], out[:2], atol=1e-5)


def test_count_only_section_reaches_the_model_through_the_event_token():
    """data.max_tokens={particles: count}: no particle tokens, but the model still sees the particle count."""
    from src.data.feature_slicing import slice_feature_map
    from src.models.components.transformer import TinyTransformer

    k = 8
    idx, fm = slice_feature_map(_fm(k), {"particles": "count"})
    x = _event_batch(k)[:, torch.from_numpy(idx)]
    assert x.shape[1] == 3  # count, met, met phi
    tz = COLLIDE2VTokenizer(fm, d_model=16, use_padding_mask=True, count_norm=CN)
    tokens, mask = tz(x)
    assert tokens.shape == (4, 2, 16) and mask.all()  # event token + met
    assert tz.token_coords(x).shape == (4, 2, 2)
    torch.manual_seed(0)
    net = TinyTransformer(feature_map=fm, d_model=16, n_heads=2, num_layers=1, d_ff=32, dropout=0.0,
                          num_classes=3, use_padding_mask=True, count_norm=CN).eval()
    out = net(x)
    assert out.shape == (4, 3) and torch.isfinite(out).all()
    x2 = x.clone(); x2[:, 0] = x2[:, 0] + 0.5  # a different particle count changes the output
    assert not torch.allclose(net(x2), out)


def test_tiny_transformer_forward_tokens_matches_forward():
    k = 8
    for upm in (False, True):
        torch.manual_seed(0)
        net = TinyTransformer(_fm(k), d_model=16, n_heads=2, num_layers=1, d_ff=32, num_classes=3,
                              use_padding_mask=upm, count_norm=CN).eval()
        x = _event_batch(k)
        valid = net.token_mask(x) if upm else None
        assert torch.allclose(net(x), net.forward_tokens(net.tokenize(x), valid))


@pytest.mark.parametrize("heights,r", [([1, 3, 5], 4), ([1, 3, 5, 7, 9], 16), ([2, 3], 6), ([4], 5)])
def test_salt_attention_conv_matches_direct_conv(heights, r):
    """The fused banded-matmul evaluation equals the TF-style average of 'same'-padded convs."""
    from src.models.components.linformer import AttentionConvLayer
    torch.manual_seed(0)
    m = AttentionConvLayer(r, heights)
    s = torch.randn(2, 3, 37, r)
    assert torch.allclose(m(s), m.forward_reference(s), atol=1e-5)


def test_deep_sets_ignores_token_order_and_rejects_bad_pooling():
    net = _build("deep_sets").eval()
    tok, _, mask = _inputs(3, 20, seed=3)
    perm = torch.randperm(20, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(net(tok, mask), net(tok[:, perm], mask[:, perm]), atol=1e-5)
    with pytest.raises(ValueError):
        DeepSets(D_IN, C, aggregation="median")
    with pytest.raises(ValueError):
        DeepSets(D_IN, C, phi_hidden=[])


@pytest.mark.parametrize("model", ["tinyTransformer", "tinyMLP", "deep_sets", "jedi_linear", "linformer", "salt",
                                   "phat_jet", "sliding_window"])
def test_every_model_composes_with_the_particle_experiment(model):
    """An experiment sets model.use_padding_mask; every model config must accept it (tinyMLP did not)."""
    import rootutils
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate

    root = rootutils.find_root(search_from=__file__, indicator=".project-root")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["experiment=hf_pilot_t2_weighted", f"model={model}"])
    module = instantiate(cfg.model)
    assert module.hparams.use_padding_mask is True
    GlobalHydra.instance().clear()


def test_best_checkpoint_of_a_backbone_model_can_be_tested(tmp_path):
    """After fit, train.py tests from the best checkpoint. A checkpoint of the backbone-partial models holds
    the backbone class, which the default weights-only loader refuses (this failed a 50-epoch run at its
    test step), so train.py and eval.py must load with weights_only=False."""
    import functools
    import inspect

    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset

    from src import eval as eval_script
    from src import train as train_script
    from src.models.collide2v_efficient import COLLIDE2VEfficientLitModule

    class DM(L.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.num_classes, self.paths, self.feature_map = 3, {"eos_preproc_dir": str(tmp_path)}, _fm(4)
            x = torch.cat([_event_batch(4) for _ in range(4)])
            self.ds = TensorDataset(x, torch.arange(len(x)) % 3)

        def train_dataloader(self):
            return DataLoader(self.ds, batch_size=8)

        val_dataloader = test_dataloader = train_dataloader

    model = COLLIDE2VEfficientLitModule(
        backbone=functools.partial(JEDILinear, embedding_dim=8, num_blocks=1, channel_hidden=8),
        optimizer=functools.partial(torch.optim.AdamW, lr=1e-3), scheduler=None, compile=False,
        token_dim=8, use_padding_mask=False)
    ckpt = ModelCheckpoint(dirpath=str(tmp_path), monitor="val/acc", mode="max")
    trainer = L.Trainer(max_epochs=1, accelerator="cpu", callbacks=[ckpt], logger=False,
                        enable_progress_bar=False, enable_model_summary=False)
    dm = DM()
    trainer.fit(model, dm)
    out = trainer.test(model=model, datamodule=dm, ckpt_path=ckpt.best_model_path, weights_only=False, verbose=False)
    assert "test/acc" in out[0]
    for script in (train_script, eval_script):
        calls = [ln for ln in inspect.getsource(script).splitlines() if "trainer.test(" in ln]
        assert calls and all("weights_only=False" in ln for ln in calls), script.__name__
