"""Tests for defects found by the 2026-12-25 audit: the validation TPR at fixed FPR, the FLOP count
of fused attention on CPU, count normalizations the padding mask cannot invert, and what padding
position does to each backbone."""
import json
import math
import sys

import lightning as L
import numpy as np
import pytest
import rootutils
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassROC

from src.models.components.tokenizer import COLLIDE2VTokenizer
from tests.test_efficient_models import D_IN, _build, _event_batch, _fm, _no_dropout

ROOT = rootutils.find_root(search_from=__file__, indicator=".project-root")


# ----------------------------------------------------------------- validation TPR at FPR 1e-2

class _Data(L.LightningDataModule):
    def __init__(self, preproc_dir, num_classes, batch_size):
        super().__init__()
        self.num_classes, self.batch_size = num_classes, batch_size
        self.paths = {"eos_preproc_dir": str(preproc_dir)}
        self.feature_map = _fm(4)
        torch.manual_seed(0)
        x = torch.cat([_event_batch(4) for _ in range(40)])             # 160 events
        self.vlen = x.shape[1]
        self.ds = TensorDataset(x, torch.arange(len(x)) % num_classes)

    def val_dataloader(self):
        return DataLoader(self.ds, batch_size=self.batch_size)


def _validate(tmp_path, batch_size):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        cfg = compose(config_name="train", overrides=["experiment=hf_pilot_t2_weighted", "model=deep_sets"])
    GlobalHydra.instance().clear()
    (tmp_path / "norm_stats.json").write_text(json.dumps({
        "_meta": {"normalization_mode_per_feature_group": {"count": "minmax"}},
        "block_group_stats": {"particles.count": {"min": 0.0, "max": 11.0}}}))
    dm = _Data(tmp_path, len(cfg.data.to_classify), batch_size)
    torch.manual_seed(1)
    module = instantiate(cfg.model)
    trainer = L.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False,
                        default_root_dir=str(tmp_path))
    logged = trainer.validate(module, dm, verbose=False)[0]["val/tpr_macro_at_1e-2"]
    module.eval()
    with torch.no_grad():
        probs = torch.softmax(module(dm.ds.tensors[0]), -1)
    roc = MulticlassROC(num_classes=dm.num_classes)
    fpr, tpr, _ = roc(probs, dm.ds.tensors[1])
    whole_epoch = float(np.mean([np.interp(1e-2, fpr[c].numpy(), tpr[c].numpy()) for c in range(dm.num_classes)]))
    return logged, whole_epoch


def test_val_tpr_at_fpr_is_computed_over_the_whole_epoch(tmp_path):
    """It used to be the mean of per-batch values, which depends on the validation batch size."""
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    small, ref = _validate(tmp_path / "a", batch_size=16)
    large, ref2 = _validate(tmp_path / "b", batch_size=80)
    assert ref == pytest.approx(ref2, abs=1e-6)
    assert small == pytest.approx(ref, abs=1e-6) and large == pytest.approx(ref, abs=1e-6)


# ----------------------------------------------------------------- FLOPs of fused attention

def test_flop_count_of_fused_attention_does_not_depend_on_the_device():
    """torch's counter has no formula for the CPU kernel of F.scaled_dot_product_attention and counted 0."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import cost_harness as ch
    q = torch.randn(2, 4, 32, 8, requires_grad=True)
    fused = ch.flops(lambda: F.scaled_dot_product_attention(q, q, q))
    explicit = ch.flops(lambda: torch.softmax(q @ q.transpose(-1, -2) / math.sqrt(8), -1) @ q)
    assert fused == explicit > 0
    both = ch.flops(lambda: F.scaled_dot_product_attention(q, q, q).sum().backward())
    assert both > 2 * fused                                              # the backward pass is counted too
    enc = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(16, 2, 32, batch_first=True, dropout=0.0), 1).train()
    per_token = [ch.flops(lambda: enc(torch.randn(1, n, 16))) / n for n in (64, 256)]
    assert per_token[1] > 1.5 * per_token[0]                             # the N^2 term is there


# ----------------------------------------------------------------- counts the mask cannot recover

@pytest.mark.parametrize("norm", ["robust", "standard"])
def test_padding_mask_refuses_count_normalizations_it_cannot_invert(norm):
    """robust / standard map a count equal to the fitted centre to 0, like a count of 0."""
    params = {"median": 3.0, "iqr": 2.0, "mean": 3.0, "std": 2.0}
    with pytest.raises(ValueError, match="minmax"):
        COLLIDE2VTokenizer(_fm(4), d_model=8, use_padding_mask=True, count_norm={"particles": {"type": norm, "params": params}})
    COLLIDE2VTokenizer(_fm(4), d_model=8, use_padding_mask=False, count_norm={"particles": {"type": norm, "params": params}})
    COLLIDE2VTokenizer(_fm(4), d_model=8, use_padding_mask=True,
                       count_norm={"particles": {"type": "minmax", "params": {"min": 0.0, "max": 11.0}}})


# ----------------------------------------------------------------- where padding sits

def _logits(model, tok, coords, mask):
    with torch.no_grad():
        return model(tok, mask, coords)


POSITION_DEPENDENT = {"linformer", "salt", "phat", "sliding_window"}   # defined on the slot index


@pytest.mark.parametrize("name", ["linformer", "salt", "phat", "sliding_window", "jedi", "deep_sets"])
def test_padding_position_matters_only_where_documented(name):
    """The CONTENT of padded slots never matters (test_padding_invariance). Their POSITION does for the
    models built on slot indices (see efficient_common's docstring): the same 20 real tokens with 5
    padded slots between them instead of after them. So a different topk of an earlier group is a
    different layout for these models, not the same model with more padding."""
    torch.manual_seed(0)
    m = _no_dropout(_build(name)).double().eval()
    g = torch.Generator().manual_seed(1)
    tok = torch.randn(2, 20, D_IN, generator=g, dtype=torch.float64)
    co = torch.stack([torch.randn(2, 20, generator=g, dtype=torch.float64),
                      torch.rand(2, 20, generator=g, dtype=torch.float64) * 2 - 1], -1)
    zt, zc = torch.zeros(2, 5, D_IN, dtype=torch.float64), torch.zeros(2, 5, 2, dtype=torch.float64)
    tail_t, tail_c = torch.zeros(2, 30, D_IN, dtype=torch.float64), torch.zeros(2, 30, 2, dtype=torch.float64)
    real, pad5, pad30 = torch.ones(2, 10, dtype=torch.bool), torch.zeros(2, 5, dtype=torch.bool), torch.zeros(2, 30, dtype=torch.bool)
    end = _logits(m, torch.cat([tok, zt, tail_t], 1), torch.cat([co, zc, tail_c], 1), torch.cat([real, real, pad5, pad30], 1))
    mid = _logits(m, torch.cat([tok[:, :10], zt, tok[:, 10:], tail_t], 1), torch.cat([co[:, :10], zc, co[:, 10:], tail_c], 1),
                  torch.cat([real, pad5, real, pad30], 1))
    diff = float((end - mid).abs().max())
    if name in POSITION_DEPENDENT:
        assert diff > 1e-4, diff
    else:
        assert diff < 1e-12, diff


def test_shifted_windows_need_trailing_padding_to_ignore_the_padded_length():
    """Sliding window, shifted windows: the cyclic shift pairs the first window_size // 2 tokens with the
    END of the sequence. With fewer padded slots than that at the end, the logits depend on how many
    there are; from window_size // 2 on (in every stage) they do not."""
    torch.manual_seed(0)
    m = _no_dropout(_build("sliding_window")).double().eval()                # window sizes [6, 4], stride 2
    g = torch.Generator().manual_seed(1)
    tok = torch.randn(2, 20, D_IN, generator=g, dtype=torch.float64)
    co = torch.stack([torch.randn(2, 20, generator=g, dtype=torch.float64),
                      torch.rand(2, 20, generator=g, dtype=torch.float64) * 2 - 1], -1)

    def run(extra):
        return _logits(m, torch.cat([tok, torch.zeros(2, extra, D_IN, dtype=torch.float64)], 1),
                       torch.cat([co, torch.zeros(2, extra, 2, dtype=torch.float64)], 1),
                       torch.cat([torch.ones(2, 20, dtype=torch.bool), torch.zeros(2, extra, dtype=torch.bool)], 1))

    ref = run(40)
    assert float((run(0) - ref).abs().max()) > 1e-4                          # no trailing padding: wraps onto real tokens
    for extra in (12, 20):
        assert float((run(extra) - ref).abs().max()) < 1e-12
