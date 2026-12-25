"""preprocess.padding_from_counts: padding is what lies beyond a section's count, so a real zero is a
value. Off by default (the original convention: every exact zero is padding)."""
import json
import os

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from src.preprocessing.normalization import MinMaxScaler, RobustScaler, StandardScaler
from src.preprocessing.preprocess import PreprocessingPipeline
from src.preprocessing.transforms import apply_transform, one_hot_encode, trig_phi

PART = [f"FullReco_PUPPIPart_{c}" for c in ["PT", "Phi", "PuppiW"]]
ELE = [f"FullReco_Electron_{c}" for c in ["PT", "Phi", "Charge"]]


# ----------------------------------------------------------------- the pieces

@pytest.mark.parametrize("scaler", [RobustScaler, StandardScaler])
def test_scalers_treat_a_real_zero_as_a_value(scaler):
    #                  real values 0, 0, 1, 1, 1, 2            padding
    x = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0])
    valid = torch.tensor([True] * 6 + [False] * 2)
    s = scaler()
    out = s.fit_transform(x, valid)
    assert (out[6:] == 0).all()                       # padding stays exactly zero
    assert out[0] == out[1] and out[0] < out[2] < out[5]  # 0, 1 and 2 stay three different values
    assert out[0] != 0
    if scaler is RobustScaler:
        assert float(s.median) == 1.0 and out[2] == 0  # the median, not zero, maps to 0
    # original convention (no valid): zeros are skipped, so a real 0 and the median 1 both come out as 0
    legacy = scaler().fit_transform(x)
    assert (legacy[:2] == 0).all() and (legacy[6:] == 0).all()
    if scaler is RobustScaler:
        assert legacy[2] == 0


def test_minmax_with_valid_leaves_padding_at_zero_and_fits_on_real_values():
    x = torch.tensor([2.0, 4.0, 6.0, 0.0])
    valid = torch.tensor([True, True, True, False])
    out = MinMaxScaler().fit_transform(x, valid)
    assert torch.allclose(out, torch.tensor([0.0, 0.5, 1.0, 0.0]), atol=1e-5)
    legacy = MinMaxScaler().fit_transform(x)             # padding takes part in the fit and is rescaled
    assert torch.allclose(legacy, torch.tensor([1 / 3, 2 / 3, 1.0, 0.0]), atol=1e-5)


def test_phi_zero_is_a_direction_when_the_object_is_real():
    x = torch.tensor([0.0, 0.0, 1.0])
    valid = torch.tensor([True, False, True])
    out = trig_phi(x, valid)
    assert torch.allclose(out[0], torch.tensor([0.0, 1.0])) and (out[1] == 0).all()
    assert torch.allclose(out[2], torch.tensor([np.sin(1.0), np.cos(1.0)], dtype=out.dtype))
    assert (trig_phi(x)[0] == 0).all()                   # original convention
    # through the dispatcher: only with padding_from_counts, and without a count every slot is real
    assert torch.allclose(apply_transform(x, "trig", "phi", valid=valid, padding_from_counts=True)[0],
                          torch.tensor([0.0, 1.0]))
    assert (apply_transform(x, "trig", "phi", valid=valid)[0] == 0).all()
    assert torch.allclose(apply_transform(x, "trig", "phi", padding_from_counts=True)[1], torch.tensor([0.0, 1.0]))


def test_one_hot_rows_of_padded_slots_are_zero():
    x = torch.tensor([0.0, 0.0, 1.0, -1.0])
    valid = torch.tensor([True, False, True, True])
    out = one_hot_encode(x, "charge", valid)
    assert out.sum(1).tolist() == [1.0, 0.0, 1.0, 1.0]   # a real charge 0 keeps its category
    assert one_hot_encode(x, "charge").sum(1).tolist() == [1.0, 1.0, 1.0, 1.0]  # original convention
    assert apply_transform(x, "onehot", "charge", valid=valid, padding_from_counts=True).sum(1).tolist() == [1, 0, 1, 1]
    assert apply_transform(x, "onehot", "charge", valid=valid).sum(1).tolist() == [1, 1, 1, 1]


# ----------------------------------------------------------------- the pipeline

def _raw(tmp_path, counts_for_electrons=True):
    """particles (3 slots, count): PuppiW is 0 or 1 for real particles; electrons (2 slots)."""
    rng = np.random.default_rng(0)
    n = 200
    pc = rng.integers(0, 4, n)
    parts = np.zeros((n, 3, 3), np.float32)
    for i, c in enumerate(pc):
        parts[i, :c, 0] = rng.exponential(2, c) + 0.1
        parts[i, :c, 1] = rng.uniform(-3, 3, c)
        parts[i, :c, 2] = rng.choice([0.0, 1.0], c, p=[0.3, 0.7])     # PuppiW: mostly 1, median 1
    parts[0, 0, 1] = 0.0                                              # one real particle at phi = 0
    pc[0] = max(pc[0], 1); parts[0, 0, 0] = 1.5; parts[0, 0, 2] = 0.0
    ec = rng.integers(0, 3, n)
    ele = np.zeros((n, 2, 3), np.float32)
    for i, c in enumerate(ec):
        ele[i, :c, 0] = rng.exponential(20, c) + 5
        ele[i, :c, 1] = rng.uniform(-3, 3, c)
        ele[i, :c, 2] = rng.choice([-1.0, 1.0], c)
    cols = [parts.reshape(n, -1), pc[:, None].astype(np.float32), ele.reshape(n, -1)]
    fm = {"particles": {"start": 0, "end": 10, "columns": PART, "topk": 3, "count": True},
          "electrons": {"start": 10, "end": 16, "columns": ELE, "topk": 2, "count": False}}
    if counts_for_electrons:
        cols.append(ec[:, None].astype(np.float32))
        fm["electrons"].update(end=17, count=True)
    X = np.concatenate(cols, 1)
    vec = tmp_path / "vec"
    (vec / "train" / "ProcA").mkdir(parents=True)
    json.dump(fm, open(vec / "feature_map.json", "w"))
    np.save(vec / "train" / "ProcA" / "f0_x.npy", X)
    np.save(vec / "train" / "ProcA" / "f0_y.npy", np.zeros(n, np.int64))
    return vec, X, pc, ec


def _pipeline(tmp_path, vec, **extra):
    cfg = {"enabled": True, "mode": "fit_and_apply", "fit_num_files_per_class": 1,
           "feature_transforms": {"pt": "log1p", "phi": "trig", "charge": "onehot"},
           "feature_normalizations": {"pt": "robust", "puppiw": "robust", "count": "minmax"}, **extra}
    paths = {"eos_vec_dir": str(vec), "tmp_preproc_dir": str(tmp_path / "tmp"), "eos_preproc_dir": str(tmp_path / "pre")}
    return PreprocessingPipeline(paths=paths, preprocess_cfg=OmegaConf.create(cfg),
                                 process_to_folder={"A": "ProcA"}, class_order=["A"])


def _apply(pl, X):
    Xt = pl._transform_only(torch.from_numpy(X))
    stats = pl._compute_stats_both_forms(Xt)
    return pl._apply_normalization(Xt, stats).numpy(), stats


def test_pipeline_scales_real_zeros_and_zeroes_every_padded_slot(tmp_path):
    vec, X, pc, ec = _raw(tmp_path)
    pl = _pipeline(tmp_path, vec, padding_from_counts=True)
    out, stats = _apply(pl, X)
    assert stats["_meta"]["padding_from_counts"] is True
    pcols = pl.expanded_fm["particles"]["columns"]          # PT, Phi_sin, Phi_cos, PuppiW
    p = out[:, :3 * len(pcols)].reshape(len(X), 3, len(pcols))
    real = np.arange(3)[None] < pc[:, None]
    w_raw = X[:, :9].reshape(len(X), 3, 3)[:, :, 2]
    w = p[:, :, pcols.index("FullReco_PUPPIPart_PuppiW")]
    # PuppiW 0 and 1 of real particles are two different values; padding is exactly zero
    v0, v1 = np.unique(w[real & (w_raw == 0)]), np.unique(w[real & (w_raw == 1)])
    assert len(v0) == 1 and len(v1) == 1 and v0[0] != v1[0] and v0[0] != 0
    assert (p[~real] == 0).all()
    # the real particle at phi = 0 points along cos = 1
    assert p[0, 0, pcols.index("FullReco_PUPPIPart_Phi_sin")] == 0
    assert p[0, 0, pcols.index("FullReco_PUPPIPart_Phi_cos")] == 1
    # electrons: padded slots are all zero although the charge is one-hot encoded
    ecols = pl.expanded_fm["electrons"]["columns"]
    es = pl.expanded_fm["electrons"]["start"]
    e = out[:, es:es + 2 * len(ecols)].reshape(len(X), 2, len(ecols))
    ereal = np.arange(2)[None] < ec[:, None]
    assert (e[~ereal] == 0).all() and (np.abs(e[ereal]).reshape(-1, len(ecols)).sum(1) > 0).all()


def test_a_model_on_these_arrays_ignores_every_padded_slot(tmp_path):
    """With a count for every section the padding mask covers leptons too: what sits in an empty
    electron slot cannot change the output."""
    from src.models.components.transformer import TinyTransformer

    vec, X, pc, ec = _raw(tmp_path)
    pl = _pipeline(tmp_path, vec, padding_from_counts=True)
    out, stats = _apply(pl, X)
    cn = {sec: {"type": "minmax", "params": stats["block_group_stats"][f"{sec}.count"]} for sec in ("particles", "electrons")}
    torch.manual_seed(0)
    net = TinyTransformer(feature_map=pl.expanded_fm, d_model=16, n_heads=2, num_layers=1, d_ff=32, dropout=0.0,
                          num_classes=3, use_padding_mask=True, count_norm=cn).eval()
    x = torch.from_numpy(out[:32])
    ref = net(x)
    ecols = pl.expanded_fm["electrons"]["columns"]
    es = pl.expanded_fm["electrons"]["start"]
    x2 = x.clone()
    e = x2[:, es:es + 2 * len(ecols)].view(len(x2), 2, len(ecols))
    e[torch.arange(2)[None] >= torch.from_numpy(ec[:32])[:, None]] = 3.0     # fill the empty electron slots
    assert not torch.equal(x2, x) and torch.allclose(net(x2), ref, atol=1e-5)
    x3 = x.clone()
    x3[:, es] += 1.0                                                          # a real electron does matter
    has = torch.from_numpy(ec[:32]) > 0
    assert not torch.allclose(net(x3)[has], ref[has], atol=1e-5)


def test_default_keeps_the_original_convention(tmp_path):
    vec, X, pc, ec = _raw(tmp_path)
    out, stats = _apply(_pipeline(tmp_path, vec), X)
    assert stats["_meta"]["padding_from_counts"] is False
    w = out[:, :12].reshape(len(X), 3, 4)[:, :, 3]
    w_raw = X[:, :9].reshape(len(X), 3, 3)[:, :, 2]
    real = np.arange(3)[None] < pc[:, None]
    assert (w[real & (w_raw == 0)] == 0).all()               # a real PuppiW of 0 is left at 0 ...
    assert out[0, 1] == 0 and out[0, 2] == 0                 # ... and a real phi of 0 is (0, 0)
    e = out[:, 13:13 + 12].reshape(len(X), 2, 6)             # PT, sin, cos and three charge columns per slot
    assert (e[np.arange(2)[None] >= ec[:, None]].sum(1) == 1).all()   # padded electron slots: charge "0" one-hot


def test_every_section_with_slots_needs_a_count(tmp_path):
    vec, *_ = _raw(tmp_path, counts_for_electrons=False)
    with pytest.raises(ValueError, match="electrons"):
        _pipeline(tmp_path, vec, padding_from_counts=True)
    _pipeline(tmp_path, vec)                                 # fine without the option


def test_stats_from_the_other_convention_are_refused(tmp_path):
    vec, *_ = _raw(tmp_path)
    _pipeline(tmp_path, vec).run()
    with pytest.raises(RuntimeError, match="padding_from_counts"):
        _pipeline(tmp_path, vec, padding_from_counts=True)._load_stats_json()
    # a full run with the option writes its own stats and arrays
    other = tmp_path / "other"
    other.mkdir()
    pl = _pipeline(other, vec, padding_from_counts=True)
    pl.run()
    assert json.load(open(other / "pre" / "norm_stats.json"))["_meta"]["padding_from_counts"] is True
    assert pl._load_stats_json()["_meta"]["num_features_expanded"] == pl.output_dim
    assert list((other / "pre" / "train" / "ProcA").glob("*_x.npy"))


# ----------------------------------------------------------------- the experiment configs

def _cfg(experiment):
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=root, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    GlobalHydra.instance().clear()
    return cfg


@pytest.mark.parametrize("experiment", ["t2_puppi_kmax", "t2_puppi_weighted"])
def test_eos_particle_configs_count_every_padded_section(experiment):
    cfg = _cfg(experiment)
    assert cfg.preprocess.padding_from_counts is True
    for name, sec in cfg.data.datasets_config.items():
        assert (sec.topk is None) or sec.count, name


def test_pilot_config_still_describes_the_arrays_built_for_its_label():
    cfg = _cfg("hf_pilot_t2_weighted")
    assert cfg.data.label == "hf_pilot_t2w_k512_v3" and cfg.preprocess.padding_from_counts is False
    counts = {n: bool(s.count) for n, s in cfg.data.datasets_config.items()}
    assert counts == {"particles": True, "jets": True, "electrons": False, "muons": False, "photons": False,
                      "puppi_met": False}
