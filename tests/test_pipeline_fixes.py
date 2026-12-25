"""Tests for the particle-level pipeline fixes: override forwarding, float32 vectors,
per-section index encoding, layout agreement, load-time slicing and the padding mask."""

import json
import re
import sys

import awkward as ak
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.data.feature_slicing import slice_feature_map
from src.data.datasets import LocalVectorDataset, ShuffleBuffer
from src.data.utils import build_vectors_batch
from src.models.components.transformer import TinyTransformer, denormalize_count
from src.preprocessing.normalization import MinMaxScaler, RobustScaler
from src.preprocessing.preprocess import PreprocessingPipeline
from src.preprocessing.transforms import index_encode
from src.preprocessing.utils import infer_group
from src.utils.job_args import check_manifest_folders, condor_arguments, split_job_argv

PART_COLS = [f"FullReco_PUPPIPart_{c}" for c in ["PT", "Eta", "Phi", "Charge", "PID"]]
JET_COLS = [f"FullReco_JetPuppiAK4_{c}" for c in ["PT", "Eta", "Phi", "BTag"]]


# ----------------------------------------------------------------- job arguments

def test_split_job_argv_keeps_overrides(monkeypatch):
    argv = ["job.py", "--manifest-path", "m.json", "experiment=t2", "data.x=[1, 2]"]
    monkeypatch.setattr(sys, "argv", list(argv))
    path, overrides = split_job_argv()
    assert path.endswith("m.json")
    assert overrides == ["experiment=t2", "data.x=[1, 2]"]
    assert sys.argv == ["job.py", "experiment=t2", "data.x=[1, 2]"]


def test_condor_arguments_quoting():
    assert condor_arguments(["a", "b c", "it's", 'q"']) == "\"'a' 'b c' 'it''s' 'q\"\"'\""


def test_check_manifest_folders():
    check_manifest_folders({"A": {}}, ["A", "B"], "lbl")
    with pytest.raises(RuntimeError):
        check_manifest_folders({"C": {}}, ["A", "B"], "lbl")


# ----------------------------------------------------------------- vectorization

def _batch(n=5, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 6, n)
    m = int(counts.sum())
    vals = {
        "FullReco_PUPPIPart_PT": rng.exponential(2, m) + 0.1,
        "FullReco_PUPPIPart_Eta": rng.normal(0, 2, m),
        "FullReco_PUPPIPart_Phi": rng.uniform(-3, 3, m),
        "FullReco_PUPPIPart_Charge": rng.choice([-1, 0, 1], m),
        "FullReco_PUPPIPart_PID": rng.choice([0, 22, 211, -211], m),
    }
    return {k: ak.unflatten(v.astype(np.float32), counts) for k, v in vals.items()}, counts


def test_build_vectors_is_float32_and_count_exact():
    batch, counts = _batch()
    cfg = {"particles": {"cols": PART_COLS, "topk": 4, "count": True}}
    v = build_vectors_batch(batch, cfg)
    assert v.dtype == np.float32
    assert np.array_equal(v[:, -1], counts.astype(np.float32))


# ----------------------------------------------------------------- preprocessing layout

def _write_raw(tmp_path, n=40, k=6, seed=0):
    """Raw vectorized layout: particles (topk k, count) + jets (topk 2, no count)."""
    rng = np.random.default_rng(seed)
    nf = len(PART_COLS)
    counts = rng.integers(0, k + 3, n)
    parts = np.zeros((n, k, nf), np.float32)
    for i, c in enumerate(counts):
        c = min(c, k)
        parts[i, :c, 0] = np.sort(rng.exponential(2, c) + 0.1)[::-1]
        parts[i, :c, 1] = rng.normal(0, 2, c)
        parts[i, :c, 2] = rng.uniform(-3, 3, c)
        parts[i, :c, 3] = rng.choice([-1, 0, 1], c)
        parts[i, :c, 4] = rng.choice([0, 22, 211, -211], c)  # PID 0 and charge 0 are real
    jets = np.zeros((n, 2, len(JET_COLS)), np.float32)
    jets[:, :, 0] = rng.exponential(30, (n, 2)) + 20
    jets[:, :, 1] = rng.normal(0, 2, (n, 2))
    jets[:, :, 2] = rng.uniform(-3, 3, (n, 2))
    jets[:, :, 3] = rng.integers(0, 2, (n, 2))
    X = np.concatenate([parts.reshape(n, -1), counts[:, None].astype(np.float32), jets.reshape(n, -1)], 1)
    p_end = k * nf + 1
    fm = {
        "particles": {"start": 0, "end": p_end, "columns": PART_COLS, "topk": k, "count": True},
        "jets": {"start": p_end, "end": p_end + 2 * len(JET_COLS), "columns": JET_COLS, "topk": 2, "count": False},
    }
    vec = tmp_path / "vec"
    (vec / "train" / "ProcA").mkdir(parents=True)
    json.dump(fm, open(vec / "feature_map.json", "w"))
    np.save(vec / "train" / "ProcA" / "f0_x.npy", X)
    np.save(vec / "train" / "ProcA" / "f0_y.npy", np.zeros(n, np.int64))
    return vec, X, counts, fm


def _pipeline(tmp_path, vec, section_transforms=None):
    cfg = {
        "enabled": True, "mode": "fit_and_apply", "fit_num_files_per_class": 1,
        "feature_transforms": {"pt": "log1p", "phi": "trig", "pid": "onehot", "charge": "onehot", "btag": "onehot"},
        "feature_normalizations": {"pt": "robust", "eta": "robust", "count": "minmax"},
    }
    if section_transforms:
        cfg["section_transforms"] = section_transforms
    paths = {"eos_vec_dir": str(vec), "tmp_preproc_dir": str(tmp_path / "tmp"),
             "eos_preproc_dir": str(tmp_path / "pre")}
    return PreprocessingPipeline(paths=paths, preprocess_cfg=OmegaConf.create(cfg),
                                 process_to_folder={"A": "ProcA"}, class_order=["A"])


def test_build_vectors_select_by_column():
    """select: {column, min} keeps objects with column > min before top-k; count counts them."""
    batch = {
        "PT": ak.Array([[5.0, 4.0, 3.0, 2.0], [9.0, 1.0]]),
        "W": ak.Array([[0.0, 1.0, 0.5, 0.0], [0.0, 0.0]]),
    }
    spec = {"cols": ["PT", "W"], "topk": 3, "count": True, "select": {"column": "W", "min": 0.0}}
    out = build_vectors_batch(batch, {"p": spec})
    np.testing.assert_array_equal(out[0], [4.0, 1.0, 3.0, 0.5, 0.0, 0.0, 2.0])
    np.testing.assert_array_equal(out[1], [0.0] * 6 + [0.0])
    # without select: plain top-k by pT, count of all objects (old behaviour)
    plain = build_vectors_batch(batch, {"p": {k: v for k, v in spec.items() if k != "select"}})
    np.testing.assert_array_equal(plain[0], [5.0, 0.0, 4.0, 1.0, 3.0, 0.5, 4.0])


def test_build_vectors_select_column_must_be_read():
    batch = {"PT": ak.Array([[1.0]]), "W": ak.Array([[1.0]])}
    with pytest.raises(ValueError, match="must be listed in cols"):
        build_vectors_batch(batch, {"p": {"cols": ["PT"], "topk": 2, "select": {"column": "W"}}})


@pytest.mark.parametrize("section_transforms", [None, {"particles": {"pid": "index", "charge": "index"}}])
def test_expanded_layout_agrees(tmp_path, section_transforms):
    vec, X, _, _ = _write_raw(tmp_path)
    pl = _pipeline(tmp_path, vec, section_transforms)
    groups = pl._expanded_column_groups()
    names = [c for sec in pl.expanded_fm.values() for c in
             (sec["columns"] * (sec["topk"] or 1) + (["count"] if sec["count"] else []))]
    Xt = pl._transform_only(torch.from_numpy(X))
    assert len(groups) == len(names) == pl.output_dim == Xt.shape[1]
    for name, group in zip(names, groups):
        if name == "count":
            assert group.endswith(".count")
            continue
        raw = re.sub(r"(_sin|_cos|_idx|_is_-?\d+)$", "", name)  # strip the expansion suffix
        assert group.split(".")[-1] == infer_group(raw), (name, group)


def test_index_encoding_section_override(tmp_path):
    vec, X, counts, _ = _write_raw(tmp_path)
    pl = _pipeline(tmp_path, vec, {"particles": {"pid": "index", "charge": "index"}})
    p = pl.expanded_fm["particles"]
    assert "FullReco_PUPPIPart_PID_idx" in p["columns"]
    assert p["categorical"] == {"FullReco_PUPPIPart_Charge_idx": 4, "FullReco_PUPPIPart_PID_idx": 22}
    # the override is per section: jets are untouched and get no categorical entry
    assert not any(c.endswith("_idx") for c in pl.expanded_fm["jets"]["columns"])
    assert "categorical" not in pl.expanded_fm["jets"]
    Xt = pl._transform_only(torch.from_numpy(X)).numpy()
    w = len(p["columns"])
    k = p["topk"]
    tok = Xt[:, :k * w].reshape(len(X), k, w)
    pid = tok[:, :, p["columns"].index("FullReco_PUPPIPart_PID_idx")]
    valid = np.arange(k)[None] < np.minimum(counts, k)[:, None]
    assert (pid[valid] >= 1).all() and (pid[~valid] == 0).all()


def test_index_encode_unknown_raises():
    with pytest.raises(ValueError):
        index_encode(torch.tensor([211.0, 12345.0]), "pid")


def test_full_run_writes_categorical_feature_map(tmp_path):
    vec, *_ = _write_raw(tmp_path)
    _pipeline(tmp_path, vec, {"particles": {"pid": "index", "charge": "index"}}).run()
    fm = json.load(open(tmp_path / "pre" / "feature_map.json"))
    stats = json.load(open(tmp_path / "pre" / "norm_stats.json"))
    assert "categorical" in fm["particles"]
    assert stats["_meta"]["num_features_expanded"] == max(s["end"] for s in fm.values())


# ----------------------------------------------------------------- normalization at scale

def test_robust_fit_above_quantile_limit():
    x = torch.randn(17_000_000)  # torch.quantile alone rejects > 2**24 elements
    r = RobustScaler()
    r.fit(x)
    assert abs(float(r.median)) < 0.01 and abs(float(r.iqr) - 1.349) < 0.01


def test_robust_scaler_unchanged_for_a_normal_feature():
    """Features with a real interquartile range must be scaled exactly as before the fallback."""
    torch.manual_seed(0)
    x = torch.randn(20_000) * 3 + 1
    x[::7] = 0.0   # padding
    r = RobustScaler()
    r.fit(x)
    valid = x[x != 0]
    iqr = (torch.quantile(valid, 0.75, dim=0) - torch.quantile(valid, 0.25, dim=0)).clamp_min(1e-6)
    assert torch.equal(r.iqr, iqr) and torch.equal(r.median, valid.median(dim=0).values)
    expected = torch.zeros_like(x)
    expected[x != 0] = (valid - valid.median(dim=0).values) / iqr
    assert torch.equal(r.transform(x), expected)


def test_robust_scaler_nearly_constant_feature(capsys):
    """PUPPI mass / PuppiW: most values are identical, so the interquartile range is 0. The scale
    must then be the standard deviation, not epsilon (which gave values around 1e5)."""
    torch.manual_seed(0)
    x = torch.full((10_000,), 0.1306)
    x[:1500] = torch.rand(1500) * 0.6 + 0.01   # the other particle masses
    x[-500:] = 0.0                              # padding
    r = RobustScaler()
    r.fit(x)
    valid = x[x != 0]
    assert torch.equal(r.iqr, valid.std()) and float(r.iqr) > 0.01
    assert "nearly constant" in capsys.readouterr().out
    out = r.transform(x)
    assert float(out.abs().max()) < 20 and (out[-500:] == 0).all()
    r2 = RobustScaler()   # the scale survives the norm_stats.json round trip
    r2.load_state_dict({k: float(v) for k, v in r.state_dict().items()})
    assert torch.allclose(r2.transform(x), out)

    const = RobustScaler()
    const.fit(torch.full((100,), 2.5))
    assert float(const.iqr) == 1.0 and (const.transform(torch.full((5,), 2.5)) == 0).all()


# ----------------------------------------------------------------- slicing and mask

def _expanded_fm(k=6):
    pcols = ["pt", "eta", "pid_idx"]
    return {
        "particles": {"start": 0, "end": k * 3 + 1, "columns": pcols, "topk": k, "count": True,
                      "categorical": {"pid_idx": 22}},
        "met": {"start": k * 3 + 1, "end": k * 3 + 3, "columns": ["met", "phi"], "topk": None, "count": False},
    }


def test_slice_feature_map_offsets_and_count():
    fm = _expanded_fm(6)
    idx, new = slice_feature_map(fm, {"particles": 2})
    assert new["particles"]["topk"] == 2
    assert idx.tolist() == [0, 1, 2, 3, 4, 5, 18, 19, 20]  # 2 objects, count (col 18), then met
    assert new["met"]["start"] == 7 and new["met"]["end"] == 9
    assert new["particles"]["categorical"] == {"pid_idx": 22}
    assert slice_feature_map(fm, None) == (None, fm)
    with pytest.raises(KeyError):
        slice_feature_map(fm, {"nope": 3})


def test_slice_feature_map_zero_drops_the_section():
    fm = _expanded_fm(6)
    idx, new = slice_feature_map(fm, {"particles": 0})
    assert list(new) == ["met"] and idx.tolist() == [19, 20]  # no particle slot and no particle count
    assert (new["met"]["start"], new["met"]["end"]) == (0, 2)
    assert "particles" in fm and fm["met"]["start"] == 19  # the input map is not modified
    with pytest.raises(ValueError):
        slice_feature_map(fm, {"particles": -1})
    with pytest.raises(ValueError):
        slice_feature_map(fm, {"particles": 0, "met": 0})
    # a model built on the sliced map reads the sliced vector
    from src.models.components.transformer import TinyTransformer
    x = torch.randn(4, 21)
    net = TinyTransformer(feature_map=new, d_model=16, n_heads=2, num_layers=1, d_ff=32, dropout=0.0,
                          num_classes=3, use_padding_mask=True, count_norm={})
    out = net(x[:, torch.from_numpy(idx)])
    assert out.shape == (4, 3) and torch.isfinite(out).all()


def test_denormalize_count_inverts_minmax():
    counts = torch.tensor([0.0, 3.0, 17.0, 250.0])
    s = MinMaxScaler()
    s.fit(counts)
    x = s.transform(counts)
    back = denormalize_count(x, "minmax", {"min": float(s.min), "max": float(s.max)})
    assert torch.equal(back, counts)


def test_tiny_transformer_padding_mask():
    k = 6
    fm = _expanded_fm(k)
    counts = torch.tensor([0.0, 2.0, 6.0, 9.0])
    n = len(counts)
    x = torch.zeros(n, k * 3 + 3)
    for i, c in enumerate(counts.tolist()):
        c = int(min(c, k))
        tok = x[i, :k * 3].view(k, 3)
        tok[:c, 0] = torch.rand(c) + 0.1
        tok[:c, 2] = torch.randint(1, 22, (c,)).float()
    x[:, k * 3] = counts / 9.0  # minmax with min 0, max 9
    cn = {"particles": {"type": "minmax", "params": {"min": 0.0, "max": 9.0}}}
    net = TinyTransformer(fm, d_model=16, n_heads=2, num_layers=1, d_ff=32, num_classes=3,
                          use_padding_mask=True, count_norm=cn).eval()
    valid = net.token_mask(x)
    assert valid[:, 0].all()  # event token
    assert valid[:, 1:1 + k].sum(1).tolist() == [0, 2, 6, 6]
    out = net(x)
    assert out.shape == (n, 3) and torch.isfinite(out).all()
    # padded slots must not change the output
    x2 = x.clone()
    x2[1, 2 * 3:k * 3] = 5.0
    assert torch.allclose(net(x2)[1], out[1], atol=1e-5)


def test_tiny_transformer_default_unchanged_without_categorical():
    fm = {"jets": {"start": 0, "end": 8, "columns": ["a", "b", "c", "d"], "topk": 2, "count": False}}
    net = TinyTransformer(fm, d_model=16, n_heads=2, num_layers=1, d_ff=32, num_classes=2)
    assert net.group_projections["jets"].in_features == 4
    assert len(net.group_embeddings) == 0


def test_interleaved_files_same_samples_mixed_order(tmp_path):
    """interleave_files > 1 yields the same samples (incl. per-class limits) as the sequential
    path, but alternates between files instead of finishing one first."""
    for c, lab in [("A", 0), ("B", 1), ("C", 2)]:
        (tmp_path / c).mkdir()
        for f in range(2):
            X = np.arange(5, dtype=np.float32)[:, None] + 100 * lab + 10 * f
            np.save(tmp_path / c / f"s{f}_x.npy", X)
            np.save(tmp_path / c / f"s{f}_y.npy", np.full(5, lab))
    kw = dict(per_class_limit=7, shuffle_file_order=False)
    seq = [(float(x[0]), int(y)) for x, y in LocalVectorDataset(str(tmp_path), **kw)]
    mix = [(float(x[0]), int(y)) for x, y in LocalVectorDataset(str(tmp_path), interleave_files=3, **kw)]
    assert sorted(seq) == sorted(mix) and len(seq) == 21
    file_of = lambda v: int(v) // 10              # value encodes 10*(10*class + file)
    assert len({file_of(v) for v, _ in mix[:3]}) == 3   # first three samples: three different files
    assert len({file_of(v) for v, _ in seq[:5]}) == 1   # sequential: one file at a time


def test_slice_feature_map_count_keeps_only_the_count():
    fm = _expanded_fm(6)
    idx, new = slice_feature_map(fm, {"particles": "count"})
    assert idx.tolist() == [18, 19, 20]  # the particle count (col 18), then met; no particle slot
    assert new["particles"]["topk"] == 0 and new["particles"]["count"] is True
    assert (new["particles"]["start"], new["particles"]["end"]) == (0, 1)
    assert (new["met"]["start"], new["met"]["end"]) == (1, 3)
    assert fm["particles"]["topk"] == 6  # the input map is not modified
    with pytest.raises(ValueError):
        slice_feature_map(fm, {"met": "count"})  # met has no count column


@pytest.mark.parametrize("interleave_files", [1, 18])
def test_training_events_are_the_same_in_every_run(tmp_path, interleave_files):
    """More events stored than the per-class limit: the limit must pick the same events whatever the
    seed and the directory listing order; only the order they come in may change."""
    import os
    import random

    sizes = {"a": [50, 50, 50], "b": [40, 70], "c": [100, 5]}
    for lab, (c, ns) in enumerate(sizes.items()):
        (tmp_path / c).mkdir()
        for f, n in enumerate(ns):
            np.save(tmp_path / c / f"s{f}_x.npy", np.arange(n, dtype=np.float32)[:, None] + 1000 * lab + 100 * f)
            np.save(tmp_path / c / f"s{f}_y.npy", np.full(n, lab))
    kw = dict(per_class_limit=90, classnames=list(sizes), folder_map={c: c for c in sizes},
              interleave_files=interleave_files)
    events = lambda ds: [(float(x[0]), int(y)) for x, y in ds]
    runs = {seed: events(LocalVectorDataset(str(tmp_path), shuffle_seed=seed, **kw)) for seed in range(8)}
    # whole files in sorted order, then the first rows of the next: a = s0 + 40 of s1, b = s0 + 50 of s1, c = 90 of s0
    want = sorted([(float(i), 0) for i in range(50)] + [(100.0 + i, 0) for i in range(40)]
                  + [(1000.0 + i, 1) for i in range(40)] + [(1100.0 + i, 1) for i in range(50)]
                  + [(2000.0 + i, 2) for i in range(90)])
    assert all(sorted(r) == want for r in runs.values())
    assert len({tuple(r) for r in runs.values()}) > 1           # the order does follow the seed
    assert runs[3] == events(LocalVectorDataset(str(tmp_path), shuffle_seed=3, **kw))
    # without a seed the order comes from Python's global generator (seeded by L.seed_everything)
    random.seed(5); first = events(LocalVectorDataset(str(tmp_path), **kw))
    random.seed(5); again = events(LocalVectorDataset(str(tmp_path), **kw))
    assert first == again and sorted(first) == want
    # validation / test (no shuffling) and a reversed directory listing: same events, same order
    plain = events(LocalVectorDataset(str(tmp_path), shuffle_file_order=False, **kw))
    listdir = os.listdir
    try:
        os.listdir = lambda d: sorted(listdir(d), reverse=True)
        assert events(LocalVectorDataset(str(tmp_path), shuffle_file_order=False, **kw)) == plain
        assert sorted(events(LocalVectorDataset(str(tmp_path), shuffle_seed=0, **kw))) == want
    finally:
        os.listdir = listdir
    assert sorted(plain) == want


@pytest.mark.parametrize("interleave_files", [1, 18])
def test_per_class_limit_does_not_depend_on_num_workers(tmp_path, interleave_files):
    """Classes with fewer files than workers must still deliver their full per-class limit."""
    sizes = {"a": [50, 50], "b": [30, 40, 50], "c": [100], "d": [20, 20]}   # d has less than the limit
    for lab, (c, ns) in enumerate(sizes.items()):
        (tmp_path / c).mkdir()
        for f, n in enumerate(ns):
            np.save(tmp_path / c / f"s{f}_x.npy", np.arange(n, dtype=np.float32)[:, None] + 1000 * lab + 100 * f)
            np.save(tmp_path / c / f"s{f}_y.npy", np.full(n, lab))
    ds = LocalVectorDataset(str(tmp_path), per_class_limit=90, classnames=list(sizes),
                            folder_map={c: c for c in sizes}, interleave_files=interleave_files)
    seen = {}
    for nw in (0, 1, 3, 6):
        got = [(float(x), int(y)) for xb, yb in DataLoader(ds, batch_size=7, num_workers=nw) for x, y in zip(xb[:, 0], yb)]
        assert np.bincount([y for _, y in got]).tolist() == [90, 90, 90, 40]
        seen[nw] = sorted(got)
        assert len(set(got)) == len(got)                # no event twice
    assert all(s == seen[0] for s in seen.values())     # same events for every worker count


def test_every_worker_gets_every_class_evenly(tmp_path, monkeypatch):
    """Workers must see the same class mix and finish together; otherwise the last optimizer steps of
    each epoch train on a few classes only."""
    sizes = {f"c{i}": ns for i, ns in enumerate([[600, 600], [200, 500, 500], [900, 300], [1200], [700, 100, 400]])}
    for lab, (c, ns) in enumerate(sizes.items()):
        (tmp_path / c).mkdir()
        for f, n in enumerate(ns):
            np.save(tmp_path / c / f"s{f}_x.npy", np.arange(n, dtype=np.float32)[:, None])
            np.save(tmp_path / c / f"s{f}_y.npy", np.full(n, lab))
    ds = LocalVectorDataset(str(tmp_path), per_class_limit=1200, classnames=list(sizes),
                            folder_map={c: c for c in sizes}, interleave_files=5)
    # files alternate between classes, so any window of open files covers all of them
    assert len({d for d, _, _ in ds.file_plan[:5]}) == 5
    for w in range(6):
        info = type("Info", (), {"id": w, "num_workers": 6})()
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda info=info: info)
        counts = np.bincount([int(y) for _, y in ds], minlength=5)
        assert abs(counts - 200).max() <= 3             # 1200 / 6 workers, +-1 per file
    monkeypatch.undo()
    # end to end: the last 10% of an epoch still holds every class in roughly equal numbers
    ys = np.concatenate([yb.numpy() for _, yb in DataLoader(ShuffleBuffer(ds, 5000), batch_size=20, num_workers=6)])
    assert len(ys) == 6000
    assert np.bincount(ys[-600:], minlength=5).min() > 60    # 120 expected


def test_interleave_keeps_one_file_per_class_open(tmp_path):
    """Classes with different file sizes (v2: 5k-event QCD files, 10k elsewhere) must stay evenly
    mixed without relying on the shuffle buffer."""
    sizes = {"a": [300] * 4, "b": [150] * 8, "c": [300] * 4}
    for lab, (c, ns) in enumerate(sizes.items()):
        (tmp_path / c).mkdir()
        for f, n in enumerate(ns):
            np.save(tmp_path / c / f"s{f}_x.npy", np.zeros((n, 1), dtype=np.float32))
            np.save(tmp_path / c / f"s{f}_y.npy", np.full(n, lab))
    ds = LocalVectorDataset(str(tmp_path), per_class_limit=1200, classnames=list(sizes),
                            folder_map={c: c for c in sizes}, interleave_files=3)
    ys = np.array([int(y) for _, y in ds])
    assert len(ys) == 3600
    for i in range(0, 3600, 30):                        # exact round-robin over the three classes
        assert np.bincount(ys[i:i + 30], minlength=3).tolist() == [10, 10, 10]
