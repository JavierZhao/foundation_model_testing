"""Classes made of several dataset folders (COLLIDE-2V v2.0 HT / mass bins) and the
dataset_version filter of the event-count scan. All on small made-up files."""
import json
import os

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from scripts import k8s_task
from src.data.class_folders import bin_shares, class_folders, entry_source, parse_entry
from src.data.datasets import LocalVectorDataset
from src.data.utils import get_all_cols, has_enough_events, make_split_manifest, vectorize_to_local
from src.utils.nEvents_scan import scan_parquet_nevent as scan

SPLITS = ("train", "val", "test")
P2F = {"A": "FolderA", "QCD": ["QCD_lo", "QCD_hi"], "DY": ["DY_1", "DY_2", "DY_3"]}


def _counts():
    return {"FolderA": {f"a{i}.parquet": 100 for i in range(12)},
            "QCD_lo": {f"lo{i}.parquet": 50 for i in range(40)},
            "QCD_hi": {f"hi{i}.parquet": 100 for i in range(10)},
            "DY_1": {f"d1_{i}.parquet": 100 for i in range(8)},
            "DY_2": {f"d2_{i}.parquet": 100 for i in range(8)},
            "DY_3": {f"d3_{i}.parquet": 100 for i in range(8)}}


def _events(counts, folder, entries):
    """{dataset folder: events} of manifest entries, honouring row caps."""
    out = {}
    for e in entries:
        src, fname = entry_source(folder, e)
        cap = parse_entry(e)[2]
        out[src] = out.get(src, 0) + (counts[src][fname] if cap is None else cap)
    return out


def test_class_folders_and_entries():
    fmap, sources = class_folders(P2F)
    assert fmap == {"A": "FolderA", "QCD": "QCD", "DY": "DY"}
    assert sources == {"QCD": ["QCD_lo", "QCD_hi"], "DY": ["DY_1", "DY_2", "DY_3"]}
    assert class_folders(P2F, ["A"]) == ({"A": "FolderA"}, {})
    with pytest.raises(ValueError, match="both be written"):
        class_folders({"QCD": ["x", "y"], "other": "QCD"})
    with pytest.raises(ValueError, match="twice"):
        class_folders({"QCD": ["x", "x"]})
    assert parse_entry("a.parquet") == (None, "a.parquet", None)
    assert parse_entry("QCD_lo/lo1.parquet") == ("QCD_lo/lo1.parquet", "lo1.parquet", None)
    assert parse_entry("QCD_lo/lo1.parquet:37") == ("QCD_lo/lo1.parquet", "lo1.parquet", 37)
    assert entry_source("QCD", "QCD_lo/lo1.parquet:37") == ("QCD_lo", "lo1.parquet")
    assert entry_source("FolderA", "a.parquet") == ("FolderA", "a.parquet")


def test_single_folder_manifest_is_unchanged():
    """Configs without merged classes must give the manifest they gave before this feature
    (the expected value was produced by the previous make_split_manifest)."""
    fl = {"A": {f"a{i}.parquet": 900 + 7 * i for i in range(12)}, "B": {f"b{i}.parquet": 500 for i in range(9)}, "C": {}}
    expected = {
        "A": {"train": ["a0.parquet", "a7.parquet", "a6.parquet", "a9.parquet"],
              "val": ["a11.parquet", "a3.parquet"], "test": ["a5.parquet", "a2.parquet"]},
        "B": {"train": ["b4.parquet", "b8.parquet", "b2.parquet", "b6.parquet", "b5.parquet", "b1.parquet"],
              "val": ["b7.parquet", "b3.parquet"], "test": ["b0.parquet"]},
        "C": {"train": [], "val": [], "test": []},
    }
    assert make_split_manifest(fl, [3000, 1000, 1000], ["A", "B", "C"], seed=42) == expected
    fmap, sources = class_folders({"a": "A", "b": "B", "c": "C"})
    assert make_split_manifest(fl, [3000, 1000, 1000], [fmap[c] for c in "abc"], seed=42,
                               sources=sources, bin_weights=None) == expected


def test_pooled_manifest_draws_from_all_folders():
    counts = _counts()
    fmap, sources = class_folders(P2F)
    m = make_split_manifest(counts, [1500, 300, 300], [fmap[c] for c in P2F], sources=sources)
    assert all("/" not in e for s in SPLITS for e in m["FolderA"][s])
    used = [e for s in SPLITS for e in m["QCD"][s]]
    assert len(used) == len(set(used)) and all(parse_entry(e)[2] is None for e in used)
    assert {entry_source("QCD", e)[0] for e in m["QCD"]["train"]} == {"QCD_lo", "QCD_hi"}
    for s, target in zip(SPLITS, [1500, 300, 300]):
        got = sum(_events(counts, "QCD", m["QCD"][s]).values())
        assert target <= got < target + 100   # whole files: overshoot below one file


@pytest.mark.parametrize("weights,expect", [
    ("equal", {"QCD_lo": 0.5, "QCD_hi": 0.5}),
    ({"QCD_lo": 3, "QCD_hi": 1}, {"QCD_lo": 0.75, "QCD_hi": 0.25}),
])
def test_weighted_manifest_is_exact_in_every_split(weights, expect):
    counts = _counts()
    fmap, sources = class_folders(P2F)
    targets = [730, 110, 90]
    m = make_split_manifest(counts, targets, [fmap[c] for c in P2F], sources=sources,
                            bin_weights={"QCD": weights, "DY": "equal"})
    used = [parse_entry(e)[0] for s in SPLITS for e in m["QCD"][s]]
    assert len(used) == len(set(used))   # no file in two splits
    for s, target in zip(SPLITS, targets):
        ev = _events(counts, "QCD", m["QCD"][s])
        assert sum(ev.values()) == target
        for src, frac in expect.items():
            assert abs(ev[src] - target * frac) <= 1
        dy = _events(counts, "DY", m["DY"][s])
        assert sum(dy.values()) == target and max(dy.values()) - min(dy.values()) <= 1


def test_bin_weights_errors():
    assert bin_shares("equal", ["a", "b", "c"], 10) == {"a": 4, "b": 3, "c": 3}
    assert bin_shares({"a": 1, "b": 0}, ["a", "b"], 7) == {"a": 7, "b": 0}
    with pytest.raises(ValueError, match="differ"):
        bin_shares({"a": 1}, ["a", "b"], 10)
    with pytest.raises(ValueError, match="'equal'"):
        bin_shares("xsec", ["a", "b"], 10)
    with pytest.raises(ValueError, match="not classes made of several folders"):
        make_split_manifest(_counts(), [100, 100, 100], ["FolderA"], bin_weights={"FolderA": "equal"})
    dup = {"x": {"same.parquet": 10}, "y": {"same.parquet": 10}}
    with pytest.raises(ValueError, match="in both"):
        make_split_manifest(dup, [10, 10, 10], ["C"], sources={"C": ["x", "y"]})


def test_weighted_manifest_warns_when_a_folder_runs_out(capsys):
    counts = {"lo": {"l0.parquet": 100}, "hi": {f"h{i}.parquet": 100 for i in range(9)}}
    m = make_split_manifest(counts, [200, 100, 100], ["C"], sources={"C": ["lo", "hi"]}, bin_weights={"C": "equal"})
    assert "out of files" in capsys.readouterr().out
    assert _events(counts, "C", m["C"]["train"]) == {"lo": 100, "hi": 100}
    assert _events(counts, "C", m["C"]["val"]) == {"hi": 50}


# ----------------------------------------------------------------------------- end to end

CONFIG = OmegaConf.create({"jets": {"cols": ["Jet_PT", "Jet_Eta"], "topk": 2, "count": True}})


def _write_parquet(path, n, offset, meta=None, extra=None):
    """n events; Jet_PT of event i starts at offset + i, so every event is identifiable."""
    arr = {"Jet_PT": ak.Array([[float(offset + i), 1.0] for i in range(n)]),
           "Jet_Eta": ak.Array([[0.5, -0.5] for _ in range(n)])}
    table = pa.table({k: ak.to_arrow(v, extensionarray=False) for k, v in arr.items()})
    if extra:
        table = table.append_column(*extra(n))
    if meta:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(table, path)


def _make_raw(tmp_path):
    raw = tmp_path / "raw"
    counts = {"FolderA": {}, "QCD_lo": {}, "QCD_hi": {}}
    for folder, n_files, n, base in [("FolderA", 6, 40, 0), ("QCD_lo", 8, 20, 10_000), ("QCD_hi", 6, 40, 20_000)]:
        for i in range(n_files):
            name = f"{folder}-RS{i}.parquet"
            _write_parquet(str(raw / folder / name), n, base + 100 * i)
            counts[folder][name] = n
    p = tmp_path / "counts.json"
    p.write_text(json.dumps(counts))
    return raw, counts, p


@pytest.mark.parametrize("weights", [None, {"QCD": "equal"}])
def test_vectorize_and_load_a_merged_class(tmp_path, monkeypatch, weights):
    raw, counts, counts_path = _make_raw(tmp_path)
    monkeypatch.setenv("FILE_EVENT_COUNTS", str(counts_path))
    classes = ["A", "QCD"]
    p2f = {"A": "FolderA", "QCD": ["QCD_lo", "QCD_hi"]}
    fmap, sources = class_folders(p2f, classes)
    targets = [90, 30, 30]
    vec = tmp_path / "vec"
    vectorize_to_local(base_dir=str(raw), config=CONFIG, class_names=classes, folder_map=fmap,
                       labels_map={"A": 0, "QCD": 1}, all_cols=get_all_cols(CONFIG), vlen=0,
                       tmp_vec_dir=str(tmp_path / "tmp"), eos_vec_dir=str(vec), split_counts=targets,
                       sources=sources, bin_weights=weights)
    manifest = json.loads((vec / "split_manifest.json").read_text())
    assert set(manifest) == {"FolderA", "QCD"}
    assert sorted(os.listdir(vec / "train")) == ["FolderA", "QCD"]   # one output folder per class

    for split, target in zip(SPLITS, targets):
        want = _events(counts, "QCD", manifest["QCD"][split])
        got = {"QCD_lo": 0, "QCD_hi": 0}
        for e in manifest["QCD"][split]:
            src, fname = entry_source("QCD", e)
            x = np.load(vec / split / "QCD" / fname.replace(".parquet", "_x.npy"))
            y = np.load(vec / split / "QCD" / fname.replace(".parquet", "_y.npy"))
            assert (y == 1).all() and len(x) == len(y)
            # leading-jet pT tells which dataset folder the rows came from, and they are the first rows
            lead = x[:, 0]
            assert ((lead >= 20_000) == (src == "QCD_hi")).all()
            assert (np.diff(lead) == 1).all() and lead[0] % 100 == 0
            got[src] += len(x)
        assert got == {**{"QCD_lo": 0, "QCD_hi": 0}, **want}
        if weights:
            assert got == {"QCD_lo": target // 2, "QCD_hi": target // 2}

    assert has_enough_events(str(vec), targets, classes, fmap, merged_folders=set(sources))
    # a missing file of the merged class is noticed even when files are row-capped
    victim = sorted((vec / "val" / "QCD").glob("*_x.npy"))[0]
    kept = np.load(victim)
    os.remove(victim)
    assert not has_enough_events(str(vec), targets, classes, fmap, merged_folders=set(sources)) or not weights
    np.save(victim, kept)

    ds = LocalVectorDataset(str(vec / "train"), per_class_limit=targets[0], shuffle_file_order=True,
                            classnames=classes, folder_map=fmap, interleave_files=2)
    labels = np.array([int(y) for _, y in ds])
    assert (labels == 0).sum() == targets[0] and (labels == 1).sum() == targets[0]


def test_k8s_task_entries_for_a_merged_class(tmp_path, monkeypatch):
    counts = {"HH_4b": {f"h{i}.parquet": 9000 for i in range(4)},
              "QCD_HT100to250": {f"q1_{i}.parquet": 5000 for i in range(6)},
              "QCD_HT250to500": {f"q2_{i}.parquet": 5000 for i in range(6)}}
    p = tmp_path / "counts.json"
    p.write_text(json.dumps(counts))
    monkeypatch.setenv("FILE_EVENT_COUNTS", str(p))
    ov = ["experiment=t2_puppi_weighted", "data.to_classify=[HH_4b, QCD_inclusive]",
          "data.process_to_folder.QCD_inclusive=[QCD_HT100to250, QCD_HT250to500]",
          "data.bin_weights={QCD_inclusive: equal}",
          "data.train_val_test_split_per_class=[9000,3000,3000]"]
    cfg = k8s_task.compose(ov)
    entries, manifest = k8s_task.vectorize_entries(cfg)
    assert set(manifest) == {"HH_4b", "QCD_inclusive"}
    qcd = [e for e in entries if e[0] == "QCD_inclusive"]
    assert {entry_source(f, e)[0] for f, _, e in qcd} == {"QCD_HT100to250", "QCD_HT250to500"}
    assert any(parse_entry(e)[2] == 4500 for _, s, e in qcd if s == "train")
    # outputs are looked for under the class folder, by file name
    vec = tmp_path / "vec"
    missing = k8s_task.missing_outputs(vec, qcd[:1], ".parquet")
    folder, split, entry = qcd[0]
    assert missing == [vec / split / "QCD_inclusive" / parse_entry(entry)[1].replace(".parquet", "_x.npy")]
    # the composed datamodule config accepts the new keys
    from hydra.utils import instantiate
    dm = instantiate(cfg.data)
    assert dm.folder["QCD_inclusive"] == "QCD_inclusive" and dm.sources["QCD_inclusive"] == ["QCD_HT100to250", "QCD_HT250to500"]


# ----------------------------------------------------------------------------- dataset_version scan

def _tag_footer(v):
    return {b"dataset_version": v.encode()}


def _tag_awkward(v):
    return {b"ak:parameters": json.dumps([{"optiontype_fields": []}, {"RecordArray": {"__metadata__": {
        "source_root": "/x/event.root", "nEvents": "7", "dataset_version": v}}}]).encode()}


def _tag_column(v):
    return lambda n: ("dataset_version", pa.array([v] * n))


def test_scan_filters_by_dataset_version(tmp_path):
    base = tmp_path / "prod"
    _write_parquet(str(base / "P" / "footer_v2.parquet"), 7, 0, meta=_tag_footer("collide2v_v2.0"))
    _write_parquet(str(base / "P" / "awkward_v2.parquet"), 8, 0, meta=_tag_awkward("collide2v_v2.0"))
    _write_parquet(str(base / "P" / "column_v2.parquet"), 9, 0, extra=_tag_column("collide2v_v2.0"))
    _write_parquet(str(base / "P" / "footer_v1.parquet"), 5, 0, meta=_tag_footer("collide2v_v1.0"))
    _write_parquet(str(base / "P" / "untagged.parquet"), 6, 0,
                   meta={b"ak:parameters": json.dumps([{"RecordArray": {"__metadata__": {"nEvents": "6"}}}]).encode()})
    _write_parquet(str(base / "Q1" / "q1.parquet"), 4, 0, meta=_tag_footer("collide2v_v2.0"))
    _write_parquet(str(base / "Q2" / "q2.parquet"), 3, 0, meta=_tag_footer("collide2v_v1.0"))
    p2f = {"p": "P", "q": ["Q1", "Q2"], "gone": "Missing"}

    out_all = tmp_path / "all.json"
    scan.scan_dataset(str(base), p2f, str(out_all), n_workers=2)
    assert json.loads(out_all.read_text()) == {
        "P": {"awkward_v2.parquet": 8, "column_v2.parquet": 9, "footer_v1.parquet": 5, "footer_v2.parquet": 7,
              "untagged.parquet": 6},
        "Q1": {"q1.parquet": 4}, "Q2": {"q2.parquet": 3}}

    out_v2 = tmp_path / "v2.json"
    seen = scan.scan_dataset(str(base), p2f, str(out_v2), n_workers=2, version="collide2v_v2.0")
    assert json.loads(out_v2.read_text()) == {
        "P": {"awkward_v2.parquet": 8, "column_v2.parquet": 9, "footer_v2.parquet": 7}, "Q1": {"q1.parquet": 4}, "Q2": {}}
    assert seen["P"] == {"collide2v_v2.0": 3, "collide2v_v1.0": 1, None: 1}

    out_one = tmp_path / "one.json"
    scan.scan_dataset(str(base), p2f, str(out_one), n_workers=1, version="collide2v_v1.0", folders=["Q2"])
    assert json.loads(out_one.read_text()) == {"Q2": {"q2.parquet": 3}}


# ----------------------------------------------------------------------------- the pod stages

JET_COLS = ["FullReco_JetPuppiAK4_PT", "FullReco_JetPuppiAK4_Eta", "FullReco_JetPuppiAK4_Phi", "FullReco_JetPuppiAK4_Mass"]


def _write_jets(path, n, seed, pt_scale):
    rng = np.random.default_rng(seed)
    cols = {c: ak.Array([list(map(float, rng.exponential(pt_scale, 3) + 20)) if c.endswith("_PT")
                         else list(map(float, rng.normal(0, 1, 3))) for _ in range(n)]) for c in JET_COLS}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table({k: ak.to_arrow(v, extensionarray=False) for k, v in cols.items()}), path)


def test_pod_stages_end_to_end_with_a_merged_class(tmp_path, monkeypatch):
    """scripts/k8s_task.py vectorize + preprocess (the real job scripts, as the pods run them) and
    the datamodule, for one plain class and one class made of two folders with equal weights."""
    raw, counts = tmp_path / "raw", {}
    for k, (folder, n_files, n, scale) in enumerate([("HH_4b", 4, 40, 50), ("QCD_HT100to250", 5, 30, 20),
                                                     ("QCD_HT250to500", 5, 30, 200)]):
        counts[folder] = {}
        for i in range(n_files):
            name = f"{folder}-NEVENT{n}-RS{i}.parquet"
            _write_jets(str(raw / folder / name), n, seed=100 * k + i, pt_scale=scale)
            counts[folder][name] = n
    cpath = tmp_path / "counts.json"
    cpath.write_text(json.dumps(counts))
    monkeypatch.setenv("FILE_EVENT_COUNTS", str(cpath))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
    (tmp_path / "scratch").mkdir()
    targets = [70, 26, 26]
    ov = ["experiment=t2_puppi_weighted", "data.label=mf_test",
          f"paths.dataset_dir={raw}", f"paths.eos_data_dir={tmp_path / 'processed'}", f"paths.tmp_data_dir={tmp_path / 'tmp'}",
          "data.to_classify=[HH_4b, QCD_inclusive]",
          "data.process_to_folder.QCD_inclusive=[QCD_HT100to250, QCD_HT250to500]",
          "data.bin_weights={QCD_inclusive: equal}",
          f"data.train_val_test_split_per_class={targets}",
          "~data.datasets_config.particles", "~data.datasets_config.electrons", "~data.datasets_config.muons",
          "~data.datasets_config.photons", "~data.datasets_config.puppi_met",
          f"data.datasets_config.jets.cols=[{', '.join(JET_COLS)}]", "data.datasets_config.jets.topk=3",
          "~preprocess.section_transforms"]
    k8s_task.main(["vectorize", "--index", "0", "--num-chunks", "1", "--", *ov])
    k8s_task.main(["preprocess", "--index", "0", "--num-chunks", "1", "--", *ov])

    pre = tmp_path / "processed" / "mf_test" / "preprocessed"
    assert sorted(os.listdir(pre / "train")) == ["HH_4b", "QCD_inclusive"]
    for split, target in zip(SPLITS, targets):
        per_bin = {}
        for f in (pre / split / "QCD_inclusive").glob("*_y.npy"):
            y = np.load(f)
            assert (y == 1).all()
            per_bin[f.name.split("-")[0]] = per_bin.get(f.name.split("-")[0], 0) + len(y)
        assert per_bin == {"QCD_HT100to250": target // 2, "QCD_HT250to500": target // 2}

    from hydra.utils import instantiate
    dm = instantiate(k8s_task.compose(ov).data)
    dm.setup("fit")
    for stream, target in [(dm.trainstream, targets[0]), (dm.valstream, targets[1]), (dm.teststream, targets[2])]:
        labels = np.array([int(y) for _, y in stream])
        assert (labels == 0).sum() == target and (labels == 1).sum() == target
