"""Tests for the NRP / Kubernetes pipeline pieces: sharding, manifests, Job rendering, HF helpers."""

import io
import json
import shlex

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from scripts import k8s_jobs, k8s_task
from src.data import hf_source


def test_my_share_partitions_entries():
    entries = [(f"f{i % 3}", "train", f"s{i}.parquet") for i in range(23)]
    shares = [k8s_task.my_share(entries, i, 5) for i in range(5)]
    flat = [e for s in shares for e in s]
    assert sorted(flat) == sorted(entries) and len(flat) == len(set(flat))
    assert max(map(len, shares)) - min(map(len, shares)) <= 1
    with pytest.raises(ValueError):
        k8s_task.my_share(entries, 5, 5)


def test_to_manifest_and_missing_outputs(tmp_path):
    entries = [("A", "train", "a1.parquet"), ("A", "val", "a2.parquet"), ("B", "test", "b1.parquet")]
    m = k8s_task.to_manifest(entries)
    assert m == {"A": {"train": ["a1.parquet"], "val": ["a2.parquet"], "test": []},
                 "B": {"train": [], "val": [], "test": ["b1.parquet"]}}
    (tmp_path / "train" / "A").mkdir(parents=True)
    (tmp_path / "train" / "A" / "a1_x.npy").write_bytes(b"")
    missing = k8s_task.missing_outputs(tmp_path, entries, ".parquet")
    assert [p.name for p in missing] == ["a2_x.npy", "b1_x.npy"]


def test_vectorize_entries_deterministic(tmp_path, monkeypatch):
    counts = {"HH_4b": {f"h{i}.parquet": 9000 for i in range(4)},
              "VBFHbb": {f"v{i}.parquet": 9000 for i in range(4)}}
    p = tmp_path / "counts.json"
    p.write_text(json.dumps(counts))
    monkeypatch.setenv("FILE_EVENT_COUNTS", str(p))
    ov = ["experiment=t2_puppi_weighted", "data.to_classify=[HH_4b, VBFHbb]",
          "data.train_val_test_split_per_class=[9000,9000,9000]"]
    e1, m1 = k8s_task.vectorize_entries(k8s_task.compose(ov))
    e2, _ = k8s_task.vectorize_entries(k8s_task.compose(ov))
    assert e1 == e2 == sorted(e1) and len(e1) == 6
    assert all(len(m1[f][s]) == 1 for f in m1 for s in ("train", "val", "test"))
    with pytest.raises(RuntimeError, match="No files"):
        k8s_task.vectorize_entries(k8s_task.compose(ov[:1] + ["data.to_classify=[gamma]"]))


def test_render_jobs(tmp_path, monkeypatch):
    counts = {"HH_4b": {f"h{i}.parquet": 9000 for i in range(9)}}
    p = tmp_path / "counts.json"
    p.write_text(json.dumps(counts))
    ov = ["experiment=t2_puppi_weighted", "data.to_classify=[HH_4b]",
          "data.train_val_test_split_per_class=[27000,9000,9000]", "data.label='t2 test'"]
    a = lambda *extra: [*extra, "--code-ref", "abc123", "--event-counts", str(p), "--", *ov]
    parse = lambda args: yaml.safe_load(_render(args))

    def _render(args):
        out = tmp_path / "job.yaml"
        k8s_jobs.main(args[:-len(ov) - 1] + ["-o", str(out), "--"] + ov)
        return out.read_text()

    vec = parse(a("vectorize", "--source", "hf", "--files-per-pod", "2"))
    s = vec["spec"]
    assert vec["metadata"]["name"] == "c2v-vectorize-t2-test"
    assert s["completionMode"] == "Indexed" and s["completions"] == 3  # 5 files / 2 per pod
    c = s["template"]["spec"]["containers"][0]
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["NUM_CHUNKS"] == "3" and env["CODE_REF"] == "abc123"
    assert "k8s_task.py vectorize --source hf -- " in c["command"][2]
    last = c["command"][2].strip().splitlines()[-1]
    assert shlex.split(last)[-len(ov):] == ov  # overrides survive shell quoting
    assert c["resources"]["limits"]["memory"] == "9830Mi"
    vols = {v["name"]: v for v in s["template"]["spec"]["volumes"]}
    assert vols["data"]["persistentVolumeClaim"]["claimName"] == "collide2v-data"

    tr = parse(a("train", "--gpu-product", "NVIDIA-A100-SXM4-80GB"))
    c = tr["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 1 and "src/train.py" in c["command"][2]
    terms = tr["spec"]["template"]["spec"]["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"]
    assert {"key": "nvidia.com/gpu.product", "operator": "In", "values": ["NVIDIA-A100-SXM4-80GB"]} in terms


def _parquet_bytes(n):
    buf = io.BytesIO()
    pq.write_table(pa.table({"x": list(range(n))}), buf)
    return buf.getvalue()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_hf_footer_count_and_download(tmp_path, monkeypatch):
    blob = _parquet_bytes(1234)

    def fake_open(url, headers=None, **kw):
        rng = (headers or {}).get("Range")
        if rng:
            return _Resp(blob[-int(rng.split("-")[-1]):])
        return _Resp(blob)

    monkeypatch.setattr(hf_source, "_open", fake_open)
    assert hf_source.remote_num_rows("F", "a.parquet") == 1234
    p = hf_source.download("F", "a.parquet", tmp_path, expected_size=len(blob))
    assert p.read_bytes() == blob and not list(p.parent.glob(".*part"))
    with pytest.raises(IOError):
        hf_source.download("F", "b.parquet", tmp_path, expected_size=len(blob) + 1)
    assert not (tmp_path / "F" / "b.parquet").exists() and not list((tmp_path / "F").glob(".*part"))


def test_k8s_name_and_scale():
    assert k8s_jobs.k8s_name("c2v", "Vectorize", "t2_puppi_w_k512") == "c2v-vectorize-t2-puppi-w-k512"
    assert len(k8s_jobs.k8s_name("x" * 100)) == 63
    assert k8s_jobs.scale("8Gi", 1.2) == "9830Mi" and k8s_jobs.scale("32Gi", 1.2) == "39321Mi"
    assert k8s_jobs.scale("2", 1.2) == "2.4"
