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
    a = lambda *extra: [*extra, "--code-ref", "abc123", "--owner", "ug", "--wandb-entity", "ent",
                        "--event-counts", str(p), "--", *ov]
    parse = lambda args: yaml.safe_load(_render(args))

    def _render(args):
        out = tmp_path / "job.yaml"
        k8s_jobs.main(args[:-len(ov) - 1] + ["-o", str(out), "--"] + ov)
        return out.read_text()

    vec = parse(a("vectorize", "--source", "hf", "--files-per-pod", "2"))
    s = vec["spec"]
    assert vec["metadata"]["name"] == "zz-c2v-ug-vectorize-t2-test"
    assert vec["metadata"]["annotations"]["collide2v/label"] == "t2 test"
    assert s["completionMode"] == "Indexed" and s["completions"] == 3  # 5 files / 2 per pod
    c = s["template"]["spec"]["containers"][0]
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["NUM_CHUNKS"] == "3" and env["CODE_REF"] == "abc123"
    assert "k8s_task.py vectorize --source hf -- " in c["command"][2]
    last = c["command"][2].strip().splitlines()[-1]
    words = shlex.split(last.split(" 2>&1 | tee")[0])
    assert words[-len(ov):] == ov  # overrides survive shell quoting
    assert "tee -a /data/logs/jobs/zz-c2v-ug-vectorize-t2-test-${JOB_COMPLETION_INDEX}.log" in last
    assert c["resources"]["limits"]["memory"] == "9830Mi"
    vols = {v["name"]: v for v in s["template"]["spec"]["volumes"]}
    assert vols["data"]["persistentVolumeClaim"]["claimName"] == "collide2v-data"

    tr = parse(a("train", "--gpu-product", "NVIDIA-A100-SXM4-80GB"))
    c = tr["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["limits"]["nvidia.com/gpu"] == 1 and "src/train.py" in c["command"][2]
    assert "logger=wandb" in c["command"][2]
    env = {e["name"]: e for e in c["env"]}
    assert env["WANDB_API_KEY"]["valueFrom"]["secretKeyRef"] == {"name": "zz-c2v-wandb-ug", "key": "api-key"}
    assert "value" not in env["WANDB_API_KEY"]  # key never in the manifest
    assert env["WANDB_ENTITY"]["value"] == "ent" and env["C2V_STATUS_FILE"]["value"].endswith(".json")
    assert tr["metadata"]["annotations"]["collide2v/wandb-url"].startswith("https://wandb.ai/ent/collide2v/runs/")
    # checkpoints go to the pod's local disk unless asked otherwise or the caller already chose a folder
    cmd = lambda job: job["spec"]["template"]["spec"]["containers"][0]["command"][2]
    local = "callbacks.model_checkpoint.dirpath=/scratch/checkpoints"
    assert cmd(tr).count(local) == 1
    assert local not in cmd(parse(a("train", "--checkpoints-on-volume")))
    assert "dirpath" not in cmd(vec)
    ov.append("callbacks.model_checkpoint.dirpath=/data/mine")
    assert local not in cmd(parse(a("train"))) and "dirpath=/data/mine" in cmd(parse(a("train")))
    ov.pop()
    a100 = parse(a("train", "--gpu-resource", "nvidia.com/a100", "--logger", "csv"))
    c = a100["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["requests"]["nvidia.com/a100"] == 1 and "nvidia.com/gpu" not in c["resources"]["requests"]
    assert "logger=csv" in c["command"][2] and "WANDB_API_KEY" not in {e["name"] for e in c["env"]}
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


def test_status_file_callback(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace

    from src.callbacks.status_file import StatusFile

    monkeypatch.delenv("C2V_STATUS_FILE", raising=False)
    assert StatusFile().path is None  # no-op without the env var
    out = tmp_path / "runs" / "job.json"
    monkeypatch.setenv("C2V_STATUS_FILE", str(out))
    monkeypatch.setenv("C2V_JOB_NAME", "zz-c2v-x-train-l")
    cb = StatusFile()
    tr = SimpleNamespace(global_rank=0, current_epoch=3, max_epochs=50, global_step=120, sanity_checking=False,
                         loggers=[], default_root_dir="/data/logs/run",
                         callback_metrics={"val/acc": torch.tensor(0.75), "val/loss": torch.tensor(float("nan"))})
    cb.on_fit_start(tr, None)
    cb.on_validation_epoch_end(tr, None)
    rec = json.loads(out.read_text())
    assert rec["job"] == "zz-c2v-x-train-l" and rec["epoch"] == 3 and rec["phase"] == "training"
    assert rec["metrics"] == {"val/acc": 0.75}  # NaN dropped
    cb.on_exception(tr, None, RuntimeError("boom"))
    assert json.loads(out.read_text())["phase"] == "failed"


def test_a100_cap():
    import types
    kj = k8s_jobs

    def pod(owner, phase, n, res="nvidia.com/a100"):
        return {"metadata": {"labels": {"owner": owner}}, "status": {"phase": phase},
                "spec": {"containers": [{"resources": {"requests": {res: str(n)}}}]}}
    pods = [pod("zihanzhao", "Running", 2), pod("zihanzhao", "Pending", 1), pod("zihanzhao", "Succeeded", 4),
            pod("zihanzhao", "Running", 1, "nvidia.com/gpu"), pod("alan", "Running", 4)]
    assert kj.a100_in_use(pods, "zihanzhao") == 3
    assert kj.a100_in_use(pods, "alan") == 4
    a = types.SimpleNamespace(stage="train", gpu_resource="nvidia.com/a100", owner="zihanzhao", gpus=1, a100_cap=4)
    kj.check_a100_cap(a, pods)  # 3 + 1 <= 4
    a.gpus = 2
    with pytest.raises(SystemExit):
        kj.check_a100_cap(a, pods)
    a.gpu_resource = "nvidia.com/gpu"
    kj.check_a100_cap(a, pods)  # generic GPUs are not capped


def test_status_page_summary_and_render(tmp_path):
    from scripts import status_page as sp
    job = {"metadata": {"name": "zz-c2v-a-train-x", "creationTimestamp": "2026-12-21T00:00:00Z",
                        "labels": {"stage": "train", "owner": "a"},
                        "annotations": {"collide2v/label": "x", "collide2v/code-ref": "abcdef123456"}},
           "spec": {"completions": 1}, "status": {"active": 1}}
    pend = {"metadata": {"labels": {"job-name": "zz-c2v-a-train-x"}, "creationTimestamp": "2026-12-21T00:00:00Z"},
            "status": {"phase": "Pending", "conditions": [{"type": "PodScheduled", "status": "False",
                                                          "message": "0/9 nodes: Insufficient nvidia.com/a100"}]}}
    j = sp.summarise_job(job, [pend])
    assert j["state"] == "pending" and "Insufficient" in j["reasons"][0] and j["commit"] == "abcdef12"
    hist = sp.update_history(tmp_path / "h.json", [j])
    hist = sp.update_history(tmp_path / "h.json", [])  # deleted from the cluster: kept, marked
    assert hist[0]["gone"] and hist[0]["state"] == "deleted"
    page = sp.render([j], [], None)
    assert "zz-c2v-a-train-x" in page and "Needs attention" in page and "<script" not in page


def test_status_page_a100_quota():
    from scripts import status_page as sp

    def pod(name, phase, n, labels=None, env=None):
        c = {"resources": {"requests": {"nvidia.com/a100": str(n)} if n else {}}, "env": env or []}
        return {"metadata": {"name": name, "labels": labels or {}}, "spec": {"containers": [c]}, "status": {"phase": phase}}

    quotas = [{"status": {"hard": {"pods": "300"}, "used": {"pods": "12"}}},
              {"status": {"hard": {"requests.nvidia.com/a100": "26"}, "used": {"requests.nvidia.com/a100": "9"}}}]
    pods = [pod("zz-c2v-a-train-x-abc", "Running", 1, {"app": "collide2v", "owner": "a"}),
            pod("zz-c2v-a-train-y-abc", "Pending", 1, {"app": "collide2v", "owner": "a"}),
            pod("xy-big-job-1", "Running", 2, env=[{"name": "TOKEN", "value": "do-not-show"}]),
            pod("xy-other-2", "Pending", 4), pod("qq-solo", "Running", 1),
            pod("xy-done", "Succeeded", 8), pod("cpu-only", "Running", 0)]
    a = sp.a100_summary(quotas, pods, {"xy-": "X. Why"})
    assert (a["hard"], a["used"]) == (26, 9)
    assert a["groups"] == [{"who": "X. Why", "running": 2, "pending": 4},
                           {"who": "a (COLLIDE-2V)", "running": 1, "pending": 1},
                           {"who": "qq-*", "running": 1, "pending": 0}]
    assert sp.a100_summary(quotas, pods)["groups"][0]["who"] == "xy-*"     # no display names given
    assert sp.a100_summary(None, pods) is None                              # quota not readable
    page = sp.render([], [], None, a)
    assert "A100 quota" in page and "9 / 26" in page and "X. Why" in page and ">17<" in page
    # only counts of other projects' pods reach the page
    assert "xy-big-job" not in page and "do-not-show" not in page and "<script" not in page
    assert "A100 quota" not in sp.render([], [], None)
