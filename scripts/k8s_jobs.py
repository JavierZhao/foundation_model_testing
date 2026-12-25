#!/usr/bin/env python3
"""Render (and optionally apply) Kubernetes Jobs for the pipeline on NRP Nautilus.

The NRP counterpart of scripts/submit_vectorization_jobs.py / submit_preprocessing_jobs.py:

    # 1. vectorize (Indexed Job; each pod downloads its HF shards first with --source hf)
    python scripts/k8s_jobs.py vectorize --source hf -- experiment=hf_pilot_t2_weighted paths=nrp
    # 2. after every vectorize pod has finished: fit normalization (pod 0) + apply (all pods)
    python scripts/k8s_jobs.py preprocess -- experiment=hf_pilot_t2_weighted paths=nrp
    # 3. train on one GPU
    python scripts/k8s_jobs.py train -- experiment=hf_pilot_t2_weighted paths=nrp trainer=gpu

Prints YAML (review it), or pass --apply to `kubectl apply` it, or -o FILE.
Each pod downloads this repo at --code-ref (default: the current HEAD, which must be pushed to
--code-repo) from GitHub, installs requirements.txt unless the image already has them
(--image with baked deps, see docker/Dockerfile), and runs scripts/k8s_task.py or src/train.py.
Everything else (data, outputs, logs) lives on the PVC mounted at /data (configs/paths/nrp.yaml).
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_IMAGE = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
DEFAULT_CODE_REPO = "JavierZhao/foundation_model_testing"
DEFAULT_COUNTS = "src/utils/nEvents_scan/hf_collide1m_file_event_counts.json"
LOCAL_CHECKPOINTS = "/scratch/checkpoints"  # on the pod's emptyDir
STAGE_DEFAULTS = {  # cpu, memory (requests; limits are 1.2x), scratch
    "vectorize": ("2", "8Gi", "20Gi"),
    "preprocess": ("2", "6Gi", "20Gi"),
    "train": ("8", "32Gi", "20Gi"),
}

BOOTSTRAP = r"""set -euo pipefail
mkdir -p /code && cd /code
python - <<'PY'
import io, os, tarfile, urllib.request
url = f"https://codeload.github.com/{os.environ['CODE_REPO']}/tar.gz/{os.environ['CODE_REF']}"
data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "collide2v"}), timeout=300).read()
with tarfile.open(fileobj=io.BytesIO(data)) as t:
    for m in t.getmembers():
        parts = m.name.split("/", 1)
        if len(parts) == 2 and parts[1]:
            m.name = parts[1]
            t.extract(m, "/code")
print("code:", os.environ["CODE_REPO"], os.environ["CODE_REF"])
PY
if [ "${COLLIDE2V_DEPS_BAKED:-0}" != "1" ]; then
  TORCH_PIN="torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
  # the pytorch images' system Python is "externally managed" (PEP 668); fine to override in a pod
  PIP_BREAK_SYSTEM_PACKAGES=1 pip install --no-cache-dir -q -r requirements.txt "setuptools<81" "$TORCH_PIN"
fi
mkdir -p /data/logs
"""


def k8s_name(*parts: str) -> str:
    name = re.sub(r"[^a-z0-9-]+", "-", "-".join(parts).lower()).strip("-")
    return name[:63].rstrip("-")


_BIN = {"Ki": 1 / 1024, "Mi": 1, "Gi": 1024, "Ti": 1024**2}


def scale(q: str, f: float) -> str:
    """Multiply a CPU or memory quantity; memory comes back as whole Mi (k8s rejects fractional bytes)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(\w*)", q)
    if not m:
        return q
    v, unit = float(m.group(1)) * f, m.group(2)
    if unit in _BIN:
        return f"{math.floor(v * _BIN[unit])}Mi"  # floor: NRP rejects limit/request > 1.2
    return f"{v:g}{unit}"


class _Dumper(yaml.SafeDumper):
    """Readable YAML: no anchors for repeated dicts, block style for multi-line strings."""

    def ignore_aliases(self, data):
        return True


def _str(dumper, s):
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None)


_Dumper.add_representer(str, _str)


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def head_is_pushed(ref: str) -> bool:
    try:
        out = subprocess.check_output(["git", "branch", "-r", "--contains", ref], cwd=REPO, text=True,
                                      stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False


def compose(overrides):
    from hydra import compose as hcompose, initialize_config_dir

    with initialize_config_dir(version_base="1.3", config_dir=str(REPO / "configs")):
        return hcompose("vectorize_preprocess.yaml", overrides=[o for o in overrides if not o.startswith("hydra.")])


def count_files(overrides, counts_path: str) -> int:
    """Number of shards the split manifest will select (same logic as scripts/k8s_task.py)."""
    os.environ["FILE_EVENT_COUNTS"] = str(REPO / counts_path)
    from scripts.k8s_task import vectorize_entries

    entries, _ = vectorize_entries(compose(overrides))
    return len(entries)


def pod_spec(a, command: str, cpu: str, mem: str, scratch: str, gpu: int, env: dict,
             secret_env: Optional[dict] = None) -> dict:
    """secret_env: {ENV_NAME: (secret name, key)}, injected by reference (values never in the YAML)."""
    env_list = [{"name": k, "value": str(v)} for k, v in env.items()]
    env_list += [{"name": k, "valueFrom": {"secretKeyRef": {"name": sec, "key": key}}}
                 for k, (sec, key) in (secret_env or {}).items()]
    resources = {
        "requests": {"cpu": cpu, "memory": mem},
        "limits": {"cpu": scale(cpu, 1.2), "memory": scale(mem, 1.2)},
    }
    if gpu:
        resources["requests"][a.gpu_resource] = gpu
        resources["limits"][a.gpu_resource] = gpu
    mounts = [{"name": "data", "mountPath": "/data"}, {"name": "scratch", "mountPath": "/scratch"}]
    volumes = [
        {"name": "data", "persistentVolumeClaim": {"claimName": a.pvc}},
        {"name": "scratch", "emptyDir": {"sizeLimit": scratch}},
    ]
    if gpu:
        mounts.append({"name": "dshm", "mountPath": "/dev/shm"})
        volumes.append({"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": a.shm}})
    terms = [{"key": "topology.kubernetes.io/region", "operator": "In", "values": [a.region]}]
    if gpu and a.gpu_product:  # only meaningful for the generic nvidia.com/gpu resource
        terms.append({"key": "nvidia.com/gpu.product", "operator": "In", "values": a.gpu_product})
    return {
        "restartPolicy": "Never",
        "containers": [{
            "name": "main",
            "image": a.image,
            "command": ["bash", "-c", BOOTSTRAP + command],
            "env": env_list,
            "resources": resources,
            "volumeMounts": mounts,
        }],
        "volumes": volumes,
        "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
            "nodeSelectorTerms": [{"matchExpressions": terms}]}}},
    }


A100 = "nvidia.com/a100"


def a100_in_use(pods: list, owner: str) -> int:
    """A100s requested by an owner's pending or running collide2v pods."""
    n = 0
    for p in pods:
        if (p["metadata"].get("labels") or {}).get("owner") != k8s_name(owner):
            continue
        if p.get("status", {}).get("phase") not in ("Pending", "Running"):
            continue
        for c in p["spec"].get("containers", []):
            n += int(((c.get("resources") or {}).get("requests") or {}).get(A100, 0))
    return n


def check_a100_cap(a, live_pods: Optional[list] = None) -> None:
    """Refuse a submission that would take the owner over the agreed A100 share (pending pods count)."""
    if a.stage != "train" or a.gpu_resource != A100:
        return
    if live_pods is None:
        out = subprocess.check_output(["kubectl", "get", "pods", "-l", "app=collide2v", "-o", "json"], timeout=60)
        live_pods = json.loads(out)["items"]
    used = a100_in_use(live_pods, a.owner)
    if used + a.gpus > a.a100_cap:
        sys.exit(f"refused: {a.owner} has {used} A100(s) pending/running; {a.gpus} more would exceed the cap of "
                 f"{a.a100_cap} (agreed share; see docs/onboarding.md). Wait for a job to finish, or use "
                 f"--gpu-resource nvidia.com/gpu (no cap).")


def default_wandb_entity() -> Optional[str]:
    """$WANDB_ENTITY, else the logged-in user's default entity (nothing account-specific is committed)."""
    if os.environ.get("WANDB_ENTITY"):
        return os.environ["WANDB_ENTITY"]
    try:
        import wandb

        return wandb.Api().default_entity
    except Exception:
        return None


def render(a) -> dict:
    overrides = list(a.overrides)
    if a.stage == "train" and a.logger != "config" and not any(o.split("=")[0].lstrip("+~") == "logger" for o in overrides):
        overrides.append(f"logger={a.logger}")
    cfg = compose(overrides)
    if a.stage == "train" and not a.checkpoints_on_volume:
        # Writing a checkpoint per epoch to the volume has stalled training on slow nodes: write them to
        # the pod's local disk; the copy_best_checkpoint callback puts the best one on the volume.
        cbs = cfg.get("callbacks") or {}
        chosen = any(o.split("=")[0].lstrip("+~") == "callbacks.model_checkpoint.dirpath" for o in overrides)
        if not chosen and cbs.get("model_checkpoint") and cbs.get("copy_best_checkpoint"):
            overrides.append(f"callbacks.model_checkpoint.dirpath={LOCAL_CHECKPOINTS}")
    label = cfg.data.label
    name = a.name or k8s_name("zz-c2v", a.owner, a.stage, label)
    ref = a.code_ref or git_head()
    cpu, mem, scratch = STAGE_DEFAULTS[a.stage]
    cpu, mem, scratch = a.cpu or cpu, a.memory or mem, a.scratch or scratch
    env = {
        "CODE_REPO": a.code_repo, "CODE_REF": ref, "PROJECT_ROOT": "/code", "TMPDIR": "/scratch",
        "FILE_EVENT_COUNTS": f"/code/{a.event_counts}", "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": cpu, "MKL_NUM_THREADS": cpu,
    }
    env.update({"C2V_JOB_NAME": name, "C2V_STATUS_FILE": f"/data/status/runs/{name}.json"})
    meta_labels = {"app": "collide2v", "owner": k8s_name(a.owner), "stage": a.stage, "label": k8s_name(label)}
    annotations = {"collide2v/label": str(label), "collide2v/code-ref": ref, "collide2v/owner": a.owner}
    ov = shlex.join(overrides)
    # keep a copy of the pod log on the PVC: Jobs (and their logs) vanish at the TTL
    log = f"/data/logs/jobs/{name}" + ("-${JOB_COMPLETION_INDEX}" if a.stage != "train" else "") + ".log"
    tee = f" 2>&1 | tee -a {log}\n"
    secret_env = {}

    if a.stage == "train":
        if any(o == "logger=wandb" for o in overrides):
            entity = a.wandb_entity or default_wandb_entity()
            run_id = k8s_name(name[:48], time.strftime("%y%m%d%H%M%S"))
            env.update({"WANDB_PROJECT": a.wandb_project, "WANDB_NAME": name, "WANDB_RUN_ID": run_id,
                        "WANDB_NOTES": f"job {name}; label {label}; commit {ref[:10]}; owner {a.owner}"})
            if entity:
                env["WANDB_ENTITY"] = entity
                annotations["collide2v/wandb-url"] = f"https://wandb.ai/{entity}/{a.wandb_project}/runs/{run_id}"
            secret_env["WANDB_API_KEY"] = (a.wandb_secret or f"zz-c2v-wandb-{k8s_name(a.owner)}", "api-key")
        command = f"mkdir -p /data/logs/jobs /data/status/runs\npython src/train.py {ov}{tee}"
        spec = {"backoffLimit": 0, "template": {"metadata": {"labels": meta_labels},
                "spec": pod_spec(a, command, cpu, mem, scratch, a.gpus, env, secret_env)}}
    else:
        n_files = count_files(overrides, a.event_counts)
        n = a.num_chunks or max(1, math.ceil(n_files / a.files_per_pod))
        env["NUM_CHUNKS"] = n
        src = f" --source {a.source}" if a.stage == "vectorize" else ""
        command = f"mkdir -p /data/logs/jobs\npython scripts/k8s_task.py {a.stage}{src} -- {ov}{tee}"
        spec = {
            "completions": n, "parallelism": min(n, a.parallelism), "completionMode": "Indexed",
            "backoffLimitPerIndex": a.retries, "maxFailedIndexes": n,
            "template": {"metadata": {"labels": meta_labels}, "spec": pod_spec(a, command, cpu, mem, scratch, 0, env)},
        }
        print(f"# {a.stage}: {n_files} files -> {n} pods (parallelism {min(n, a.parallelism)})", file=sys.stderr)
    spec["ttlSecondsAfterFinished"] = a.ttl_days * 86400
    return {
        "apiVersion": "batch/v1", "kind": "Job",
        "metadata": {"name": name, "labels": meta_labels, "annotations": annotations},
        "spec": spec,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["vectorize", "preprocess", "train"])
    ap.add_argument("--source", choices=["none", "hf"], default="none", help="vectorize: download raw shards first")
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--code-repo", default=DEFAULT_CODE_REPO, help="GitHub owner/repo the pods download")
    ap.add_argument("--code-ref", default=None, help="commit/branch/tag (default: current HEAD)")
    ap.add_argument("--event-counts", default=DEFAULT_COUNTS, help="repo-relative FILE_EVENT_COUNTS json")
    ap.add_argument("--files-per-pod", type=int, default=4)
    ap.add_argument("--num-chunks", type=int, default=None, help="pods (default: files / files-per-pod)")
    ap.add_argument("--parallelism", type=int, default=20, help="pods running at once")
    ap.add_argument("--retries", type=int, default=2, help="retries per pod index")
    ap.add_argument("--cpu"), ap.add_argument("--memory"), ap.add_argument("--scratch")
    ap.add_argument("--gpus", type=int, default=1, help="train only")
    ap.add_argument("--gpu-resource", default="nvidia.com/gpu",
                    help="train: GPU resource name; NRP names some models separately, e.g. nvidia.com/a100, "
                         "nvidia.com/a40, nvidia.com/rtxa6000 (an A100 request as nvidia.com/gpu never schedules)")
    ap.add_argument("--a100-cap", type=int, default=int(os.environ.get("C2V_A100_CAP", 4)),
                    help="train: most A100s one owner may have pending or running (agreed share: 4)")
    ap.add_argument("--gpu-product", nargs="*", default=None, help="train: allowed nvidia.com/gpu.product values")
    ap.add_argument("--shm", default="16Gi", help="train: /dev/shm size for DataLoader workers")
    ap.add_argument("--checkpoints-on-volume", action="store_true",
                    help="train: write every checkpoint (best and last.ckpt) straight to the volume, as before. "
                         "Default: checkpoints stay on the pod's local disk and the best one is copied to the "
                         "run's checkpoints folder on the volume when the fit ends or fails")
    ap.add_argument("--pvc", default="collide2v-data")
    ap.add_argument("--region", default="us-west", help="must match the PVC (rook-cephfs is us-west)")
    ap.add_argument("--owner", default=os.environ.get("C2V_OWNER") or getpass.getuser(),
                    help="your short name: in Job names, labels and the wandb secret name ($C2V_OWNER)")
    ap.add_argument("--logger", default="wandb", choices=["wandb", "csv", "mlflow", "config"],
                    help="train: logger (config = whatever the Hydra config says)")
    ap.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "collide2v"))
    ap.add_argument("--wandb-entity", default=None, help="default: $WANDB_ENTITY or your wandb default entity")
    ap.add_argument("--wandb-secret", default=None, help="k8s secret with key api-key (default zz-c2v-wandb-<owner>)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ttl-days", type=int, default=3)
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--apply", action="store_true", help="kubectl apply the rendered Job")
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    a.overrides = argv[cut + 1:]  # Hydra overrides, after --

    ref = a.code_ref or git_head()
    if a.code_ref is None and not head_is_pushed(ref):
        print(f"⚠️  HEAD {ref[:10]} is not on any remote branch: push it, or pods cannot download it.",
              file=sys.stderr)
    doc = yaml.dump(render(a), Dumper=_Dumper, sort_keys=False, width=1000)
    if a.output:
        Path(a.output).write_text(doc)
        print(f"wrote {a.output}", file=sys.stderr)
    if a.apply:
        check_a100_cap(a)
        subprocess.run(["kubectl", "apply", "-f", "-"], input=doc, text=True, check=True)
    elif not a.output:
        sys.stdout.write(doc)


if __name__ == "__main__":
    main()
