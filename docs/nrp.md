# Running the pipeline on NRP Nautilus

The lxplus flow (HTCondor + Apptainer, `scripts/submit_*_jobs.py`) does not exist on NRP. There,
each stage is one Kubernetes Job rendered by `scripts/k8s_jobs.py`; every pod runs
`scripts/k8s_task.py` (or `src/train.py`) on its share of the files. All data lives on the
`collide2v-data` PVC, mounted at `/data` (`configs/paths/nrp.yaml`):

```
/data/raw/<process folder>/*.parquet               raw shards (staged from HF or EOS)
/data/processed/<data.label>/vectorized/...        vectorize output
/data/processed/<data.label>/preprocessed/...      preprocess output (+ norm_stats.json)
/data/logs/                                        Hydra / MLflow logs, best checkpoint of each run
```

Browse it read-only at https://collide2v-data.nrp-nautilus.io/ (public, no login; `k8s/expose/`).
Job status (state, progress, pending/failure reasons, data folders, wandb links; refreshed every 5 minutes)
at https://collide2v-data.nrp-nautilus.io/status/ (`scripts/status_page.py`, deployed by `k8s/status/status.yaml`).

Job names are `zz-c2v-<owner>-<stage>-<label>` (`--owner`, default `$C2V_OWNER` or your login name). Train
Jobs log to wandb (project `collide2v`, your default entity; `--logger csv` to opt out) using the API key in
the secret `zz-c2v-wandb-<owner>` (see `docs/onboarding.md`), and write a progress file for the status page.
GPUs: the default request is the generic `nvidia.com/gpu`; A100s need `--gpu-resource nvidia.com/a100`
(namespace quota 18, shared; at most 4 per person, enforced by `--apply`, `--a100-cap` to change). Pod logs are copied to `/data/logs/jobs/<job>[-<index>].log`.
The generic request can land on an older GPU family (for example a TITAN RTX). Those have no bf16 convolution, so
PHAT-JeT and the sliding window (which use a convolution) fail there with `unable to find an engine to execute this
computation` under the default `precision: bf16-mixed`. For a function check on a generic GPU add `trainer.precision=32`;
runs that are compared with each other go on A100s anyway.

## One-time setup

- `kubectl` context `nautilus`, namespace `cms-ml`.
- PVC: `kubectl apply -f k8s/pvc.yaml` (already done; 2Ti CephFS, us-west).
- Pods download the code from GitHub at a commit, so **push before submitting**
  (`--code-repo`, default `JavierZhao/foundation_model_testing`; `--code-ref`, default HEAD).
- Image: the default `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` installs
  `requirements.txt` at pod start (~1–2 min). For faster starts build `docker/Dockerfile`
  (NRP GitLab CI: `.gitlab-ci.yml`) and pass `--image gitlab-registry.nrp-nautilus.io/...`.

## HF pilot (no CERN access needed)

`experiment=hf_pilot_t2_weighted`: 15 classes from Hugging Face `fastmachinelearning/collide-1m`,
PuppiW > 0 particles (k = 512) plus the high-level objects HF has. See the config header for how
HF differs from EOS `production_final`. Shard event counts:
`src/utils/nEvents_scan/hf_collide1m_file_event_counts.json` (regenerate with
`scripts/hf_event_counts.py`).

```bash
EXP="experiment=hf_pilot_t2_weighted paths=nrp"
# 1. vectorize; each pod downloads its own HF shards to /data/raw first
python scripts/k8s_jobs.py vectorize --source hf -- $EXP            # review the YAML
python scripts/k8s_jobs.py vectorize --source hf --apply -- $EXP
kubectl get pods -l app=collide2v,stage=vectorize
# 2. when ALL vectorize pods have succeeded: pod 0 fits the normalization, then all apply it
python scripts/k8s_jobs.py preprocess --apply -- $EXP
# 3. train on one GPU (set data.batch_size for the GPU; logs and the best checkpoint go to /data/logs)
python scripts/k8s_jobs.py train --apply -- $EXP trainer=gpu
kubectl logs -f job/<job name>
```

Retries: each pod index is retried `--retries` times (default 2); finished files are skipped,
so re-applying a deleted Job only redoes what is missing. A pod fails (rather than silently
succeeding) when any expected output file is missing, e.g. a column absent from the parquet.

Checkpoints: a train Job writes its checkpoints to the pod's local disk (`/scratch/checkpoints`) and
copies the best one to `<run dir>/checkpoints/` on the volume when the fit ends (before the test stage)
or fails. Some nodes write to the volume very slowly at times (about 0.1 MB/s), and a checkpoint per
epoch then stalled training. The cost: `last.ckpt` is not kept, and a pod that is killed outright leaves
no checkpoint. `--checkpoints-on-volume` restores the old behaviour (every checkpoint on the volume).
To test a saved checkpoint again: `train=false ckpt_path=<run dir>/checkpoints/<file>`.

## Sizing (measured on one HF HH_4b shard, plan §10)

| config | per 10k events (raw + preprocessed) | job peak memory (vectorize / preprocess) |
|---|---|---|
| `t2_puppi_weighted` (k = 512) | 0.19 + 0.21 GB | 2.2 / 1.4 GB |
| `t2_puppi_kmax` (k = 8192) | 2.95 + 3.28 GB | 7.6 / 11.8 GB, so pass `--memory 16Gi` |

Defaults per pod: vectorize 2 CPU / 8Gi, preprocess 2 CPU / 6Gi, train 8 CPU / 32Gi / 1 GPU
(limits are 1.2× requests). Keep `--parallelism` modest (default 20): the pods share the PVC
and HF rate limits.

## EOS (once the e-group is granted)

Stage `production_final` shards to `/data/raw` with `xrdcp` (plan §11), keep the default
`FILE_EVENT_COUNTS` (the repo's `file_event_counts.json` lists EOS shards), and submit with
`--source none --event-counts src/utils/nEvents_scan/file_event_counts.json`.

### v2.0 files

The repo's `file_event_counts.json` is the v1.0 layout. For v2.0, make a new list first:

```bash
python src/utils/nEvents_scan/scan_parquet_nevent.py --dataset-version collide2v_v2.0 --all-folders \
    --output src/utils/nEvents_scan/file_event_counts_v2.0.json
```

It keeps only files tagged `collide2v_v2.0` and prints the tags it saw per folder. Use that file as
`FILE_EVENT_COUNTS` / `--event-counts`; later stages then read v2.0 files only. Where the tag sits in a
file was not known when this was written (no EOS access yet): if every file comes out untagged, fix
`dataset_version()` in that script.

v2.0 produces QCD in HT bins and Drell-Yan in mass bins, one folder per bin. Map such a class to a list
of folders and choose how the bins are mixed (see `configs/data/collide2v_basic.yaml`):

```yaml
data:
  process_to_folder:
    QCD_inclusive: [QCD_HT100to250, QCD_HT250to500]   # use the real folder names
  bin_weights:
    QCD_inclusive: equal          # or {folder: weight}; leave the class out to pool the files
```

The class is vectorized into one folder named after the class (`src/data/class_folders.py`).
