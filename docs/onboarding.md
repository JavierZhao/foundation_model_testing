# Onboarding: working on COLLIDE-2V in this repo

For anyone joining the project. Read this, then `docs/nrp.md` (compute) and `docs/studies/README.md`
(who works on what). Questions go to Zihan Zhao (project lead).

## 1. Accounts (ask Zihan; each takes a day or two)

| What | Why | How |
|---|---|---|
| GitHub collaborator on `JavierZhao/foundation_model_testing` | push branches, open PRs, use Issues | send your GitHub username |
| NRP Nautilus account, added to namespace `cms-ml` | run jobs, read the data PVC | log in once at https://nrp.ai with your university account, then ask a `cms-ml` admin to add you |
| wandb team `zihanzhao0117-uc-san-diego` | all runs are logged there (project `collide2v`) | send the email of your wandb account |
| (later) CERN account + e-group | EOS `production_final`, only needed for EOS-based studies | not needed for the HF studies |

## 2. Local setup

```bash
git clone git@github.com:JavierZhao/foundation_model_testing.git && cd foundation_model_testing
git checkout particle-level-pipeline-fixes          # current development branch
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -r requirements.txt "setuptools<81"
export PROJECT_ROOT=$PWD                            # rootutils needs it
.venv/bin/python -m pytest tests -k "not slow" -q   # expect 2 failures: test_train_fast_dev_run{,_gpu}
                                                    # need the original author's /afs paths (known)
.venv/bin/wandb login                               # in your own terminal, once
kubectl config use-context nautilus && kubectl config set-context --current --namespace=cms-ml
export C2V_OWNER=<short name>                       # goes into your job names and wandb secret name
```

Your wandb key for cluster jobs lives in a Kubernetes secret named `zz-c2v-wandb-<owner>`. Create it yourself
(the key never needs to pass through anyone else): `kubectl create secret generic zz-c2v-wandb-$C2V_OWNER
--from-literal=api-key=<key from https://wandb.ai/authorize>`. Note that other members of the shared
`cms-ml` namespace can typically read secrets there; use a key you can revoke.

## 3. Where things are

- **Code map:** vectorize (`src/data/`) → preprocess (`src/preprocessing/`) → train (`src/train.py`, models in
  `src/models/`, efficient-attention ports in `src/models/components/`). Hydra configs in `configs/`;
  experiments in `configs/experiment/`.
- **Data:** PVC `collide2v-data` at `/data` in every pod (`/data/raw`, `/data/processed/<label>`, `/data/logs`).
  Browse read-only (public): https://collide2v-data.nrp-nautilus.io/
- **Job status:** https://collide2v-data.nrp-nautilus.io/status/ (every Job labelled `app=collide2v`,
  updated every 5 min: state, progress, pending/failure reasons, data folders, wandb links).
- **Runs and metrics:** wandb, entity `zihanzhao0117-uc-san-diego`, project `collide2v`, grouped by data label.
- **Daily report:** a page with what ran, finished and failed, wandb runs and commits of the last 24 h
  (ask Zihan for the link). An hourly check repairs routine failures (evicted pods, download errors) and
  logs them; anything else is raised with Zihan.
- **Plan and literature:** the research plan (ask Zihan for the link); its §10–§11 hold the current status.

## 4. Conventions

- **Branches and PRs.** One branch per study (`study/<id>-<short-name>`), PRs into
  `particle-level-pipeline-fixes`. Small commits; run the test suite before pushing. Pods download code by
  commit from GitHub, so push before you submit a job.
- **Data labels are cache keys.** Vectorized/preprocessed arrays are keyed by `data.label`: change the label
  whenever any data or preprocessing setting changes, and prefix your own labels with your study id
  (e.g. `s18_l1t_hh4b_v1`). Never write into or delete another person's label folder.
- **Jobs.** Use `scripts/k8s_jobs.py` (it names Jobs `zz-c2v-<owner>-<stage>-<label>`, logs to wandb and copies
  pod logs to `/data/logs/jobs/`). Review the YAML before `--apply`. Pending pods count against shared quota: if
  a GPU job pends for long, check the status page before resubmitting, and never run more GPUs than agreed.
  A100s are requested as `--gpu-resource nvidia.com/a100` (namespace quota 18, shared by the whole group).
  **GPU share: at most 4 A100s per person** (pending pods count); `k8s_jobs.py --apply` refuses a train Job
  that would go over. Other GPU types (`nvidia.com/gpu`) have no per-person cap, but stay reasonable.
- **Results.** Numbers come from logs or wandb, never retyped from memory. Label preliminary results as such.
  Each study keeps a short `docs/studies/<id>.md` log: what was run (wandb links), what it showed, what is next.
- **Tests.** Every new script, config knob or model gets a test in `tests/`.
- **Deliverables** (figures, tables, write-ups) go in the study log and wandb; anything for the paper is also
  sent to Zihan.

## 5. Known pitfalls

- Robust scaling used to divide a nearly constant feature by 1e-6 (particle mass is mostly the pion mass,
  PuppiW mostly 1), which gave inputs around 1e5. Fixed: such features are now scaled by their standard
  deviation. Labels preprocessed before the fix (`hf_pilot_t2w_k512_v2`) still have it. Before training on a
  new label, check that no input column is far from order 1.
- HF `collide-1m` differs from EOS `production_final`: missing high-level columns, int8 PIDs, and **no PuppiW
  in any minbias or upsilon shard (both FullReco and L1T)**. A feature that exists for some classes and not
  others leaks the label. See the header of `configs/experiment/hf_pilot_t2_weighted.yaml`.
  HF is an older version than EOS `production_final`; on EOS (per the dataloader maintainer) PIDs are int32,
  PuppiW exists for every class, and files carry a `dataset_version` tag (`collide2v_v2.0`, with six processes
  still v1.0-only). Never mix versions across classes without checking that the features agree.
- `model/scheduler=none` used to crash training (fixed); the default `logger=mlflow` fails with current
  mlflow's file store, so use `logger=wandb` (the k8s train stage does) or `logger=csv`.
- NRP rejects memory limits above 1.2× the request; `k8s_jobs.py` handles it.
- Finished Jobs disappear after their TTL (3 days); pod logs stay in `/data/logs/jobs/`.
- **Padding and real zeros.** The EOS particle configs (`t2_puppi_kmax`, `t2_puppi_weighted`) give every
  section with slots a count (`count: true`) and set `preprocess.padding_from_counts: true`: padding is what
  lies beyond the count, a real zero (PuppiW = 0, phi = 0) is scaled like any other value, and the padding
  mask covers leptons and photons too. The HF pilot (`hf_pilot_t2_weighted`, label v3) was built the old way
  and stays so: electrons, muons and photons have no count there (their 24 slots are never masked), and
  every exact zero is treated as padding. Do not compare numbers across the two conventions.
