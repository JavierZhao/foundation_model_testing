# CLAUDE.md

COLLIDE-2V event-level classification with efficient transformers (PyTorch Lightning + Hydra), forked from
`pploner/foundation_model_testing`. Development branch: `particle-level-pipeline-fixes`.

Read first: `docs/onboarding.md` (setup, conventions, pitfalls), `docs/nrp.md` (running on NRP),
`docs/studies/README.md` (who owns which study).

## Commands
- Tests: `PROJECT_ROOT=$PWD python -m pytest tests -k "not slow" -q` (2 known failures:
  `test_train_fast_dev_run{,_gpu}` need the original author's `/afs` paths).
- Jobs on NRP: `python scripts/k8s_jobs.py {vectorize|preprocess|train} [--source hf] [--apply] -- <hydra overrides>`;
  review the printed YAML before `--apply`. Push first: pods download the code by commit.
- Status page: https://collide2v-data.nrp-nautilus.io/status/ · data browser: https://collide2v-data.nrp-nautilus.io/
- Cost harness: `python scripts/cost_harness.py --help`.

## Rules
- `data.label` is the cache key of vectorized/preprocessed arrays: change it whenever data or preprocessing
  settings change; prefix labels with the study id; never touch another study's label folder on the PVC.
- Any feature present for some classes but not others leaks the label (HF minbias/upsilon have no PuppiW).
- Numbers only from logs or wandb (entity `zihanzhao0117-uc-san-diego`, project `collide2v`).
- New scripts, knobs and models get tests. Keep within the agreed GPU share; pending pods count.
- Never print or commit secrets; the wandb key for jobs is the k8s secret `zz-c2v-wandb-<owner>`.
