# S4: reference baselines (Versions A and B)

**Goal.** Reference numbers that every efficient model is compared against: a Deep Sets model and a
physics-informed pairwise-attention model (ParT-lite, or MIParT-HG whose code is PyTorch:
github.com/Cforik-L/ParT-MIParT-HG), later OmniX (github.com/uhh-pd-ml/OmniX) as the full-attention event
baseline.

**Data label.** Use `hf_pilot_t2w_k512_v3`. The older `..._v2` has particle mass and PuppiW scaled wrongly (values around 1e5); do not train on it.

**Why it is independent.** It reads an existing data label (`hf_pilot_t2w_k512_v3`, already vectorized and
preprocessed on the PVC: 15 classes, PuppiW > 0 particles, k = 512) and never writes to it; new models live
in their own files. Nothing on the critical path waits for it until the comparison tables.

**Already in the repo (2026-12-23).** A first Deep Sets (`src/models/components/deep_sets.py`,
`model=deep_sets`, untuned) and three reference runs that need no new model: `model=tinyMLP` on the flat
vector, fewer particles (`data.max_tokens={particles: 128}`), and no particles at all
(`data.max_tokens={particles: 0}`: jets, leptons, photons and MET only). What is left for this study: tune
Deep Sets (pooling, widths, learning rate) and write the pairwise-attention baseline.

## Steps
1. Read `src/models/components/tokenizer.py` (`COLLIDE2VTokenizer`: tokens + padding mask) and
   `src/models/collide2v_efficient.py` (Lightning module whose backbone is chosen by Hydra). New models follow
   the same pattern: a bare network in `src/models/components/`, a config in `configs/model/`, tests in
   `tests/` (shape, finite output, padding invariance, backward).
2. Deep Sets (exists, see above: tune it) and ParT-lite / MIParT-HG pairwise features (needs raw eta/phi/pT:
   check what `token_coords` provides; the preprocessed eta is normalised per object group).
3. Train each on `experiment=hf_pilot_t2_weighted model=<name>` with `scripts/k8s_jobs.py train`; compare to the
   TinyTransformer pilot run (wandb group `hf_pilot_t2w_k512_v3`).
4. Log in `docs/studies/s04.md`: accuracy, macro AUROC, parameters, FLOPs (use `scripts/cost_harness.py`).

## Done when
Deep Sets and one pairwise-attention baseline have pilot numbers next to TinyTransformer, with wandb links.
Rerun on EOS data later (same configs, new label). Plan window: Jan 11 to Feb 12.
