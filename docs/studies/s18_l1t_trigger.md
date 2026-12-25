# S18: L1T trigger study (Version B)

**Goal.** Give Version B a trigger result: how well can a model that only sees Level-1 trigger (L1T) objects
select HH → 4b events against QCD and minimum-bias at a fixed trigger rate, and how much does a small,
FPGA-friendly network (Deep Sets, distilled from a larger teacher) gain over a cut-based trigger?

**Why it is independent.** Its own data label (`s18_*`), its own task (binary or 3-class on L1T collections),
its own models. It needs no EOS access and nothing from Version A's critical path. It shares only the
pipeline code (vectorize, preprocess, train) and the PVC.

## Data
Hugging Face `fastmachinelearning/collide-1m` (`src/data/hf_source.py`; counts in
`src/utils/nEvents_scan/hf_collide1m_file_event_counts.json`). All shards carry the L1T view:
`L1T_JetPuppiAK4_*`, `L1T_JetPuppiAK8_*`, `L1T_Electron_*`, `L1T_MuonTight_*`, `L1T_PhotonTight_*`,
`L1T_PUPPIMET_*`, `L1T_PUPPIPart_*`, `L1T_PFCand_*`.

- Signal: `HH_4b`, only **2 shards (19,984 events)** on HF (EOS has 20M events, once access works). Use both; split by events, not files, if the
  file-level split leaves too few (that needs a small change, discuss first). More signal comes with EOS.
- Backgrounds: `QCD_HT50toInf` (100 shards) and `minbias` (100 shards, 1M events). The trigger rate is defined
  on minbias (it stands in for zero-bias data at PU 200).
- **Leakage trap (HF only; EOS has PuppiW for minbias):** HF minbias shards have **no `L1T_PUPPIPart_PuppiW`** (and no FullReco PuppiW), while the other
  classes do. Never use PuppiW as a feature or a selection in this study, or the model will learn "column
  missing = background". Check every feature you add for the same problem (schema scan code: ask Zihan or see
  the plan §10).

## Steps
1. Write `configs/experiment/s18_l1t_hh4b.yaml`: L1T jets (top ~12, PT/Eta/Phi/Mass/BTag if present), L1T
   leptons/photons, L1T PUPPI MET, optionally top-k L1T PUPPI candidates (PT/Eta/Phi/Charge/PID). Classes:
   HH_4b, QCD_inclusive, Minbias. Label `s18_l1t_v1`. Vectorize and preprocess with `scripts/k8s_jobs.py`
   (`--source hf`), exactly like the HF pilot in `docs/nrp.md`.
2. Cut-based reference: HT / leading-jet / quad-jet thresholds computed on L1T jets, tuned so the minbias rate
   matches a fixed budget, given as the fraction of minbias events that pass (agree the number with Zihan, and
   how a pass fraction converts to a rate: each simulated event is already one bunch crossing with 200 overlaid
   interactions, so do not multiply by the pileup). Report signal efficiency at that pass fraction.
3. Teacher: the existing TinyTransformer or ParticleNet-style model on the same inputs.
4. Student: a small Deep Sets (few hundred to few thousand parameters) trained directly and distilled from the
   teacher. Report signal efficiency at the fixed minbias rate, and parameter count / MACs (hls4ml-friendly).
5. Write up in `docs/studies/s18.md`: one ROC/efficiency-vs-rate figure, one table (cut-based, teacher,
   student direct, student distilled), wandb links.

## Done when
All three methods give a signal efficiency at the agreed minbias rate on the test split, with wandb runs and
the study log. Expected effort: about 6 weeks (plan window Jan 18 to Feb 26).

## Compute
CPU jobs for vectorize/preprocess (HF download ~40 s per shard); one GPU at a time for training is plenty
(the models are small). Stay within the GPU share agreed with Zihan.
