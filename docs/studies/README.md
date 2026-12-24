# Studies: who works on what

One row per study. A study has one owner, its own data-label prefix (its id), its own wandb tag, and a log
file `docs/studies/<id>.md` with what was run and what it showed. Step ids (S…) follow the research plan's
build table. Update the row when the status changes.

| id | Study | Paper | Owner | Status | Data | Depends on |
|---|---|---|---|---|---|---|
| S10 | T2 information scaling (accuracy vs k particles) | A | Zihan | data pilot running on HF | `hf_pilot_*`, later EOS `t2_*` | EOS access for final numbers |
| S12 | Relevance-budgeted attention prototype | A | Zihan | not started | `t2_*` | S10 |
| **S18** | L1T trigger: cut-based reference, Deep Sets student ([brief](s18_l1t_trigger.md)) | B | Alan Xia (from Jan 4) | ready to start | own label `s18_*` from HF | nothing |
| **S4** | Reference baselines: Deep Sets, ParT-lite / MIParT-HG ([brief](s04_baselines.md)) | A + B | Alan Xia (second study) | ready to start; a first untuned Deep Sets exists (`model=deep_sets`) | reads `hf_pilot_t2w_k512_v3` | nothing |
| **S11x** | Cost scaling on real GPUs, paper figures ([brief](s11x_cost_scaling.md)) | A | Alan or Zihan | harness exists | synthetic | nothing |

**Choosing a study for a collaborator.** A study is handed over only if it (1) needs no EOS access,
(2) writes only its own data label, and (3) is off Version A's critical path, so a delay never blocks the
paper. The three bold rows meet all three; S18 is the recommended first one (fully separate data, model and
question, and it gives Version B its trigger result).

**Proposing a new study.** Open a GitHub issue with the label `study`, a one-paragraph goal, the data label
prefix and the compute it needs. Zihan assigns it; the owner then adds a row here.
