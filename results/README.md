# Results index

One JSON per trained model (balanced accuracy at window and run level, macro-F1, per-class recall, confusion matrix, and the arguments it was run with), written by `fingerprint/*.py`. Every JSON records the exact arguments it was run with (`args`), so any result can be re-run with the matching script in `fingerprint/`; the job lists of the later experiments (from 2026-10-25) are in `experiments/*_jobs.py`. `paper/figures/make_figures.py` rebuilds the paper's figures and tables from these files. The raw recordings are the dataset on Hugging Face (see the top-level README); recorded paths are relative to the repository root.

**Status:** *current* = the numbers reported now; *superseded* = an earlier version of the same experiment on fewer sessions, kept for the record; *pilot* = development or calibration, not a result.

## Headline (closed-set, leave one session out)

| folder | experiment | sessions | status |
|---|---|---|---|
| `final_loso6` | Phase 2 headline: probe and fusion, RF vs CNN–GRU, several windows | s1–s6 | current |
| `final_phase1_t4` | Phase 1 headline: telemetry, RF vs CNN–GRU vs 1-D ResNet | t1–t4 | current |
| `p1_clean` | Phase 1 suite on clean sessions: hard pairs (`pairs/`), time to identify (`tti/`), open-set (`openset/`), 1 Hz telemetry (`rate1/`), instance normalisation (`instnorm/`) | t1–t4 | current |
| `q_stability` | train on s1–s6, test on each later session | s1–s6 → s7–s10 | current |
| `loso5` | five-session headline | s1–s5 | superseded by `final_loso6` |
| `loso3` | first three-fold LOSO grid, all architectures; `loso_resolution.png` | s1–s3 | superseded |
| `loso_preview` | two-session preview | s1, s2 | superseded |
| `phase1_t12` | pure Phase 1 on two clean sessions | t1, t2 | superseded by `final_phase1_t4` |
| `phase1_clean` | pure Phase 1, transfer between probe-running and clean sessions | s1–s4, t1 | current |
| `tel_sweep`, `tel_confirm` | telemetry-branch hyperparameter sweep (s1–s4) and its confirmation (s1–s4; within t1) | s1–s4, t1 | current |
| `pairs_loso` | hard pairs (BERT/DistilBERT, ResNet-50/ResNeXt-50, …) against window length; `pairs_resolution.png` | s1–s3 | current |

## Capabilities

| folder | experiment | sessions | status |
|---|---|---|---|
| `tti`, `tti6` | time to identify: accuracy against elapsed observation; `tti.png` | s1–s4; s1–s6 | current |
| `adapt` | few-shot session adaptation and new-class enrolment; `adapt.png` | s1–s4 | current |
| `p2_crossday` | few-shot adaptation across days (train 10/21, test 10/22 and 10/23) | s1–s6 | current |
| `adapt_metric` | enrolment with metric-learning encoders | s1–s4 | current |
| `adapt_dvfs` | adapting to the 2505 MHz pilot session | s1–s4, s1_dvfs2505 | pilot |

## Open-set

| folder | experiment | sessions | status |
|---|---|---|---|
| `openset` | first open-set grid, rotated unknown classes | s1–s3 | superseded |
| `openset_v2` | kNN, energy, MC-dropout and ensemble scores | s1–s3 | superseded |
| `openset_v3` | cross-entropy vs supervised contrastive vs prototypical objectives | s1–s4 | current |
| `farunk` | far unknowns: five workload kinds absent from training | s1–s6 / t1–t4 + f1 / f1t | current |
| `q_farunk2` | far unknowns replicated on new sessions, with and without PCIe | s7–s10 / t5–t8 + f2 / f2t | current |
| `q_openset_struct` | configurations as sub-classes; outlier exposure | s1–s4, t1–t4 | current |
| `q_fewshot_classical` | the forest retrained with the same k support runs: enrolment (`enrol/`, splits of `adapt`, `q_p2pcie/enrol`, `pcie_suite/enrol`) and co-tenant adaptation (`cotenant_clean/`, `cotenant_mixed/`, runs of `q_cotenant/adapt_*`) | s1–s10, t5–t8, m1–m7 | current |
| `q_fewshot_seeds` | seeds 1 and 2 of the compute / render co-tenant adaptation (learned and forest arms in each JSON), clean and mixed base | t5–t8 / s7–s10 + m4–m7 | current |
| `q_prior` | the prior pipeline (1 Hz telemetry, forest) on every task of the report: closed set, hard pairs, near / far unknowns, co-tenants (`closed/`, `pairs/`, `near/`, `far/`, `cotenant/`, `adapt/`), plus 50 Hz telemetry at 0.1 s (`closed50/`) for the signal x model ablation | t1–t8, f1t, f2t, m1–m6 | current (report Table 2) |
| `q_openset_classical` | classical open-set scores (forest max-probability, feature kNN, Isolation Forest) on the splits of `farunk`, `q_farunk2` (`far/`) and the near-unknown rotations (`near/`) | s1–s10, t1–t8 + f1, f1t, f2, f2t | current |

## PCIe

| folder | experiment | sessions | status |
|---|---|---|---|
| `pcie` | PCIe alone and added to telemetry; `transfer/` across session sets | t1–t8 | current |
| `pcie_suite` | PCIe across the Phase 1 suite (closed, pairs, open-set, enrolment) | t5–t8 | current |
| `q_p2pcie` | PCIe added to the probe (Phase 2) | s7–s10 | current |

## Co-tenants and rendering

| folder | experiment | sessions | status |
|---|---|---|---|
| `q_multitenant` | train clean, test with a loader, compute or render co-tenant | t5–t8 / s7–s10 + m1–m7 | current |
| `q_multitenant_within` | trained and tested inside each co-tenant session (RF, 3 folds); `old_collided/` = first run, whose folds overwrote each other | m4–m7 | current, rerun 2026-10-26 |
| `q_cotenant` | remedies: mixed-condition training (`mixed/`), few-shot from a clean or mixed base (`adapt_clean/`, `adapt_mixed/`) | t5–t8 / s7–s10 + m1–m7 | current |
| `q_render` | 17 classes with three rendering victims (`all17/`) and the rendering classes alone (`render3/`) | t9–t11, s11–s13 | current |

## Pilots and controls

| folder | experiment | status |
|---|---|---|
| `step0` | Step 0 calibration report (probe idle levels, selectivity, invasiveness) | pilot |
| `gate` | Week-1 gate evaluations per window and the null-pair controls; `gate_resolution.png` (raw pilot runs are not released) | pilot |
| `trackB` | neural vs classical on the gate's hardest rung | pilot |
| `dl` | model pipeline bring-up on session 1 | pilot |
| `weights` | does the weight *value* leak? random vs pretrained weights, placement controls (evaluations of sessions w1–w4) | current |
