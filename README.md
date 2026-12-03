# FedPEFT-IMU

**Parameter-efficient federated adaptation of pretrained inertial encoders for human activity recognition.**

This project implements, runs and measures the complete *Idea 1* research plan
(`FedPEFT-IMU_Idea1_Complete.pdf`), first on the **Capture-24** dataset and then on
**HARBox** (the paper's benchmark), **WISDM-2019** and **UCI HAR** (HTML results reports):

1. **Phase 1: centralized proof of concept.** The four IMU encoders (LIMU-BERT,
   ssl-wearables, UniMTS, HALO) are trained **from scratch**, and also fine-tuned from
   their pretrained weights as a reference.
2. **Phase 2: federated learning.** The same encoders are trained with seven FL methods,
   from FedAvg-from-scratch to the proposed **FedPEFT-IMU (V5)**.
3. **An interactive HTML report** with every KPI the plan asks for:

| KPI | Where it is measured |
|---|---|
| Macro-F1, accuracy | pooled test windows of all clients (`training/metrics.py`) |
| Worst-10 % client F1, client-F1 std | per-client test on each client's last 20 % of recording |
| Uplink MB / round, MB to target F1 | bytes of every upload, measured (`federated/comm.py`) |
| Rounds to target, client memory, time | round loop (`federated/simulation.py`), peak GPU memory, wall-clock |
| Zero-/few-shot F1 on held-out users | 0, 1 and 5 minutes of labels (`training/heldout.py`) |

## Current status (7 November 2026)

| Dataset | Role | Experiments | Results |
|---|---|---|---|
| Capture-24 | first dataset (PDF plan) | complete; **ablation study complete**; 3 user splits for LIMU-BERT and ssl-wearables | `reports/FedPEFT-IMU_report_enhanced.html` ([online](https://claude.ai/artifact/5sYgeLBh2ZNHXquDguZDbG)) |
| HARBox | main benchmark of the paper | complete; **ablation study complete**; 3 user splits for LIMU-BERT, ssl-wearables and the MLP | `reports/FedPEFT-IMU_report_harbox.html` ([online](https://claude.ai/artifact/3y3fpSBYLe8QZE9XLyjRLm)), `paper/main.pdf` |
| WISDM-2019 (smartwatch) | third dataset, **HTML report only** (not in the paper) | protocol B complete (all four encoders); **ablation study complete**; 3 user splits for LIMU-BERT, ssl-wearables and the LSTM; protocol A (published FedAIoT protocol) complete on 3 test-subject draws | `reports/FedPEFT-IMU_report_wisdm.html` ([online](https://claude.ai/artifact/D3jfVwYYDEgfd2oMJSb4tB)) |
| UCI HAR (waist smartphone) | fourth dataset, **HTML report only** | protocol B complete (all four encoders, FedAvg and V0–V5, + Conv-GRU baselines); published protocol (FedMultimodal) complete; **ablation study complete**; 3 user splits for LIMU-BERT, ssl-wearables and Conv-GRU | `reports/FedPEFT-IMU_report_ucihar.html` ([online](https://claude.ai/artifact/JDMqhZKwrgoqpBQmoFyUro)) |

The online reports are private links; share them from the page's Share menu.

**Done:** every FedAvg / V0–V5 grid of the four datasets (all four encoders), the published
protocols of HARBox, WISDM (3 test-subject draws) and UCI HAR, and 3 user splits of LIMU-BERT and
the published baselines on HARBox, WISDM and UCI HAR.

**Also done** (7–8 November 2026, run with the pipeline manager, `python manage.py`, see
[Pipeline manager](#pipeline-manager-ui)): the **full ablation study on all four datasets** and the
**trials** (two more user splits) for LIMU-BERT, ssl-wearables and each dataset's baseline:
125 jobs in 18.5 hours on the GTX 1660 Ti (including 14 minutes stopped by the full disk), none failed. Every report was rebuilt and republished.
Nothing is queued; the results of each dataset are in its section below.

| Ablation (V5 on LIMU-BERT and ssl-wearables, user split 0) | What it removes or changes |
|---|---|
| LoRA rank r ∈ {2, 4, 16} (V3, exact aggregation; r = 8 is the main V3) | capacity vs. bytes sent |
| V5 − local norm / input adapter (`v5_abl_no_local_norm`) | the per-device normalisation |
| V5 − personal head (`v5_abl_shared_head`) | the personal classifier (a shared one instead) |
| V5 − device tiers (`v5_abl_fixed_rank`) | ranks 2/4/8: every device trains rank 8 |
| V5 − prototype alignment (tag `noproto`) | the prototype loss (λ = 0) |
| V5 − training augmentation (tag `noaug`) | the 3-D rotations and gains |
| LoRA placement, LIMU-BERT only (tag `loraqv` or `loraall`) | W_q/W_v only vs. every linear layer (the opposite of the dataset default) |
| From the main grid: V2 vs V3, V0 vs FedAvg, V4 vs V5 | naive vs exact aggregation, pretraining, local parts + prototypes |

The earlier `.cmd` queues in `scripts/tools/queues/` are kept for reference; they are finished.

**Revision experiments** (FedPEAR reviewer report, finished 3 December 2026; stages `revision` and
`seeds` of the pipeline manager, `configs/manager.yaml`): every experiment the response letter marks
[new experiments], with ssl-wearables on all four datasets. That is 244 jobs, none failed, about
36 GPU-hours.

- Split 0: matched personalization (`v5_full`, `v5_frozen`, `fedbn`, `fedrep`, `fedproto`,
  `ditto_ft`, centralized `pretrained_ft_personal`).
- Split 0: federated LoRA (`flexlora`, `v5_flexlora`, `fedsa_lora`, `ffa_lora`).
- Split 0: communication baselines (`v0_q8`, `v0_topk`, `v0_last`, `v1_norm`).
- Participation q ∈ {0.05, 0.1}, centralized `lora_ft`, and a global head for new users
  (tag `globalhead`).
- A cross-session split on UCI HAR and Capture-24 (profiles `ucihar_bout`, `enhanced_bout`).
- Seeds 3 and 4 for the main methods and the ablation, so they have five user splits.

`python scripts/tools/revision_results.py` builds the tables and paired client-level tests into
`reports/revision/` (`revision_results.md`, `revision_tables.json`). The dataset reports leave the
revision runs out. The written-up results, with a list of the response-letter statements they
change, are in a Claude Doc
([online](https://claude.ai/artifact/1DYeJZnBRGqe5DNWdpMfRF)).

**Paper** (`paper/`, IEEE format, HARBox only): methodology, dataset and results sections are
written; the abstract, introduction, related work and conclusion are still placeholders.

**Lessons for running on this machine** (6 GB GTX 1660 Ti, 16 GB RAM): run at most one heavy
job at a time. Two concurrent jobs plus desktop applications filled the RAM, Windows paged the
jobs out and they made almost no progress for 19 hours. Queues are `.cmd` files started
detached (`Invoke-CimMethod Win32_Process Create`), so they survive closing the terminal. Save them
with CRLF line endings and never edit one while it runs: with LF-only lines, `cmd` silently skipped
a whole step once (the WISDM UniMTS grid). Keep the machine from sleeping during a queue: on
2026-10-26 it slept for 13 hours mid-run. The run resumed afterwards without harm, but the time
was lost and the run's logged duration includes the sleep. Keep the saved models out of git: on
2026-11-08 a background git tool kept trying to hash every new 43 MB ssl-wearables model while it
was being written and left 31 GB of half-written temp objects in `.git/objects`, which filled the
disk and stopped the queue. `results/*/models/` is now ignored, and the runner waits when less than
`runner.min_free_gb` (5 GB) is free instead of failing.

## Pipeline manager (UI)

One place to run, watch and steer the whole process (training, validation, testing, ablations,
trials and reports) for the four datasets:

```powershell
.venv\Scripts\python manage.py                       # UI on http://localhost:8765 (opens the browser)
.venv\Scripts\python manage.py run-all               # no UI: queue every missing job of the 4 datasets, run to the end
.venv\Scripts\python manage.py run-all --datasets ucihar,wisdm --from-stage ablation
.venv\Scripts\python manage.py status                # what is done, queued and running
```

**What "the full process" is** is defined in `configs/manager.yaml`: for every dataset the
stages *prepare data → pretrained weights → HALO pretraining → centralized → federated grid →
published protocol → ablation study → trials (extra user splits) → report*, which profile each
stage uses, the ablation study and the trials. Each stage is split into jobs: one script call
that writes one result file. A job counts as done when its file exists, so nothing is run twice.
A report counts as done when it is newer than every result it shows.

| Tab | What you can do |
|---|---|
| Overview | the running job, live: its phase (*load data → train → personalise + test → +FT and new users → saved*; centralized: *train + validate → test → new users*), round or epoch, time left, the training-loss and evaluation curves, the log. **Run the full process**: pick datasets, stages and the stage to start from; every job without a result is queued and run to the end |
| Queue | the jobs in run order: move, skip, remove, retry failed ones, re-run finished ones, **Start from here** (skips the queued jobs above) |
| Pipeline | each dataset's nine stages with done / total and time left: queue a stage, **Start from this stage** (this and every later stage), queue or re-run single jobs |
| Encoders × datasets | every encoder and method across the four datasets: macro-F1, +FT, client accuracy, worst-10 %, new users, uplink, run time; click a cell to queue or re-run it |
| Ablations | each dataset's ablation table per encoder with the difference to V5; queue the missing ablations of one dataset or of all |
| Settings | each dataset's profiles: the key training settings as a form (the value, which file it comes from, the help text of `default.yaml`), the profile and dataset YAML files, the per-encoder budgets, the effective configuration, and the study definition; every save is checked (the configuration must load), comments are kept and a backup goes to `logs/manager/backups/` |
| Logs | the runner's log and every job's log |

**Controls** (top bar): *Start / Continue* · *Pause after this job* · *Pause now*: the job's
process is frozen. It keeps its GPU memory, and *Continue* resumes it exactly where it stopped ·
*Stop*: the job is ended and put back in the queue; it restarts from its beginning, and finished
jobs are kept · *Skip this job*.

How it runs: the jobs run in a **detached background runner** (`fedpeft/manager/runner.py`),
**one at a time**. It is started through WMI, so it keeps running when the browser, the UI server
or the terminal is closed; reopen the UI to see where it is. It waits while another training
script uses the GPU and keeps Windows from idle-sleeping while a job runs (closing the lid or
choosing Sleep still sleeps). The queue lives in `logs/manager/queue.json` and each job's log in
`logs/manager/jobs/`. After a reboot, open the UI and press *Start*: an interrupted job restarts
from its beginning. A frozen job (*Pause now*) does not survive a reboot.

## HARBox (second dataset, the paper's main benchmark)

[HARBox](https://github.com/xmouyang/FL-Datasets-for-HAR) (Ouyang et al., MobiSys 2021) is the
crowd-sourced smartphone dataset of the federated-HAR literature: 120 users with data, 77 phone
models, 5 activities (call, hop, typing, walk, wave), 9-axis IMU at 50 Hz, 2-s windows.

```powershell
.venv\Scripts\python scripts/01_prepare_data.py --profile harbox      # download (~175 MB) + convert
.venv\Scripts\python run_all.py --profile harbox --from 3             # leakage-free protocol (B)
.venv\Scripts\python run_all.py --profile harbox_fedchar --from 4     # the published protocol (A)
.venv\Scripts\python scripts/07_build_report.py --profile harbox      # report incl. comparison with published results
```

**Two evaluation protocols.** Consecutive HARBox windows overlap by 50 %. The published results
(ClusterFL, FedCHAR) split every user's windows *at random*. We measured that **79.7 % of the test
windows then share half of their samples with a training window**
(`scripts/tools/paper_harbox_stats.py`). We therefore evaluate twice:

| | Protocol A (`harbox_fedchar`) | Protocol B (`harbox`, ours) |
|---|---|---|
| Purpose | comparison with published numbers | all new claims |
| Users | all 120 are clients | 84 clients / 24 new users / 12 pool users |
| Client split | 50–500 random windows, random 72/8/20 % | every activity split in time 80/20, 1-window gap |
| Test windows overlapping training | 79.7 % | 0 % |
| Metric | mean test accuracy over users | the same + macro-F1, fairness, new users, bytes |

**What is different for HARBox** (all in `configs/datasets/harbox.yaml`):
- 9 input channels in physical units; each encoder gets its own format through the preprocessor
  (units, rate, crop or tile) and the input adapter (channels copied by name, e.g. LIMU-BERT takes
  acc + gyro, HALO all 9 axes).
- Training-time augmentation for every method: one random rotation (≤ 30°) applied jointly to the
  acc/gyro/mag triplets + a random gain (`fedpeft/training/augment.py`).
- No HMM: every activity is recorded in its own session.
- Baselines of the published results: the MLP model (900 → 300) with FedAvg, Local and Ditto.
- Few-shot budgets in labelled windows (1 / 5 / 10 per activity).
- Reduced, documented budgets for the slow encoders (ssl-wearables, HALO: 60 rounds; UniMTS: 40).

<!-- HARBOX_RESULTS -->
### HARBox results

Shared-classifier methods (FedAvg, V0–V4) are always scored after every client fine-tuned that
classifier on its own data ("+FT"), so every row compares personalised models. Full tables:
`paper/generated/res_tab_*.tex` (`scripts/tools/paper_results_tables.py`) and
`reports/FedPEFT-IMU_report_harbox.html`.

**Protocol A, the published protocol** (mean test accuracy over the 120 users):

| Method | Model | Accuracy | Source |
|---|---|---|---|
| FedAvg | MLP (300) | 0.694 | FedCHAR, IMWUT 2023, Tab. 4 |
| FedCHAR | MLP (300) | 0.917 | FedCHAR, IMWUT 2023, Tab. 4 |
| FedAvg (our re-run) | MLP | 0.797 (0.815 +FT) | ours |
| Local training, no federation | MLP | 0.878 | ours |
| Ditto | MLP | 0.935 | ours |
| V5 FedPEFT-IMU | LIMU-BERT | 0.940 | ours |
| V5 FedPEFT-IMU, LoRA on all layers | LIMU-BERT | 0.941 | ours |
| Ditto on the pretrained encoder | LIMU-BERT | **0.950** | ours |

Every personalised model we trained beats the best published result (0.917). The lead of Ditto
(pretrained) over V5 (0.009) exists only under this leaky protocol: under protocol B the two are
level (0.875 vs 0.877), and V5 uploads 5.2× less.

Purely local training already reaches 0.878 here, because 79.7 % of the test windows overlap a
training window. All claims below use protocol B.

**Protocol B, leakage-free** (mean user accuracy / macro-F1 of the 84 clients, user split 0):

| Method | LIMU-BERT | ssl-wearables | UniMTS | HALO |
|---|---|---|---|---|
| FedAvg (scratch) | 0.779 / 0.803 | 0.783 / 0.805 | 0.725 / 0.759 | 0.573 / 0.577 |
| V0 full fine-tuning | 0.793 / 0.813 | 0.810 / 0.823 | 0.798 / 0.817 | 0.714 / 0.738 |
| V3 LoRA, exact aggregation | 0.767 / 0.786 | 0.816 / 0.831 | 0.806 / 0.823 | 0.705 / 0.727 |
| **V5 FedPEFT-IMU** | 0.861 / 0.863 | **0.875 / 0.879** | **0.807 / 0.827** | **0.812 / 0.813** |
| **V5, LoRA on all layers** | **0.870 / 0.873** | – | – | – |
| Ditto (pretrained LIMU-BERT) | 0.871 / 0.877 | – | – | – |
| Centralized, pretrained (not private) | 0.814 / 0.829 | 0.847 / 0.857 | 0.824 / 0.836 | 0.813 / 0.824 |
| V5 uplink saving vs V0 | 8× (5.2× all layers) | 52× | 38× | 95× |

On the MLP: Local 0.824, FedAvg 0.766, Ditto 0.868.

**Three user splits** (LIMU-BERT, mean ± std): V5 with all-layer LoRA reaches 0.877 ± 0.015 user
accuracy (worst-10 % 0.581), level with Ditto on the pretrained encoder (0.875 ± 0.008, worst-10 %
0.569) at 5.2× less uplink, against 0.784 ± 0.013 for V0 and 0.769 ± 0.012 for FedAvg.
**ssl-wearables** (added by the pipeline manager, 8 November 2026): V5 0.869 ± 0.021 (worst-10 %
0.521) against V3 0.806 ± 0.012, V0 0.799 ± 0.015 and FedAvg 0.765 ± 0.022, at 52× less uplink
than V0; level with the MLP's Ditto (0.868 ± 0.005), the published FedCHAR baseline.

**Ablation study** (user split 0, macro-F1, Δ to the complete V5; LIMU-BERT here has LoRA on W_q/W_v):

| V5 variant | LIMU-BERT (V5 0.863) | ssl-wearables (V5 0.879) |
|---|---|---|
| − local norm and input adapter | −0.025 | −0.030 |
| − personal classifier (shared instead) | −0.002 | −0.005 |
| − device tiers (rank 8 everywhere) | +0.003 | +0.002 |
| − prototype alignment | −0.001 | −0.000 |
| − training augmentation | +0.011 | +0.009 |
| LoRA on all linear layers (LIMU-BERT only) | +0.011 | – |
| V4 (no local parts, no prototypes) | −0.115 | −0.060 |

The same picture on all three datasets that finished (HARBox, WISDM, UCI HAR): the local
normalisation and input adapter are V5's most important part (−0.014 to −0.041), the personal
classifier, the device tiers and the prototype loss each change it by less than 0.01 (UCI HAR
LIMU-BERT: prototypes −0.021), and V5 is 0.01–0.04 *better* without the training augmentation in
5 of 6 cases.

**New users** (24 held-out users, mean per-user macro-F1). With 10 labelled windows per activity, V5
is the best federated model on LIMU-BERT and HALO. Zero-shot, a shared classifier transfers better.
The transductive rule (below) and all-layer LoRA bring V5 to 0.727 ± 0.054, against 0.743 for V0.

**Added in this round** (each one is an option, so earlier results stay reproducible):

| Change | Where | Effect |
|---|---|---|
| Ditto on the pretrained encoder | `fl.methods: ditto_ft` | strongest baseline |
| LoRA on every linear layer of LIMU-BERT | `encoders.limu_bert.lora_scope=all` | V5 +0.010 F1, V3 +0.031 F1 |
| Transductive zero-shot: V5's prototypes refined on the new user's unlabelled windows (κ chosen on the pool users) | `split.zero_shot_refine_iters=10` | zero-shot +0.017 to +0.035 (none on ssl-wearables) |
| BatchNorm statistics frozen during few-shot adaptation | `fedpeft/training/heldout.py` | ssl-wearables 1-shot 0.751 → 0.796 |
| New-user model saved after every run, re-evaluation without re-training | `scripts/tools/reeval_heldout.py` | |
| Private LoRA copy in the final personal update (negative result) | `fl.personalize_lora=true` | no gain |

```powershell
# re-evaluate the new users of a finished run, e.g. with the transductive zero-shot rule
.venv\Scripts\python scripts/tools/reeval_heldout.py --profile harbox --encoder limu_bert --method v5_proposed split.zero_shot_refine_iters=10 --write --name transductive
# choose such a setting on the pool (validation) users, never on the test users
.venv\Scripts\python scripts/tools/reeval_heldout.py --profile harbox --encoder limu_bert --method v5_proposed --on-pool --zero-only split.zero_shot_refine_iters=10
```

## WISDM-2019 (third dataset, HTML report only)

[WISDM-2019](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)
(Weiss, UCI #507): 51 subjects did 18 activities for about 3 minutes each, with a smartwatch on the
dominant wrist (accelerometer + gyroscope, 20 Hz). As in the FedAIoT benchmark we use the
**watch** and FedAIoT's **12 classes** (walking, jogging, stairs, sitting, standing, typing,
brushing teeth, eating, drinking, writing, clapping, folding clothes; "eating" is the sandwich
activity, as in FedAIoT's loader). Windows are 10 s with a 5-s hop.

```powershell
.venv\Scripts\python scripts/01_prepare_data.py --profile wisdm            # download (~310 MB) + convert
.venv\Scripts\python scripts/03_pretrain_halo.py --profile wisdm           # HALO SSL on the 5 pool users
.venv\Scripts\python scripts/04_run_centralized.py --profile wisdm
.venv\Scripts\python scripts/05_run_federated.py --profile wisdm           # leakage-free protocol (B)
.venv\Scripts\python scripts/05_run_federated.py --profile wisdm_fedaiot   # published protocol (A), alpha 0.1
.venv\Scripts\python scripts/05_run_federated.py --profile wisdm_fedaiot05 # published protocol (A), alpha 0.5
.venv\Scripts\python scripts/07_build_report.py --profile wisdm            # the HTML report
```

**Data cleaning** (`fedpeft/data/wisdm.py`). Two defects of the raw files are fixed:
subject 1629's files contain every recording twice (duplicated windows could land in both
training and test), and subjects 1637–1640 logged the accelerometer at ~50 Hz and the gyroscope
at ~25 Hz, so pairing the sensors by identical timestamps (as FedAIoT does) drops most of their
data. Repeated rows are removed and both sensors are interpolated onto one 20-Hz grid:
20,577 windows, 340–412 per subject, classes balanced (8–9 % each).

**Two protocols:**

| | Protocol A (`wisdm_fedaiot`, `wisdm_fedaiot05`) | Protocol B (`wisdm`, ours) |
|---|---|---|
| Purpose | comparison with FedAIoT's published numbers | all other results |
| Clients | 80 clients made by a Dirichlet label partition (α = 0.1 or 0.5) of 45 training subjects | 36 subjects = 36 clients |
| New users | 6 unseen test subjects (3 random draws) | 10 held-out + 5 pool subjects |
| Client split | random 80/10/10 per client | every activity split in time, 80/20, 1-window gap |
| Rounds, clients per round | 400 rounds, 10 % (8) per round, batch 32 (FedAIoT) | 100 rounds, 20 % (7) per round |
| Metric | accuracy of the global model on all windows of the test subjects | per-user accuracy, macro-F1, fairness, new users, bytes |

**Results so far** (protocol B, user split 0, mean user accuracy; shared classifiers after +FT):

| Method | LIMU-BERT | ssl-wearables | UniMTS | HALO | LSTM |
|---|---|---|---|---|---|
| FedAvg (scratch) | 0.763 | 0.735 | 0.681 | 0.465 | 0.708 |
| Local training | – | – | – | – | 0.745 |
| Ditto | – | – | – | – | 0.839 |
| V0 full fine-tuning | 0.808 | 0.872 | 0.838 | 0.712 | – |
| Ditto (pretrained) | 0.914 | – | – | – | – |
| V3 LoRA exact | 0.805 | 0.871 | 0.836 | 0.743 | – |
| **V5 FedPEFT-IMU** | 0.908 | **0.957** | **0.875** | **0.864** | – |
| Centralized, pretrained (not private) | 0.875 | 0.941 | 0.888 | 0.886 | – |
| V5 uplink saving vs V0 | 6× | 51× | 38× | 93× | |

- **Three user splits** (mean user accuracy ± std, worst-10 % in brackets):

  | Method | ssl-wearables | LIMU-BERT | LSTM (baseline) |
  |---|---|---|---|
  | **V5 FedPEFT-IMU** | **0.960 ± 0.002** (0.891) | **0.911 ± 0.002** (0.787) | – |
  | Ditto (pretrained / LSTM from scratch) | – | 0.908 ± 0.006 (0.759) | 0.841 ± 0.006 (0.681) |
  | V0 full fine-tuning | 0.868 ± 0.015 (0.449) | 0.820 ± 0.018 (0.471) | – |
  | V3 LoRA exact | 0.859 ± 0.019 (0.456) | 0.817 ± 0.014 (0.507) | – |
  | FedAvg (scratch) | 0.705 ± 0.071 (0.317) | 0.757 ± 0.021 (0.360) | 0.696 ± 0.029 (0.304) |

  V5 on ssl-wearables is the best model on every split, +0.092 over V0 at 51× less uplink, and it
  roughly doubles the worst-10 % accuracy.
- **New users:** zero-shot, a shared classifier transfers better (V0 0.705 vs V5 0.653 macro-F1 on
  LIMU-BERT); with one labelled window per activity V5 is ahead (0.852 vs 0.829), with ten it is the
  best model (0.910 LIMU-BERT, 0.922 ssl-wearables).
- **Ablation study** (user split 0, macro-F1, Δ to the complete V5; LIMU-BERT 0.908, ssl-wearables 0.958):

  | V5 variant | LIMU-BERT Δ | ssl-wearables Δ |
  |---|---|---|
  | − local norm and input adapter | −0.014 | −0.018 |
  | − personal classifier (shared instead) | −0.005 | −0.000 |
  | − device tiers (rank 8 everywhere) | +0.005 | +0.006 |
  | − prototype alignment | +0.003 | −0.002 |
  | − training augmentation | +0.015 | −0.002 |
  | LoRA on W_q, W_v only (default: all layers) | −0.024 | – |
  | V4 (no local parts, no prototypes) | −0.128 | −0.097 |

  As on UCI HAR, the local norm and input adapter matter most; the personal classifier, the
  prototype loss and the device tiers each change V5 by less than 0.01. The LoRA rank sweep (V3)
  favours r = 16 for LIMU-BERT (+0.019 over r = 8) but r = 2 for ssl-wearables (+0.016): the rank is
  not where the accuracy comes from.

**Published protocol** (FedAIoT: 80 Dirichlet clients from 45 subjects, 400 rounds; accuracy of the
global model on all windows of the 6 unseen test subjects, mean ± std over 3 random draws of
those subjects):

| Model | α = 0.1 | α = 0.5 | Source |
|---|---|---|---|
| FedAvg, LSTM | 0.685 | 0.700 | FedAIoT, Tab. 5 |
| FedOPT, LSTM (best published at α = 0.5) | 0.658 | 0.715 | FedAIoT, Tab. 5 |
| Centralized, LSTM | 0.741 | | FedAIoT, Tab. 5 |
| FedAvg, LSTM (our re-run) | 0.537 ± 0.097 | 0.599 ± 0.124 | ours |
| FedAvg / V0 / V5, LIMU-BERT | 0.656 / 0.670 / 0.616 | 0.686 / 0.713 / 0.690 | ours |
| V0 / V3 / V5, ssl-wearables | 0.713 / **0.767** / 0.641 | **0.816** / – / 0.798 | ours |
| Centralized, LSTM (our re-run) | 0.640 ± 0.119 | | ours |
| Centralized, ssl-wearables pretrained (not private) | 0.833 ± 0.097 | | ours |

The spread over the three draws is ± 0.08–0.16 for every federated row (see the report).

- Our best federated model beats FedAIoT's best published result under both label skews:
  ssl-wearables V3 0.767 vs 0.685 (α = 0.1) and V0 0.816 vs 0.715 (α = 0.5). The gain comes from
  the pretrained encoder, not from our training recipe: our re-run of FedAIoT's LSTM scores
  *below* their numbers (0.537 vs 0.685 federated, 0.640 vs 0.741 centralized).
- The test-subject draw matters more than the method: on draw 2 every model drops by 0.15–0.35
  (centralized ssl-wearables 0.706 vs 0.942 on draw 1), so single-draw comparisons are unreliable.
- As on UCI HAR, this protocol only scores brand-new subjects, so V5's per-user parts cannot help.
  At α = 0.5, V5 is close to V0 (ssl-wearables 0.798 vs 0.816 at 52× less uplink, LIMU-BERT
  0.690 vs 0.713 at 6× less). Under the strong skew α = 0.1 the gap grows (ssl-wearables 0.641 vs
  0.713), and V3, with LoRA and a shared classifier, is the better choice for brand-new subjects.

## UCI HAR (fourth dataset, HTML report only)

[UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
(Anguita et al., 2013): 30 subjects wore a smartphone on the waist and performed six activities
(walking, upstairs, downstairs, sitting, standing, lying) twice in a fixed sequence. Accelerometer
and gyroscope at 50 Hz, released as 2.56-s windows (128 samples) with 50 % overlap and an official
split into 21 training and 9 test subjects. We use the accelerometer **with gravity**
(`total_acc`, in g) and the gyroscope (rad/s): 10,299 windows, 281–409 per subject, classes balanced.
The windows are stored in recording order; where a window's second half does not continue into the
next window, a new recording starts, which the per-activity time split and the one-window gap use.

```powershell
.venv\Scripts\python scripts/01_prepare_data.py --profile ucihar            # download (~60 MB) + convert
.venv\Scripts\python scripts/03_pretrain_halo.py --profile ucihar           # HALO SSL on the 3 pool users
.venv\Scripts\python scripts/04_run_centralized.py --profile ucihar
.venv\Scripts\python scripts/05_run_federated.py --profile ucihar           # leakage-free protocol (B)
.venv\Scripts\python scripts/05_run_federated.py --profile ucihar_fedmm     # published protocol (A), alpha 0.1
.venv\Scripts\python scripts/05_run_federated.py --profile ucihar_fedmm5    # published protocol (A), alpha 5.0
.venv\Scripts\python scripts/07_build_report.py --profile ucihar            # the HTML report
```

| | Protocol A (`ucihar_fedmm`, `ucihar_fedmm5`) | Protocol B (`ucihar`, ours) |
|---|---|---|
| Purpose | comparison with FedMultimodal (KDD 2023) | all other results |
| Clients | each of the 21 official training subjects split into 5 clients by a Dirichlet label partition (α = 0.1 or 5.0): 105 clients | 21 subjects = 21 clients |
| New users | the 9 official test subjects (all their windows) | 6 held-out + 3 pool subjects |
| Rounds, clients per round | 200 rounds, 10 % per round, batch 16, 1 local epoch (FedMultimodal) | 100 rounds, 20 % (4) per round |
| Metric | macro-F1 of the global model on the test subjects | per-user accuracy, macro-F1, fairness, new users, bytes |
| Published (F1) | FedAvg 0.775 / 0.788, FedOpt (attention fusion) 0.798 / 0.852 for α = 0.1 / 5.0 | – |

Encoders: LIMU-BERT (20 Hz, 51 samples, LoRA on all layers), ssl-wearables (30 Hz, window tiled to
10 s), UniMTS (20 Hz, 51 samples), HALO (50 Hz, 128 samples, 0.32-s patches, pretrained on the pool
users) and, for the published baseline, a Conv-GRU model in the style of FedMultimodal (per-sensor
convolutions + GRU(128), trained from scratch with FedAvg, Local and Ditto).

**HALO learning rate.** From scratch at the default 1e-3, HALO's training loss on UCI HAR only
oscillated (1.10–1.26) and the validation F1 stayed at chance level, so on this dataset HALO trains
from scratch with 3e-4 (its fine-tuning rate): centralized macro-F1 0.285 → 0.957. The choice was made
on the training curve and validation users, not on test data.

**Results** (protocol B, user split 0, mean user accuracy; shared classifiers after +FT):

| Method | LIMU-BERT | ssl-wearables | UniMTS | HALO | Conv-GRU |
|---|---|---|---|---|---|
| FedAvg (scratch) | 0.834 | 0.909 | 0.860 | 0.552 | 0.888 |
| Local training | – | – | – | – | 0.909 |
| Ditto | – | – | – | – | 0.911 |
| V0 full fine-tuning | 0.872 | 0.916 | 0.889 | 0.674 | – |
| Ditto (pretrained) | 0.898 | – | – | – | – |
| V3 LoRA exact | 0.865 | 0.889 | 0.890 | 0.742 | – |
| **V5 FedPEFT-IMU** | **0.924** | **0.949** | **0.912** | **0.847** | – |
| Centralized, pretrained (not private) | 0.871 | 0.894 | 0.889 | 0.964 | – |
| V5 uplink saving vs V0 | 6× | 56× | 40× | 102× | |
| Worst-10 % accuracy, V0 → V5 | 0.67 → 0.80 | 0.68 → 0.86 | 0.64 → 0.80 | 0.50 → 0.74 | |

V5 is the best federated method on every encoder and beats Ditto on the pretrained LIMU-BERT
(0.924 vs 0.898) with 5.6× less uplink. HALO is the exception to "federated ≥ centralized": its
centralized pretrained model (0.964) stays well ahead of every federated HALO run.

**Three user splits** (splits 0–2, mean ± std; mean user accuracy, shared classifiers after +FT;
new users = macro-F1 on the held-out users without labels):

| Model, method | Accuracy | Worst-10 % | New users, zero-shot | Uplink (MB/client/round) |
|---|---|---|---|---|
| ssl-wearables, **V5 FedPEFT-IMU** | **0.938 ± 0.011** | **0.843** | 0.860 | 0.759 |
| ssl-wearables, V3 LoRA exact | 0.895 ± 0.018 | 0.716 | 0.924 | 1.227 |
| ssl-wearables, V0 full fine-tuning | 0.917 ± 0.008 | 0.744 | 0.943 | 42.15 |
| ssl-wearables, FedAvg (scratch) | 0.902 ± 0.007 | 0.724 | **0.953** | 42.15 |
| LIMU-BERT, V5 FedPEFT-IMU | 0.908 ± 0.017 | 0.802 | 0.874 | **0.037** |
| LIMU-BERT, Ditto (pretrained) | 0.896 ± 0.002 | 0.755 | 0.891 | 0.207 |
| LIMU-BERT, V3 LoRA exact | 0.867 ± 0.020 | 0.661 | 0.883 | 0.053 |
| LIMU-BERT, V0 full fine-tuning | 0.870 ± 0.011 | 0.692 | 0.874 | 0.207 |
| LIMU-BERT, FedAvg (scratch) | 0.839 ± 0.010 | 0.587 | 0.816 | 0.207 |
| Conv-GRU, Ditto (scratch) | 0.916 ± 0.004 | 0.777 | 0.939 | 1.003 |
| Conv-GRU, Local training | 0.907 ± 0.008 | 0.789 | – | 0 |
| Conv-GRU, FedAvg (scratch) | 0.890 ± 0.005 | 0.679 | 0.947 | 1.003 |

Over three user splits **V5 on ssl-wearables is the best model** (0.938, worst-10 % 0.843), ahead of
full fine-tuning (0.917) at 56× less uplink and of the strongest baseline, Conv-GRU with Ditto
(0.916). On LIMU-BERT, V5 is again the best method (+0.012 over Ditto, +0.038 over V0). Brand-new
users are the exception, as on every dataset: a shared classifier (FedAvg, V0) transfers better
there than V5's prototype rule.

**Ablation study** (user split 0, macro-F1; Δ to the complete V5):

| V5 variant | LIMU-BERT | Δ | ssl-wearables | Δ |
|---|---|---|---|---|
| V5 (complete) | 0.928 | | 0.954 | |
| − local norm and input adapter | 0.900 | −0.029 | 0.912 | −0.041 |
| − personal classifier (shared instead) | 0.927 | −0.001 | 0.952 | −0.002 |
| − device tiers (rank 8 everywhere) | 0.934 | +0.006 | 0.951 | −0.003 |
| − prototype alignment | 0.907 | −0.021 | 0.948 | −0.006 |
| − training augmentation | 0.966 | +0.038 | 0.967 | +0.013 |
| LoRA on W_q, W_v only (default: all layers) | 0.915 | −0.014 | – | |
| V4 (no local parts, no prototypes) | 0.823 | −0.105 | 0.893 | −0.060 |

The local normalisation and input adapter carry most of V5's personalisation, then the prototype
loss; the personal classifier adds almost nothing (as on HARBox). The device tiers cost little.
Augmentation *hurts* V5 on UCI HAR for both encoders (+0.038, +0.013 without it; on WISDM +0.015),
so it is a candidate to switch off for these datasets. This is one split; the LoRA rank sweep is in the report.

**Published protocol** (FedMultimodal: 105 Dirichlet clients from the 21 training subjects, macro-F1
of the global model on the 9 official test subjects; one run each):

| Model | α = 0.1 | α = 5.0 | Source |
|---|---|---|---|
| FedAvg, Conv-GRU (concatenation / attention fusion) | 0.775 / 0.767 | 0.788 / 0.778 | FedMultimodal, Tab. 4 |
| FedOpt, Conv-GRU, attention fusion (best published) | 0.798 | 0.852 | FedMultimodal, Tab. 4 |
| FedAvg, Conv-GRU (our re-run) | **0.899** | 0.904 | ours |
| FedAvg / V0 / V5, LIMU-BERT | 0.772 / 0.850 / 0.808 | 0.827 / 0.882 / 0.857 | ours |
| FedAvg / V0 / V5, ssl-wearables | 0.769 / 0.782 / 0.705 | 0.885 / **0.928** / 0.910 | ours |
| Centralized, ssl-wearables pretrained (not private) | 0.945 | 0.945 | ours |

Our best federated models beat the best published result under both label skews (0.899 vs 0.798 and
0.928 vs 0.852). Part of this comes from our training recipe (AdamW, augmentation, input
normalisation, label-skew handling): our re-run of the published FedAvg + Conv-GRU baseline already
scores 0.899 / 0.904 against the published 0.775 / 0.788. As on WISDM, this protocol scores only
brand-new subjects, so V5's per-user parts cannot help and a shared classifier (V0) transfers
better: V5 is 0.02–0.08 macro-F1 below V0 (at 5–50× less uplink), most under the strong skew α = 0.1.

## Client participation and device tiers

This section explains which users become clients, how many clients train in each round and how
they are picked, and how each client gets its LoRA rank tier (V4, V5).

### Which users are clients

Users are assigned to roles once per user split, at random: `make_user_split`
(`fedpeft/data/splits.py`) shuffles the user IDs with the split seed and takes 20 % as held-out
(new) users, 10 % as pool users and the remaining ~70 % as FL clients. The assignment is random
so that no property of a user (amount of data, activities, device) decides its role, and it is
saved to `results/splits/` so every run of a split uses the same users. Repeating the experiments
on seeds 1 and 2 (three different assignments) shows how much a result depends on who happens to
be a client. In WISDM protocol A the 6 test subjects are drawn the same way, and the windows of
the other 45 are dealt to 80 clients by a Dirichlet label partition (the FedAIoT protocol), so a
client there is a mix of subjects, not a person.

### How many clients train per round, and how they are chosen

| Dataset / protocol | Clients | Per round | Rounds | Participations per client (min / median / max) |
|---|---|---|---|---|
| Capture-24 (`enhanced`) | 106 | 21 (20 %) | 80 | 8 / 15 / 26 |
| HARBox B (`harbox`) | 84 | 17 (20 %) | 100 | 14 / 20 / 29 |
| HARBox A (`harbox_fedchar`) | 120 | 60 (50 %) | 100 | 38 / 50 / 62 |
| WISDM B (`wisdm`) | 36 | 7 (20 %) | 100 | 9 / 19 / 30 |
| WISDM A (`wisdm_fedaiot*`) | 80 | 8 (10 %) | 400 | 28 / 40 / 54 |

- **How many.** In cross-device FL only part of the devices is online and charging at any time,
  so a round uses a fraction of the clients (`fl.clients_per_round_frac`). Our own protocols use
  **20 %**, the usual setting since FedAvg (McMahan et al., 2017, used 10 %): enough clients per
  round for a stable average, few enough that the simulation stays affordable on one GPU. When we
  reproduce a published protocol we use **its** fraction: 50 % for FedCHAR (HARBox A) and 10 % for
  FedAIoT (WISDM A), so the comparison with their numbers is like for like.
- **How.** Every round draws `round(fraction × clients)` clients **uniformly at random without
  replacement** (`FederatedRun.run`, `self.rng.choice(..., replace=False)`).
- **Why uniform random.** It is the unbiased standard of FedAvg: no client is favoured for having
  more data, a lower loss or a faster device, so the result is not tied to a selection heuristic
  (power-of-choice, loss-based or resource-aware selection would change who trains and would mix
  that effect into the method comparison). Over the rounds every client takes part regularly (no
  client in any table above was never selected).
- **Same clients for every method.** The generator is seeded with `seed + 2000` and is used for
  nothing else, so for a given split every method trains with exactly the same clients in exactly
  the same rounds. Differences between methods are therefore not due to luckier client draws.
- **Evaluation** always uses **all** clients (each on its own test part), not only the ones that
  trained in the last round.

### How clients are assigned to rank tiers (V4, V5)

V4 and V5 simulate a mixed fleet of devices: every client trains LoRA adapters of rank **2, 4 or
8** (`model.lora.tiers`), standing for low-, mid- and high-end devices. All other methods use one
rank (8) for everybody.

- **How.** When a run starts, each client gets its tier **once, uniformly at random** from
  {2, 4, 8}, with a generator seeded with `seed + 1000` (`FederatedRun.__init__`). The tier is
  fixed for the whole training (a phone does not change hardware between rounds), and V4 and V5
  get the same assignment, so they are compared on the same fleet.
- **Why random.** None of the datasets records how capable a device is: Capture-24 uses one
  Axivity sensor model, WISDM one smartwatch model, and HARBox names 77 phone models but without
  memory or compute figures. A random assignment simulates a mixed fleet without inventing a
  capability proxy. It also keeps the tier independent of the user's data: if the weakest devices
  also had the hardest users, a lower score on rank-2 devices could not be told apart from the
  users being hard. With random tiers, the per-tier scores measure the cost of a lower rank alone.
  Studies of heterogeneous-rank LoRA in FL (e.g. HetLoRA, FlexLoRA) likewise give clients
  simulated ranks or resource budgets.
- **Resulting fleets** (split 0): HARBox B 31 / 23 / 30 clients at rank 2 / 4 / 8; WISDM B
  15 / 10 / 11; HARBox A 44 / 33 / 43; WISDM A 30 / 21 / 29; Capture-24 37 / 29 / 40.
- **What a tier changes.** A rank-r client trains and uploads only rank-r factors and receives the
  r strongest directions of the global update (the server re-factorises the aggregate with an SVD).
  Its update is aggregated in delta form, so a rank-2 client cannot erase the directions it never
  received. The saving is mainly **communication**: per update, rank 2 / 4 / 8 upload 23 / 25 / 30 kB
  (LIMU-BERT, HARBox) and 0.51 / 0.75 / 1.23 MB (ssl-wearables). Measured training memory is almost
  the same for all tiers (e.g. 63 MB on LIMU-BERT, 353–355 MB on ssl-wearables), because the
  activations of the frozen encoder dominate; on real devices a lower rank mainly saves
  bandwidth, optimizer state and adapter storage.
- **Low tiers are not penalised** (V5, mean client F1 per tier):

  | Run | rank 2 | rank 4 | rank 8 |
  |---|---|---|---|
  | HARBox B, LIMU-BERT | 0.879 | 0.850 | 0.835 |
  | WISDM B, LIMU-BERT | 0.895 | 0.912 | 0.888 |
  | WISDM B, ssl-wearables | 0.950 | 0.952 | 0.965 |

  A client keeps its tier for every encoder and method, so these columns compare **groups of
  users** as much as ranks. On HARBox the rank-2 group happens to hold easier users: it is ahead for
  V4 as well (0.756 vs 0.667 at rank 8) and for every encoder. The clean test of the rank itself is to
  give every client rank 8 (`v5_abl_fixed_rank`, HARBox), which changes macro-F1 only from 0.863 to
  0.866. The report shows this table for every encoder (Setup → "Who trains each round, and on which
  device tier").
  On Capture-24 the rank-8 clients were ahead (0.632 / 0.667 / 0.698 with ssl-wearables), so a
  small capacity cost of low ranks can appear on harder, more imbalanced data.
- **Limitation.** The tiers are simulated. Assigning them from real device capabilities (for
  example the memory of HARBox's phone models) would be a more realistic test and is left open.

## How the uplink saving is calculated (e.g. ~40× for UniMTS)

`scripts/tools/uplink_breakdown.py --profile harbox` rebuilds every number below from the
parameter counts in the result files and checks it against the bytes measured during training
(`fedpeft/federated/comm.py` adds up every tensor that leaves a device). Formula and measurement
agree to the byte (the only extra bytes are the class counts and the sample count n_k).

**What one client update contains** (every value is a 32-bit float = 4 bytes):

- **V0 (full fine-tuning)** sends everything it trained: the encoder Ω, the normalisation layers
  (incl. BatchNorm statistics), the input adapter, the shared head g and the classifier h.
- **V5 (FedPEFT-IMU)** sends only the LoRA factors of its rank r, the shared head g and the class
  prototypes (C classes × 64 values + C counts). The frozen encoder W₀ is never sent (every device
  already has the same pretrained weights), and the norms, adapter and classifier stay on the device.

**LoRA size.** A layer with input size d_in and output size d_out (for a convolution, d_in = input
channels × kernel size) has d_in × d_out weights. LoRA replaces its update by B·A with
A ∈ ℝ^{r×d_in} and B ∈ ℝ^{d_out×r}, i.e. r × (d_in + d_out) values. Example from UniMTS: the temporal
convolution `st_gcn_networks.9.tcn.2` has 512 × 512 × 9 = **2,359,296** weights; at rank 8 its LoRA
has 8 × (512·9) + 512 × 8 = 36,864 + 4,096 = **40,960** values (1.7 %). Over UniMTS's 20 adapted
layers (4.98 M weights) LoRA at rank 8 has **182,296** values, and |LoRA_r| = (r/8) × 182,296.

**Worked example: UniMTS on HARBox (37.6× ≈ 40×)**

| | Values | × 4 bytes |
|---|---|---|
| V0: encoder 5,171,320 + norm 8,580 + BN statistics 8,580 + adapter 30 + g 33,856 + h 325 | 5,222,691 | **20.891 MB** |
| V5, rank 8: LoRA 182,296 + g 33,856 + prototypes 325 | 216,477 | 0.866 MB (24.1× less) |
| V5, rank 4: LoRA 91,148 + g 33,856 + prototypes 325 | 125,329 | 0.501 MB (41.7× less) |
| V5, rank 2: LoRA 45,574 + g 33,856 + prototypes 325 | 79,755 | 0.319 MB (65.5× less) |

V5 clients have rank 2, 4 or 8 (31 / 23 / 30 of the 84 clients). The average upload is therefore
(31 × 0.319 + 23 × 0.501 + 30 × 0.866) / 84 = **0.564 MB** expected; weighted by how often each tier
was actually drawn it is **0.555 MB**. Hence

> **20.891 MB / 0.555 MB = 37.6×** less uplink per client update.

Per round (17 clients) that is 355 MB for V0 against 9.4 MB for V5; over the 40 rounds, 14.2 GB
against 0.38 GB.

**All encoders** (HARBox, user split 0; WISDM gives the same picture):

| Encoder | V0 per update | V5 rank 2 / 4 / 8 | Ratio rank 2 / 4 / 8 | V5 average (tier mix) | **Measured ratio** |
|---|---|---|---|---|---|
| HALO | 18.51 MB | 124 / 180 / 290 kB | 149 / 103 / 64× | 194 kB | **95×** |
| ssl-wearables | 42.15 MB | 511 / 749 / 1,227 kB | 83 / 56 / 34× | 811 kB | **52×** |
| UniMTS | 20.89 MB | 319 / 501 / 866 kB | 66 / 42 / 24× | 555 kB | **38×** |
| LIMU-BERT | 204 kB | 23 / 25 / 30 kB | 8.9 / 8.1 / 6.8× | 26 kB | **8×** |

**Why the ratio differs between encoders, and why ~40× is plausible.** The ratio is roughly
(size of the encoder) / (LoRA + g + prototypes). LoRA adds only 1–4 % of the encoder's weights on
the large encoders (HALO 1.2 %, ssl-wearables 2.3 %, UniMTS 3.5 %), so their ratio reaches 38–95×;
the remaining upload is dominated by the shared head g (34–68 k values), which is the same for
every rank. LIMU-BERT has only 45 k encoder weights, so g (4.8 k values) is already a tenth of the
model and the saving stops at ~8× (~6× on WISDM with LoRA on all layers). A saving of one to two
orders of magnitude is what one expects from sending rank-8 factors instead of the full weights
of a multi-million-parameter network.

**What it does not cover.** This is the **uplink**. Exact aggregation (V3–V5) changes the frozen
weights, and our accounting charges the full dense residual at every download, so the downlink of
V5 is close to that of V0 (UniMTS: 339 vs 355 MB per round); a factored encoding of the residual
would be needed to save downlink as well.

## Capture-24 headline results (`enhanced` profile, seed 0)

Macro-F1 on the last 20 % of every client's recording (6 classes, Capture-24, 106 clients).
The complete set of KPIs is in `reports/FedPEFT-IMU_report_enhanced.html`; the earlier
pipelines are in `..._baseline.html` (first run) and `..._standard.html` (class-imbalance fixes).

**From the first run to the final pipeline**: mean macro-F1 of the seven federated methods per encoder.

| Encoder | First run | + class-imbalance fixes | + longer training (per window) | + HMM | + local fine-tuning + HMM |
|---|---|---|---|---|---|
| LIMU-BERT | 0.282 | 0.364 | 0.361 | 0.363 | **0.383** |
| ssl-wearables | 0.612 | 0.639 | 0.651 | 0.714 | **0.737** |
| UniMTS ¹ | 0.425 | 0.538 | 0.528 | 0.623 | **0.651** |
| HALO | 0.418 | 0.516 | 0.526 | 0.601 | **0.639** |

**Per method** (per window unless stated):

| Encoder | Centralized pretrained (+HMM) | FedAvg scratch | V0 full FT | V3 LoRA exact | **V5 proposed** | Best federated, full pipeline | V5 uplink vs V0 |
|---|---|---|---|---|---|---|---|
| LIMU-BERT | 0.535 (0.664) | 0.360 | 0.372 | 0.360 | **0.449** | 0.441 (FedAvg) | 9× less |
| ssl-wearables | 0.709 (0.802) | 0.432 | 0.679 | 0.688 | **0.697** | 0.781 (V1) | 50× less |
| UniMTS ¹ | 0.580 (0.712) | 0.208 | 0.593 | 0.562 | **0.646** | 0.737 (V2) | 36× less |
| HALO | 0.658 (0.740) | 0.345 | 0.571 | 0.580 | **0.629** | 0.715 (V2) | 91× less |

¹ UniMTS ran with a reduced compute budget (40 rounds, smaller updates); compare its methods with each other.

Main observations (all from one user split; confirm with the `full` profile):
- The first run lost most of its macro-F1 on three rare activities that federated training erased
  (bicycling, vehicle, walking at F1 = 0). The class-imbalance fixes recover them: +0.08 macro-F1
  on average, up to +0.20, and 35 → 13 classes stuck at zero.
- HMM temporal smoothing and local fine-tuning add another +0.06 to +0.13 on top; the best federated
  model reaches **0.78** macro-F1.
- **V5 (FedPEFT-IMU) has the best per-window macro-F1 on all four encoders**
  while uploading 9–91× less than full fine-tuning.
- Exact LoRA aggregation (V3) is no better than naive averaging (V2) here, and it must ship a dense residual,
  so its downlink is about as large as full fine-tuning.
- Small LoRA ranks suffice: r = 2 is as good as r = 16 on ssl-wearables.
- A 10-s window for LIMU-BERT (stretched position embeddings) is worse than its native 6 s; the
  rejected runs are kept in `results/enhanced_limu10s`.

**Three user splits** (added by the pipeline manager, 8 November 2026; macro-F1 per window, mean ±
std; mean user accuracy and worst-10 % in brackets):

| Method | ssl-wearables | LIMU-BERT |
|---|---|---|
| **V5 FedPEFT-IMU** | **0.709 ± 0.011** (0.831, 0.525) | **0.443 ± 0.011** (0.621, 0.253) |
| V0 full fine-tuning | 0.704 ± 0.011 (0.842, 0.634) | 0.404 ± 0.007 (0.602, 0.239) |
| V3 LoRA exact | 0.692 ± 0.024 (0.828, 0.592) | 0.396 ± 0.016 (0.604, 0.274) |
| FedAvg (scratch) | 0.524 ± 0.032 (0.784, 0.540) | 0.394 ± 0.012 (0.619, 0.249) |

On Capture-24, V5 matches full fine-tuning on ssl-wearables (macro-F1 +0.005, accuracy −0.011,
worst-10 % lower) at 50× less uplink, and is clearly ahead on LIMU-BERT (+0.039 over V0).

**Ablation study** (user split 0, macro-F1, Δ to the complete V5; augmentation is off on Capture-24,
so there is no augmentation ablation):

| V5 variant | LIMU-BERT (V5 0.449) | ssl-wearables (V5 0.697) |
|---|---|---|
| − local norm and input adapter | −0.010 | −0.013 |
| − personal classifier (shared instead) | **−0.089** | −0.010 |
| − device tiers (rank 8 everywhere) | +0.001 | −0.008 |
| − prototype alignment | −0.011 | −0.012 |
| LoRA on all linear layers (LIMU-BERT only) | +0.001 | – |
| V4 (no local parts, no prototypes) | −0.120 | −0.013 |

Unlike on the three HAR benchmarks, the personal classifier matters most here for LIMU-BERT: the
free-living Capture-24 users differ strongly in how much of each activity they do, which a
per-user classifier absorbs. On ssl-wearables every part contributes about 0.01.

---

## Why the first results were low, and what was changed

**Diagnosis.** In the first run (`results/baseline`) the frequent activities were already good (sleep
F1 ≈ 0.90, sit-stand ≈ 0.75). The macro-F1 was lost on the rare ones: bicycling (1 % of the
windows), vehicle (3.8 %) and walking (6.5 %) scored **F1 = 0.000** in most federated models.
Macro-F1 averages the six classes, so each zero costs about 0.17.

The cause is specific to federated learning with label skew. Most participants never cycle or
drive. With plain cross-entropy, every client without bicycling windows pushes the bicycling
score *down* on every step. FedAvg then averages the few clients who do cycle with about 20
who do not, so the class is erased from the shared model.

**Fixes** (identical rules for every method; turn them off with `--profile baseline`):

| # | Change | Where | Setting |
|---|---|---|---|
| 1 | **Balanced-softmax loss**: CE(f(x) + log π, y). Centrally π is the global label prior; in FL each client uses its *own* prior, so a class it lacks (log π ≈ −9) is no longer pushed down | `training/imbalance.py`, `engine.py` | `imbalance.tau_train: 1.0` |
| 2 | **Class-wise classifier aggregation**: row *c* of the shared classifier is averaged only over the clients that have class *c* (weighted by their count). Before, a rare class's update was divided by about 20 every round | `federated/aggregation.py` (`ClassRowAccumulator`) | `fl.classwise_head_aggregation: true` |
| 2b | **Head learning rate** for the full-model methods (FedAvg, V0): heads train at the PEFT rate, the body at the fine-tuning rate (discriminative learning rates). With one small rate, rare-class rows barely moved in 40 rounds | `federated/simulation.py` (`param_groups`) | `fl.lr_head: 2.0e-3` |
| 3 | **Calibrated decisions**: predict argmax f(x) + τ·log π<sub>global</sub>. τ = 0.5 was chosen on the validation users (τ = 0 → 0.42, τ = 0.5 → 0.46 validation F1 for LIMU-BERT; 0.53 → 0.63 for ssl-wearables); the test set was never used. V5's nearest-prototype rule validated best with τ = 0 | `training/imbalance.py`, `decoding.py` | `imbalance.tau_inf: 0.5`, `tau_inf_prototype: 0.0` |
| 4 | **HMM temporal smoothing**, the standard Capture-24 post-processing. Transitions come from the training label sequences, federated as 36 counts per client. Reported *in addition to* the per-window scores | `training/hmm.py` | `decoding.hmm: true` |
| 5 | **V5 for real devices**: V5's classifier is *personal*, so it keeps plain cross-entropy, argmax decisions and its own client's prior. Fixes 1 and 3 correct *shared* classifiers; applied to personal heads they cost 0.01–0.04 F1. One last update of each device's personal parts before testing. New users estimate BatchNorm statistics from their own *unlabelled* windows (AdaBN). Few-shot fitting corrects for its balanced label sample | `federated/simulation.py`, `training/heldout.py` | `fl.final_personalization_steps: 8`, `split.adabn_new_users: true` |

**Enhanced profile.** The `standard` learning curves were still rising at round 40 for most
models, and FL had done only half the training passes of the centralized reference. So
`--profile enhanced` keeps all the fixes above and adds four more changes:
- 80 rounds (UniMTS 40), the same number of passes over the data as centralized training.
- A **+FT** score: each client fine-tunes the shared classifier on its own data (the standard
  "FedAvg + fine-tuning" protocol), reported next to the shared-model score.
- HALO is pretrained on all the pool users' windows.

We also tried feeding LIMU-BERT the whole 10-s window, with its 120 pretrained position embeddings
stretched to 200. That helped only the from-scratch model and made the pretrained model worse in
FL, so the official 6-s window is kept. The rejected runs are in `results/enhanced_limu10s`.

Everything else (data, splits, rounds, budgets, encoders) is unchanged between `baseline` and `standard`, so the before/after
comparison in the report isolates these fixes. Raw test and validation logits of every run are
saved in `results/<profile>/logits/`, so other decoding rules can be studied without retraining.

---

## 1. Quick start

```powershell
# one-time: virtual environment with CUDA PyTorch (GTX 1660 Ti -> CUDA 12.8 wheels)
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt

# the pipeline manager: run and watch everything of the four datasets in the browser
.venv\Scripts\python manage.py

# or one profile from the command line: data -> weights -> HALO -> phase 1 -> phase 2 -> ablation -> report
.venv\Scripts\python run_all.py --profile standard

# a 10-minute smoke test of the whole pipeline (numbers are not meaningful)
.venv\Scripts\python run_all.py --profile quick
```

Open `reports/FedPEFT-IMU_report_standard.html` in any browser. It works offline.

Every step can also be run on its own and **skips finished work**:

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_prepare_data.py` | downloads Capture-24 (6.5 GB), converts it to 10-s windows at 30 Hz |
| 2 | `scripts/02_download_weights.py` | official LIMU-BERT, ssl-wearables and UniMTS weights + load check |
| 3 | `scripts/03_pretrain_halo.py` | self-supervised HALO pretraining (no public weights exist) |
| 0 | `scripts/00_benchmark_encoders.py` | throughput and memory of the encoders on your GPU |
| 4 | `scripts/04_run_centralized.py` | **phase 1**: 4 encoders × {scratch, pretrained-FT} |
| 5 | `scripts/05_run_federated.py` | **phase 2**: 4 encoders × 7 FL methods |
| 6 | `scripts/06_run_ablations.py` | LoRA rank sweep r ∈ {2, 4, 8, 16} |
| 7 | `scripts/07_build_report.py` | the interactive HTML report |

Options: `--encoders halo,unimts`, `--methods v3_lora_exact,v5_proposed`, `--rerun`, and any
config override as `key.sub=value` (for example `fl.rounds=100`).

---

## 2. Project layout

```
idea1/
├── configs/
│   ├── default.yaml            every setting, commented (the single source of truth)
│   ├── manager.yaml            the full process: stages per dataset, published protocols, ablation study, trials
│   ├── datasets/               per-dataset settings, merged right after default.yaml
│   │   ├── harbox.yaml           2-s windows, 9 axes, encoder inputs, published FedCHAR numbers
│   │   ├── wisdm.yaml            10-s smartwatch windows, 12 classes, published FedAIoT numbers
│   │   └── ucihar.yaml           2.56-s waist-phone windows, 6 classes, published FedMultimodal numbers
│   └── profiles/               one file per experiment, deep-merged last (CLI overrides win)
│       ├── quick | baseline | standard | enhanced | full    Capture-24
│       ├── harbox | harbox_quick | harbox_fedchar            HARBox: ours (B) / published protocol (A)
│       ├── wisdm | wisdm_fedaiot | wisdm_fedaiot05           WISDM: ours (B) / FedAIoT, alpha 0.1 / 0.5 (A)
│       └── ucihar | ucihar_fedmm | ucihar_fedmm5             UCI HAR: ours (B) / FedMultimodal, alpha 0.1 / 5.0 (A)
├── fedpeft/                    the Python package
│   ├── config.py               default -> dataset -> profile -> CLI, per-encoder budgets (_replace)
│   ├── utils.py                seeding, timing, JSON, resumable downloads
│   ├── data/
│   │   ├── capture24.py        raw CSV -> 10-s windows (anti-aliased 100 -> 30 Hz)
│   │   ├── harbox.py           authors' archive -> 2-s windows, recording sessions
│   │   ├── wisdm.py            UCI #507 -> watch acc+gyro on a 20-Hz grid (duplicates removed)
│   │   ├── ucihar.py           UCI #240 -> total acc + gyro windows, official 21/9 subject split
│   │   ├── splits.py           user split (clients / held-out / pool), saved per seed
│   │   └── store.py            all windows on the GPU; time, per-activity, random and
│   │                           Dirichlet (per dataset or per subject) client splits; few-shot budgets
│   ├── models/
│   │   ├── components.py       1 preprocessor (units, rate, crop/tile) · 2 input adapter (by channel name)
│   │   │                       · 6 shared head · 7 personal head · 8 prototypes
│   │   ├── lora.py             4 LoRA for Linear / Conv1d / Conv2d (+ merged inference)
│   │   ├── client_model.py     the full 8-component model and the ROLE of every tensor
│   │   └── encoders/           3 pretrained: limu_bert · ssl_wearables · unimts · halo
│   │                             published baselines (scratch only): mlp (HARBox) · lstm (WISDM)
│   │                             · convgru (UCI HAR)
│   ├── training/
│   │   ├── engine.py           local training loop (CE + λ·L_proto, proximal term), prediction
│   │   ├── augment.py          random 3-D rotations of every sensor triplet + gains
│   │   ├── imbalance.py        balanced softmax, logit adjustment, class priors
│   │   ├── decoding.py, hmm.py window decisions and HMM smoothing (Capture-24)
│   │   ├── metrics.py          macro-F1, accuracy, per-user accuracy, worst-10 %, std, confusion
│   │   ├── heldout.py          new users: zero-shot (AdaBN, prototypes, transductive), few-shot
│   │   ├── centralized.py      phase 1 runner
│   │   └── ssl_halo.py         HALO MAE + patch-contrastive pretraining on the pool users
│   ├── federated/
│   │   ├── methods.py          FedAvg, Local, Ditto, V0-V5 (+ ablations) as data: trained / sent / kept
│   │   ├── aggregation.py      FedAvg, LoRA naive / exact (FedEx) / exact-SVD, prototypes
│   │   ├── server.py           global state + streaming, class-wise head aggregation
│   │   ├── comm.py             byte accounting of every message
│   │   └── simulation.py       the FL round loop: client sampling, rank tiers, personalisation,
│   │                           all KPIs; saves the new-user model of every run
│   ├── report/                 collect.py (KPIs, published comparison, user splits) -> build.py
│   │                           -> template.html (Plotly; standalone + web version)
│   └── manager/                the pipeline manager (python manage.py)
│       ├── plan.py             every job of the full process (manager.yaml + profiles), done = result exists
│       ├── state.py            the persistent queue + control flags (logs/manager/queue.json, file lock)
│       ├── runner.py           detached worker: one job at a time, pause / freeze / continue / stop, keep-awake
│       ├── progress.py         a job's phase, round / epoch, curves and final scores from its log
│       ├── results.py          one-line summaries of the result files, run-time estimates
│       ├── profiles.py         read / edit / validate the settings (comments kept, backups)
│       ├── server.py           HTTP API (standard library)
│       └── static/             the single-page UI (index.html, app.js, app.css)
├── scripts/                    numbered entry points 00-07 (see the table above)
│   └── tools/
│       ├── reeval_heldout.py         re-run the new-user tests of a saved model (no re-training)
│       ├── uplink_breakdown.py       rebuild every upload size from parameter counts (V0 vs V5)
│       ├── paper_*_stats.py, paper_results_tables.py   numbers, tables and figures of the paper
│       └── queues/                   .cmd run queues (one job at a time), e.g. all_final.cmd
├── paper/                      IEEE manuscript (HARBox): methodology, dataset, results;
│                               generated/ tables and macros; build with python paper/build.py
├── tests/test_core.py          LoRA/aggregation maths, splits, loaders, augmentation (21 tests)
├── tests/test_manager.py       plan, queue, log parsing of the pipeline manager (9 tests)
├── data/
│   ├── raw/                    downloaded archives (capture24, harbox, wisdm, ucihar)
│   └── processed*/             one .npz per user + meta.json, per dataset
├── weights/                    pretrained checkpoints (+ our HALO SSL checkpoints per dataset)
├── results/<profile>/          centralized/ federated/ (one JSON per run) models/ logits/ splits/
├── reports/                    FedPEFT-IMU_report_<profile>.html (+ web/ version, report_data_*.json)
├── logs/<dataset>/             logs of the run queues
├── logs/manager/               the manager's queue.json, runner log, one log per job, settings backups
├── manage.py                   the pipeline manager: UI, run-all, status
└── run_all.py                  all steps of one profile from the command line
```

### How the pieces fit (one FL round)

```
server (global LoRA A,B · W0+residual · heads · prototypes)
   │ 1 download: first r_k LoRA rows + federated heads (+ prototypes)
   ▼
client k:  window ─► Preprocessor ─► InputAdapter ─► Encoder(W0 frozen + LoRA) ─► g ─► h
           2-3 local training: CE + λ·L_proto    (norm / adapter / h stay on the device in V5)
           4 local class prototypes
   │ 5 upload ONLY the federated roles  (bytes measured)
   ▼
server 6 aggregation: FedAvg · naive avg(B)avg(A) · exact avg(BA) + residual · SVD re-factorisation
```

The central design idea is that **methods are data, not code**. Every tensor in the client
model has a *role* (`encoder`, `lora`, `norm`, `norm_stats`, `adapter`, `shared_head`,
`head`), and a method (`federated/methods.py`) says which roles are trained, which are
sent, and which stay on the device. Adding a new variant is a few lines.

---

## 3. What exactly is run

**Dataset.** Capture-24 has 151 participants, a wrist Axivity AX3 at 100 Hz, and about 24 h of
free-living data each. Labels use the `Willetts2018` scheme with 6 classes: sleep, sit-stand,
mixed, walking, vehicle, bicycling. The data is cut into 10-s windows (majority label) and
resampled to 30 Hz with an anti-aliasing filter. The `standard` profile keeps one window per
minute, which preserves the 24-h class mix at a sixth of the compute.

**Protocol** (PDF p. 10 and the appendix):
- Users are split by ID into **70 % FL clients**, **20 % held-out users** and a **10 % pool**.
  The pool provides unlabelled HALO pretraining data and validation users.
- Inside each client, the **first 80 % of the recording trains and the last 20 % tests**.
  The split is never random by window.
- Held-out users: the first 50 % supplies few-shot labels (1 or 5 minutes per activity) and the
  last 50 % is tested.
- The user IDs of every split are written to `results/splits/` so they can be published.
- How many clients train per round, how they are drawn and how V4/V5 assign LoRA rank tiers is
  explained in [Client participation and device tiers](#client-participation-and-device-tiers).

**Encoders** (component 3). Each is a faithful re-implementation, so its official weights load
tensor for tensor:

| Encoder | Input | Params | Pretrained weights |
|---|---|---|---|
| LIMU-BERT | 6 ch, 20 Hz, 6 s | 0.05 M | official, HHAR (phones + watches) |
| ssl-wearables (harnet10) | 3 ch, 30 Hz, 10 s | 10.5 M | official, UK-Biobank wrist (700k person-days) |
| UniMTS (ST-GCN) | 3 ch on the wrist joint of a 22-joint skeleton, 20 Hz, 10 s | 5.2 M | official, motion-capture-synthesised IMU aligned with text |
| HALO | 3 ch, 30 Hz, 1-s patches | 4.6 M | **our** SSL pretraining (MAE + patch contrastive) on pool users. HALO's weights are not public yet |

**FL methods** (PDF p. 4):

| | Trained | Sent | Kept on device | Aggregation |
|---|---|---|---|---|
| FedAvg (scratch) | all, random init | all | — | FedAvg |
| V0 full FT | all, pretrained | all | — | FedAvg |
| V1 head only | g, h | g, h | — | FedAvg |
| V2 LoRA naive | LoRA r=8, g, h | same | — | avg(B)·avg(A) |
| V3 LoRA exact | LoRA r=8, g, h | same | — | FedEx-LoRA: avg(B·A), residual into W0 |
| V4 hetero ranks | LoRA r=2/4/8, g, h | same | — | zero-pad, exact, SVD re-factorisation |
| V5 **proposed** | LoRA r=2/4/8, g, h, norm, adapter | LoRA, g, prototypes | norm, adapter, h | V4 + prototype averaging |

---

## 4. Design decisions worth knowing

- **Measured, not estimated, communication.** Every upload and download is an explicit dict of
  tensors. Its fp32 size is what Flower would transmit. Exact aggregation (V3–V5) also has to
  send the dense residual to clients, and the report shows that downlink cost.
- **Exact aggregation with heterogeneous ranks.** Each client's *change* relative to the
  factors it received is aggregated. Rank-2 devices therefore cannot erase directions they never
  saw. With equal ranks this equals the PDF formula. The server re-factorises the result with an
  SVD, and whatever the rank-r factors miss goes into the residual, so the aggregate stays exact.
  This is verified in `tests/test_core.py`.
- **Prototype loss on normalised embeddings.** The PDF's squared distance is computed between
  L2-normalised vectors (2 − 2·cos). This makes it scale-free, so it cannot be minimised by
  shrinking the embedding, and it behaves the same for all four encoders. Zero-shot uses the
  cosine nearest prototype.
- **Per-encoder compute budget.** UniMTS runs a graph network over 22 joints, which costs about
  7 GMAC per window. That is about 70 windows/s on a GTX 1660 Ti, versus about 1,200 for
  ssl-wearables. `encoders.unimts.budget` in `default.yaml` therefore gives UniMTS fewer
  rounds and local steps. All UniMTS methods share this budget, so they stay comparable with
  each other. The report marks it.
- **fp32 on GTX 16xx.** These GPUs have no tensor cores, and mixed precision measured 2.5×
  *slower*, so `runtime.amp` is off.

## 5. Profiles

| Profile | Purpose | Data | FL rounds | Seeds | Runtime (GTX 1660 Ti) |
|---|---|---|---|---|---|
| `quick` | smoke test | 1 window / 5 min | 4 | 1 | ~15 min |
| `baseline` | the first pipeline, without the class-imbalance fixes (for comparison) | 1 window / min | 40 (UniMTS 25) | 1 | ~8 h |
| `enhanced` | **best results**: `standard` + FL as long as centralized, +FT scores, HALO pretrained on 2× data | 1 window / min | 80 (UniMTS 40) | 1 | ~10 h (two queues) |
| `standard` | the delivered report | 1 window / min | 40 (UniMTS 25) | 1 | ~8 h (two parallel queues) |
| `full` | paper-grade (PDF p. 12) | 1 window / 30 s | 200 | 3 | days |
| `harbox` | HARBox, leakage-free protocol B | all 2-s windows | 100 (ssl-wearables, HALO 60; UniMTS 40) | 1 (+2 for LIMU-BERT, MLP) | ~1 day |
| `harbox_fedchar` | HARBox, published protocol A (FedCHAR) | 50–500 random windows / user | 100 | 1 | a few hours |
| `wisdm` | WISDM-2019 watch, leakage-free protocol B | all 10-s windows | 100 (ssl-wearables, HALO 60; UniMTS 30) | 1 (+2 for LIMU-BERT, LSTM) | ~1 day |
| `wisdm_fedaiot`, `wisdm_fedaiot05` | WISDM-2019 watch, published protocol A (FedAIoT), α = 0.1 / 0.5 | all 10-s windows | 400 | 3 test-subject draws | ~10 h |
| `ucihar` | UCI HAR, leakage-free protocol B | all 2.56-s windows | 100 (ssl-wearables, HALO 60; UniMTS 40) | 1 (+2 for LIMU-BERT, Conv-GRU) | ~6 h |
| `ucihar_fedmm`, `ucihar_fedmm5` | UCI HAR, published protocol A (FedMultimodal), α = 0.1 / 5.0 | all 2.56-s windows | 200 | 1 (official test subjects) | ~3 h |

### Running faster on one GPU

The GPU work splits naturally into two independent queues. Running them in two terminals
roughly halves the wall-clock time, because the small models leave the GPU partly idle:

```powershell
# terminal 1
.venv\Scripts\python scripts/03_pretrain_halo.py
.venv\Scripts\python scripts/04_run_centralized.py --encoders ssl_wearables,halo
.venv\Scripts\python scripts/05_run_federated.py --encoders ssl_wearables,halo
.venv\Scripts\python scripts/06_run_ablations.py
# terminal 2
.venv\Scripts\python scripts/04_run_centralized.py --encoders limu_bert,unimts
.venv\Scripts\python scripts/05_run_federated.py --encoders limu_bert,unimts
# afterwards
.venv\Scripts\python scripts/07_build_report.py
```

**Watch the GPU memory on Windows.** When two processes need more than the card's 6 GB,
Windows does not raise an out-of-memory error. It silently moves GPU memory into system RAM,
and training becomes more than 10× slower. UniMTS therefore trains and evaluates with small
batches (`encoders.unimts.budget`), which keeps it near 2 GB.

## 6. References

- Capture-24: Chan et al., *Sci Data* 11, 1135 (2024)
- LIMU-BERT: Xu et al., SenSys 2021 · ssl-wearables: Yuan et al., *npj Digit. Med.* 2024
- UniMTS: Zhang et al., NeurIPS 2024 · HALO: arXiv 2608.27233
- LoRA: Hu et al., ICLR 2022 · FedEx-LoRA, FFA-LoRA, HetLoRA, FLoRA (see PDF p. 8)
- Logit adjustment / balanced softmax: Menon et al., ICLR 2021 · label skew in FL: FedLC (Zhang et al., ICML 2022),
  FedRS (Li & Zhan, KDD 2021), CReFF (Shang et al., IJCAI 2022) · AdaBN: Li et al., 2016
- HMM smoothing for Capture-24: Walmsley et al., Int J Obesity 2021; Chan et al., Sci Data 2024
