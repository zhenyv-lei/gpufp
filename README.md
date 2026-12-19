# gpufp: who is running on my GPU?

Code for the report *Who Is Running on My GPU? Learning Workload Fingerprints from Passive Telemetry and Active
Probing* (Zhenyu Lei and Xinyi Guo, CSC 445, University of Rochester, 2026).

[Paper (PDF)](paper/iclr2027_conference.pdf) ·
[Project page](https://zhenyv-lei.github.io/gpu-workload-fingerprinting/) ·
[Dataset on Hugging Face](https://huggingface.co/datasets/zhenyu-lei/gpufp-dataset-v1) (CC BY 4.0)

Tenants that share one NVIDIA GPU through MPS cannot read each other's memory or processes, but they share the L2
cache. This repository shows that an unprivileged tenant can name the model its neighbour runs, and notice when the
neighbour runs something it has never seen, from two signals:

- **passive:** five NVML telemetry fields (power, GPU and memory utilisation, SM clock, temperature) at 50 Hz, which
  every user can read;
- **active:** additionally, a single-warp probe kernel that times its own reads through the shared L2 cache; because
  the neighbour's kernels evict the probe's data, its latency traces the neighbour's memory traffic at millisecond
  resolution.

A CNN–GRU encoder maps either signal to one embedding that identifies the workload, scores how unfamiliar it is and
adapts from a few labelled runs. On 6,026 runs from one RTX 4070 Super, tested on recording sessions not used for
training, the active attacker tells 14 workloads apart at 0.999 balanced accuracy from 0.1 s of data, where our
re-implementation of a prior 1 Hz telemetry pipeline (hand-crafted statistics and a Random Forest) needs at least 1 s
and, on 2 s windows, makes about 25 times more errors.

## Layout

| Folder | What it holds |
|---|---|
| `collect/` | Recording on the GPU: the collector, the victim workloads, the L2 probe, the co-tenants, clock and session checks, the frozen protocol. See [`collect/README.md`](collect/README.md). |
| `fingerprint/` | Data loading, the CNN–GRU and ablation models, the Random Forest baseline, training and evaluation: closed set, open set, few-shot adaptation, time to identify. |
| `experiments/` | Job lists (`*_jobs.py`) and summaries (`aggregate_*.py`) of the experiments, and `run_jobs.sh`, a resumable parallel job runner. |
| `results/` | One JSON per trained model, about 2,800 in all. [`results/README.md`](results/README.md) maps each folder to its experiment. |
| `paper/` | LaTeX source and PDF of the report; `paper/figures/make_figures.py` rebuilds every figure and table from `results/`. |

## Setup

Python 3.12. The versions used for the paper are pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

- **Rebuilding the figures and tables** from `results/` needs only NumPy and Matplotlib.
- **Training and evaluating models** needs PyTorch and scikit-learn and runs on CUDA, Apple MPS or the CPU. One CNN–GRU
  trains in 10–90 s on a GPU; the forest takes seconds.
- **Collecting new data** needs Linux, an NVIDIA GPU, root access to lock the clocks, and MPS for the probe; see
  [`collect/README.md`](collect/README.md).

## Get the dataset

The scripts read the recordings from `dataset/data/<session>/` by default:

```bash
hf download zhenyu-lei/gpufp-dataset-v1 --repo-type dataset --local-dir dataset
```

The dataset is about 400 MB: 6,026 runs in 40 sessions with NVML telemetry, L2 probe traces and session-level splits.
Its card describes the sessions, signals and file format. To use recordings you collected yourself, pass `--root data`.

## Quick start

Random Forest on telemetry, trained on three telemetry-only sessions and tested on the fourth (CPU, seconds):

```bash
python fingerprint/baseline_rf.py --sessions t1,t2,t3,t4 --split loso --test-session t4 --channel P1-nomem --norm global --win 2 --out results/example
```

CNN–GRU on the L2 probe, tested on a session it never saw:

```bash
python fingerprint/train.py --sessions s1,s2,s3 --split loso --test-session s3 --channel P2 --model cnngru --win 2 --norm hybrid --out results/example
```

Every script takes `--sessions`, `--split loso --test-session <s>` (leave one session out) or
`--split within --folds K --fold k`, `--channel` (`P1-nomem` for the five telemetry fields, `P2` for the probe,
`fusion-nomem` for both), `--win` (window in seconds) and `--out`, and writes one JSON per run. The other entry points
are `openset.py` (unknown workloads), `adapt.py` (few-shot adaptation to a new session or co-tenant, and enrolment of
new classes) and `tti.py` (accuracy against observation time); `--help` lists the options.

Rebuild the paper's figures and tables from the stored results (no GPU and no dataset needed):

```bash
python paper/figures/make_figures.py
```

## Reproducing the experiments

Each result JSON records the arguments it was run with. To rerun a whole experiment, write its job list and run it in
parallel from the repository root, for example the comparison with the prior pipeline:

```bash
mkdir -p logs && python experiments/prior_pipeline_jobs.py > logs/prior_jobs.txt
```

```bash
experiments/run_jobs.sh logs/prior_jobs.txt 6
```

`run_jobs.sh` is resumable and keeps one log per job in `logs/q/`. The `aggregate_*.py` scripts print the summaries
used in the paper. Results depend on the GPU: the paper's numbers come from one RTX 4070 Super with the SM clock
locked at 1800 MHz.

## Responsible use

The probe and the telemetry reader are side-channel measurements on shared hardware. Use them only on GPUs and
workloads you own or are authorised to test. Every process recorded for the paper was our own, on our own GPU. The
paper's conclusion discusses mitigations: hide device-wide telemetry from unprivileged tenants, and do not share an MPS
server between tenants that do not trust each other.

## Citation

```bibtex
@misc{lei2026gpu,
  title  = {Who Is Running on My {GPU}? Learning Workload Fingerprints
            from Passive Telemetry and Active Probing},
  author = {Lei, Zhenyu and Guo, Xinyi},
  year   = {2026},
  note   = {CSC 445 Deep Learning final project, University of Rochester}
}
```

## Licence

The code is released under the [MIT License](LICENSE). The dataset on Hugging Face is under CC BY 4.0. `paper/`
includes the ICLR 2027 style files, which keep their own terms; `natbib` and `fancyhdr` come from your TeX distribution.
