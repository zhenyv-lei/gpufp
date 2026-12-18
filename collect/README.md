# Collecting recordings

Everything here runs on Linux with an NVIDIA GPU. The paper's data come from one RTX 4070 Super (Ubuntu 24.04, driver
595.99.02, CUDA 13.0, Python 3.12). Run all commands from the repository root; recordings go to `data/<session>/`.

| File | Role |
|---|---|
| `collect.py` | One recording session: every configuration of a workload table, several times in shuffled order, with telemetry and (optionally) the probe |
| `victim.py`, `render_victims.py` | The victim workloads (PyTorch models with random weights, SGEMM, an integer-hash kernel, idle; OpenGL renderers) |
| `probe.py` | The L2 probe: a single-warp dependent pointer chase over 16 MiB, timed with `%globaltimer` |
| `noise_tenant.py` | Background co-tenants: data loading, an unrelated training job, a 60 Hz renderer |
| `clock_check.py`, `session_check.py` | Check that the clock lock holds under the heaviest victims; check a finished session |
| `protocol.yaml` | The frozen protocol of the paper's dataset: clocks, workloads, run and session definitions |
| `collect_chain.sh` | Several sessions in a row, each after a 20-minute cold start, resumable after a reboot |

## 1. Lock the clocks

Every session in the paper runs at a fixed SM and memory clock. Without a lock the driver changes the clocks with
load and temperature, and the same workload looks different from run to run. Locking needs root, and the lock does
not survive a reboot:

```bash
sudo nvidia-smi -lgc 1800,1800 && sudo nvidia-smi -lmc 10501,10501
```

`collect.py` refuses to start unless it reads the expected clocks at idle (`--lock-sm`, `--lock-mem` to change them).
1800 MHz was the highest SM clock every workload sustained under the RTX 4070 Super's 220 W limit; at 2505 MHz,
ViT-B/16 and SGEMM throttled. Under load NVML reports the memory clock as 10251 MHz although it is locked at
10501 MHz; that is expected. `python collect/clock_check.py 1800 15` runs the heaviest victims and reports the SM clock
and power.

## 2. Record a session

```bash
python collect/collect.py --session s1 --reps 5 --dur 8 --warmup 3
```

- Each run starts one victim process, waits 3 s after it reaches steady state, then records 8 s of NVML telemetry at
  50 Hz (power, GPU and memory utilisation, memory used, SM and memory clock, temperature), PCIe TX/RX at about 24 Hz,
  eight extra NVML counters, and the probe trace.
- `--no-probe`: a telemetry-only session (no probe, no MPS; the collector never initialises CUDA). The paper names
  these `t<n>` and probe sessions `s<n>`.
- `--noise --noise-kind loader|compute|render`: run a co-tenant for the whole session (`m<n>` in the paper).
- `--table`: `main` (14 classes, 39 configurations), `main_render` (adds three renderers), `farunk` (five unseen
  workloads), `weights` to `weights4` (weight-value and memory-placement controls).
- A session is resumable: running the same `--session` again tops up the missing runs. One session takes 45–60 min.

Output: `data/<session>/<class>__<cfg>/run_NNN.npz` (arrays `telem`, `probe`, `pcie`, `telem_ext` and a JSON `meta`
string), plus `session_meta.json`, `log.jsonl` and `idle_calib.npy` (5 s probe calibration on the idle GPU). The
released dataset is a cleaned copy of this layout (`session.json`, `idle_calib.npz`); the scripts in `fingerprint/`
read both, since they only use the run files.

## 3. Keep sessions comparable

The session is the unit of generalisation: every model in the paper is tested on a session it never saw. For new
sessions to be comparable:

1. **Cold start.** Leave the GPU idle for at least 20 minutes, with nothing else using it, so its temperature is at its
   idle floor. The start temperature is recorded either way.
2. **Lock and check the clocks** (step 1).
3. **Hands off the GPU** until the collector prints `session <name> finished`: no training, no other CUDA work, no
   display-heavy use. Anything else on the card becomes a co-tenant in the recordings.
4. **Check the session:** `python collect/session_check.py data/<session>` must report 0 failures, every configuration
   complete, and no drop below the clock lock.

`collect/collect_chain.sh` automates steps 1–3 for a list of sessions:

```bash
nohup setsid collect/collect_chain.sh "--table main --reps 5" "t1 --no-probe" s1 > logs/chain.log 2>&1 < /dev/null &
```

## MPS (probe sessions)

The probe only sees the victim's L2 traffic when both are clients of the same MPS server, so that their kernels run at
the same time. `collect.py` starts and stops the MPS control daemon itself (pipe directory `/tmp/nvidia-mps`). By hand:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
nvidia-cuda-mps-control -d
```

Stop it with `echo quit | nvidia-cuda-mps-control`, only after every CUDA client has exited, or it blocks. Graphics
contexts are not MPS clients: renderers time-slice with the probe instead of running alongside it.

## Known issues

- **Display watchdog.** On a GPU that drives a display, one kernel may not run for long; the probe therefore launches
  back-to-back kernels of at most 1 s, and its records carry absolute timestamps so the chunks join cleanly.
- **Large draw calls.** One huge draw call cannot be pre-empted and triggers Xid 109, so the render co-tenant issues
  many small draw calls per frame.
- **CuPy next to PyTorch.** torch (CUDA 13 wheels) and cupy-cuda12x unpack into the same `nvidia/` tree, and CuPy then
  misses `libcublas.so.12`. Only `cupy.matmul` is affected (the probe and the victims do not use it). If you need it,
  add the `cublas/lib` and `nvjitlink/lib` folders under your environment's `site-packages/nvidia/` to
  `LD_LIBRARY_PATH`.
- **Other GPUs.** The probe's 16 MiB buffer is sized to sit in the RTX 4070 Super's 48 MiB L2. On a GPU with a smaller
  L2, shrink the buffer and recalibrate it on the idle GPU before collecting.
