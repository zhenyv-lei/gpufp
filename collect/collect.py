#!/usr/bin/env python3
"""Main-study collection: paired Phase-1 telemetry + Phase-2 probe traces per victim run, under MPS, locked clocks,
organised in SESSIONS so leave-one-session-out evaluation is possible (plan §5 finding 4).

  collect/collect.py --session s1 [--out data] [--reps 5] [--dur 8] [--warmup 3] [--mode l2]

Class = workload identity (what the classifier predicts); cfg = batch size / problem size (nuisance, varied within class).
Within a session every (class, cfg) is run --reps times; each repetition is one shuffled cycle over all configs, so drift
within a session hits every class equally. Sessions are meant to be collected on different days / times of day.
Layout: <out>/<session>/<class>__<cfg>/run_XXX.npz  (telem, probe, meta)   + session_meta.json, log.jsonl, idle_calib.npz
Resumable: re-running the same --session skips configs that already have enough runs.
--no-probe: telemetry-only session — no MPS daemon, no CUDA in the collector, victims run under the GPU's default
  scheduling; the attacker is a pure NVML reader. This is the clean Phase 1 setting (plan §2); probe arrays are empty.
"""
import os
import sys

PIPE, LOG = '/tmp/nvidia-mps', '/tmp/nvidia-log'
os.environ.setdefault('CUDA_MPS_PIPE_DIRECTORY', PIPE)
os.environ.setdefault('CUDA_MPS_LOG_DIRECTORY', LOG)

import argparse
import datetime
import json
import random
import subprocess
import threading
import time

import numpy as np
import pynvml as N

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# class -> list of cfgs (batch or problem size). 14 classes, 39 configs.
CLASSES = {
    'resnet18': [8, 16, 32], 'resnet50': [8, 16, 32], 'resnet101': [8, 16, 32], 'resnext50': [8, 16, 32],
    'vgg16': [8, 16, 32], 'mobilenet_v3': [8, 16, 32], 'vit_b16': [8, 16, 32],
    'bert_base': [8, 16, 32], 'distilbert': [8, 16, 32], 'gpt2': [8, 16, 32], 'qwen05b': [8, 16, 32],
    'sgemm': [2048, 4096, 8192], 'inthash': [100, 400], 'idle': [0],
}
# Weight-sensitivity table (not part of protocol v1's class set): same architecture and config, random vs published weights.
# If the side channel cannot tell these apart, weights do not leak through timing — the expected (negative) outcome.
TABLES = {'main': CLASSES,
          'weights': {'resnet50': [16], 'resnet50_pre': [16], 'bert_base': [16], 'bert_base_pre': [16]},
          'weights2': {'bert_base': [16], 'bert_base_preld': [16]},
          'weights3': {'bert_base': [16], 'bert_base_pad': [16]},
          'weights4': {'bert_base': [16], 'bert_base_preld': [16]},
          # far-unknown table (open-set test): workload kinds absent from the 14-class protocol, one config each
          'farunk': {'train_resnet18': [32], 'gcn': [200], 'video3d': [4], 'fft': [1024], 'sort': [32]},
          # protocol v1 + three rendering classes (2026-10-26): 17 classes, 48 configs
          'main_render': {**CLASSES, 'render_game': [720, 1080, 1440], 'render_raymarch': [720, 1080, 1440], 'render_particles': [720, 1080, 1440]}}   # values-only test: pretrained values copied host->device, allocator state identical to the random variant   # placement-only control: same random weights, transient 220 MB allocation before warm-up   # pretrained values copied into the randomly constructed model (layout control)
TELEM_FIELDS = ['t_host', 'power_w', 'util_gpu', 'util_mem', 'mem_used_mib', 'sm_clk', 'mem_clk', 'temp_c']
LOCKED_SM = 1800   # sustainable under the 220 W power cap for every class (2505 throttled on ViT / SGEMM, see plan §5)


PCIE_FIELDS = ['t_host', 'pcie_tx_kbps', 'pcie_rx_kbps']
# extra device-global counters logged alongside the main 7 (same 50 Hz rows, stored as 'telem_ext'); not used by the
# current models, recorded so later feature choices need no re-collection. Each read costs < 0.3 ms except energy (~2 ms).
EXT_FIELDS = ['graphics_clk', 'video_clk', 'energy_mj', 'pstate', 'clock_event_reasons', 'fan_pct', 'enc_util', 'dec_util']


class PcieTelemetry(threading.Thread):
    """PCIe TX/RX throughput (device-global, any tenant can read it). Each NVML call integrates over ~20 ms and blocks,
    so it runs in its own thread to keep the 50 Hz telemetry loop on time; one TX + RX pair takes ~40 ms (~25 Hz)."""
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev, self.rows = threading.Event(), []

    def run(self):
        h = N.nvmlDeviceGetHandleByIndex(0)
        while not self.stop_ev.is_set():
            try:
                t = time.time()
                tx = N.nvmlDeviceGetPcieThroughput(h, N.NVML_PCIE_UTIL_TX_BYTES)
                rx = N.nvmlDeviceGetPcieThroughput(h, N.NVML_PCIE_UTIL_RX_BYTES)
                self.rows.append([t, tx, rx])
            except Exception:
                time.sleep(0.02)

    def stop(self):
        self.stop_ev.set(); self.join()
        return np.array(self.rows, dtype=np.float64) if self.rows else np.zeros((0, len(PCIE_FIELDS)))


class Telemetry(threading.Thread):
    def __init__(self, hz=50.0):
        super().__init__(daemon=True)
        self.period, self.stop_ev, self.rows, self.ext = 1.0 / hz, threading.Event(), [], []

    @staticmethod
    def _ext(h):
        def g(f, *a):
            try:
                return float(f(h, *a))
            except Exception:
                return float('nan')
        def first(f):
            try:
                return float(f(h)[0])
            except Exception:
                return float('nan')
        return [g(N.nvmlDeviceGetClockInfo, N.NVML_CLOCK_GRAPHICS), g(N.nvmlDeviceGetClockInfo, N.NVML_CLOCK_VIDEO),
                g(N.nvmlDeviceGetTotalEnergyConsumption), g(N.nvmlDeviceGetPerformanceState),
                g(N.nvmlDeviceGetCurrentClocksEventReasons), g(N.nvmlDeviceGetFanSpeed),
                first(N.nvmlDeviceGetEncoderUtilization), first(N.nvmlDeviceGetDecoderUtilization)]

    def run(self):
        h = N.nvmlDeviceGetHandleByIndex(0)
        nxt = time.perf_counter()
        while not self.stop_ev.is_set():
            try:
                u = N.nvmlDeviceGetUtilizationRates(h)
                self.rows.append([time.time(), N.nvmlDeviceGetPowerUsage(h) / 1000.0, u.gpu, u.memory,
                                  N.nvmlDeviceGetMemoryInfo(h).used / 2**20, N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
                                  N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM), N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)])
                self.ext.append(self._ext(h))
            except Exception:
                pass
            nxt += self.period
            dt = nxt - time.perf_counter()
            if dt > 0:
                time.sleep(dt)

    def stop(self):
        self.stop_ev.set(); self.join()
        n = min(len(self.rows), len(self.ext))
        self.ext_arr = np.array(self.ext[:n], dtype=np.float64) if n else np.zeros((0, len(EXT_FIELDS)))
        return np.array(self.rows[:n], dtype=np.float64) if n else np.zeros((0, len(TELEM_FIELDS)))


def schedule_mps_quit(delay=2):
    """The daemon only quits once every client has disconnected, and this process is itself a client."""
    subprocess.Popen(['sh', '-c', f'sleep {delay}; echo quit | timeout 30 nvidia-cuda-mps-control'],
                     env=os.environ.copy(), start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def mps_start():
    os.makedirs(PIPE, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    subprocess.run(['nvidia-cuda-mps-control', '-d'], check=False)


def start_victim(cls, cfg, dur, warmup):
    v = subprocess.Popen([PY, os.path.join(HERE, 'victim.py'), cls, str(cfg), str(dur), '--warmup', str(warmup)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=os.environ.copy())
    for line in v.stdout:                       # block until the victim reports steady state
        if line.startswith('{'):
            d = json.loads(line)
            if d.get('event') == 'steady_start':
                return v, d['t']
    out, err = v.communicate()
    raise RuntimeError(f'victim {cls}/{cfg} never reached steady state: {err[-800:]}')


def finish_victim(v):
    out, err = v.communicate(timeout=300)
    fin = [l for l in out.splitlines() if l.startswith('{') and 'iters_per_s' in l]
    return json.loads(fin[-1]) if fin else {'error': err[-500:]}


def one_run(P, cls, cfg, dur, warmup, mode):
    v = steady = None
    if cls != 'idle':
        v, steady = start_victim(cls, cfg, dur + 1.0, warmup)
    else:
        time.sleep(1.0); steady = time.time()
    tel = Telemetry(50.0); tel.start()
    pci = PcieTelemetry(); pci.start()
    t_probe0 = time.time()
    if P is None:                                   # telemetry-only: just hold the capture window open
        time.sleep(dur); probe = np.zeros((0, 4), dtype=np.int64)
    else:
        probe = P.run(mode, dur)
    t_probe1 = time.time()
    telem = tel.stop(); pcie = pci.stop(); ext = tel.ext_arr
    vstats = finish_victim(v) if v is not None else {'iters_per_s': 0.0}
    return telem, probe, pcie, ext, {'class': cls, 'cfg': cfg, 'model': cls, 'batch': cfg, 'mode': mode, 't_steady': steady,
                          't_probe0': t_probe0, 't_probe1': t_probe1, 'victim': vstats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--out', default='data')
    ap.add_argument('--reps', type=int, default=5, help='runs per (class, cfg) in this session')
    ap.add_argument('--dur', type=float, default=8.0)
    ap.add_argument('--warmup', type=float, default=3.0)
    ap.add_argument('--mode', default='l2', choices=['l2', 'rot'])
    ap.add_argument('--no-probe', action='store_true', help='telemetry-only session: no probe, no MPS, no CUDA in the collector')
    ap.add_argument('--table', default='main', choices=sorted(TABLES))
    ap.add_argument('--classes', default=None)
    ap.add_argument('--seed', type=int, default=None, help='shuffle seed (default: derived from the session name)')
    ap.add_argument('--lock-sm', type=int, default=LOCKED_SM, help='expected locked SM clock (MHz)')
    ap.add_argument('--no-clock-check', action='store_true')
    ap.add_argument('--lock-mem', type=int, default=10501, help='expected locked memory clock (MHz)')
    ap.add_argument('--noise', action='store_true', help='run noise_tenant.py as an unrelated co-tenant for the whole session')
    ap.add_argument('--noise-kind', default='loader', choices=['loader', 'compute', 'render'], help='type of co-tenant (see noise_tenant.py)')
    a = ap.parse_args()
    table = TABLES[a.table]
    classes = a.classes.split(',') if a.classes else list(table)
    configs = [(c, cfg) for c in classes for cfg in table[c]]
    sdir = os.path.join(a.out, a.session); os.makedirs(sdir, exist_ok=True)
    N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
    sm0, mem0 = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM), N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM)
    if not a.no_clock_check and sm0 != a.lock_sm:
        raise SystemExit(f'SM clock is {sm0} MHz, expected locked {a.lock_sm}: run `sudo nvidia-smi -lgc {a.lock_sm},{a.lock_sm}` first')
    if not a.no_clock_check and mem0 != a.lock_mem:
        raise SystemExit(f'memory clock is {mem0} MHz, expected locked {a.lock_mem}: run `sudo nvidia-smi -lmc {a.lock_mem},{a.lock_mem}` first')
    if a.no_probe:
        for k in ('CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_LOG_DIRECTORY'):
            os.environ.pop(k, None)                 # victims must not try to attach to an MPS daemon
        if subprocess.run(['pgrep', '-f', 'nvidia-cuda-mps-control'], capture_output=True).returncode == 0:   # pgrep never matches itself
            raise SystemExit('an MPS control daemon is running; stop it (echo quit | nvidia-cuda-mps-control) before a --no-probe session')
        P = None; a.mode = 'none'
    else:
        mps_start(); time.sleep(0.5)
        import cupy as cp  # noqa: F401
        from probe import Probe
        P = Probe()
    noise = None
    if a.noise:
        noise = subprocess.Popen([PY, os.path.join(HERE, 'noise_tenant.py'), '--kind', a.noise_kind, '--seed', str(sum(map(ord, a.session))),
                                  '--log', os.path.join(sdir, 'noise_rate.txt')],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ.copy())
        time.sleep(3.0)
        if noise.poll() is not None:
            raise SystemExit('noise tenant failed to start')
        print('noise tenant (%s) running (pid %d)' % (a.noise_kind, noise.pid), flush=True)
    print(f'session {a.session}: {len(classes)} classes, {len(configs)} configs x {a.reps} reps = {len(configs) * a.reps} runs', flush=True)
    print('prewarm: one discarded victim run', flush=True)
    try:
        one_run(P, 'resnet50', 16, 1.0, 1.0, a.mode)
    except Exception as e:
        print(f'(prewarm warning: {e})', flush=True)
    calib = P.run(a.mode, 5.0) if P is not None else np.zeros((0, 4))   # idle probe calibration for this session
    np.save(os.path.join(sdir, 'idle_calib.npy'), calib)
    meta = {'session': a.session, 'ts': datetime.datetime.now().isoformat(timespec='seconds'), 'classes': classes,
            'configs': configs, 'table': a.table, 'reps': a.reps, 'dur': a.dur, 'warmup': a.warmup, 'mode': a.mode,
            'sm_clk_idle': sm0, 'lock_sm': a.lock_sm, 'mem_clk_idle': mem0, 'temp_start': N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU),
            'driver': N.nvmlSystemGetDriverVersion(), 'gpu': N.nvmlDeviceGetName(h), 'telem_fields': TELEM_FIELDS, 'pcie_fields': PCIE_FIELDS, 'ext_fields': EXT_FIELDS,
            'probe': ({'mode': a.mode, 'l2_mib': 16, 'steps_l2': 1000} if P is not None else {'mode': 'none'}), 'mps': P is not None, 'noise_tenant': (a.noise_kind if a.noise else False),
            'idle_calib_l2_ns_med': float(np.median(calib[:, 1]) / 1000.0) if len(calib) else None}
    with open(os.path.join(sdir, 'session_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(f"idle P-L2 this session: {meta['idle_calib_l2_ns_med']:.1f} ns/step" if P is not None else 'telemetry-only session: no probe, no MPS', flush=True)
    seed = a.seed if a.seed is not None else (sum(map(ord, a.session)) * 7919)
    rng = random.Random(seed)
    log = open(os.path.join(sdir, 'log.jsonl'), 'a')
    key = lambda c, cfg: f'{c}__{cfg}'
    done = {key(c, cfg): (len(os.listdir(os.path.join(sdir, key(c, cfg)))) if os.path.isdir(os.path.join(sdir, key(c, cfg))) else 0)
            for c, cfg in configs}
    t_all, n_fail = time.time(), 0
    for rep in range(a.reps):
        order = configs[:]; rng.shuffle(order)
        for cls, cfg in order:
            k = key(cls, cfg)
            if done[k] > rep:
                continue                                              # resume support
            idx = done[k]
            t0 = time.time()
            try:
                telem, probe, pcie, ext, m = one_run(P, cls, cfg, a.dur, a.warmup, a.mode)
            except Exception as e:
                n_fail += 1
                print(f'[{k} run {idx}] FAILED: {e}', flush=True)
                log.write(json.dumps({'config': k, 'run': idx, 'error': str(e)[-500:]}) + '\n'); log.flush()
                continue
            m['session'] = a.session
            d = os.path.join(sdir, k); os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, f'run_{idx:03d}.npz'), telem=telem, probe=probe, pcie=pcie, telem_ext=ext, meta=json.dumps(m))
            done[k] += 1
            l2_med = float(np.median(probe[:, 1]) / 1000.0) if len(probe) else float('nan')
            pw = float(np.median(telem[:, 1])) if len(telem) else float('nan')
            msg = {'config': k, 'run': idx, 'rep': rep, 'secs': round(time.time() - t0, 1), 'telem_n': int(len(telem)),
                   'probe_n': int(len(probe)), 'l2_ns_med': round(l2_med, 1), 'power_w_med': round(pw, 1),
                   'victim_ips': round(m['victim'].get('iters_per_s', 0), 2), 'mem_MiB': m['victim'].get('mem_alloc_MiB'),
                   'sm_clk': float(np.median(telem[:, 5])) if len(telem) else None,
                   'temp': float(np.median(telem[:, 7])) if len(telem) else None}
            print(json.dumps(msg), flush=True); log.write(json.dumps(msg) + '\n'); log.flush()
        print(f'-- rep {rep + 1}/{a.reps} done at {(time.time() - t_all) / 60:.1f} min', flush=True)
    n_ok = sum(done.values())
    print(f'session {a.session} finished in {(time.time() - t_all) / 60:.1f} min; {n_ok} runs on disk, {n_fail} failures', flush=True)
    with open(os.path.join(sdir, 'session_meta.json'), 'r+') as f:
        meta = json.load(f); meta.update({'finished': datetime.datetime.now().isoformat(timespec='seconds'), 'runs': done, 'failures': n_fail,
                                           'temp_end': N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)})
        f.seek(0); json.dump(meta, f, indent=1); f.truncate()
    if noise is not None:
        noise.terminate(); noise.wait(timeout=30)
    if P is not None:
        schedule_mps_quit()


if __name__ == '__main__':
    main()
