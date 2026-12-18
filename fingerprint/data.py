"""Run-level dataset for the fingerprinting models.

A *run* is one 8 s capture of a (class, cfg) under one session. Each run is turned into fixed-rate tensors:
  P1 : telemetry resampled to 50 Hz, channels [power, util_gpu, util_mem, mem_used, sm_clk, temp]   (P1-nomem drops mem_used)
  P2 : P-L2 probe binned at PROBE_BIN_MS, channels [mean latency ns, log1p(records per bin)]
Windows are cut from these: random crops at train time (a free augmentation), fixed non-overlapping windows at test time.
Grouping is always by run (windows of one run never straddle train/test); sessions are the leave-one-out unit.
"""
import glob
import os

import numpy as np
import torch

TEL = {'power': 1, 'util_gpu': 2, 'util_mem': 3, 'mem_used': 4, 'sm_clk': 5, 'temp': 7}
P1_CH = ['power', 'util_gpu', 'util_mem', 'mem_used', 'sm_clk', 'temp']
P1_NOMEM_CH = [c for c in P1_CH if c != 'mem_used']
TEL_HZ = 50.0
PROBE_BIN_MS = 1.0
P2_HZ = 1000.0 / PROBE_BIN_MS


def channel_spec(channel):
    """-> list of (modality, rate_hz, n_channels) for a channel name: P1 | P1-nomem | P2 | fusion | fusion-nomem."""
    m = 2 if DELTAS else 1
    p1 = ('P1', TEL_HZ, m * len(P1_CH)); p1n = ('P1-nomem', TEL_HZ, m * len(P1_NOMEM_CH)); p2 = ('P2', P2_HZ, 2)
    p1p = ('P1+pcie', TEL_HZ, m * (len(P1_CH) + 2)); p1np = ('P1-nomem+pcie', TEL_HZ, m * (len(P1_NOMEM_CH) + 2))
    pc = ('pcie', TEL_HZ, m * 2)
    return {'P1': [p1], 'P1-nomem': [p1n], 'P2': [p2], 'fusion': [p1, p2], 'fusion-nomem': [p1n, p2],
            'P1+pcie': [p1p], 'P1-nomem+pcie': [p1np], 'pcie': [pc], 'fusion-nomem+pcie': [p1np, p2]}[channel]


def _telemetry_grid(T, chans):
    """Resample the (irregular, ~50 Hz) telemetry rows onto a uniform 50 Hz grid by linear interpolation."""
    t = T[:, 0] - T[0, 0]
    n = int(t[-1] * TEL_HZ) + 1
    grid = np.arange(n) / TEL_HZ
    return np.stack([np.interp(grid, t, T[:, TEL[c]]) for c in chans]).astype(np.float32)     # (C, n)


def _pcie_grid(C, t0, n):
    """PCIe TX/RX (~24 Hz, KB/s) resampled onto the run's 50 Hz telemetry grid; log1p because rates span 3 decades."""
    if C is None or len(C) < 4:
        return None
    t = C[:, 0] - t0
    grid = np.arange(n) / TEL_HZ
    return np.stack([np.interp(grid, t, np.log1p(C[:, k])) for k in (1, 2)]).astype(np.float32)   # (2, n)


def _probe_grid(P):
    """Bin probe records by %globaltimer: mean latency (ns) and log1p(count) per bin; gaps filled by interpolation."""
    t = (P[:, 0] - P[0, 0]).astype(np.float64) / 1e6
    lat = P[:, 1].astype(np.float64) / 1000.0
    nb = int(t[-1] / PROBE_BIN_MS) + 1
    idx = np.minimum((t / PROBE_BIN_MS).astype(int), nb - 1)
    s = np.bincount(idx, weights=lat, minlength=nb); c = np.bincount(idx, minlength=nb)
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    if np.isnan(mean).any():
        good = ~np.isnan(mean); mean = np.interp(np.arange(nb), np.flatnonzero(good), mean[good])
    return np.stack([mean, np.log1p(c)]).astype(np.float32)                                     # (2, nb)


def load_sessions(root, sessions, classes=None):
    """-> list of run dicts {cls, cfg, session, run, P1 (6,n), P2 (2,m)}; classes: optional whitelist."""
    runs = []
    for s in sessions:
        for fn in sorted(glob.glob(os.path.join(root, s, '*', 'run_*.npz'))):
            cfgdir = os.path.basename(os.path.dirname(fn)); cls = cfgdir.split('__')[0]
            if classes and cls not in classes:
                continue
            z = np.load(fn)
            T, P = z['telem'], z['probe']
            if len(T) < 20:
                continue
            p1 = _telemetry_grid(T, P1_CH)
            pc = _pcie_grid(z['pcie'], T[0, 0], p1.shape[1]) if 'pcie' in z.files else None
            runs.append({'cls': cls, 'cfg': cfgdir, 'session': s, 'file': fn,
                         'P1': p1, 'P2': _probe_grid(P) if len(P) >= 100 else None, 'PCIE': pc})
    return runs


DELTAS = False   # set True (train.py --deltas) to append first differences of every telemetry channel


def _with_deltas(x):
    d = np.diff(x, axis=1, prepend=x[:, :1])
    return np.concatenate([x, d], axis=0)


def run_modality(run, modality):
    if modality == 'P1':
        return _with_deltas(run['P1']) if DELTAS else run['P1']
    if modality == 'P1-nomem':
        keep = [P1_CH.index(c) for c in P1_NOMEM_CH]
        return _with_deltas(run['P1'][keep]) if DELTAS else run['P1'][keep]
    if modality in ('P1+pcie', 'P1-nomem+pcie', 'pcie'):
        if run.get('PCIE') is None:
            raise ValueError(f"{run['file']} has no PCIe data (recorded only from session t5 on)")
        base = {'P1+pcie': run['P1'], 'P1-nomem+pcie': run['P1'][[P1_CH.index(c) for c in P1_NOMEM_CH]], 'pcie': None}[modality]
        x = run['PCIE'] if base is None else np.concatenate([base, run['PCIE']], axis=0)
        return _with_deltas(x) if DELTAS else x
    if run['P2'] is None:
        raise ValueError(f"{run['file']} has no probe data (telemetry-only session); use a P1 channel")
    return run['P2']


class Normalizer:
    """mode 'global'  : per-channel z-score fitted on training runs only (absolute levels kept; brittle under domain shift)
       mode 'instance': per-window, per-channel z-score (shape only; invariant to constant offset / gain such as a clock change)
       mode 'hybrid'  : instance-normalised series + extra constant channels carrying the window's global-z mean (shape + level)"""
    def __init__(self, mode='global'):
        self.stats, self.mode = {}, mode

    def fit(self, runs, modalities):
        for m in modalities:
            x = np.concatenate([run_modality(r, m) for r in runs], axis=1)
            mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-6
            self.stats[m] = (mu.astype(np.float32), sd.astype(np.float32))
        return self

    def __call__(self, x, m):
        mu, sd = self.stats[m]
        if self.mode == 'global':
            return (x - mu) / sd
        inst = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
        if self.mode == 'instance':
            return inst.astype(np.float32)
        level = np.broadcast_to(((x.mean(1, keepdims=True) - mu) / sd), x.shape)
        return np.concatenate([inst, level], axis=0).astype(np.float32)

    def n_channels(self, c):
        return 2 * c if self.mode == 'hybrid' else c


class Augment:
    """Train-time augmentations (lecture 07): gain jitter, additive noise, per-window baseline offset (mimics session drift),
    random time-masking. Applied per modality on normalised windows."""
    def __init__(self, gain=0.1, noise=0.05, offset=0.2, mask_frac=0.1, p=0.8):
        self.gain, self.noise, self.offset, self.mask_frac, self.p = gain, noise, offset, mask_frac, p

    def __call__(self, x, rng):
        if rng.random() > self.p:
            return x
        C, L = x.shape
        x = x * (1 + self.gain * rng.standard_normal((C, 1))).astype(np.float32)
        x = x + (self.offset * rng.standard_normal((C, 1))).astype(np.float32)
        x = x + (self.noise * rng.standard_normal(x.shape)).astype(np.float32)
        if self.mask_frac > 0 and rng.random() < 0.5:
            w = int(L * self.mask_frac * rng.random()); s = rng.integers(0, max(1, L - w))
            x[:, s:s + w] = 0.0
        return x


class WindowDataset(torch.utils.data.Dataset):
    """Random-crop windows at train time (crops_per_run per epoch); fixed non-overlapping windows at test time."""
    def __init__(self, runs, modalities, win_s, class_to_idx, normalizer, train, crops_per_run=8, augment=None, seed=0):
        self.runs, self.mods, self.win_s, self.c2i, self.norm = runs, modalities, win_s, class_to_idx, normalizer
        self.train, self.k, self.aug = train, crops_per_run, augment
        self.rng = np.random.default_rng(seed)
        self.lens = {m: int(round(win_s * hz)) for m, hz, _ in modalities}
        if train:
            self.index = [(i, None) for i in range(len(runs)) for _ in range(crops_per_run)]
        else:
            self.index = []
            for i, r in enumerate(runs):
                m0, hz0, _ = modalities[0]
                n_win = run_modality(r, m0).shape[1] // self.lens[m0]
                self.index += [(i, j) for j in range(n_win)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        r = self.runs[i]
        # one relative start position shared by all modalities, so fused windows are time-aligned
        m0, hz0, _ = self.mods[0]
        n0 = run_modality(r, m0).shape[1]
        if j is None:
            frac = self.rng.random() * max(0.0, 1.0 - self.lens[m0] / n0)
        else:
            frac = j * self.lens[m0] / n0
        out = []
        for m, hz, _ in self.mods:
            x = run_modality(r, m); L = self.lens[m]
            s = min(int(frac * x.shape[1]), max(0, x.shape[1] - L))
            w = x[:, s:s + L]
            if w.shape[1] < L:
                w = np.pad(w, ((0, 0), (0, L - w.shape[1])), mode='edge')
            w = self.norm(w, m)
            if self.train and self.aug is not None:
                w = self.aug(np.array(w, copy=True), self.rng)
            out.append(torch.from_numpy(np.ascontiguousarray(w)))
        return out, self.c2i[r['cls']], i


def collate(batch):
    xs = [torch.stack([b[0][m] for b in batch]) for m in range(len(batch[0][0]))]
    y = torch.tensor([b[1] for b in batch]); g = torch.tensor([b[2] for b in batch])
    return xs, y, g


def split_within(runs, n_folds, fold, seed=0):
    """Run-grouped K-fold within the given runs, stratified by config so every fold sees every (class, cfg)."""
    rng = np.random.default_rng(seed)
    by = {}
    for i, r in enumerate(runs):
        by.setdefault(r['cfg'], []).append(i)
    test = set()
    for cfg, idx in sorted(by.items()):
        idx = list(idx); rng.shuffle(idx)
        test.update(idx[fold::n_folds])
    train = [i for i in range(len(runs)) if i not in test]
    return train, sorted(test)


def split_val(train_idx, runs, frac=0.2, seed=0):
    """Hold out a run-grouped validation subset of the training runs (for early stopping), stratified by config."""
    rng = np.random.default_rng(seed + 1)
    by = {}
    for i in train_idx:
        by.setdefault(runs[i]['cfg'], []).append(i)
    val = set()
    for cfg, idx in sorted(by.items()):
        idx = list(idx); rng.shuffle(idx)
        val.update(idx[:max(1, int(round(frac * len(idx))))])
    return [i for i in train_idx if i not in val], sorted(val)
