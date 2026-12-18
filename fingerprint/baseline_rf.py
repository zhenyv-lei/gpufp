#!/usr/bin/env python3
"""Classical baseline (Rahman & Tajdari 2026 style): hand-crafted statistics per channel + Random Forest, on exactly the same
runs, splits, windows and channels as train.py, so the two are directly comparable.

  --rate 50 (default) uses the full-rate 50 Hz telemetry; --rate 1 decimates telemetry to 1 Hz first (the nvidia-smi / DCGM
  regime the baseline paper used; a 2 s window then holds 2 samples, an 8 s window 8). P2 is not affected by --rate.
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import channel_spec, load_sessions, run_modality, split_within   # noqa: E402
from features import feats_1d                                                # noqa: E402


def run_windows(run, mods, win_s, rate, norm='global'):
    """Feature vectors for the fixed non-overlapping windows of one run (same alignment rule as WindowDataset)."""
    m0, hz0, _ = mods[0]
    L0 = int(round(win_s * hz0)); n0 = run_modality(run, m0).shape[1]
    out = []
    for j in range(n0 // L0):
        frac = j * L0 / n0
        f = []
        for m, hz, _ in mods:
            x = run_modality(run, m); L = int(round(win_s * hz))
            s = min(int(frac * x.shape[1]), max(0, x.shape[1] - L)); w = x[:, s:s + L]
            if m.startswith('P1') and rate < hz:
                step = int(round(hz / rate)); w = w[:, ::step]
            for c in range(w.shape[0]):
                if norm == 'global':
                    f += feats_1d(w[c])
                else:
                    z = (w[c] - w[c].mean()) / (w[c].std() + 1e-6)
                    f += feats_1d(z) + ([float(w[c].mean()), float(w[c].std())] if norm == 'hybrid' else [])
        out.append(np.array(f, dtype=np.float64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset/data')
    ap.add_argument('--sessions', default='s1'); ap.add_argument('--classes', default=None)
    ap.add_argument('--split', default='within', choices=['within', 'loso'])
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--test-session', default=None)
    ap.add_argument('--channel', default='P2', choices=['P1', 'P1-nomem', 'P2', 'fusion', 'fusion-nomem', 'P1+pcie', 'P1-nomem+pcie', 'pcie', 'fusion-nomem+pcie'])
    ap.add_argument('--win', type=float, default=2.0)
    ap.add_argument('--rate', type=float, default=50.0, help='telemetry sampling rate to emulate (50 = native, 1 = nvidia-smi regime)')
    ap.add_argument('--norm', default='global', choices=['global', 'instance', 'hybrid'])
    ap.add_argument('--trees', type=int, default=300); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/dl'); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    sessions = a.sessions.split(',')
    runs = load_sessions(a.root, sessions, a.classes.split(',') if a.classes else None)
    classes = sorted({r['cls'] for r in runs}); c2i = {c: i for i, c in enumerate(classes)}
    if a.split == 'within':
        tr, te = split_within(runs, a.folds, a.fold, a.seed)
    else:
        te = [i for i, r in enumerate(runs) if r['session'] == a.test_session]
        tr = [i for i, r in enumerate(runs) if r['session'] != a.test_session]
    mods = channel_spec(a.channel)

    def build(idx):
        X, y, g = [], [], []
        for i in idx:
            for f in run_windows(runs[i], mods, a.win, a.rate, a.norm):
                X.append(f); y.append(c2i[runs[i]['cls']]); g.append(i)
        return np.nan_to_num(np.array(X)), np.array(y), np.array(g)
    Xtr, ytr, _ = build(tr); Xte, yte, gte = build(te)
    clf = RandomForestClassifier(a.trees, class_weight='balanced', min_samples_leaf=2, n_jobs=-1, random_state=a.seed).fit(Xtr, ytr)
    proba = clf.predict_proba(Xte); pred = proba.argmax(1)
    cm = confusion_matrix(yte, pred, labels=list(range(len(classes))))
    rp, ry = [], []
    for r in np.unique(gte):
        m = gte == r; rp.append(int(proba[m].mean(0).argmax())); ry.append(int(yte[m][0]))
    rate_tag = '' if a.rate >= 50 else f'_r{a.rate:g}Hz'
    where = '-' + a.test_session if a.split == 'loso' else '-' + a.sessions.replace(',', '+') + f'-f{a.fold}'   # session in the name: parallel within-session jobs must not collide
    tag = a.tag or f"{a.split}{where}_{a.channel}_rf{rate_tag}_{a.norm}_w{a.win:g}_s{a.seed}"
    res = {'tag': tag, 'args': vars(a), 'classes': classes, 'balacc': float(balanced_accuracy_score(yte, pred)),
           'macro_f1': float(f1_score(yte, pred, average='macro')), 'run_balacc': float(balanced_accuracy_score(ry, rp)),
           'n_windows': int(len(yte)), 'n_runs': int(len(np.unique(gte))), 'n_feats': int(Xtr.shape[1]),
           'per_class_recall': {c: float(cm[i, i] / max(1, cm[i].sum())) for i, c in enumerate(classes)}, 'confusion': cm.tolist(),
           'train_runs': len(tr), 'test_runs': len(te), 'secs': time.time() - t0, 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    worst = sorted(res['per_class_recall'].items(), key=lambda kv: kv[1])[:3]
    print(f"[{tag}] TEST balanced acc {res['balacc']:.3f}  macro-F1 {res['macro_f1']:.3f}  run-level {res['run_balacc']:.3f} "
          f"({res['n_windows']} windows, {res['n_feats']} feats) | weakest: {', '.join(f'{c} {r:.2f}' for c, r in worst)} | {res['secs']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
