#!/usr/bin/env python3
"""Time-to-identify: how much observation does the learned model need?

Trains the model once on short windows (--win, e.g. 0.1 s) under leave-one-session-out, then on every test run
accumulates evidence over consecutive windows from the start of the run: the decision after T seconds is the argmax of
the mean log-softmax over the windows that end before T. Reports balanced accuracy vs T (0.1 ... 8 s), the single-window
accuracy, and the smallest T reaching 0.95 / 0.99.

  tti.py --sessions s1,s2,s3,s4 --test-session s4 --channel P2 --norm hybrid --win 0.1
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Augment, Normalizer, WindowDataset, channel_spec, collate, load_sessions, split_val   # noqa: E402
from models import Fingerprinter                                                                        # noqa: E402
from train import device, predict                                                                       # noqa: E402
from objectives import ProjectionHead, make_train_loader, proto_loss, supcon_loss                       # noqa: E402


def fit(model, dl_tr, dl_va, a, dev):
    """Train with objective a.objective in {ce, supcon, proto}; metric losses weighted by a.metric_w (defaults: ce, 1.0)."""
    objective = getattr(a, 'objective', 'ce'); w = getattr(a, 'metric_w', 1.0)
    proj = ProjectionHead(sum(e.out_dim for e in model.encs)).to(dev) if objective == 'supcon' else None
    params = list(model.parameters()) + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, bad, state = -1.0, 0, None
    for ep in range(a.epochs):
        model.train()
        for xs, y, _ in dl_tr:
            xs = [x.to(dev) for x in xs]; y = y.to(dev); opt.zero_grad(set_to_none=True)
            z = model.embed(xs); loss = loss_fn(model.head(z), y)
            if objective == 'supcon':
                loss = loss + w * supcon_loss(proj(z), y)
            elif objective == 'proto':
                loss = loss + w * proto_loss(z, y)
            loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step()
        sched.step()
        lv, yv, _ = predict(model, dl_va, dev); acc = balanced_accuracy_score(yv, lv.argmax(1).numpy())
        if acc > best + 1e-4:
            best, bad, state = acc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= a.patience:
            break
    model.load_state_dict(state)
    return best, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset/data')
    ap.add_argument('--sessions', default='s1,s2,s3,s4'); ap.add_argument('--test-session', required=True)
    ap.add_argument('--classes', default=None)
    ap.add_argument('--channel', default='P2'); ap.add_argument('--model', default='cnngru'); ap.add_argument('--norm', default='hybrid')
    ap.add_argument('--win', type=float, default=0.1)
    ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--patience', type=int, default=30); ap.add_argument('--crops', type=int, default=32)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--objective', default='ce', choices=['ce', 'supcon', 'proto']); ap.add_argument('--metric-w', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--no-aug', action='store_true', help='no amplitude augmentation (telemetry)')
    ap.add_argument('--out', default='results/tti'); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = device(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    runs = load_sessions(a.root, a.sessions.split(','), a.classes.split(',') if a.classes else None)
    classes = sorted({r['cls'] for r in runs}); c2i = {c: i for i, c in enumerate(classes)}
    te = [i for i, r in enumerate(runs) if r['session'] == a.test_session]
    tr_all = [i for i, r in enumerate(runs) if r['session'] != a.test_session]
    tr, va = split_val(tr_all, runs, 0.2, a.seed)
    mods = channel_spec(a.channel)
    norm = Normalizer(a.norm).fit([runs[i] for i in tr], [m for m, _, _ in mods])
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=sh, collate_fn=collate, num_workers=0)
    dl_tr = make_train_loader(WindowDataset([runs[i] for i in tr], mods, a.win, c2i, norm, True, a.crops, (None if a.no_aug else Augment()), a.seed), a.bs, a.objective, collate, seed=a.seed)
    dl_va = mk(WindowDataset([runs[i] for i in va], mods, a.win, c2i, norm, False), False)
    ds_te = WindowDataset([runs[i] for i in te], mods, a.win, c2i, norm, False); dl_te = mk(ds_te, False)
    shapes = [(norm.n_channels(c), int(round(a.win * hz))) for _, hz, c in mods]
    model = Fingerprinter(a.model, shapes, len(classes)).to(dev)
    tag = a.tag or f"tti-{a.test_session}_{a.channel}_{a.model}_{a.norm}_w{a.win:g}{'_' + a.objective if a.objective != 'ce' else ''}_s{a.seed}"
    print(f'[{tag}] {len(classes)} classes, train {len(tr)} val {len(va)} test {len(te)} runs, window {a.win} s | {dev}', flush=True)
    best, n_ep = fit(model, dl_tr, dl_va, a, dev)
    lt, yt, gt = predict(model, dl_te, dev)
    logp = torch.log_softmax(lt, 1).numpy()
    # window index within its run (test windows are emitted in order per run)
    jidx = np.array([j for (_, j) in ds_te.index])
    single = float(balanced_accuracy_score(yt, logp.argmax(1)))
    Ts = [t for t in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0) if t >= a.win - 1e-9]
    curve = []
    for T in Ts:
        nwin = max(1, int(round(T / a.win)))
        preds, labels = [], []
        for r in np.unique(gt):
            m = (gt == r) & (jidx < nwin)
            if not m.any():
                continue
            preds.append(int(logp[m].mean(0).argmax())); labels.append(int(yt[m][0]))
        curve.append({'T_s': T, 'n_windows': nwin, 'balacc': float(balanced_accuracy_score(labels, preds)), 'n_runs': len(labels)})
    tti = {thr: next((c['T_s'] for c in curve if c['balacc'] >= thr), None) for thr in (0.9, 0.95, 0.99)}
    res = {'tag': tag, 'args': vars(a), 'classes': classes, 'single_window_balacc': single, 'curve': curve,
           'time_to_identify_s': {str(k): v for k, v in tti.items()}, 'best_val_balacc': float(best), 'epochs_run': n_ep,
           'secs': time.time() - t0, 'ts': datetime.datetime.now().isoformat(timespec='seconds')}
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[{tag}] single-window {single:.3f} | " + ' '.join(f"{c['T_s']:g}s:{c['balacc']:.3f}" for c in curve)
          + f" | T@0.95 {tti[0.95]} s, T@0.99 {tti[0.99]} s | {res['secs']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
