#!/usr/bin/env python3
"""Train / evaluate a fingerprinting model under the evaluation protocol (plan §4, §5).

Splits
  --split within  : run-grouped K-fold inside the given sessions (--folds, --fold); the within-session ceiling
  --split loso    : leave-one-session-out: train on all --sessions except --test-session, test on it (the headline)
Early stopping uses a run-grouped validation subset of the training runs; the test runs are touched once.

Example
  train.py --root dataset/data --sessions s1 --split within --fold 0 --channel P2 --model cnngru --win 2.0
  train.py --root dataset/data --sessions s1,s2,s3 --split loso --test-session s3 --channel fusion-nomem --model cnngru
Writes <out>/<tag>.json with balanced accuracy, macro-F1, per-class recall, confusion matrix, training curve.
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import Augment, Normalizer, WindowDataset, channel_spec, collate, load_sessions, split_val, split_within   # noqa: E402
from models import Fingerprinter                                                                                      # noqa: E402


def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    logits, ys, gs = [], [], []
    for xs, y, g in loader:
        logits.append(model([x.to(dev) for x in xs]).float().cpu()); ys.append(y); gs.append(g)
    return torch.cat(logits), torch.cat(ys).numpy(), torch.cat(gs).numpy()


def metrics(logits, y, classes, g=None):
    pred = logits.argmax(1).numpy()
    out = {'balacc': float(balanced_accuracy_score(y, pred)), 'macro_f1': float(f1_score(y, pred, average='macro')),
           'n_windows': int(len(y))}
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    out['per_class_recall'] = {c: float(cm[i, i] / max(1, cm[i].sum())) for i, c in enumerate(classes)}
    out['confusion'] = cm.tolist()
    if g is not None:                                              # run-level decision: average logits over a run's windows
        runs = np.unique(g); rp, ry = [], []
        for r in runs:
            m = g == r; rp.append(int(logits[m].softmax(1).mean(0).argmax())); ry.append(int(y[m][0]))
        out['run_balacc'] = float(balanced_accuracy_score(ry, rp)); out['n_runs'] = int(len(runs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset/data')
    ap.add_argument('--sessions', default='s1')
    ap.add_argument('--classes', default=None, help='comma list to restrict classes (e.g. a hard pair)')
    ap.add_argument('--split', default='within', choices=['within', 'loso'])
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--test-session', default=None)
    ap.add_argument('--channel', default='P2', choices=['P1', 'P1-nomem', 'P2', 'fusion', 'fusion-nomem', 'P1+pcie', 'P1-nomem+pcie', 'pcie', 'fusion-nomem+pcie'])
    ap.add_argument('--model', default='cnngru', choices=['cnngru', 'resnet1d', 'bigru', 'transformer'])
    ap.add_argument('--win', type=float, default=2.0)
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--crops', type=int, default=8, help='random crops per run per epoch')
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--norm', default='global', choices=['global', 'instance', 'hybrid'])
    ap.add_argument('--width', type=int, default=64); ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--head-dropout', type=float, default=0.3); ap.add_argument('--deltas', action='store_true', help='append first differences of telemetry channels')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/dl')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    import data as _data; _data.DELTAS = a.deltas
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = device(); os.makedirs(a.out, exist_ok=True)
    sessions = a.sessions.split(',')
    classes_filter = a.classes.split(',') if a.classes else None
    t0 = time.time()
    runs = load_sessions(a.root, sessions, classes_filter)
    classes = sorted({r['cls'] for r in runs}); c2i = {c: i for i, c in enumerate(classes)}
    if a.split == 'within':
        tr_all, te = split_within(runs, a.folds, a.fold, a.seed)
    else:
        assert a.test_session in sessions, '--test-session must be one of --sessions'
        te = [i for i, r in enumerate(runs) if r['session'] == a.test_session]
        tr_all = [i for i, r in enumerate(runs) if r['session'] != a.test_session]
    tr, va = split_val(tr_all, runs, 0.2, a.seed)
    mods = channel_spec(a.channel)
    norm = Normalizer(a.norm).fit([runs[i] for i in tr], [m for m, _, _ in mods])
    aug = None if a.no_aug else Augment()
    ds_tr = WindowDataset([runs[i] for i in tr], mods, a.win, c2i, norm, True, a.crops, aug, a.seed)
    ds_va = WindowDataset([runs[i] for i in va], mods, a.win, c2i, norm, False)
    ds_te = WindowDataset([runs[i] for i in te], mods, a.win, c2i, norm, False)
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=sh, collate_fn=collate, num_workers=0, drop_last=False)
    dl_tr, dl_va, dl_te = mk(ds_tr, True), mk(ds_va, False), mk(ds_te, False)
    shapes = [(norm.n_channels(c), int(round(a.win * hz))) for _, hz, c in mods]
    enc_kwargs = {'width': a.width, 'hidden': a.hidden, 'p_drop': a.dropout} if a.model == 'cnngru' else ({'width': a.width, 'p_drop': a.dropout} if a.model == 'resnet1d' else {'p_drop': a.dropout})
    model = Fingerprinter(a.model, shapes, len(classes), p_drop=a.head_dropout, enc_kwargs=enc_kwargs).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    where = '-' + a.test_session if a.split == 'loso' else '-' + a.sessions.replace(',', '+') + f'-f{a.fold}'   # session in the name: parallel within-session jobs must not collide
    tag = a.tag or f"{a.split}{where}_{a.channel}_{a.model}_{a.norm}_w{a.win:g}_s{a.seed}"
    print(f'[{tag}] {len(runs)} runs ({len(classes)} classes) train {len(tr)} val {len(va)} test {len(te)} | '
          f'{a.model} on {a.channel} {shapes} {n_par / 1e6:.2f}M params | {dev}', flush=True)
    best, best_state, bad, curve = -1.0, None, 0, []
    for ep in range(a.epochs):
        model.train(); tl, tn = 0.0, 0
        for xs, y, _ in dl_tr:
            xs = [x.to(dev) for x in xs]; y = y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xs), y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tl += loss.item() * len(y); tn += len(y)
        sched.step()
        lv, yv, _ = predict(model, dl_va, dev); va_acc = balanced_accuracy_score(yv, lv.argmax(1).numpy())
        curve.append({'epoch': ep, 'train_loss': tl / tn, 'val_balacc': float(va_acc)})
        if va_acc > best + 1e-4:
            best, bad = va_acc, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            print(f'  ep {ep:3d} loss {tl / tn:.3f} val {va_acc:.3f} best {best:.3f}', flush=True)
        if bad >= a.patience:
            break
    model.load_state_dict(best_state)
    lt, yt, gt = predict(model, dl_te, dev)
    res = metrics(lt, yt, classes, gt)
    res.update({'tag': tag, 'args': vars(a), 'classes': classes, 'n_params': n_par, 'best_val_balacc': float(best), 'epochs_run': len(curve),
                'curve': curve, 'train_runs': len(tr), 'val_runs': len(va), 'test_runs': len(te), 'secs': time.time() - t0,
                'ts': datetime.datetime.now().isoformat(timespec='seconds')})
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    worst = sorted(res['per_class_recall'].items(), key=lambda kv: kv[1])[:3]
    print(f"[{tag}] TEST balanced acc {res['balacc']:.3f}  macro-F1 {res['macro_f1']:.3f}  run-level {res['run_balacc']:.3f} "
          f"({res['n_windows']} windows, {res['n_runs']} runs) | weakest: {', '.join(f'{c} {r:.2f}' for c, r in worst)} | {res['secs']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
