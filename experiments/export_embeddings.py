#!/usr/bin/env python3
"""Export CNN-GRU embeddings for the embedding figure of the report (2026-12-17).

Trains one model on the training sessions (same settings as train.py), then writes the embeddings of the held-out
session's test windows and of the far-unknown session's windows, with labels and predictions.

  python experiments/export_embeddings.py --sessions s1,s2,s3,s4,s5,s6 --test-session s6 --unknown-session f1 --channel P2 --norm hybrid
  python experiments/export_embeddings.py --sessions t1,t2,t3,t4 --test-session t4 --unknown-session f1t --channel P1-nomem --norm global --no-aug
Writes results/embeddings/<channel>_<test-session>.npz   (from the repository root)
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fingerprint'))
from data import Augment, Normalizer, WindowDataset, channel_spec, collate, load_sessions, split_val   # noqa: E402
from models import Fingerprinter                                                                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='dataset/data')
ap.add_argument('--sessions', required=True); ap.add_argument('--test-session', required=True); ap.add_argument('--unknown-session', required=True)
ap.add_argument('--channel', default='P2'); ap.add_argument('--norm', default='hybrid'); ap.add_argument('--no-aug', action='store_true')
ap.add_argument('--win', type=float, default=2.0); ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--patience', type=int, default=12)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='results/embeddings')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); os.makedirs(a.out, exist_ok=True)

runs = load_sessions(a.root, a.sessions.split(','))
unk = load_sessions(a.root, [a.unknown_session])
classes = sorted({r['cls'] for r in runs}); c2i = {c: i for i, c in enumerate(classes)}
ukinds = sorted({r['cls'] for r in unk}); u2i = {c: i for i, c in enumerate(ukinds)}
te = [i for i, r in enumerate(runs) if r['session'] == a.test_session]
tr, va = split_val([i for i, r in enumerate(runs) if r['session'] != a.test_session], runs, 0.2, a.seed)
mods = channel_spec(a.channel)
norm = Normalizer(a.norm).fit([runs[i] for i in tr], [m for m, _, _ in mods])
mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=64, shuffle=sh, collate_fn=collate)
dl_tr = mk(WindowDataset([runs[i] for i in tr], mods, a.win, c2i, norm, True, 8, None if a.no_aug else Augment(), a.seed), True)
dl_va = mk(WindowDataset([runs[i] for i in va], mods, a.win, c2i, norm, False), False)
dl_te = mk(WindowDataset([runs[i] for i in te], mods, a.win, c2i, norm, False), False)
dl_un = mk(WindowDataset(unk, mods, a.win, u2i, norm, False), False)
shapes = [(norm.n_channels(c), int(round(a.win * hz))) for _, hz, c in mods]
model = Fingerprinter('cnngru', shapes, len(classes), p_drop=0.3, enc_kwargs={'width': 64, 'hidden': 128, 'p_drop': 0.2}).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)


@torch.no_grad()
def embed(loader):
    model.eval(); Z, P, Y = [], [], []
    for xs, y, _ in loader:
        z = model.embed([x.to(dev) for x in xs]); Z.append(z.float().cpu()); P.append(model.head(z).argmax(1).cpu()); Y.append(y)
    return torch.cat(Z).numpy(), torch.cat(P).numpy(), torch.cat(Y).numpy()


best, state, bad = -1.0, None, 0
for ep in range(a.epochs):
    model.train()
    for xs, y, _ in dl_tr:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model([x.to(dev) for x in xs]), y.to(dev)); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    sched.step()
    _, pv, yv = embed(dl_va); acc = balanced_accuracy_score(yv, pv)
    if acc > best + 1e-4:
        best, bad = acc, 0; state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
    if bad >= a.patience:
        break
model.load_state_dict(state)
Zte, Pte, Yte = embed(dl_te); Zun, Pun, Yun = embed(dl_un)
acc = balanced_accuracy_score(Yte, Pte)
fn = os.path.join(a.out, f'{a.channel}_{a.test_session}.npz')
np.savez_compressed(fn, z_known=Zte.astype(np.float32), y_known=Yte, pred_known=Pte, z_unknown=Zun.astype(np.float32), y_unknown=Yun,
                    pred_unknown=Pun, classes=np.array(classes), unknown_kinds=np.array(ukinds), test_balacc=acc)
print(f'{a.channel} test {a.test_session}: balanced accuracy {acc:.3f} on {len(Yte)} windows; {len(Yun)} unknown windows ({ukinds}) -> {fn}')
