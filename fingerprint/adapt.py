#!/usr/bin/env python3
"""Few-shot behaviour of the learned model under leave-one-session-out.

  --mode session : all classes known; adapt to the held-out session with k support runs per class
                   methods: none (base head) | proto (nearest centroid in embedding space, centroids from the k runs)
                            | head (fine-tune linear head on the k runs) | full (fine-tune everything, small lr)
  --mode enrol   : base model trained on the KNOWN classes of --unknown-split; the 4 unknown classes are ENROLLED
                   with k runs each, with no retraining of the encoder
                   methods: proto_train (known centroids from training data, unknown from the k runs)
                            | proto_support (all centroids from the k support runs of the new session)
                            | head_ext (head extended by 4 rows, fine-tuned on the k runs of all classes)
Classical counterpart (both modes, from the same support runs; the Random Forest of baseline_rf.py on its hand-crafted features):
  rf_base (session mode: the forest trained on the other sessions) | rf_pool (retrained on those runs + the k support runs)
  | rf_pool_w (same, support windows weighted to the same total as the training windows) | rf_sup (the k support runs alone)
--no-nn computes only these (seconds; the support / test split depends only on --seed, so it pairs with a full run).
Support runs are drawn from the held-out session (spread over its configurations); the test runs are the held-out
session's remaining runs and are identical for every k, so curves over k are comparable.

  adapt.py --sessions s1,s2,s3,s4 --test-session s4 --mode session --channel P2 --norm hybrid --win 2.0 --ks 0,1,2,3,5
"""
import argparse
import copy
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_rf import run_windows                                                                     # noqa: E402
from data import Augment, Normalizer, WindowDataset, channel_spec, collate, load_sessions, split_val   # noqa: E402
from models import Fingerprinter                                                                        # noqa: E402
from openset import OPEN_SPLITS                                                                         # noqa: E402
from tti import fit                                                                                     # noqa: E402
from objectives import make_train_loader                                                                # noqa: E402
from train import device, predict                                                                       # noqa: E402


@torch.no_grad()
def embed(model, loader, dev):
    model.eval(); Z, L, Y, G = [], [], [], []
    for xs, y, g in loader:
        xs = [x.to(dev) for x in xs]; z = model.embed(xs)
        Z.append(z.float().cpu()); L.append(model.head(z).float().cpu()); Y.append(y); G.append(g)
    return torch.cat(Z).numpy(), torch.cat(L).numpy(), torch.cat(Y).numpy(), torch.cat(G).numpy()


def nz(Z):
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


def centroids(Z, y, n_cls):
    C = np.zeros((n_cls, Z.shape[1]), dtype=np.float32)
    for k in range(n_cls):
        if (y == k).any():
            C[k] = nz(Z)[y == k].mean(0)
    return nz(C)


def metrics(pred, y, g, label='balacc'):
    out = {label: float(balanced_accuracy_score(y, pred))}
    runs = np.unique(g); rp = np.array([np.bincount(pred[g == r], minlength=pred.max() + 1).argmax() for r in runs]); ry = np.array([y[g == r][0] for r in runs])
    out[label + '_run'] = float(balanced_accuracy_score(ry, rp)); return out


def split_recall(m, pred, y, K):
    """Enrolment: recall over the known classes and over the enrolled ones."""
    m['known_recall'] = float(balanced_accuracy_score(y[y < K], pred[y < K])) if (y < K).any() else None
    m['unknown_recall'] = float(balanced_accuracy_score(y[y >= K], pred[y >= K])) if (y >= K).any() else None
    return m


def finetune(model, loader, a, dev, head_only, epochs, lr):
    model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad_(not head_only)
    for p in model.head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=a.wd)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for _ in range(epochs):
        model.train() if not head_only else model.eval()
        for xs, y, _ in loader:
            xs = [x.to(dev) for x in xs]; y = y.to(dev); opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xs), y); loss.backward(); opt.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset/data')
    ap.add_argument('--sessions', default='s1,s2,s3,s4'); ap.add_argument('--test-session', required=True)
    ap.add_argument('--mode', default='session', choices=['session', 'enrol']); ap.add_argument('--unknown-split', type=int, default=1)
    ap.add_argument('--channel', default='P2'); ap.add_argument('--model', default='cnngru'); ap.add_argument('--norm', default='hybrid')
    ap.add_argument('--win', type=float, default=2.0); ap.add_argument('--ks', default='0,1,2,3,5')
    ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--patience', type=int, default=30); ap.add_argument('--crops', type=int, default=32)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--ft-epochs', type=int, default=30); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--no-aug', action='store_true', help='no amplitude augmentation (telemetry)')
    ap.add_argument('--objective', default='ce', choices=['ce', 'supcon', 'proto']); ap.add_argument('--metric-w', type=float, default=1.0)
    ap.add_argument('--no-nn', action='store_true', help='classical arms only (rf_*); no network is trained')
    ap.add_argument('--rate', type=float, default=50.0, help='telemetry rate for the hand-crafted features (1 = the baseline paper\'s nvidia-smi regime)')
    ap.add_argument('--out', default='results/adapt'); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = device(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    ks = [int(k) for k in a.ks.split(',')]; kmax = max(ks)
    runs = load_sessions(a.root, a.sessions.split(','))
    all_classes = sorted({r['cls'] for r in runs})
    unknown = OPEN_SPLITS[a.unknown_split] if a.mode == 'enrol' else []
    known = [c for c in all_classes if c not in unknown]
    classes = known + unknown                                            # known first: indices 0..K-1, unknown K..13
    c2i = {c: i for i, c in enumerate(classes)}; K = len(known)
    # base training set: other sessions, known classes only
    tr_all = [i for i, r in enumerate(runs) if r['session'] != a.test_session and r['cls'] in known]
    tr, va = split_val(tr_all, runs, 0.2, a.seed)
    # held-out session: support pool (kmax runs per class, spread over cfgs) vs test (the rest)
    rng = np.random.default_rng(a.seed)
    held = [i for i, r in enumerate(runs) if r['session'] == a.test_session]
    support_pool, test = {}, []
    for c in classes:
        idx = [i for i in held if runs[i]['cls'] == c]
        by_cfg = {}
        for i in idx:
            by_cfg.setdefault(runs[i]['cfg'], []).append(i)
        order = []
        cfgs = sorted(by_cfg)
        for cfg in cfgs:
            rng.shuffle(by_cfg[cfg])
        while len(order) < kmax and any(by_cfg.values()):
            for cfg in cfgs:
                if by_cfg[cfg] and len(order) < kmax:
                    order.append(by_cfg[cfg].pop())
        support_pool[c] = order; test += [i for i in idx if i not in order]
    mods = channel_spec(a.channel)
    tag = a.tag or f"adapt-{a.mode}{'-u' + str(a.unknown_split) if a.mode == 'enrol' else ''}-{a.test_session}_{a.channel}_{'classical' + (f'_r{a.rate:g}Hz' if a.rate < 50 else '') if a.no_nn else a.model + '_' + a.norm}_w{a.win:g}{'_' + a.objective if a.objective != 'ce' else ''}_s{a.seed}"

    # ---------------- classical counterpart: the forest, retrained with the same support runs ----------------
    def feats(idx):
        X, y, g = [], [], []
        for i in idx:
            for f in run_windows(runs[i], mods, a.win, a.rate, 'global'):
                X.append(f); y.append(c2i[runs[i]['cls']]); g.append(i)
        return np.nan_to_num(np.array(X)), np.array(y), np.array(g)
    forest = lambda X, y, w=None: RandomForestClassifier(300, class_weight='balanced', min_samples_leaf=2, n_jobs=-1, random_state=a.seed).fit(X, y, sample_weight=w)
    Xb, yb, _ = feats(tr_all); Xt, yt, gt = feats(test)
    rf_rows, base_m = {}, (metrics(forest(Xb, yb).predict(Xt), yt, gt) if a.mode == 'session' else None)
    for k in ks:
        row = {'rf_base': base_m} if base_m else {}
        if k > 0:
            Xs, ys, _ = feats([i for c in classes for i in support_pool[c][:k]])
            Xp, yp = np.vstack([Xb, Xs]), np.concatenate([yb, ys])
            w = np.concatenate([np.ones(len(yb)), np.full(len(ys), len(yb) / len(ys))])
            for name, clf in (('rf_pool', forest(Xp, yp)), ('rf_pool_w', forest(Xp, yp, w)), ('rf_sup', forest(Xs, ys))):
                pred = clf.predict(Xt); row[name] = metrics(pred, yt, gt)
                if a.mode == 'enrol':
                    split_recall(row[name], pred, yt, K)
        rf_rows[k] = row
    res = {'tag': tag, 'args': vars(a), 'classes': classes, 'known': known, 'unknown': unknown, 'test_runs': len(test), 'results': []}
    if a.no_nn:
        for k in ks:
            if rf_rows[k]:
                res['results'].append({'k': k, **rf_rows[k]})
                print(f"[{tag}] k={k}: " + ' | '.join(f"{n} {v['balacc']:.3f} (run {v['balacc_run']:.3f})" for n, v in rf_rows[k].items()), flush=True)
        res['secs'] = time.time() - t0; res['ts'] = datetime.datetime.now().isoformat(timespec='seconds')
        with open(os.path.join(a.out, tag + '.json'), 'w') as f:
            json.dump(res, f, indent=1)
        return

    norm = Normalizer(a.norm).fit([runs[i] for i in tr], [m for m, _, _ in mods])
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=sh, collate_fn=collate, num_workers=0)
    dl_tr = make_train_loader(WindowDataset([runs[i] for i in tr], mods, a.win, c2i, norm, True, a.crops, (None if a.no_aug else Augment()), a.seed), a.bs, a.objective, collate, seed=a.seed)
    dl_va = mk(WindowDataset([runs[i] for i in va], mods, a.win, c2i, norm, False), False)
    dl_trf = mk(WindowDataset([runs[i] for i in tr], mods, a.win, c2i, norm, False), False)
    dl_te = mk(WindowDataset([runs[i] for i in test], mods, a.win, c2i, norm, False), False)
    shapes = [(norm.n_channels(c), int(round(a.win * hz))) for _, hz, c in mods]
    base = Fingerprinter(a.model, shapes, K).to(dev)
    print(f'[{tag}] known {K} unknown {len(unknown)} | base train {len(tr)} val {len(va)} | held-out support pool {kmax}/class, test {len(test)} runs | {dev}', flush=True)
    best, _ = fit(base, dl_tr, dl_va, a, dev)
    Ztr, _, ytr, _ = embed(base, dl_trf, dev)
    Zte, Lte, yte, gte = embed(base, dl_te, dev)
    C_train = centroids(Ztr, ytr, len(classes))                       # unknown rows stay zero until enrolled
    res['base_val_balacc'] = float(best)
    for k in ks:
        sup = [i for c in classes for i in support_pool[c][:k]]
        row = {'k': k, **rf_rows[k]}
        if a.mode == 'session':
            row['none'] = metrics(Lte.argmax(1), yte, gte)
            if k > 0:
                dl_sup_f = mk(WindowDataset([runs[i] for i in sup], mods, a.win, c2i, norm, False), False)
                Zs, _, ys, _ = embed(base, dl_sup_f, dev)
                Cs = centroids(Zs, ys, len(classes))
                row['proto'] = metrics((nz(Zte) @ Cs.T).argmax(1), yte, gte)
                dl_sup = mk(WindowDataset([runs[i] for i in sup], mods, a.win, c2i, norm, True, a.crops, (None if a.no_aug else Augment()), a.seed), True)
                mh = finetune(base, dl_sup, a, dev, True, a.ft_epochs, 1e-3); lh, _, _ = predict(mh, dl_te, dev); row['head'] = metrics(lh.argmax(1).numpy(), yte, gte)
                mf = finetune(base, dl_sup, a, dev, False, a.ft_epochs, 1e-4); lf, _, _ = predict(mf, dl_te, dev); row['full'] = metrics(lf.argmax(1).numpy(), yte, gte)
        else:
            if k == 0:
                continue
            dl_sup_f = mk(WindowDataset([runs[i] for i in sup], mods, a.win, c2i, norm, False), False)
            Zs, _, ys, _ = embed(base, dl_sup_f, dev)
            Cs = centroids(Zs, ys, len(classes))
            C_mix = C_train.copy(); C_mix[K:] = Cs[K:]
            for name, C in (('proto_train', C_mix), ('proto_support', Cs)):
                pred = (nz(Zte) @ C.T).argmax(1); row[name] = split_recall(metrics(pred, yte, gte), pred, yte, K)
            # head extension: new rows initialised from the enrolled prototypes (scaled), then fine-tune the head on k runs of all classes
            ext = copy.deepcopy(base); old = ext.head[1]
            new = nn.Linear(old.in_features, len(classes)).to(dev)
            with torch.no_grad():
                new.weight[:K] = old.weight; new.bias[:K] = old.bias
                new.weight[K:] = torch.from_numpy(Cs[K:]).to(dev) * old.weight.norm(dim=1).mean(); new.bias[K:] = old.bias.mean()
            ext.head[1] = new
            dl_sup = mk(WindowDataset([runs[i] for i in sup], mods, a.win, c2i, norm, True, a.crops, (None if a.no_aug else Augment()), a.seed), True)
            mh = finetune(ext, dl_sup, a, dev, True, a.ft_epochs, 1e-3); lh, _, _ = predict(mh, dl_te, dev); pred = lh.argmax(1).numpy()
            row['head_ext'] = split_recall(metrics(pred, yte, gte), pred, yte, K)
        res['results'].append(row)
        print(f"[{tag}] k={k}: " + ' | '.join(f"{n} {v['balacc']:.3f} (run {v['balacc_run']:.3f})" for n, v in row.items() if n != 'k'), flush=True)
    res['secs'] = time.time() - t0; res['ts'] = datetime.datetime.now().isoformat(timespec='seconds')
    with open(os.path.join(a.out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
