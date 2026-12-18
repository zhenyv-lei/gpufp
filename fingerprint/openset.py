#!/usr/bin/env python3
"""Open-set recognition (H2): train on KNOWN classes only, test on a held-out session containing known + UNKNOWN classes.

  openset.py --sessions s1,s2,s3 --test-session s3 --unknown-split 1 --channel P2 --model cnngru --norm hybrid --win 2.0

Unknown-ness scores (higher = more likely unknown), each evaluated by AUROC (known vs unknown, window- and run-level):
  rf_msp     : Random-Forest baseline, 1 - max class probability
  feat_knn   : hand-crafted features (the forest's, z-scored on the training windows), Euclidean distance to the k-th
               nearest TRAINING window (k = --knn): the classical counterpart of nn_knn
  iforest    : Isolation Forest on the same z-scored features, -score_samples (density, no class labels)
  nn_msp     : neural classifier, 1 - max softmax
  nn_dist    : neural embedding, cosine distance to the nearest known-class centroid (centroids from training windows)
  nn_knn     : neural embedding, cosine distance to the k-th nearest TRAINING window (k = --knn, Sun et al. 2022)
  nn_energy  : -T * logsumexp(logits / T) (Liu et al. 2020), T = 1
  nn_mcd     : MC-dropout (--mcd passes with dropout active, BatchNorm frozen): 1 - mean max-softmax
  ens_*      : with --ensemble E > 1, the same scores from E independently seeded models (mean softmax / mean energy /
               mean kNN distance) plus ens_entropy (entropy of the mean softmax)
Open-set F1 = macro-F1 over K known classes + one "unknown" class, with the threshold set on the (known-only) validation
windows at a 5 % false-unknown rate; closed-set balanced accuracy on the known test windows is reported alongside.
--no-nn computes only the three classical scores (seconds instead of minutes; same splits, so they pair with a full run).
Optional --supcon W adds a supervised-contrastive term on L2-normalised embeddings (plan §3, contrastive encoder).
The three unknown splits are those frozen in protocol.yaml.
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
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_rf import run_windows                                                                           # noqa: E402
from data import Augment, Normalizer, WindowDataset, channel_spec, collate, load_sessions, split_val          # noqa: E402
from models import Fingerprinter                                                                              # noqa: E402
from train import device, predict                                                                                      # noqa: E402
from tti import fit                                                                                           # noqa: E402
from objectives import make_train_loader                                                                      # noqa: E402

OPEN_SPLITS = {1: ['distilbert', 'qwen05b', 'vgg16', 'inthash'],
               2: ['resnext50', 'gpt2', 'mobilenet_v3', 'sgemm'],
               3: ['resnet101', 'bert_base', 'vit_b16', 'idle']}


def supcon(z, y, tau=0.1):
    z = F.normalize(z, dim=1); sim = z @ z.t() / tau
    n = len(y); eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    return -(logp * pos).sum(1)[npos > 0].div(npos[npos > 0]).mean()


@torch.no_grad()
def embed_all(model, loader, dev):
    model.eval(); Z, L, Y, G = [], [], [], []
    for xs, y, g in loader:
        xs = [x.to(dev) for x in xs]; z = model.embed(xs)
        Z.append(z.float().cpu()); L.append(model.head(z).float().cpu()); Y.append(y); G.append(g)
    return torch.cat(Z).numpy(), torch.cat(L).numpy(), torch.cat(Y).numpy(), torch.cat(G).numpy()


def auroc_pair(score, is_unknown, g=None):
    out = {'auroc': float(roc_auc_score(is_unknown, score))}
    if g is not None:
        runs = np.unique(g); s = np.array([score[g == r].mean() for r in runs]); u = np.array([is_unknown[g == r][0] for r in runs])
        out['auroc_run'] = float(roc_auc_score(u, s))
    return out


def reject_stats(score, thr, is_unknown, g, runs):
    """Operating point at the validation threshold: rejection rate of unknown windows (overall and per unknown class),
    acceptance rate of known windows, and run-level rejection (mean score over the run >= thr)."""
    rej = score >= thr; out = {'unknown_reject_rate': float(rej[is_unknown == 1].mean()) if is_unknown.any() else None,
                               'known_accept_rate': float((~rej)[is_unknown == 0].mean())}
    cls = np.array([runs[i]['cls'] for i in g])
    out['per_class_reject'] = {c: float(rej[(cls == c) & (is_unknown == 1)].mean()) for c in sorted(set(cls[is_unknown == 1]))}
    ru = np.array([score[g == r].mean() >= thr for r in np.unique(g) if is_unknown[g == r][0] == 1])
    out['unknown_reject_rate_run'] = float(ru.mean()) if len(ru) else None
    return out


def open_f1(score, pred_known, y_true_k1, thr, K):
    """pred: known class if score < thr else K (= unknown). y_true_k1 uses K for unknown."""
    pred = np.where(score < thr, pred_known, K)
    return float(f1_score(y_true_k1, pred, average='macro'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset/data')
    ap.add_argument('--sessions', default='s1,s2,s3,s4'); ap.add_argument('--test-session', required=True)
    ap.add_argument('--unknown-split', type=int, default=1, choices=[1, 2, 3]); ap.add_argument('--unknown', default=None, help="comma list, or 'none' (no rotation: every protocol class known)")
    ap.add_argument('--unknown-sessions', default=None, help='extra sessions whose runs are all unknown test windows (far-unknown workloads, e.g. f1)')
    ap.add_argument('--channel', default='P2'); ap.add_argument('--model', default='cnngru'); ap.add_argument('--norm', default='hybrid')
    ap.add_argument('--win', type=float, default=2.0); ap.add_argument('--supcon', type=float, default=0.0, help='alias: --objective supcon --metric-w W')
    ap.add_argument('--objective', default='ce', choices=['ce', 'supcon', 'proto']); ap.add_argument('--metric-w', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--patience', type=int, default=30); ap.add_argument('--crops', type=int, default=32)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--fur', type=float, default=0.05, help='false-unknown rate allowed on validation known windows (threshold)')
    ap.add_argument('--knn', type=int, default=10); ap.add_argument('--mcd', type=int, default=20); ap.add_argument('--ensemble', type=int, default=1)
    ap.add_argument('--subclass', action='store_true', help='train on configurations (class__cfg) as sub-classes; scores are aggregated back to classes')
    ap.add_argument('--oe-sessions', default=None, help='outlier exposure: sessions whose runs are auxiliary outliers in training (uniform-target loss), never test data')
    ap.add_argument('--oe-w', type=float, default=0.5, help='weight of the outlier-exposure loss')
    ap.add_argument('--no-nn', action='store_true', help='classical scores only (rf_msp, feat_knn, iforest); no network is trained')
    ap.add_argument('--rate', type=float, default=50.0, help='telemetry rate for the hand-crafted features (1 = the baseline paper\'s nvidia-smi regime)')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--no-aug', action='store_true', help='no amplitude augmentation (telemetry)'); ap.add_argument('--out', default='results/openset'); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    if a.supcon > 0:
        a.objective, a.metric_w = 'supcon', a.supcon
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = device(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    unknown = [] if a.unknown == 'none' else (a.unknown.split(',') if a.unknown else OPEN_SPLITS[a.unknown_split])
    usess = a.unknown_sessions.split(',') if a.unknown_sessions else []
    runs = load_sessions(a.root, a.sessions.split(',') + usess)
    far = sorted({r['cls'] for r in runs if r['session'] in usess})
    all_classes = sorted({r['cls'] for r in runs if r['session'] not in usess})
    unknown = unknown + [c for c in far if c not in unknown]
    known = [c for c in all_classes if c not in unknown]; K = len(known)
    c2i = {c: i for i, c in enumerate(known)}
    tr_all = [i for i, r in enumerate(runs) if r['session'] != a.test_session and r['session'] not in usess and r['cls'] in known]
    te = [i for i, r in enumerate(runs) if r['session'] == a.test_session or r['session'] in usess]
    tr, va = split_val(tr_all, runs, 0.2, a.seed)
    mods = channel_spec(a.channel)
    tag = a.tag or f"loso-{a.test_session}_u{'far' if a.unknown == 'none' else a.unknown_split}{'+' + '+'.join(usess) if usess and a.unknown != 'none' else ''}_{a.channel}_{'classical' + (f'_r{a.rate:g}Hz' if a.rate < 50 else '') if a.no_nn else a.model + '_' + a.norm}_w{a.win:g}{'_' + a.objective if a.objective != 'ce' else ''}{'_e' + str(a.ensemble) if a.ensemble > 1 else ''}{'_sub' if a.subclass else ''}{'_oe' + a.oe_sessions.replace(',', '+') if a.oe_sessions else ''}_s{a.seed}"
    print(f'[{tag}] known {K} {known} | unknown {unknown} | train {len(tr)} val {len(va)} test {len(te)} runs | {dev}', flush=True)
    res = {'tag': tag, 'args': vars(a), 'known': known, 'unknown': unknown, 'scores': {}}

    # ---------------- classical baselines: Random Forest (max-probability), feature kNN, Isolation Forest ----------------
    def feats(idx):
        X, y, g = [], [], []
        for i in idx:
            for f in run_windows(runs[i], mods, a.win, a.rate, 'global'):
                X.append(f); y.append(c2i.get(runs[i]['cls'], K)); g.append(i)
        return np.nan_to_num(np.array(X)), np.array(y), np.array(g)
    Xtr, ytr, _ = feats(tr); Xva, yva, _ = feats(va); Xte, yte, gte = feats(te)
    rf = RandomForestClassifier(300, class_weight='balanced', min_samples_leaf=2, n_jobs=-1, random_state=a.seed).fit(Xtr, ytr)
    unk = (yte == K).astype(int)
    p_te = rf.predict_proba(Xte); pk = p_te.argmax(1)       # the forest is the closed-set classifier for every classical score
    def add_classical(name, s_va, s_te):
        thr = np.quantile(s_va, 1 - a.fur)
        res['scores'][name] = {**auroc_pair(s_te, unk, gte), 'open_f1': open_f1(s_te, pk, yte, thr, K),
                               'closed_balacc': float(balanced_accuracy_score(yte[unk == 0], pk[unk == 0])), 'thr': float(thr),
                               **reject_stats(s_te, thr, unk, gte, runs)}
    add_classical('rf_msp', 1 - rf.predict_proba(Xva).max(1), 1 - p_te.max(1))
    zs = StandardScaler().fit(Xtr); Ftr, Fva, Fte = zs.transform(Xtr), zs.transform(Xva), zs.transform(Xte)
    bank = NearestNeighbors(n_neighbors=a.knn).fit(Ftr)
    kth = lambda F: bank.kneighbors(F)[0][:, -1]
    add_classical('feat_knn', kth(Fva), kth(Fte))
    iso = IsolationForest(n_estimators=300, n_jobs=-1, random_state=a.seed).fit(Ftr)
    add_classical('iforest', -iso.score_samples(Fva), -iso.score_samples(Fte))
    if a.no_nn:
        res.update({'n_test_windows': int(len(yte)), 'n_unknown_windows': int(unk.sum()), 'secs': time.time() - t0,
                    'ts': datetime.datetime.now().isoformat(timespec='seconds')})
        return report(res, a.out, tag)

    # ---------------- neural model(s) ----------------
    norm = Normalizer(a.norm).fit([runs[i] for i in tr], [m for m, _, _ in mods])
    # output label space of the network: classes, or configurations (class__cfg) with --subclass
    subs = sorted({runs[i]['cfg'] for i in tr_all}) if a.subclass else known
    Kout = len(subs); s2i = {k: i for i, k in enumerate(subs)}
    sub2cls = np.array([c2i[k.split('__')[0]] for k in subs]) if a.subclass else np.arange(K)
    nn_key = lambda r: r['cfg'] if (a.subclass and r['cls'] in known) else r['cls']
    nn_runs = [dict(r, cls=nn_key(r)) for r in runs]
    class Mapped(dict):
        def __getitem__(self, k): return s2i.get(k, Kout)
    def to_cls_y(y):
        return np.where(y >= Kout, K, sub2cls[np.minimum(y, Kout - 1)])
    def to_cls_logits(L):
        if not a.subclass:
            return L
        T = torch.from_numpy(L)
        return torch.stack([torch.logsumexp(T[:, torch.from_numpy(sub2cls == k)], 1) for k in range(K)], 1).numpy()
    ds_va = WindowDataset([nn_runs[i] for i in va], mods, a.win, Mapped(), norm, False)
    ds_te = WindowDataset([nn_runs[i] for i in te], mods, a.win, Mapped(), norm, False)
    ds_trf = WindowDataset([nn_runs[i] for i in tr], mods, a.win, Mapped(), norm, False)    # fixed windows of the training runs (kNN bank)
    oe_runs = load_sessions(a.root, a.oe_sessions.split(',')) if a.oe_sessions else []
    if oe_runs:
        print(f'outlier exposure: {len(oe_runs)} runs from {a.oe_sessions} ({sorted({r["cls"] for r in oe_runs})}), weight {a.oe_w}', flush=True)
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=sh, collate_fn=collate, num_workers=0)
    dl_va, dl_te, dl_trf = mk(ds_va, False), mk(ds_te, False), mk(ds_trf, False)
    shapes = [(norm.n_channels(c), int(round(a.win * hz))) for _, hz, c in mods]
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def fit_oe(model, dl_tr, dl_oe, seed):
        """Cross-entropy on known windows + oe_w * cross-entropy to the uniform distribution on auxiliary outliers."""
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        bestv, bad, state, it_oe = -1.0, 0, None, iter(dl_oe)
        for ep in range(a.epochs):
            model.train()
            for xs, y, _ in dl_tr:
                try:
                    xo, _, _ = next(it_oe)
                except StopIteration:
                    it_oe = iter(dl_oe); xo, _, _ = next(it_oe)
                xs = [x.to(dev) for x in xs]; xo = [x.to(dev) for x in xo]; y = y.to(dev); opt.zero_grad(set_to_none=True)
                loss = ce(model(xs), y) - a.oe_w * torch.log_softmax(model(xo), 1).mean(1).mean()
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            sched.step()
            lv, yv, _ = predict(model, dl_va, dev); acc = balanced_accuracy_score(yv, lv.argmax(1).numpy())
            if acc > bestv + 1e-4:
                bestv, bad, state = acc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= a.patience:
                break
        model.load_state_dict(state)
        return bestv

    def train_one(seed):
        torch.manual_seed(seed)
        ds_tr = WindowDataset([nn_runs[i] for i in tr], mods, a.win, Mapped(), norm, True, a.crops, (None if a.no_aug else Augment()), seed)
        dl_tr = make_train_loader(ds_tr, a.bs, a.objective, collate, seed=seed)
        model = Fingerprinter(a.model, shapes, Kout).to(dev)
        if oe_runs:
            ds_oe = WindowDataset(oe_runs, mods, a.win, Mapped(), norm, True, a.crops, (None if a.no_aug else Augment()), seed + 7)
            dl_oe = torch.utils.data.DataLoader(ds_oe, batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
            return model, fit_oe(model, dl_tr, dl_oe, seed)
        best, _ = fit(model, dl_tr, dl_va, a, dev)
        return model, best

    @torch.no_grad()
    def mc_dropout(model, loader, passes):
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
        P = []
        for xs, _, _ in loader:
            xs = [x.to(dev) for x in xs]
            P.append(torch.stack([model(xs).softmax(1) for _ in range(passes)]).mean(0).float().cpu())
        model.eval(); return torch.cat(P).numpy()

    nz = lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    def knn_dist(bank, Z, k):
        sims = nz(Z) @ nz(bank).T
        return 1 - np.sort(sims, axis=1)[:, -k]

    te_runs = [runs[i] for i in te]
    def add_score(name, s_va, s_te, pk, y_true, unk_mask, g):
        thr = np.quantile(s_va, 1 - a.fur)
        res['scores'][name] = {**auroc_pair(s_te, unk_mask, g), 'open_f1': open_f1(s_te, pk, y_true, thr, K),
                               'closed_balacc': float(balanced_accuracy_score(y_true[unk_mask == 0], pk[unk_mask == 0])), 'thr': float(thr),
                               **reject_stats(s_te, thr, unk_mask, g, te_runs)}     # NN group ids index the test subset

    members, bests = [], []
    for e in range(a.ensemble):
        m, b = train_one(a.seed + 1000 * e); members.append(m); bests.append(b)
    best = float(np.mean(bests))
    SM_va, SM_te, EN_va, EN_te, KN_va, KN_te = [], [], [], [], [], []
    for e, model in enumerate(members):
        Ztr, _, ytr_n, _ = embed_all(model, dl_trf, dev)
        Zva, Lva, yva_n, _ = embed_all(model, dl_va, dev); Zte, Lte, yte_n, gte_n = embed_all(model, dl_te, dev)
        ytr_n, yva_n, yte_n = to_cls_y(ytr_n), to_cls_y(yva_n), to_cls_y(yte_n); Lva, Lte = to_cls_logits(Lva), to_cls_logits(Lte)
        unk_n = (yte_n == K).astype(int)
        sm_va = torch.from_numpy(Lva).softmax(1).numpy(); sm_te = torch.from_numpy(Lte).softmax(1).numpy()
        en_va = -torch.logsumexp(torch.from_numpy(Lva), 1).numpy(); en_te = -torch.logsumexp(torch.from_numpy(Lte), 1).numpy()
        kn_va = knn_dist(Ztr, Zva, a.knn); kn_te = knn_dist(Ztr, Zte, a.knn)
        SM_va.append(sm_va); SM_te.append(sm_te); EN_va.append(en_va); EN_te.append(en_te); KN_va.append(kn_va); KN_te.append(kn_te)
        if e == 0:                                                   # single-model scores from member 0
            pk = Lte.argmax(1)
            add_score('nn_msp', 1 - sm_va.max(1), 1 - sm_te.max(1), pk, yte_n, unk_n, gte_n)
            add_score('nn_energy', en_va, en_te, pk, yte_n, unk_n, gte_n)
            add_score('nn_knn', kn_va, kn_te, pk, yte_n, unk_n, gte_n)
            C = nz(np.stack([nz(Ztr)[ytr_n == k].mean(0) for k in range(K)]))
            d_va = 1 - (nz(Zva) @ C.T); d_te = 1 - (nz(Zte) @ C.T)
            add_score('nn_dist', d_va.min(1), d_te.min(1), d_te.argmin(1), yte_n, unk_n, gte_n)
            if a.mcd > 0:
                mc_va = mc_dropout(model, dl_va, a.mcd); mc_te = mc_dropout(model, dl_te, a.mcd)
                if a.subclass:
                    mc_va = np.stack([mc_va[:, sub2cls == k].sum(1) for k in range(K)], 1); mc_te = np.stack([mc_te[:, sub2cls == k].sum(1) for k in range(K)], 1)
                add_score('nn_mcd', 1 - mc_va.max(1), 1 - mc_te.max(1), mc_te.argmax(1), yte_n, unk_n, gte_n)
    if a.ensemble > 1:
        sm_va = np.mean(SM_va, 0); sm_te = np.mean(SM_te, 0); pk = sm_te.argmax(1)
        add_score('ens_msp', 1 - sm_va.max(1), 1 - sm_te.max(1), pk, yte_n, unk_n, gte_n)
        ent = lambda p: -(p * np.log(p + 1e-12)).sum(1)
        add_score('ens_entropy', ent(sm_va), ent(sm_te), pk, yte_n, unk_n, gte_n)
        add_score('ens_energy', np.mean(EN_va, 0), np.mean(EN_te, 0), pk, yte_n, unk_n, gte_n)
        add_score('ens_knn', np.mean(KN_va, 0), np.mean(KN_te, 0), pk, yte_n, unk_n, gte_n)
    res.update({'best_val_balacc': float(best), 'n_test_windows': int(len(yte_n)), 'n_unknown_windows': int(unk_n.sum()),
                'secs': time.time() - t0, 'ts': datetime.datetime.now().isoformat(timespec='seconds')})
    report(res, a.out, tag)


def report(res, out, tag):
    with open(os.path.join(out, tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[{tag}] " + ' | '.join(f"{k}: AUROC {v['auroc']:.3f} (run {v['auroc_run']:.3f}) openF1 {v['open_f1']:.3f} closed {v['closed_balacc']:.3f} rej {v['unknown_reject_rate']:.3f} acc {v['known_accept_rate']:.3f}"
                                   for k, v in res['scores'].items()) + f" | {res['secs']:.0f} s", flush=True)
    for k, v in res['scores'].items():
        print(f"   {k:12s} per-class reject: " + ' '.join(f"{c}:{r:.2f}" for c, r in v['per_class_reject'].items()), flush=True)


if __name__ == '__main__':
    main()
