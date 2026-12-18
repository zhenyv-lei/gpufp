#!/usr/bin/env python3
"""Summarise the 2026-10-25 experiment queue (results/q_*). Run from the repository root."""
import glob, json, os, re, collections
import numpy as np
R = 'results'
def L(p): return json.load(open(p))
def ms(v): v = np.array(v, float); return f"{v.mean():.3f}±{v.std():.3f}" if len(v) else '-'
P = lambda *a: print(*a, flush=True)
CH2 = ['P2', 'fusion-nomem', 'fusion-nomem+pcie']; CHT = ['P1-nomem', 'P1-nomem+pcie', 'pcie']

P('== B1 Phase 2 with PCIe, s7-s10 LOSO: closed-set window balacc (run-level)')
for ch in CH2:
    for w in ('0.1', '2'):
        row = []
        for m in ('rf', 'cnngru'):
            fs = glob.glob(f'{R}/q_p2pcie/closed/loso-s*_{ch}_{m}_*_w{w}_s0.json')
            row.append(f"{m} {ms([L(f)['balacc'] for f in fs])} ({ms([L(f)['run_balacc'] for f in fs])}) n{len(fs)}")
        P(f'  {ch:18s} w{w:4s} ' + ' | '.join(row))
P('== B1 time to identify (CNN-GRU, 0.1 s windows): single window; accumulated 0.2 / 0.5 / 1 / 2 s')
for ch in CH2:
    D = [L(f) for f in glob.glob(f'{R}/q_p2pcie/tti/tti-s*_{ch}_*.json')]
    cur = collections.defaultdict(list)
    for d in D:
        for c in d['curve']: cur[c['T_s']].append(c['balacc'])
    P(f"  {ch:18s} single {ms([d['single_window_balacc'] for d in D])} | " + ' '.join(f"{t:g}s {np.mean(cur[t]):.3f}" for t in (0.2, 0.5, 1.0, 2.0) if t in cur))
P('== B1 hard pairs, window balacc, w0.1 / w0.5 / w2 (RF | CNN-GRU)')
for pr in sorted(os.listdir(f'{R}/q_p2pcie/pairs')):
    for ch in CH2:
        cells = []
        for m in ('rf', 'cnngru'):
            cells.append(' / '.join(f"{np.mean([L(f)['balacc'] for f in glob.glob(f'{R}/q_p2pcie/pairs/{pr}/loso-s*_{ch}_{m}_*_w{w}_s0.json')]):.3f}" for w in ('0.1', '0.5', '2')))
        P(f'  {pr:22s} {ch:18s} RF {cells[0]} | NN {cells[1]}')
P('== B1 open-set (near unknowns, 3 rotations x 4 folds): AUROC')
for ch in CH2:
    D = [L(f) for f in glob.glob(f'{R}/q_p2pcie/openset/loso-s*_u?_{ch}_*.json')]
    P(f'  {ch:18s} n{len(D)} ' + '  '.join(f"{k} {ms([d['scores'][k]['auroc'] for d in D])}" for k in ('rf_msp', 'nn_knn', 'ens_knn', 'ens_energy', 'ens_msp')))
P('== B1 enrolment of 4 new classes (encoder frozen): balacc (new-class recall) at k=1/3/5')
for ch in CH2:
    D = [L(f) for f in glob.glob(f'{R}/q_p2pcie/enrol/*_{ch}_*.json')]
    for meth in ('proto_train', 'head_ext'):
        cells = []
        for k in (1, 3, 5):
            v = [r[meth] for d in D for r in d['results'] if r['k'] == k]
            cells.append(f"k{k} {np.mean([x['balacc'] for x in v]):.3f} ({np.mean([x['unknown_recall'] for x in v]):.2f})")
        P(f'  {ch:18s} {meth:12s} n{len(D)} ' + '  '.join(cells))
P('== B1b stability: train s1-s6 -> test s7..s10 (P2, 2 s)')
for m in ('rf', 'cnngru'):
    fs = sorted(glob.glob(f'{R}/q_stability/*_{m}_*.json'))
    P(f"  {m:7s} " + ' '.join(f"{re.search(r'loso-(s\d+)', f).group(1)} {L(f)['balacc']:.3f}" for f in fs) + f"  mean {np.mean([L(f)['balacc'] for f in fs]):.3f}")
P('== B2 far unknowns with PCIe (all protocol classes known): AUROC / unknown windows rejected at 5% false alarm')
for ch in CH2 + CHT:
    D = [L(f) for f in glob.glob(f'{R}/q_farunk2/loso-*_ufar_{ch}_*.json')]
    if not D: continue
    P(f'  {ch:18s} n{len(D)} ' + '  '.join(f"{k} {np.mean([d['scores'][k]['auroc'] for d in D]):.3f}/{np.mean([d['scores'][k]['unknown_reject_rate'] for d in D]):.2f}" for k in ('rf_msp', 'ens_knn', 'ens_energy', 'ens_msp')))
    pc = collections.defaultdict(list)
    for d in D:
        for c, r in d['scores']['rf_msp']['per_class_reject'].items(): pc[c].append(r)
    P(f'  {"":18s} RF per-class reject: ' + ' '.join(f'{c} {np.mean(v):.2f}' for c, v in sorted(pc.items())))
P('== B3 multi-tenant: train clean -> test with noise tenant (window balacc); clean reference = same-session-pool LOSO')
for ch in CHT:
    for w in ('0.5', '2'):
        cells = []
        for m in ('rf', 'cnngru', 'resnet1d'):
            v = [L(f)['balacc'] for f in glob.glob(f'{R}/q_multitenant/loso-m[12]_{ch}_{m}_*_w{w}_s0.json')]
            ref = [L(f)['balacc'] for f in glob.glob(f'{R}/pcie/loso-t?_{ch}_{m}_global_w{w}_s0.json')]
            cells.append(f"{m} {np.mean(v):.3f} (clean {np.mean(ref):.3f})" if v else f'{m} -')
        P(f'  {ch:18s} w{w:4s} ' + ' | '.join(cells))
for ch in CH2:
    for w in ('0.1', '2'):
        cells = []
        for m in ('rf', 'cnngru'):
            v = [L(f)['balacc'] for f in glob.glob(f'{R}/q_multitenant/loso-m3_{ch}_{m}_*_w{w}_s0.json')]
            ref = [L(f)['balacc'] for f in glob.glob(f'{R}/q_p2pcie/closed/loso-s*_{ch}_{m}_*_w{w}_s0.json')]
            cells.append(f"{m} {np.mean(v):.3f} (clean {np.mean(ref):.3f})")
        P(f'  {ch:18s} w{w:4s} ' + ' | '.join(cells))
P('== B4 open-set structural changes (near unknowns, 3 rotations x 4 folds): AUROC by arm; closed-set balacc of ensemble')
arms = [('base', lambda t: '_sub' not in t and '_oe' not in t), ('sub', lambda t: '_sub' in t and '_oe' not in t),
        ('oe', lambda t: '_oe' in t and '_sub' not in t), ('sub+oe', lambda t: '_sub' in t and '_oe' in t)]
for ch in ('P2', 'fusion-nomem', 'P1-nomem'):
    allf = glob.glob(f'{R}/q_openset_struct/loso-*_u?_{ch}_*.json')
    for name, sel in arms:
        D = [L(f) for f in allf if sel(os.path.basename(f))]
        P(f'  {ch:13s} {name:7s} n{len(D):2d} ' + '  '.join(f"{k} {ms([d['scores'][k]['auroc'] for d in D])}" for k in ('rf_msp', 'nn_knn', 'ens_knn', 'ens_energy', 'ens_msp'))
          + f"  closed {np.mean([d['scores']['ens_msp']['closed_balacc'] for d in D]):.3f}")
