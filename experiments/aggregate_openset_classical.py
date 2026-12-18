#!/usr/bin/env python3
"""Classical vs learned open-set scores on identical splits (2026-10-26).

Pairs every results/q_openset_classical JSON (rf_msp, feat_knn, iforest) with the stored learned-model JSON of the same
(sessions, held-out session, unknown split, channel) at 2 s windows, and prints mean window AUROC and the fraction of
unknown windows rejected at the 5 % false-unknown threshold, over the matched cells only.

  python experiments/aggregate_openset_classical.py [results]   (from the repository root)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else 'results'
LEARNED = {'far': ['farunk', 'q_farunk2'], 'near': ['p1_clean/openset', 'q_openset_struct', 'q_p2pcie/openset']}
CLASSICAL = ['rf_msp', 'feat_knn', 'iforest']
NN = ['nn_knn', 'ens_knn', 'ens_energy', 'ens_msp']


def key(a):
    far = a.get('unknown') == 'none'
    return (a['sessions'], a['test_session'], 'far' if far else a['unknown_split'], a['channel'])


def plain(a):
    """The base learned arm: CNN-GRU, cross-entropy, 2 s, no sub-classes, no outlier exposure."""
    return (a['model'] == 'cnngru' and a['win'] == 2 and a.get('objective', 'ce') == 'ce' and a.get('supcon', 0) == 0
            and not a.get('subclass') and not a.get('oe_sessions'))


def load(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(R, d, '*.json'))):
            r = json.load(open(f))
            if plain(r['args']):
                k = key(r['args'])
                if k not in out or r['args'].get('ensemble', 1) > out[k]['args'].get('ensemble', 1):
                    out[k] = r                               # prefer the 5-model ensemble run where both exist
    return out


def group(k):
    s = k[0].split(',')
    return f"{s[0]}-{s[-1]}"


for task in ('far', 'near'):
    cl = {key(json.load(open(f))['args']): json.load(open(f)) for f in glob.glob(os.path.join(R, 'q_openset_classical', task, '*.json'))}
    ln = load(LEARNED[task])
    cells = defaultdict(list)
    for k, c in cl.items():
        cells[(group(k), k[3])].append((c, ln.get(k)))
    print(f"\n=== {task} unknowns: window AUROC / % unknown windows rejected at 5 % false-unknown (matched cells n; unmatched classical in brackets)")
    print(f"{'sessions':9s} {'channel':13s} {'n':>3} " + ' '.join(f"{s:>14s}" for s in CLASSICAL + NN))
    for (g, ch), lst in sorted(cells.items()):
        m = [(c, l) for c, l in lst if l is not None]
        row = []
        for s in CLASSICAL:
            src = m if m else lst
            v = [c['scores'][s] for c, _ in src]
            row.append(f"{np.mean([x['auroc'] for x in v]):.3f}/{100 * np.mean([x['unknown_reject_rate'] for x in v]):3.0f}%")
        for s in NN:
            v = [l['scores'][s] for _, l in m if s in l['scores']]
            row.append(f"{np.mean([x['auroc'] for x in v]):.3f}/{100 * np.mean([x['unknown_reject_rate'] for x in v]):3.0f}%" if v else '-')
        print(f"{g:9s} {ch:13s} {len(m):>3}{'' if len(m) == len(lst) else f'({len(lst)})'} " + ' '.join(f"{x:>14s}" for x in row))
    if task == 'far':
        print('\nper far-unknown class, % windows rejected (probe P2, all classical cells; learned on matched cells):')
        for g in sorted({group(k) for k in cl if k[3] == 'P2'}):
            for s, src in [(s, 'c') for s in CLASSICAL] + [(s, 'l') for s in ('ens_energy', 'ens_knn')]:
                acc = defaultdict(list)
                for k, c in cl.items():
                    if k[3] != 'P2' or group(k) != g:
                        continue
                    r = c if src == 'c' else ln.get(k)
                    if r is not None and s in r['scores']:
                        for u, v in r['scores'][s]['per_class_reject'].items():
                            acc[u].append(v)
                if acc:
                    print(f"  {g:9s} {s:11s} " + ' '.join(f"{u}:{100 * np.mean(v):3.0f}" for u, v in sorted(acc.items())))
