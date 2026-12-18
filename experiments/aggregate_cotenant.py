#!/usr/bin/env python3
"""Co-tenant remedies (results/q_cotenant): clean-trained vs mixed-condition training vs few-shot adaptation. Run from repo root."""
import glob, json
import numpy as np
R = 'results'
L = lambda p: json.load(open(p))
TEL = {'loader': ['m1', 'm2'], 'compute': ['m4'], 'render': ['m6']}
PRB = {'loader': ['m3'], 'compute': ['m5'], 'render': ['m7']}
def bal(pattern):
    fs = glob.glob(pattern); return np.mean([L(f)['balacc'] for f in fs]) if fs else float('nan')
def adapt(base, sess, ch):
    out = {}
    for M in sess:
        for f in glob.glob(f'{R}/q_cotenant/adapt_{base}/adapt-session-{M}_{ch}_cnngru_*.json'):
            for r in L(f)['results']:
                for meth in ('none', 'proto', 'head', 'full'):
                    if meth in r: out.setdefault((r['k'], meth), []).append(r[meth]['balacc'])
    return {k: np.mean(v) for k, v in out.items()}
print('Window balanced accuracy, 2 s windows (chance 0.07). clean-trained = trained on clean sessions only;')
print('mixed = clean + the other co-tenant types (held-out type never seen); +k = adapted with k runs/class of the test session.')
for title, groups, chans, models in (('TELEMETRY (5 fields)', TEL, ['P1-nomem'], ['rf', 'cnngru', 'resnet1d']),
                                     ('PROBE / FUSION', PRB, ['P2', 'fusion-nomem'], ['rf', 'cnngru'])):
    print('==', title)
    for ch in chans:
        for t, sess in groups.items():
            clean = '  '.join(f"{m} {np.mean([bal(f'{R}/q_multitenant/loso-{M}_{ch}_{m}_*_w2_s0.json') for M in sess]):.3f}" for m in models)
            mixed = '  '.join(f"{m} {np.mean([bal(f'{R}/q_cotenant/mixed/loso-{M}_{ch}_{m}_*_w2_s0.json') for M in sess]):.3f}" for m in models)
            ac, am = adapt('clean', sess, ch), adapt('mixed', sess, ch)
            fmt = lambda a: ' '.join(f"k{k} {max(a.get((k, m), 0) for m in ('none', 'proto', 'head', 'full')):.3f}" for k in (0, 1, 2))
            best = lambda a, k: max(((a.get((k, m), -1), m) for m in ('proto', 'head', 'full')))
            print(f'  {ch:13s} {t:8s} clean-trained: {clean}')
            print(f'  {"":13s} {"":8s} mixed       : {mixed}')
            print(f'  {"":13s} {"":8s} CNN-GRU few-shot from clean base: {fmt(ac)} (best k2 method {best(ac,2)[1]}) | from mixed base: {fmt(am)} (best k2 {best(am,2)[1]})')
