#!/usr/bin/env python3
"""Multi-tenant robustness across the three co-tenant types (results/q_multitenant). Run from the repository root."""
import glob, json
import numpy as np
R = 'results'
L = lambda p: json.load(open(p))
mean = lambda fs, k='balacc': np.mean([L(f)[k] for f in fs]) if fs else float('nan')
TEN = {'loader': ('m1,m2', 'm3'), 'compute': ('m4', 'm5'), 'render': ('m6', 'm7')}
print('Telemetry (train clean t5-t8). Window balacc, 2 s [0.5 s]')
print(f"{'input':16s} {'model':9s} {'clean':>13s} " + ' '.join(f'{t:>13s}' for t in TEN))
for ch in ('P1-nomem', 'P1-nomem+pcie', 'pcie'):
    for m in ('rf', 'cnngru', 'resnet1d'):
        cl = [mean(glob.glob(f'{R}/pcie/loso-t?_{ch}_{m}_global_w{w}_s0.json')) for w in ('2', '0.5')]
        cells = []
        for t, (tm, _) in TEN.items():
            v = [mean(sum([glob.glob(f'{R}/q_multitenant/loso-{M}_{ch}_{m}_*_w{w}_s0.json') for M in tm.split(',')], [])) for w in ('2', '0.5')]
            cells.append(f'{v[0]:.3f} [{v[1]:.3f}]')
        print(f'{ch:16s} {m:9s} {cl[0]:.3f} [{cl[1]:.3f}] ' + ' '.join(f'{c:>13s}' for c in cells))
print('Probe / fusion (train clean s7-s10). Window balacc, 2 s [0.1 s]')
for ch in ('P2', 'fusion-nomem', 'fusion-nomem+pcie'):
    for m in ('rf', 'cnngru'):
        cl = [mean(glob.glob(f'{R}/q_p2pcie/closed/loso-s*_{ch}_{m}_*_w{w}_s0.json')) for w in ('2', '0.1')]
        cells = []
        for t, (_, pm) in TEN.items():
            v = [mean(glob.glob(f'{R}/q_multitenant/loso-{pm}_{ch}_{m}_*_w{w}_s0.json')) for w in ('2', '0.1')]
            cells.append(f'{v[0]:.3f} [{v[1]:.3f}]')
        print(f'{ch:16s} {m:9s} {cl[0]:.3f} [{cl[1]:.3f}] ' + ' '.join(f'{c:>13s}' for c in cells))
