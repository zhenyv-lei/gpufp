#!/usr/bin/env python3
"""Classical vs learned few-shot on identical support / test runs (2026-10-26).

Pairs every results/q_fewshot_classical JSON (forest arms rf_*) with the stored adapt.py JSON of the same mode, sessions,
held-out session, unknown split and channel, and prints mean window balanced accuracy per k over the matched cells.

  python experiments/aggregate_fewshot_classical.py [results]   (from the repository root)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else 'results'
LEARNED = {'enrol': ['adapt', 'q_p2pcie/enrol', 'pcie_suite/enrol'],
           'cotenant_clean': ['q_cotenant/adapt_clean'], 'cotenant_mixed': ['q_cotenant/adapt_mixed']}
TYPES = {'m1': 'loader', 'm2': 'loader', 'm3': 'loader', 'm4': 'compute', 'm5': 'compute', 'm6': 'render', 'm7': 'render'}
RF = ['rf_base', 'rf_pool', 'rf_pool_w', 'rf_sup']
NN = {'enrol': ['proto_train', 'head_ext'], 'session': ['none', 'proto', 'head', 'full']}


def key(a):
    return (a['mode'], a['sessions'], a['test_session'], a['unknown_split'] if a['mode'] == 'enrol' else 0, a['channel'])


def load(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(R, d, '*.json')):
            r = json.load(open(f)); a = r['args']
            if a.get('model') == 'cnngru' and a.get('objective', 'ce') == 'ce' and a['win'] == 2 and not a.get('no_nn'):
                out[key(a)] = r
    return out


for task, dirs in LEARNED.items():
    ln = load(dirs)
    cells = defaultdict(list)
    for f in glob.glob(os.path.join(R, 'q_fewshot_classical', task, '*.json')):
        c = json.load(open(f)); a = c['args']
        s = a['sessions'].split(',')
        grp = f"{s[0]}-{s[-1]}" if task == 'enrol' else TYPES[a['test_session']]
        cells[(grp, a['channel'])].append((c, ln.get(key(a))))
    print(f"\n=== {task}: window balanced accuracy, mean over matched cells (n){'; enrolled-class recall in brackets' if task == 'enrol' else ''}")
    for (grp, ch), lst in sorted(cells.items()):
        m = [(c, l) for c, l in lst if l is not None]
        ks = sorted({r['k'] for c, _ in m for r in c['results']})
        for k in ks:
            def col(src, name):
                v = [next((r[name] for r in d['results'] if r['k'] == k and name in r), None) for d in src]
                v = [x for x in v if x]
                if not v:
                    return None
                s = f"{np.mean([x['balacc'] for x in v]):.3f}"
                return s + (f" [{np.mean([x['unknown_recall'] for x in v]):.2f}]" if 'unknown_recall' in v[0] else '')
            cl = [(n, col([c for c, _ in m], n)) for n in RF]
            nn = [(n, col([l for _, l in m], n)) for n in NN['enrol' if task == 'enrol' else 'session']]
            print(f"  {grp:9s} {ch:13s} n={len(m):2d}{'' if len(m) == len(lst) else f'({len(lst)})'} k={k}  forest: "
                  + ' '.join(f"{n} {v}" for n, v in cl if v) + '  |  learned: ' + ' '.join(f"{n} {v}" for n, v in nn if v))

# seeds 0-2 for the compute / render co-tenants (seed 0: the two stored runs above; seeds 1-2: results/q_fewshot_seeds)
print('\n=== co-tenant adaptation over seeds 0-2: mean ± sd of window balanced accuracy (forest rf_pool_w | learned full fine-tune, best learned method)')
for base in ('clean', 'mixed'):
    cl0 = {key(json.load(open(f))['args']): json.load(open(f)) for f in glob.glob(os.path.join(R, 'q_fewshot_classical', f'cotenant_{base}', '*.json'))}
    ln0 = load(LEARNED[f'cotenant_{base}'])
    seeds = defaultdict(list)
    for k_, c in cl0.items():
        if k_ in ln0:
            seeds[k_].append({r['k']: {**r, **next(x for x in ln0[k_]['results'] if x['k'] == r['k'])} for r in c['results']})
    for f in glob.glob(os.path.join(R, 'q_fewshot_seeds', base, '*.json')):
        r = json.load(open(f)); seeds[key(r['args'])].append({x['k']: x for x in r['results']})
    for k_, lst in sorted(seeds.items(), key=lambda kv: (kv[0][4], kv[0][2])):
        for k in (1, 2):
            f_ = [d[k]['rf_pool_w']['balacc'] for d in lst]; n_ = [d[k]['full']['balacc'] for d in lst]
            b_ = [max(d[k][m]['balacc'] for m in ('proto', 'head', 'full')) for d in lst]
            ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
            print(f"  {base:5s} {TYPES[k_[2]]:8s} {k_[4]:13s} k={k} seeds={len(lst)}  forest {ms(f_)} | learned full {ms(n_)}, best {ms(b_)}")
