#!/usr/bin/env python3
"""Aggregate train.py / baseline_rf.py JSONs: mean ± sd over folds per (channel, model, norm, win). usage: aggregate.py <dir> [glob]"""
import glob, json, os, sys
import numpy as np
d = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else '*.json'
rows = {}
for f in sorted(glob.glob(os.path.join(d, pat))):
    r = json.load(open(f)); a = r['args']
    model = a.get('model', 'rf' + ('' if a.get('rate', 50) >= 50 else f"@{a['rate']:g}Hz"))
    key = (a['split'], a['channel'], model, a.get('norm', 'global'), a['win'])
    rows.setdefault(key, []).append((r['balacc'], r.get('run_balacc', np.nan), r.get('secs', 0)))
print(f"{'split':8s} {'channel':13s} {'model':12s} {'norm':9s} {'win':>4}  {'n':>2}  {'window balacc':>16}  {'run-level':>14}")
for k in sorted(rows):
    v = np.array(rows[k])
    print(f"{k[0]:8s} {k[1]:13s} {k[2]:12s} {k[3]:9s} {k[4]:4g}  {len(v):2d}  {v[:,0].mean():.3f} ± {v[:,0].std():.3f}     {v[:,1].mean():.3f} ± {v[:,1].std():.3f}")
