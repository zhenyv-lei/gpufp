#!/usr/bin/env python3
"""Aggregate openset.py JSONs: mean ± sd over (test session, unknown split) per (channel, model, norm, win, supcon) and score."""
import glob, json, os, sys
import numpy as np
d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(d, '*.json'))):
    r = json.load(open(f)); a = r['args']
    key = (a['channel'], a['model'], a['norm'], a['win'], a.get('supcon', 0) + 10 * (a.get('ensemble', 1) > 1))
    for sc, v in r['scores'].items():
        rows.setdefault((key, sc), []).append((v['auroc'], v['auroc_run'], v['open_f1'], v['closed_balacc']))
print(f"{'channel':13s} {'model':7s} {'norm':7s} {'win':>4} {'sc':>4} {'score':8s} {'n':>2}  {'AUROC':>13}  {'AUROC(run)':>13}  {'open-F1':>13}  {'closed':>13}")
for (k, sc) in sorted(rows):
    v = np.array(rows[(k, sc)])
    f = lambda j: f"{v[:, j].mean():.3f} ± {v[:, j].std():.3f}"
    print(f"{k[0]:13s} {k[1]:7s} {k[2]:7s} {k[3]:4g} {k[4]:4g} {sc:8s} {len(v):2d}  {f(0):>13}  {f(1):>13}  {f(2):>13}  {f(3):>13}")
