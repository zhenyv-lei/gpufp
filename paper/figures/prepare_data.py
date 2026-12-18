#!/usr/bin/env python3
"""Compact data for the trace, probe-calibration and embedding figures of the report.

The raw recordings (the released dataset) and the exported embeddings are not in this repository. This script
reduces them to two small JSON files that make_figures.py reads, so the figures can be rebuilt without them.

  raw : a folder holding t1/<class>__<cfg>/run_001.npz and s3/<class>__<cfg>/run_001.npz (from the dataset or your own collection)
  emb : a folder holding P2_s6.npz and P1-nomem_t4.npz (written by experiments/export_embeddings.py)

  uv run --with numpy --with scikit-learn python paper/figures/prepare_data.py <raw> <emb>   (from the repository root)
"""
import json
import sys

import numpy as np
from sklearn.manifold import TSNE

RAW, EMB, OUT = sys.argv[1], sys.argv[2], 'paper/figures/fig_data'
VICTIMS = ['bert_base__16', 'distilbert__16', 'resnet50__16', 'resnet101__16']
HIST = ['idle__0', 'bert_base__16', 'resnet50__16', 'sgemm__4096']
T0, T1 = 3.2, 3.3                     # probe window shown, seconds from the start of the capture (inside one 1 s launch)


def telem(cfg):
    T = np.load(f'{RAW}/t1/{cfg}/run_001.npz')['telem']
    return T[:, 0] - T[0, 0], T        # columns: time, power, util_gpu, util_mem, mem_used, sm_clk, mem_clk, temp


def probe(cfg):
    P = np.load(f'{RAW}/s3/{cfg}/run_001.npz')['probe']
    return (P[:, 0] - P[0, 0]).astype(float) / 1e9, P[:, 1].astype(float) / 1000.0     # seconds, ns per step


traces = {'window_s': [T0, T1], 'victims': {}, 'hist': {}}
for cfg in VICTIMS:
    t, T = telem(cfg); tp, lat = probe(cfg); m = (tp >= T0) & (tp < T1)
    traces['victims'][cfg] = {'t': np.round(t, 3).tolist(), 'power': np.round(T[:, 1], 2).tolist(), 'util_gpu': T[:, 2].tolist(),
                              'util_mem': T[:, 3].tolist(), 'probe_t_ms': np.round((tp[m] - T0) * 1000, 3).tolist(),
                              'probe_ns': np.round(lat[m], 1).tolist(), 'probe_rate_hz': float(len(lat) / tp[-1])}
edges = np.logspace(np.log10(100), np.log10(1600), 97)
traces['hist_edges'] = np.round(edges, 2).tolist()
for cfg in HIST:
    tp, lat = probe(cfg)
    h, _ = np.histogram(lat, bins=edges)
    traces['hist'][cfg] = {'frac': np.round(h / h.sum(), 5).tolist(), 'median': float(np.median(lat)), 'rate_hz': float(len(lat) / tp[-1])}
json.dump(traces, open(f'{OUT}/traces.json', 'w'))

tsne = {}
for name, fn in (('probe', 'P2_s6.npz'), ('telemetry', 'P1-nomem_t4.npz')):
    z = np.load(f'{EMB}/{fn}')
    Z = np.concatenate([z['z_known'], z['z_unknown']])
    xy = TSNE(n_components=2, metric='cosine', init='pca', perplexity=30, random_state=0).fit_transform(Z)
    nk = len(z['z_known'])
    tsne[name] = {'classes': z['classes'].tolist(), 'unknown_kinds': z['unknown_kinds'].tolist(), 'test_balacc': float(z['test_balacc']),
                  'xy_known': np.round(xy[:nk], 2).tolist(), 'y_known': z['y_known'].tolist(),
                  'xy_unknown': np.round(xy[nk:], 2).tolist(), 'y_unknown': z['y_unknown'].tolist()}
json.dump(tsne, open(f'{OUT}/tsne.json', 'w'))
print('written', OUT, {k: (len(v['xy_known']), len(v['xy_unknown'])) for k, v in tsne.items()})
