#!/usr/bin/env python3
"""Figures and table numbers of the final report, from the stored result JSONs.

  uv run --with numpy --with matplotlib python paper/figures/make_figures.py   (from the repository root)
Writes paper/figures/*.pdf and prints the numbers used in the tables.
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

R, OUT = 'results', 'paper/figures'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'axes.linewidth': 0.6})
BLUE, GOLD, GREY, RED = '#1f4e9c', '#b8860b', '#777777', '#b03a2e'


def load(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, pat)))]


def ms(v):
    return f'{np.mean(v):.3f} ± {np.std(v):.3f} (n={len(v)})'


# ---------------------------------------------------------------- closed set
print('== closed set, leave one session out')
for d, chans, wins, models in [('final_phase1_t4', ['P1-nomem', 'P1'], ['2', '0.5'], ['rf', 'cnngru', 'resnet1d']),
                               ('final_loso6', ['P2', 'fusion-nomem'], ['0.1', '2'], ['rf', 'cnngru'])]:
    for ch in chans:
        for w in wins:
            for m in models:
                rs = [r for r in load(f'{d}/loso-*_{ch}_{m}_*_w{w}_s0.json')]
                if rs:
                    print(f'  {d:16s} {ch:13s} w{w:4s} {m:9s} window {ms([r["balacc"] for r in rs])}  run {np.mean([r["run_balacc"] for r in rs]):.3f}')
print('== stability s1-s6 -> s7-s10')
for m in ('cnngru', 'rf'):
    print('  ', m, ms([r['balacc'] for r in load(f'q_stability/loso-*_P2_{m}_*_w2_s0.json')]))

# ---------------------------------------------------------------- hard pairs
print('== hard pairs (window balanced accuracy)')
for pair in ('bert_base_distilbert', 'resnet50_resnet101', 'resnet50_resnext50', 'gpt2_qwen05b'):
    for d, ch in (('p1_clean/pairs', 'P1-nomem'), ('pairs_loso', 'P2'), ('pairs_loso', 'P1-nomem')):
        for m in ('rf', 'cnngru'):
            row = []
            for w in ('0.1', '2'):
                rs = load(f'{d}/{pair}/loso-*_{ch}_{m}_*_w{w}_s0.json')
                row.append(f'w{w}: {np.mean([r["balacc"] for r in rs]):.3f} (n={len(rs)})' if rs else f'w{w}: -')
            print(f'  {pair:22s} {d:15s} {ch:9s} {m:7s} ' + '  '.join(row))

# ---------------------------------------------------------------- time to identify (figure)
def curve(pat):
    rs = load(pat)
    T = [c['T_s'] for c in rs[0]['curve']]
    A = np.array([[c['balacc'] for c in r['curve']] for r in rs])
    return np.array(T), A.mean(0), A.std(0), np.mean([r['single_window_balacc'] for r in rs]), len(rs)


fig, ax = plt.subplots(figsize=(3.3, 2.2))
print('== time to identify')
for pat, lab, col, ls, mk, ytxt in [('tti6/tti-*_P2_cnngru_hybrid_w0.05_s0.json', 'probe', GOLD, '-', 'o', 0.981),
                                    ('tti/tti-*_fusion-nomem_cnngru_hybrid_w0.1_s0.json', 'fusion (dashed)', 'k', '--', 's', 1.012),
                                    ('p1_clean/tti/tti-*_P1-nomem_cnngru_global_w0.1_s0.json', 'telemetry, passive attacker', BLUE, '-', 'o', 0.926)]:
    T, m, s, single, n = curve(pat)
    print(f'  {lab:28s} n={n} single-window {single:.3f} | ' + ' '.join(f'{t:g}s:{a:.3f}' for t, a in zip(T, m)))
    ax.plot(T, m, ls, color=col, marker=mk, ms=2.5, lw=1.1)
    ax.fill_between(T, m - s, np.minimum(1, m + s), color=col, alpha=0.12, lw=0)
    ax.text(0.105, ytxt, lab, color=col, fontsize=6.8, va='center')
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '4', '8'])
ax.minorticks_off(); ax.set_ylim(0.9, 1.022); ax.set_yticks([0.9, 0.95, 1.0]); ax.set_xlabel('observation time (s)'); ax.set_ylabel('balanced accuracy')
ax.grid(axis='y', lw=0.3, alpha=0.5)
fig.tight_layout(pad=0.3); fig.savefig(f'{OUT}/tti.pdf'); plt.close(fig)

# ---------------------------------------------------------------- confusion matrices (figure)
ORDER = ['resnet18', 'resnet50', 'resnet101', 'resnext50', 'vgg16', 'mobilenet_v3', 'vit_b16', 'bert_base', 'distilbert', 'gpt2',
         'qwen05b', 'sgemm', 'inthash', 'idle']
SHORT = {'resnet18': 'ResNet-18', 'resnet50': 'ResNet-50', 'resnet101': 'ResNet-101', 'resnext50': 'ResNeXt-50', 'vgg16': 'VGG-16',
         'mobilenet_v3': 'MobileNet-V3', 'vit_b16': 'ViT-B/16', 'bert_base': 'BERT-base', 'distilbert': 'DistilBERT', 'gpt2': 'GPT-2',
         'qwen05b': 'Qwen2.5-0.5B', 'sgemm': 'SGEMM', 'inthash': 'Int. hash', 'idle': 'Idle'}


def confusion(pat):
    rs = load(pat); cls = rs[0]['classes']
    assert sorted(cls) == sorted(ORDER), (cls, ORDER)
    cm = sum(np.array(r['confusion']) for r in rs)
    idx = [cls.index(c) for c in ORDER]
    cm = cm[np.ix_(idx, idx)].astype(float)
    return cm / cm.sum(1, keepdims=True), len(rs)


print('== confusion: largest off-diagonal cells (true -> predicted)')
fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.05))
for ax, (pat, title) in zip(axes, [('final_phase1_t4/loso-*_P1-nomem_cnngru_global_w2_s0.json', 'Telemetry, 2 s windows'),
                                   ('final_loso6/loso-*_P2_cnngru_hybrid_w0.1_s0.json', 'Probe, 0.1 s windows')]):
    cm, n = confusion(pat)
    off = cm.copy(); np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:6], off.shape))[0]
    print(f'  {title} (n={n} folds): ' + '; '.join(f'{SHORT[ORDER[i]]}->{SHORT[ORDER[j]]} {off[i, j]:.3f}' for i, j in top))
    print('     recall: ' + ' '.join(f'{SHORT[c]} {cm[i, i]:.2f}' for i, c in enumerate(ORDER)))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(14):
        for j in range(14):
            if cm[i, j] >= 0.015 and i != j:
                ax.text(j, i, f'{100 * cm[i, j]:.0f}', ha='center', va='center', fontsize=6, color=RED)
    ax.set_xticks(range(14)); ax.set_yticks(range(14))
    ax.set_xticklabels([SHORT[c] for c in ORDER], rotation=90, fontsize=6.5)
    ax.set_yticklabels([SHORT[c] for c in ORDER] if ax is axes[0] else [], fontsize=6.5)
    ax.set_title(title, fontsize=8, pad=4); ax.tick_params(length=1.5, width=0.4); ax.set_xlabel('predicted class', fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
axes[0].set_ylabel('true class', fontsize=8)
fig.tight_layout(pad=0.5, w_pad=0.8); fig.savefig(f'{OUT}/confusion.pdf', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------------------------------------------------------------- far unknowns per class (figure)
def key(a):
    return (a['sessions'], a['test_session'], a['channel'])


far_cl = {key(r['args']): r for r in load('q_openset_classical/far/*.json') if r['args']['channel'] == 'P2'}
far_ln = {}
for r in load('q_farunk2/*.json'):                          # the four later sessions, as in Table 5
    a = r['args']
    if a['channel'] == 'P2' and a['model'] == 'cnngru' and a['win'] == 2 and a.get('unknown') == 'none' and not a.get('subclass') and not a.get('oe_sessions'):
        k = key(a)
        if k not in far_ln or a.get('ensemble', 1) > far_ln[k]['args'].get('ensemble', 1):
            far_ln[k] = r
KINDS = [('train_resnet18', 'Train\nstep'), ('video3d', 'Video\nCNN'), ('gcn', 'GCN'), ('fft', 'FFT'), ('sort', 'Sort')]
ROWS = [('rf_msp', 'Forest\nmax. prob.', far_cl), ('feat_knn', 'Features\n$k$NN dist.', far_cl),
        ('ens_knn', 'CNN–GRU\n$k$NN dist.', far_ln), ('ens_energy', 'CNN–GRU\nenergy', far_ln)]
M = np.zeros((len(ROWS), len(KINDS)))
for i, (s, _, src) in enumerate(ROWS):
    acc = defaultdict(list)
    for k, r in src.items():
        if k in far_ln and s in r['scores']:                      # matched cells only
            for u, v in r['scores'][s]['per_class_reject'].items():
                acc[u].append(v)
    M[i] = [100 * np.mean(acc[u]) for u, _ in KINDS]
print('== far unknowns, probe, % windows rejected per kind (matched cells:', len(far_ln), ')')
for (s, lab, _), row in zip(ROWS, M):
    print('  ' + lab.replace(chr(10), ' ').ljust(30) + ' '.join(f'{v:5.0f}' for v in row))

# ---------------------------------------------------------------- raw traces of four victims (figure)
D = json.load(open(f'{OUT}/fig_data/traces.json'))
NAMES = {'bert_base__16': 'BERT-base', 'distilbert__16': 'DistilBERT', 'resnet50__16': 'ResNet-50', 'resnet101__16': 'ResNet-101',
         'idle__0': 'idle', 'sgemm__4096': 'SGEMM'}
fig, axes = plt.subplots(2, 4, figsize=(5.5, 2.5), gridspec_kw={'height_ratios': [1, 1.25]})
print('== traces (one run each, batch 16)')
for j, (cfg, v) in enumerate(D['victims'].items()):
    ax = axes[0, j]; t = np.array(v['t'])
    ax.plot(t, v['power'], color=BLUE, lw=1.0); ax.set_ylim(108, 126); ax.set_xlim(0, 8); ax.set_xticks([0, 4, 8])
    ax.set_title(f"({'abcd'[j]}) {NAMES[cfg]}", fontsize=8.5, pad=3)
    ax.text(0.04, 0.10, f"{np.mean(v['power']):.0f} W, mem. {np.mean(v['util_mem']):.0f} %", transform=ax.transAxes, fontsize=6.8, color=BLUE)
    ax.tick_params(labelsize=7, length=2, width=0.4)
    if j:
        ax.set_yticklabels([])
    ax = axes[1, j]; pair = 'bert' in cfg
    ax.plot(v['probe_t_ms'], v['probe_ns'], color=GOLD, lw=0.55)
    ax.set_ylim((265, 345) if pair else (200, 1400)); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100])
    ax.tick_params(labelsize=7, length=2, width=0.4)
    if j in (1, 3):
        ax.set_yticklabels([])
    print(f"  {NAMES[cfg]:11s} power {np.mean(v['power']):.1f} W  util_mem {np.mean(v['util_mem']):.1f} %  probe median {np.median(v['probe_ns']):.0f} ns  rate {v['probe_rate_hz']:.0f}/s")
axes[0, 0].set_ylabel('power (W)', fontsize=7.5); axes[1, 0].set_ylabel('probe latency\n(ns per step)', fontsize=7.5)
axes[0, 1].set_xlabel('time (s): telemetry, 8 s', fontsize=7.5, x=1.1, labelpad=1); axes[1, 1].set_xlabel('time (ms): probe, 100 ms', fontsize=7.5, x=1.1, labelpad=1)
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6); fig.savefig(f'{OUT}/traces.pdf'); plt.close(fig)

# ---------------------------------------------------------------- probe latency distribution (figure)
fig, ax = plt.subplots(figsize=(2.75, 1.75))
edges = np.array(D['hist_edges']); mid = np.sqrt(edges[:-1] * edges[1:])
for cfg, col in zip(D['hist'], ['k', BLUE, GOLD, RED]):
    h = D['hist'][cfg]
    ax.fill_between(mid, h['frac'], step='mid', color=col, alpha=0.25, lw=0); ax.step(mid, h['frac'], where='mid', color=col, lw=0.8)
    print(f"  probe under {NAMES[cfg]:10s} median {h['median']:.0f} ns, {h['rate_hz']:.0f} records/s")
for txt, x, y, col in [('idle\n129 ns', 137, 0.5, 'k'), ('BERT-base', 300, 0.33, BLUE), ('ResNet-50', 560, 0.10, GOLD), ('SGEMM', 880, 0.5, RED)]:
    ax.text(x, y, txt, color=col, fontsize=6.3, ha='left' if txt.startswith('idle') else 'center')
ax.set_xscale('log'); ax.set_xticks([100, 200, 400, 800, 1600]); ax.set_xticklabels(['100', '200', '400', '800', '1600']); ax.minorticks_off()
ax.set_yscale('symlog', linthresh=0.05); ax.set_yticks([0, 0.05, 0.2, 1.0]); ax.set_yticklabels(['0', '0.05', '0.2', '1']); ax.set_ylim(0, 1.2)
ax.set_xlabel('probe latency (ns per step)', fontsize=7); ax.set_ylabel('fraction of records', fontsize=7); ax.tick_params(labelsize=6.5)
fig.tight_layout(pad=0.3); fig.savefig(f'{OUT}/probe_hist.pdf'); plt.close(fig)

# ---------------------------------------------------------------- hard pairs against window length (figure)
fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.2), sharey=True)
for ax, (pair, title) in zip(axes, [('bert_base_distilbert', 'BERT-base vs. DistilBERT'), ('resnet50_resnet101', 'ResNet-50 vs. ResNet-101')]):
    for d, ch, m, col, ls, mk in [('p1_clean/pairs', 'P1-nomem', 'rf', BLUE, '--', 's'), ('p1_clean/pairs', 'P1-nomem', 'cnngru', BLUE, '-', 'o'),
                                  ('pairs_loso', 'P2', 'rf', GOLD, '--', 's'), ('pairs_loso', 'P2', 'cnngru', GOLD, '-', 'o')]:
        W, A = [], []
        for w in ('0.1', '0.2', '0.5', '1', '2'):
            rs = load(f'{d}/{pair}/loso-*_{ch}_{m}_*_w{w}_s0.json')
            if rs:
                W.append(float(w)); A.append(np.mean([r['balacc'] for r in rs]))
        ax.plot(W, A, ls, color=col, marker=mk, ms=2.5, lw=1.0)
    ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2']); ax.minorticks_off()
    ax.set_title(title, fontsize=6.8, pad=3); ax.set_ylim(0.86, 1.006); ax.grid(axis='y', lw=0.3, alpha=0.5); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel('balanced accuracy'); fig.supxlabel('window length (s)', fontsize=8, y=0.0)
axes[0].text(0.11, 0.966, 'probe', color=GOLD, fontsize=6.8); axes[0].text(0.11, 0.905, 'telemetry', color=BLUE, fontsize=6.8)
axes[1].text(0.11, 0.867, 'solid: CNN–GRU\ndashed: forest', fontsize=6.2, color=GREY)
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(f'{OUT}/pairs.pdf'); plt.close(fig)

# ---------------------------------------------------------------- embeddings with far unknowns + per-kind rejection (figure)
E = json.load(open(f'{OUT}/fig_data/tsne.json'))
KIND_MK = {'train_resnet18': ('v', 'train step'), 'video3d': ('D', 'video CNN'), 'gcn': ('s', 'GCN'), 'fft': ('X', 'FFT'), 'sort': ('P', 'sort')}
TXT = {'resnet18': 'R18', 'resnet50': 'R50', 'resnet101': 'R101', 'resnext50': 'ResNeXt', 'vgg16': 'VGG', 'mobilenet_v3': 'MobileNet', 'vit_b16': 'ViT',
       'bert_base': 'BERT', 'distilbert': 'DistilBERT', 'gpt2': 'GPT2', 'qwen05b': 'Qwen', 'sgemm': 'SGEMM', 'inthash': 'hash', 'idle': 'idle'}
fig = plt.figure(figsize=(5.5, 2.3))
axes = [fig.add_axes(r) for r in ([0.005, 0.17, 0.31, 0.74], [0.325, 0.17, 0.31, 0.74], [0.765, 0.17, 0.23, 0.62])]
cmap = plt.get_cmap('tab20')
for ax, (name, title) in zip(axes[:2], [('telemetry', '(a) Telemetry embedding'), ('probe', '(b) Probe embedding')]):
    e = E[name]; xy = np.array(e['xy_known']); y = np.array(e['y_known']); xu = np.array(e['xy_unknown']); yu = np.array(e['y_unknown'])
    span = xy.max(0) - xy.min(0)
    for k, c in enumerate(e['classes']):
        m = y == k
        ax.scatter(xy[m, 0], xy[m, 1], s=9, color=cmap(k), lw=0, alpha=0.8, rasterized=True)
        cx, cy = np.median(xy[m], 0)
        left = c in {'telemetry': {'idle', 'inthash'}, 'probe': {'idle', 'bert_base', 'distilbert'}}[name]
        dy = {'probe': {'idle': 0.045, 'inthash': -0.085, 'bert_base': 0.045, 'distilbert': -0.02}}.get(name, {}).get(c, 0)
        ax.text(cx + (-0.035 if left else 0.035) * span[0], cy + dy * span[1], TXT[c], fontsize=6, ha='right' if left else 'left', va='center', color=cmap(k) if k % 2 == 0 else 'k')
    for k, c in enumerate(e['unknown_kinds']):
        m = yu == k
        ax.scatter(xu[m, 0], xu[m, 1], s=11, marker=KIND_MK[c][0], facecolor='none', edgecolor='k', lw=0.5, label=KIND_MK[c][1], rasterized=True)
    ax.margins(x=0.25 if name == 'telemetry' else 0.27, y=0.09); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7.5, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6, ncol=5, loc='lower left', bbox_to_anchor=(0.14, -0.01), handletextpad=0.1, columnspacing=1.0)
fig.text(0.005, 0.035, 'far unknowns:', fontsize=6, va='center')
ax = axes[2]
ax.imshow(M, cmap='Blues', vmin=0, vmax=100, aspect='auto')     # sequential, colour-blind safe
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=6.2, color='white' if M[i, j] > 60 else 'black')
ax.set_xticks(range(len(KINDS))); ax.set_xticklabels(['train\nstep', 'video\nCNN', 'GCN', 'FFT', 'sort'], fontsize=5.4)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([l for _, l, _ in ROWS], fontsize=5.6)
ax.tick_params(length=0, pad=1.5); ax.xaxis.tick_top()
fig.text(0.995, 0.035, '(c) Probe: % of windows rejected', fontsize=7.5, ha='right', va='center')
for sp in ax.spines.values():
    sp.set_visible(False)
fig.savefig(f'{OUT}/unknowns.pdf', dpi=400); plt.close(fig)

# ---------------------------------------------------------------- co-tenants (figure)
def mean_acc(pat):
    rs = load(pat)
    return float(np.mean([r['balacc'] for r in rs])), len(rs)


TEN = {'loader': {'P1-nomem': ['m1', 'm2'], 'P2': ['m3'], 'fusion-nomem': ['m3']}, 'compute': {'P1-nomem': ['m4'], 'P2': ['m5'], 'fusion-nomem': ['m5']},
       'render': {'P1-nomem': ['m6'], 'P2': ['m7'], 'fusion-nomem': ['m7']}}
CLEAN = {'P1-nomem': ('pcie/loso-t[5-8]_P1-nomem_{m}_global_w2_s0.json', 'global'), 'P2': ('q_p2pcie/closed/loso-s*_P2_{m}_*_w2_s0.json', None),
         'fusion-nomem': ('q_p2pcie/closed/loso-s*_fusion-nomem_{m}_*_w2_s0.json', None)}
# one run per class of adaptation, mean of seeds 0-2: printed by experiments/aggregate_fewshot_classical.py (forest rf_pool_w, learned full fine-tune)
ADAPT = {('compute', 'P1-nomem'): (0.546, 0.614), ('render', 'P1-nomem'): (0.551, 0.727), ('compute', 'P2'): (0.5952, 0.568),
         ('render', 'P2'): (0.517, 0.268), ('compute', 'fusion-nomem'): (0.599, 0.651), ('render', 'fusion-nomem'): (0.588, 0.516)}
# s.d. of the same cells over seeds 0-2, also printed by aggregate_fewshot_classical.py (error bars of the +1-run bars)
ADAPT_SD = {('compute', 'P1-nomem'): (0.017, 0.021), ('render', 'P1-nomem'): (0.006, 0.011), ('compute', 'P2'): (0.001, 0.032),
            ('render', 'P2'): (0.017, 0.015), ('compute', 'fusion-nomem'): (0.025, 0.023), ('render', 'fusion-nomem'): (0.010, 0.033)}
print('== co-tenants (forest / CNN-GRU): clean, clean-trained under the co-tenant, +1 run per class, within-session forest')
fig, axes = plt.subplots(2, 3, figsize=(5.5, 2.35), sharey=True, sharex=True)
for i, ten in enumerate(('compute', 'render')):
    for j, (ch, lab) in enumerate([('P1-nomem', 'Telemetry'), ('P2', 'Probe'), ('fusion-nomem', 'Fusion')]):
        ax = axes[i, j]; vals = []
        for m in ('rf', 'cnngru'):
            clean, nc = mean_acc(os.path.join(CLEAN[ch][0].format(m=m)))
            co = np.mean([mean_acc(f'q_multitenant/loso-{s}_{ch}_{m}_*_w2_s0.json')[0] for s in TEN[ten][ch]])
            vals.append([clean, co, ADAPT[(ten, ch)][0 if m == 'rf' else 1]])
        within, nw = mean_acc(f'q_multitenant_within/within-{TEN[ten][ch][0]}-f*_{ch}_rf_global_w2_s0.json')
        print(f'  {ten:8s} {lab:9s} clean {vals[0][0]:.3f}/{vals[1][0]:.3f}  co-tenant {vals[0][1]:.3f}/{vals[1][1]:.3f}  +1 run {vals[0][2]:.3f}/{vals[1][2]:.3f}  within {within:.3f} (n={nw})')
        x = np.arange(3)
        ax.bar(x - 0.19, vals[0], 0.36, color='#9a9a9a', label='forest'); ax.bar(x + 0.19, vals[1], 0.36, color=BLUE, label='CNN–GRU')
        ax.errorbar([2 - 0.19, 2 + 0.19], [vals[0][2], vals[1][2]], yerr=ADAPT_SD[(ten, ch)], fmt='none', ecolor='k', elinewidth=0.6, capsize=1.5, zorder=6)
        for k in range(3):
            for dx, v in ((-0.19, vals[0][k]), (0.19, vals[1][k])):
                kw = dict(zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=0.2)) if k == 2 else {}
                ax.text(k + dx, v + (0.06 if k == 2 else 0.02), f'{v:.2f}'[1:] if v < 0.995 else '1.0', ha='center', fontsize=6, **kw)
        ax.axhline(within, color=RED, lw=0.7, ls='--'); ax.axhline(1 / 14, color='k', lw=0.4, ls=':')
        if i == 0 and j == 1:
            ax.legend(frameon=False, fontsize=6.5, loc='center', bbox_to_anchor=(0.50, 0.42), handlelength=0.8, handletextpad=0.4, borderpad=0)
        ax.set_xticks(x); ax.set_xticklabels(['no\nco-tenant', 'with\nco-tenant', '+1 run\nper class'], fontsize=6.5)
        ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=7, length=2)
        if i == 0:
            ax.set_title(lab, fontsize=7.5, pad=3)
        if j == 0:
            ax.set_ylabel(f'{ten} co-tenant\nbal. accuracy', fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.5); fig.savefig(f'{OUT}/cotenant.pdf'); plt.close(fig)

# ---------------------------------------------------------------- prior pipeline vs ours: table rows and headline figure
def acc(pat, key='balacc'):
    rs = load(pat)
    assert rs, pat
    return float(np.mean([r[key] for r in rs]))


def prior_open(kind, sessions):
    """Best classical score of the 1 Hz prior pipeline (AUROC for near, % rejected for far), averaged over its cells."""
    best = None
    for s in ('rf_msp', 'feat_knn', 'iforest'):
        v = [r['scores'][s] for r in load(f'q_prior/{kind}/*.json') if r['args']['sessions'].startswith(sessions)]
        m = np.mean([x['auroc'] for x in v]) if kind == 'near' else 100 * np.mean([x['unknown_reject_rate'] for x in v])
        best = m if best is None or m > best else best
    return best


def prior_adapt(M):
    v = [row['rf_pool_w']['balacc'] for r in load(f'q_prior/adapt/*-{M}_*.json') for row in r['results'] if row['k'] == 1]
    return float(np.mean(v))


# Open-set and co-tenant cells of rows 2-6 as printed by experiments/aggregate_openset_classical.py (near: t1-t4 and
# s1-s4; far: t5-t8 + f2t and s7-s10 + f2, best score of each family) and aggregate_fewshot_classical.py (mean of seeds 0-2).
ROWS6 = [
    ('Prior$^\\dagger$', 'telemetry, 1\\,Hz', 'forest',
     acc('q_prior/closed/*_w2_s0.json'), None, acc('q_prior/pairs/bert_base_distilbert/*_w2_s0.json'),
     acc('q_prior/pairs/resnet50_resnet101/*_w2_s0.json'), prior_open('near', 't1'), prior_open('far', 't5'),
     prior_adapt('m4'), prior_adapt('m6')),
    ('', 'telemetry, 50\\,Hz', 'forest', acc('final_phase1_t4/loso-*_P1-nomem_rf_*_w2_s0.json'), acc('q_prior/closed50/*_rf_*_w0.1_s0.json'),
     acc('p1_clean/pairs/bert_base_distilbert/loso-*_P1-nomem_rf_*_w2_s0.json'), acc('p1_clean/pairs/resnet50_resnet101/loso-*_P1-nomem_rf_*_w2_s0.json'),
     0.804, 96, 0.546, 0.551),
    ('Ours, passive', 'telemetry, 50\\,Hz', 'CNN--GRU', acc('final_phase1_t4/loso-*_P1-nomem_cnngru_*_w2_s0.json'),
     acc('q_prior/closed50/*_cnngru_*_w0.1_s0.json'), acc('p1_clean/pairs/bert_base_distilbert/loso-*_P1-nomem_cnngru_*_w2_s0.json'),
     acc('p1_clean/pairs/resnet50_resnet101/loso-*_P1-nomem_cnngru_*_w2_s0.json'), 0.888, 100, 0.614, 0.727),
    ('', 'probe', 'forest', acc('final_loso6/loso-*_P2_rf_*_w2_s0.json'), acc('final_loso6/loso-*_P2_rf_*_w0.1_s0.json'),
     acc('pairs_loso/bert_base_distilbert/loso-*_P2_rf_*_w2_s0.json'), acc('pairs_loso/resnet50_resnet101/loso-*_P2_rf_*_w2_s0.json'),
     0.951, 91, 0.5952, 0.517),
    ('', 'probe', 'CNN--GRU', acc('final_loso6/loso-*_P2_cnngru_*_w2_s0.json'), acc('final_loso6/loso-*_P2_cnngru_*_w0.1_s0.json'),
     acc('pairs_loso/bert_base_distilbert/loso-*_P2_cnngru_*_w2_s0.json'), acc('pairs_loso/resnet50_resnet101/loso-*_P2_cnngru_*_w2_s0.json'),
     0.947, 96, 0.568, 0.268),
    ('Ours, active', 'telemetry + probe', 'CNN--GRU', acc('final_loso6/loso-*_fusion-nomem_cnngru_*_w2_s0.json'),
     acc('final_loso6/loso-*_fusion-nomem_cnngru_*_w0.1_s0.json'), acc('pairs_loso/bert_base_distilbert/loso-*_fusion-nomem_cnngru_*_w2_s0.json'),
     acc('pairs_loso/resnet50_resnet101/loso-*_fusion-nomem_cnngru_*_w2_s0.json'), 0.951, 100, 0.651, 0.516),
]
print('== prior pipeline vs ours (14 cl. 2 s | 14 cl. 0.1 s | BERT pair | ResNet pair | near AUROC | far % | +1 run compute / render)')
for r in ROWS6:
    print(f'  {(r[0] or "").replace(chr(92), ""):18s} {r[1].replace(chr(92), ""):20s} {r[2]:9s} ' + ' '.join('  -  ' if v is None else (f'{v:5.0f}' if v > 1.5 else f'{v:.3f}') for v in r[3:]))
best = [max(r[3 + i] for r in ROWS6 if r[3 + i] is not None) for i in range(8)]
with open(f'{OUT}/comparison_table.tex', 'w') as f:
    f.write('% generated by paper/figures/make_figures.py\n')
    f.write('\\begin{tabular}{lllcccccccc}\n\\toprule\n'
            ' & & & \\multicolumn{2}{c}{14 classes} & \\multicolumn{2}{c}{Hardest pairs} & \\multicolumn{2}{c}{Unknowns} & \\multicolumn{2}{c}{Co-tenant, +1 run} \\\\\n'
            '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n'
            ' & Signal & Model & 2\\,s & 0.1\\,s & BERT/DistilBERT & R50/R101 & near AUROC & far \\% & compute & render \\\\\n\\midrule\n')
    for k, r in enumerate(ROWS6):
        cells = []
        for i, v in enumerate(r[3:]):
            if v is None:
                cells.append('--')
                continue
            t = f'{v:.0f}' if v > 1.5 else f'{v:.2f}' if i >= 6 else f'{v:.3f}'
            cells.append(f'\\textbf{{{t}}}' if abs(v - best[i]) < 5e-4 * (100 if v > 1.5 else 1) else t)
        name = f'({k + 1}) ' + (f'\\textbf{{{r[0]}}}' if r[0].startswith('Ours') else r[0])
        f.write(f'{name} & {r[1]} & {r[2]} & ' + ' & '.join(cells) + ' \\\\\n')
        if k in (0, 2):
            f.write('\\midrule\n')
    f.write('\\bottomrule\n\\end{tabular}\n')

# Headline figure: the prior pipeline against our active attacker, as errors on log axes, so that gains close to
# 1.0 (0.975 -> 0.999) stay visible. The passive attacker and the per-component ablation are in Table 2.
from matplotlib.lines import Line2D


def err_pct(pat):
    v = [100 * (1 - r['balacc']) for r in load(pat)]
    assert v, pat
    return float(np.mean(v)), float(np.std(v))


P, A = ROWS6[0], ROWS6[5]                                   # prior pipeline, ours (active)
PRIOR_W, OURS_W = [1, 2, 4, 8], [0.1, 2]
pt = [err_pct(f'q_prior/closed/*_w{w}_s0.json') for w in PRIOR_W]
at = [err_pct(f'final_loso6/loso-*_fusion-nomem_cnngru_*_w{w}_s0.json') for w in OURS_W]
assert abs(pt[1][0] - 100 * (1 - P[3])) < 1e-9 and abs(at[1][0] - 100 * (1 - A[3])) < 1e-9   # same cells as Table 2


def near_accepted(rs, scores):
    """% of near-unknown windows accepted at the 5 % false-alarm threshold, for the score with the best AUROC (as in Table 2)."""
    best = max(scores, key=lambda s: np.mean([r['scores'][s]['auroc'] for r in rs]))
    return 100 * (1 - np.mean([r['scores'][best]['unknown_reject_rate'] for r in rs])), best


def plain_nn(a):
    return (a['model'] == 'cnngru' and a['win'] == 2 and a.get('objective', 'ce') == 'ce' and a.get('supcon', 0) == 0
            and not a.get('subclass') and not a.get('oe_sessions'))


near_p = near_accepted(load('q_prior/near/*.json'), ['rf_msp', 'feat_knn', 'iforest'])
near_a = near_accepted([r for r in load('q_openset_struct/*.json') if plain_nn(r['args']) and r['args']['channel'] == 'fusion-nomem'
                        and r['args']['sessions'].startswith('s1,s2,s3,s4') and r['args'].get('unknown') != 'none'],
                       ['nn_knn', 'ens_knn', 'ens_energy', 'ens_msp'])
HARD = [('BERT vs. DistilBERT †', 100 * (1 - P[5]), 100 * (1 - A[5])),
        ('ResNet-50 vs. -101', 100 * (1 - P[6]), 100 * (1 - A[6])),
        ('near unknowns accepted', near_p[0], near_a[0]),
        ('far unknowns accepted', 100 - P[8], 100 - A[8]),
        ('compute co-tenant, +1 run', 100 * (1 - P[9]), 100 * (1 - A[9])),
        ('render co-tenant, +1 run', 100 * (1 - P[10]), 100 * (1 - A[10]))]
print('== headline figure (error %: prior -> ours, reduction)')
for w, (m, sd) in zip(PRIOR_W, pt):
    print(f'  prior, {w} s window: {m:.2f} ± {sd:.2f}')
for w, (m, sd) in zip(OURS_W, at):
    print(f'  ours,  {w} s window: {m:.3f} ± {sd:.3f}')
print(f'  14 classes at 2 s: {pt[1][0] / at[1][0]:.1f}x fewer errors')
for lab, p, a in HARD:
    print(f'  {lab:30s} {p:6.2f} -> {a:6.2f}  ' + (f'{p / a:.1f}x' if a > 0 else 'none left'))
print(f'  near unknowns: prior score {near_p[1]}, ours {near_a[1]}')

INK, LINE = '#333333', '#c8c8c8'
fig = plt.figure(figsize=(5.5, 1.85))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], left=0.075, right=0.905, bottom=0.195, top=0.775, wspace=0.86)
axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

# (a) closed set: error against the observed window
axa.axvspan(0.06, 1, color='#efefef', lw=0, zorder=0)
axa.text(0.245, 7.0, 'prior: no\nsample\nbefore 1 s', ha='center', va='top', fontsize=6.2, color=INK)
axa.errorbar(PRIOR_W, [m for m, _ in pt], yerr=[sd for _, sd in pt], color=GREY, marker='s', ms=3.6, lw=1.0, elinewidth=0.6, capsize=0, zorder=3)
axa.errorbar(OURS_W, [m for m, _ in at], yerr=[sd for _, sd in at], color=GOLD, marker='D', ms=3.6, lw=1.0, elinewidth=0.6, capsize=0, zorder=3)
axa.annotate('', xy=(2, at[1][0] * 1.45), xytext=(2, (pt[1][0] - pt[1][1]) / 1.08), arrowprops=dict(arrowstyle='->', lw=0.7, color=INK))
axa.text(1.8, (at[1][0] * pt[1][0]) ** 0.5, f'$\\approx${pt[1][0] / at[1][0]:.0f}$\\times$\nfewer\nerrors', fontsize=6.4, color=INK, va='center', ha='right')
axa.set_xscale('log'); axa.set_yscale('log')
axa.set_xlim(0.06, 14); axa.set_ylim(0.03, 12)
axa.set_xticks([0.1, 1, 10]); axa.set_xticklabels(['0.1', '1', '10'])
axa.set_yticks([0.1, 1, 10]); axa.set_yticklabels(['0.1', '1', '10'])
axa.minorticks_off(); axa.tick_params(labelsize=6.5, length=2)
axa.set_xlabel('observed window (s)', fontsize=6.8); axa.set_ylabel('error (%)', fontsize=6.8)
axa.set_title('(a) 14 workloads, by time watched', fontsize=7.2, pad=4, loc='left')

# (b) harder tasks: one row per task, prior -> ours
ys = [7.0, 6.0, 4.5, 3.5, 2.0, 1.0]
for y in ys:
    axb.axhline(y, color='#eeeeee', lw=0.4, zorder=0)
for (lab, p, a), y in zip(HARD, ys):
    if a > 0:
        axb.plot([p, a], [y, y], color=LINE, lw=1.6, zorder=1, solid_capstyle='round')
        axb.scatter([a], [y], color=GOLD, marker='D', s=15, lw=0, zorder=3)
        txt = f'{p / a:.1f}$\\times$'
    else:
        axb.annotate('', xy=(1.06, y), xytext=(p, y), arrowprops=dict(arrowstyle='->', lw=0.9, color=GOLD), zorder=2)
        axb.text(1.12, y + 0.3, '0 %', fontsize=6.2, color=INK, va='bottom')
        txt = 'to 0'
    axb.scatter([p], [y], color=GREY, marker='s', s=13, lw=0, zorder=3)
    axb.text(p * 1.13, y, f'{p:.1f}', fontsize=5.8, color=GREY, ha='left', va='center')                # the values themselves
    if a > 0:
        axb.text(a / 1.13, y, f'{a:.1f}', fontsize=5.8, color=GOLD, ha='right', va='center')
    axb.text(140, y, txt, fontsize=6.4, color=INK, va='center', ha='left', clip_on=False)
axb.text(140, 7.75, 'fewer\nerrors', fontsize=6.2, color=INK, va='bottom', ha='left', clip_on=False)
axb.set_xscale('log'); axb.set_xlim(1, 100)
axb.set_xticks([1, 10, 100]); axb.set_xticklabels(['1', '10', '100']); axb.minorticks_off()
axb.set_yticks(ys); axb.set_yticklabels([h[0] for h in HARD], fontsize=6.4)
axb.set_ylim(0.4, 7.6); axb.tick_params(axis='x', labelsize=6.5, length=2); axb.tick_params(axis='y', length=0)
axb.set_xlabel('error (%)', fontsize=6.8)
axb.set_title('(b) harder tasks, 2 s windows', fontsize=7.2, pad=4, loc='right')
fig.legend(handles=[Line2D([], [], color=GREY, marker='s', ms=3.6, ls='', label='prior pipeline (1 Hz telemetry, forest)'),
                    Line2D([], [], color=GOLD, marker='D', ms=3.6, ls='', label='ours, active (L2 probe + 50 Hz telemetry, CNN–GRU)')],
           loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.4, handletextpad=0.2, columnspacing=1.2)
fig.savefig(f'{OUT}/headline.pdf')
if os.path.isdir('website/img'):                           # a PNG copy for the project page, where that folder exists
    fig.savefig('website/img/headline.png', dpi=300)
plt.close(fig)
# Table 2 with spread (appendix table tab:spread): mean +- s.d. of every cell. The s.d. is over held-out sessions (near
# unknowns: over the session means of the three rotations); co-tenant cells: over seeds 0-2 on the one session per type.
def m_sd(vals, sess=None):
    if sess is None:
        return float(np.mean(vals)), float(np.std(vals))
    by = defaultdict(list)
    for v, s in zip(vals, sess):
        by[s].append(v)
    return float(np.mean(vals)), float(np.std([np.mean(by[s]) for s in by]))


def acc_sd(pat):
    rs = load(pat)
    assert rs, pat
    return m_sd([r['balacc'] for r in rs])


def prior_open_sd(kind, sessions, score='rf_msp'):
    rs = [r for r in load(f'q_prior/{kind}/*.json') if r['args']['sessions'].startswith(sessions)]
    v = [r['scores'][score]['auroc'] if kind == 'near' else 100 * r['scores'][score]['unknown_reject_rate'] for r in rs]
    return m_sd(v, [r['args']['test_session'] for r in rs])


def prior_adapt_sd(M):
    return m_sd([row['rf_pool_w']['balacc'] for r in load(f'q_prior/adapt/*-{M}_*.json') for row in r['results'] if row['k'] == 1])


def okey(a):
    return (a['sessions'], a['test_session'], 'far' if a.get('unknown') == 'none' else a['unknown_split'], a['channel'])


LEARNED_OPEN = {'far': ['farunk', 'q_farunk2'], 'near': ['p1_clean/openset', 'q_openset_struct', 'q_p2pcie/openset']}


def open_sd(kind, sessions, ch, score):
    # the matched cells of experiments/aggregate_openset_classical.py (5-model ensemble preferred)
    ln = {}
    for d in LEARNED_OPEN[kind]:
        for r in load(f'{d}/*.json'):
            if plain_nn(r['args']):
                k = okey(r['args'])
                if k not in ln or r['args'].get('ensemble', 1) > ln[k]['args'].get('ensemble', 1):
                    ln[k] = r
    v, sess = [], []
    for c in load(f'q_openset_classical/{kind}/*.json'):
        k = okey(c['args'])
        if k[0] == sessions and k[3] == ch and k in ln:
            s = (c if score in ('rf_msp', 'feat_knn', 'iforest') else ln[k])['scores'][score]
            v.append(s['auroc'] if kind == 'near' else 100 * s['unknown_reject_rate']); sess.append(k[1])
    assert v, (kind, sessions, ch, score)
    return m_sd(v, sess)


def adapt_sd(M, ch):
    # one labelled run per class under co-tenant session M, seeds 0-2: forest rf_pool_w and the fully fine-tuned CNN-GRU
    f = [next(x for x in c['results'] if x['k'] == 1)['rf_pool_w']['balacc'] for c in load('q_fewshot_classical/cotenant_clean/*.json')
         if c['args']['test_session'] == M and c['args']['channel'] == ch]
    n = [next(x for x in r['results'] if x['k'] == 1)['full']['balacc'] for r in load('q_cotenant/adapt_clean/*.json')
         if r['args']['test_session'] == M and r['args']['channel'] == ch and r['args'].get('model') == 'cnngru']
    for r in load('q_fewshot_seeds/clean/*.json'):
        if r['args']['test_session'] == M and r['args']['channel'] == ch:
            x = next(x for x in r['results'] if x['k'] == 1); f.append(x['rf_pool_w']['balacc']); n.append(x['full']['balacc'])
    assert len(f) == len(n) == 3, (M, ch, len(f), len(n))
    return m_sd(f), m_sd(n)


# cells in the order of ROWS6[k][3:]; unknown columns use the score shown in Table 2 (the best of each family)
SD6 = [
    [acc_sd('q_prior/closed/*_w2_s0.json'), None, acc_sd('q_prior/pairs/bert_base_distilbert/*_w2_s0.json'),
     acc_sd('q_prior/pairs/resnet50_resnet101/*_w2_s0.json'), prior_open_sd('near', 't1'), prior_open_sd('far', 't5'),
     prior_adapt_sd('m4'), prior_adapt_sd('m6')],
    [acc_sd('final_phase1_t4/loso-*_P1-nomem_rf_*_w2_s0.json'), acc_sd('q_prior/closed50/*_rf_*_w0.1_s0.json'),
     acc_sd('p1_clean/pairs/bert_base_distilbert/loso-*_P1-nomem_rf_*_w2_s0.json'), acc_sd('p1_clean/pairs/resnet50_resnet101/loso-*_P1-nomem_rf_*_w2_s0.json'),
     open_sd('near', 't1,t2,t3,t4', 'P1-nomem', 'rf_msp'), open_sd('far', 't5,t6,t7,t8', 'P1-nomem', 'rf_msp'),
     adapt_sd('m4', 'P1-nomem')[0], adapt_sd('m6', 'P1-nomem')[0]],
    [acc_sd('final_phase1_t4/loso-*_P1-nomem_cnngru_*_w2_s0.json'), acc_sd('q_prior/closed50/*_cnngru_*_w0.1_s0.json'),
     acc_sd('p1_clean/pairs/bert_base_distilbert/loso-*_P1-nomem_cnngru_*_w2_s0.json'), acc_sd('p1_clean/pairs/resnet50_resnet101/loso-*_P1-nomem_cnngru_*_w2_s0.json'),
     open_sd('near', 't1,t2,t3,t4', 'P1-nomem', 'ens_knn'), open_sd('far', 't5,t6,t7,t8', 'P1-nomem', 'ens_knn'),
     adapt_sd('m4', 'P1-nomem')[1], adapt_sd('m6', 'P1-nomem')[1]],
    [acc_sd('final_loso6/loso-*_P2_rf_*_w2_s0.json'), acc_sd('final_loso6/loso-*_P2_rf_*_w0.1_s0.json'),
     acc_sd('pairs_loso/bert_base_distilbert/loso-*_P2_rf_*_w2_s0.json'), acc_sd('pairs_loso/resnet50_resnet101/loso-*_P2_rf_*_w2_s0.json'),
     open_sd('near', 's1,s2,s3,s4', 'P2', 'rf_msp'), open_sd('far', 's7,s8,s9,s10', 'P2', 'feat_knn'),
     adapt_sd('m5', 'P2')[0], adapt_sd('m7', 'P2')[0]],
    [acc_sd('final_loso6/loso-*_P2_cnngru_*_w2_s0.json'), acc_sd('final_loso6/loso-*_P2_cnngru_*_w0.1_s0.json'),
     acc_sd('pairs_loso/bert_base_distilbert/loso-*_P2_cnngru_*_w2_s0.json'), acc_sd('pairs_loso/resnet50_resnet101/loso-*_P2_cnngru_*_w2_s0.json'),
     open_sd('near', 's1,s2,s3,s4', 'P2', 'ens_knn'), open_sd('far', 's7,s8,s9,s10', 'P2', 'ens_energy'),
     adapt_sd('m5', 'P2')[1], adapt_sd('m7', 'P2')[1]],
    [acc_sd('final_loso6/loso-*_fusion-nomem_cnngru_*_w2_s0.json'), acc_sd('final_loso6/loso-*_fusion-nomem_cnngru_*_w0.1_s0.json'),
     acc_sd('pairs_loso/bert_base_distilbert/loso-*_fusion-nomem_cnngru_*_w2_s0.json'), acc_sd('pairs_loso/resnet50_resnet101/loso-*_fusion-nomem_cnngru_*_w2_s0.json'),
     open_sd('near', 's1,s2,s3,s4', 'fusion-nomem', 'ens_knn'), open_sd('far', 's7,s8,s9,s10', 'fusion-nomem', 'ens_knn'),
     adapt_sd('m5', 'fusion-nomem')[1], adapt_sd('m7', 'fusion-nomem')[1]],
]


def fmt(v, i):
    return f'{v:.0f}' if i == 5 else f'{v:.2f}' if i >= 6 else f'{v:.3f}'


PM = r'\,$\pm$\,'
METRICS = [r'14 classes, 2\,s', r'14 classes, 0.1\,s', r'BERT/DistilBERT, 2\,s', r'R50/R101, 2\,s', 'near unknowns, AUROC',
           r'far unknowns, \% rejected', 'compute co-tenant, +1 run', 'render co-tenant, +1 run']
HEAD = [r'\begin{tabular}{lcccccc}', r'\toprule', r' & (1) prior$^\dagger$ & (2) & (3) passive & (4) & (5) & (6) active \\',
        r' & tel., 1\,Hz & tel., 50\,Hz & tel., 50\,Hz & probe & probe & tel.\,+\,probe \\',
        r' & forest & forest & CNN--GRU & forest & CNN--GRU & CNN--GRU \\', r'\midrule']
print('== Table 2 with spread (mean +- s.d.; rows = Table 2 columns, columns = Table 2 rows)')
cells = [[None] * 6 for _ in METRICS]
for k, (r, sd) in enumerate(zip(ROWS6, SD6)):
    for i, (v, c) in enumerate(zip(r[3:], sd)):
        if v is not None:
            assert fmt(c[0], i) == fmt(v, i), (k, i, c[0], v)          # the same cells as Table 2
            cells[i][k] = fmt(c[0], i) + PM + fmt(c[1], i)
with open(f'{OUT}/comparison_table_sd.tex', 'w') as f:
    f.write('% generated by paper/figures/make_figures.py\n' + '\n'.join(HEAD) + '\n')
    for i, (lab, row) in enumerate(zip(METRICS, cells)):
        row = ['--' if c is None else c for c in row]
        f.write(lab + ' & ' + ' & '.join(row) + r' \\' + '\n')
        name = lab.replace(chr(92) + ',', ' ').replace(chr(92), '')
        print(f'  {name:28s} ' + ' | '.join(c.replace(PM, ' +- ') for c in row))
        if i in (1, 3, 5):
            f.write(r'\midrule' + '\n')
    f.write(r'\bottomrule' + '\n' + r'\end{tabular}' + '\n')
print('figures written to', OUT)
