#!/usr/bin/env python3
"""Resolution curves from a LOSO results dir: balanced accuracy vs observation window, one panel per channel,
one line per (model, norm); mean ± sd over held-out sessions. usage: plot_loso.py <results_dir> [out.png]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'loso_resolution.png')
rows = {}
for f in glob.glob(os.path.join(d, '*.json')):
    r = json.load(open(f)); a = r['args']
    if a['split'] != 'loso' or a.get('rate', 50) < 50:
        continue
    model = a.get('model', 'rf'); norm = a.get('norm', 'global') if model != 'rf' else 'global'
    rows.setdefault((a['channel'], model, norm, a['win']), []).append(r['balacc'])
ARMS = [('rf', 'global', '#52514e', 'Random Forest (hand-crafted)'), ('cnngru', 'global', '#2a78d6', 'CNN–GRU, global norm'),
        ('cnngru', 'hybrid', '#eb6834', 'CNN–GRU, hybrid norm')]
CHANNELS = [('P1', 'P1  telemetry (all)'), ('P1-nomem', 'P1  telemetry, no memory'), ('P2', 'P2  contention probe'), ('fusion-nomem', 'fusion  P1-nomem ⊕ P2')]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True, facecolor='#fcfcfb')
n_sess = max(len(v) for v in rows.values())
for ax, (ch, title) in zip(axes, CHANNELS):
    ax.set_facecolor('#fcfcfb'); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for model, norm, col, lab in ARMS:
        pts = sorted((w, np.mean(v), np.std(v)) for (c, m, n, w), v in rows.items() if c == ch and m == model and n == norm)
        if not pts:
            continue
        w, mu, sd = map(np.array, zip(*pts))
        hollow = model == 'rf'
        ax.errorbar(w, mu, yerr=sd, color=col, lw=2, marker='o', ms=8 if hollow else 7, mfc='#fcfcfb' if hollow else col,
                    mec=col if hollow else '#fcfcfb', mew=2 if hollow else 1.5, capsize=3, label=lab)
        ax.annotate(f'{mu[0]:.2f}', (w[0], mu[0]), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=8)
    ax.set_xscale('log'); ws = sorted({k[3] for k in rows}); ax.set_xticks(ws); ax.set_xticklabels([f'{x:g}' for x in ws]); ax.minorticks_off()
    ax.set_xlim(min(ws) * 0.55, max(ws) * 1.3); ax.set_xlabel('observation window (s)'); ax.set_title(title, fontsize=10, loc='left')
axes[0].set_ylabel(f'balanced accuracy, 14 classes\nLOSO, mean ± sd over {n_sess} sessions')
axes[0].set_ylim(0.75, 1.01)
axes[-1].legend(frameon=False, loc='lower right', fontsize=8.5)
fig.suptitle('Cross-session (leave-one-session-out) identification accuracy vs observation time, 14 workload classes; chance = 0.07', fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=160, facecolor=fig.get_facecolor()); print('figure', out)
