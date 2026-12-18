#!/usr/bin/env python3
"""Hard-pair LOSO resolution curves: rows = pairs, cols = channels; RF vs CNN-GRU; mean ± sd over held-out sessions.
usage: plot_pairs.py <pairs_results_root> [out.png]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, 'pairs_resolution.png')
PAIRS = [('resnet50_resnext50', 'ResNet-50 vs ResNeXt-50'), ('bert_base_distilbert', 'BERT-base vs DistilBERT'),
         ('resnet50_resnet101', 'ResNet-50 vs ResNet-101'), ('gpt2_qwen05b', 'GPT-2 vs Qwen2.5-0.5B')]
CH = [('P1-nomem', 'P1 telemetry, no memory'), ('P2', 'P2 contention probe'), ('fusion-nomem', 'fusion')]
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(len(PAIRS), len(CH), figsize=(12, 3.0 * len(PAIRS)), sharey=True, facecolor='#fcfcfb')
for i, (pdir, ptitle) in enumerate(PAIRS):
    rows = {}
    for f in glob.glob(os.path.join(root, pdir, '*.json')):
        r = json.load(open(f)); a = r['args']
        if a['split'] != 'loso':
            continue
        rows.setdefault((a['channel'], a.get('model', 'rf'), a['win']), []).append(r['balacc'])
    for j, (ch, ctitle) in enumerate(CH):
        ax = axes[i, j]; ax.set_facecolor('#fcfcfb'); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.axhline(0.5, color=INK2, lw=1, ls=(0, (3, 3)))
        for model, col, lab in (('rf', '#52514e', 'Random Forest'), ('cnngru', '#eb6834', 'CNN–GRU')):
            pts = sorted((w, np.mean(v), np.std(v)) for (c, m, w), v in rows.items() if c == ch and m == model)
            if not pts:
                continue
            w, mu, sd = map(np.array, zip(*pts)); hollow = model == 'rf'
            ax.errorbar(w, mu, yerr=sd, color=col, lw=2, marker='o', ms=8 if hollow else 7, mfc='#fcfcfb' if hollow else col,
                        mec=col if hollow else '#fcfcfb', mew=2 if hollow else 1.5, capsize=3, label=lab)
            ax.annotate(f'{mu[0]:.2f}', (w[0], mu[0]), xytext=(-6, 0), textcoords='offset points', ha='right', va='center', fontsize=8, color=col)
        ax.set_xscale('log'); ws = sorted({k[2] for k in rows}); ax.set_xticks(ws); ax.set_xticklabels([f'{x:g}' for x in ws]); ax.minorticks_off()
        ax.set_xlim(min(ws) * 0.5, max(ws) * 1.3)
        if i == 0:
            ax.set_title(ctitle, fontsize=10, loc='left')
        if j == 0:
            ax.set_ylabel(f'{ptitle}\nbalanced acc (LOSO)', fontsize=9)
        if i == len(PAIRS) - 1:
            ax.set_xlabel('observation window (s)')
axes[0, 0].set_ylim(0.4, 1.03); axes[0, -1].legend(frameon=False, loc='lower right', fontsize=8.5)
fig.suptitle('Hard pairs under leave-one-session-out: accuracy vs observation time (chance = 0.5)', fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, dpi=150, facecolor=fig.get_facecolor()); print('figure', out)
