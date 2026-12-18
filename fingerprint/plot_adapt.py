#!/usr/bin/env python3
"""Few-shot curves. Left: session adaptation (accuracy vs k support runs per class, per method). Right: new-class enrolment
(14-class accuracy vs k, per method). Mean ± sd over held-out sessions (and unknown splits). usage: plot_adapt.py <dir> [out.png]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'adapt.png')
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False})
def collect(mode, channel, win):
    agg = {}
    for f in glob.glob(os.path.join(d, f'adapt-{mode}*_{channel}_*_w{win:g}_s0.json')):
        r = json.load(open(f))
        for row in r['results']:
            for m, v in row.items():
                if m == 'k': continue
                agg.setdefault(m, {}).setdefault(row['k'], []).append(v['balacc'])
    return agg
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor='#fcfcfb')
panels = [(axes[0], 'session', 'P1-nomem', 2.0, 'Session adaptation (telemetry, 2 s; probe is at 0.997 with or without): k runs per class',
           [('none', '#52514e', 'no adaptation'), ('proto', '#eb6834', 'prototypes from k runs (no training)'), ('head', '#2a78d6', 'fine-tune head'), ('full', '#1baf7a', 'fine-tune all')]),
          (axes[1], 'enrol', 'P2', 2.0, 'New-class enrolment (P2, 2 s): 4 unseen classes added with k runs each',
           [('proto_train', '#eb6834', 'prototypes: known from training, new from k runs'), ('proto_support', '#2a78d6', 'prototypes: all 14 from k runs'), ('head_ext', '#1baf7a', 'extend + fine-tune head')])]
for ax, mode, ch, win, title, arms in panels:
    ax.set_facecolor('#fcfcfb'); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    agg = collect(mode, ch, win)
    print(f"## {mode} {ch} {win}s")
    for m, col, lab in arms:
        if m not in agg: continue
        ks = sorted(agg[m]); mu = [np.mean(agg[m][k]) for k in ks]; sd = [np.std(agg[m][k]) for k in ks]
        print(f"  {m:14s} " + '  '.join(f"k={k}: {a:.3f}±{s:.3f} (n={len(agg[m][k])})" for k, a, s in zip(ks, mu, sd)))
        if m == 'none':
            ax.axhline(mu[0], color=col, lw=1.5, ls=(0, (4, 3)), label=f'{lab} ({mu[0]:.3f})'); continue
        ax.errorbar(ks, mu, yerr=sd, color=col, lw=2, marker='o', ms=7, mec='#fcfcfb', mew=1.5, capsize=3, label=lab)
    ax.set_xlabel('k = support runs per class from the held-out session'); ax.set_xticks([0, 1, 2, 3, 5]); ax.set_ylim(0.5, 1.01)
    ax.set_title(title, fontsize=9.5, loc='left'); ax.legend(frameon=False, loc='lower right', fontsize=8)
axes[0].set_ylabel('balanced accuracy (LOSO, mean ± sd)')
fig.suptitle('Few-shot behaviour of the learned embedding', fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=160, facecolor=fig.get_facecolor()); print('figure', out)
