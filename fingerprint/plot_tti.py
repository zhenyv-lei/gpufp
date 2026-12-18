#!/usr/bin/env python3
"""Time-to-identify curves: balanced accuracy vs elapsed observation time, one line per (channel, base window); mean ± sd
over held-out sessions. Also prints the table. usage: plot_tti.py <results_dir> [out.png]"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, 'tti.png')
rows = {}
for f in glob.glob(os.path.join(d, 'tti-*.json')):
    r = json.load(open(f)); a = r['args']
    rows.setdefault((a['channel'], a['win']), []).append(r)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = {('P2', 0.02): '#1baf7a', ('P2', 0.05): '#2a78d6', ('P2', 0.1): '#6250d6', ('fusion-nomem', 0.1): '#eb6834', ('P1-nomem', 0.1): '#52514e'}
LAB = {'P2': 'P2 probe', 'fusion-nomem': 'fusion', 'P1-nomem': 'P1 telemetry (no mem)'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(8, 4.6), facecolor='#fcfcfb'); ax.set_facecolor('#fcfcfb'); ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
print(f"{'channel':13s} {'win':>5} {'n':>2} {'single':>7}  " + '  '.join(f"{t:>5}" for t in (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)) + "   T@.95   T@.99")
for key in sorted(rows, key=lambda k: (k[0] != 'P2', k[1])):
    rs = rows[key]; Ts = [c['T_s'] for c in rs[0]['curve']]
    M = np.array([[c['balacc'] for c in r['curve']] for r in rs]); mu, sd = M.mean(0), M.std(0)
    single = np.mean([r['single_window_balacc'] for r in rs])
    t95 = [r['time_to_identify_s']['0.95'] for r in rs]; t99 = [r['time_to_identify_s']['0.99'] for r in rs]
    f = lambda L: 'never' if any(v is None for v in L) else f"{np.max(L):g}"
    pick = {t: mu[Ts.index(t)] for t in (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0) if t in Ts}
    print(f"{key[0]:13s} {key[1]:5g} {len(rs):2d} {single:7.3f}  " + '  '.join(f"{pick.get(t, float('nan')):5.3f}" for t in (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)) + f"   {f(t95):>5}   {f(t99):>5}")
    col = COL.get(key, '#e34948'); lab = f"{LAB.get(key[0], key[0])}, {key[1]*1000:g} ms windows"
    ax.errorbar(Ts, mu, yerr=sd, color=col, lw=2, marker='o', ms=6, mec='#fcfcfb', mew=1.2, capsize=2.5, label=lab)
ax.set_xscale('log'); ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '4', '8']); ax.minorticks_off()
ax.set_xlabel('elapsed observation time (s), evidence accumulated from the start of the run'); ax.set_ylabel('balanced accuracy, 14 classes\n(leave-one-session-out, mean ± sd over sessions)')
ax.set_ylim(0.8, 1.01); ax.axhline(0.95, color=INK2, lw=0.8, ls=(0, (3, 3))); ax.text(0.105, 0.952, '0.95', fontsize=8, color=INK2)
ax.legend(frameon=False, loc='lower right', fontsize=8.5)
fig.suptitle('Time to identify: CNN–GRU accuracy vs how long the attacker has observed', fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=160, facecolor=fig.get_facecolor()); print('figure', out)
