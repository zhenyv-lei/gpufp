#!/usr/bin/env python3
"""Rendering victims (results/q_render): 17 classes (14 + 3 rendering) and the 3 rendering classes alone. Run from repo root.

Rendering vs deep learning is read off the 17-class confusion matrices: render windows predicted as any non-render
class, and non-render windows predicted as a render class."""
import glob, json
import numpy as np
R = 'results/q_render'
L = lambda p: json.load(open(p))
RENDER = ['render_game', 'render_raymarch', 'render_particles']
CONFIGS = (('telemetry', 'P1-nomem', ['rf', 'cnngru', 'resnet1d'], ['0.5', '2']),
           ('probe', 'P2', ['rf', 'cnngru'], ['0.1', '2']),
           ('fusion', 'fusion-nomem', ['rf', 'cnngru'], ['0.1', '2']))
def files(task, ch, m, w):
    return sorted(glob.glob(f'{R}/{task}/loso-*_{ch}_{m}_*_w{w}_s0.json'))
print('Window balanced accuracy, mean of 3 leave-one-session-out folds (chance 17 classes 0.06, 3 classes 0.33).')
print(f'{"input":10s} {"model":9s} {"win":>4s} | {"all17":>6s} {"run":>6s} | {"render recall g/r/p":>20s} | {"R->DL":>6s} {"DL->R":>6s} | {"render3":>7s}')
for name, ch, models, wins in CONFIGS:
    for m in models:
        for w in wins:
            fs = files('all17', ch, m, w)
            if not fs: continue
            ds = [L(f) for f in fs]
            rec = [np.mean([d['per_class_recall'][c] for d in ds]) for c in RENDER]
            r2dl = dl2r = nr = nd = 0
            for d in ds:
                C = np.array(d['confusion']); ri = [d['classes'].index(c) for c in RENDER]
                di = [i for i in range(len(d['classes'])) if i not in ri]
                r2dl += C[np.ix_(ri, di)].sum(); nr += C[ri].sum()
                dl2r += C[np.ix_(di, ri)].sum(); nd += C[di].sum()
            r3 = [L(f)['balacc'] for f in files('render3', ch, m, w)]
            print(f'{name:10s} {m:9s} {w:>4s} | {np.mean([d["balacc"] for d in ds]):6.3f} {np.mean([d["run_balacc"] for d in ds]):6.3f} | '
                  f'{" ".join(f"{x:.2f}" for x in rec):>20s} | {r2dl / nr:6.3f} {dl2r / nd:6.4f} | {np.mean(r3) if r3 else float("nan"):7.3f}')
