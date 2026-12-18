#!/usr/bin/env python3
"""Job list for the rendering-victim experiment (2026-10-26): 17 classes (protocol v1 + 3 rendering classes).

Telemetry sessions t9-t11, probe sessions s11-s13, 3-fold leave-one-session-out. Two tasks: all 17 classes, and the
3 rendering classes only. Rendering vs deep learning is read off the 17-class confusion matrices.

  python experiments/render_jobs.py > logs/render_jobs.txt && experiments/run_jobs.sh logs/render_jobs.txt   (from the repository root)
"""
DL, O = 'python fingerprint', 'results/q_render'
T, S = ['t9', 't10', 't11'], ['s11', 's12', 's13']
RENDER = 'render_game,render_raymarch,render_particles'
jobs = []
J = jobs.append
for task, cls_arg in (('all17', ''), ('render3', f'--classes {RENDER}')):
    for test in T:
        for w in ('0.5', '2'):
            J(f'{DL}/baseline_rf.py --split loso --sessions {",".join(T)} --test-session {test} {cls_arg} --channel P1-nomem --win {w} --norm global --out {O}/{task}')
            for m in ('cnngru', 'resnet1d'):
                J(f'{DL}/train.py --split loso --sessions {",".join(T)} --test-session {test} {cls_arg} --channel P1-nomem --model {m} --win {w} --norm global --no-aug --out {O}/{task}')
    for test in S:
        for ch in ('P2', 'fusion-nomem'):
            for w in ('0.1', '2'):
                J(f'{DL}/baseline_rf.py --split loso --sessions {",".join(S)} --test-session {test} {cls_arg} --channel {ch} --win {w} --norm global --out {O}/{task}')
                J(f'{DL}/train.py --split loso --sessions {",".join(S)} --test-session {test} {cls_arg} --channel {ch} --model cnngru --win {w} --norm hybrid --out {O}/{task}')
for j in jobs:
    print(' '.join(j.split()))
