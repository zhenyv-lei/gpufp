#!/usr/bin/env python3
"""Job list for the head-to-head comparison with the prior pipeline (2026-12-17).

The prior pipeline (Rahman & Tajdari) reads NVML telemetry at 1 Hz and classifies hand-crafted statistics with a Random
Forest. We run it, as re-implemented here, on every task of the report, plus the two 0.1 s telemetry cells that the
signal x model ablation needs. Everything else in the comparison table is already in results/.

  closed   : 14 classes, 1 Hz telemetry, windows 1/2/4/8 s (t1-t4); 50 Hz telemetry at 0.1 s, forest and CNN-GRU (t1-t4)
  pairs    : BERT-base/DistilBERT and ResNet-50/101 at 1 Hz, 2 s and 8 s (t1-t4)
  near     : near unknowns at 1 Hz, 3 rotations x 4 folds (t1-t4)
  far      : far unknowns at 1 Hz (t1-t4 + f1t, t5-t8 + f2t)
  cotenant : clean-trained under each co-tenant (t5-t8 + m1, m2, m4, m6) and +1 run per class (m4, m6, seeds 0-2), 1 Hz

  python experiments/prior_pipeline_jobs.py > logs/prior_jobs.txt && experiments/run_jobs.sh logs/prior_jobs.txt 6   (from the repository root)
"""
O, T4, T58 = 'results/q_prior', 't1,t2,t3,t4', 't5,t6,t7,t8'
RF = 'python fingerprint/baseline_rf.py --split loso --channel P1-nomem --norm global --rate 1'
jobs = []
J = jobs.append
for T in T4.split(','):
    for w in (1, 2, 4, 8):
        J(f'{RF} --sessions {T4} --test-session {T} --win {w} --out {O}/closed')
    J(f'python fingerprint/baseline_rf.py --split loso --channel P1-nomem --norm global --sessions {T4} --test-session {T} --win 0.1 --out {O}/closed50')
    J(f'python fingerprint/train.py --split loso --channel P1-nomem --model cnngru --norm global --no-aug --epochs 150 --patience 30 --crops 32 '
      f'--sessions {T4} --test-session {T} --win 0.1 --out {O}/closed50')
    for pair in ('bert_base,distilbert', 'resnet50,resnet101'):
        for w in (2, 8):
            J(f'{RF} --sessions {T4} --test-session {T} --classes {pair} --win {w} --out {O}/pairs/{pair.replace(",", "_")}')
    for u in (1, 2, 3):
        J(f'python fingerprint/openset.py --no-nn --rate 1 --channel P1-nomem --sessions {T4} --test-session {T} --unknown-split {u} --win 2 --out {O}/near')
    J(f'python fingerprint/openset.py --no-nn --rate 1 --channel P1-nomem --sessions {T4} --test-session {T} --unknown none --unknown-sessions f1t --win 2 --out {O}/far')
for T in T58.split(','):
    J(f'python fingerprint/openset.py --no-nn --rate 1 --channel P1-nomem --sessions {T58} --test-session {T} --unknown none --unknown-sessions f2t --win 2 --out {O}/far')
for M in ('m1', 'm2', 'm4', 'm6'):
    J(f'{RF} --sessions {T58},{M} --test-session {M} --win 2 --out {O}/cotenant')
for M in ('m4', 'm6'):
    for seed in (0, 1, 2):
        J(f'python fingerprint/adapt.py --no-nn --rate 1 --mode session --sessions {T58},{M} --test-session {M} --channel P1-nomem --win 2 --ks 0,1,2 --seed {seed} --out {O}/adapt')
for j in jobs:
    print(j)
