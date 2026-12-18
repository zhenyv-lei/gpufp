#!/usr/bin/env python3
"""Job list for the co-tenant remedies (2026-10-26): mixed-condition training and few-shot adaptation.

Leave one co-tenant type out: train on the clean sessions plus the other co-tenant types, test on the held-out type.
Few-shot: base model trained on clean only, or on the mixed set, then adapted with k runs per class from the test session.

  python experiments/cotenant_jobs.py > logs/cotenant_jobs.txt && experiments/run_jobs.sh logs/cotenant_jobs.txt   (from the repository root)
"""
DL, O = 'python fingerprint', 'results/q_cotenant'
T_CLEAN, S_CLEAN = 't5,t6,t7,t8', 's7,s8,s9,s10'
TEL = '--norm global --no-aug'
# test session -> co-tenant sessions of the OTHER types (same-type sessions are left out)
TEL_TESTS = {'m1': 'm4,m6', 'm2': 'm4,m6', 'm4': 'm1,m2,m6', 'm6': 'm1,m2,m4'}
PRB_TESTS = {'m3': 'm5,m7', 'm5': 'm3,m7', 'm7': 'm3,m5'}
jobs = []
J = jobs.append
for M, other in TEL_TESTS.items():
    mixed = f'{T_CLEAN},{other},{M}'
    J(f'{DL}/baseline_rf.py --split loso --sessions {mixed} --test-session {M} --channel P1-nomem --win 2 --norm global --out {O}/mixed')
    for m in ('cnngru', 'resnet1d'):
        J(f'{DL}/train.py --split loso --sessions {mixed} --test-session {M} --channel P1-nomem --model {m} --win 2 {TEL} --out {O}/mixed')
    for base, sess in (('clean', f'{T_CLEAN},{M}'), ('mixed', mixed)):
        J(f'{DL}/adapt.py --mode session --sessions {sess} --test-session {M} --channel P1-nomem --model cnngru --win 2 {TEL} --ks 0,1,2 --out {O}/adapt_{base}')
for M, other in PRB_TESTS.items():
    mixed = f'{S_CLEAN},{other},{M}'
    for ch in ('P2', 'fusion-nomem'):
        J(f'{DL}/baseline_rf.py --split loso --sessions {mixed} --test-session {M} --channel {ch} --win 2 --norm global --out {O}/mixed')
        J(f'{DL}/train.py --split loso --sessions {mixed} --test-session {M} --channel {ch} --model cnngru --win 2 --norm hybrid --out {O}/mixed')
        for base, sess in (('clean', f'{S_CLEAN},{M}'), ('mixed', mixed)):
            J(f'{DL}/adapt.py --mode session --sessions {sess} --test-session {M} --channel {ch} --model cnngru --win 2 --norm hybrid --ks 0,1,2 --out {O}/adapt_{base}')
for j in jobs:
    print(' '.join(j.split()))
