#!/usr/bin/env python3
"""Write the analysis job list of the 2026-10-25 experiment queue (one shell command per line).

  python experiments/queue_jobs.py [--tenants2 | --within] > logs/queue_jobs.txt && experiments/run_jobs.sh logs/queue_jobs.txt
  (from the repository root)  --tenants2: the compute / render co-tenant tests; --within: within-session references for m4-m7
"""
O = 'results'
DL = 'python fingerprint'
S_NEW = ['s7', 's8', 's9', 's10']
T_NEW = ['t5', 't6', 't7', 't8']
S_OLD = ['s1', 's2', 's3', 's4']
T_OLD = ['t1', 't2', 't3', 't4']
PAIRS = ['bert_base,distilbert', 'resnet50,resnet101', 'resnet50,resnext50', 'gpt2,qwen05b']
PROBE_CH = ['P2', 'fusion-nomem', 'fusion-nomem+pcie']
TEL_CH = ['P1-nomem', 'P1-nomem+pcie', 'pcie']
TEL = '--norm global --no-aug'
PRB = '--norm hybrid'
jobs = []
J = jobs.append
S4 = ','.join(S_NEW)

# B1. Phase 2 with PCIe on s7-s10, 4-fold leave-one-session-out
for T in S_NEW:
    for ch in PROBE_CH:
        for w in ('0.1', '2'):
            J(f'{DL}/baseline_rf.py --split loso --sessions {S4} --test-session {T} --channel {ch} --win {w} --norm global --out {O}/q_p2pcie/closed')
            J(f'{DL}/train.py --split loso --sessions {S4} --test-session {T} --channel {ch} --model cnngru --win {w} {PRB} --out {O}/q_p2pcie/closed')
        J(f'{DL}/tti.py --sessions {S4} --test-session {T} --channel {ch} {PRB} --win 0.1 --out {O}/q_p2pcie/tti')
        for pr in PAIRS:
            d = f'{O}/q_p2pcie/pairs/{pr.replace(",", "_")}'
            for w in ('0.1', '0.5', '2'):
                J(f'{DL}/baseline_rf.py --split loso --sessions {S4} --test-session {T} --classes {pr} --channel {ch} --win {w} --norm global --out {d}')
                J(f'{DL}/train.py --split loso --sessions {S4} --test-session {T} --classes {pr} --channel {ch} --model cnngru --win {w} {PRB} --out {d}')
        for u in (1, 2, 3):
            J(f'{DL}/openset.py --sessions {S4} --test-session {T} --unknown-split {u} --channel {ch} {PRB} --win 2 --ensemble 5 --mcd 0 --out {O}/q_p2pcie/openset')
            J(f'{DL}/adapt.py --mode enrol --sessions {S4} --test-session {T} --unknown-split {u} --channel {ch} {PRB} --win 2 --out {O}/q_p2pcie/enrol')
# B1b. probe fingerprint stability: train on s1-s6, test on each new session
for T in S_NEW:
    J(f'{DL}/baseline_rf.py --split loso --sessions s1,s2,s3,s4,s5,s6,{T} --test-session {T} --channel P2 --win 2 --norm global --out {O}/q_stability')
    J(f'{DL}/train.py --split loso --sessions s1,s2,s3,s4,s5,s6,{T} --test-session {T} --channel P2 --model cnngru --win 2 {PRB} --out {O}/q_stability')

# B2. far unknowns with PCIe (all protocol classes known)
for T in S_NEW:
    for ch in PROBE_CH:
        J(f'{DL}/openset.py --sessions {S4} --test-session {T} --unknown none --unknown-sessions f2 --channel {ch} {PRB} --win 2 --ensemble 5 --mcd 0 --out {O}/q_farunk2')
for T in T_NEW:
    for ch in TEL_CH:
        J(f'{DL}/openset.py --sessions {",".join(T_NEW)} --test-session {T} --unknown none --unknown-sessions f2t --channel {ch} {TEL} --win 2 --ensemble 5 --mcd 0 --out {O}/q_farunk2')

# B3. multi-tenant robustness: train on clean sessions, test on noise-tenant sessions
for M in ('m1', 'm2'):
    for ch in TEL_CH:
        for w in ('0.5', '2'):
            J(f'{DL}/baseline_rf.py --split loso --sessions {",".join(T_NEW)},{M} --test-session {M} --channel {ch} --win {w} --norm global --out {O}/q_multitenant')
            for m in ('cnngru', 'resnet1d'):
                J(f'{DL}/train.py --split loso --sessions {",".join(T_NEW)},{M} --test-session {M} --channel {ch} --model {m} --win {w} {TEL} --out {O}/q_multitenant')
for ch in PROBE_CH:
    for w in ('0.1', '2'):
        J(f'{DL}/baseline_rf.py --split loso --sessions {S4},m3 --test-session m3 --channel {ch} --win {w} --norm global --out {O}/q_multitenant')
        J(f'{DL}/train.py --split loso --sessions {S4},m3 --test-session m3 --channel {ch} --model cnngru --win {w} {PRB} --out {O}/q_multitenant')

# B4. open-set structural improvements on existing data (near unknowns, 3 rotations x 4 folds)
ARMS = [('', ''), ('--subclass', ''), ('', 'oe'), ('--subclass', 'oe')]
for sessions, oe, chans, norm in ((S_OLD, 'f1', ('P2', 'fusion-nomem'), PRB), (T_OLD, 'f1t', ('P1-nomem',), TEL)):
    for T in sessions:
        for ch in chans:
            for u in (1, 2, 3):
                for sub, o in ARMS:
                    oe_arg = f'--oe-sessions {oe}' if o else ''
                    J(f'{DL}/openset.py --sessions {",".join(sessions)} --test-session {T} --unknown-split {u} --channel {ch} {norm} --win 2 --ensemble 5 --mcd 0 {sub} {oe_arg} --out {O}/q_openset_struct')

import sys
if '--tenants2' in sys.argv:            # compute (m4, m5) and render (m6, m7) co-tenants, added 2026-10-25
    jobs = []; J = jobs.append
    for M in ('m4', 'm6'):
        for ch in TEL_CH:
            for w in ('0.5', '2'):
                J(f'{DL}/baseline_rf.py --split loso --sessions {",".join(T_NEW)},{M} --test-session {M} --channel {ch} --win {w} --norm global --out {O}/q_multitenant')
                for m in ('cnngru', 'resnet1d'):
                    J(f'{DL}/train.py --split loso --sessions {",".join(T_NEW)},{M} --test-session {M} --channel {ch} --model {m} --win {w} {TEL} --out {O}/q_multitenant')
    for M in ('m5', 'm7'):
        for ch in PROBE_CH:
            for w in ('0.1', '2'):
                J(f'{DL}/baseline_rf.py --split loso --sessions {S4},{M} --test-session {M} --channel {ch} --win {w} --norm global --out {O}/q_multitenant')
                J(f'{DL}/train.py --split loso --sessions {S4},{M} --test-session {M} --channel {ch} --model cnngru --win {w} {PRB} --out {O}/q_multitenant')

if '--within' in sys.argv:              # trained and tested inside each co-tenant session: is the fingerprint still there?
    jobs = []; J = jobs.append
    for M, chans in (('m4', ['P1-nomem']), ('m6', ['P1-nomem']), ('m5', ['P2', 'fusion-nomem']), ('m7', ['P2', 'fusion-nomem'])):
        for ch in chans:
            for f in range(3):
                J(f'{DL}/baseline_rf.py --split within --sessions {M} --folds 3 --fold {f} --channel {ch} --win 2 --norm global --out {O}/q_multitenant_within')

for j in jobs:
    print(' '.join(j.split()))
