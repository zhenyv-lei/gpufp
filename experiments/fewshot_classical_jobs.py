#!/usr/bin/env python3
"""Job list for the classical few-shot counterpart (2026-10-26): the Random Forest retrained with the same k support runs
per class as the learned model's enrolment and co-tenant adaptation (adapt.py --no-nn: no network is trained).

  enrolment : 3 rotations x 4 folds on s1-s4 (results/adapt), s7-s10 (results/q_p2pcie/enrol), t5-t8 (results/pcie_suite/enrol)
  co-tenant : the session-adaptation jobs of experiments/cotenant_jobs.py, clean and mixed base (results/q_cotenant/adapt_*)

  python experiments/fewshot_classical_jobs.py > logs/fewshot_classical_jobs.txt && experiments/run_jobs.sh logs/fewshot_classical_jobs.txt   (from the repository root)
  --seeds: seeds 1 and 2 of the compute / render co-tenant adaptation, learned and forest arms in one run (results/q_fewshot_seeds)
  python experiments/aggregate_fewshot_classical.py   (from the repository root)
"""
T_CLEAN, S_CLEAN = 't5,t6,t7,t8', 's7,s8,s9,s10'                       # as in cotenant_jobs.py
TEL_TESTS = {'m1': 'm4,m6', 'm2': 'm4,m6', 'm4': 'm1,m2,m6', 'm6': 'm1,m2,m4'}
PRB_TESTS = {'m3': 'm5,m7', 'm5': 'm3,m7', 'm7': 'm3,m5'}

DL, O = 'python fingerprint/adapt.py --no-nn --win 2', 'results/q_fewshot_classical'
jobs = []
J = jobs.append
for sessions, chans in ((['s1', 's2', 's3', 's4'], ('P2', 'fusion-nomem')), (['s7', 's8', 's9', 's10'], ('P2', 'fusion-nomem')),
                        (['t5', 't6', 't7', 't8'], ('P1-nomem',))):
    for T in sessions:
        for ch in chans:
            for u in (1, 2, 3):
                J(f'{DL} --mode enrol --sessions {",".join(sessions)} --test-session {T} --unknown-split {u} --channel {ch} --out {O}/enrol')
for tests, clean, chans in ((TEL_TESTS, T_CLEAN, ('P1-nomem',)), (PRB_TESTS, S_CLEAN, ('P2', 'fusion-nomem'))):
    for M, other in tests.items():
        for ch in chans:
            for base, sess in (('clean', f'{clean},{M}'), ('mixed', f'{clean},{other},{M}')):
                J(f'{DL} --mode session --sessions {sess} --test-session {M} --channel {ch} --ks 0,1,2 --out {O}/cotenant_{base}')
import sys
if '--seeds' in sys.argv:              # two more seeds (new support draw + new network) for the heavy co-tenants, both families
    jobs = []; J = jobs.append
    for tests, clean, chans, norm in ((TEL_TESTS, T_CLEAN, ('P1-nomem',), '--norm global --no-aug'), (PRB_TESTS, S_CLEAN, ('P2', 'fusion-nomem'), '--norm hybrid')):
        for M, other in tests.items():
            if M in ('m1', 'm2', 'm3'):
                continue
            for ch in chans:
                for base, sess in (('clean', f'{clean},{M}'), ('mixed', f'{clean},{other},{M}')):
                    for seed in (1, 2):
                        J(f'python fingerprint/adapt.py --mode session --sessions {sess} --test-session {M} --channel {ch} --model cnngru --win 2 {norm} --ks 0,1,2 --seed {seed} --out results/q_fewshot_seeds/{base}')
for j in jobs:
    print(j)
