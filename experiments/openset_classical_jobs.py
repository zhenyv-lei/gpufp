#!/usr/bin/env python3
"""Job list for the classical open-set baselines (2026-10-26): feature kNN and Isolation Forest next to the forest's
max-probability, on exactly the splits of the stored learned-model results (openset.py --no-nn: no network is trained).

  far unknowns  : s1-s6 + f1, t1-t4 + f1t (results/farunk); s7-s10 + f2, t5-t8 + f2t (results/q_farunk2)
  near unknowns : 3 rotations x 4 folds on t1-t4 (results/p1_clean/openset), s1-s4 (results/q_openset_struct),
                  s7-s10 (results/q_p2pcie/openset)

  python experiments/openset_classical_jobs.py > logs/openset_classical_jobs.txt && experiments/run_jobs.sh logs/openset_classical_jobs.txt   (from the repository root)
  python experiments/aggregate_openset_classical.py   (from the repository root)
"""
DL, O = 'python fingerprint/openset.py --no-nn --win 2', 'results/q_openset_classical'
PROBE_CH, TEL_CH = ('P2', 'fusion-nomem'), ('P1-nomem',)
GROUPS = [(['s1', 's2', 's3', 's4', 's5', 's6'], 'f1', PROBE_CH), (['t1', 't2', 't3', 't4'], 'f1t', TEL_CH),
          (['s7', 's8', 's9', 's10'], 'f2', PROBE_CH), (['t5', 't6', 't7', 't8'], 'f2t', TEL_CH)]
NEAR = [(['t1', 't2', 't3', 't4'], TEL_CH), (['s1', 's2', 's3', 's4'], PROBE_CH), (['s7', 's8', 's9', 's10'], PROBE_CH)]
jobs = []
J = jobs.append
for sessions, far, chans in GROUPS:
    for T in sessions:
        for ch in chans:
            J(f'{DL} --sessions {",".join(sessions)} --test-session {T} --unknown none --unknown-sessions {far} --channel {ch} --out {O}/far')
for sessions, chans in NEAR:
    for T in sessions:
        for ch in chans:
            for u in (1, 2, 3):
                J(f'{DL} --sessions {",".join(sessions)} --test-session {T} --unknown-split {u} --channel {ch} --out {O}/near')
for j in jobs:
    print(j)
