#!/usr/bin/env python3
"""Per-config summary of one collection session: SM clock (locked?), power, probe level, victim throughput."""
import collections, glob, json, os, sys
import numpy as np
sdir = sys.argv[1] if len(sys.argv) > 1 else 'data/s1'
agg = collections.defaultdict(list)
meta_f = os.path.join(sdir, 'session_meta.json')
lock = json.load(open(meta_f)).get('lock_sm', 2505) if os.path.exists(meta_f) else 2505
for f in sorted(glob.glob(os.path.join(sdir, '*', 'run_*.npz'))):
    d = np.load(f); t, p = d['telem'], d['probe']; m = json.loads(str(d['meta']))
    k = os.path.basename(os.path.dirname(f))
    agg[k].append((np.median(t[:, 5]), t[:, 5].min(), np.median(t[:, 1]), np.percentile(t[:, 1], 95),
                   (np.median(p[:, 1]) / 1000.0) if len(p) else float('nan'), m['victim'].get('iters_per_s', 0), len(p)))
print(f"{'config':16s} {'n':>2} {'sm_med':>7} {'sm_min':>7} {'P_med':>6} {'P_p95':>6} {'L2_ns':>6} {'it/s':>8} {'probe_n':>8}")
below = []
for k in sorted(agg):
    a = np.array(agg[k])
    print(f"{k:16s} {len(a):2d} {a[:, 0].mean():7.0f} {a[:, 1].min():7.0f} {a[:, 2].mean():6.1f} {a[:, 3].mean():6.1f} {a[:, 4].mean():6.1f} {a[:, 5].mean():8.1f} {a[:, 6].mean():8.0f}")
    if a[:, 1].min() < lock - 5:
        below.append((k, a[:, 1].min()))
print(f'configs whose SM clock ever dropped below the {lock} MHz lock:', below or 'none')
