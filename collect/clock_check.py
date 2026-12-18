#!/usr/bin/env python3
"""Verify that the SM clock lock holds under the heaviest victims (power-cap check). usage: clock_check.py [lock_mhz] [dur_s]"""
import json, os, subprocess, sys, time
import pynvml as N
HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
lock = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
print(f"idle SM clock {N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)} MHz, power limit {N.nvmlDeviceGetPowerManagementLimit(h)/1000:.0f} W")
ok = True
for cls, cfg in (('sgemm', 8192), ('sgemm', 2048), ('vit_b16', 8), ('vit_b16', 32), ('inthash', 400), ('resnet50', 32)):
    v = subprocess.Popen([PY, os.path.join(HERE, 'victim.py'), cls, str(cfg), str(dur), '--warmup', '2'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in v.stdout:
        if line.startswith('{') and json.loads(line).get('event') == 'steady_start':
            break
    clk, pw, t_end = [], [], time.time() + dur - 0.5
    while time.time() < t_end:
        clk.append(N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)); pw.append(N.nvmlDeviceGetPowerUsage(h) / 1000); time.sleep(0.05)
    out = v.communicate()[0]; fin = [l for l in out.splitlines() if 'iters_per_s' in l]
    ips = json.loads(fin[-1])['iters_per_s'] if fin else float('nan')
    held = min(clk) >= lock - 15
    ok &= held
    print(f"{cls}_{cfg:<5} SM clk min/med/max {min(clk)}/{sorted(clk)[len(clk)//2]}/{max(clk)} MHz  power med {sorted(pw)[len(pw)//2]:.0f} W max {max(pw):.0f} W  {ips:.1f} it/s  {'HOLDS' if held else 'THROTTLES'}")
print('LOCK HOLDS for all' if ok else 'LOCK FAILS: pick a lower clock')
