#!/usr/bin/env python3
"""Phase-2 contention probe (production): light single-warp sensors as persistent CuPy RawKernels.

P-L2  : dependent pointer chase over a random cycle at 128 B line granularity, working set between L1 and L2
        (default 16 MiB). Loads use ld.global.cg (L2 only, bypass L1). Idle = L2 hits; victim evictions -> DRAM misses.
P-DRAM: the same chase over a working set >> L2 (default 512 MiB), dr_chains independent chains (memory-level
        parallelism) -> DRAM latency under the victim's bandwidth load, without streaming.
P-SM  : register-only FMA chains (ILP 8, full warp) -> issue-slot contention on the probe's SM under MPS.
Modes : 0 'rot'  rotating: per period L2 (prime a K-line segment, then time a re-walk of the SAME segment) -> SM -> DRAM, one time-aligned record
        1 'l2'   L2 only (continuous chase, record every steps_l2 steps)
        2 'dram' DRAM only
        3 'sm'   SM only (single block)
Record: (t_ns from %globaltimer, l2_ps_per_step, fma_ns_per_slice, dram_ps_per_step); zeros where not measured.
sm_map: 56 single-warp blocks (one per SM when the scheduler cooperates), each records (t_ns, smid, fma_ns, block).
Timing uses %globaltimer (ns, independent of SM clock). Long captures are issued as back-to-back 1 s launches so a
display watchdog cannot kill a single long kernel; records carry absolute timestamps so chunks concatenate cleanly.
"""
import argparse
import json
import time

import numpy as np
import cupy as cp

KSRC = r'''
extern "C" {

__device__ __forceinline__ unsigned long long gtime(){
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ unsigned int ldcg_u32(const unsigned int* p){
  unsigned int v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ unsigned int chase(const unsigned int* __restrict__ buf, unsigned int idx, int steps){
  #pragma unroll 1
  for(int s=0;s<steps;++s){ idx = ldcg_u32(buf + ((size_t)idx << 5)); }
  return idx;
}

__global__ void probe_persist(const unsigned int* __restrict__ l2buf, unsigned int l2_n,
                              const unsigned int* __restrict__ drbuf, unsigned int dr_n,
                              unsigned long long* __restrict__ out, int max_rec,
                              unsigned long long dur_ns, int mode,
                              int steps_l2, int steps_dr, int fma_iters, int dr_chains,
                              unsigned int* __restrict__ sink){
  const int lane = threadIdx.x;
  unsigned int il2 = 0u;
  unsigned int idr = (unsigned int)(((unsigned long long)lane * (unsigned long long)dr_n) / 32ull);
  float a0=1.f+lane*1e-3f, a1=a0+1.f, a2=a0+2.f, a3=a0+3.f, a4=a0+4.f, a5=a0+5.f, a6=a0+6.f, a7=a0+7.f;
  const float m=0.999999f, c=1e-7f;
  const unsigned long long t_begin = gtime();
  int rec = 0;
  while(rec < max_rec){
    const unsigned long long now = gtime();
    if(now - t_begin >= dur_ns) break;
    unsigned long long lat_l2=0ull, lat_dr=0ull, fma_ns=0ull;
    if(mode==0 || mode==1){
      if(lane==0){
        if(mode==0){                                             /* prime: walk the next steps_l2 lines, then re-walk the SAME lines */
          const unsigned int start = il2;
          il2 = chase(l2buf, il2, steps_l2);
          il2 = start;
        }
        const unsigned long long t0 = gtime();
        il2 = chase(l2buf, il2, steps_l2);                       /* probe: same segment in mode 0; continuous chase in mode 1 */
        const unsigned long long t1 = gtime();
        lat_l2 = ((t1 - t0) * 1000ull) / (unsigned long long)steps_l2;   /* ps per step */
      }
      __syncwarp();
    }
    if(mode==0 || mode==3){
      const unsigned long long t0 = gtime();
      #pragma unroll 1
      for(int k=0;k<fma_iters;++k){
        a0=fmaf(a0,m,c); a1=fmaf(a1,m,c); a2=fmaf(a2,m,c); a3=fmaf(a3,m,c);
        a4=fmaf(a4,m,c); a5=fmaf(a5,m,c); a6=fmaf(a6,m,c); a7=fmaf(a7,m,c);
      }
      __syncwarp();
      const unsigned long long t1 = gtime();
      fma_ns = t1 - t0;
    }
    if(mode==0 || mode==2){
      const unsigned long long t0 = gtime();
      if(lane < dr_chains) idr = chase(drbuf, idr, steps_dr);
      __syncwarp();
      const unsigned long long t1 = gtime();
      lat_dr = ((t1 - t0) * 1000ull) / (unsigned long long)steps_dr;     /* ps per step, chains in parallel */
    }
    if(lane==0){
      unsigned long long* r = out + ((size_t)rec) * 4;
      r[0]=now; r[1]=lat_l2; r[2]=fma_ns; r[3]=lat_dr;
    }
    ++rec;
    __syncwarp();
  }
  if(lane==0){ sink[0] = il2; sink[2] = (unsigned int)(a0+a1+a2+a3+a4+a5+a6+a7); }
  atomicAdd(sink + 1, idr);
}

__global__ void sm_map(unsigned long long* __restrict__ out, int max_rec_per_block,
                       unsigned long long dur_ns, int fma_iters, unsigned int* __restrict__ sink){
  const int lane = threadIdx.x;
  unsigned int smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
  float a0=1.f+lane*1e-3f, a1=a0+1.f, a2=a0+2.f, a3=a0+3.f, a4=a0+4.f, a5=a0+5.f, a6=a0+6.f, a7=a0+7.f;
  const float m=0.999999f, c=1e-7f;
  const unsigned long long t_begin = gtime();
  int rec = 0;
  while(rec < max_rec_per_block){
    const unsigned long long now = gtime();
    if(now - t_begin >= dur_ns) break;
    const unsigned long long t0 = gtime();
    #pragma unroll 1
    for(int k=0;k<fma_iters;++k){
      a0=fmaf(a0,m,c); a1=fmaf(a1,m,c); a2=fmaf(a2,m,c); a3=fmaf(a3,m,c);
      a4=fmaf(a4,m,c); a5=fmaf(a5,m,c); a6=fmaf(a6,m,c); a7=fmaf(a7,m,c);
    }
    __syncwarp();
    const unsigned long long t1 = gtime();
    if(lane==0){
      unsigned long long* r = out + (((size_t)blockIdx.x) * max_rec_per_block + rec) * 4;
      r[0]=now; r[1]=smid; r[2]=t1-t0; r[3]=blockIdx.x;
    }
    ++rec;
    __syncwarp();
  }
  if(lane==0) atomicAdd(sink, (unsigned int)(a0+a1+a2+a3+a4+a5+a6+a7));
}

}
'''


def build_chase(n_slots, seed):
    """Random single cycle over n_slots; slot i occupies 128 B, word 0 holds the next slot index."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_slots).astype(np.uint32)
    nxt = np.empty(n_slots, dtype=np.uint32)
    nxt[order] = np.roll(order, -1)
    buf = cp.zeros(n_slots * 32, dtype=cp.uint32)
    buf[::32] = cp.asarray(nxt)
    return buf


class Probe:
    MODES = {'rot': 0, 'l2': 1, 'dram': 2, 'sm': 3}

    def __init__(self, l2_mib=16, dram_mib=512, seed=0):
        self.mod = cp.RawModule(code=KSRC)
        self.k_persist = self.mod.get_function('probe_persist')
        self.k_smmap = self.mod.get_function('sm_map')
        self.l2_n = l2_mib * 1024 * 1024 // 128
        self.dr_n = dram_mib * 1024 * 1024 // 128
        self.l2buf = build_chase(self.l2_n, seed)
        self.drbuf = build_chase(self.dr_n, seed + 1)
        self.sink = cp.zeros(4, dtype=cp.uint32)
        cp.cuda.Device().synchronize()

    def run(self, mode, dur_s, steps_l2=1000, steps_dr=400, fma_iters=10000, dr_chains=4,
            chunk_s=1.0, max_hz=20000):
        m = self.MODES[mode] if isinstance(mode, str) else int(mode)
        recs, remaining = [], float(dur_s)
        while remaining > 1e-3:
            d = min(chunk_s, remaining)
            max_rec = int(d * max_hz) + 64
            out = cp.zeros(max_rec * 4, dtype=cp.uint64)
            self.k_persist((1,), (32,), (
                self.l2buf, np.uint32(self.l2_n), self.drbuf, np.uint32(self.dr_n),
                out, np.int32(max_rec), np.uint64(int(d * 1e9)), np.int32(m),
                np.int32(steps_l2), np.int32(steps_dr), np.int32(fma_iters), np.int32(dr_chains), self.sink))
            cp.cuda.Device().synchronize()
            r = out.get().reshape(-1, 4)
            recs.append(r[r[:, 0] != 0])
            remaining -= d
        return np.concatenate(recs) if recs else np.zeros((0, 4), np.uint64)

    def run_sm_map(self, dur_s, fma_iters=10000, n_blocks=56, chunk_s=1.0, max_hz=5000):
        recs, remaining = [], float(dur_s)
        while remaining > 1e-3:
            d = min(chunk_s, remaining)
            per = int(d * max_hz) + 64
            out = cp.zeros(n_blocks * per * 4, dtype=cp.uint64)
            self.k_smmap((n_blocks,), (32,), (out, np.int32(per), np.uint64(int(d * 1e9)), np.int32(fma_iters), self.sink))
            cp.cuda.Device().synchronize()
            r = out.get().reshape(-1, 4)
            recs.append(r[r[:, 0] != 0])
            remaining -= d
        return np.concatenate(recs) if recs else np.zeros((0, 4), np.uint64)


def _stats(x, scale):
    x = x.astype(np.float64) * scale
    return {'med': float(np.median(x)), 'p10': float(np.percentile(x, 10)),
            'p90': float(np.percentile(x, 90)), 'mean': float(x.mean())}


def summarize(recs, mode):
    """Natural units: l2_ns / dram_ns per step, fma_us per slice, rate_hz = records per second."""
    out = {'n': int(len(recs))}
    if len(recs) == 0:
        return out
    t = recs[:, 0].astype(np.float64)
    out['rate_hz'] = float(len(recs) / max(1e-9, (t[-1] - t[0]) / 1e9)) if len(recs) > 1 else 0.0
    m = Probe.MODES[mode] if isinstance(mode, str) else int(mode)
    if m in (0, 1): out['l2_ns'] = _stats(recs[:, 1], 1e-3)
    if m in (0, 3): out['fma_us'] = _stats(recs[:, 2], 1e-3)
    if m in (0, 2): out['dram_ns'] = _stats(recs[:, 3], 1e-3)
    return out


def summarize_sm_map(recs):
    out = {'n': int(len(recs))}
    if len(recs) == 0:
        return out
    sm = recs[:, 1].astype(int)
    fma = recs[:, 2].astype(np.float64) * 1e-3
    per = {int(s): float(np.median(fma[sm == s])) for s in np.unique(sm)}
    out['n_sms_seen'] = len(per)
    out['fma_us_per_sm_med'] = per
    out['fma_us_all'] = {'med': float(np.median(fma)), 'p10': float(np.percentile(fma, 10)), 'p90': float(np.percentile(fma, 90))}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='rot', choices=['rot', 'l2', 'dram', 'sm', 'smmap'])
    ap.add_argument('--dur', type=float, default=3.0)
    ap.add_argument('--l2-mib', type=int, default=16)
    ap.add_argument('--dram-mib', type=int, default=512)
    ap.add_argument('--save', default='')
    a = ap.parse_args()
    t0 = time.time()
    p = Probe(a.l2_mib, a.dram_mib)
    build_s = time.time() - t0
    if a.mode == 'smmap':
        r = p.run_sm_map(a.dur); s = summarize_sm_map(r)
    else:
        r = p.run(a.mode, a.dur); s = summarize(r, a.mode)
    s['build_s'] = build_s
    print(json.dumps(s, indent=1))
    if a.save:
        np.save(a.save, r)
