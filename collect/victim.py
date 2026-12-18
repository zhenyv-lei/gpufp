#!/usr/bin/env python3
"""Unified victim launcher for the main-study collection (plan §4).

usage: victim.py <class> <cfg> <duration_s> [--warmup S]

class            cfg = batch (or size)        what runs
-----------------------------------------------------------------------------------------------
resnet18/50/101, resnext50, vgg16, mobilenet_v3, vit_b16
                 8 | 16 | 32                  torchvision inference, FP32, 224x224, random weights
bert_base, distilbert
                 8 | 16 | 32                  HF encoder forward, FP16, seq len 128, random weights (from config)
gpt2, qwen05b    8 | 16 | 32                  HF causal LM greedy generation, FP16, prompt 64 -> 32 new tokens, random weights
sgemm            2048 | 4096 | 8192           torch FP32 matmul N x N, back to back
inthash          100 | 400                    integer-ALU hash-stress kernel (cfg = k-iterations per thread)

Far-unknown classes (open-set test only, never in the 14-class training set):
train_resnet18   32                           ResNet-18 *training* step (fwd + bwd + SGD), FP32, random data
gcn              200                          2-layer GCN, sparse adjacency (cfg x 1000 nodes, avg degree 10), hidden 256
video3d          4                            torchvision r3d_18 3-D CNN on cfg x 16 frames x 112x112 (video-style workload)
fft              1024                         batched 2-D complex FFT, 32 x cfg x cfg
sort             32                           torch.sort on cfg M random floats (radix sort)

Rendering classes (OpenGL/EGL, see render_victims.py; cfg = vertical resolution, 16:9):
render_game, render_raymarch, render_particles   720 | 1080 | 1440

Protocol (same as victims_dnn.py): warm-up, then one JSON line {"event":"steady_start","t":...}, run for duration_s,
then a final JSON line with throughput. Random weights are fine for a side-channel victim: the kernel sequence and
memory traffic leak, not the values. HF models are built from their config (no weight download; config JSON is cached).
"""
import argparse
import json
import os
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import torch

VISION = {'resnet18': 'resnet18', 'resnet50': 'resnet50', 'resnet101': 'resnet101', 'resnext50': 'resnext50_32x4d',
          'vgg16': 'vgg16', 'mobilenet_v3': 'mobilenet_v3_large', 'vit_b16': 'vit_b_16'}
ENCODER = {'bert_base': 'bert-base-uncased', 'distilbert': 'distilbert-base-uncased'}
DECODER = {'gpt2': 'gpt2', 'qwen05b': 'Qwen/Qwen2.5-0.5B'}
SEQ_ENC, PROMPT, NEW_TOK = 128, 64, 32

INTHASH = r'''
extern "C" __global__ void inthash(unsigned long long* sink, int iters, unsigned long long seed) {
    unsigned long long x = seed ^ (blockIdx.x * 977ULL + threadIdx.x * 131ULL + 1ULL);
    unsigned long long h = 1469598103934665603ULL;
    for (int i = 0; i < iters; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;              // xorshift64
        h = (h ^ (x & 0xffULL)) * 1099511628211ULL;           // FNV-1a mix
        h ^= h >> 29; h *= 0xbf58476d1ce4e5b9ULL;
    }
    if (h == 0x123456789ULL) sink[blockIdx.x] = h;             // never true: keeps the loop alive
}
'''


PRETRAINED_SUFFIX = '_pre'    # <class>_pre = same architecture / config with published pretrained weights (weight-sensitivity test)


def build(cls, cfg):
    """Returns (step_fn, info). step_fn performs one unit of work (asynchronously); caller syncs."""
    pretrained = cls.endswith(PRETRAINED_SUFFIX)
    preload = cls.endswith('_preld')      # construct exactly like the random variant, then copy pretrained weights in place
    pad = cls.endswith('_pad')            # random variant + a transient 220 MB CUDA allocation (placement-only control, no value change)
    if pad:
        cls = cls[:-len('_pad')]
    if pretrained:
        cls = cls[:-len(PRETRAINED_SUFFIX)]
    if preload:
        cls = cls[:-len('_preld')]
    if cls in VISION:
        import torchvision
        torch.backends.cudnn.benchmark = True
        m = getattr(torchvision.models, VISION[cls])(weights='DEFAULT' if pretrained else None).cuda().eval()
        x = torch.randn(cfg, 3, 224, 224, device='cuda')
        return (lambda: m(x)), {'dtype': 'fp32', 'input': [cfg, 3, 224, 224]}
    if cls in ENCODER or cls in DECODER:
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
        name = ENCODER.get(cls) or DECODER[cls]
        config = AutoConfig.from_pretrained(name)
        torch.manual_seed(0)
        Cls = AutoModel if cls in ENCODER else AutoModelForCausalLM
        if pretrained:
            m = Cls.from_pretrained(name, dtype=torch.float16)
        else:
            prev = torch.get_default_dtype(); torch.set_default_dtype(torch.float16)
            with torch.device('cuda'):                   # random init directly on the GPU (fast, no weight download)
                m = Cls.from_config(config)
            torch.set_default_dtype(prev)
            if preload:                                  # same allocation order / layout as the random variant, pretrained values
                src = Cls.from_pretrained(name, dtype=torch.float16).state_dict()
                with torch.no_grad():
                    for k, v in m.state_dict().items():
                        if k in src and src[k].shape == v.shape:
                            v.copy_(src[k].to(v.dtype))      # host->device copy_ : no device-side temporaries, allocator state untouched
                del src
            if pad:
                _tmp = torch.empty(220 * 2**20, dtype=torch.uint8, device='cuda'); del _tmp
        m = m.half().cuda().eval()
        vocab = int(config.vocab_size)
        if cls in ENCODER:
            ids = torch.randint(5, vocab, (cfg, SEQ_ENC), device='cuda')
            mask = torch.ones_like(ids)
            return (lambda: m(input_ids=ids, attention_mask=mask)), {'dtype': 'fp16', 'seq': SEQ_ENC, 'params_M': sum(p.numel() for p in m.parameters()) / 1e6}
        ids = torch.randint(5, vocab, (cfg, PROMPT), device='cuda')
        mask = torch.ones_like(ids)
        pad = config.pad_token_id if config.pad_token_id is not None else (config.eos_token_id if isinstance(config.eos_token_id, int) else 0)
        gen = dict(max_new_tokens=NEW_TOK, min_new_tokens=NEW_TOK, do_sample=False, pad_token_id=pad, use_cache=True)
        return (lambda: m.generate(input_ids=ids, attention_mask=mask, **gen)), {'dtype': 'fp16', 'prompt': PROMPT, 'new_tokens': NEW_TOK, 'params_M': sum(p.numel() for p in m.parameters()) / 1e6}
    if cls.startswith('render_'):
        from render_victims import build_render
        return build_render(cls, cfg)
    if cls == 'train_resnet18':
        import torchvision
        torch.backends.cudnn.benchmark = True
        m = torchvision.models.resnet18(weights=None).cuda().train()
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        x = torch.randn(cfg, 3, 224, 224, device='cuda'); y = torch.randint(0, 1000, (cfg,), device='cuda')
        def step():
            with torch.enable_grad():
                opt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(m(x), y).backward()
                opt.step()
        return step, {'dtype': 'fp32', 'input': [cfg, 3, 224, 224], 'train': True}
    if cls == 'gcn':
        n, deg, hid = int(cfg) * 1000, 10, 256
        g = torch.Generator().manual_seed(0)
        src = torch.randint(0, n, (n * deg,), generator=g); dst = torch.randint(0, n, (n * deg,), generator=g)
        idx = torch.stack([torch.cat([src, dst, torch.arange(n)]), torch.cat([dst, src, torch.arange(n)])])
        A = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1]), (n, n)).coalesce()
        d = torch.sparse.sum(A, 1).to_dense().pow(-0.5)
        A = torch.sparse_coo_tensor(A.indices(), A.values() * d[A.indices()[0]] * d[A.indices()[1]], (n, n)).coalesce().to_sparse_csr().cuda()
        X = torch.randn(n, 128, device='cuda'); W1 = torch.randn(128, hid, device='cuda') / 11; W2 = torch.randn(hid, 64, device='cuda') / 16
        def step():
            h = torch.relu(torch.sparse.mm(A, X @ W1))
            return torch.sparse.mm(A, h @ W2)
        return step, {'dtype': 'fp32', 'nodes': n, 'edges': int(A._nnz()), 'hidden': hid}
    if cls == 'video3d':
        import torchvision
        torch.backends.cudnn.benchmark = True
        m = torchvision.models.video.r3d_18(weights=None).cuda().eval()
        x = torch.randn(cfg, 3, 16, 112, 112, device='cuda')
        return (lambda: m(x)), {'dtype': 'fp32', 'input': [cfg, 3, 16, 112, 112]}
    if cls == 'fft':
        x = torch.randn(32, cfg, cfg, dtype=torch.complex64, device='cuda')
        return (lambda: torch.fft.fft2(x)), {'dtype': 'c64', 'shape': [32, cfg, cfg]}
    if cls == 'sort':
        x = torch.rand(int(cfg) * 2**20, device='cuda')
        return (lambda: torch.sort(x)), {'dtype': 'fp32', 'n': int(cfg) * 2**20}
    if cls == 'sgemm':
        a = torch.randn(cfg, cfg, device='cuda'); b = torch.randn(cfg, cfg, device='cuda'); c = torch.empty_like(a)
        return (lambda: torch.matmul(a, b, out=c)), {'dtype': 'fp32', 'n': cfg}
    if cls == 'inthash':
        import cupy as cp
        k = cp.RawKernel(INTHASH, 'inthash')
        sink = cp.zeros(1024, dtype=cp.uint64)
        iters = int(cfg) * 1000
        return (lambda: k((448,), (256,), (sink, iters, cp.uint64(0x9E3779B97F4A7C15)))), {'grid': [448, 256], 'kernel_iters': iters}
    raise SystemExit(f'unknown class {cls}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cls'); ap.add_argument('cfg', type=int); ap.add_argument('dur', type=float)
    ap.add_argument('--warmup', type=float, default=3.0)
    ap.add_argument('--group', type=int, default=4, help='work units per host sync')
    a = ap.parse_args()
    t_load = time.time()
    step, info = build(a.cls, a.cfg)
    sync = info.pop('_sync', None) or torch.cuda.synchronize
    if a.cls == 'inthash':
        import cupy as cp
        sync = cp.cuda.Device().synchronize
    with torch.no_grad():
        for _ in range(3):
            step()
        sync()
        info['load_s'] = time.time() - t_load
        t_warm_end = time.time() + a.warmup
        while time.time() < t_warm_end:          # same issue pattern as the steady loop: bounded queue depth
            for _ in range(a.group):
                step()
            sync()
        t0 = time.time()
        print(json.dumps({'event': 'steady_start', 't': t0}), flush=True)
        t_end, n = t0 + a.dur, 0
        while time.time() < t_end:
            for _ in range(a.group):
                step()
            sync()
            n += a.group
        el = time.time() - t0
    out = {'kind': f'{a.cls}_{a.cfg}', 'model': a.cls, 'batch': a.cfg, 'iters': n, 'elapsed_s': el, 'iters_per_s': n / el,
           't_start': t0, 'mem_alloc_MiB': torch.cuda.max_memory_allocated() // 2**20 if not (a.cls == 'inthash' or a.cls.startswith('render_')) else None,
           'pretrained': a.cls.endswith(PRETRAINED_SUFFIX) or a.cls.endswith('_preld'), 'variant': a.cls}
    out.update(info)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
