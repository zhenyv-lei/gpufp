#!/usr/bin/env python3
"""Background co-tenant for the multi-tenant robustness sessions. Runs until killed. None of these is a protocol class.

  --kind loader  : data-loading tenant (m1-m3). Random-size pinned host->GPU copies at random intervals and occasional
                   small GEMMs. Mostly PCIe traffic.
  --kind compute : an unrelated training job (m4, m5). A wide MLP trained on random data in FP16 bursts with short
                   random pauses. Mostly SM compute and power.
  --kind render  : an offscreen 3-D renderer (m6, m7). Game-like 60 Hz frames of 8-40 small draw calls of blended,
                   textured triangles into a 1920x1080 frame buffer through OpenGL/EGL, with minified (memory-bound)
                   sampling of a 4096^2 texture. Graphics pipeline, memory and L2 traffic;
                   graphics work is not an MPS client, so it time-slices with the compute tenants.

  noise_tenant.py --kind render --seed 7
"""
import argparse
import random
import time


class Rate:
    """Appends 'unix_time units_per_second' every `every` seconds to a log file (the tenant's own work rate)."""
    def __init__(self, path, every=2.0):
        self.f = open(path, 'a', buffering=1) if path else None
        self.every, self.t0, self.n = every, time.time(), 0.0

    def add(self, k=1.0):
        if self.f is None:
            return
        self.n += k; t = time.time()
        if t - self.t0 >= self.every:
            self.f.write(f'{t:.3f} {self.n / (t - self.t0):.2f}\n'); self.t0, self.n = t, 0.0


def loader(rng, max_mib, rate):
    import torch
    host = torch.empty(max_mib * 2**20, dtype=torch.uint8).pin_memory()
    dev = torch.empty_like(host, device='cuda')
    m = torch.randn(1024, 1024, device='cuda')
    sizes = [8, 16, 32, 64, 128]
    while True:
        n = min(rng.choice(sizes), max_mib) * 2**20
        dev[:n].copy_(host[:n], non_blocking=True)
        if rng.random() < 0.3:
            for _ in range(rng.randint(1, 8)):
                m = (m @ m).tanh_()
        torch.cuda.synchronize(); rate.add(n / 2**20)          # MB copied
        time.sleep(rng.uniform(0.02, 0.3))


def compute(rng, rate):
    import torch
    import torch.nn as nn
    torch.manual_seed(rng.randint(0, 2**31))
    net = nn.Sequential(nn.Linear(2048, 4096), nn.GELU(), nn.Linear(4096, 4096), nn.GELU(),
                        nn.Linear(4096, 4096), nn.GELU(), nn.Linear(4096, 1000)).cuda()
    opt = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9)
    x = torch.randn(2048, 2048, device='cuda'); y = torch.randint(0, 1000, (2048,), device='cuda')
    while True:
        k_steps = rng.randint(5, 40)
        for _ in range(k_steps):                                  # a burst of training steps
            with torch.autocast('cuda', dtype=torch.float16):
                loss = nn.functional.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); rate.add(k_steps)            # training steps
        time.sleep(rng.uniform(0.0, 0.15))                       # e.g. a data-loader stall


VS = '''
#version 330
in vec3 in_pos; in vec2 in_uv;
uniform float t;
out vec2 uv;
void main() {
    float c = cos(t), s = sin(t);
    vec3 p = vec3(c * in_pos.x - s * in_pos.z, in_pos.y, s * in_pos.x + c * in_pos.z);
    gl_Position = vec4(p.xy, p.z * 0.5 + 0.5, 1.0);
    uv = in_uv;
}
'''
FS = '''
#version 330
uniform sampler2D tex;
in vec2 uv; out vec4 color;
void main() {
    vec4 a = vec4(0.0);
    for (int i = 0; i < 8; i++) a += texture(tex, uv * (6.0 + 3.1 * float(i)) + 0.13 * float(i));   // minified, no mipmaps: memory-bound sampling
    color = a / 8.0;
}
'''


def render(rng, rate):
    """Game-like frames paced to 60 Hz: 8-40 small draw calls of small textured triangles per frame, one frame at a time.
    Small draws keep every piece of graphics work short, so the GPU can switch between this context and the compute
    contexts (one huge draw call cannot be preempted: Xid 109 CTX SWITCH TIMEOUT)."""
    import moderngl
    import numpy as np
    ctx = moderngl.create_standalone_context(backend='egl')
    ctx.enable(moderngl.BLEND)
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    tex = ctx.texture((4096, 4096), 4, np.random.default_rng(rng.randint(0, 2**31)).integers(0, 255, 4096 * 4096 * 4, dtype=np.uint8).tobytes())
    tex.filter = (moderngl.LINEAR, moderngl.LINEAR); tex.repeat_x = tex.repeat_y = True; tex.use(0); prog['tex'].value = 0
    fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((1920, 1080), 4)])
    fbo.use()
    g = np.random.default_rng(rng.randint(0, 2**31))
    n_tris, per_draw = 200_000, 400
    centre = g.uniform(-1, 1, (n_tris, 1, 3)); size = g.uniform(0.02, 0.12, (n_tris, 1, 1))
    pos = (centre + size * g.uniform(-1, 1, (n_tris, 3, 3))).reshape(-1, 3)        # small triangles
    data = np.concatenate([pos, g.uniform(0, 4, (n_tris * 3, 2))], 1).astype('f4')
    vao = ctx.vertex_array(prog, [(ctx.buffer(data.tobytes()), '3f 2f', 'in_pos', 'in_uv')])
    t = 0.0
    frame = 1.0 / 60.0                                            # display-paced, like a game at 60 Hz
    while True:
        f0 = time.time()
        draws = rng.randint(8, 40)                                # scene complexity varies per frame
        t += 0.02; prog['t'].value = t
        fbo.clear(0.1, 0.1, 0.1, 1.0)
        for d in range(draws):
            vao.render(vertices=per_draw * 3, first=(d * per_draw * 3) % (n_tris * 3 - per_draw * 3))
        ctx.finish(); rate.add(1)                                 # frames
        time.sleep(max(0.0, frame - (time.time() - f0)))         # wait for the next 60 Hz refresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='loader', choices=['loader', 'compute', 'render'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-mib', type=int, default=128)
    ap.add_argument('--log', default=None, help='append the tenant work rate (units/s) every 2 s to this file')
    a = ap.parse_args()
    rng = random.Random(a.seed); rate = Rate(a.log)
    {'loader': lambda: loader(rng, a.max_mib, rate), 'compute': lambda: compute(rng, rate), 'render': lambda: render(rng, rate)}[a.kind]()


if __name__ == '__main__':
    main()
