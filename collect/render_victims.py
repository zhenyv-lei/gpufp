"""Rendering victims (OpenGL through EGL, offscreen). One work unit = one frame. cfg = vertical resolution (16:9).

  render_game      game-like: 8-40 small draw calls of textured triangles per frame, paced to 60 Hz
  render_raymarch  full-screen fragment shader ray-marching a signed-distance scene; uncapped frame rate
  render_particles 1 M point sprites with additive blending, drawn in 50 k-point batches; uncapped frame rate

Graphics contexts are not MPS clients: on a probe (MPS) session they time-slice with the attacker's kernels.
Draw calls are kept short so the GPU can switch contexts (a single huge draw cannot be preempted: Xid 109).
"""
import time

import numpy as np

GAME_VS = '''
#version 330
in vec3 in_pos; in vec2 in_uv; uniform float t; out vec2 uv;
void main() {
    float c = cos(t), s = sin(t);
    vec3 p = vec3(c * in_pos.x - s * in_pos.z, in_pos.y, s * in_pos.x + c * in_pos.z);
    gl_Position = vec4(p.xy, p.z * 0.5 + 0.5, 1.0); uv = in_uv;
}
'''
GAME_FS = '''
#version 330
uniform sampler2D tex; in vec2 uv; out vec4 color;
void main() {
    vec4 a = vec4(0.0);
    for (int i = 0; i < 8; i++) a += texture(tex, uv * (6.0 + 3.1 * float(i)) + 0.13 * float(i));
    color = a / 8.0;
}
'''
QUAD_VS = '''
#version 330
in vec2 in_pos; out vec2 p;
void main() { p = in_pos; gl_Position = vec4(in_pos, 0.0, 1.0); }
'''
RAY_FS = '''
#version 330
uniform float t; uniform vec2 res; in vec2 p; out vec4 color;
float sdf(vec3 q) {
    vec3 r = mod(q + 2.0, 4.0) - 2.0;
    return min(length(r) - 0.8 - 0.1 * sin(3.0 * q.x + t), q.y + 1.5);
}
void main() {
    vec3 ro = vec3(0.0, 0.5, t), rd = normalize(vec3(p * vec2(res.x / res.y, 1.0), 1.5));
    float d = 0.0; int i;
    for (i = 0; i < 64; i++) { float h = sdf(ro + rd * d); if (h < 0.001 || d > 40.0) break; d += h; }
    vec3 pos = ro + rd * d, e = vec3(0.001, 0.0, 0.0);
    vec3 n = normalize(vec3(sdf(pos + e.xyy) - sdf(pos - e.xyy), sdf(pos + e.yxy) - sdf(pos - e.yxy), sdf(pos + e.yyx) - sdf(pos - e.yyx)));
    color = vec4(vec3(0.5 + 0.5 * n.y) * exp(-0.05 * d), 1.0);
}
'''
PART_VS = '''
#version 330
in vec3 in_pos; uniform float t; out float b;
void main() {
    vec3 q = in_pos; float a = t * (0.2 + 0.8 * fract(q.z * 13.0));
    gl_Position = vec4(q.x * cos(a) - q.y * sin(a), q.x * sin(a) + q.y * cos(a), 0.0, 1.0);
    gl_PointSize = 2.0 + 6.0 * fract(q.z * 7.0); b = 0.02 + 0.05 * fract(q.z * 3.0);
}
'''
PART_FS = '''
#version 330
in float b; out vec4 color;
void main() { vec2 c = gl_PointCoord - 0.5; color = vec4(vec3(b * (1.0 - 4.0 * dot(c, c))), 1.0); }
'''


def build_render(cls, cfg):
    """Returns (step, info); info['_sync'] is the per-group synchronisation (ctx.finish)."""
    import moderngl
    h = int(cfg); w = h * 16 // 9
    ctx = moderngl.create_standalone_context(backend='egl')
    fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h), 4)]); fbo.use()
    g = np.random.default_rng(0)
    state = {'t': 0.0}
    if cls == 'render_game':
        ctx.enable(moderngl.BLEND)
        prog = ctx.program(vertex_shader=GAME_VS, fragment_shader=GAME_FS)
        tex = ctx.texture((4096, 4096), 4, g.integers(0, 255, 4096 * 4096 * 4, dtype=np.uint8).tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR); tex.repeat_x = tex.repeat_y = True; tex.use(0); prog['tex'].value = 0
        n_tris, per_draw = 200_000, 400
        centre = g.uniform(-1, 1, (n_tris, 1, 3)); size = g.uniform(0.02, 0.12, (n_tris, 1, 1))
        pos = (centre + size * g.uniform(-1, 1, (n_tris, 3, 3))).reshape(-1, 3)
        vao = ctx.vertex_array(prog, [(ctx.buffer(np.concatenate([pos, g.uniform(0, 4, (n_tris * 3, 2))], 1).astype('f4').tobytes()), '3f 2f', 'in_pos', 'in_uv')])
        rng = np.random.default_rng(1)

        def step():
            f0 = time.time(); state['t'] += 0.02; prog['t'].value = state['t']
            fbo.clear(0.1, 0.1, 0.1, 1.0)
            for d in range(int(rng.integers(8, 41))):
                vao.render(vertices=per_draw * 3, first=(d * per_draw * 3) % (n_tris * 3 - per_draw * 3))
            ctx.finish(); time.sleep(max(0.0, 1 / 60 - (time.time() - f0)))
        info = {'api': 'opengl-egl', 'res': [w, h], 'paced_hz': 60}
    elif cls == 'render_raymarch':
        prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=RAY_FS); prog['res'].value = (w, h)
        quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], dtype='f4')
        vao = ctx.vertex_array(prog, [(ctx.buffer(quad.tobytes()), '2f', 'in_pos')])

        def step():
            state['t'] += 0.03; prog['t'].value = state['t']; vao.render()
        info = {'api': 'opengl-egl', 'res': [w, h], 'paced_hz': None}
    elif cls == 'render_particles':
        ctx.enable(moderngl.BLEND); ctx.blend_func = moderngl.ONE, moderngl.ONE; ctx.enable(moderngl.PROGRAM_POINT_SIZE)
        prog = ctx.program(vertex_shader=PART_VS, fragment_shader=PART_FS)
        n, per_draw = 1_000_000, 50_000
        vao = ctx.vertex_array(prog, [(ctx.buffer(np.concatenate([g.uniform(-1, 1, (n, 2)), g.uniform(0, 1, (n, 1))], 1).astype('f4').tobytes()), '3f', 'in_pos')])

        def step():
            state['t'] += 0.02; prog['t'].value = state['t']; fbo.clear(0.0, 0.0, 0.0, 1.0)
            for first in range(0, n, per_draw):
                vao.render(mode=moderngl.POINTS, vertices=per_draw, first=first)
        info = {'api': 'opengl-egl', 'res': [w, h], 'paced_hz': None}
    else:
        raise SystemExit(f'unknown render class {cls}')
    info['_sync'] = ctx.finish
    return step, info
