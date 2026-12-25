"""What the bodies do to the ground in the realistic look (realistic.py): `Traces` keeps a map around them of how low anything has come
(footprints in sand and snow, trodden grass) and of the ripples they raise on water; `Grass` draws blades that bend under that map.

The map is advanced frame by frame through the clip, so a still shows the footprints of every frame before it, whatever was drawn earlier."""
from __future__ import annotations

import numpy as np

from diffneusim.viz import batch as B
from diffneusim.viz.sky import FULLSCREEN_VS

SPAN = 8.0                                    # side of the mapped square [m]
SIZE = 1536                                   # its texels
STEP = 64                                     # it follows the bodies by multiples of this many texels: the coarser levels that are read keep their texels' places on the ground, so a print stays as it is
SLACK = 0.15                                  # how far from its middle the bodies may be, as a share of its side: it stays behind them by that, where their traces are
RIM = 0.05                                    # share of its side over which traces fade out toward its edge
RANGE = 0.30                                  # heights above the ground that the map looks at [m]
MARKS, EVERY = 5, 32                          # maps kept of earlier frames, and how many steps lie between two

# r: lowest height above the ground so far [m]; g, b: ripple height [m] and its rate [m/s]; a: the height now (what the ripples' source needs)
STEP_FS = """#version 330
uniform sampler2D u_old, u_low;              // the map before; depth seen from below, 0 at u_zero
uniform ivec2 u_shift;                       // the window has moved by this many texels
uniform vec4 u_do;                           // recovery [m], time step [s], water depth [m] (0 = none), side of a texel [m]
uniform vec3 u_zero;                         // height at depth 0, height range, height that counts as untouched
out vec4 o;
vec4 old(ivec2 p) {
    ivec2 n = textureSize(u_old, 0);
    return any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, n)) ? vec4(u_zero.z, 0.0, 0.0, u_zero.z) : texelFetch(u_old, p, 0);
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), q = p + u_shift;
    vec4 c = old(q);
    float now = min(u_zero.x + u_zero.y * texelFetch(u_low, p, 0).r, u_zero.z);
    o = vec4(max(min(now, c.r + u_do.x), -0.02), 0.0, 0.0, now);
    if (u_do.z > 0.0) {                      // the shallow-water wave equation; a body that dips in pushes its volume out
        float l = old(q + ivec2(1, 0)).g + old(q - ivec2(1, 0)).g + old(q + ivec2(0, 1)).g + old(q - ivec2(0, 1)).g;
        float d = old(q + ivec2(1, 1)).g + old(q + ivec2(1, -1)).g + old(q + ivec2(-1, 1)).g + old(q + ivec2(-1, -1)).g;
        float lap = (4.0 * l + d - 20.0 * c.g) / (6.0 * u_do.w * u_do.w), wet0 = clamp(u_do.z - c.a, 0.0, u_do.z), wet1 = clamp(u_do.z - now, 0.0, u_do.z);
        float rate = (c.b + u_do.y * 9.81 * u_do.z * lap) * exp(-1.1 * u_do.y);
        vec2 e = min(gl_FragCoord.xy, vec2(textureSize(u_old, 0)) - gl_FragCoord.xy) / 60.0;
        o.g = (c.g + u_do.y * rate + 0.55 * (wet1 - wet0)) * exp(-0.5 * u_do.y) * smoothstep(0.0, 1.0, min(e.x, e.y));
        o.b = rate;
    }
}
"""

TRACES_GLSL = f"""
const float RIM = {RIM};
""" + """
uniform sampler2D u_print;
uniform vec4 u_window;                       // corner of the mapped square, 1 / side, texel [m]
uniform float u_layer;                       // thickness of what gives way: sand, snow, grass, water [m]
vec4 traces(vec2 p, float lod) {
    vec2 uv = (p - u_window.xy) * u_window.z, in_ = min(uv, 1.0 - uv);
    return mix(vec4(u_layer, 0.0, 0.0, u_layer), textureLod(u_print, uv, lod), smoothstep(0.004, RIM, min(in_.x, in_.y)));
}
"""


# What the bodies tread. A foot moves on by its own width between two steps, so near the ground every triangle is drawn with the walls it sweeps on its
# way from the pose before to this one. A ball sweeps as if it slid: its turning does not change its shape, and the arcs on which its points roll, taken
# as straight, would leave ridges across its track. v_cut > 0: not there (a hidden geom, the open half of a person).
RIGID_TREAD_VS = "#version 330" + B.TABLE_GLSL + """
uniform sampler2D u_geoms, u_were;           // batch.geom_table of this pose and of the one before
in vec3 in_pos, in_normal;
in int in_geom;
out vec3 v_now, v_was;
out float v_cut;
vec4 cell(sampler2D t, int k) { return table_cell(t, in_geom, k); }
void main() {
    vec4 p = vec4(in_pos, 1.0), n0 = cell(u_geoms, 4);
    vec3 flesh = n0.w == 1.0 ? 0.011 * normalize(mat3(n0.xyz, cell(u_geoms, 5).xyz, cell(u_geoms, 6).xyz) * in_normal) : vec3(0.0);        // bones tread as feet do
    v_now = (mat4(cell(u_geoms, 0), cell(u_geoms, 1), cell(u_geoms, 2), cell(u_geoms, 3)) * p).xyz + flesh;
    v_was = (mat4(cell(u_were, 0), cell(u_were, 1), cell(u_were, 2), cell(u_were, 3)) * p).xyz + flesh;
    if (cell(u_geoms, 6).w < 0.0) v_was = v_now + cell(u_were, 3).xyz - cell(u_geoms, 3).xyz;
    v_cut = cell(u_geoms, 7).a < 0.999 ? 1.0 : 0.0;
}
"""
SKIN_TREAD_VS = """#version 330
layout(std140) uniform Bones { vec4 u_bone[159]; };       // person.PERSON_VS
layout(std140) uniform Before { vec4 u_was[159]; };
uniform float u_cut;
in vec3 in_x;
in uvec4 in_bone;
in vec4 in_weight;
out vec3 v_now, v_was;
out float v_cut;
void main() {
    vec4 q = vec4(in_x, 1.0);
    v_now = v_was = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        int b = 3 * int(in_bone[i]);
        v_now += in_weight[i] * vec3(dot(u_bone[b], q), dot(u_bone[b + 1], q), dot(u_bone[b + 2], q));
        v_was += in_weight[i] * vec3(dot(u_was[b], q), dot(u_was[b + 1], q), dot(u_was[b + 2], q));
    }
    v_cut = in_x.y * u_cut;
}
"""
TREAD_GS = """#version 330
layout(triangles) in;
layout(triangle_strip, max_vertices = 15) out;
uniform mat4 u_cam;
uniform float u_high;                        // what stays above this height leaves no trace
in vec3 v_now[], v_was[];
in float v_cut[];
out float g_cut;
void put(vec3 p, int i) { g_cut = v_cut[i]; gl_Position = u_cam * vec4(p, 1.0); EmitVertex(); }
void main() {
    vec3 a = min(v_now[0], v_was[0]), b = min(v_now[1], v_was[1]), c = min(v_now[2], v_was[2]), way = v_now[0] - v_was[0];
    if (min(min(a.z, b.z), c.z) > u_high || min(min(v_cut[0], v_cut[1]), v_cut[2]) > 0.0) return;
    for (int i = 0; i < 3; ++i) put(v_now[i], i);
    EndPrimitive();
    if (dot(way, way) > 0.25) return;        // half a metre in one step is a jump in the record
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        put(v_was[i], i); put(v_now[i], i); put(v_was[j], j); put(v_now[j], j);
        EndPrimitive();
    }
}
"""
TREAD_FS = "#version 330\nin float g_cut;\nvoid main() { if (g_cut > 0.0) discard; }\n"
KEEP_FS = "#version 330\nuniform sampler2D u_old;\nout vec4 o;\nvoid main() { o = texelFetch(u_old, ivec2(gl_FragCoord.xy), 0); }\n"


class Traces:
    """`advance(frame, ...)` brings the map to a frame, step by step from the latest one at hand before it: the present map, or one of the few kept
    on the way, so that a step back does not begin at the clip's start again."""

    def __init__(self, ctx, layer: float, recover: float = 0.0, water: bool = False):
        self.ctx, self.layer, self.recover, self.water = ctx, float(layer), float(recover), water
        self.low = ctx.depth_texture((SIZE, SIZE))
        self.low.compare_func = ""
        self.low_fbo = ctx.framebuffer(depth_attachment=self.low)
        self.maps = [ctx.texture((SIZE, SIZE), 4, dtype="f4") for _ in range(2)]
        self.fbos = [ctx.framebuffer(color_attachments=[t]) for t in self.maps]
        for t in self.maps:
            t.repeat_x = t.repeat_y = False
        self.prog = ctx.program(vertex_shader=FULLSCREEN_VS.strip(), fragment_shader=STEP_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.keep = ctx.vertex_array(ctx.program(vertex_shader=FULLSCREEN_VS.strip(), fragment_shader=KEEP_FS), [])
        self.texel = SPAN / SIZE
        self.at, self.corner, self.key, self.who = None, None, None, None
        self.marks = [None] * MARKS                                             # [frame, corner, texture, framebuffer]

    @property
    def map(self):
        return self.maps[0]

    def _reset(self) -> None:
        self.fbos[0].use()
        self.ctx.clear(self.layer, 0.0, 0.0, self.layer)
        self.corner = None

    def _copy(self, source, target) -> None:
        source.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        source.use(0)
        target.use()
        self.keep.render(self.ctx.TRIANGLES, vertices=3)

    def _mark(self, f: int, every: int) -> None:
        """Keep the map of frame f, the first one drawn of a stretch of `every` frames. Stretch n takes the place of the last one whose number holds
        the factor 2 as often: near f every stretch has its map, further back every second, fourth, ..."""
        n = f // every
        i = min((n & -n).bit_length(), MARKS) - 1
        if self.marks[i] is None:
            t = self.ctx.texture((SIZE, SIZE), 4 if self.water else 1, dtype="f2")
            self.marks[i] = [0, None, t, self.ctx.framebuffer(color_attachments=[t])]
        self.marks[i][:2] = f, self.corner.copy()
        self._copy(self.maps[0], self.marks[i][3])

    def _start(self, frame: int, dt: float, center_of) -> tuple:
        """(frame of the map that is loaded now or None for an empty one, frames to draw from there on to `frame`)."""
        stride = max(1, int(round(0.02 / dt))) if dt > 0.0 and not self.water else 1
        lasts = 4.0 if self.water else self.layer / self.recover if self.recover else np.inf        # [s] ripples have died down by then, grass stands again
        first = max(0, frame - int(lasts / dt)) if dt > 0.0 and lasts < np.inf else 0
        have = [(-1, None)] + [(self.at, None)] * (self.at is not None) + [(m[0], m) for m in self.marks if m is not None and m[1] is not None]
        at, mark = max((x for x in have if x[0] <= frame), key=lambda x: x[0])
        if frame - at > EVERY * stride:                                         # a long way: no trace from beyond this distance is in the square now
            way = np.arange(first, frame, stride)
            far = np.abs(center_of(way) - center_of(frame)).max(axis=1) > 1.3 * SPAN
            first = int(way[far][-1]) + 1 if far.any() else first
        if at < first:
            self._reset()
            return None, list(range(frame, first - 1, -stride))[::-1]
        frames = list(range(frame, at, -stride))[::-1]
        if mark is None:
            return at, frames
        self._copy(mark[2], self.fbos[0])
        self.corner = mark[1].copy()
        return at, [at] + frames                                                # once more what trod at the mark: the sweep goes on from there

    def advance(self, frame: int, dt: float, floor_z: float, center_of, draw, key=None, who=None) -> None:
        """`center_of(f)` is the bodies' middle (x, y) at frame f, or (F, 2) for an array of frames; `draw(f, matrix, swept)` draws them with that
        world-to-clip matrix, `swept`: with the way they came since the draw before. `key`: a value that changes when the poses of `frame` did (a live
        simulation writes them in place): one more step then. `who`: a value that changes when others tread, whose traces then replace the ones so far."""
        frame, every = int(frame), EVERY * (max(1, int(round(0.02 / dt))) if dt > 0.0 and not self.water else 1)
        if who != self.who:
            self.at = None
            for m in self.marks:
                if m is not None:
                    m[1] = None
        stays = frame == self.at
        last, frames = (frame - 1, [] if key == self.key else [frame]) if stays else self._start(frame, dt, center_of)
        for f in frames:
            self._step(f, dt * (1 if last is None else f - last), floor_z, center_of(f), draw, not self.water and last is not None and f > last)
            if last is not None and f // every > last // every and not stays:
                self._mark(f, every)
            last = f
        self.at, self.key, self.who = frame, key, who
        if frames:
            self.maps[0].build_mipmaps()
            self.maps[0].filter = (self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR)

    def _step(self, f: int, dt: float, floor_z: float, center, draw, swept: bool) -> None:
        ctx, s = self.ctx, self.texel
        if not np.isfinite(center).all():                                       # nobody is anywhere (a simulation that blew up): the square stays
            center = np.zeros(2) if self.corner is None else self.corner * s + 0.5 * SPAN
        middle = (np.asarray(center, float)[:2] - 0.5 * SPAN) / (STEP * s)      # the corner that has the bodies in the middle, in steps
        was, slack = np.floor(middle).astype(int) * STEP if self.corner is None else self.corner, SLACK * SPAN / (STEP * s)
        self.corner = np.clip(was, np.ceil(middle - slack).astype(int) * STEP, np.floor(middle + slack).astype(int) * STEP)
        shift = self.corner - was
        lo = self.corner * s
        z0, depth = floor_z - 0.05, 0.05 + RANGE
        m = np.array([[2 / SPAN, 0, 0, -2 * lo[0] / SPAN - 1], [0, 2 / SPAN, 0, -2 * lo[1] / SPAN - 1], [0, 0, 2 / depth, -2 * z0 / depth - 1], [0, 0, 0, 1]])
        self.low_fbo.use()
        ctx.clear(depth=1.0)
        ctx.enable(ctx.DEPTH_TEST)
        draw(f, m, swept)
        ctx.disable(ctx.DEPTH_TEST)
        wave = np.sqrt(9.81 * self.layer) if self.water else 0.0
        n = max(1, int(np.ceil(dt * wave / (0.6 * s))))                          # the explicit scheme's step limit
        for i in range(n):
            self.fbos[1].use()
            self.maps[0].filter = (ctx.NEAREST, ctx.NEAREST)
            self.maps[0].use(0)
            self.low.use(1)
            p = self.prog
            p["u_old"].value, p["u_low"].value, p["u_shift"].value = 0, 1, tuple(int(x) for x in (shift if i == 0 else (0, 0)))
            p["u_do"].value = (self.recover * dt / n, dt / n, self.layer if self.water else 0.0, s)
            p["u_zero"].value = (-0.05, depth, self.layer)
            self.vao.render(ctx.TRIANGLES, vertices=3)
            self.maps.reverse()
            self.fbos.reverse()

    @property
    def window(self) -> tuple:
        lo = self.corner * self.texel
        return float(lo[0]), float(lo[1]), 1.0 / SPAN, self.texel


# Blades stand where the camera looks, one to a cell: the finest cells where a pixel shows little of the lawn, and with every doubling of that, cells twice as wide.
CELL, FULL, LEVELS, TILE = 0.0085, 0.010, 6, 32          # finest cell [m]; the edge of the square of lawn behind a pixel up to which the finest stand [m]; sizes of cells; cells along a tile
TALL = 1.5                                                # blades end where the tallest would be fewer pixels high than this; from there on the ground shows the lawn as a whole
MOVED = 0.01                                              # a camera that has turned by less [rad], or gone less than three times as far [m], keeps its tiles
GRASS_VS_HEAD = """
in vec3 in_tile;                             // the first cell of a tile, in cells of its level; the level
uniform float u_blade;                       // blade height [m]
out vec3 v_pos, v_normal, v_light;           // v_light: ambient, sky, key at the root
out vec4 v_blade;                            // height along the blade 0..1, hue, places.LAWN_GROUND's share of the lawn as a whole, dryness
"""
LAWNED_GLSL = f"""
const float CELL = {CELL}, FULL = {FULL};
const int TILE = {TILE};
const float TALL = {TALL};
""" + """
vec3 lawned(vec2 p) {                        // the share of a lawn as a whole in what one sees: beyond the finest cells, and where a blade is finer than a pixel; the latter alone; the edge of the square of lawn behind a pixel, in FULL
    vec3 d = u_eye.xyz - vec3(p, u_floor.x);
    float far = length(d), wide = 2.0 * far * u_unproj.y * u_screen.y, edge = wide * sqrt(far / max(d.z, 0.02 * far)) / FULL, fine = smoothstep(0.004, 0.009, wide);
    return vec3(max(smoothstep(0.70, 0.98, edge), fine), fine, edge);
}
"""
GRASS_VS = LAWNED_GLSL + """
void main() {
    int level = int(in_tile.z), i = gl_VertexID / 8;
    ivec2 at = ivec2(in_tile.xy) + ivec2(i % TILE, i / TILE);
    float cell = CELL * exp2(in_tile.z), wide = 0.0040 * pow(1.5, in_tile.z);
    vec3 r = hash3(ivec3(at, 11 + level)), q = hash3(ivec3(at, 71 + level));
    vec2 root = (vec2(at) + (r.xy - 0.5) * 1.6) * cell;
    vec3 whole = lawned(root);
    float edge = whole.z * exp2(-in_tile.z), here = (1.0 - smoothstep(0.70, 0.98, edge)) * (level > 0 ? max(smoothstep(0.35, 0.49, edge), level == 1 ? whole.y : 0.0) : 1.0 - whole.y);
    float grown = clamp((1.15 * here - fract(q.z * 7.7 + r.x)) / 0.15, 0.0, 1.0);             // the finer blades go down one by one as the next ones come up
    vec4 foot = u_vp * vec4(root, u_floor.x, 1.0);
    grown *= smoothstep(TALL, 2.0 * TALL, u_blade / (2.0 * length(u_eye.xyz - vec3(root, u_floor.x)) * u_unproj.y * u_screen.y));
    if (grown <= 0.0 || any(greaterThan(abs(foot.xy), foot.w + 3.0 * u_blade / u_unproj.xy)) || lawn(root) < q.z) {       // also what no part of shows in the picture
        v_pos = v_normal = v_light = vec3(0.0);
        v_blade = vec4(0.0);
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float tuft = fbm(root * 2.3, 3), tall = u_blade * (0.55 + 0.75 * r.z) * (0.62 + 0.75 * tuft) * grown;
    float a = 6.2831853 * q.x, lean = 0.35 + 0.75 * q.y * q.y;
    vec2 dir = combed(vec2(cos(a), sin(a)), root);
    // trodden: the tip may not stand higher than the body has come; the blade lies away from the foot
    vec4 t = traces(root, 0.0);
    float press = clamp(1.0 - t.r / max(tall, 1e-3), 0.0, 1.0);
    if (press > 0.0) {
        vec2 g = vec2(traces(root + vec2(0.02, 0.0), 2.0).r - traces(root - vec2(0.02, 0.0), 2.0).r, traces(root + vec2(0.0, 0.02), 2.0).r - traces(root - vec2(0.0, 0.02), 2.0).r);
        dir = normalize(mix(dir, g / max(length(g), 1e-4), 0.7) + 1e-4);
    }
    float gust = (vnoise(root * 0.55 - vec2(1.3, 0.4) * u_eye.w) - 0.5) * 0.9 + 0.10 * sin(u_eye.w * 5.0 + 6.28 * r.x + root.x * 3.0);
    vec2 bend = dir * lean * tall * 0.75 + vec2(0.9, 0.35) * gust * tall * 0.55 * (1.0 - press);
    float up = mix(tall, max(t.r, 0.003), press), k = float(gl_VertexID / 2 % 4) / 3.0, side = float(gl_VertexID & 1) * 2.0 - 1.0;
    bend *= mix(1.0, 1.6, press);
    vec3 p0 = vec3(root, u_floor.x - 0.002), tip = p0 + vec3(bend, up), mid = p0 + vec3(0.25 * bend, 0.62 * up);
    vec3 p = mix(mix(p0, mid, k), mix(mid, tip, k), k), along = normalize(mix(mid - p0, tip - mid, k) + vec3(0.0, 0.0, 1e-5));
    vec3 view = u_eye.xyz - p;
    float far = length(view), pixel = 2.0 * far * u_unproj.y * u_screen.y;
    vec3 across = normalize(mix(cross(along, vec3(dir, 0.0)), cross(along, view / far), 0.55) + 1e-5);
    float w = max(wide * (0.7 + 0.6 * r.x), 0.9 * pixel) * (1.0 - k * k * 0.85) * 0.5;
    v_pos = p + across * side * w;
    vec3 n = normalize(cross(across, along));
    n = dot(n, view) < 0.0 ? -n : n;
    v_normal = normalize(n + across * side * 0.55 + vec3(0.0, 0.0, 1.1));
    v_blade = vec4(k, mix(r.y, 0.5, 0.22 * in_tile.z), whole.x, smoothstep(0.52, 0.8, fbm(root * 0.9 + 31.0, 3)));
    v_light = light_at(vec3(root, u_floor.x + 0.4 * up), foot);
    gl_Position = u_vp * vec4(v_pos, 1.0);
}
"""
TURF_GLSL = LAWNED_GLSL + """
float seen(vec3 V) { return 0.80 - 0.26 * V.z; }             // the height along the blades that one sees most of from a direction
float whole_lawn(vec3 V) { return 1.15 - 0.42 * V.z; }       // a lawn as a whole against one blade there: the steeper one looks, the more shade between the blades one sees; fitted to pictures of the blades
vec3 turf(vec3 c, vec3 N, vec3 V, float k, vec3 vis, float whole) {      // light from a blade: its colour, the place along it 0..1, the light that reaches its root; whole 1: from a lawn, whose blades face all ways
    vec3 L = u_key.xyz, H = normalize(V + L);
    float deep = mix(exp(-25.0 * BLADE), 1.0, smoothstep(0.0, 0.85, k)), wrap = mix(0.40, 0.56, whole), nl = clamp((dot(N, L) + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
    float through = pow(clamp(dot(-V, L), 0.0, 1.0), 3.0) * 1.2 + 0.35;                       // light coming through the blade, yellower
    vec3 key = u_key_rgb.rgb * vis.z * deep;
    vec3 light = c / PI * (nl * key + vec3(1.25, 1.15, 0.35) * through * 0.5 * key) + c * sky_diffuse(N) * vis.y * mix(exp(-17.5 * BLADE), 1.0, k);         // the taller the blades, the less light comes down to their roots
    float a = mix(0.45, 0.75, whole), nv = clamp(dot(N, V), 0.05, 1.0), up = mix(max(dot(N, L), 0.0), nl, whole);
    light += fresnel(0.04, clamp(dot(L, H), 0.0, 1.0)) * ggx(clamp(dot(N, H), 0.0, 1.0), max(up, 0.02), nv, a) * up * key;
    return light + 0.05 * glossy(reflect(-V, N), 0.6) * vis.y * deep * pow(1.0 - nv, 2.0);
}
"""
GRASS_FS = """
in vec3 v_pos, v_normal, v_light;
in vec4 v_blade;
out vec4 o;
void main() {
    float own = length(u_eye.xyz - v_pos), wide = 2.0 * own * u_unproj.y * u_screen.y, plain = smoothstep(0.0015, 0.0050, wide);          // where a pixel is as wide as a blade, it shows the lawn's mean, not one blade's shading
    vec3 V = (u_eye.xyz - v_pos) / own, c = blade_color(v_blade.y, v_blade.w, v_pos.xy, vec2(max(0.01, wide))) * mix(0.71 + 0.5 * v_blade.x, 0.98, plain);
    vec3 light = turf(c, normalize(v_normal), V, mix(v_blade.x, seen(V) + 0.5 * v_blade.x - 0.25, v_blade.z), v_light, plain) * mix(1.0, whole_lawn(V), v_blade.z);         // the few on a plain ground are as bright as it
    o = vec4(hazed(light, v_pos), 1.0);
}
"""


def sides_of(vp: np.ndarray) -> np.ndarray:
    """(4, 4) the planes through a camera and the edges of its picture, their normals inward and of length 1. `vp`: world -> clip space."""
    sides = np.array([vp[3] + s * vp[i] for i in (0, 1) for s in (1.0, -1.0)])
    return sides / np.linalg.norm(sides[:, :3], axis=1, keepdims=True)


class Grass:
    """Blades on a lawn, drawn in square tiles: those that a camera sees, the nearest first. So their number goes with the pixels that show a lawn near by."""

    def __init__(self, ctx, prog, blade: float):
        self.ctx, self.blade, self.n, self.were = ctx, blade, 0, None     # tiles; the camera they were chosen for
        prog["u_blade"].value = blade
        strip = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5], [4, 5, 6], [6, 5, 7]])
        self.prog, self.ibo = prog, ctx.buffer((8 * np.arange(TILE * TILE)[:, None, None] + strip).astype("u2").tobytes())
        self._room(1024)

    def _room(self, n: int) -> None:
        self.vbo = self.ctx.buffer(reserve=12 * n, dynamic=True)
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, "3f/i", "in_tile")], self.ibo, index_element_size=2)

    def seen(self, vp: np.ndarray, eye: np.ndarray, pixel: float, floor: float) -> np.ndarray:
        """(N, 3) the tiles that a camera sees, as in_tile, from near to far, with a margin for one that moves by less than MOVED."""
        up, sides = max(eye[2] - floor, 0.0), sides_of(vp)
        reach = lambda edge: max(np.cbrt(up * (edge / pixel) ** 2), edge / pixel / 50.0 ** 0.5)       # how far off the square of lawn behind a pixel has this edge: LAWNED_GLSL the other way round
        ray = np.linalg.inv(vp) @ np.stack([*(x.ravel() for x in np.meshgrid(*[np.linspace(-1.0, 1.0, 7)] * 2)), np.zeros(49), np.ones(49)])
        ray = (ray[:3] / ray[3]).T - eye                                 # over the picture
        flat = np.linalg.norm(ray[:, :2], axis=1)
        down = np.where(ray[:, 2] < 0.0, flat * up / np.maximum(-ray[:, 2], 1e-9), np.inf)            # how far from the camera's foot it meets the lawn
        out = []
        for level in range(LEVELS):
            size, far = CELL * TILE * 2.0 ** level, min(reach(0.98 * FULL * 2.0 ** level), self.blade / (TALL * pixel))
            near = 0.0 if level == 0 else reach(0.35 * FULL * 2.0 ** level) if level > 1 else min(reach(0.70 * FULL), 0.004 / pixel)
            ends = eye[:2] + ray[:, :2] * (np.minimum(down, far) / np.maximum(flat, 1e-9))[:, None]
            lo, hi = np.floor(ends.min(axis=0) / size - 1.0), np.ceil(ends.max(axis=0) / size + 1.0)
            at = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"), axis=-1).reshape(-1, 2)
            mid, r = np.column_stack([(at + 0.5) * size, np.full(len(at), floor)]), 0.75 * size + 2.0 * self.blade + 5.0 * MOVED
            away = np.linalg.norm(mid - eye, axis=1)
            keep = (away < far + r) & (away > near - r) & (mid @ sides[:, :3].T + sides[:, 3] > -(r + 2.0 * MOVED * away)[:, None]).all(axis=1)
            out.append(np.column_stack([away, at * TILE, np.full(len(at), level)])[keep])
        out = np.concatenate(out)
        return out[np.argsort(out[:, 0]), 1:].astype("f4")

    def draw(self, vp: np.ndarray, eye: np.ndarray, pixel: float, floor: float) -> None:
        """`vp`: world -> clip space; `pixel`: the width of a pixel one metre away; `floor`: the height the blades stand on."""
        now = np.array([*sides_of(vp)[:, :3].ravel(), *(eye / 3.0), floor, np.log(pixel)])
        if self.were is None or np.abs(now - self.were).max() > MOVED:                                # not for each of a picture's renders
            tiles, self.were = self.seen(vp, eye, pixel, floor), now
            self.n = len(tiles)
            if 12 * self.n > self.vbo.size:
                self.vao.release()
                self.vbo.release()
                self._room(2 * self.n)
            self.vbo.orphan()
            self.vbo.write(tiles.tobytes())
        if self.n:
            self.vao.render(self.ctx.TRIANGLES, instances=self.n)
