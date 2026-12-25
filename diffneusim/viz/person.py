"""The person of the realistic look on the GPU: the dressed surface of skin.py moved by its bones, with the hair of hair.py, and how skin, cloth, shoes and
eyes take the light.

Skin, diffuse: light enters, wanders and leaves a few millimetres away, red light the farthest. `scatter_table` integrates the dipole of Jensen et al.
2001, with the transport coefficients that Weyrich et al. 2006 measured on faces, over spheres of many curvatures; the shader looks up the angle to the
light and the curvature (a table over these two is the idea of Penner and Borshukov 2011). Thin parts let light through by the two-flux slab formula.
Skin, gloss: the roughness and strength Weyrich et al. measured, region by region, shared out over two lobes as in Jimenez and von der Pahlen, "Next-
Generation Character Rendering" (GDC 2013). `RELIEF_FS` holds the lines and pores; what of them is finer than a pixel widens the highlight instead.
Eyes: a tear film over a ball with a cornea, and an iris seen through it by refraction; the sizes are those of a textbook eye.
Adapted from Filament (Apache-2.0): the fuzz lobe of cloth and of the down on skin, widened highlights and specular occlusion (see NOTICE). The
skin's picture in human.npz is computed, or a file of the user's; the brows' is CC0 (NOTICE)."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from diffneusim.viz import batch as B
from diffneusim.viz import clothes as C
from diffneusim.viz import eyewear as E
from diffneusim.viz import hair as H
from diffneusim.viz import skin as S
from diffneusim.viz.dnrec_io import drawn_routes, route_at_zero
from diffneusim.viz.sky import FULLSCREEN_VS, MATH_GLSL

UNIT = dict(u_scatter=15, u_skin=16, u_relief=17)      # texture units
COARSE = "shadow", "tiles", "tread"                           # what is drawn with the coarse triangles: shadow maps and the map of the ground
SHIRT, SHORTS = (0.46, 0.49, 0.53), (0.060, 0.072, 0.100)                     # albedo of the clothes; a clip's tint colours the shirt

# Weyrich et al. 2006, "Analysis of human faces using a measurement-based skin reflectance model", table 1, cheek: transport coefficient sigma_tr [1/mm] per
# colour; the index of refraction they use. REFLECT is what skin sends back in all, as in human.npz' picture.
FADE, REFLECT, ETA = np.array([0.5572, 0.9751, 1.5494]), np.array([0.54, 0.305, 0.223]), 1.38
FUZZ = 0.45                                                                   # roughness of the cloth's fuzz lobe
ANGLES, BENDS, SHARPEST = 64, 32, 500.0                                       # the table's size; the largest curvature in it [1/m]
RELIEF, TILE = 1024, 32.0                                                     # pixels and millimetres of the tile with the skin's lines and pores


def medium() -> tuple[np.ndarray, np.ndarray]:
    """Reduced scattering and absorption [1/mm] per colour of a medium with the transport coefficient FADE that reflects REFLECT: the closed form of the
    dipole's total reflectance (Jensen et al. 2001), solved for the albedo by halving."""
    fdr = -1.440 / ETA ** 2 + 0.710 / ETA + 0.668 + 0.0636 * ETA
    A, lo, hi = (1.0 + fdr) / (1.0 - fdr), np.zeros(3), np.ones(3)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        k = np.sqrt(3.0 * (1.0 - mid))
        less = 0.5 * mid * (1.0 + np.exp(-4.0 / 3.0 * A * k)) * np.exp(-k) < REFLECT
        lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
    total = FADE / np.sqrt(3.0 * (1.0 - lo))
    return lo * total, (1.0 - lo) * total


def dipole(r: np.ndarray) -> np.ndarray:
    """(..., 3) R_d(r) [1/mm^2] of their equation 4 at r [mm]. The printed second term has one 1 / sigma_t' too many: without it the integral over the
    plane is their closed form for the total reflectance."""
    scatter, absorb = medium()
    t = scatter + absorb
    D, fdr = 1.0 / (3.0 * t), -1.440 / ETA ** 2 + 0.710 / ETA + 0.668 + 0.0636 * ETA
    zr = 1.0 / t
    zv = zr + 4.0 * D * (1.0 + fdr) / (1.0 - fdr)
    out = 0.0
    for z in (zr, zv):
        d = np.sqrt(np.asarray(r, float)[..., None] ** 2 + z * z)
        out = out + z * (FADE * d + 1.0) * np.exp(-FADE * d) / d ** 3
    return scatter / t / (4.0 * np.pi) * out


def scatter_table() -> np.ndarray:
    """(BENDS + 1, ANGLES + 2, 3) float32. Row i: a ball of curvature SHARPEST (i / (BENDS - 1))^2; column j: the light leaving it where the light comes
    from the angle with cosine -1 ... 1, as a share of what falls on a surface facing it; the last two columns: what is left of a sky's light that varies
    over the ball like the first and second spherical harmonics. Last row: how much light the cloth's fuzz sends back, over n.v."""
    out = np.zeros((BENDS + 1, ANGLES + 2, 3), "f4")
    c = np.linspace(-1.0, 1.0, ANGLES)
    out[0, :ANGLES], out[0, ANGLES:] = np.maximum(c, 0.0)[:, None], 1.0
    for i in range(1, BENDS):
        ball = 1000.0 / (SHARPEST * (i / (BENDS - 1)) ** 2)                   # radius [mm]
        r = np.geomspace(1e-3, 60.0, 400)                                     # straight distance through the ball: an area element of the sphere is 2 pi r dr
        r = r[r < 2.0 * ball]
        w = dipole(r) * (r * np.gradient(r))[:, None]
        w /= w.sum(axis=0)
        a = np.clip(1.0 - r * r / (2.0 * ball * ball), -1.0, 1.0)             # cosine of the angle between the two normals
        p, q = a[:, None] * c, np.maximum(np.sqrt(1.0 - a * a)[:, None] * np.sqrt(1.0 - c * c), 1e-12)
        turn = np.arccos(np.clip(-p / q, -1.0, 1.0))
        ring = (p * turn + q * np.sin(turn)) / np.pi                          # the clamped cosine averaged round the ring at that distance
        out[i, :ANGLES], out[i, ANGLES], out[i, ANGLES + 1] = ring.T @ w, a @ w, (1.5 * a * a - 0.5) @ w
    nv, u, phi = np.linspace(0.01, 1.0, ANGLES)[:, None, None], ((np.arange(32) + 0.5) / 32)[None, :, None], (2.0 * np.pi * (np.arange(32) + 0.5) / 32)[None, None, :]
    s, sv = np.sqrt(1.0 - u * u), np.sqrt(1.0 - nv * nv)
    lh = np.sqrt(np.maximum(2.0 + 2.0 * (s * np.cos(phi) * sv + u * nv), 1e-9))
    nh, k = (u + nv) / lh, 1.0 / (FUZZ * FUZZ)
    lobe = (2.0 + k) * np.maximum(1.0 - nh * nh, 0.0078125) ** (0.5 * k) / (2.0 * np.pi) / (4.0 * (u + nv - u * nv))
    out[BENDS, :ANGLES] = (2.0 * np.pi * (lobe * u).mean(axis=(1, 2)))[:, None]
    return out


def _glsl(v) -> str:
    return "vec3(" + ", ".join(f"{float(x):.6f}" for x in v) + ")"


# ---------------------------------------------------------------------- shaders; the caller puts the frame block, the light and the shadows in front
RELIEF_FS = "#version 330\n" + MATH_GLSL + f"const float TILE = {TILE}, SIZE = {RELIEF}.0;" + """
uniform int u_kind;                          // 0: the net of fine lines that covers a body, 1: a face, with its pores
out vec4 o;                                  // slope along x and y, its square, cavity; the mean over a wide area keeps the square, so what is not resolved is known
vec4 cells(vec2 p, int n, int seed) {        // points jittered on an n x n lattice that repeats: distances to the nearest two [mm], the nearest one's chances
    vec2 q = p / TILE * float(n), at;
    ivec2 c = ivec2(floor(q));
    vec4 best = vec4(9.0, 9.0, 0.0, 0.0);
    for (int i = 0; i < 9; ++i) {
        ivec2 k = c + ivec2(i % 3 - 1, i / 3 - 1);
        vec3 h = hash3(ivec3((k + 4 * n) % n, seed)), g = hash3(ivec3((k + 4 * n) % n, seed + 50));
        float d = length(vec2(k) + 0.08 + 0.84 * h.xy - q);
        best = d < best.x ? vec4(d, best.x, h.z, g.x) : vec4(best.x, min(best.y, d), best.zw);
    }
    return vec4(best.xy * TILE / float(n), best.zw);
}
float height(vec2 p) {                       // [mm]
    vec4 a = cells(p, 34, 1), b = cells(p, 73, 2);
    float net = 0.034 * exp(-pow((a.y - a.x) / 0.17, 2.0)) * (0.5 + a.z) + 0.013 * exp(-pow((b.y - b.x) / 0.10, 2.0));
    if (u_kind == 0) return -net + 0.030 * a.x * a.x;
    vec4 c = cells(p + 0.35 * vec2(a.z, a.w), 27, 3), d = cells(p, 9, 4);
    float r = 0.07 + 0.10 * c.z * c.z;
    return -0.45 * net - (0.030 + 0.060 * c.w) * exp(-pow(c.x / r, 2.0)) - 0.012 * d.x;      // pores, and the skin between them slightly uneven
}
void main() {
    vec2 p = gl_FragCoord.xy * TILE / SIZE;
    float e = TILE / SIZE;
    vec2 s = vec2(height(p + vec2(e, 0.0)) - height(p - vec2(e, 0.0)), height(p + vec2(0.0, e)) - height(p - vec2(0.0, e))) / (2.0 * e);
    o = vec4(s, dot(s, s), clamp(1.0 + height(p) / 0.10, 0.15, 1.0));
}
"""
PERSON_VS = """
layout(std140) uniform Bones { vec4 u_bone[159]; };       // three rows of each bone's placement
in vec3 in_x, in_n;
in vec2 in_uv;
in uvec4 in_bone;
in vec4 in_weight;
in float in_bend, in_piece;
in vec4 in_zone;
out vec3 v_pos, v_normal, v_rest;
out vec2 v_uv;
out float v_bend;
out vec4 v_zone;
out vec3 v_fwd, v_left, v_up;                // where the axes of the surface's own pose point now
flat out float v_piece;
invariant gl_Position;
vec4 row(ivec4 b) { return in_weight.x * u_bone[b.x] + in_weight.y * u_bone[b.y] + in_weight.z * u_bone[b.z] + in_weight.w * u_bone[b.w]; }
void main() {
    ivec4 b = 3 * ivec4(in_bone);
    vec4 q = vec4(in_x, 1.0), r0 = row(b), r1 = row(b + 1), r2 = row(b + 2);
    v_pos = vec3(dot(r0, q), dot(r1, q), dot(r2, q));
    v_normal = vec3(dot(cross(r1.xyz, r2.xyz), in_n), dot(cross(r2.xyz, r0.xyz), in_n), dot(cross(r0.xyz, r1.xyz), in_n));
    v_fwd = vec3(r0.x, r1.x, r2.x); v_left = vec3(r0.y, r1.y, r2.y); v_up = vec3(r0.z, r1.z, r2.z);
    v_rest = in_x; v_uv = in_uv; v_bend = in_bend; v_piece = in_piece; v_zone = in_zone;
    gl_Position = seen(v_pos);
    gl_ClipDistance[0] = v_pos.z - u_floor.x;
}
"""
CUT = "uniform float u_cut;                         // +1 or -1: the left or the right half is taken off\n"
SHADOW_FS = "#version 330\n" + CUT + "in vec3 v_rest;\nvoid main() { if (v_rest.y * u_cut > 0.0) discard; }\n"
G_FS = CUT + """
in vec3 v_pos, v_normal, v_rest;
flat in float v_piece;
out vec4 o;
void main() {
    if (v_rest.y * u_cut > 0.0) discard;
    o = vec4(normalize(gl_FrontFacing ? v_normal : -v_normal) * (v_piece < 0.5 || abs(v_piece - 5.0) < 0.5 ? 0.75 : 1.0), -(u_view * vec4(v_pos, 1.0)).z);
}
"""
LIT_FS = CUT + f"""
const float ANGLES = {ANGLES}.0, BENDS = {BENDS}.0, SHARPEST = {SHARPEST}, TILE = {0.001 * TILE};
const vec3 FADE = 1000.0 * {_glsl(FADE)}, DEEP = {_glsl(REFLECT)};      // light under the skin dies off by this per metre; what a thick layer reflects
const float FUZZ = {FUZZ * FUZZ}, HEM = {S.HEM};
""" + """
uniform sampler2D u_scatter, u_skin;
uniform sampler2DArray u_relief;
uniform vec3 u_shirt, u_shorts;
uniform vec4 u_ball[2];                      // the right and the left eyeball in the surface's own pose: centre, radius
uniform float u_tread;                       // height of the shoes' soles in the surface's own pose
uniform float u_glass;                       // 1: a see-through shell
in vec3 v_pos, v_normal, v_rest;
in vec2 v_uv;
in float v_bend;
in vec4 v_zone;                              // ruddy, beard, oily, scalp
in vec3 v_fwd, v_left, v_up;
flat in float v_piece;
out vec4 o;

vec3 leaving(float c, float bend) { return textureLod(u_scatter, vec2((0.5 + (0.5 + 0.5 * c) * (ANGLES - 1.0)) / (ANGLES + 2.0), (0.5 + sqrt(clamp(bend / SHARPEST, 0.0, 1.0)) * (BENDS - 1.0)) / (BENDS + 1.0)), 0.0).rgb; }
vec3 kept(float band, float bend) { return textureLod(u_scatter, vec2((ANGLES + band - 0.5) / (ANGLES + 2.0), (0.5 + sqrt(clamp(bend / SHARPEST, 0.0, 1.0)) * (BENDS - 1.0)) / (BENDS + 1.0)), 0.0).rgb; }

void climb(vec3 p, vec3 n, vec2 uv, out vec3 gu, out vec3 gv) {                // how the picture's two coordinates change along the surface [1/m]
    vec3 dx = dFdx(p), dy = dFdy(p), a = cross(dy, n), b = cross(n, dx);
    float d = dot(dx, a), s = abs(d) > 1e-16 ? 1.0 / d : 0.0;
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    gu = (a * ux.x + b * uy.x) * s;
    gv = (a * ux.y + b * uy.y) * s;
}

float fuzz_lobe(float nh, float nl, float nv) { float k = 1.0 / FUZZ; return (2.0 + k) * pow(max(1.0 - nh * nh, 0.0078125), 0.5 * k) / (2.0 * PI) / (4.0 * (nl + nv - nl * nv)); }
float fuzz_back(float nv) { return textureLod(u_scatter, vec2((0.5 + nv * (ANGLES - 1.0)) / (ANGLES + 2.0), (BENDS + 0.5) / (BENDS + 1.0)), 0.0).r; }

// s.cn: the normal without lines and pores, for light that has been under the skin; wide: slope variance of the facets and of all relief finer than a pixel;
// sharp: share of the narrow lobe
vec3 skin_light(Surface s, vec3 ng, float bend, float wide, float sharp, vec3 vis) {
    vec3 V = normalize(u_eye.xyz - s.p), L = u_key.xyz, H = normalize(V + L), N = s.n, R = reflect(-V, N), key = u_key_rgb.rgb, d;
    float nv = max(dot(N, V), 1e-3), nl = dot(N, L), nh = clamp(dot(N, H), 0.0, 1.0), lh = clamp(dot(L, H), 0.0, 1.0), open = vis.x * vis.y;
    const vec3 EVEN = vec3(0.75, 0.40, 0.25);                                  // the farther a colour wanders, the less it shows of the skin's unevenness
    for (int i = 0; i < 3; ++i) d[i] = leaving(dot(normalize(mix(s.cn, ng, EVEN[i])), L), bend)[i];
    vec3 light = s.color / PI * key * d * pow(vec3(vis.z), vec3(0.80, 1.0, 1.08));        // the edge of a shadow reddens for the same reason
    vec3 c = (u_key_vp[0] * vec4(s.p - ng * 0.0015, 1.0)).xyz * 0.5 + 0.5;
    float back = max(-dot(ng, L) - 0.05, 0.0);
    if (back > 0.0 && all_in(c.xy, 0.0)) {                                     // light that falls on the far side of a thin part and comes through
        float thick = max((c.z - textureLod(u_key_map, key_uv(c.xy, 0), 0.0).r) * u_key_fit[0].z, 2.0 * back / max(bend, 12.0));      // at least the chord of a ball as curved as the skin
        vec3 x = exp(-FADE * max(thick, 0.0005));
        light += s.color / DEEP * key / PI * back * (1.0 - DEEP * DEEP) * x / (1.0 - DEEP * DEEP * x * x);
    }
    vec3 dome = sky_diffuse(normalize(mix(s.cn, ng, 0.45)), kept(1.0, bend), kept(2.0, bend));
    dome = mix(dome, vec3(dot(dome, vec3(0.2126, 0.7152, 0.0722))), 0.45 * (1.0 - smoothstep(-0.35, 0.35, ng.z)));      // light off a lawn makes skin look ill: a camera's white balance takes it out
    light += s.color * dome * bounce(open, s.color);
    vec3 dx = dFdx(N), dy = dFdy(N);
    float a2 = clamp(wide + min(dot(dx, dx) + dot(dy, dy), 0.25), 0.002, 1.0), power = 2.0 / a2 - 2.0, f0 = s.f0 * s.cavity;
    for (int i = 0; i < 2; ++i) {                                              // a lobe as wide as measured, and a little of one whose power is the square of it
        float a = sqrt(i == 0 ? a2 : 2.0 / (power * power + 2.0)), w = i == 0 ? 1.0 - sharp : sharp;
        vec2 g = textureLod(u_dfg, vec2(nv, sqrt(a)), 0.0).rg;
        float so = clamp(pow(nv + open, exp2(-16.0 * a - 1.0)) - 1.0 + open, 0.0, 1.0) * mix(open * open * open, 1.0, min(1.6 * nv + 0.5 * max(R.z, 0.0), 1.0));      // what lies behind an edge is mostly the body itself
        if (nl > 0.0 && u_key_rgb.w > 0.0) light += w * fresnel(f0, lh) * ggx(nh, nl, nv, a) * nl * key * vis.z;
        light += w * glossy(R, sqrt(a)) * mix(g.x, g.y, f0) * so;
    }
    // the down on the skin
    if (nl > 0.0) light += 0.05 * s.color * fuzz_lobe(nh, nl, nv) * nl * key * vis.z;
    light += 0.10 * s.color * fuzz_back(nv) * glossy(normalize(R + N), 1.0) * open;
    return light;
}

vec3 cloth_light(Surface s, vec3 fuzz, vec3 vis) {
    vec3 V = normalize(u_eye.xyz - s.p), L = u_key.xyz, H = normalize(V + L);
    float nv = max(dot(s.n, V), 0.02), nl = dot(s.n, L), nh = clamp(dot(s.n, H), 0.0, 1.0), back = fuzz_back(nv);
    s.color *= 1.0 - max(fuzz.r, max(fuzz.g, fuzz.b)) * back;
    vec3 c = shade(s, vis, vec4(0.0)) + fuzz * back * glossy(normalize(reflect(-V, s.n) + s.n), 1.0) * min(vis.x, s.cavity) * vis.y;
    if (nl > 0.0) c += fuzz * fuzz_lobe(nh, nl, nv) * nl * u_key_rgb.rgb * vis.z;
    return c;
}

float woven(float size, vec2 m) {            // `detail` for a pattern on the cloth: by the pixel's size on the smooth surface, not on its flat triangles, and where a bent joint squeezes the cloth, by that
    float z = -(u_view * vec4(v_pos, 1.0)).z, c = max(abs(dot(normalize(v_normal), normalize(u_eye.xyz - v_pos))), 0.2);
    return (1.0 - smoothstep(0.25, 0.7, 2.0 * z * u_unproj.y * u_screen.y * sqrt(1.0 + 1.0 / (c * c)) / size)) * (1.0 - smoothstep(0.7, 1.2, length(fwidth(m)) / size));
}

vec4 knit(vec2 m, float wale) {              // m [m] on the cloth: slope across and along, depth, tone of the stitches; wale = width of a column [m]
    vec2 q = m / vec2(wale, 0.8 * wale);
    float x = fract(q.x) - 0.5, side = sign(x), y = q.y + 0.9 * abs(x), a = 2.0 * PI * y, b = 4.0 * PI * abs(x);
    return vec4(side * sin(b) * 0.8 + side * 0.45 * cos(a), 0.7 * cos(a), 0.5 + 0.25 * (sin(a) - cos(b)), hash3(ivec3(floor(q.x), floor(y), 9)).x - 0.5);
}

// How the clothes are sewn, in millimetres: what a seam, a hem and a collar show and their measures are those of BREATH's garments (NOTICE).
float sunk(float d, float reach, float px) {                 // the shadow in a line, fading over `reach` beside it; one finer than a pixel is spread over it
    float w = max(reach, px), t = max(1.0 - abs(d) / w, 0.0);
    return reach / w * t * t;
}
float rise(float d, float at, float wide, float high) { float t = (d - at) / wide; return -2.0 * t / wide * high * exp(-t * t); }        // slope of a rounded ridge

vec3 stitches(float along, float d, float px) {              // a row of them, 3 mm each: how much of the pixel is thread, how light that is, its slope across the row
    const float R = 0.28;
    float gap = max(abs(mod(along, 3.0) - 1.5) - 1.25, 0.0), near = 1.0 - smoothstep(0.3, 1.0, px), t = clamp(d / R, -1.0, 1.0), round_ = sqrt(max(1.0 - t * t, 0.0));
    return vec3(line(d, 2.0 * R, px) * mix(0.93, 1.0 - smoothstep(R - 0.5 * px, R + 0.5 * px, length(vec2(gap, d))), near),
                mix(0.77, (0.55 + 0.45 * round_) * (0.85 + 0.15 * cos(2.0 * PI * (along / 0.35 + t))), near), -near * t / max(round_, 0.5));
}

vec4 seam(vec3 p, vec3 n, bool shorts) {                     // the way across the nearest plain seam and how far it is along the cloth; place and normal in the surface's own pose, on its left
    float t = clamp((p.z - 0.44) / 0.17, 0.0, 1.0), sleeve = p.y - 0.212 + 0.07 * (p.z - 0.44) + mix(0.036, 0.064, smoothstep(-0.03, 0.03, p.x)) * t * (1.0 - t);
    vec4 s[2] = vec4[2](vec4(1.0, 0.0, 0.0, n.y > 0.0 ? p.x - 0.020 : 1.0), vec4(0.0, 1.0, 0.0, 1.0));        // down the side of the shorts
    if (!shorts) {
        s[0].w = sleeve < 0.0 ? p.z > 0.5 ? p.x - 0.004 - 0.1 * (p.y - 0.1) : p.x - 0.029 : n.z < 0.0 ? p.x - 0.029 : 1.0;              // over the shoulder, down the side, under the arm
        s[1] = vec4(0.0, 0.9976, 0.0698, sleeve);                                                                                    // round the armhole
    }
    vec4 best = vec4(0.0, 0.0, 0.0, 1e3);
    for (int i = 0; i < 2; ++i) {
        vec3 way = s[i].xyz - n * dot(n, s[i].xyz);
        float steep = max(length(way), 0.15), d = 1000.0 * s[i].w / steep;
        if (abs(d) < abs(best.w)) best = vec4(way / steep * sign(d), d);
    }
    return vec4(best.xyz, abs(best.w));
}

vec4 relief(vec3 m, float pores, out float all) {            // the tile laid on from three sides; m: normal in the surface's own pose. (slope there, slope square); all: that square's mean
    vec3 w = pow(abs(m), vec3(4.0)), q = v_rest / TILE;
    w /= w.x + w.y + w.z;
    vec4 x = mix(texture(u_relief, vec3(q.yz, 0.0)), texture(u_relief, vec3(q.yz, 1.0)), pores), y = mix(texture(u_relief, vec3(q.xz, 0.0)), texture(u_relief, vec3(q.xz, 1.0)), pores);
    vec4 z = mix(texture(u_relief, vec3(q.xy, 0.0)), texture(u_relief, vec3(q.xy, 1.0)), pores);
    all = mix(textureLod(u_relief, vec3(0.5, 0.5, 0.0), 20.0).b, textureLod(u_relief, vec3(0.5, 0.5, 1.0), 20.0).b, pores);
    return vec4(w.x * vec3(0.0, x.xy) + w.y * vec3(y.x, 0.0, y.y) + w.z * vec3(z.xy, 0.0), dot(w, vec3(x.z, y.z, z.z)));
}

float spots(vec3 p, float cell, float often, float small, float large) {      // 1 in a mole: at most one in each cell
    ivec3 k = ivec3(floor(p / cell));
    vec3 h = hash3(k + 77), g = hash3(k + 177);
    return h.x > often ? 0.0 : 1.0 - smoothstep(0.55, 1.0, length(p / cell - vec3(k) - 0.25 - 0.5 * g) * cell / mix(small, large, h.y * h.y));
}

vec4 skin(Surface s, vec3 N, vec3 V, vec3 vis) {
    vec3 X = normalize(v_fwd), Y = normalize(v_left), Z = normalize(v_up), m = vec3(dot(N, X), dot(N, Y), dot(N, Z));
    float head = smoothstep(0.66, 0.70, v_rest.z), wide = fbm(v_rest * 21.0, 3) - 0.44, some = fbm(v_rest * 95.0 + 40.0, 3) - 0.44, fine = detail(0.0022, v_rest) * (vnoise(v_rest * 700.0) - 0.5);
    // pigment: melanin in patches and freckles, blood where the skin is ruddy and in mottles; both take light away colour by colour
    const vec3 MELANIN = vec3(0.635, 0.867, 1.0), BLOOD = vec3(0.289, 1.0, 0.848);      // measured on MakeHuman's skin pictures: dark arms against light ones, lips against a cheek
    float brown = 0.20 * wide + 0.14 * some + 0.08 * fine + 0.7 * spots(v_rest, 0.075, 0.16, 0.0005, 0.0010);
    float red = 0.30 * v_zone.x + 0.16 * (0.5 + v_zone.x) * (fbm(v_rest * 60.0 + 9.0, 3) - 0.44) - 0.05;
    s.color = texture(u_skin, v_uv).rgb * exp(-MELANIN * brown - BLOOD * red);
    // stubble under the skin, and the scalp between the hairs
    float dots = mix(0.5, vnoise(v_rest * vec3(900.0)), detail(0.0020, v_rest));
    s.color *= exp(-vec3(0.20, 0.165, 0.125) * v_zone.y * (0.45 + 1.1 * dots) - vec3(3.00, 2.85, 2.75) * v_zone.w);
    // unevenness a few millimetres wide: what the picture shows of folds and lips, and the give of the flesh; as steep as in the surface's own pose, or a bent neck
    // would squeeze the picture's grain into dents
    vec3 gu, gv;
    climb(v_rest, m, v_uv, gu, gv);
    vec2 size = vec2(textureSize(u_skin, 0));
    float e = max(length(dFdx(v_uv) * size), length(dFdy(v_uv) * size)), lod = log2(max(e, 1.0));
    vec2 t = exp2(lod) / size;
    const vec3 LUMA = vec3(0.30, 0.50, 0.20);
    float l = dot(textureLod(u_skin, v_uv, lod).rgb, LUMA), lu = dot(textureLod(u_skin, v_uv + vec2(t.x, 0.0), lod).rgb, LUMA), lv = dot(textureLod(u_skin, v_uv + vec2(0.0, t.y), lod).rgb, LUMA);
    vec3 own = 0.0009 / max(l, 0.05) * ((lu - l) / t.x * gu + (lv - l) / t.y * gv);
    own *= min(1.0, 0.4 / max(length(own), 1e-4));
    own += 0.045 * detail(0.008, v_rest) * dnoise(v_rest * 130.0).yzw;
    vec3 slope = own.x * X + own.y * Y + own.z * Z;
    // lines and pores: seen by the gloss alone; what a pixel does not resolve widens the highlight
    float pores = head * (1.0 - v_zone.w), all;
    vec4 r = relief(m, pores, all);
    s.cn = bumped(N, slope);
    s.n = bumped(N, slope + r.x * X + r.y * Y + r.z * Z);
    // measured slopes m (Weyrich et al. 2006, figure 15): cheek and brow 0.27, nose 0.234, above the lip 0.30; strength against 1.38's reflectance
    float target = mix(0.073, 0.052, v_zone.z) + 0.018 * v_zone.y + 0.10 * v_zone.w + 0.02 * wide + 0.045 * (1.0 - head), wideness = max(target - all, 0.008) + max(r.w - dot(r.xyz, r.xyz), 0.0);
    s.f0 = 0.0255 * mix(1.0, 1.22, v_zone.z);
    s.cavity = 1.0;
    if (!gl_FrontFacing) { s.color = vec3(0.50, 0.17, 0.11) * (0.8 + 0.4 * wide); wideness = 0.02; }              // the cut open side: fat and flesh
    vis.x *= 1.0 - 0.30 * v_zone.w;
    return vec4(skin_light(s, N, v_bend, wideness, mix(0.05, 0.15, head), vis), 1.0);        // limbs are drier than a face
}

vec4 eye(Surface s, vec3 V, vec3 vis) {
    vec4 ball = u_ball[v_rest.y > 0.0 ? 1 : 0];
    const vec3 LOOK = vec3(0.99617, 0.0, -0.08742);                                      // the way the eyes look: 5 degrees down, as people walk
    mat3 T = mat3(normalize(v_fwd), normalize(v_left), normalize(v_up)) * mat3(LOOK, vec3(0.0, 1.0, 0.0), vec3(-LOOK.z, 0.0, LOOK.x));      // from the eye's axes to the world
    vec3 d = normalize(v_rest - ball.xyz), v = transpose(T) * V, l = transpose(T) * u_key.xyz;
    float high = 1000.0 * ball.w * d.z;                                                  // [mm] above the middle of the ball
    d = vec3(dot(d, LOOK), d.y, dot(d, vec3(-LOOK.z, 0.0, LOOK.x)));
    const float LIMBUS = 5.9, CORNEA = 7.8, INDEX = 1.336;                               // radius of the iris and of the cornea's curvature [mm]; index of refraction behind it
    vec2 at = d.yz * 1000.0 * ball.w;
    float r = length(at), clear = d.x > 0.0 ? 1.0 - smoothstep(LIMBUS - 0.65, LIMBUS + 0.45, r) : 0.0;
    vec3 dome = vec3(sqrt(max(CORNEA * CORNEA - r * r, 1.0)), at) / CORNEA, wet = normalize(mix(dome, d, smoothstep(LIMBUS - 0.4, LIMBUS + 0.8, r)));
    // the iris lies flat behind the cornea: follow the bent ray to it
    float deep = 0.45 + max(sqrt(max(CORNEA * CORNEA - r * r, 0.0)) - 5.10, 0.0);
    vec3 ray = refract(-v, wet, 1.0 / INDEX);
    vec2 q = at + ray.yz / max(-ray.x, 0.3) * deep, w = q / max(length(q), 1e-3);
    float rho = length(q) / LIMBUS, f = vnoise(vec3(w * 7.0, rho * 1.6)), g = vnoise(vec3(w * 19.0, rho * 3.0 + 9.0));
    vec3 iris = mix(vec3(0.200, 0.108, 0.046), vec3(0.075, 0.037, 0.018), smoothstep(0.30, 0.80, rho + 0.30 * (f - 0.5))) * (0.45 + 0.65 * f + 0.55 * g);
    iris *= (1.0 - 0.70 * smoothstep(0.80, 1.0, rho)) * smoothstep(0.30, 0.36, rho + 0.02 * g);
    float gather = 1.0 + 0.9 * dot(q / LIMBUS, -l.yz);                                   // the cornea throws the light on the iris' far side
    // the white: warmer toward the corners, with a few fine veins
    float vein = 1.0 - smoothstep(0.0, 0.07, abs(vnoise(vec3(at * 0.75, ball.y * 90.0) + 1.3 * vnoise(vec3(at * 0.35, 4.0))) - 0.5));
    vec3 white = mix(vec3(0.66, 0.615, 0.575), vec3(0.60, 0.39, 0.33), smoothstep(8.5, 14.0, r)) * (1.0 - vec3(0.05, 0.22, 0.20) * vein * smoothstep(6.5, 11.0, r));
    s.color = mix(white, iris * max(gather, 0.2), clear);
    s.n = normalize(T * mix(d, vec3(1.0, 0.0, 0.0), clear));
    vec4 wave = dnoise(vec3(at * 0.9, 2.0));
    s.cn = normalize(T * normalize(wet + (1.0 - clear) * vec3(0.0, 0.05 * (wave.yz - 0.0))));
    s.rough = 0.6; s.f0 = 0.0; s.coat = 1.0; s.coat_rough = mix(0.16, 0.045, clear); s.coat_f0 = 0.0245;
    s.wrap = vec3(0.35, 0.15, 0.10) * (1.0 - clear);
    // the lids shade the ball, most below the upper one
    float lid = mix(1.0, 0.50, smoothstep(0.0, 4.2, high)) * mix(0.75, 1.0, smoothstep(-7.8, -5.8, high));
    vis.x = mix(1.0, vis.x, 0.30) * lid;
    vis.z *= mix(1.0, 0.55, smoothstep(1.5, 4.0, high));
    // a photographer's soft light, up beside the camera: what it adds to the scene is a reflection in the eyes
    vec3 lamp = transpose(mat3(u_view)) * vec3(-0.42, 0.50, 0.76), R = reflect(-V, s.cn);
    float glint = smoothstep(0.955, 0.975, dot(R, lamp)) * clear * (1.0 - smoothstep(2.6, 4.0, high));
    return vec4(shade(s, vis, vec4(0.0)) + 0.55 * glint * sky_diffuse(V), 1.0);
}

void main() {
    if (v_rest.y * u_cut > 0.0) discard;
    float z = -(u_view * vec4(v_pos, 1.0)).z;
    int piece = int(v_piece + 0.5);
    vec3 N = normalize(gl_FrontFacing ? v_normal : -v_normal), V = normalize(u_eye.xyz - v_pos), gu, gv;
    climb(v_pos, N, v_uv, gu, gv);
    Surface s = surface(v_pos, N, vec3(0.5));
    s.wrap = vec3(piece == 0 || piece == 5 ? 0.3 : 0.0);
    vec3 vis = visibility(s, z);
    if (u_glass > 0.5) {                     // a clear shell: bright where it is seen edge on
        float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 2.5);
        s.rough = 0.16; s.f0 = 0.05; s.color = vec3(0.0); s.wrap = vec3(0.0);
        float a = 0.05 + 0.55 * rim;
        o = vec4(shade(s, vec3(1.0, 1.0, vis.z), vec4(0.0)) * 0.8 + a * vec3(0.45, 0.62, 0.72) * sky_diffuse(N), a);
        return;
    }
    if (piece == 0) {
        o = skin(s, N, V, vis);
    } else if (piece <= 2 || piece == 4) {   // shirt, shorts, socks
        bool sock = piece == 4, shorts = piece == 2;
        vec2 m = v_uv * (sock ? 1.16 : shorts ? 1.91 : 1.81);                  // metres along the cloth
        vec3 bu = normalize(gu + 1e-9), bv = normalize(gv + 1e-9);
        float wale = sock ? 0.0016 : shorts ? 0.0006 : 0.00078, show = woven(0.8 * wale, m);
        vec4 k = knit(m, wale);
        float wide = fbm(v_rest * 9.0 + 4.0, 3) - 0.45, row_ = floor(m.y / (0.8 * wale) + 0.9 * abs(fract(m.x / wale) - 0.5)), fibre = m.x / 0.0022 + 91.0 * hash3(ivec3(row_, 3, 5)).x;
        float yarn = smoothstep(0.25, 0.75, vnoise(vec2(fibre, row_ + 0.5))) - 0.5;            // each row is one yarn of lighter and darker fibres
        s.color = (sock ? vec3(0.62, 0.62, 0.60) : shorts ? u_shorts : u_shirt) * (1.0 + (sock || shorts ? 0.06 : 0.22) * yarn * woven(0.0014, m) + 0.05 * wide + show * 0.25 * k.w) * (1.0 - show * 0.40 * (1.0 - k.z));
        vec3 slope = show * 0.45 * (k.x * bu + k.y * bv);
        if (sock) slope += woven(0.004, m) * 0.35 * cos(m.x * 2.0 * PI / 0.0045) * bu;                    // ribs
        float dark = 0.0, px = 1000.0 * length(fwidth(v_pos)), in_ = v_zone.x * 1000.0 * HEM, small = detail(0.004, v_pos), large = detail(0.02, v_pos), on = woven(0.0015, m);
        vec3 away = normalize(cross(N, dFdx(v_pos)) * dFdy(v_zone.x) - cross(N, dFdy(v_pos)) * dFdx(v_zone.x) + 1e-12);        // up the cloth from its edge
        bool collar = !sock && !shorts && v_rest.z > 0.58 && in_ < 40.0;
        if (!sock && !(collar && in_ < 17.0)) {
            vec3 X = normalize(v_fwd), Y = normalize(v_left), Z = normalize(v_up), left = vec3(1.0, v_rest.y < 0.0 ? -1.0 : 1.0, 1.0);
            vec4 sewn = seam(v_rest * left, vec3(dot(N, X), dot(N, Y), dot(N, Z)) * left, shorts);
            dark = 0.55 * sunk(sewn.w, 1.6, px);
            slope += (rise(sewn.w, 2.5, 1.5, 0.12) + rise(sewn.w, 0.0, 0.7, -0.15)) * small * (mat3(X, Y, Z) * (sewn.xyz * left));       // the allowance lies under the cloth on either side
        }
        if (!sock && in_ < 0.9 * 1000.0 * HEM) {                               // a hem is turned under and sewn with two needles, the collar a ribbed band with a row of stitches below it
            vec3 row = vec3(0.0);
            if (collar) {
                if (in_ < 17.0) {
                    float rib = 2.0 * PI * m.x / 0.0015;
                    s.color *= 1.0 - 0.10 * on * (1.0 - cos(rib));
                    slope -= 0.63 * on * sin(rib) * bu;
                }
                dark += 0.45 * sunk(in_ - 17.0, 1.2, px) + 0.3 * sunk(in_, 0.6, px);
                row = stitches(1000.0 * m.x, in_ - 20.0, px);
            } else {
                vec4 at = shorts ? vec4(24.0, 29.5, 33.0, 16.0) : vec4(15.0, 21.4, 25.0, 12.0);        // the two rows, the edge of what is turned under, its middle
                dark += 0.3 * sunk(in_, 0.8, px) + 0.2 * sunk(in_ - at.z, 1.5, px);
                slope += rise(in_, at.w, 0.67 * at.w, 0.18) * large * away;
                row = stitches(1000.0 * m.x, abs(in_ - at.x) < abs(in_ - at.y) ? in_ - at.x : in_ - at.y, px);
            }
            s.color *= mix(1.0, 0.68 * row.y, row.x);
            slope = mix(slope, row.z * away, row.x);
        }
        s.n = bumped(N, slope);
        if (dot(s.n, V) < 0.05) s.n = normalize(s.n + (0.05 - dot(s.n, V)) * V);
        s.rough = shorts ? 0.62 : 0.85; s.f0 = shorts ? 0.03 : 0.015;
        s.color *= 1.0 - min(dark, 0.8);
        s.cavity = clamp(1.0 - show * 0.25 * (1.0 - k.z) - 0.5 * dark, 0.2, 1.0);
        o = vec4(cloth_light(s, (shorts ? 0.10 : 0.22) * sqrt(s.color) + 0.02, vis), 1.0);
        if (!gl_FrontFacing) o.rgb += 0.25 * s.color * (sky_diffuse(-N) + 0.5 * max(-dot(N, u_key.xyz), 0.0) * u_key_rgb.rgb / PI);        // the inside, seen past the collar: thin knit lets light through
    } else if (piece == 3) {                 // shoes: a knitted upper on a foam sole with a rubber tread
        float h = v_rest.z - u_tread, sole = 1.0 - smoothstep(-0.0012, 0.0012, h - 0.021 - 0.05 * max(-0.02 - v_rest.x, 0.0)), rubber = 1.0 - smoothstep(-0.0010, 0.0010, h - 0.0045);
        vec2 m = v_uv * 0.39;
        float show = woven(0.0019, m);
        vec4 k = knit(m, 0.0019);
        vec3 bu = normalize(gu + 1e-9), bv = normalize(gv + 1e-9);
        vec3 upper = vec3(0.045, 0.052, 0.064) * (1.0 + show * 0.5 * k.w) * (1.0 - show * 0.45 * (1.0 - k.z)), foam = vec3(0.66, 0.65, 0.62) * (0.92 + 0.14 * vnoise(v_rest * 300.0));
        // laces over a tongue, between two stays; a film over the toes and round the heel. t: across the instep, 1 at the eyelets; r: rows of the laces
        float px = length(fwidth(v_pos)), t = (abs(v_rest.y) - 0.193 - 0.06 * (v_rest.x - 0.085)) / 0.0165, r = (v_rest.x - 0.089) / 0.0118, dark = 1.0;
        vec3 X = normalize(v_fwd), Y = normalize(v_left) * sign(v_rest.y), slope = (1.0 - sole) * show * 0.45 * (k.x * bu + k.y * bv);
        float instep = smoothstep(0.25, 0.45, dot(N, normalize(v_up))) * (1.0 - sole), rows = step(0.0, r) * step(r, 5.0) * instep;
        float film = max(smoothstep(-0.0008, 0.0008, v_rest.x - 0.176 + 3.0 * (abs(v_rest.y) - 0.2) * (abs(v_rest.y) - 0.2)), 1.0 - smoothstep(-0.0008, 0.0008, v_rest.x + 0.012 - 0.35 * (h - 0.05))) * (1.0 - sole);
        float stay = smoothstep(0.80, 0.88, abs(t)) * (1.0 - smoothstep(1.54, 1.62, abs(t))) * smoothstep(-0.35, -0.25, r) * (1.0 - smoothstep(5.45, 5.55, r)) * instep, tongue = (1.0 - smoothstep(0.80, 0.88, abs(t))) * rows;
        s.color = mix(mix(upper, vec3(0.030, 0.034, 0.042), max(film, stay)), foam, sole);
        s.color = mix(s.color, vec3(0.022), 0.8 * tongue);
        slope *= 1.0 - max(film, stay);
        dark -= 0.45 * tongue;
        float eyelet = length(vec2((abs(t) - 1.18) * 16.5, (fract(r) - 0.5) * 11.8));                    // [mm] from the nearest one
        s.color = mix(s.color, vec3(0.008), (1.0 - smoothstep(1.4, 1.9, eyelet)) * rows);
        for (int i = 0; i < 2; ++i) {                                          // each lace crosses to the next row; the second lies over the first
            float lean = i == 0 ? 0.42 : -0.42, d = (fract(r + lean * t) - 0.5) * 11.8, on = (1.0 - smoothstep(2.3 - 400.0 * px, 2.3 + 400.0 * px, abs(d))) * step(abs(t), 1.18) * rows;
            float weave = 0.86 + 0.14 * detail(0.0012, v_pos) * sin(t * 90.0) * cos(d * 2.4);
            s.color = mix(s.color, vec3(0.52, 0.53, 0.53) * weave, on);
            slope = mix(slope, clamp(d / 2.3, -1.0, 1.0) * -0.9 * (X + lean * 0.7 * Y) * detail(0.004, v_pos), on);
            dark = mix(dark * mix(1.0, 0.55, (1.0 - smoothstep(2.3, 4.2, abs(d))) * rows * step(abs(t), 1.2)), 1.0, on);
        }
        s.color = mix(s.color, vec3(0.035), rubber);
        s.color *= 1.0 - 0.45 * line(h - 0.013, 0.0014, px) * sole;
        s.n = bumped(N, -slope);
        s.rough = mix(mix(0.75, 0.42, max(film, stay)), 0.48, sole); s.f0 = mix(0.02, 0.04, max(sole, max(film, stay)));
        s.cavity = dark * (1.0 - 0.5 * exp(-abs(h - 0.021) / 0.0025) * (1.0 - sole));
        o = vec4(sole > 0.5 ? shade(s, vis, vec4(0.0)) : cloth_light(s, vec3(0.05), vis), 1.0);
    } else if (piece == 5) {
        o = eye(s, V, vis);
    } else {                                 // sunglasses: a dark lens with a mirror coat, in a satin frame
        s.metal = v_zone.x; s.color = mix(vec3(0.016), vec3(0.075, 0.095, 0.135), v_zone.x); s.rough = mix(0.30, 0.06, v_zone.x); s.f0 = 0.045;
        o = vec4(shade(s, vis, vec4(0.0)), 1.0);
    }
}
"""


def _picture(ctx, data: bytes):
    im = _decoded(data)
    t = ctx.texture(im.shape[1::-1], 3, np.ascontiguousarray(im).tobytes(), alignment=1, internal_format=0x8C41)       # GL_SRGB8: read as linear light
    t.build_mipmaps()
    t.anisotropy = 8.0
    return t


def _decoded(data: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))[::-1]


class Pictures:
    """The textures every person shares."""

    def __init__(self, ctx, skin: Optional[str] = None):
        """`skin`: the path of a picture that takes the computed skin's place (Scene.set_skin_picture)."""
        table = scatter_table()
        self.tex = dict(u_skin=_picture(ctx, S.human().images["skin"] if skin is None else Path(skin).read_bytes()), u_scatter=ctx.texture(table.shape[1::-1], 3, table.tobytes(), dtype="f4"), u_relief=self._relief(ctx))
        self.tex["u_scatter"].repeat_x = self.tex["u_scatter"].repeat_y = False

    @staticmethod
    def _relief(ctx):
        prog = ctx.program(vertex_shader=FULLSCREEN_VS.strip(), fragment_shader=RELIEF_FS)
        vao, page = ctx.vertex_array(prog, []), ctx.texture((RELIEF, RELIEF), 4, dtype="f2")
        fbo, pages = ctx.framebuffer([page]), []
        with ctx.scope(fbo, ctx.NOTHING):
            for kind in (0, 1):
                prog["u_kind"].value = kind
                vao.render(ctx.TRIANGLES, vertices=3)
                pages.append(page.read())
        out = ctx.texture_array((RELIEF, RELIEF, 2), 4, b"".join(pages), dtype="f2")
        out.build_mipmaps()
        out.anisotropy = 8.0
        for x in (fbo, page, vao, prog):
            x.release()
        return out

    def use(self) -> None:
        for name, t in self.tex.items():
            t.use(UNIT[name])


def fits(model: Optional[dict]) -> bool:
    """Whether the person goes on this body (a record's header["model"]): it has a person's pelvis, legs and feet, by name."""
    return model is not None and {b["name"] for b in model["bodies"]} >= set(Person.NAMES)


class Person:
    """One dressed figure on the bodies of one recorded clip."""

    NAMES = ("pelvis",) + tuple(f"{n}_{s}" for n in ("femur", "tibia", "talus", "calcn", "toes") for s in ("r", "l"))
    LAYOUT = (("in_x", "3f", 12), ("in_n", "3f", 12), ("in_uv", "2f", 8), ("in_bone", "4u1", 4), ("in_weight", "4f1", 4), ("in_bend", "1f", 4), ("in_piece", "1f", 4), ("in_zone", "4f1", 4))

    def __init__(self, ctx, model: Optional[dict], geoms: list, activation: Optional[np.ndarray], poses: np.ndarray, figure: str, style: B.MuscleStyle, track: Optional[C.Track] = None):
        """`geoms`: the clip's geoms as in render._Rig; `activation`: the (M, 4) mean of that channel's rows; `poses`: (K, B, 7) of some frames.
        `figure`, one of looks.SKINS: "human" keeps a person's own shape, "half" also covers the bones in the middle, "glass" covers every bone and muscle,
        those drawn in `style`. `track`: solved clothes to wear (clothes.py)."""
        assert fits(model), f"the person fits records of the full-body models, whose bodies are named {', '.join(self.NAMES)}"
        names = [b["name"] for b in model["bodies"]]
        surface = S.human()
        shape = [(g["body"], (g["points"] * g["scale"]).astype(float) @ S.quat_matrix(g["local_quat"].astype(float)).T + g["local_pos"].astype(float)) if g["type"] == "mesh" else None for g in geoms]
        points, balls = {}, {}
        for g, s in zip(geoms, shape):
            if s is not None:
                points.setdefault(s[0], []).append(s[1])
            elif g["type"] == "sphere":
                balls.setdefault(g["body"], []).append((g["local_pos"].astype(float), float(g["scale"][0])))
        points = {b: np.concatenate(p) for b, p in points.items()}
        rest = S.ModelRest(model, points, balls)
        paths = [route_at_zero(route) for route in drawn_routes(model)]
        hip = rest.index["pelvis"]
        self.across = hip, rest.T[hip, :3, :3].T @ rest.left                                                 # the pelvis, and the way to the left in its own axes
        self.geom_side = np.array([0 if s is None else rest.side([s]) for s in shape], dtype=int)         # where each lies: 1 left, -1 right, 0 across the middle
        self.muscle_side = np.array([rest.side(p) for p in paths], dtype=int)
        if figure != "glass":
            rest.at_ease(surface)
        self.body, self.M = S.bind(surface, rest)
        self.covered = set(S.bone_of_body(surface, rest, self.body))          # bodies whose bones and muscles lie under the surface
        self.covered |= {i for i, n in enumerate(names) if rest.index[n] in self.covered}
        if figure == "glass":
            act = None if activation is None else np.asarray(activation, float) * [0.0, 1.0, 1.0, 1.0]

            def rings(poly):
                g = B.muscle_rings(B.muscle_split(poly, act, lead=style.lead, sheet=B.sheets(act, style)), style=style)
                return g[:, :3].astype(float), g[:, 3].astype(float), g[:, 18].astype(int)
            fitted = S.fit(surface, rest, self.body, self.M, points, [] if activation is None else paths, rings)
        else:
            S.loosen(surface, rest, self.body, self.M, poses)
            middle = {}
            for s, side in zip(shape, self.geom_side):
                if s is not None and side == 0:
                    middle.setdefault(s[0], []).append(s[1])
            fitted = S.natural(surface, rest, self.body, self.M) if figure == "human" else S.fit(surface, rest, self.body, self.M, {b: np.concatenate(p) for b, p in middle.items()}, [], None)
        glasses = None if figure == "glass" else E.sunglasses()
        d = S.dress(surface, fitted, self.body, glasses)
        self.surface, self.fitted, self.worn = surface, fitted, None
        if track is not None:
            assert figure != "glass", "the clear shell wears no clothes"
            d = C.under(d, surface, fitted, self.body)
            self.worn = C.Worn(track, surface, fitted, self.body, d.vertices.copy())
        self.wire = 0 if glasses is None else 3 * len(glasses[3])            # their indices, the last ones to be drawn
        piece = lambda n: d.vertices["x"][d.vertices["piece"] == S.PIECES.index(n)].astype(float)
        shoes, eyes, head = piece("shoes"), piece("eyes"), surface.bones.index("head")
        self.tread = float(shoes[:, 2].min()) if len(shoes) else 0.0
        self.balls = np.zeros((2, 4)) if len(eyes) == 0 else np.array([_ball(eyes[eyes[:, 1] < 0]), _ball(eyes[eyes[:, 1] > 0])])
        self.first = 3 * d.first
        on = np.flatnonzero(self.body >= 0)                                   # a ball round the points each bone moves, in the surface's own pose
        main = d.vertices["bone"][np.arange(len(d.vertices)), d.vertices["weight"].argmax(axis=1)]
        self.on = np.array([k for k in on if (main == k).any()])
        box = [(x.min(axis=0), x.max(axis=0)) for x in (d.vertices["x"][main == k] for k in self.on)]
        self.centre, self.radius = np.array([0.5 * (a + b) for a, b in box]), np.array([0.5 * np.linalg.norm(b - a) + (0.01 if track is None else 0.06) for a, b in box])
        self.ctx, self.vaos = ctx, {}
        self.vbo, self.ibo, self.coarse = ctx.buffer(d.vertices.tobytes()), ctx.buffer(d.faces.tobytes()), ctx.buffer(d.coarse.tobytes())
        self.ubo, self.was = (ctx.buffer(reserve=len(self.body) * 48, dynamic=True) for _ in range(2))       # the bones' placements now, and at the pose before (`turn`)
        rng = np.random.default_rng(7)
        self.head = head
        self.hair = None if self.body[head] < 0 else H.Hair(ctx, np.concatenate(
            [H.head_hair(d, head, rng), H.brows(d, _decoded(surface.images["brows"])[..., 0] / 255.0, head, rng), H.lashes(surface.lids, head, rng)]), rng)

    def add_program(self, name: str, prog) -> None:
        fmt = " ".join(f if a in prog else f"{b}x" for a, f, b in self.LAYOUT)
        self.vaos[name] = self.ctx.vertex_array(prog, [(self.vbo, fmt, *[a for a, _, _ in self.LAYOUT if a in prog])], self.coarse if name.endswith(COARSE) else self.ibo)

    def _place(self, pose: np.ndarray, place) -> np.ndarray:
        p, q = pose[:, :3].astype(float), pose[:, 3:7].astype(float)
        T = np.zeros((len(self.body), 3, 4))
        R = S.quat_matrix(q[self.body])
        T[:, :, :3], T[:, :, 3] = R, p[self.body]
        if place is not None:
            T[:, :, :3], T[:, :, 3] = place[0].astype(float) @ R, T[:, :, 3] @ place[0].astype(float).T + place[2]
        return T @ self.M

    def pose(self, pose: np.ndarray, place=None) -> tuple:
        """Load the placements of the bones for one pose (B, 7); `place` = (rotation matrix, its quaternion, offset) moves the body. Returns
        balls that hold the person: their centres and radii."""
        G = self._place(pose, place)
        G[self.body < 0] = 0.0
        self.there = bool(np.isfinite(G).all())                               # not where a simulation blew up
        self.ubo.write(np.where(np.isfinite(G), G, 0.0).astype("f4").tobytes())
        self.face = G[self.head, :, :3] @ S.SKULL + G[self.head, :, 3]        # where the head is
        G = G[self.on]
        return np.einsum("bij,bj->bi", G[:, :, :3], self.centre) + G[:, :, 3], self.radius * np.linalg.norm(G[:, :, :3], axis=1).max(axis=1)

    def wear(self, t: float, pose: np.ndarray, solved: bool) -> None:
        """The solved clothes, if there are any, as they are at time t [s] of the record, on the bodies' pose (B, 7) then. `solved`: they were solved for this
        pose; one that was moved since, by hand or by a live simulation, wears the stored clothes."""
        if self.worn is not None:
            self.worn.write(self.vbo, t if solved else None, np.where((self.body < 0)[:, None, None], 0.0, self._place(pose, None)))

    def turn(self) -> None:
        """The pose loaded last becomes the one before."""
        self.ubo, self.was = self.was, self.ubo

    def draw(self, name: str, glasses: bool = True, copies: int = 1) -> None:
        if not self.there:
            return
        self.ubo.bind_to_uniform_block(2)
        n = self.coarse.size // 4 if name.endswith(COARSE) else int(self.first[S.PIECES.index("brows")])
        self.vaos[name].render(self.ctx.TRIANGLES, vertices=n if glasses else n - self.wire, instances=copies)

    def draw_hair(self, name: str, pixel: float, dense: float = 0.45) -> None:
        """`pixel`: width of a picture element at the head [m]."""
        if self.hair is not None and self.there:
            self.ubo.bind_to_uniform_block(2)
            self.hair.draw(name, pixel, dense)


def _ball(x: np.ndarray) -> np.ndarray:
    """(centre, radius) of the ball through the points."""
    c = np.linalg.lstsq(np.c_[2.0 * x, np.ones(len(x))], (x ** 2).sum(axis=1), rcond=None)[0]
    return np.r_[c[:3], np.sqrt(c[3] + c[:3] @ c[:3])]
