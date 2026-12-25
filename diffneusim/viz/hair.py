"""The hair of the realistic look's person, strand by strand: where it grows on the surface of skin.py, how it lies and how it takes the light.

Strands stand in tufts. A tuft has one guide curve, combed away from the crown, and its strands close in on the guide toward their tips. Brows and
lashes are strands too. Seen from afar, fewer and wider strands stand in for all of them; a strand narrower than a pixel covers a part of it.

Light: the paths through one hair of Marschner et al. 2003 in the closed forms that Karis' slides give ("Physically Based Hair Shading in Unreal",
SIGGRAPH 2016 course "Physically Based Shading in Theory and Practice"): off its surface (R), through it (TT), and back from its far side (TRT); what
many hairs pass on to each other is the slides' own ad hoc term. The width of R follows d'Eon, Marschner and Hanika 2014 ("A Fiber Scattering Model
with Non-Separable Lobes"). No groom file is used; how dense the brows are comes from the brow picture in human.npz (NOTICE)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from diffneusim.viz import skin as S

STRAND = np.dtype([("p", "f4", (4, 3)), ("out", "f4", 3), ("look", "u1", 4), ("bone", "u1", 4), ("weight", "u1", 4)])       # p: four points a third of the way apart; out: the skin's normal at the root
WIDEST = 0.0003                                                       # look = width / WIDEST, tone, 1 for the head's hair (0: brows and lashes), chance; in 1/255
CROWN = np.array([0.006, 0.014, 0.905])                               # the whorl the hair grows away from, in the surface's own pose
DYE = (0.024, 0.0155, 0.0105)                                         # colour C of the slides: dark brown
SEGMENTS = 7


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _scatter(rng, d: S.Dressed, piece: int, want: Callable, n: int) -> tuple:
    """n random points on one piece of the drawn surface, dense where `want` of the corners' indices is high: (points, normals, the corners' weights, corners)."""
    f = d.faces[d.first[piece]:d.first[piece + 1]]
    x = d.vertices["x"][f].astype(float)
    share = np.cumsum(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) * want(f).mean(axis=1))
    t = np.minimum(np.searchsorted(share, rng.random(n) * share[-1]), len(f) - 1)
    u, v = rng.random(n), rng.random(n)
    u, v = np.where(u + v > 1.0, 1.0 - u, u), np.where(u + v > 1.0, 1.0 - v, v)
    w = np.stack([1.0 - u - v, u, v], axis=1)
    return np.einsum("nk,nkj->nj", w, x[t]), _unit(np.einsum("nk,nkj->nj", w, d.vertices["n"][f[t]].astype(float))), w, f[t]


def _curves(root, out, comb, length, lift, fall, bend: float = 0.09) -> np.ndarray:
    """(N, 4, 3) hairs that leave the skin at the angle `lift` [rad] and lay themselves along `comb`; `fall`: how much their own weight pulls the tips
    down; `bend`: radius of the skin under them [m]."""
    p = [root]
    for k, up in enumerate((1.0, 0.62, 0.22)):
        n = _unit(bend * out + p[-1] - root)
        t = _unit(comb - n * np.einsum("ij,ij->i", comb, n)[:, None])
        way = np.cos(lift * up)[:, None] * t + np.sin(lift * up)[:, None] * n + k * fall * np.array([0.0, 0.0, -1.0])
        p.append(p[-1] + _unit(way) * (length / 3.0)[:, None])
    return np.stack(p, axis=1)


def _pack(rng, p, out, width, tone, kind: int, bone: int) -> np.ndarray:
    s = np.zeros(len(p), STRAND)
    s["p"], s["out"], s["bone"][:, 0], s["weight"][:, 0] = p, out, bone, 255
    s["look"] = np.rint(np.clip(np.stack([width / WIDEST, tone, np.full(len(p), float(kind)), rng.random(len(p))], axis=1), 0.0, 1.0) * 255)
    return s


def head_hair(d: S.Dressed, bone: int, rng, tufts: int = 4200, each: int = 15) -> np.ndarray:
    """A short cut: longer on top and combed forward and to the side, close at the sides and the neck."""
    want = lambda f: d.vertices["zone"][f, 3] / 255.0
    p, n, w, f = _scatter(rng, d, 0, want, 5 * tufts)
    at = np.sort(np.unique(np.floor((p - p.min(axis=0)) / 0.0037).astype(int) @ [1, 1024, 1024 ** 2], return_index=True)[1])[:tufts]     # one in every little cube: evenly spread
    p, n = p[at], n[at]
    top = S.crest(p)
    comb = _unit(p - CROWN - n * np.einsum("ij,ij->i", p - CROWN, n)[:, None])
    comb = _unit(comb + top[:, None] * [0.10, -0.45, 0.0] + (0.10 + 0.08 * top[:, None]) * rng.normal(size=p.shape))
    length = (0.0060 + 0.0170 * top ** 1.2) * rng.uniform(0.80, 1.12, len(p))
    lift = 0.30 + 0.12 * top + 0.07 * rng.normal(size=len(p))
    p = p - 0.0006 * n
    guide = _curves(p, n, comb, length, lift, 0.0)
    # the strands of a tuft
    k = np.repeat(np.arange(len(p)), each)
    e1 = _unit(np.cross(n, [0.0, 1.0, 0.0]) + 1e-9)
    off = rng.normal(size=(len(k), 2)) * 0.0020
    side = e1[k] * off[:, :1] + np.cross(n[k], e1[k]) * off[:, 1:]
    root = p[k] + side - n[k] * (np.einsum("ij,ij->i", side, side) / 0.18)[:, None]
    loose = rng.random(len(k)) < 0.22
    close = np.where(loose, 0.05, rng.uniform(0.35, 0.80, len(k))) * (0.45 + 0.55 * top[k])
    s, rough = np.array([0.0, 0.40, 0.75, 1.0]), np.array([0.0, 0.025, 0.05, 0.08])
    q = guide[k] + side[:, None] * (1.0 - close[:, None, None] * s[:, None])
    q[:, 0] = root
    q += (rng.normal(size=(len(k), 1, 3)) * 0.8 + rng.normal(size=(len(k), 4, 3)) * 0.35) * (rough * np.where(loose, 1.8, 1.0)[:, None] * length[k, None])[..., None]
    q = root[:, None] + (q - root[:, None]) * rng.uniform(0.72, 1.06, len(k))[:, None, None]
    lift_off = np.einsum("nkj,nj->nk", q - root[:, None], n[k]) + ((q - root[:, None]) ** 2).sum(axis=2) / 0.18       # none may dive into the scalp
    q += n[k][:, None] * np.maximum(0.0008 * s - lift_off, 0.0)[..., None]
    tone = 0.5 + 0.16 * rng.normal(size=len(p))[k] + 0.12 * rng.normal(size=len(k))
    return _pack(rng, q, n[k], rng.uniform(0.000085, 0.000135, len(k)), tone, 1, bone)


def brows(d: S.Dressed, cover: np.ndarray, bone: int, rng, each: int = 420) -> np.ndarray:
    """Brow hairs on the brow piece of the surface; `cover` (H, W): its picture's coverage, row 0 at v = 0. They stand up at the inner end and lie outward."""
    k, out = S.PIECES.index("brows"), []
    uv = d.vertices["uv"]
    H, W = cover.shape
    pick = lambda q: cover[np.clip((q[..., 1] * H).astype(int), 0, H - 1), np.clip((q[..., 0] * W).astype(int), 0, W - 1)]
    for side in (1.0, -1.0):
        p, n, w, f = _scatter(rng, d, k, lambda f: (d.vertices["x"][f][..., 1] * side > 0).astype(float), 40 * each)
        at = np.flatnonzero(rng.random(len(p)) < pick(np.einsum("nk,nkj->nj", w, uv[f])) ** 1.5)[:each]
        p, n = p[at], n[at]
        y = np.abs(p[:, 1])
        u = np.clip((y - np.quantile(y, 0.01)) / (np.quantile(y, 0.99) - np.quantile(y, 0.01)), 0.0, 1.0)
        a = np.radians(np.interp(u, [0.0, 0.15, 0.5, 0.8, 1.0], [70.0, 48.0, 20.0, -8.0, -26.0]) + 9.0 * rng.normal(size=len(p)))
        across, up = np.array([-0.30, side, 0.0]), np.array([0.0, 0.0, 1.0])
        comb = np.cos(a)[:, None] * across + np.sin(a)[:, None] * up
        length = np.interp(u, [0.0, 0.2, 0.7, 1.0], [0.0062, 0.0080, 0.0078, 0.0055]) * rng.uniform(0.75, 1.1, len(p))
        q = _curves(p - 0.0010 * n, n, comb, length, np.full(len(p), 0.30), 0.0, 0.03)
        out.append(_pack(rng, q, n, rng.uniform(0.00008, 0.00012, len(p)), 0.40 + 0.12 * rng.normal(size=len(p)), 0, bone))
    return np.concatenate(out)


def lashes(lids: np.ndarray, bone: int, rng) -> np.ndarray:
    """Lashes on the edges of the eyes' openings (skin.HumanSurface.lids): they leave the upper lid forward and curl up, the lower one forward and down."""
    out = []
    for side, both in zip((-1.0, 1.0), lids):
        for edge, n, long, curl in ((both[0], 95, 0.0080, 1.0), (both[1], 55, 0.0044, -0.75)):
            t = np.sort(rng.uniform(0.10, 0.97, n))
            root = np.stack([np.interp(t, np.linspace(0, 1, len(edge)), edge[:, i]) for i in range(3)], axis=1) + rng.normal(size=(n, 3)) * 0.00022
            fan = side * (t - 0.42) * 0.95 + 0.10 * rng.normal(size=n)                # outward at the outer corner, a little inward at the inner one
            length = long * (0.55 + 0.45 * np.sin(np.pi * np.clip(0.12 + 0.80 * t, 0, 1))) * rng.uniform(0.70, 1.08, n)
            p, a = [root], np.radians(-14.0 if curl > 0 else 22.0) + 0.06 * rng.normal(size=n)
            for k in range(3):
                b = a + np.radians((0.0, 30.0, 52.0)[k]) * curl
                p.append(p[-1] + np.stack([np.cos(b) * np.cos(fan), np.cos(b) * np.sin(fan), np.sin(b) if curl > 0 else -np.abs(np.sin(b))], axis=1) * (length / 3.0)[:, None])
            q = np.stack(p, axis=1)
            out.append(_pack(rng, q, np.tile([0.94, 0.0, 0.34 * curl], (n, 1)), np.full(n, 0.00012 if curl > 0 else 0.00007), np.full(n, 0.08 if curl > 0 else 0.22), 0, bone))
    return np.concatenate(out)


# ---------------------------------------------------------------------- shaders; the caller puts the frame block, the light and the shadows in front
STRAND_VS = """
layout(std140) uniform Bones { vec4 u_bone[159]; };
uniform float u_wide, u_step;                // hairs one strand stands for; 1 / segments
uniform float u_texel;                       // width of the shadow map's texels [m]
in vec3 in_a, in_b, in_c, in_d, in_out;
in vec4 in_look;
in uvec4 in_bone;
in vec4 in_weight;
out vec3 v_pos, v_along, v_out, v_side;
out vec4 v_strand;                           // way along the hair, share of the strand's width that is hair, tone, 1 on the head
out vec2 v_whose;                            // side of the body the root is on, chance
vec4 row(ivec4 b) { return in_weight.x * u_bone[b.x] + in_weight.y * u_bone[b.y] + in_weight.z * u_bone[b.z] + in_weight.w * u_bone[b.w]; }
vec3 curve(float t) {                        // the cubic through the four points
    float a = 3.0 * t - 1.0, b = 3.0 * t - 2.0, c = t - 1.0;
    return -0.5 * a * b * c * in_a + 4.5 * t * b * c * in_b - 4.5 * t * a * c * in_c + 0.5 * t * a * b * in_d;
}
void main() {
    float t = float(gl_VertexID / 2) * u_step, side = float(gl_VertexID & 1) * 2.0 - 1.0;
    ivec4 b = 3 * ivec4(in_bone);
    vec4 r0 = row(b), r1 = row(b + 1), r2 = row(b + 2), q = vec4(curve(t), 1.0);
    vec3 s = curve(t + 0.02) - curve(t - 0.02);
    v_pos = vec3(dot(r0, q), dot(r1, q), dot(r2, q));
    v_along = normalize(vec3(dot(r0.xyz, s), dot(r1.xyz, s), dot(r2.xyz, s)));
    v_out = normalize(vec3(dot(r0.xyz, in_out), dot(r1.xyz, in_out), dot(r2.xyz, in_out)));
    vec3 view = u_own == 1 ? u_key.xyz : u_eye.xyz - v_pos;
    float pixel = u_own == 1 ? 1.5 * u_texel : 2.0 * length(view) * u_unproj.y * u_screen.y;
    float real = in_look.x * 0.0003 * u_wide * (1.0 - 0.6 * t * t), wide = max(real, pixel);
    v_side = normalize(cross(v_along, view) + 1e-7);
    v_pos += v_side * side * 0.5 * wide;
    v_strand = vec4(t, real / wide, in_look.y, in_look.z);
    v_whose = vec2(in_a.y, in_look.w);
    gl_Position = seen(v_pos);
    gl_ClipDistance[0] = v_pos.z - u_floor.x;
}
"""
SHADOW_FS = "#version 330\nuniform float u_cut;\nin vec2 v_whose;\nvoid main() { if (v_whose.x * u_cut > 0.0) discard; }\n"
STRAND_FS = """
uniform vec3 u_dye;
uniform float u_cut;                         // which half is taken off
uniform int u_samples;                       // of the target: a strand covers some of them, by chance, so that strands behind each other add up
in vec3 v_pos, v_along, v_out, v_side;
in vec4 v_strand;
in vec2 v_whose;
out vec4 o;
const float TILT = radians(2.0), ROUGH = 0.34;        // the scales on a hair lean by about 2 degrees
float hump(float x, float b) { return exp(-0.5 * x * x / (b * b)) / (b * 2.50662827); }

vec3 fibre(vec3 T, vec3 V, vec3 L, vec3 C, float shine, float back, float extra) {        // scattering toward V of light from L: R, TT (times back), TRT; extra: added to each width
    // sines and cosines of the two directions' tilt against the hair; cd: cosine of half the angle between the tilts; cp, ch: of the turn round the hair, and of half of it
    float sl = dot(T, L), sv = dot(T, V), both = sqrt(max((1.0 - sl * sl) * (1.0 - sv * sv), 1e-6)), cd = sqrt(clamp(0.5 + 0.5 * (both + sl * sv), 1e-4, 1.0));
    float cp = clamp((dot(L, V) - sl * sv) / both, -1.0, 1.0), ch = sqrt(0.5 + 0.5 * cp), b = ROUGH * ROUGH;
    const float F0 = 0.0465;                 // ((1 - n) / (1 + n))^2 at n = 1.55
    vec3 s = vec3(hump(sl + sv + 2.0 * TILT, b * sqrt(2.0) * max(ch, 0.05) + extra) * 0.25 * ch * fresnel(F0, sqrt(clamp(0.5 + 0.5 * dot(V, L), 0.0, 1.0))) * shine);
    if (back > 0.0) {
        float a = 1.0 / (1.19 / cd + 0.36 * cd), h = ch * (1.0 + a * (0.6 - 0.8 * cp)), f = fresnel(F0, cd * sqrt(clamp(1.0 - h * h, 0.0, 1.0)));
        s += back * hump(sl + sv - TILT, 0.5 * b + extra) * (1.0 - f) * (1.0 - f) * pow(C, vec3(0.5 * sqrt(clamp(1.0 - h * h * a * a, 0.0, 1.0)) / cd)) * exp(-3.65 * cp - 3.98);
    }
    float f = fresnel(F0, cd * 0.5);
    s += hump(sl + sv - 4.0 * TILT, 2.0 * b + extra) * (1.0 - f) * (1.0 - f) * f * pow(C, vec3(0.8 / cd)) * exp(17.0 * cp - 16.78);
    return s;
}

void main() {
    if (v_whose.x * u_cut > 0.0) discard;
    vec3 any = hash3(ivec3(ivec2(gl_FragCoord.xy), int(v_whose.y * 4095.0) + 4096 * int(u_screen.z * 1024.0)));
    float turn = any.x, t = clamp(v_strand.x, 0.0, 1.0);                          // at an edge the values are read a little outside the strand
    int all = samples(u_samples);
    cover(some(v_strand.y, any.yz, all));
    vec3 T = normalize(v_along), V = normalize(u_eye.xyz - v_pos), L = u_key.xyz, up = normalize(v_out);
    vec3 C = u_dye * exp2(3.0 * (v_strand.z - 0.5)) * mix(0.75, 1.15, t);
    float luma = max(dot(C, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
    vec3 N = normalize(V - T * dot(T, V) + 1e-5);                              // the slides' stand-in for a normal
    // how much hair lies between this point and the open: little at the tips, much at the roots and toward the far side
    float over = v_strand.w > 0.5 ? (1.0 - t) * (1.0 - 0.35 * v_whose.y) : 0.25 * (1.0 - t);
    float key = key_light(v_pos + 0.003 * L, L, 0.0, turn) * exp(-1.5 * over / max(dot(up, L) + 0.35, 0.18));
    vec3 light = vec3(0.0);
    if (key > 0.0) {
        light = fibre(T, V, L, C, 1.0, key, 0.0);
        light += sqrt(C) * max(dot(N, L) + 1.0, 0.0) / (4.0 * PI) * pow(C / luma, vec3(1.0 - key));
        light *= u_key_rgb.rgb * key;
    }
    float open = (v_strand.w > 0.5 ? mix(0.16, 1.0, pow(t, 0.8)) : 0.8) * mix(0.55, 1.0, 0.5 + 0.5 * dot(up, N));
    vec3 E = PI * sky_diffuse(normalize(N + 0.5 * up)) * open, R = PI * glossy(normalize(N + 0.35 * up), 0.55) * open;
    light += R * fibre(T, V, N, C, clamp(dot(N, V) + 1.0, 0.0, 1.0), 0.0, 0.2) + E * sqrt(C) * 2.0 / (4.0 * PI) * pow(C / luma, vec3(0.5));
    o = vec4(light, 1.0);
    if (lost) discard;
}
"""


class Hair:
    """All strands of one person on the graphics card, in random order, so that the first n of them are a fair sample."""

    LAYOUT = (("in_a", "3f", 12), ("in_b", "3f", 12), ("in_c", "3f", 12), ("in_d", "3f", 12), ("in_out", "3f", 12), ("in_look", "4f1", 4), ("in_bone", "4u1", 4), ("in_weight", "4f1", 4))

    def __init__(self, ctx, strands: np.ndarray, rng):
        assert STRAND.itemsize == sum(b for _, _, b in self.LAYOUT), STRAND.itemsize
        self.ctx, self.n, self.vaos = ctx, len(strands), {}
        self.width = float(strands["look"][:, 0].mean() / 255.0 * WIDEST)
        self.vbo = ctx.buffer(strands[rng.permutation(len(strands))].tobytes())

    def add_program(self, name: str, prog) -> None:
        fmt = " ".join(f if a in prog else f"{b}x" for a, f, b in self.LAYOUT)
        self.vaos[name] = self.ctx.vertex_array(prog, [(self.vbo, fmt + "/i", *[a for a, _, _ in self.LAYOUT if a in prog])])

    def draw(self, name: str, pixel: float, dense: float = 0.45) -> None:
        """`pixel`: width [m] of a picture element where the hair is. A strand has to cover `dense` of it, or fewer strands stand for more hairs each."""
        n = int(self.n * np.clip(self.width / (dense * pixel), 0.04, 1.0)) if self.n else 0
        if n:
            vao = self.vaos[name]
            vao.program["u_wide"].value, vao.program["u_step"].value = self.n / n, 1.0 / SEGMENTS
            vao.render(self.ctx.TRIANGLE_STRIP, vertices=2 * SEGMENTS + 2, instances=n)
