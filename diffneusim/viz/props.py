"""The solid markers of a picture (markers.py) in the realistic look: they stand in the scene with the bodies, cast and catch shadows, show in a glossy
floor and take the place's light. What one can see through (alpha below 1: what a thing hides as a whole, both walls of a ball together) covers its share
of the samples of each pixel, spread evenly over them and over the renders that make up a picture, and lets the rest of the light by. That needs no order
of drawing.

MATERIAL_GLSL is what things are made of, for these markers and for a record's own geoms (their optional key `material`)."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Sequence

import numpy as np

from diffneusim.viz import batch as B
from diffneusim.viz import markers as K
from diffneusim.viz import meshes as M

PANEL_UNIT = 2                            # texture unit of a panel's picture
CORD = 0.01                               # lines with a smaller radius than this are cords [m]
JOLT, TWIST = 1.5, 8.0                    # nor does one whose speed is another than a picture earlier, by more than half of it and this much [m/s], [rad/s]
CLOSED = ("sphere", "box", "cylinder", "cone")
ROUND = ("cylinder", "line", "cord", "cone", "ring")                       # how these are turned round their axis does not show
GLASS = K.MATERIALS.index("glass")
IMAGES = 16                               # pictures kept on the graphics card beyond those in use


def _ball_faces() -> str:
    """The panels of a football near the octant of positive coordinates, for a direction folded into it: a truncated icosahedron's 12 pentagons lie
    round the icosahedron's corners, its 20 hexagons round the dodecahedron's. Each axis over its face's distance from the middle, in the hexagons' units."""
    g = 0.5 * (1.0 + 5.0 ** 0.5)
    five = np.array([(0, 1, g), (1, g, 0), (g, 0, 1)]) / np.hypot(1.0, g)
    six = np.array([(1, 1, 1), (1 / g, 0, g), (-1 / g, 0, g), (0, g, 1 / g), (0, g, -1 / g), (g, 1 / g, 0), (g, -1 / g, 0)]) / 3.0 ** 0.5
    far = ((125.0 + 41.0 * 5.0 ** 0.5) / 10.0) ** 0.5 / (3.0 * (7.0 + 3.0 * 5.0 ** 0.5) / 2.0) ** 0.5
    rows = ", ".join("vec3({:.7f}, {:.7f}, {:.7f})".format(*v) for v in (*(five / far), *six))
    return f"const vec3 PANELS[10] = vec3[10]({rows});         // the first three: pentagons\n"


MATERIAL_GLSL = "".join(f"#define {name.upper()} {k}\n" for k, name in enumerate(K.MATERIALS)) + _ball_faces() + """
struct Thing { vec3 at, unit, size; mat3 turn; float edge; };        // a place on it [m] and on its unit mesh, its axes' lengths, their directions, the radius of a box's edges [m]
void football(inout Surface s, Thing t) {    // stitched panels of coated leather, the pentagons dark
    vec3 d = normalize(t.unit), side = 2.0 * step(0.0, d) - 1.0, q = abs(d);
    float first = -1.0, second = -1.0;
    int a = 0, b = 0;
    for (int i = 0; i < 10; ++i) {
        float h = dot(q, PANELS[i]);
        if (h > first) { second = first; b = a; first = h; a = i; } else if (h > second) { second = h; b = i; }
    }
    vec3 across = PANELS[a] - PANELS[b];
    across -= q * dot(q, across);            // on the ball, away from the seam
    float x = (first - second) / max(length(across), 1e-4) * t.size.x, near = detail(0.004, t.at), wear = fbm(t.at * 40.0, 3);
    vec4 grain = dnoise(t.at * 1500.0);
    s.color = (a < 3 ? vec3(0.016) : s.color) * (0.90 + 0.16 * wear) * (1.0 - 0.72 * near * exp(-x * x / 1.2e-6));
    s.n = normalize(s.n - t.turn * (side * normalize(across + 1e-5)) * near * (0.85 * exp(-x / 0.0011) + 0.10 * exp(-x / 0.006)) - 0.05 * detail(0.0012, t.at) * grain.yzw);
    s.rough = 0.40 + 0.14 * wear; s.coat = 0.30; s.coat_rough = 0.24; s.cn = s.n;
}
void basketball(inout Surface s, Thing t) {  // pebbled leather, eight panels between black channels: two great circles and two loops
    vec3 d = normalize(t.unit);
    float loop_ = length(d.yz / vec2(0.925, 0.707));
    vec3 g = vec3(0.0, d.yz / vec2(0.8556, 0.5)) / max(loop_, 1e-3);
    g -= d * dot(d, g);
    float x = min(min(abs(d.x), abs(d.z)), abs(loop_ - 1.0) / max(length(g), 0.2)) * t.size.x, px = fwidth(x), wear = fbm(t.at * 30.0, 3), off = (x - 0.0036) / 0.0011;
    float channel = 1.0 - smoothstep(0.0028 - 0.5 * px, 0.0034 + 0.5 * px, x), rim = exp(-off * off);
    vec4 pebble = dnoise(t.at * 620.0), fine = dnoise(t.at * 1400.0);
    float near = detail(0.0022, t.at) * (1.0 - channel);
    s.color = mix(s.color * (0.86 + 0.24 * wear) * (1.0 + 0.30 * near * (pebble.x - 0.5)), vec3(0.014), channel);
    s.n = normalize(s.n - near * (0.30 * pebble.yzw + 0.10 * fine.yzw) - 0.25 * rim * detail(0.004, t.at) * normalize(dFdx(x) * dFdx(s.p) + dFdy(x) * dFdy(s.p) + 1e-9));
    s.rough = 0.52 + 0.12 * wear; s.coat = 0.12; s.coat_rough = 0.35; s.cn = s.n;
    s.cavity = 1.0 - 0.45 * channel - 0.25 * near * (1.0 - smoothstep(0.2, 0.5, pebble.x));
}
void wood(inout Surface s, Thing t) {        // sheets of plywood: fibres along the longest side
    vec3 l = t.size, along = l.x >= l.y && l.x >= l.z ? vec3(1.0, 0.0, 0.0) : l.y >= l.z ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0);
    vec3 q = t.at * mix(vec3(210.0), vec3(5.0), along), w = t.at * mix(vec3(24.0), vec3(1.6), along);
    float fibre = fbm(q, 4), wave = fbm(w, 4), near = detail(0.006, t.at);
    s.color *= (0.72 + 0.40 * wave) * (1.0 + 0.45 * near * (fibre - 0.45));
    s.n = normalize(s.n - 0.05 * near * dnoise(q * 1.7).yzw * (1.0 - along));
    s.rough = 0.50 + 0.15 * fibre; s.coat = 0.30; s.coat_rough = 0.28; s.cn = s.n;
}
void make(inout Surface s, int kind, Thing t) {              // s comes with its place, normal and colour
    if (t.edge > 0.0) {                      // a box's edges are a little round: they catch the light
        vec3 k = t.turn * (clamp(1.0 - (t.size - abs(t.at)) / t.edge, 0.0, 1.0) * (2.0 * step(0.0, t.at) - 1.0));
        s.n = s.cn = normalize((dot(k, s.n) < 0.0 ? -k : k) + 1e-6 * s.n);        // the far wall of what one sees through shows its inside
    }
    s.rough = 0.38; s.coat = 0.35; s.coat_rough = 0.14;      // plastic, or paint
    if (kind == MATTE) { s.rough = 0.68; s.coat = 0.0; }
    if (kind == FOOTBALL) football(s, t);
    if (kind == BASKETBALL) basketball(s, t);
    if (kind == METAL) { s.metal = 1.0; s.coat = 0.0; s.rough = 0.24 + 0.16 * fbm(t.at * 60.0, 3); }
    if (kind == WOOD) wood(s, t);
    if (kind == GLASS) { s.rough = 0.04; s.coat = 0.0; }
    if (kind == RUBBER) {
        vec4 crumb = dnoise(t.at * 700.0);
        float near = detail(0.0018, t.at);
        s.color *= 1.0 + 0.6 * near * (crumb.x - 0.5);
        s.n = normalize(s.n - 0.14 * near * crumb.yzw);
        s.rough = 0.80; s.coat = 0.0;
    }
}
"""

SHARE_GLSL = """
flat in vec4 v_rgba;
flat in vec3 v_more;
flat in int v_walls;                         // 2: one looks through two walls of it, the near one and the far one, which together hide v_rgba.a; 0: only the near one shows; 1: it is one
const float TURNS[8] = float[8](0.41421356, 0.73205081, 0.23606798, 0.64575131, 0.31662479, 0.60555128, 0.12310563, 0.35889894);        // of the square roots of primes: evenly spread over the renders, also of two things together
float wall() { return v_walls == 2 ? 1.0 - sqrt(max(1.0 - v_rgba.a, 0.0)) : v_walls == 0 && !gl_FrontFacing ? 0.0 : v_rgba.a; }        // how much one wall hides
int covered(int all) {                       // which of the pixel's `all` samples this wall covers
    int thing = int(v_more.z);
    float a = v_rgba.a, near = v_walls == 2 ? wall() : a;
    vec2 part = gl_FrontFacing || v_walls == 1 ? vec2(0.0, near) : vec2(near, a);         // the samples in line: the near wall's, the far wall's, what is left open
    float at = fract(dot(floor(gl_FragCoord.xy), vec2(0.7548776662, 0.5698402910)) + hash3(ivec3(thing, 3, 1)).x + 0.6180339887 * u_lens.z);
    int from = int(fract(hash3(ivec3(ivec2(gl_FragCoord.xy), thing)).y + TURNS[thing & 7] * u_lens.z) * float(all)), mask = 0;
    for (int i = 0; i < all; ++i) {
        float x = (float((i + from) % all) + at) / float(all);
        if (x >= part.x && x < part.y) mask |= 1 << i;
    }
    return mask;
}
"""
SHEER_SHADOW_FS = SHARE_GLSL + "void main() { if (covered(1) == 0) discard; }\n"
VEIL_FS = SHARE_GLSL + """                    // brings its share of the picture as it was, u_done, back over what was drawn later behind it
uniform sampler2D u_done;
uniform ivec2 u_corner;
out vec4 o;
void main() { o = wall() * vec4(texelFetch(u_done, ivec2(gl_FragCoord.xy) - u_corner, 0).rgb, 1.0); }
"""


def edges(size: np.ndarray) -> np.ndarray:
    """(N,) radius of the round edges of boxes with these half sizes (N, 3) [m]."""
    return np.minimum(0.004, 0.2 * np.min(size, axis=-1))


def _mesh(key: tuple) -> tuple:
    name = key[0]
    if name == "sphere":
        return M.unit_sphere(40, 64)
    if name == "cylinder":                                            # closed at both ends
        v, n, f = M.frustum(1.0, 1.0, 48)
        return v - np.array([0.0, 0.0, 0.5], dtype=np.float32), n, f
    if name in ("line", "cord"):                                      # there may be thousands
        return M.unit_cylinder(8)
    if name == "quad":
        v, _, f = M.unit_quad()
        return v, np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (len(v), 1)), f
    return {"ring": lambda: M.unit_ring(key[1], 96), "cone": lambda: M.frustum(1.0, key[1], 48), "box": M.unit_box, "triangle": M.unit_triangle}[name]()


def hulls(mesh: tuple, models: np.ndarray) -> tuple:
    """Boxes and balls that hold copies of a unit mesh: (N, 3) middles, (N, 3, 3) half axes in the columns, (N,) radii."""
    name = mesh[0]
    if name == "cone":                                                # stands on its origin
        half, middle, round_ = (max(1.0, mesh[1]),) * 2 + (0.5,), models[:, :3, 3] + 0.5 * models[:, :3, 2], True
    else:
        half = {"box": (1.0, 1.0, 1.0), "sphere": (1.0, 1.0, 1.0), "quad": (0.5, 0.5, 0.0), "ring": (1.0, 1.0, 0.0), "triangle": (1.0, 0.65, 0.0)}.get(name, (1.0, 1.0, 0.5))
        middle, round_ = models[:, :3, 3], name in ("cylinder", "line", "cord", "ring")
    axes = models[:, :3, :3] * np.array(half)
    l = np.linalg.norm(axes, axis=1)
    if name == "sphere":
        return middle, axes, l.max(axis=1)
    return middle, axes, np.sqrt((l[:, :2].max(axis=1) ** 2 if round_ else (l[:, :2] ** 2).sum(axis=1)) + l[:, 2] ** 2)


def about(held: tuple, turn: np.ndarray) -> tuple:
    """One box along the axes in the columns of `turn` about all that `hulls` gave."""
    at, half = held[0] @ turn, np.abs(turn.T @ held[1]).sum(axis=2)
    lo, hi = (at - half).min(axis=0), (at + half).max(axis=0)
    return (turn @ (0.5 * (lo + hi)))[None], (turn * 0.5 * (hi - lo))[None], np.linalg.norm(0.5 * (hi - lo), keepdims=True)


def _turn(a: np.ndarray, b: np.ndarray, round_: bool) -> np.ndarray:
    """(N, 3) rotation vectors that take the axes a (N, 3, 3), in the columns, to b; of a round thing only its third axis. NaN near half a turn: it could be
    either way round."""
    if round_:
        x, c = np.cross(a[:, :, 2], b[:, :, 2]), (a[:, :, 2] * b[:, :, 2]).sum(axis=1)
    else:
        R = b @ np.swapaxes(a, 1, 2)
        x, c = 0.5 * np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1), 0.5 * (np.trace(R, axis1=1, axis2=2) - 1.0)
    s = np.linalg.norm(x, axis=1)
    angle = np.arctan2(s, c)
    return x * np.where(angle < 2.8, angle / np.maximum(s, 1e-9), np.nan)[:, None]


def _turned(w: np.ndarray) -> np.ndarray:
    """(N, 3, 3) the rotations by the rotation vectors w (Rodrigues)."""
    angle = np.linalg.norm(w, axis=1)
    x, y, z = (w / np.maximum(angle, 1e-12)[:, None]).T
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], axis=1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(angle)[:, None, None] * k + (1.0 - np.cos(angle))[:, None, None] * (k @ k)


def paces(new: np.ndarray, old: np.ndarray, was: np.ndarray, seconds: float, round_: bool) -> tuple:
    """How copies of a mesh, (N, 4, 4) models, have moved since the picture before, `seconds` ago, when they were `old` with the paces `was`: (N, 9) middle
    [m/s], rotation [rad/s], lengths of the axes [m/s], NaN where it cannot be told; and the same with 0 for what is not to be believed. A list of markers
    does not say which is which: what is in its old place stands still, and the others, if equally many are left, are taken in order. If one was put
    elsewhere, or the list has shifted, its pace does not fit what it was a picture earlier."""
    place = {m.tobytes(): i for i, m in enumerate(old)}
    at = np.array([place.get(m.tobytes(), -1) for m in new])
    left, gone = np.flatnonzero(at < 0), np.setdiff1d(np.arange(len(old)), at)
    pace = np.zeros((len(new), 9))
    seen = pace.copy()
    pace[left] = np.nan
    if len(left) == len(gone) > 0:
        a, b, v0 = old[gone].astype(np.float64), new[left].astype(np.float64), was[gone]
        la, lb = (np.linalg.norm(m[:, :3, :3], axis=1) for m in (a, b))
        pace[left] = v = np.hstack([b[:, :3, 3] - a[:, :3, 3], _turn(a[:, :3, :3] / la[:, None], b[:, :3, :3] / lb[:, None], round_), lb - la]) / seconds
        size = lambda x: np.linalg.norm(x, axis=1)
        steady = lambda k, slack: size(v[:, k] - v0[:, k]) <= 0.5 * np.maximum(size(v[:, k]), size(v0[:, k])) + slack            # NaN: no
        moves = steady(slice(0, 3), JOLT) & steady(slice(6, 9), JOLT) & (size(v[:, :3]) < B.FASTEST)
        believed = np.where(moves[:, None], v, 0.0)
        believed[~steady(slice(3, 6), TWIST), 3:6] = 0.0
        seen[left] = believed
    return pace, seen


class _Group:
    """The copies of one mesh that are drawn together: equally sheer, and with one picture if they are panels."""

    def __init__(self, mesh: tuple, sheer: bool, image, parts: list):
        self.mesh, self.sheer, self.image = mesh, sheer, image
        self.walls = 2 if mesh[0] in CLOSED else 1                    # how many of them one looks through
        self.models = np.concatenate([p[0] for p in parts])
        self.rgba, self.kind = (np.concatenate([np.broadcast_to(p[k], (len(p[0]), *np.shape(p[k]))) for p in parts]).astype(np.float32) for k in (1, 2))
        self.edge = edges(np.linalg.norm(self.models[:, :3, :3], axis=1)) if mesh[0] == "box" else -1.0 if mesh[0] == "cord" else 0.0
        self.paint = np.concatenate([p[3] for p in parts])            # what lies flat on the ground is painted on what one sees of it: on sand, snow and blades
        self.wide = 2.0 * float(np.linalg.norm(self.models[:, :3, 0], axis=1).max()) if mesh[0] in ("line", "cord") else np.inf        # how thick lines are [m]
        self.first = 0                                                # its first copy's number among all that one sees through
        self.pace, self.rate = np.full((len(self.models), 9), np.nan), None        # how they move, and what of it blurs them, if anything (see `paces`)
        self.batch, self.hull = None, None

    def at(self, t: float) -> np.ndarray:
        """The models `t` seconds after the picture's own time."""
        if self.rate is None or t == 0.0:
            return self.models
        out = self.models.copy()
        long = np.linalg.norm(out[:, :3, :3], axis=1)
        out[:, :3, :3] = _turned(t * self.rate[:, 3:6]) @ (out[:, :3, :3] * np.maximum(1.0 + t * self.rate[:, 6:] / long, 0.05)[:, None])
        out[:, :3, 3] += t * self.rate[:, :3]
        return out


class Props:
    """The solid markers of one picture. `set` takes them, `pose` moves them to an instant of the exposure, `draw` draws them with one of the programs of
    realistic.Realistic: "rigid_*" as the bodies' geoms, "sheer_*" and "panel_*" (props.MATERIAL_GLSL)."""

    def __init__(self, ctx, progs: dict):
        self.ctx, self.progs = ctx, progs
        self.pool: dict[tuple, list] = {}                             # mesh -> its batches
        self.images: OrderedDict = OrderedDict()                      # a picture's key -> its texture
        self.groups: list[_Group] = []
        self.key = b""                                                # tells the markers of two pictures apart
        self.frame, self.dt, self.ground_z = None, 0.0, 0.0

    def set(self, markers: Sequence, frame: int, dt: float, ground_z: float, frame_of=None) -> None:
        """The markers of the picture of this frame. Those that move steadily from picture to picture go on at that pace during the exposure. `frame_of`: the
        (4, 4) pose of the coordinates they are given in, the world's if None."""
        parts: OrderedDict = OrderedDict()
        for m in markers:
            mesh, models = K.marker_models(m, ground_z)
            if len(models) == 0:
                continue
            models = models if frame_of is None else (frame_of @ models).astype(np.float32)
            mesh = ("cord" if m.radius < CORD else "line",) if isinstance(m, K.LineSetMarker) else (mesh[0], round(float(np.clip(mesh[1], 0.0, 0.99 if mesh[0] == "ring" else np.inf)), 3)) if len(mesh) > 1 else mesh
            image = self._image(m.image) if isinstance(m, K.QuadMarker) else None
            colour = (1.0, 1.0, 1.0) if image is not None else tuple(float(c) for c in m.color[:3])
            middle, axes, _ = hulls(mesh, models)
            high = np.abs(axes[:, 2]).sum(axis=1)
            flat = (high < 0.01) & (middle[:, 2] + high - ground_z < 0.02)
            kind = K.MATERIALS.index(getattr(m, "material", "") or ("matte" if isinstance(m, (K.RingMarker, K.TriangleMarker, K.LineSetMarker)) or bool(flat.all()) else "plastic"))
            sheer = "glass" if kind == GLASS and m.alpha < 0.999 else m.alpha < 0.999 or mesh[0] == "cord"
            parts.setdefault((mesh, sheer, image), []).append((models, (*colour, float(m.alpha)), float(kind), flat))
        groups = [_Group(*what, rows) for what, rows in parts.items()]
        key = b"".join(x for g in groups for x in (repr((g.mesh, g.sheer, g.image)).encode(), g.models.tobytes(), g.rgba.tobytes(), g.kind.tobytes()))
        if (int(frame), key) == (self.frame, self.key):               # the same picture once more
            return
        before = {(g.mesh, g.sheer, g.image): g for g in self.groups}
        gap = 0 if self.frame is None else int(frame) - self.frame
        self.groups, self.frame, self.dt, self.key, self.ground_z, used, first = groups, int(frame), dt, key, ground_z, {}, 0
        for g in groups:
            mesh, sheer, image = g.mesh, g.sheer, g.image
            old = before.get((mesh, sheer, image))
            if old is not None and 0.0 < gap * dt < 0.15:
                g.pace, seen = (np.zeros((len(g.models), 9)),) * 2 if np.array_equal(old.models, g.models) else paces(g.models, old.models, old.pace, gap * dt, mesh[0] in ROUND)
                g.rate = seen if seen.any() else None
            if sheer:
                g.first, first = first, first + len(g.models)
            i = used[mesh] = used.get(mesh, -1) + 1
            shelf = self.pool.setdefault(mesh, [])
            if i == len(shelf):
                shelf.append(B.RigidBatch(self.ctx, [_mesh(mesh)], {}))
            g.batch = shelf[i]
        for k in list(self.images):                                   # the oldest first
            if len(self.images) <= IMAGES + sum(g.image is not None for g in self.groups):
                break
            if all(g.image != k for g in self.groups):
                self.images.pop(k).release()

    @property
    def sheer(self) -> bool:
        return any(g.sheer for g in self.groups)

    def _image(self, picture: np.ndarray) -> tuple:
        a = np.ascontiguousarray(picture, dtype=np.uint8)
        assert a.ndim == 3 and a.shape[2] == 3 and a.shape[0] > 0 and a.shape[1] > 0, a.shape
        key = (a.shape, hashlib.blake2b(a.tobytes(), digest_size=8).digest())
        if key not in self.images:
            t = self.images[key] = self.ctx.texture((a.shape[1], a.shape[0]), 3, a.tobytes(), alignment=1)
            t.repeat_x = t.repeat_y = False
            t.build_mipmaps()
            t.anisotropy = 8.0
        self.images.move_to_end(key)
        return key

    def pose(self, t: float) -> list:
        """Everything where it is at clip time t (frames). Returns what may cast a shadow, as `hulls`: all but what lies flat on the ground."""
        for g in self.groups:
            if g.rate is not None or g.hull is None:
                models = g.at((t - self.frame) * self.dt)
                table = B.geom_table(models, g.rgba, g.kind, g.edge)
                table[:, 6, 3] = g.paint
                g.batch.update(table)
                c, a, r = hulls(g.mesh, models)
                high = np.abs(a[:, 2]).sum(axis=1)
                up = np.isfinite(c).all(axis=1) & ((high >= 0.01) | (c[:, 2] + high > self.ground_z + 0.02))
                g.hull = c[up], a[up], r[up]
        return [g.hull for g in self.groups]

    def draw(self, kind: str, unit: int, least: float, copies: int) -> None:
        """Draw with the programs of a pass (Realistic._bodies), each thing `copies` times; `unit`: the texture unit of their tables; `least`: lines thinner than
        this [m] are left out."""
        for g in self.groups:
            if (kind == "g" and g.sheer) or (kind == "veil" and (not g.sheer or g.sheer == "glass")) or g.wide < least \
                    or kind in ("lit", "glass") and (kind == "glass") != (g.sheer == "glass"):      # what is sheer finds its light by itself; glass comes last
                continue
            name = "glass_lit" if kind == "glass" else "panel_lit" if kind == "lit" and g.image is not None else ("sheer_" if g.sheer else "rigid_") + kind
            if name not in g.batch.vaos:
                g.batch.add_program(name, self.progs[name])
            g.batch.table.use(unit)
            if not name.startswith("rigid"):
                for k, v in (("u_first", g.first), ("u_walls", g.walls)):
                    if k in self.progs[name]:
                        self.progs[name][k].value = v
            if g.image is not None:
                self.images[g.image].use(PANEL_UNIT)
            if np.isfinite(g.wide):                                   # one does not see into a line
                self.ctx.enable(self.ctx.CULL_FACE)
                self.ctx.cull_face = "back"
            g.batch.draw(name, instances=len(g.models) * copies)
            self.ctx.disable(self.ctx.CULL_FACE)
