"""Batched drawing: every rigid geom of a clip in one draw call, every muscle of a pose in one instanced draw call.

Rigid geoms: `RigidBatch` holds all meshes of a clip in one vertex buffer whose vertices carry their geom's index; the vertex shader reads
that geom's model matrix, normal matrix and colour from a float texture with one row per geom (`geom_table` fills it for one pose, `TABLE_GLSL`
reads it).

Muscles: `muscle_rings` turns the path points and activation rows of one pose into one flat array of cross-sections, `RING` floats each. The
vertex shader sweeps them into tubes: instance i is the tube piece between ring i and ring i + 1 (`TubeBatch`), so no tube vertex is ever
built on the CPU. Same geometry as `meshes.swept_tube` along the smoothed path (tests/test_viz_batch.py compares the two).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Series tendon radius as a fraction of the belly radius scaled at the full path length: keeps the tendon thin and, referenced to the slowly
# varying l_mtu (not l_ce), non-bulging when the fibre contracts.
MTU_TENDON_R_FRAC = 0.4
# The belly volumetric coefficient V/pi (m^3) is O(1e-6..1e-3). A legacy .dnrec stored a sqrt(Fmax) RADIUS (a length) in this slot instead;
# anything above this bound is that stale convention, not a volume, so the record must be regenerated.
MTU_LEGACY_RADVOL_MAX = 2.0e-3
# Belly-radius clamp [m]: the lower bound keeps thin muscles visible, the upper one saturates the isovolumetric bulge sqrt(V/(pi l_ce)) as l_ce -> 0.
MTU_BELLY_R_MIN, MTU_BELLY_R_MAX = 0.002, 0.11
SPINDLE = 0.4909                                 # the volume of a spindle with radius (1 - t^2)^1.25, -1 < t < 1, over that of the cylinder round it
TENDON_COLOR = np.array([0.94, 0.94, 0.92])
ACTIVATION_LOW = np.array([1.00, 0.80, 0.82])    # light pink (a = 0): clearly muscle, not tendon
ACTIVATION_HIGH = np.array([0.60, 0.00, 0.02])   # deep red (a = 1)

TUBE_SEG = 14        # vertices around a tube
# Floats per ring: centre 3, radius | tangent 3, dR/ds | wide axis 3, arc | colour 3, cap | belly weight, activation, muscle, path length | belly radius, tendon radius
RING = 22
CAP_START, CAP_END = 1.0, 2.0     # ring kinds: 0 on the tube, a cap ring is the centre of the closing disc at that end


# ------------------------------------------------------------------ rigid geoms
# A table's rows stand in blocks of this many, side by side: no texture may be longer than the driver's limit, which OpenGL 3.3 sets at 1024 or more.
TABLE_ROWS = 1024
TABLE_GLSL = f"""
vec4 table_cell(sampler2D t, int row, int k) {{ return texelFetch(t, ivec2(8 * (row / {TABLE_ROWS}) + k, row % {TABLE_ROWS}), 0); }}
"""


FASTEST = 60.0                            # what moves faster from one frame or picture to the next was put elsewhere: it is not on its way, and leaves no blur [m/s]


def put_elsewhere(a: np.ndarray, b: np.ndarray, most: float, figure: Sequence[int]) -> np.ndarray:
    """(B,) which bodies are farther than `most` [m] apart in the poses a and b of two frames in a row: they did not go there. The bodies `figure` hang
    together: where one of them was put elsewhere, all were."""
    far, figure = np.linalg.norm(b[:, :3] - a[:, :3], axis=1) > most, np.asarray(figure, dtype=int)
    far[figure] |= far[figure].any()
    return far


def pose_at(poses: np.ndarray, t: float, most: float = np.inf, figure: Sequence[int] = ()) -> np.ndarray:
    """(B, 7) body poses at clip time t in frames; between two frames positions and quaternions are blended. A body that has no pose in one of them
    (NaN: the simulation blew up), or was put elsewhere from one to the other, is as in the nearer one."""
    i = int(t)
    if t == i:
        return poses[i]
    a, b = poses[i], poses[i + 1]
    q = np.where(np.einsum("ij,ij->i", a[:, 3:], b[:, 3:])[:, None] < 0.0, -b[:, 3:], b[:, 3:])      # q and -q are one rotation: take the near one
    out = a + (t - i) * (np.concatenate([b[:, :3], q], axis=1) - a)
    out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    lost = ~np.isfinite(out).all(axis=1) | put_elsewhere(a, b, most, figure)
    out[lost] = poses[int(t + 0.5)][lost]
    return out.astype(np.float32)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of (..., 4) quaternions [w, x, y, z]."""
    aw, ax, ay, az = (a[..., k] for k in range(4))
    bw, bx, by, bz = (b[..., k] for k in range(4))
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions -> (..., 3, 3) rotations."""
    w, x, y, z = (q[..., k] for k in range(4))
    m = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def geom_models(pos, quat, local_pos, local_quat, scale) -> np.ndarray:
    """(G, 4, 4) model matrices: body pose, then the geom's local pose, then its scale."""
    R = quat_to_mat3(quat_mul(quat, local_quat))
    m = np.zeros((len(pos), 4, 4), dtype=np.float32)
    m[:, :3, :3] = R * scale[:, None, :]
    m[:, :3, 3] = pos + np.einsum("gij,gj->gi", quat_to_mat3(quat), local_pos)
    m[:, 3, 3] = 1.0
    return m


def geom_table(models: np.ndarray, rgba: np.ndarray, kind=0.0, edge=0.0) -> np.ndarray:
    """(G, 8, 4) texels per geom: the model matrix's 4 columns, the normal matrix's 3 columns (beside them, for the realistic look: `kind`, the material;
    `edge`, the radius of a box's edges [m], or -1 for a cord; and a place for the caller, 0), the colour (alpha < 0 hides the geom). A geom that is nowhere
    (NaN) is hidden."""
    t = np.zeros((len(models), 8, 4), dtype=np.float32)
    t[:, 0:4, :] = np.swapaxes(models, 1, 2)
    m = models[:, :3, :3]
    flat = np.linalg.det(m) == 0.0
    if flat.any():                                         # a geom without thickness: its cofactors point the same way, whatever their length
        t[~flat, 4:7, :3] = np.linalg.inv(m[~flat])
        a, b, c = np.moveaxis(m[flat], 2, 0)
        t[flat, 4:7, :3] = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1)
    else:
        t[:, 4:7, :3] = np.linalg.inv(m)                   # columns of the inverse transpose = rows of the inverse
    t[:, 4, 3], t[:, 5, 3] = kind, edge
    t[:, 7, :] = rgba
    lost = ~np.isfinite(t).all(axis=(1, 2))
    t[lost] = 0.0
    t[lost, 7, 3] = -1.0
    return t


class RigidBatch:
    """All meshes of one clip in one vertex buffer; `update` sets a pose, `draw` renders every geom of a kind in one call."""

    def __init__(self, ctx, meshes: Sequence[tuple], progs: dict):
        self.ctx = ctx
        self.n = len(meshes)
        counts = np.array([len(m[0]) for m in meshes], dtype=np.int64)
        self.first = np.concatenate([[0], np.cumsum([len(m[2]) for m in meshes])]).astype(int)   # index range of each geom
        base = np.concatenate([[0], np.cumsum(counts)])
        dt = np.dtype([("p", "f4", 3), ("n", "f4", 3), ("g", "i4")])
        v = np.zeros(int(base[-1]), dtype=dt)
        idx = np.empty(int(self.first[-1]), dtype="i4")
        for i, (p, n, f) in enumerate(meshes):
            s = slice(int(base[i]), int(base[i + 1]))
            v["p"][s], v["n"][s], v["g"][s] = p, n, i
            idx[self.first[i]:self.first[i + 1]] = f.astype(np.int64) + base[i]
        self.vbo, self.ibo = ctx.buffer(v.tobytes()), ctx.buffer(idx.tobytes())
        self.table = self.was = None                         # this pose's placements; those of the pose before (`turn`)
        self._reserve(max(self.n, 1))
        self.vaos = {}
        for name, prog in progs.items():
            self.add_program(name, prog)

    def _reserve(self, rows: int) -> None:
        for t in (self.table, self.was):
            if t is not None:
                t.release()
        self.rows = rows
        self.table, self.was = self._table(), None

    def _table(self):
        t = self.ctx.texture((8 * -(-self.rows // TABLE_ROWS), min(self.rows, TABLE_ROWS)), 4, dtype="f4")
        t.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        return t

    def turn(self) -> None:
        """The pose loaded last becomes the one before (`was`); the next update writes the other table."""
        self.table, self.was = self.was or self._table(), self.table

    def add_program(self, name: str, prog) -> None:
        fmt = [("in_pos", "3f", 0), ("in_normal", "3f", 12), ("in_geom", "1i", 24)]
        vao = self.ctx.vertex_array(prog, [], self.ibo)
        for attr, f, off in fmt:
            if attr in prog:
                vao.bind(prog[attr].location, "i" if f.endswith("i") else "f", self.vbo, f, offset=off, stride=28)
        self.vaos[name] = vao

    def update(self, table: np.ndarray) -> None:
        """Load a table: one row per geom, or, for a batch of one mesh, one row per copy of it."""
        assert table.shape[1:] == (8, 4) and (len(table) == self.n or self.n == 1), (table.shape, self.n)
        if len(table) > self.rows:
            self._reserve(2 * len(table))
        for block, first in enumerate(range(0, len(table), TABLE_ROWS)):
            part = np.ascontiguousarray(table[first:first + TABLE_ROWS], dtype="f4")
            self.table.write(part.tobytes(), viewport=(8 * block, 0, 8, len(part)))

    def draw(self, name: str, geom: Optional[int] = None, instances: int = 1) -> None:
        """Every geom, or one geom's index range (a translucent geom is drawn on its own, in order), or `instances` copies of a batch's only mesh."""
        if geom is None:
            self.vaos[name].render(instances=instances)
        else:
            self.vaos[name].render(vertices=int(self.first[geom + 1] - self.first[geom]), first=int(self.first[geom]))

    def release(self) -> None:
        for x in (*self.vaos.values(), self.vbo, self.ibo, self.table, self.was):
            if x is not None:
                x.release()


# ---------------------------------------------------------------------- muscles
@dataclass(frozen=True)
class MuscleStyle:
    """What a record leaves open about the shape of a muscle and its tendon."""
    merge: tuple = (0.04, 0.003, 0.010)     # they run into each other over this share of the belly on either side of the split, at least and at most so far [m]
    lead: float = 0.5                       # the share of the tendon that lies before the belly, on the side of the muscle's origin
    tendon: float = MTU_TENDON_R_FRAC       # the tendon's radius as a share of sqrt(V / (pi l_mtu)),
    thin: float = 0.0015                    # and the least it may be [m]
    tip: float = 0.0                        # its ends narrow over this many of its radii
    slender: float = 0.0                    # 0: the belly is as long as the fibres, and swells over the whole path. Else it swells between its own ends, and takes
    most: float = 0.7                       # in some of the tendon (`sheets`): until it is so many times as long as wide, or this share of the muscle's length
    stout: float = 2.0                      # a belly is at least so many times as long as wide, a spindle and never a round bead


@dataclass
class MuscleSplit:
    """The belly / tendon split of every drawn muscle of one pose (K muscles, P path points in one flat list)."""
    muscle: np.ndarray      # (K,) index in the record
    pts: np.ndarray         # (P, 3) world path points, muscle after muscle
    seglen: np.ndarray      # (P,) length from each point to the next; 0 at a muscle's last point
    arc: np.ndarray         # (P,) length from the muscle's first point
    start: np.ndarray       # (K + 1,) first path point of each muscle
    length: np.ndarray      # (K,) drawn path length
    activation: np.ndarray  # (K,)
    rad_vol: np.ndarray     # (K,) V / pi [m^3]
    l_mtu: np.ndarray       # (K,)
    l_ce: np.ndarray        # (K,)
    belly_lo: np.ndarray    # (K,) belly start along the path
    belly_hi: np.ndarray    # (K,) belly end
    away: Optional[np.ndarray] = None       # (K, 3) which way the belly's flat side faces

    def pick(self, pieces: np.ndarray) -> np.ndarray:
        """(P,) of a table (M, MAX) with one value per path segment; 1 at a muscle's last point."""
        n = np.diff(self.start)
        out = pieces[np.repeat(self.muscle, n), np.arange(len(self.pts)) - np.repeat(self.start[:-1], n)]
        out[self.start[1:] - 1] = 1
        return out


def activation_color(a: np.ndarray) -> np.ndarray:
    """(...,) activation -> (..., 3): light pink at 0, deep red at 1 (tendons are near white, so a belly always reads as muscle)."""
    return ACTIVATION_LOW + np.clip(np.asarray(a, np.float64), 0.0, 1.0)[..., None] * (ACTIVATION_HIGH - ACTIVATION_LOW)


def sheets(act: np.ndarray, style: MuscleStyle) -> np.ndarray:
    """(M,) how much of its tendon lies inside the belly of each muscle [m]: the sheet along which the slanted fibres of a pennate muscle are attached.
    A record does not say; `act` (M, 4) is the mean of its rows. Of 28 dissected leg muscles (Ward et al. 2009, "Are current measurements of lower
    extremity muscle architecture accurate?", table 3) half have a belly more than 3.7 times as long as their fibres, the soleus one of 41 cm with
    fibres of 4.4 cm; and half of them are, as spindles of their mass, more than 10 times as long as wide."""
    _, rad_vol, l_mtu, l_ce = np.asarray(act, np.float64).T
    return np.maximum(np.minimum(np.cbrt(4.0 * style.slender ** 2 * rad_vol / SPINDLE), style.most * l_mtu) - l_ce, 0.0)


def muscle_split(poly: np.ndarray, act: Optional[np.ndarray], rot=None, offset=None, mask: Optional[np.ndarray] = None, lead: float = 0.5,
                 beyond: Optional[np.ndarray] = None, sheet: Optional[np.ndarray] = None, away: Optional[np.ndarray] = None) -> Optional[MuscleSplit]:
    """Split one pose's muscles: `poly` (M, 1 + 3 MAX) = [npts, points], `act` (M, 4) = [A, V/pi, l_mtu, l_ce]. The belly takes l_ce of the
    path and `sheet` (M,) more (see `sheets`), the series tendon the rest, `lead` of it before the belly. `rot`, `offset` place the body, `mask` (M,)
    selects muscles. `beyond` (M, 2): how far a path has been led on past the muscle's own two ends; `away` (M, 3): which way the belly's flat side
    faces (bones.Anatomy finds these out). None when nothing is drawn."""
    assert act is not None, ".dnrec has mtu_poly but no activation channel; regenerate it via rl_env_render.muscle_channels"
    M, cap = poly.shape[0], (poly.shape[1] - 1) // 3
    npts = np.rint(poly[:, 0]).astype(int)
    pts = poly[:, 1:1 + 3 * cap].reshape(M, cap, 3).astype(np.float64)
    if rot is not None:
        pts = pts @ np.asarray(rot, np.float64).T + np.asarray(offset, np.float64)
    seg = np.zeros((M, cap))
    seg[:, :-1] = np.where(np.arange(1, cap)[None, :] < npts[:, None], np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=2), 0.0)
    keep = (npts >= 2) & (seg.sum(axis=1) >= 1e-6)
    if mask is not None:
        assert mask.shape == (M,), (mask.shape, M)
        keep &= mask.astype(bool)
    k = np.flatnonzero(keep)
    if len(k) == 0:
        return None
    A, rad_vol, l_mtu, l_ce = act[k].astype(np.float64).T
    for name, val in (("l_mtu", l_mtu), ("l_ce", l_ce)):
        assert (val > 1e-6).all(), f"invalid {name}={val.min():g} for muscle {k[val.argmin()]}; cannot render the belly / tendon split"
    assert rad_vol.max() < MTU_LEGACY_RADVOL_MAX, (
        f"muscle {k[rad_vol.argmax()]}: activation slot-1 = {rad_vol.max():.3e} is a length, not the volumetric coefficient V/pi (m^3) from the "
        "current rl_env_render.muscle_channels; regenerate this .dnrec.")
    on = np.arange(cap)[None, :] < npts[k][:, None]
    seg = seg[k]
    arc = np.cumsum(seg, axis=1) - seg
    L = seg.sum(axis=1)
    before, after = (0.0, 0.0) if beyond is None else beyond[k].T
    scale, long = (L - before - after) / l_mtu, np.minimum(l_ce if sheet is None else l_ce + sheet[k], l_mtu)
    lo = before + lead * (l_mtu - long) * scale
    return MuscleSplit(k, pts[k][on], seg[on], arc[on], np.concatenate([[0], np.cumsum(npts[k])]), L, A, rad_vol, l_mtu, l_ce,
                       lo, lo + long * scale, None if away is None else away[k] if rot is None else away[k] @ np.asarray(rot, np.float64).T)


def belly_radii(m: MuscleSplit, style: MuscleStyle = MuscleStyle()) -> tuple[np.ndarray, np.ndarray]:
    """Volume-conserving belly radius sqrt(V / (pi l_ce)), or that of a spindle between the belly's ends, with a small active bulge, and the thinner
    series-tendon radius."""
    vol, long = m.rad_vol > 1e-12, m.l_ce if style.slender == 0.0 else SPINDLE * (m.belly_hi - m.belly_lo)
    belly = np.where(vol, np.clip(np.sqrt(m.rad_vol / long) * (1.0 + 0.12 * m.activation), MTU_BELLY_R_MIN, MTU_BELLY_R_MAX), 0.017 + 0.014 * m.activation)
    tendon = np.where(vol, np.clip(style.tendon * np.sqrt(m.rad_vol / m.l_mtu), style.thin, 0.4 * belly), 0.007)   # capped, so the free end reads thinner than the belly
    return np.minimum(belly, 0.5 / style.stout * np.maximum(m.belly_hi - m.belly_lo, 1e-6)), tendon


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Of vectors stored as three rows (3, N), as in all that follows: numpy runs along rows much faster than across them."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _transport(P: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit tangents and parallel-transported cross-section normals of several polylines (3, N) stored one after another: the frame slides down
    each curve without twisting. Every point first gets the normal N nearest to a fixed axis. The smallest rotation taking one tangent to the
    next takes the last point's N to this point's turned by some angle, and these angles, added up along the curve, turn N into the normal wanted."""
    first, last = start[:-1], start[1:] - 1
    T = np.empty_like(P)
    T[:, 1:-1] = P[:, 2:] - P[:, :-2]
    T[:, first] = P[:, first + 1] - P[:, first]
    T[:, last] = P[:, last] - P[:, last - 1]
    T /= np.sqrt(_dot(T, T)) + 1e-12
    flat = np.abs(T[2]) < 0.9                                           # the axis is z, or x where the curve runs along z
    N = -T * np.where(flat, T[2], T[0])
    N[2] += flat
    N[0] += ~flat
    N /= np.sqrt(_dot(N, N)) + 1e-12
    H = _cross(T, N)
    a, b, p = T[:, :-1], T[:, 1:], N[:, :-1]
    q = p - (a + b) * (_dot(b, p) / np.maximum(1.0 + _dot(a, b), 1e-9))
    turn = np.zeros(P.shape[1])
    turn[1:] = np.arctan2(_dot(q, H[:, 1:]), _dot(q, N[:, 1:]))
    turn[first] = 0.0
    turn = np.cumsum(turn)
    turn -= np.repeat(turn[first], np.diff(start))
    return T, N * np.cos(turn) + H * np.sin(turn)


def _slope(R: np.ndarray, s: np.ndarray, start: np.ndarray) -> np.ndarray:
    """dR/ds of several polylines stored one after another (second-order inside, one-sided at the ends, as np.gradient)."""
    first, last = start[:-1], start[1:] - 1
    h = np.maximum(np.diff(s, append=s[-1] + 1.0), 1e-12)               # to the next point; the steps across two muscles are never used
    d = np.diff(R, append=R[-1])
    g = np.empty_like(R)
    h0, h1 = h[:-1], h[1:]
    g[1:-1] = ((h1 * d[:-1] / h0 + h0 * d[1:] / h1) / (h0 + h1))[:-1]
    g[first] = d[first] / h[first]
    g[last] = d[last - 1] / h[last - 1]
    return g


def path_pieces(poly: np.ndarray, spacing: float = 0.010) -> np.ndarray:
    """(M, MAX) pieces per path segment that suit all of several poses `poly` (T, M, 1 + 3 MAX), so their cross-sections correspond one to one and can
    be blended."""
    pts = poly[:, :, 1:].reshape(*poly.shape[:2], -1, 3).astype(np.float64)
    long = np.linalg.norm(np.diff(pts, axis=2, append=pts[:, :, -1:]), axis=3)
    long[np.arange(1, pts.shape[2] + 1) >= poly[:, :, :1]] = 0.0            # past a path's last point
    return np.maximum(1, np.ceil(long.max(axis=0) / spacing)).astype(int)


def muscle_rings(m: MuscleSplit, tint=None, bundle: int = 1, aspect: float = 1.0, center=None, spacing: float = 0.010, smooth: int = 12, pieces=None,
                 style: MuscleStyle = MuscleStyle()) -> np.ndarray:
    """The cross-sections of every muscle, (rings, RING) float32, muscle after muscle, each closed by one cap ring at both ends.

    The path is resampled every `spacing` metres and Laplacian-smoothed, so the tube rounds the via-point kinks into a natural belly. The
    radius is one spindle: thin at the free tendon ends, the belly radius at a peak skewed per muscle (Scheepers 1997; Wilhelms & Van Gelder
    1997). The colour is a separate split of the path at l_ce, so the red length still reads l_ce. `bundle` > 1 fills the cross-section with
    that many thinner rods; `aspect` > 1 flattens it, the thin axis pointing along the split's `away` in the middle of the belly, or away from `center`
    (the body's horizontal centre)."""
    K = len(m.muscle)
    who = np.repeat(np.arange(K), np.diff(m.start))
    n = np.maximum(1, np.ceil(m.seglen / spacing)).astype(int) if pieces is None else pieces         # pieces per path segment; one point for a muscle's last point
    seg = np.repeat(np.arange(len(n)), n)
    f = (np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n)) / n[seg]
    pts = np.ascontiguousarray(m.pts.T)
    step = np.diff(pts, append=pts[:, -1:])
    step[:, m.start[1:] - 1] = 0.0
    P = pts[:, seg] + step[:, seg] * f
    S = m.arc[seg] + m.seglen[seg] * f                                  # arc length along the original path, so the split is not moved by the smoothing
    w = who[seg]
    start = np.concatenate([[0], np.cumsum(np.bincount(w, minlength=K))])
    ends = np.concatenate([start[:-1], start[1:] - 1])
    fixed, half, quarter = P[:, ends], np.empty_like(P), np.empty_like(P)
    for _ in range(smooth):
        np.multiply(P, 0.5, out=half)
        np.multiply(P, 0.25, out=quarter)
        np.add(half[:, 1:-1], quarter[:, :-2], out=P[:, 1:-1])
        P[:, 1:-1] += quarter[:, 2:]
        P[:, ends] = fixed

    # the spindle radius and the belly / tendon colour along the path
    belly_r, tendon_r = belly_radii(m, style)
    skew = np.clip(0.36 + 0.28 * ((np.sin(m.muscle * 12.9898) * 43758.5453) % 1.0), 0.15, 0.85)
    band = np.maximum(m.belly_hi - m.belly_lo, 1e-6)
    peak, L = (m.belly_lo + skew * band)[w], S[start[1:] - 1][w]
    tw = np.clip(style.merge[0] * band, *style.merge[1:])[w]
    lo, hi = m.belly_lo[w], m.belly_hi[w]
    if style.slender == 0.0:
        rise = np.where(peak > 1e-9, _smootherstep(S / np.maximum(peak, 1e-9)), 1.0)
        fall = np.where(L - peak > 1e-9, _smootherstep((L - S) / np.maximum(L - peak, 1e-9)), 1.0)
        R = tendon_r[w] + (belly_r - tendon_r)[w] * (rise * fall)
    else:
        t = np.clip((S - peak) / np.where(S < peak, peak - lo, hi - peak), -1.0, 1.0)
        R = tendon_r[w] + (belly_r - tendon_r)[w] * (1.0 - t * t) ** 1.25
    if style.tip > 0.0:
        t = np.clip(np.minimum(S, L - S) / (style.tip * tendon_r[w]), 0.0, 1.0)
        R = R * (0.2 + 0.8 * t * (2.0 - t))
    belly = _smoothstep(lo - tw, lo + tw, S) * (1.0 - _smoothstep(hi - tw, hi + tw, S))
    tint = np.ones(3) if tint is None else np.asarray(tint, np.float64)
    tendon_col = TENDON_COLOR * tint
    col = tendon_col[:, None] + (activation_color(m.activation) * tint - tendon_col).T[:, w] * belly

    T, W = _transport(P, start)
    if m.away is not None:                                              # turned as a whole, by what is right in the middle of the belly
        i = np.minimum(start[:-1] + np.bincount(w[S < 0.5 * (lo + hi)], minlength=K), start[1:] - 1)
        t, a = T[:, i], W[:, i]
        wide, b = _cross(m.away.T, t), _cross(t, a)
        turn = np.arctan2(_dot(wide, b), _dot(wide, a))[w]
        W = W * np.cos(turn) + _cross(T, W) * np.sin(turn)
    if bundle > 1:                                                      # a centre rod and a ring of bundle - 1, converging at the tendon ends
        sub = np.maximum(R / np.sqrt(float(bundle)), 0.0015)
        ang = 2.0 * np.pi * np.arange(bundle - 1) / (bundle - 1)
        off = np.concatenate([[[0.0, 0.0]], np.stack([np.cos(ang), np.sin(ang)], axis=1)])
        B, out = _cross(T, W), np.maximum(R - sub, 0.0)
        P = np.concatenate([P + (W * x + B * y) * out for x, y in off], axis=1)
        start = np.concatenate([start[:-1] + i * len(w) for i in range(bundle)] + [[bundle * len(w)]])
        R, col, belly, w = np.tile(sub, bundle), np.tile(col, bundle), np.tile(belly, bundle), np.tile(w, bundle)
        T, W = _transport(P, start)
    elif abs(aspect - 1.0) > 1e-6 and center is not None and m.away is None:
        out = P - np.array([center[0], center[1], 0.0])[:, None]
        out[2] = 0.0
        thin = out - T * _dot(out, T)
        tn = np.sqrt(_dot(thin, thin))
        W = np.where(tn >= 1e-9, _cross(thin / np.maximum(tn, 1e-9), T), W)
        W /= np.sqrt(_dot(W, W)) + 1e-12
    n_tubes = len(start) - 1
    tube = np.repeat(np.arange(n_tubes), np.diff(start))
    d = np.diff(P, append=P[:, -1:])
    d = np.sqrt(_dot(d, d))
    d[start[1:] - 1] = 0.0
    s = np.cumsum(d) - d
    s -= s[start[:-1]][tube]
    total = s[start[1:] - 1]

    ring = np.empty((len(s), RING), dtype=np.float32)
    ring[:, 0:3], ring[:, 3] = P.T, R
    ring[:, 4:7], ring[:, 7] = T.T, _slope(R, s, start)
    ring[:, 8:11], ring[:, 11] = W.T, s / (total[tube] + 1e-12)
    ring[:, 12:15], ring[:, 15] = col.T, 0.0
    ring[:, 16], ring[:, 17], ring[:, 18], ring[:, 19] = belly, m.activation[w], m.muscle[w], total[tube]
    ring[:, 20], ring[:, 21] = belly_r[w], tendon_r[w]
    out, at = np.empty((len(s) + 2 * n_tubes, RING), dtype=np.float32), np.arange(len(s)) + 2 * tube + 1
    out[at] = ring
    for kind, src, dst in ((CAP_START, start[:-1], at[start[:-1]] - 1), (CAP_END, start[1:] - 1, at[start[1:] - 1] + 1)):
        out[dst] = out[at[src]]
        out[dst, 3], out[dst, 15] = 0.0, kind
    return out


class TubeBatch:
    """The muscles of one body: `upload` one pose's rings, then `draw` them with any program added under a name."""

    ATTRS = dict(pr="4f", td="4f", wa="4f", cc="4f", ex="4f", sz="2f")    # a ring's attributes, prefixed a_ (this ring) and b_ (the next)

    def __init__(self, ctx, progs: dict, seg: int = TUBE_SEG):
        assert seg % 2 == 0, seg
        self.ctx, self.seg = ctx, seg
        j = np.arange(seg + 1, dtype="f4")
        corner = np.concatenate([np.stack([j, np.full(seg + 1, e, "f4")], axis=1) for e in (0.0, 1.0)])
        a = np.arange(seg)
        b = a + seg + 1
        self.corner = ctx.buffer(corner.astype("f4").tobytes())
        whole = np.stack([a, a + 1, b, a + 1, b + 1, b], axis=1)
        a, b = a[::2], b[::2]
        self.ibo = ctx.buffer(np.concatenate([whole, np.stack([a, a + 2, b, a + 2, b + 2, b], axis=1)]).astype("i4").tobytes())
        self.progs, self.vaos = {k: (p, 1) for k, p in progs.items()}, {}
        self.rings, self.capacity, self.n = None, 0, 0

    def add_program(self, name: str, prog, copies: int = 1) -> None:
        """`copies`: how often one draw shows each piece, in successive instances."""
        self.progs[name] = prog, copies
        if self.rings is not None:
            self._bind(name)

    def _bind(self, name: str) -> None:
        prog, copies = self.progs[name]
        vao = self.ctx.vertex_array(prog, [(self.corner, "2f", "in_corner")], self.ibo)
        for ring, prefix in enumerate(("a_", "b_")):
            for i, (attr, fmt) in enumerate(self.ATTRS.items()):
                if prefix + attr in prog:
                    vao.bind(prog[prefix + attr].location, "f", self.rings, fmt, offset=(ring * RING + 4 * i) * 4, stride=RING * 4, divisor=copies)
        self.vaos[name] = vao

    def upload(self, rings: Optional[np.ndarray]) -> None:
        self.n = 0 if rings is None else len(rings)
        if self.n == 0:
            return
        if self.n > self.capacity:                                        # poses differ by a few rings: leave room, so the buffer is allocated once
            for x in (*self.vaos.values(), *([] if self.rings is None else [self.rings])):
                x.release()
            self.capacity = int(1.25 * self.n) + 64
            self.rings = self.ctx.buffer(reserve=self.capacity * RING * 4, dynamic=True)
            for name in self.progs:
                self._bind(name)
        self.rings.orphan(self.capacity * RING * 4)
        self.rings.write(rings.tobytes())

    def draw(self, name: str, rough: bool = False) -> None:
        """`rough`: every other vertex around the tube only, for low-resolution shadow maps."""
        if self.n > 1:
            n = 6 * self.seg
            self.vaos[name].render(vertices=n // 2 if rough else n, first=n if rough else 0, instances=(self.n - 1) * self.progs[name][1])


# The tube vertex: ring i or i + 1 (in_corner.y) at one angle (in_corner.x of u_seg). The normal is the exact one of a generalized cylinder
# with an elliptical, varying cross-section (dp/dtheta x dp/ds), so the belly / tendon taper shades correctly.
TUBE_GLSL = """
in vec2 in_corner;
in vec4 a_pr, a_td, a_wa, a_cc, a_ex;
in vec4 b_pr, b_td, b_wa, b_cc, b_ex;
in vec2 a_sz, b_sz;
uniform float u_seg;              // vertices around the tube
uniform vec2 u_axes;              // wide and thin semi-axis over the radius ((1, 1): circular)

struct Tube { vec3 pos; vec3 normal; vec3 tangent; vec2 uv; vec3 color; vec4 extra; vec2 size; vec3 center; float radius; bool ok; };

Tube tube_vertex() {
    bool next = in_corner.y > 0.5;
    vec4 pr = next ? b_pr : a_pr, td = next ? b_td : a_td, wa = next ? b_wa : a_wa, cc = next ? b_cc : a_cc;
    float th = 6.28318530717958648 * in_corner.x / u_seg;
    float c = cos(th), s = sin(th);
    vec3 T = td.xyz, W = wa.xyz, H = cross(T, W);
    vec2 r = pr.w * u_axes, dr = td.w * u_axes;
    Tube t;
    t.ok = a_cc.w < 1.5;                                             // the piece after an end cap would join two muscles
    t.pos = pr.xyz + W * (r.x * c) + H * (r.y * s);
    vec3 n = cross(H * (r.y * c) - W * (r.x * s), T + W * (dr.x * c) + H * (dr.y * s));
    t.normal = cc.w > 1.5 ? T : cc.w > 0.5 ? -T : normalize(n);      // a cap ring faces along the path
    t.tangent = T;
    t.uv = vec2(in_corner.x / u_seg, wa.w);
    t.color = cc.rgb;
    t.extra = next ? b_ex : a_ex;
    t.size = next ? b_sz : a_sz;
    t.center = pr.xyz;
    t.radius = pr.w;
    return t;
}
"""
