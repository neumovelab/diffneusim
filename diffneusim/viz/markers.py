"""Things a caller draws into a scene, frame by frame (MuJoCo: the user geoms of mjvScene, mjv_initGeom), and what each of them is made of: unit meshes
and their model matrices. The studio and academic looks draw them over the picture; the realistic look makes solid parts of the scene of all but
arrows and trails (props.py)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from diffneusim.objects import MATERIALS
from diffneusim.viz import batch as B
from diffneusim.viz import meshes as M


@dataclass(frozen=True)
class RingMarker:
    """Flat annular ring on the ground plane (or at center[2] + z_offset)."""
    center: tuple[float, ...]
    radius: float
    color: tuple[float, float, float] = (0.18, 0.48, 0.94)
    width: float = 0.04
    z_offset: float = 0.004
    alpha: float = 0.9


@dataclass(frozen=True)
class ArrowMarker:
    """3D direction/magnitude arrow from origin along vector (MuJoCo mjGEOM_ARROW analogue)."""
    origin: tuple[float, float, float]
    vector: tuple[float, float, float]
    color: tuple[float, float, float] = (0.15, 0.45, 0.95)
    radius: float = 0.025
    alpha: float = 1.0


@dataclass(frozen=True)
class TrailMarker:
    """Dotted 3D path of spheres along points (N, 3)."""
    points: np.ndarray
    color: tuple[float, float, float] = (0.20, 0.50, 0.95)
    radius: float = 0.025
    alpha: float = 0.85
    fade: bool = False


@dataclass(frozen=True)
class SphereMarker:
    """3D sphere marker at center (3,) with radius (MuJoCo mjGEOM_SPHERE analogue). `quat` turns the pattern of a football or a basketball; `material`:
    one of MATERIALS, for the realistic look (MuJoCo: a geom's material)."""
    center: tuple[float, float, float]
    radius: float
    color: tuple[float, float, float] = (0.93, 0.93, 0.93)
    alpha: float = 1.0
    receive_shadow: bool = False
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    material: str = ""


@dataclass(frozen=True)
class TriangleMarker:
    """Flat ground-plane direction chevron/triangle pointing along direction (dx, dy)."""
    center: tuple[float, ...]
    direction: tuple[float, float]
    radius: float = 0.12
    color: tuple[float, float, float] = (0.14, 0.16, 0.20)
    z_offset: float = 0.005
    alpha: float = 0.95


@dataclass(frozen=True)
class BoxMarker:
    """Oriented 3D box with half-extents size=(hx, hy, hz) (MuJoCo mjGEOM_BOX analogue)."""
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    color: tuple[float, float, float] = (0.50, 0.52, 0.56)
    alpha: float = 1.0
    receive_shadow: bool = False
    material: str = ""


@dataclass(frozen=True)
class CylinderMarker:
    """3D cylinder spanning world points a -> b with given radius (MuJoCo mjGEOM_CYLINDER analogue)."""
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius: float
    color: tuple[float, float, float] = (0.92, 0.92, 0.92)
    alpha: float = 1.0
    receive_shadow: bool = False
    material: str = ""


@dataclass(frozen=True)
class ConeMarker:
    """3D cone or frustum standing at base along rotated +z of height h (MuJoCo user geom analogue)."""
    base: tuple[float, float, float]
    radius_bottom: float
    radius_top: float
    height: float
    color: tuple[float, float, float] = (0.95, 0.42, 0.08)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    alpha: float = 1.0
    receive_shadow: bool = False
    material: str = ""


@dataclass(frozen=True)
class LineSetMarker:
    """Collection of 3D cylindrical line segments of shape (K, 2, 3) (MuJoCo mjGEOM_LINE analogue)."""
    segments: np.ndarray
    radius: float = 0.015
    color: tuple[float, float, float] = (0.30, 0.32, 0.36)
    alpha: float = 1.0


@dataclass(frozen=True)
class QuadMarker:
    """Oriented textured 3D quad panel (size=(width, height), image=(H, W, 3) uint8 RGB)."""
    center: tuple[float, float, float]
    size: tuple[float, float]
    image: np.ndarray
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    alpha: float = 1.0


MARKER_TYPES = (
    RingMarker,
    ArrowMarker,
    TrailMarker,
    SphereMarker,
    TriangleMarker,
    BoxMarker,
    CylinderMarker,
    ConeMarker,
    LineSetMarker,
    QuadMarker,
)

SceneMarker = Union[
    RingMarker,
    ArrowMarker,
    TrailMarker,
    SphereMarker,
    TriangleMarker,
    BoxMarker,
    CylinderMarker,
    ConeMarker,
    LineSetMarker,
    QuadMarker,
]


def marker_models(m: SceneMarker, ground_z: float) -> tuple[tuple, np.ndarray]:
    """What a marker is: (mesh, (N, 4, 4) one model matrix per copy of it). The mesh is (name,), or (name, radius over the outer one) for a ring's hole and
    a cone's top."""
    assert 0.0 <= m.alpha <= 1.0, f"marker alpha must lie in [0, 1], got {m.alpha}"
    assert getattr(m, "material", "") in ("", *MATERIALS), f"material {m.material!r}: one of {', '.join(MATERIALS)}"
    vec = lambda x, n: _checked(np.asarray(x, dtype=np.float32), (n,))
    one = lambda pos, quat, size: M.trs(pos, quat, np.array(size, dtype=np.float32))[None]
    flat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    nothing = np.zeros((0, 4, 4), dtype=np.float32)
    if isinstance(m, (RingMarker, TriangleMarker)):                             # lies on the ground, or at its own height
        assert m.radius > 0.0, m.radius
        c = np.asarray(m.center, dtype=np.float32)
        assert c.shape in ((2,), (3,)), c.shape
        at = np.array([c[0], c[1], (float(c[2]) if c.shape == (3,) else ground_z) + float(m.z_offset)], dtype=np.float32)
        size = (float(m.radius), float(m.radius), 1.0)
        if isinstance(m, RingMarker):
            assert 0.0 < m.width < m.radius, (m.radius, m.width)
            return ("ring", (m.radius - m.width) / m.radius), one(at, flat, size)
        d = _checked(np.asarray(m.direction, dtype=np.float64), (2,))
        yaw = float(np.arctan2(d[1], d[0]))
        return ("triangle",), one(at, z_rot_quat(yaw), size) if np.hypot(*d) >= 1e-6 else nothing
    if isinstance(m, ArrowMarker):
        assert m.radius > 0.0, m.radius
        v = vec(m.vector, 3)
        length = float(np.linalg.norm(v))
        across = float(m.radius) / 0.04                                         # meshes.arrow's shaft
        return ("arrow",), one(vec(m.origin, 3), quat_from_to(np.array([0, 0, 1.0]), v / (np.linalg.norm(v) + 1e-9)), (across, across, length)) if length >= 1e-4 else nothing
    if isinstance(m, TrailMarker):
        assert m.radius > 0.0, m.radius
        pts = np.asarray(m.points, dtype=np.float32)
        assert pts.size == 0 or pts.ndim == 2 and pts.shape[1] == 3, pts.shape
        return ("sphere",), spheres(pts, float(m.radius)) if pts.size else nothing
    if isinstance(m, SphereMarker):
        assert m.radius > 0.0, m.radius
        return ("sphere",), one(vec(m.center, 3), vec(m.quat, 4), [float(m.radius)] * 3)
    if isinstance(m, BoxMarker):
        s = vec(m.size, 3)
        assert bool((s > 0.0).all()), f"box size must be positive, got {m.size}"
        return ("box",), one(vec(m.center, 3), vec(m.quat, 4), s)
    if isinstance(m, CylinderMarker):
        assert m.radius > 0.0, m.radius
        a, b = vec(m.a, 3), vec(m.b, 3)
        long = float(np.linalg.norm(b - a))
        return ("cylinder",), one(0.5 * (a + b), quat_from_to(np.array([0, 0, 1.0]), (b - a) / (np.linalg.norm(b - a) + 1e-9)), (float(m.radius), float(m.radius), long + 1e-9)) if long >= 1e-5 else nothing
    if isinstance(m, ConeMarker):
        assert m.radius_bottom > 0.0 and m.radius_top >= 0.0 and m.height > 0.0, (m.radius_bottom, m.radius_top, m.height)
        return ("cone", float(m.radius_top) / float(m.radius_bottom)), one(vec(m.base, 3), vec(m.quat, 4), (float(m.radius_bottom), float(m.radius_bottom), float(m.height)))
    if isinstance(m, LineSetMarker):
        assert m.radius > 0.0, m.radius
        segs = np.asarray(m.segments, dtype=np.float32)
        if segs.size == 0:
            return ("cylinder",), nothing
        assert segs.ndim == 3 and segs.shape[1:] == (2, 3), segs.shape
        segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) >= 1e-5]
        return ("cylinder",), shafts(segs[:, 0], segs[:, 1], float(m.radius))
    if isinstance(m, QuadMarker):
        w, h = float(m.size[0]), float(m.size[1])
        assert w > 0.0 and h > 0.0, m.size
        return ("quad",), one(vec(m.center, 3), vec(m.quat, 4), (w, h, 1.0))
    raise TypeError(f"unsupported scene marker type: {type(m).__name__}")


def _checked(a: np.ndarray, shape: tuple) -> np.ndarray:
    assert a.shape == shape, (a.shape, shape)
    return a


def spheres(center: np.ndarray, radius) -> np.ndarray:
    """(N, 4, 4) models of the unit sphere at each centre."""
    m = np.zeros((len(center), 4, 4), dtype=np.float32)
    m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = radius
    m[:, :3, 3], m[:, 3, 3] = center, 1.0
    return m


def along(origin: np.ndarray, vec: np.ndarray, radius, length) -> np.ndarray:
    """(N, 4, 4) models turning +z onto each `vec` (shortest arc), scaled `radius` across and `length` along, placed at `origin`."""
    v = np.asarray(vec, dtype=np.float64)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    q = np.stack([1.0 + v[:, 2], -v[:, 1], v[:, 0], np.zeros(len(v))], axis=1)       # (1 + z.v, z x v)
    q[v[:, 2] < -0.999999] = (0.0, 0.0, 1.0, 0.0)                                      # straight down: half a turn about y
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    m = np.zeros((len(v), 4, 4), dtype=np.float32)
    scale = np.empty((len(v), 3))
    scale[:, 0] = scale[:, 1] = radius
    scale[:, 2] = length
    m[:, :3, :3] = B.quat_to_mat3(q) * scale[:, None, :]
    m[:, :3, 3], m[:, 3, 3] = origin, 1.0
    return m


def shafts(a: np.ndarray, b: np.ndarray, radius) -> np.ndarray:
    """(N, 4, 4) models of the unit cylinder (radius 1, length 1 along z, centred) from each a to b."""
    return along(0.5 * (a + b), b - a, radius, np.linalg.norm(b - a, axis=1))


def z_rot_quat(yaw: float) -> np.ndarray:
    return np.array([float(np.cos(0.5 * yaw)), 0.0, 0.0, float(np.sin(0.5 * yaw))], dtype=np.float32)


def quat_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion [w,x,y,z] rotating unit a -> unit b."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.dot(a, b))
    if d > 0.999999:
        return np.array([1, 0, 0, 0], dtype=np.float32)
    if d < -0.999999:
        # 180 deg: pick any orthogonal axis
        axis = np.cross(a, np.array([1.0, 0, 0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0, 1.0, 0]))
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float32)
    axis = np.cross(a, b)
    w = 1.0 + d
    q = np.array([w, axis[0], axis[1], axis[2]], dtype=np.float32)
    return q / np.linalg.norm(q)
