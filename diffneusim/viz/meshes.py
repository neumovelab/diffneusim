"""CPU-side geometry: unit primitive meshes (pos+normal) + matrix/quaternion math.

Meshes are generated once on the host as (vertices[N,3], normals[N,3],
indices[M]); the renderer uploads them and draws each geom with a per-frame
model matrix (geom local offset/quat composed with the body pose, scaled by
size).
"""
from __future__ import annotations

import pathlib
import struct

import numpy as np


# ----------------------------------------------------------------------------
# Math: 4x4 column-major matrices (OpenGL convention), quaternion [w,x,y,z].
# ----------------------------------------------------------------------------
def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def trs(pos: np.ndarray, quat: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """4x4 model matrix = Translate * Rotate * Scale (returned row-major for numpy;
    transpose at upload time for column-major GLSL)."""
    m = np.eye(4, dtype=np.float32)
    R = quat_to_mat3(quat)
    m[:3, :3] = R * scale[np.newaxis, :]  # scale columns (per-axis)
    m[:3, 3] = pos
    return m


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_mat3(q) @ v


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(left, right, bottom, top, near, far) -> np.ndarray:
    """Orthographic projection (OpenGL clip, row-major). Used for the directional
    light's shadow-map camera (a parallel projection)."""
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-9)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-9)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


# ----------------------------------------------------------------------------
# Primitive mesh generators -> (verts[N,3] float32, normals[N,3], idx[M] uint32)
# All are UNIT meshes; the renderer scales by `size` per geom.
# ----------------------------------------------------------------------------
def _finalize(verts, normals, faces):
    return (np.asarray(verts, dtype=np.float32),
            np.asarray(normals, dtype=np.float32),
            np.asarray(faces, dtype=np.uint32).reshape(-1))


# ----------------------------------------------------------------------------
# STL bone-mesh loader (binary + ASCII) -> the same (verts, normals, idx) tuple
# the primitives return, so the renderer uploads it through the identical path.
# Flat-shaded: every triangle keeps its own 3 vertices with a shared face normal
# (matching unit_box), so no vertex welding / smoothing is needed and negative
# per-axis scales (left-side mirror meshes) stay correct, because the renderer's
# inverse-transpose normal matrix flips the face normals for a mirrored geom.
# ----------------------------------------------------------------------------
_STL_CACHE: dict[str, tuple] = {}


def _tri_soup_to_mesh(tris: np.ndarray):
    """tris[(T,3,3)] triangle vertex soup -> flat-shaded (verts[3T,3], normals[3T,3], idx[3T])."""
    tris = np.asarray(tris, dtype=np.float64)
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3), tris.shape
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    fn = np.cross(e1, e2)                                   # (T,3) face normals
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-12, fn / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0]))
    verts = tris.reshape(-1, 3)
    normals = np.repeat(fn, 3, axis=0)
    faces = np.arange(verts.shape[0], dtype=np.uint32)
    return _finalize(verts, normals, faces)


def _parse_binary_stl(data: bytes):
    n_tri = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + n_tri * 50
    assert len(data) == expected, f"binary STL size {len(data)} != 84 + 50*{n_tri} = {expected}"
    rec = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
    arr = np.frombuffer(data, dtype=rec, count=n_tri, offset=84)
    return _tri_soup_to_mesh(arr["v"].reshape(n_tri, 3, 3).astype(np.float64))


def _parse_ascii_stl(text: str):
    verts = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex"):
            parts = s.split()
            assert len(parts) == 4, f"malformed STL vertex line: {line!r}"
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    assert verts and len(verts) % 3 == 0, f"ASCII STL vertex count {len(verts)} not a multiple of 3"
    return _tri_soup_to_mesh(np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3))


def load_stl(path):
    """Load a triangle mesh from a binary or ASCII STL file into the renderer's
    (verts[N,3] f32, normals[N,3] f32, faces[M] uint32) convention. Result cached
    by resolved absolute path (scale/pose are applied per-geom by the renderer, so
    the raw mesh is shared across every geom that references the same file)."""
    key = str(pathlib.Path(path).resolve())
    cached = _STL_CACHE.get(key)
    if cached is not None:
        return cached
    with open(key, "rb") as f:
        data = f.read()
    assert len(data) >= 84, f"STL too small ({len(data)} bytes): {key}"
    # Discriminate by the binary size formula (an ASCII file starting with "solid"
    # would not satisfy 84 + 50*n_tri): binary if it matches, ASCII otherwise.
    n_tri = struct.unpack_from("<I", data, 80)[0]
    if len(data) == 84 + n_tri * 50:
        mesh = _parse_binary_stl(data)
    else:
        mesh = _parse_ascii_stl(data.decode("ascii", errors="strict"))
    _STL_CACHE[key] = mesh
    return mesh


def smooth_normals(v, n, f, crease=50.0):
    """The same triangles with shared vertices and smooth normals: a corner takes the area-weighted mean normal of the faces meeting at its
    position, or, where its own face leans away from that mean by more than `crease` degrees, its face's (a sharp edge stays sharp)."""
    p = v[f.astype(np.int64)]                                 # (3 M, 3) corner positions
    key = np.round(p / max(float(np.abs(v).max()), 1e-9) * (2 ** 20 - 1)).astype(np.int64) + 2 ** 20                # three numbers of 21 bits
    _, at = np.unique(key[:, 0] << 42 | key[:, 1] << 21 | key[:, 2], return_inverse=True)
    face = np.cross(p[1::3] - p[0::3], p[2::3] - p[0::3])
    each = np.repeat(face, 3, axis=0)
    mean = np.stack([np.bincount(at, each[:, i]) for i in range(3)], axis=1)
    unit = lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-30)
    mean, each = unit(mean)[at], unit(each)
    sharp = np.einsum("ij,ij->i", mean, each) < np.cos(np.radians(crease))
    code = np.where(sharp, at.max() + 1 + np.arange(len(at)) // 3 * 3 + np.arange(len(at)) % 3, at)
    _, first, index = np.unique(code, return_index=True, return_inverse=True)
    return p[first].astype(np.float32), np.where(sharp[:, None], each, mean)[first].astype(np.float32), index.astype(f.dtype)


def thinned(v, n, f, cell):
    """A rough version of a mesh with far fewer triangles, for low-resolution shadow maps: all vertices within one cell of a grid (`cell`: its
    three sides) become one, at their mean, and the triangles that fold up are left out. Its normals mean nothing."""
    key = np.floor((v - v.min(axis=0)) / cell).astype(np.int64)
    size = key.max(axis=0) + 1
    _, at = np.unique((key[:, 0] * size[1] + key[:, 1]) * size[2] + key[:, 2], return_inverse=True)
    p = np.stack([np.bincount(at, v[:, i]) for i in range(3)], axis=1) / np.bincount(at)[:, None]
    t = at[f.reshape(-1, 3)]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    return _finalize(p, np.zeros_like(p), t)


def unit_box():
    # half-extent 1 cube (renderer scales by size = half-extents -> +/- size).
    v = []
    n = []
    faces = []
    # 6 faces, each with its own normal (flat shading)
    dirs = [
        ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
        ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
        ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
        ((0, -1, 0), [(1, -1, -1), (1, -1, 1), (-1, -1, 1), (-1, -1, -1)]),
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((0, 0, -1), [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)]),
    ]
    for normal, quad in dirs:
        base = len(v)
        for p in quad:
            v.append(p)
            n.append(normal)
        faces += [base, base + 1, base + 2, base, base + 2, base + 3]
    return _finalize(v, n, faces)


def _sphere_grid(scale_xyz, lat=20, lon=28):
    """Sphere/ellipsoid via lat-lon grid. scale_xyz applied to a unit sphere; the
    normal of an axis-scaled sphere is (n / scale) renormalized."""
    sx, sy, sz = scale_xyz
    verts, norms, faces = [], [], []
    for i in range(lat + 1):
        theta = np.pi * i / lat            # 0..pi
        st, ct = np.sin(theta), np.cos(theta)
        for j in range(lon + 1):
            phi = 2 * np.pi * j / lon
            sp_, cp = np.sin(phi), np.cos(phi)
            ux, uy, uz = st * cp, st * sp_, ct      # unit sphere point/normal
            verts.append((ux * sx, uy * sy, uz * sz))
            nrm = np.array([ux / sx, uy / sy, uz / sz], dtype=np.float64)
            nrm /= (np.linalg.norm(nrm) + 1e-12)
            norms.append(nrm)
    row = lon + 1
    for i in range(lat):
        for j in range(lon):
            a = i * row + j
            b = a + row
            faces += [a, b, a + 1, a + 1, b, b + 1]
    return _finalize(verts, norms, faces)


def unit_sphere(lat=20, lon=28):
    return _sphere_grid((1.0, 1.0, 1.0), lat, lon)


def ellipsoid(ax, ay, az):
    return _sphere_grid((ax, ay, az))


def capsule(radius, half_len, seg=24, hemi=8):
    """Capsule along local z: cylinder of length 2*half_len + 2 hemispheres of
    `radius`. Built at actual size (not unit) because radius != length scaling."""
    verts, norms, faces = [], [], []
    rings = []  # list of (start_index, z, is_pole)

    def add_ring(z, r, nz_sign_for_cap=None):
        base = len(verts)
        for j in range(seg + 1):
            phi = 2 * np.pi * j / seg
            cx, cy = np.cos(phi), np.sin(phi)
            verts.append((r * cx, r * cy, z))
            if nz_sign_for_cap is None:  # cylinder wall normal is radial
                norms.append((cx, cy, 0.0))
            else:
                # hemisphere: normal points from sphere center
                cz = nz_sign_for_cap * np.sqrt(max(0.0, radius * radius - r * r))
                nrm = np.array([r * cx, r * cy, cz], dtype=np.float64)
                nrm /= (np.linalg.norm(nrm) + 1e-12)
                norms.append(nrm)
        rings.append(base)

    # bottom hemisphere: polar angle from south pole, 0 (pole) -> pi/2 (equator), so that every ring, up to the top pole, follows the
    # one before it upward (the triangles between rings are wound outward in one sense).
    # z = -half_len - radius*cos(polar), r = radius*sin(polar).
    for i in range(hemi + 1):
        polar = np.pi * 0.5 * (i / hemi)    # 0 -> pi/2
        z = -half_len - radius * np.cos(polar)
        r = radius * np.sin(polar)
        add_ring(z, r, nz_sign_for_cap=-1.0)
    # cylinder wall
    add_ring(-half_len, radius)
    add_ring(half_len, radius)
    # top hemisphere: polar 0 (equator) -> pi/2 (north pole).
    # z = half_len + radius*sin(polar), r = radius*cos(polar).
    for i in range(hemi + 1):
        polar = np.pi * 0.5 * (i / hemi)        # 0 -> pi/2
        z = half_len + radius * np.sin(polar)
        r = radius * np.cos(polar)
        add_ring(z, r, nz_sign_for_cap=1.0)

    row = seg + 1
    for k in range(len(rings) - 1):
        a0 = rings[k]
        b0 = rings[k + 1]
        for j in range(seg):
            a = a0 + j
            b = b0 + j
            faces += [a, a + 1, b, a + 1, b + 1, b]   # the rings run from the south pole up: outward is (a, a + 1, b)
    return _finalize(verts, norms, faces)


def unit_cylinder(seg=24):
    """Cylinder of radius 1 along local z, spanning z in [-0.5, 0.5] (no caps).
    Renderer scales [r, r, length] to span an arbitrary segment. No hemispheres,
    so the drawn extent is exactly the requested length (used for the MTU line)."""
    verts, norms, faces = [], [], []
    for z in (-0.5, 0.5):
        for j in range(seg + 1):
            phi = 2 * np.pi * j / seg
            cx, cy = np.cos(phi), np.sin(phi)
            verts.append((cx, cy, z))
            norms.append((cx, cy, 0.0))
    row = seg + 1
    for j in range(seg):
        a = j
        b = row + j
        faces += [a, b, a + 1, a + 1, b, b + 1]
    return _finalize(verts, norms, faces)


def parallel_frames(centerline):
    """Per-point unit tangent T and a PARALLEL-TRANSPORTED cross-section normal Nrm along a polyline
    (N,3), so the frame (T, Nrm, T x Nrm) slides down the curve without twisting. Shared by swept_tube
    and the VIPER-style muscle bundle (which offsets sub-rods in this cross-section frame)."""
    P = np.asarray(centerline, np.float64)
    N = len(P)
    T = np.zeros((N, 3))
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T /= (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n = ref - T[0] * np.dot(ref, T[0])
    n /= np.linalg.norm(n) + 1e-12
    # Sequential parallel transport (each frame depends on the previous). Uses SCALAR component math --
    # np.cross/np.linalg.norm on single 3-vectors carry huge per-call overhead and dominated the profile.
    Nrm = np.empty((N, 3))
    Nrm[0] = n
    px, py, pz = float(n[0]), float(n[1]), float(n[2])
    for i in range(1, N):
        ax, ay, az = T[i - 1]
        bx, by, bz = T[i]
        vx, vy, vz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx     # cross(T[i-1], T[i])
        s = (vx * vx + vy * vy + vz * vz) ** 0.5
        c = ax * bx + ay * by + az * bz
        if s < 1e-9:
            nx, ny, nz = px, py, pz
        else:
            vx, vy, vz = vx / s, vy / s, vz / s
            kx, ky, kz = vy * pz - vz * py, vz * px - vx * pz, vx * py - vy * px  # cross(v, p)
            vdp = (vx * px + vy * py + vz * pz) * (1.0 - c)                        # Rodrigues rotate p
            nx, ny, nz = px * c + kx * s + vx * vdp, py * c + ky * s + vy * vdp, pz * c + kz * s + vz * vdp
        d = nx * bx + ny * by + nz * bz                                           # re-orthogonalise vs T[i]
        nx, ny, nz = nx - bx * d, ny - by * d, nz - bz * d
        inv = 1.0 / ((nx * nx + ny * ny + nz * nz) ** 0.5 + 1e-12)
        px, py, pz = nx * inv, ny * inv, nz * inv
        Nrm[i] = (px, py, pz)
    return T, Nrm


def swept_tube(centerline, radii, seg=14, caps=True, aspect=1.0, radial=None):
    """Smooth generalized cylinder swept along a polyline `centerline` (N,3) with per-vertex `radii`
    (N,). Returns (verts, normals, uv, tangents, faces) as float32/int32 arrays -- richer than the
    (pos,normal,idx) primitives above because the muscle shader needs a fibre parametrisation:
      uv = (around in [0,1], normalised arc-length in [0,1]),  tangent = fibre (along-length) direction.
    `aspect`>1 makes the cross-section an ELLIPSE (WIDE semi-axis r*sqrt(aspect), THIN r/sqrt(aspect);
    area/volume preserved) -- an anatomical FLATTENED belly. Cross-section ORIENTATION: if `radial` (N,3,
    a per-point outward direction) is given, the THIN axis aligns with it (projected perpendicular to the
    tangent) and the WIDE axis is tangential -- so the muscle hugs the limb like a strap rather than
    flattening in an arbitrary parallel-transport direction; else the frame is parallel-transported (no
    twist). `caps` adds a flat triangle-fan at each end so a thin open tube end does not show a hole."""
    P = np.asarray(centerline, np.float64)
    R = np.asarray(radii, np.float64)
    N = len(P)
    assert N >= 2 and R.shape[0] == N, (P.shape, R.shape)
    T, Nrm = parallel_frames(P)                               # tangent + non-twisting fallback normal
    seglen = np.linalg.norm(P[1:] - P[:-1], axis=1)
    s_phys = np.concatenate([[0.0], np.cumsum(seglen)])       # physical arc-length (m)
    arc = s_phys / (s_phys[-1] + 1e-12)                       # normalised [0,1] for uv.y
    dRds = np.gradient(R, s_phys + 1e-9)                      # radius slope along the axis
    ka, kb = np.sqrt(aspect), 1.0 / np.sqrt(aspect)           # WIDE / THIN ellipse semi-axis scales
    if radial is not None:
        rad = np.asarray(radial, np.float64)
        thin = rad - T * np.einsum("ij,ij->i", rad, T)[:, None]   # radial component perpendicular to tangent
        tn = np.linalg.norm(thin, axis=1)
        bad = tn < 1e-9
        thin[bad], tn[bad] = Nrm[bad], 1.0                        # degenerate (on-axis) -> transported normal
        thin /= tn[:, None]
        # wide = thin x T (NOT T x thin) so the ring keeps the same handedness as the default frame
        # (thin == T x wide); the opposite sign flips the winding -> inward normals -> wrong shading.
        wide = np.cross(thin, T)
        wide /= (np.linalg.norm(wide, axis=1, keepdims=True) + 1e-12)
    else:
        wide, thin = Nrm, np.cross(T, Nrm)                       # arbitrary (non-twisting) orientation
    row = seg + 1
    ang = 2.0 * np.pi * np.arange(row) / seg                  # (S,)
    ca, sa = np.cos(ang)[None, :], np.sin(ang)[None, :]       # (1,S)
    ax, ay = (R * ka)[:, None], (R * kb)[:, None]             # WIDE / THIN radius (N,1)
    # ring vertices (N,S,3): P + wide*(ax*cos) + thin*(ay*sin)  -- fully vectorised (no python loops)
    off = wide[:, None, :] * (ax * ca)[:, :, None] + thin[:, None, :] * (ay * sa)[:, :, None]
    verts = (P[:, None, :] + off).reshape(-1, 3)
    # EXACT outward normal of the (elliptical, radius-varying) generalized cylinder = dp/dtheta x dp/ds,
    # so the belly<->tendon taper and the ellipse flats shade correctly (no approximation artifacts).
    axp, ayp = (dRds * ka)[:, None], (dRds * kb)[:, None]                  # d(semi-axis)/ds
    dpdth = wide[:, None, :] * (-ax * sa)[:, :, None] + thin[:, None, :] * (ay * ca)[:, :, None]
    dpds = (T[:, None, :] + wide[:, None, :] * (axp * ca)[:, :, None]
            + thin[:, None, :] * (ayp * sa)[:, :, None])
    nrm = np.cross(dpdth, dpds)                                           # outward (thin = T x wide)
    nrm /= (np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-12)
    norms = nrm.reshape(-1, 3)
    uv = np.stack([np.broadcast_to((np.arange(row) / seg)[None, :], (N, row)),
                   np.broadcast_to(arc[:, None], (N, row))], axis=2).reshape(-1, 2)
    tang = np.broadcast_to(T[:, None, :], (N, row, 3)).reshape(-1, 3)
    ii, jj = np.arange(N - 1)[:, None], np.arange(seg)[None, :]
    a = ii * row + jj
    bb = (ii + 1) * row + jj
    faces = [np.stack([a, bb, a + 1, a + 1, bb, bb + 1], axis=2).reshape(-1)]
    if caps:
        base_n = N * row
        verts = np.vstack([verts, P[[0, -1]]])
        norms = np.vstack([norms, np.stack([-T[0], T[-1]])])
        uv = np.vstack([uv, [[0.5, arc[0]], [0.5, arc[-1]]]])
        tang = np.vstack([tang, np.stack([T[0], T[-1]])])
        j = np.arange(seg)
        faces.append(np.stack([np.full(seg, base_n), j + 1, j], axis=1).reshape(-1))           # start cap
        e = (N - 1) * row
        faces.append(np.stack([np.full(seg, base_n + 1), e + j, e + j + 1], axis=1).reshape(-1))  # end cap
    return (verts.astype(np.float32), norms.astype(np.float32),
            uv.astype(np.float32), tang.astype(np.float32), np.concatenate(faces).astype(np.int32))


def arrow(shaft_r=0.04, shaft_len=0.7, head_r=0.1, head_len=0.3, seg=20):
    """Unit-ish arrow along +z: cylinder shaft + cone head. Total length ~1.
    Renderer scales/orients it to a contact force vector."""
    verts, norms, faces = [], [], []

    def ring(z, r):
        base = len(verts)
        for j in range(seg + 1):
            phi = 2 * np.pi * j / seg
            cx, cy = np.cos(phi), np.sin(phi)
            verts.append((r * cx, r * cy, z))
            norms.append((cx, cy, 0.0))
        return base

    a0 = ring(0.0, shaft_r)
    a1 = ring(shaft_len, shaft_r)
    for j in range(seg):
        faces += [a0 + j, a1 + j, a0 + j + 1, a0 + j + 1, a1 + j, a1 + j + 1]
    # cone: base ring at shaft_len, apex at shaft_len+head_len
    cb = ring(shaft_len, head_r)
    apex = len(verts)
    verts.append((0.0, 0.0, shaft_len + head_len))
    norms.append((0.0, 0.0, 1.0))
    for j in range(seg):
        faces += [cb + j, apex, cb + j + 1]
    return _finalize(verts, norms, faces)


def ground_quad(half: float):
    """Large flat quad at z=0 (renderer translates to ground z). Two triangles."""
    v = [(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)]
    n = [(0, 0, 1)] * 4
    f = [0, 1, 2, 0, 2, 3]
    return _finalize(v, n, f)


def unit_ring(inner_r: float = 0.82, seg: int = 48):
    """Flat annular ring in the XY plane (z=0, normal +z), outer radius 1 and inner radius inner_r."""
    assert 0.0 < inner_r < 1.0, f"inner_r must lie in (0, 1), got {inner_r}"
    assert seg >= 6, f"seg must be >= 6, got {seg}"
    verts, norms, faces = [], [], []
    for j in range(seg + 1):
        phi = 2.0 * np.pi * j / seg
        cx, cy = np.cos(phi), np.sin(phi)
        verts.append((inner_r * cx, inner_r * cy, 0.0))
        norms.append((0.0, 0.0, 1.0))
        verts.append((cx, cy, 0.0))
        norms.append((0.0, 0.0, 1.0))
    for j in range(seg):
        i0 = 2 * j
        i1 = i0 + 2
        faces += [i0, i0 + 1, i1 + 1, i0, i1 + 1, i1]
    return _finalize(verts, norms, faces)


def unit_triangle():
    """Flat unit chevron/triangle in the XY plane (z=0, normal +z) pointing along +x."""
    v = [(1.0, 0.0, 0.0), (-0.65, 0.65, 0.0), (-0.65, -0.65, 0.0)]
    n = [(0.0, 0.0, 1.0)] * 3
    f = [0, 1, 2]
    return _finalize(v, n, f)


def frustum(radius_bottom: float = 1.0, radius_top: float = 0.0, seg: int = 24):
    """Tapered cylinder/cone along local +z spanning z in [0, 1] with bottom and top caps."""
    assert radius_bottom > 0.0 and radius_top >= 0.0, (radius_bottom, radius_top)
    assert seg >= 6, f"seg must be >= 6, got {seg}"
    verts, norms, faces = [], [], []
    # outward slope normal: radial = 1, axial = (r_bot - r_top) / height(1)
    slope = radius_bottom - radius_top
    inv = 1.0 / np.hypot(1.0, slope)
    nr, nz = float(inv), float(slope * inv)
    b0 = len(verts)
    for j in range(seg + 1):
        phi = 2.0 * np.pi * j / seg
        cx, cy = np.cos(phi), np.sin(phi)
        verts.append((radius_bottom * cx, radius_bottom * cy, 0.0))
        norms.append((nr * cx, nr * cy, nz))
    t0 = len(verts)
    for j in range(seg + 1):
        phi = 2.0 * np.pi * j / seg
        cx, cy = np.cos(phi), np.sin(phi)
        verts.append((radius_top * cx, radius_top * cy, 1.0))
        norms.append((nr * cx, nr * cy, nz))
    for j in range(seg):
        faces += [b0 + j, b0 + j + 1, t0 + j + 1, b0 + j, t0 + j + 1, t0 + j]
    # bottom cap (z=0, normal -z)
    bc = len(verts)
    verts.append((0.0, 0.0, 0.0))
    norms.append((0.0, 0.0, -1.0))
    br = len(verts)
    for j in range(seg + 1):
        phi = 2.0 * np.pi * j / seg
        verts.append((radius_bottom * np.cos(phi), radius_bottom * np.sin(phi), 0.0))
        norms.append((0.0, 0.0, -1.0))
    for j in range(seg):
        faces += [bc, br + j + 1, br + j]
    # top cap (z=1, normal +z) when radius_top > 0
    if radius_top > 1e-6:
        tc = len(verts)
        verts.append((0.0, 0.0, 1.0))
        norms.append((0.0, 0.0, 1.0))
        tr = len(verts)
        for j in range(seg + 1):
            phi = 2.0 * np.pi * j / seg
            verts.append((radius_top * np.cos(phi), radius_top * np.sin(phi), 1.0))
            norms.append((0.0, 0.0, 1.0))
        for j in range(seg):
            faces += [tc, tr + j, tr + j + 1]
    return _finalize(verts, norms, faces)


def unit_quad():
    """Unit quad in the XY plane ([-0.5, 0.5]^2, z=0) with UVs for textured panels -> (verts[4,3], uvs[4,2], idx[6])."""
    v = np.array([
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
    ], dtype=np.float32)
    uv = np.array([
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
    ], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return v, uv, idx


def build_geom_mesh(gtype: str, size):
    """Dispatch a geom descriptor to a (verts, normals, idx) mesh + a scale vec
    used by the renderer. Returns (mesh, scale[3]). For meshes already built at
    real size (capsule), scale is ones."""
    if gtype == "sphere":
        return unit_sphere(), np.array([size[0]] * 3, dtype=np.float32)
    if gtype == "box":
        return unit_box(), np.array(size[:3], dtype=np.float32)
    if gtype == "ellipsoid":
        return ellipsoid(*size[:3]), np.ones(3, dtype=np.float32)
    if gtype == "capsule":
        return capsule(size[0], size[1]), np.ones(3, dtype=np.float32)
    if gtype == "cylinder":   # size (radius, half length), along local z and centred, as MuJoCo's
        verts, normals, faces = frustum(size[0], size[0])
        verts[:, 2] = (verts[:, 2] - 0.5) * 2.0 * size[1]
        return (verts, normals, faces), np.ones(3, dtype=np.float32)
    raise ValueError(f"unknown geom type {gtype!r}")
