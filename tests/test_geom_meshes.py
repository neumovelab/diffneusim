"""diffneusim.viz.meshes.build_geom_mesh, the triangle mesh the renderer draws for each primitive visual geom, on numpy alone (no
OpenGL context): for every type its bounding box is the size's, its centre is the geom's origin with the axis through the origin,
its triangles are wound outward (positive signed volume), and its volume is the shape's within the tessellation. A mesh built from
a wrong size fails the same checks.

    python -m pytest tests/test_geom_meshes.py -q
"""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim.viz.meshes import build_geom_mesh  # noqa: E402

VOLUME_TOL = 0.03   # the tessellation (24 to 28 segments) is inscribed: a few percent under the shape's volume
EXTENT_TOL = 1e-6   # float32

# type: (size as MuJoCo's geom_size holds it, half extents (x, y, z), volume)
SHAPES = {
    "sphere": ([0.07], (0.07, 0.07, 0.07), 4.0 / 3.0 * np.pi * 0.07 ** 3),
    "box": ([0.04, 0.05, 0.02], (0.04, 0.05, 0.02), 8 * 0.04 * 0.05 * 0.02),
    "ellipsoid": ([0.05, 0.03, 0.08], (0.05, 0.03, 0.08), 4.0 / 3.0 * np.pi * 0.05 * 0.03 * 0.08),
    "capsule": ([0.03, 0.12], (0.03, 0.03, 0.15), np.pi * 0.03 ** 2 * 0.24 + 4.0 / 3.0 * np.pi * 0.03 ** 3),
    "cylinder": ([0.04, 0.07], (0.04, 0.04, 0.07), np.pi * 0.04 ** 2 * 0.14),
}


def _triangles(gtype, size):
    (verts, normals, idx), scale = build_geom_mesh(gtype, size)
    assert verts.ndim == 2 and verts.shape[1] == 3 and normals.shape == verts.shape, (verts.shape, normals.shape)
    assert idx.ndim == 1 and len(idx) % 3 == 0 and idx.max() < len(verts)
    v = verts.astype(np.float64) * np.asarray(scale, np.float64)
    return v, v[idx.astype(np.int64)].reshape(-1, 3, 3), normals.astype(np.float64), idx.astype(np.int64)


def _check(gtype, built_size, want=None):
    """the mesh build_geom_mesh gives for built_size against the shape of `want` (default: built_size's own, the shipped table)"""
    half, volume = (want or SHAPES[gtype])[1:]
    v, tri, normals, idx = _triangles(gtype, built_size)
    lo, hi = v.min(axis=0), v.max(axis=0)
    # the bounding box is the half extents, on both sides: centred on the geom's origin
    assert np.abs(hi - np.asarray(half)).max() < EXTENT_TOL, (gtype, "upper corner", hi, half)
    assert np.abs(lo + np.asarray(half)).max() < EXTENT_TOL, (gtype, "lower corner", lo, half)
    # signed volume of the closed surface: positive when every triangle faces outward
    vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
    assert vol > 0.0, (gtype, "wound inward", vol)
    assert abs(vol - volume) < VOLUME_TOL * volume, (gtype, vol, volume)
    # each triangle's winding agrees with its vertex normals (the renderer lights by them)
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vertex_normal = normals[idx].reshape(-1, 3, 3).sum(axis=1)
    area = np.linalg.norm(face_normal, axis=1)
    live = area > 1e-12   # a pole's sliver has no winding
    assert (np.einsum("ij,ij->i", face_normal[live], vertex_normal[live]) > 0.0).all(), (gtype, "a face against its normals")
    return v


@pytest.mark.parametrize("gtype", sorted(SHAPES))
def test_primitive_is_its_size(gtype):
    _check(gtype, SHAPES[gtype][0])


@pytest.mark.parametrize("gtype", ["capsule", "cylinder"])
def test_axis_runs_through_the_origin_along_z(gtype):
    """a capsule and a cylinder lie along local z, centred: the rim's points average to the axis at every ring of z, and the
    mesh's ends are symmetric about z = 0"""
    v = _check(gtype, SHAPES[gtype][0])
    for z in np.unique(np.round(v[:, 2], 9)):
        ring = np.unique(np.round(v[np.abs(v[:, 2] - z) < 1e-9][:, :2], 9), axis=0)   # (a ring's seam vertex is stored twice)
        assert len(ring) == 1 or len(ring) >= 24, (gtype, z, len(ring))   # a pole, or a ring of the 24 segments
        assert np.abs(ring.mean(axis=0)).max() < 1e-8, (gtype, z, ring.mean(axis=0))
    assert abs(v[:, 2].min() + v[:, 2].max()) < EXTENT_TOL
    r = np.hypot(v[:, 0], v[:, 1])
    assert abs(r.max() - SHAPES[gtype][0][0]) < EXTENT_TOL, "the radius is the first size, not the half length"


def test_cylinder_has_flat_caps_at_its_half_length():
    v, tri, _, _ = _triangles("cylinder", SHAPES["cylinder"][0])
    h = SHAPES["cylinder"][0][1]
    assert set(np.round(np.unique(v[:, 2]), 9)) == {-h, h}, "a cylinder has two rims, no rings in between"
    cap = np.abs(tri[:, :, 2] - h).max(axis=1) < 1e-9   # triangles on the top cap
    assert cap.any() and (np.cross(tri[cap, 1] - tri[cap, 0], tri[cap, 2] - tri[cap, 0])[:, 2] > 0).all(), "the top cap faces +z"


@pytest.mark.parametrize("gtype, wrong", [
    ("cylinder", [0.07, 0.04]),    # radius and half length swapped
    ("cylinder", [0.04, 0.035]),   # half length halved
    ("cylinder", [0.04, 0.14]),    # the full length taken for the half length
    ("capsule", [0.12, 0.03]),
    ("capsule", [0.03, 0.24]),
    ("ellipsoid", [0.03, 0.05, 0.08]),
    ("ellipsoid", [0.05, 0.03, 0.04]),
    ("box", [0.05, 0.04, 0.02]),
    ("sphere", [0.14]),
])
def test_a_planted_wrong_size_fails(gtype, wrong):
    with pytest.raises(AssertionError):
        _check(gtype, wrong)


def test_a_planted_inward_winding_fails(monkeypatch):
    """the same check on a mesh with its triangles reversed: the volume is negative"""
    real = build_geom_mesh

    def reversed_winding(gtype, size):
        (verts, normals, idx), scale = real(gtype, size)
        return (verts, normals, idx.reshape(-1, 3)[:, ::-1].reshape(-1).copy()), scale

    monkeypatch.setattr(sys.modules[__name__], "build_geom_mesh", reversed_winding)
    with pytest.raises(AssertionError, match="wound inward"):
        _check("cylinder", SHAPES["cylinder"][0])


def test_unknown_type_is_refused():
    with pytest.raises(ValueError, match="unknown geom type"):
        build_geom_mesh("plane", [0.0, 0.0, 0.1])
