"""Smooth bones, tendons that run into them, and bellies of a muscle's measured proportions. Needs numpy only."""
from collections import deque

import numpy as np
import pytest

from diffneusim.viz import batch as B
from diffneusim.viz import bones as O
from diffneusim.viz.dnrec_io import drawn_routes

LONG = B.MuscleStyle(lead=0.25, tendon=0.28, thin=0.0012, tip=6.0, slender=10.0, stout=3.4)          # as the realistic look draws them


def ball(turns, radius=0.05):
    """(corners, faces) of a ball of 20 * 4 ** turns flat triangles, as an STL file holds it: every triangle has corners of its own."""
    g = 0.5 * (1.0 + np.sqrt(5.0))
    v = np.array([np.roll((0.0, a, b * g), k) for k in range(3) for a in (-1, 1) for b in (-1, 1)])
    near = np.linalg.norm(v[:, None] - v[None], axis=2) < 2.1
    t = np.array([v[[i, j, k]] for i in range(12) for j in range(i) for k in range(j) if near[i, j] and near[j, k] and near[k, i]])
    t = np.where((np.linalg.det(t) > 0)[:, None, None], t, t[:, ::-1])
    for _ in range(turns):
        m = 0.5 * (t + np.roll(t, -1, axis=1))
        t = np.concatenate([np.stack([t[:, k], m[:, k], m[:, k - 1]], axis=1) for k in range(3)] + [m])
    x = t.reshape(-1, 3)
    return radius * x / np.linalg.norm(x, axis=1, keepdims=True), np.arange(len(x), dtype=np.uint32)


def _volume(x, t):
    return np.linalg.det(x[t]).sum() / 6.0


def _shared(t):
    """How many triangles meet at each edge."""
    e = np.sort(np.stack([t, np.roll(t, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    return np.unique(e, axis=0, return_counts=True)[1]


def test_a_ball_of_flat_faces_comes_out_round():
    v, f = ball(2)
    x, n, t = O.rounded(v, f, 0.004)
    t = t.reshape(-1, 3)
    away = x / np.linalg.norm(x, axis=1, keepdims=True)
    assert np.abs(np.linalg.norm(x, axis=1) - 0.05).max() < 4e-4                                      # its flat faces lie up to 1 mm inside
    assert np.einsum("ij,ij->i", n, away).min() > 0.999 and len(t) == 16 * 320 and _volume(x.astype(float), t) > 0.0
    assert O.rounded(*ball(4), 0.004) is None                                                        # fine enough as it is
    box = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    assert O.rounded(box, faces.ravel(), 0.004) is None                                               # a box keeps its corners


def test_triangles_that_share_corners_come_close_together():
    """so a graphics card, which keeps the last few corners it worked out, does little twice"""
    t = O.rounded(*ball(2), 0.004)[2]
    kept, work = deque(maxlen=32), 0
    for corner in t.ravel().tolist():
        if corner not in kept:
            kept.append(corner)
            work += 1
    assert work < 1.3 * (len(t) // 3)                                                                 # 3 when no triangle finds a corner again


def test_faults_of_a_file_are_mended():
    """A triangle that is missing, there three times, or hangs loose, alone or as a flap of two, two neighbours that are there twice, and a small hole;
    a wide one stays open."""
    x, t = O._welded(*ball(2))
    whole, out = _volume(x, t), 1.4 * x[:1]
    a, b = t[7, 0], t[7, 1]
    c = len(x)
    round_one, beside = (t == t[100, 0]).any(axis=1), np.isin(t, t[40]).sum(axis=1) == 2
    broken = dict(missing=t[1:], thrice=np.concatenate([t, t[5:6], t[5:6]]), loose=np.concatenate([t, [(a, b, c)]]), flap=np.concatenate([t, [(a, b, c), (b, a, c)]]),
                  twice=np.concatenate([t, t[40:41], t[beside][:1]]), hole=t[~round_one])
    for name, faces in broken.items():
        y, s = O.mended(np.concatenate([x, out]), faces)
        assert (_shared(s) == 2).all() and abs(_volume(y, s) / whole - 1.0) < 0.01, name
        assert len(np.unique(np.stack([s, np.roll(s, -1, axis=1)], axis=2).reshape(-1, 2), axis=0)) == 3 * len(s), name          # they all face outwards
        assert np.array_equal(np.unique(s), np.arange(len(y))), name                                  # and no corner is left without a triangle
    cap = x[t].mean(axis=1)[:, 2] > 0.03
    y, s = O.mended(x, t[~cap])
    assert (_shared(s) == 1).sum() > 8 and len(s) == (~cap).sum()


def test_a_mesh_cut_open_keeps_a_smooth_rim():
    v, f = ball(2)
    t = f.reshape(-1, 3)[v[f].reshape(-1, 3, 3).mean(axis=1)[:, 2] < 0.03]
    x, n, _ = O.rounded(v, t.ravel(), 0.004)
    assert np.isfinite(x).all() and np.abs(np.linalg.norm(n, axis=1) - 1.0).max() < 1e-4
    assert np.linalg.norm(x, axis=1).max() < 0.052 and np.linalg.norm(x, axis=1).min() > 0.047


def _turned(axis, angle, at):
    q = np.r_[np.cos(0.5 * angle), np.sin(0.5 * angle) * np.asarray(axis, float) / np.linalg.norm(axis)]
    return np.r_[np.asarray(at, float), q]


def _body():
    """Three balls of 5 cm above each other, the third welded to the second; a fourth, beside it, only coupled to it, like a kneecap."""
    model = dict(bodies=[dict(joint="free", parent=-1), dict(joint="revolute", parent=0), dict(joint="fixed", parent=1), dict(joint="fixed", parent=1)], render_couplings={"3": {}})
    pose = np.array([_turned((0, 0, 1), 0.0, at) for at in ((0, 0, 0), (0, 0, 0.4), (0, 0, 0.6), (0.2, 0, 0.4))])
    x = ball(4)[0]
    return model, [(b, x, 20.0 * x) for b in range(4)], pose


def _muscles(model, *ends):
    """Straight muscles as (body, point, body, point), their model's and a record's rows."""
    model["muscles"] = [dict(path=[dict(body=a, off=p), dict(body=b, off=q)]) for a, p, b, q in ends]
    poly = np.array([[2.0, *p, *q, 0.0, 0.0, 0.0] for _, p, _, q in ends])
    long = np.linalg.norm(poly[:, 4:7] - poly[:, 1:4], axis=1)
    return poly, np.stack([0.0 * long + 0.5, 0.0 * long + 1e-5, long, 0.2 * long], axis=1)


def test_tendons_run_into_the_bones():
    model, balls, pose = _body()
    poly, act = _muscles(model, (0, (0.0, 0.0, 0.058), 1, (0.0, 0.0, 0.342)),                         # 8 mm off the bones it hangs on
                         (0, (0.0, 0.0, 0.049), 1, (0.0, 0.058, 0.6)),                                # 1 mm deep; and by the ball that is welded to the body it hangs on
                         (0, (0.0, 0.0, 0.03), 1, (0.142, 0.0, 0.4)),                                 # 2 cm deep; and by the one that is only coupled to it
                         (0, (0.0, 0.0, 0.12), 1, (0.0, 0.0, 0.25)))                                  # too far from any
    anatomy = O.Anatomy(model, balls, poly, act, pose, LONG)
    n, more = anatomy.paths(poly, pose)
    assert n[:, 0].tolist() == [4, 4, 2, 2]
    first, last = n[:, 1:4], np.array([row[3 * int(row[0]) - 2:][:3] for row in n])
    depth = lambda at, body, pose: 0.05 - np.linalg.norm(at - pose[body, :3], axis=-1)
    for i, k, at, body in ((0, 0, first, 0), (0, 1, last, 1), (1, 0, first, 0), (1, 1, last, 2)):
        assert depth(at[i], body, pose) == pytest.approx(0.003, abs=1e-6) and 0.0 < more["beyond"][i, k] < 0.013
    assert np.array_equal(first[2:], poly[2:, 1:4]) and np.array_equal(last[2:], poly[2:, 4:7]) and (more["beyond"][2:] == 0.0).all()

    moved = pose.copy()                                                                               # the bodies move: the ends go along, each with its bone
    moved[0], moved[1], moved[2] = _turned((1, 0, 0), 0.7, (0.1, 0.0, 0.0)), _turned((0, 1, 0), -0.4, (0.1, 0.2, 0.4)), _turned((0, 1, 0), -0.4, (0.0, 0.2, 0.6))
    n, _ = anatomy.paths(poly, moved)
    at = B.quat_to_mat3(moved[0, 3:7][None])[0].T @ (n[0, 1:4] - moved[0, :3])
    assert np.allclose(at, first[0], atol=1e-6)
    assert depth(n[1, 10:13], 2, moved) == pytest.approx(0.003, abs=1e-6)
    n, _ = O.Anatomy(None, balls, poly, act, pose, LONG).paths(poly, pose)                            # a record that does not say what its muscles hang on
    assert np.array_equal(n[:, :7], poly[:, :7])


def test_the_rows_of_a_record_are_the_muscles_that_can_be_drawn():
    model, balls, pose = _body()
    poly, act = _muscles(model, (0, (0.0, 0.0, 0.058), 1, (0.0, 0.0, 0.342)), (0, (0.0, 0.0, 0.058), 0, (0.0, 0.0, 0.342)))
    model["muscles"][1:1] = [dict(name="a length and no route"), dict(origin=dict(body=0, pos=[0.0, 0.0, 0.0]), insertion=dict(body=1, pos=[0.0, 0.0, 0.0]))]
    assert [(r[0]["body"], r[-1]["body"]) for r in drawn_routes(model)] == [(0, 1), (0, 1), (0, 0)]
    with pytest.raises(AssertionError, match="draws 2 muscles, and its model has 3"):
        O.Anatomy(model, balls, poly, act, pose, LONG)


def _rings(act, style=LONG, more=None, points=((0.0, 0.0, 0.0), (0.0, 0.0, 0.4))):
    poly = np.array([[len(points), *np.ravel(points)]])
    m = B.muscle_split(poly, act, lead=style.lead, **(more or {}))
    return m, B.muscle_rings(m, style=style, aspect=1.6)


def test_a_belly_is_as_long_as_measured_and_keeps_its_volume():
    """100 ml on fibres of 5 cm in a muscle of 40 cm: the fibres' own length would make a ball of it."""
    volume = lambda r: (np.pi * r[:, 3] ** 2 * np.linalg.norm(np.diff(r[:, :3], axis=0, append=r[-1:, :3]), axis=1)).sum()
    act = np.array([[0.0, 1e-4 / np.pi, 0.4, 0.05]])
    sheet = B.sheets(act, LONG)
    m, rings = _rings(act, more=dict(sheet=sheet))
    assert m.belly_hi[0] - m.belly_lo[0] == pytest.approx(0.7 * 0.4) and m.belly_lo[0] == pytest.approx(0.25 * 0.12)
    assert 1.0 < volume(rings) / 1e-4 < 1.15                                                          # the tendon comes on top
    slim = act * [1.0, 0.02, 1.0, 1.0]                                                                # 2 ml: ten times as long as wide, before that limit
    m, _ = _rings(slim, more=dict(sheet=B.sheets(slim, LONG)))
    assert (m.belly_hi - m.belly_lo)[0] == pytest.approx(10.0 * 2.0 * B.belly_radii(m, LONG)[0][0], rel=1e-6)

    m, _ = _rings(act, more=dict(sheet=sheet, beyond=np.array([[0.01, 0.02]])), points=((0.0, 0.0, -0.01), (0.0, 0.0, 0.42)))
    assert m.belly_lo[0] == pytest.approx(0.01 + 0.25 * 0.12) and m.belly_hi[0] == pytest.approx(0.01 + 0.25 * 0.12 + 0.28)       # led on into the bones, it stays where it was

    short, drawn = _rings(act - [[0.0, 0.0, 0.0, 0.02]], more=dict(sheet=sheet))                       # it shortens by what its fibres do, and swells
    assert short.belly_hi[0] - short.belly_lo[0] == pytest.approx(0.7 * 0.4 - 0.02)
    assert drawn[:, 3].max() > 1.02 * rings[:, 3].max() and volume(drawn) == pytest.approx(volume(rings), rel=0.02)
    assert B.sheets(act, B.MuscleStyle())[0] == 0.0                                                   # in the older looks the red part is as long as the fibres
    assert rings[1, 3] < 0.3 * rings[len(rings) // 8, 3] or rings[1, 3] < 0.0012                       # and the tendon's end is thin


def test_the_flat_side_faces_away_from_the_bone():
    """A belly is thin along the way out from the bone it lies on, or in a body without bones from the body's middle; and so it stays when the body turns."""
    model, balls, pose = _body()
    poly, act = _muscles(model, (0, (0.06, 0.0, -0.2), 1, (0.06, 0.0, 0.2)), (0, (0.0, 0.07, -0.2), 1, (0.0, 0.07, 0.2)))
    act[:, 1] = 2e-6
    middle = pose[:, :3].mean(axis=0)
    for bones, out in ((balls, ((1.0, 0.0), (0.0, 1.0))), ((), ((0.06, 0.0) - middle[:2], (0.0, 0.07) - middle[:2]))):
        anatomy, wide = O.Anatomy(model, bones, poly, act, pose, LONG), []
        for turn in (0.0, 1.1, 2.9, 4.0):
            q = _turned((0.3, 1.0, 0.4), turn, (0, 0, 0))
            R = B.quat_to_mat3(q[None, 3:])[0]
            row = poly.copy()
            row[:, 1:7] = (row[:, 1:7].reshape(-1, 3) @ R.T).reshape(-1, 6)
            row, more = anatomy.paths(row, np.array([np.r_[R @ p[:3], q[3:]] for p in pose]))
            rings = B.muscle_rings(B.muscle_split(row, act, lead=LONG.lead, **more), style=LONG, aspect=1.6)
            wide.append([rings[rings[:, 18] == i, 8:11] @ R for i in (0, 1)])                         # which way they are wide, in the body's axes
        for i, way in enumerate(out):
            assert np.abs(wide[0][i][len(wide[0][i]) // 2, :2] @ way) / np.linalg.norm(way) < 0.05
            assert max(np.abs(w[i] - wide[0][i]).max() for w in wide) < 1e-3
