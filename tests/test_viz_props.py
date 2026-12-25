"""Things in the realistic look (diffneusim/viz/props.py): markers and recorded objects that stand in the scene with the bodies, and which of a record's
geoms a picture starts with. Needs the viz extra and an OpenGL context (no GPU compute)."""
import os

import numpy as np
import pytest

pytest.importorskip("moderngl")

from diffneusim.viz import markers as K, props, render, renderer  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import CONTACT_RGB, SELFCOL_RENDER_GROUP, write_dnrec  # noqa: E402
import test_viz_bones as T  # noqa: E402
import test_viz_looks as L  # noqa: E402

W, H = L.W, L.H
BONE = [*render.MODEL_BONE, 1.0]
SOFTWARE = os.environ.get("GALLIUM_DRIVER") == "llvmpipe"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return L._clip(tmp_path_factory.mktemp("rec") / "ball.dnrec")


class Shot(L.Shot):
    """test_viz_looks.Shot with markers. The white studio by default."""

    def __init__(self, clip, **kw):
        super().__init__(clip, **{**dict(place="white", subframes=4, aperture=0.0), **kw})

    def picture(self, *markers, frame=1, of=list):
        return renderer._render_frame(self.ctx, self.ms, self.fbo, self.scene, self.cam, self.proj, self.opt.width, self.opt.height, frame, self.opt.background, of(markers)).astype(int)

    def patch(self, im, p, r=2):
        """Mean colour round the pixel where the point p is seen."""
        x, y = (int(c) for c in self.pixel(p))
        assert r <= x < self.opt.width - r and r <= y < self.opt.height - r, (p, x, y)
        return im[y - r:y + r + 1, x - r:x + r + 1].mean(axis=(0, 1))


def _record(path, *bodies, frames=3, dt=0.01, muscles=0, free=()):
    """Bodies (geoms, place), standing still, or moving when there is a place for every frame; `free`: which of them are free objects."""
    pose = np.stack([np.hstack([np.broadcast_to(np.asarray(at, np.float32), (frames, 3)), np.tile(np.float32([1, 0, 0, 0]), (frames, 1))]) for _, at in bodies], axis=1)
    write_dnrec(str(path), pose, np.zeros((frames, 6), np.float32), np.zeros((frames, muscles, 7), np.float32), np.zeros((frames, muscles, 4), np.float32), np.zeros((frames, 1, 7), np.float32),
                [{"name": f"b{i}", "geoms": geoms, **({"free": True} if i in free else {})} for i, (geoms, _) in enumerate(bodies)], dt)
    return DnRec(str(path))


def _bone(tmp_path):
    """A mesh geom in the bones' colour: a tetrahedron of 20 cm."""
    v = 0.2 * np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], "<f4")
    tri = np.zeros(4, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri["v"] = v[[(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]]
    path = tmp_path / "bone.stl"
    path.write_bytes(bytes(80) + np.uint32(4).tobytes() + tri.tobytes())
    return {"type": "mesh", "file": str(path), "scale": [1.0, 1.0, 1.0], "rgba": BONE}


@pytest.mark.parametrize("mesh", [("sphere",), ("box",), ("cylinder",), ("line",), ("cord",), ("cone", 0.4), ("cone", 1.6), ("ring", 0.8), ("quad",), ("triangle",)])
def test_hulls_hold_their_meshes(mesh):
    rng = np.random.default_rng(3)
    models = np.tile(np.eye(4), (20, 1, 1))
    models[:, :3, :3] = np.linalg.qr(rng.normal(size=(20, 3, 3)))[0] * rng.uniform(0.05, 2.0, (20, 1, 3))
    models[:, :3, 3] = rng.uniform(-5, 5, (20, 3))
    if mesh[0] in ("cylinder", "line", "cord", "cone", "ring"):                # these are round
        models[:, :3, 1] *= (np.linalg.norm(models[:, :3, 0], axis=1) / np.linalg.norm(models[:, :3, 1], axis=1))[:, None]
    v = props._mesh(mesh)[0]
    p = np.einsum("nij,vj->nvi", models[:, :3, :3], v) + models[:, None, :3, 3]
    middle, axes, radius = props.hulls(mesh, models)
    away = p - middle[:, None]
    far = np.linalg.norm(away, axis=2).max(axis=1)
    assert (far <= radius + 1e-5).all() and (far >= 0.75 * radius).all(), (far, radius)
    for k in range(3):                                                         # and so does the box, on every one of its own axes
        l = np.linalg.norm(axes[:, :, k], axis=1)
        d = models[:, :3, k] / np.linalg.norm(models[:, :3, k], axis=1, keepdims=True)
        assert (np.abs(np.einsum("nvi,ni->nv", away, d)).max(axis=1) <= l + 1e-5).all()


def test_a_marker_stands_in_the_scene(clip):
    """It takes the key light away from the floor behind it and shows in a glossy floor. A ball of alpha 0.3 takes 0.3 of the light, and hides 0.3 of what is
    behind it."""
    at, r = np.array([0.9, -0.55, 0.25]), 0.16
    ball = lambda alpha: K.SphereMarker(center=tuple(at), radius=r, color=(0.9, 0.1, 0.1), alpha=alpha)
    s = Shot(clip, place="court", subframes=64)                                # its lamps are small, so its shadows are deep
    none, solid, sheer = (s.picture(*m) for m in ((), (ball(1.0),), (ball(0.3),)))
    key = s.scene.realistic.key_dir
    shade = at - key * (at[2] - s.scene.ground_z) / key[2]
    dark = [s.patch(im, shade).mean() for im in (none, solid, sheer)]
    red = [s.patch(im, at) @ (1.0, -0.5, -0.5) for im in (none, solid, sheer)]
    away = np.abs(solid - none)[:H // 3, :W // 4].max()
    s.ctx.release()
    assert dark[1] < 0.80 * dark[0] and 0.2 < (dark[0] - dark[2]) / (dark[0] - dark[1]) < 0.4, dark
    assert red[1] > red[0] + 60 and 0.15 < (red[2] - red[0]) / (red[1] - red[0]) < 0.45, red
    assert away <= 2, "what has nothing to do with it stays"

    s, at = Shot(clip, place="grid", subframes=16), np.array([0.3, -0.55, 0.2])
    none, glow = s.picture(), s.picture(K.SphereMarker(center=tuple(at), radius=r, color=(1.0, 0.95, 0.9)))
    image = at * [1, 1, -1] + [0, 0, 2 * s.scene.ground_z]                     # its mirror image under the black glass
    assert s.patch(glow, image).mean() > s.patch(none, image).mean() + 5
    s.ctx.release()


def test_things_far_off_leave_the_body_alone(clip):
    """A ball at the far end of a field does not move the focus, and the body's shadow maps stay as fine as they are without it."""
    s = Shot(clip)
    r = s.scene.realistic
    state = lambda: (r.focus, r.lens, *r.key_fit[0][[0, 1, 3]], *r.actor, *r.amb_fit)
    im, alone = s.picture(), state()
    far = K.SphereMarker(center=(-3.0, 15.0, 0.11), radius=0.11)               # out of the picture
    seen, with_far = s.picture(far), state()
    assert r.key_fit[1, 0] > 0.0, "the second box of the key light holds it"
    assert np.allclose(alone, with_far) and np.abs(seen - im).max() <= 2
    s.picture(K.SphereMarker(center=(1.0, 0.0, 0.11), radius=0.11))
    assert r.key_fit[1, 0] == 0.0 and r.key_fit[0, 3] > alone[4], "one beside the body shares its map"
    s.picture(K.SphereMarker(center=(400.0, 0.0, 0.11), radius=0.11), frame=2)
    assert r.key_fit[1, 0] == 0.0, "beyond reach there are no shadows"
    s.ctx.release()


AT, TURN = (0.3, -0.5, 0.5), tuple(K.quat_from_to((0, 0, 1), (1, 0, 0)))                           # a place beside the body; an image's face turned toward +x
SHEER = {"ball": lambda a: K.SphereMarker(center=AT, radius=0.25, color=(0.5, 0.5, 0.5), alpha=a), "box": lambda a: K.BoxMarker(center=AT, size=(0.25,) * 3, color=(0.5, 0.5, 0.5), alpha=a),
         "drum": lambda a: K.CylinderMarker(a=(0.3, -0.5, 0.25), b=(0.3, -0.5, 0.75), radius=0.25, color=(0.5, 0.5, 0.5), alpha=a),
         "pane": lambda a: K.QuadMarker(center=AT, size=(0.5, 0.5), image=np.full((4, 4, 3), 128, np.uint8), quat=TURN, alpha=a)}


def test_alpha_is_what_a_thing_hides(clip):
    """Of what is behind it, for a pane with its one wall and a ball with its two, and without grain, though no wall is drawn before another."""
    s = Shot(clip, width=320, height=180, camera=(0.0, 0.0, 3.0), subframes=16)
    s.scene.geom_mask = np.array([False])
    s.scene.set_muscle_mode("off")
    screens = [K.QuadMarker(center=(-0.6, -0.5, 0.5), size=(0.9, 0.9), image=np.full((4, 4, 3), v, np.uint8), quat=TURN) for v in (190, 130)]
    light, dark = (s.patch(s.light(x), AT, 6).mean() for x in screens)
    x, y = (int(c) for c in s.pixel(AT))
    for name, thing in SHEER.items():
        for a in (0.2, 0.5, 0.8):
            hidden = 1.0 - (s.patch(s.light(screens[0], thing(a)), AT, 6) - s.patch(s.light(screens[1], thing(a)), AT, 6)).mean() / (light - dark)
            rough = np.diff(s.picture(screens[0], thing(a))[y - 6:y + 7, x - 6:x + 7], 2, axis=1).std() / 6 ** 0.5
            assert abs(hidden - a) < 0.01 and rough < 1.5, (name, a, hidden, rough)
    s.ctx.release()


def test_overlays_lie_behind_what_one_sees_through(clip):
    """Arrows go over the finished picture. A thing in front of one still hides of it what its alpha says, and one behind it nothing, also of an arrow that is
    itself blended; a net darkens it."""
    s = Shot(clip, camera=(0.0, 0.0, 3.0), subframes=8)
    arrow = lambda x, a=1.0: K.ArrowMarker(origin=(x, AT[1] * (3.0 - x) / (3.0 - AT[0]), 0.0), vector=(0.0, 0.0, 1.1), radius=0.06, color=(0.9, 0.05, 0.05), alpha=a)        # in line with AT
    red = lambda *ms: s.patch(s.picture(*ms), AT, 1) @ (1.0, -0.5, -0.5)
    for x, a, share in ((-0.3, 1.0, 1.0), (0.9, 1.0, 0.0), (0.9, 0.5, 0.5)):                                # `share`: how much of the thing's own tinge is seen
        bare = red(arrow(x, a)) - share * red()
        for name, thing in SHEER.items():
            for alpha in (0.3, 0.9):
                seen = (red(thing(alpha), arrow(x, a)) - share * red(thing(alpha))) / bare
                assert abs(seen - (1.0 - alpha if x < 0 else 1.0)) < 0.04, (name, x, a, alpha, seen)
    n = np.arange(-0.24, 0.25, 0.04)
    net = K.LineSetMarker(segments=np.array([[(0.3, -0.5 + a, 0.2), (0.3, -0.5 + a, 0.8)] for a in n], np.float32), radius=0.004, color=(0.02, 0.02, 0.02))
    plain, netted = s.picture(arrow(-0.3)), s.picture(net, arrow(-0.3))
    assert (plain - netted)[tuple(np.s_[c - 8:c + 9] for c in (int(s.pixel(AT)[1]), int(s.pixel(AT)[0])))].max() > 25
    s.ctx.release()


def test_odd_markers(clip):
    """An iterator and a class of one's own draw as the list and the class do, in every look; a ring may be all but a disc."""
    class Buoy(K.SphereMarker):
        pass

    at = dict(center=(0.5, -0.5, 0.2), radius=0.15, color=(0.9, 0.1, 0.1))
    for look in ("academic", "studio", "realistic"):
        s = Shot(clip, look=look, subframes=1)
        none, one = s.picture(), s.picture(K.SphereMarker(**at))
        assert (np.abs(one - none).max(axis=2) > 30).sum() > 100
        for ms, of in (((K.SphereMarker(**at),), iter), ((Buoy(**at),), list)):
            if look == "realistic":
                s.scene.realistic._still = None                                # a view that stays as it is goes on being refined
            assert (s.picture(*ms, of=of) == one).all(), (look, of)
        disc = s.picture(K.RingMarker(center=(0.6, -0.5), radius=0.2, width=0.1999, color=(0.9, 0.1, 0.1)))
        assert s.patch(disc, (0.6, -0.5, s.scene.ground_z), 1) @ (1.0, -0.5, -0.5) > 60, look
        s.ctx.release()


def test_a_marker_that_is_nowhere(clip):
    """Not a number, as after a simulation that blew up: it is not there, and the others are."""
    s = Shot(clip)
    here, lost = K.SphereMarker(center=(0.5, -0.5, 0.2), radius=0.1), K.SphereMarker(center=(np.nan, 0.0, 0.2), radius=0.1)
    one = s.picture(here)
    s.scene.realistic._still = None
    assert (s.picture(here, lost) == one).all()
    s.ctx.release()


def test_a_fast_ball_leaves_a_blur(tmp_path):
    """At 10 m/s it covers 10 cm while the shutter is open for 0.01 s. One that has just been put there, or with the shutter at 0, leaves none."""
    at = lambda x: K.SphereMarker(center=(x, -0.5, 0.45), radius=0.08, color=(0.05, 0.05, 0.05))
    clip = L._clip(tmp_path / "b.dnrec", at=np.tile(((0.0, 0.0, L.HIGH),), (4, 1, 1)))        # at a clip's last frame the shutter opens for half as long

    def wide(before, shutter):
        s = Shot(clip, subframes=32, shutter=shutter, camera=(-1.5708, 0.0, 3.0))          # seen from the side
        none = s.picture()
        for f, x in enumerate(before):
            s.picture(at(x), frame=f)
        dark = none - s.picture(at(0.0), frame=len(before))
        x0, y = s.pixel((0.0, -0.5, 0.45))
        metre = s.pixel((1.0, -0.5, 0.45))[0] - x0
        s.ctx.release()
        return np.clip(dark[int(y)].mean(axis=1), 0, None).sum() / dark[int(y)].mean(axis=1).max() / metre, (dark[int(y)].max(axis=1) > 8).sum() / metre

    assert abs(wide((-0.2, -0.1), 0.01)[1] - 0.26) < 0.04
    for before, shutter in (((-0.2, -0.1), 0.0), ((-0.1,), 0.01), ((-0.1, -0.1), 0.01), ((-10.0, -5.0), 0.01)):
        assert abs(wide(before, shutter)[1] - 0.16) < 0.03, (before, shutter)


def _paces(*pictures, mesh=("sphere",), dt=0.02):
    """What props.paces makes of the lists of markers of pictures `dt` apart: the paces it believes in the last one, (N, 9)."""
    pace, last = None, None
    for ms in pictures:
        new = np.concatenate([K.marker_models(m, 0.0)[1] for m in ms])
        pace, seen = (np.full((len(new), 9), np.nan), None) if last is None else props.paces(new, last, pace, dt, mesh[0] in props.ROUND)
        last = new
    return seen


def test_which_marker_moved_where():
    """A list does not say which marker is which. A shifted list, or one put elsewhere, is no motion; steady motion is, whatever else is in the list."""
    ball = lambda x, z=0.1: K.SphereMarker(center=(x, 0.0, z), radius=0.1)
    window = lambda i: [ball(0.7 * k) for k in range(i, i + 5)]
    assert not _paces(window(0), window(1), window(2), window(3)).any(), "steps that lie ready: the first goes, a new one comes"
    assert not _paces([ball(0.0)], [ball(0.0)], [ball(0.7)]).any() and not _paces([ball(0.0)], [ball(0.7)], [ball(0.0)]).any(), "a target that hops"
    still = [ball(3.0), ball(4.0)]
    seen = _paces(*([ball(0.2 * k), *still] for k in range(4)))
    assert np.allclose(seen[0, :3], (10.0, 0.0, 0.0), atol=1e-3) and not seen[1:].any()
    seen = _paces([ball(0.0), *still], [*still, ball(0.2)], [still[1], ball(0.4), still[0]])
    assert np.allclose(seen[1, :3], (10.0, 0.0, 0.0), atol=1e-3) and not seen[[0, 2]].any(), "the same in any order"
    drop = [0.1 + 5.0 * t - 4.905 * t * t for t in np.arange(4) * 0.02]                  # thrown up: 0.2 m/s slower from picture to picture
    assert np.isclose(_paces(*([ball(0.0, z)] for z in drop))[0, 2], (drop[3] - drop[2]) / 0.02, atol=1e-3)
    assert not _paces(still, [*still, ball(1.0)], [*still, ball(1.1), ball(9.0)]).any(), "more than there were"


def test_a_moving_thing_keeps_its_size():
    """A rolling ball and a swinging rod turn about themselves while the shutter is open; they do not grow or shrink."""
    turned = lambda a, axis: (np.cos(a / 2), *(np.sin(a / 2) * np.asarray(axis)))
    ball = lambda k: [K.SphereMarker(center=(0.2 * k, 0.0, 0.1), radius=0.1, quat=turned(2.0 * k, (0.0, 1.0, 0.0)))]
    rod = lambda k: [K.CylinderMarker(a=(0.0, 0.0, 1.0), b=(np.sin(0.3 * k), 0.0, 1.0 + np.cos(0.3 * k)), radius=0.03)]
    for thing, mesh, spin in ((ball, ("sphere",), 100.0), (rod, ("cylinder",), 15.0)):
        g = props._Group(mesh, False, None, [(K.marker_models(thing(3)[0], 0.0)[1], (1, 1, 1, 1), 0.0, np.zeros(1, bool))])
        g.rate = _paces(*(thing(k) for k in range(4)), mesh=mesh)
        assert np.allclose(g.rate[0, 3:6], (0.0, spin, 0.0), atol=0.05), g.rate
        size = lambda m: np.linalg.norm(m[0, :3, :3], axis=0)
        for t in (-0.01, 0.01):
            now, true = g.at(t), K.marker_models(thing(3 + t / 0.02)[0], 0.0)[1]
            assert np.allclose(size(now), size(g.models), rtol=1e-3)
            assert np.allclose(now[0, :3, 2], true[0, :3, 2], atol=2e-3), "turned as far as it is at that instant"


def test_a_still_view_refines_with_markers(clip):
    s = Shot(clip, subframes=1)
    ball = lambda x, **kw: K.SphereMarker(center=(x, -0.5, 0.2), radius=0.1, **kw)
    counts = []
    for m in (ball(0.5), ball(0.5), ball(0.6), ball(0.6), ball(0.6, material="metal"), ball(0.6, material="metal"), None, None):
        s.picture(*([m] if m else []))
        counts.append(s.scene.realistic.refine)
    assert counts == [1, 2] * 4
    s.ctx.release()


def test_many_pictures_on_panels(clip):
    """Each panel shows its own, however many there are: they do not share the texture units."""
    hues = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
    s = Shot(clip, camera=(0.0, 0.0, 3.0), subframes=1)
    turn = K.quat_from_to((0, 0, 1), (1, 0, 0))                                # toward the camera
    spots = [(0.9, 0.24 * (i % 6) - 0.6, 0.25 + 0.2 * (i // 6)) for i in range(24)]
    ids = [np.full((4, 4, 3), np.array(hues[(i + i // 6) % 6]) * (120 + 5 * i), np.uint8) for i in range(24)]
    im = s.picture(*(K.QuadMarker(center=p, size=(0.2, 0.16), image=a, quat=tuple(turn)) for p, a in zip(spots, ids)))
    for i, p in enumerate(spots):
        c, hue = s.patch(im, p, 1), np.array(hues[(i + i // 6) % 6], bool)
        assert c[hue].min() > c[~hue].max() + 25, (i, c)
    assert len(s.scene.realistic.props.images) == 24
    for i in range(3 * props.IMAGES):                                          # what is no longer shown makes room
        s.picture(K.QuadMarker(center=spots[0], size=(0.2, 0.16), image=np.full((4, 4, 3), i + 1, np.uint8), quat=tuple(turn)))
    assert len(s.scene.realistic.props.images) <= props.IMAGES + 1
    s.ctx.release()


def test_a_net_keeps_its_weight(clip):
    """Cords thinner than a pixel are drawn a pixel wide, and let the more light by: from afar the net takes as much of it as from near by, which is what its
    cords cover."""
    n, half = np.arange(-6, 6.01, 1.0), 0.6
    seg = [[(1.0, 0.1 * a, 0.6 - half), (1.0, 0.1 * a, 0.6 + half)] for a in n] + [[(1.0, -half, 0.6 + 0.1 * a), (1.0, half, 0.6 + 0.1 * a)] for a in n]
    net = K.LineSetMarker(segments=np.array(seg, np.float32), radius=0.003, color=(0.02, 0.02, 0.02))
    taken = []
    for far in (2.6, 6.0):
        s = Shot(clip, width=320, height=180, camera=(0.0, 0.0, far), subframes=16)
        s.scene.geom_mask = np.array([False])
        s.scene.set_muscle_mode("off")
        a, b = s.light(), s.light(net)
        (x0, y0), (x1, y1) = (np.round(s.pixel((1.0, y, z))).astype(int) for y, z in ((0.35, 0.95), (-0.35, 0.65)))
        there = np.s_[y0:y1, min(x0, x1):max(x0, x1)]
        taken.append(1.0 - b[there].mean() / a[there].mean())
        s.ctx.release()
    assert np.allclose(taken, 1.0 - 0.94 ** 2, rtol=0.1, atol=0.0), "two sets of cords 6 mm thick, one every 100 mm"


def test_materials(clip, tmp_path):
    """A football has dark panels that turn with it; a record's geom says what it is made of; an unknown material is an error. Older looks know none."""
    ball = lambda **kw: K.SphereMarker(center=(0.0, -0.6, 0.4), radius=0.2, color=(0.9, 0.9, 0.9), **kw)
    s = Shot(clip, subframes=1, camera=(-1.5708, 0.0, 2.2))
    plain, foot, turned = s.picture(ball()), s.picture(ball(material="football")), s.picture(ball(material="football", quat=(0.924, 0.383, 0.0, 0.0)))
    x, y = (int(c) for c in s.pixel((0.0, -0.6, 0.4)))
    near = np.s_[y - 14:y + 15, x - 14:x + 15]
    assert (foot[near].mean(axis=2) < 70).mean() > 0.08 > (plain[near].mean(axis=2) < 70).mean()
    assert (np.abs(foot - turned)[near].max(axis=2) > 60).mean() > 0.1
    with pytest.raises(AssertionError, match="one of plastic, bone"):
        s.picture(ball(material="cheese"))
    s.ctx.release()

    geom = lambda **kw: ([{"type": "sphere", "size": [0.2], "rgba": [0.9, 0.9, 0.9, 1], **kw}], (0.0, 0.0, 0.4))
    a, b = _record(tmp_path / "a.dnrec", geom()), _record(tmp_path / "b.dnrec", geom(material="football"))
    with pytest.raises(AssertionError, match="one of plastic, bone"):
        Shot(_record(tmp_path / "c.dnrec", geom(material="cheese")))
    for look, changes in (("realistic", True), ("studio", False), ("academic", False)):
        ims = []
        for c in (a, b):
            s = Shot(c, look=look, subframes=1)
            ims.append(s.picture())
            s.ctx.release()
        assert (np.abs(ims[0] - ims[1]).max() > 60) == changes, look


def test_bones_are_clean(tmp_path):
    """Light and even all over, hardly yellow, and without stains."""
    s = Shot(_record(tmp_path / "bone.dnrec", ([dict(_bone(tmp_path), scale=[3.0, 3.0, 3.0])], (0.0, -0.3, 0.3))), width=320, height=240, camera=(0.6, 0.35, 2.2), subframes=16)
    im, face = s.picture(), (0.2, -0.1, 0.5)
    x, y = (int(c) for c in s.pixel(face))
    red, _, blue = s.patch(im, face, 14)
    s.ctx.release()
    assert blue > 180 and blue > 0.85 * red and im[y - 14:y + 15, x - 14:x + 15].mean(axis=2).std() < 4.0


def test_only_bones_are_rounded_and_only_in_the_realistic_look(tmp_path):
    v, f = T.ball(2)
    tri = np.zeros(len(f) // 3, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri["v"] = v[f].reshape(-1, 3, 3)
    (tmp_path / "ball.stl").write_bytes(bytes(80) + np.uint32(len(tri)).tobytes() + tri.tobytes())
    mesh = dict(type="mesh", file=str(tmp_path / "ball.stl"), scale=[1.0, 1.0, 1.0])
    clip = _record(tmp_path / "balls.dnrec", ([dict(mesh, rgba=BONE)], (0.0, 0.0, 0.3)), ([dict(mesh, rgba=[0.2, 0.4, 0.9, 1.0])], (0.3, 0.0, 0.3)), ([dict(mesh, rgba=[0.2, 0.4, 0.9, 1.0], material="bone")], (0.6, 0.0, 0.3)))
    for look in render.RENDER_LOOKS:
        s = Shot(clip, look=look, subframes=1)
        assert [len(m[2]) // len(f) for m in s.scene._rig.meshes] == ([16, 1, 16] if look == "realistic" else [1, 1, 1]), look
        s.ctx.release()


def test_which_geoms_a_picture_starts_with(tmp_path):
    """The realistic look shows the body and the things about it: collision shapes wait for their switch, in extra clips as well, and in records that do not
    say which geoms these are, a ball on a body with a bone is one. The other looks show what they have always shown."""
    bone, ball = _bone(tmp_path), {"type": "sphere", "size": [0.1], "rgba": [*CONTACT_RGB, 1]}
    contact, own = dict(ball, group=1, collider="sphere"), {"type": "capsule", "size": [0.05, 0.1], "rgba": [0.2, 0.9, 0.2, 1], "group": SELFCOL_RENDER_GROUP, "collider": "self"}
    figure = ([bone, contact, own], (0.0, 0.0, 0.5))
    flagged = _record(tmp_path / "flagged.dnrec", figure, ([dict(ball, group=3)], (0.0, 0.6, 0.5)))
    assert renderer.default_geom_groups(flagged, "realistic") == [0, 3] and renderer.default_geom_groups(flagged, "academic") == renderer.default_geom_groups(flagged, "studio") == [0, 1, 3]
    only = _record(tmp_path / "only.dnrec", ([contact], (0.0, 0.0, 0.5)))
    assert renderer.default_geom_groups(only, "realistic") == [1], "nothing else is left"
    beside = _record(tmp_path / "beside.dnrec", ([contact], (0.0, 0.0, 0.5)), ([ball], (0.0, 0.6, 0.5)), free=(1,))
    assert renderer.default_geom_groups(beside, "realistic") == [0, 1], "of the body nothing else is left"

    held = dict(ball, rgba=[0.9, 0.2, 0.2, 1])                                 # not in the contact balls' colour: something the body holds
    plain = _record(tmp_path / "plain.dnrec", ([bone, ball, held], (0.0, 0.0, 0.5)), ([ball], (0.0, 0.6, 0.5)))        # without any flags
    for look, seen in (("realistic", [True, False, True, True]), ("studio", [True, True, True, True])):
        s = Shot(plain, look=look, extra_clips=[render.ExtraClip(clip=str(tmp_path / "flagged.dnrec"), offset=(0.0, 2.0, 0.0)), render.ExtraClip(clip=str(tmp_path / "flagged.dnrec"), offset=(0.0, 4.0, 0.0), geom_groups=(1,))])
        shown = [list(visible) for _, _, visible, _ in s.scene.bodies_at(0)]
        s.picture()
        s.ctx.release()
        assert shown[0] == seen, look
        assert shown[1] == ([True, False, False, True] if look == "realistic" else [True, True, False, True]) and shown[2] == [False, True, False, False], look
    s = Shot(plain, geom_groups=(0, 1))
    assert all(list(s.scene.bodies_at(0))[0][2]), "asked for"
    s.ctx.release()


def test_a_recorded_ball_is_a_thing(tmp_path):
    """A free ball beside a body with bones: far off it does not coarsen the body's shadows, and it casts its own."""
    bone, ball = _bone(tmp_path), {"type": "sphere", "size": [0.12], "rgba": [0.9, 0.2, 0.2, 1]}
    far, near = (_record(tmp_path / f"{i}.dnrec", ([bone], (0.0, 0.0, 0.5)), ([ball], at)) for i, at in enumerate(((9.0, 4.0, 0.12), (0.4, -0.3, 0.2))))
    s = Shot(far)
    s.picture()
    r = s.scene.realistic
    assert r.actor[3] < 0.6 and r.key_fit[1, 0] > 0.0 and len(r.things[0]) == 1
    s.ctx.release()
    s = Shot(near, place="court", subframes=16)
    im, r = s.picture(), s.scene.realistic
    shade = np.array([0.4, -0.3, 0.2]) - r.key_dir * (0.2 - s.scene.ground_z) / r.key_dir[2]
    s.scene.geom_mask = np.array([True, False])
    assert s.patch(im, shade).mean() < 0.93 * s.patch(s.picture(), shade).mean()
    s.ctx.release()


def test_a_body_out_of_sight_keeps_its_place(tmp_path):
    """With its geoms hidden, the focus and the light stay with the body and do not go to the ball far off."""
    ball = {"type": "sphere", "size": [0.12], "rgba": [0.9, 0.2, 0.2, 1]}
    s = Shot(_record(tmp_path / "far.dnrec", ([_bone(tmp_path)], (0.0, 0.0, 0.5)), ([ball], (9.0, 4.0, 0.12)), free=(1,)))
    r = s.scene.realistic
    state = lambda: (s.picture(), np.array([r.focus, r.lens, *r.actor[:3]]), np.array([r.actor[3], r.key_fit[0, 3]]))[1:]
    at, size = state()
    for ball_too in (False, True):
        s.scene.geom_mask = np.array([False, not ball_too])
        hidden = state()
        assert np.allclose(hidden[0], at) and (hidden[1] <= size).all(), (ball_too, at, size, hidden)
    s.ctx.release()


@pytest.mark.parametrize("look", ["academic", "studio", "realistic"])
def test_a_free_object_in_flight(tmp_path, look):
    """It is drawn where it is, with its shadow while it is near; the light and a camera that follows stay with the body. Put elsewhere from one frame to the
    next, as at a reset, it is never on the way between the two."""
    way = [(0.4, -0.3, 0.25), (8.0, -3.0, 2.0), (80.0, -30.0, 2.0)]
    ball = {"type": "sphere", "size": [0.12], "rgba": [0.9, 0.1, 0.1, 1]}
    clip = _record(tmp_path / "flight.dnrec", ([_bone(tmp_path)], (0.0, 0.0, 0.5)), ([ball], way), free=(1,))
    s = Shot(clip, look=look, subframes=1, shutter=0.0)
    im = s.picture(frame=0)
    red = s.patch(im, way[0])
    assert red[0] > 1.6 * red[1:].max(), red
    assert [tuple(np.round(next(iter(s.scene.bodies_at(t)))[1][1, :3], 4)) for t in (0.4, 0.6)] == [way[0], way[1]]
    lo, hi = s.scene._caster_aabb()
    assert (hi - lo).max() < 5.0 and lo[0] < way[0][0] < hi[0]
    s.scene.geom_mask = np.array([True, False])
    (x, y), (_, top), (v, u) = s.pixel(way[0]), s.pixel(np.add(way[0], (0.0, 0.0, 0.12))), np.indices(im.shape[:2])
    off = np.hypot(u - x, v - y) > 1.3 * abs(top - y)
    assert ((s.picture(frame=0) - im).min(axis=2) > 4)[off].sum() > 15
    s.ctx.release()
    ctx, *_, cam, poses, _ = renderer._setup_offscreen(clip, renderer.RenderOptions(look=look, follow=True, width=W, height=H, **(dict(place="white") if look == "realistic" else {})))
    for f in range(3):
        renderer._aim(cam, poses[f])
        assert np.allclose(cam.target[:2], 0.0)
    ctx.release()


@pytest.mark.skipif(SOFTWARE, reason="baking a sky takes a minute without a GPU")
@pytest.mark.parametrize("place", ["sand", "meadow", "track"])
def test_paint_lies_on_what_grows(clip, place):
    """A flat marker at the ground's height is painted on what one sees of the ground: on the sand's top, on the blades."""
    line = K.BoxMarker(center=(-0.4, -0.6, 0.002), size=(0.5, 0.15, 0.002), color=(1.0, 1.0, 1.0))
    s = Shot(clip, place=place, subframes=4, camera=(-0.6, 0.6, 3.0))
    bare, painted = (np.mean([s.patch(im, (x, -0.6, 0.02), 1) for x in (-0.7, -0.5, -0.3, -0.1)], axis=0) for im in (s.picture(), s.picture(line)))
    s.ctx.release()
    tinge = lambda c: (c.max() - c.min()) / c.max()
    assert painted.min() > bare.min() + 50 and tinge(painted) < 0.6 * tinge(bare), (bare, painted)


def test_older_looks_draw_markers_over_the_picture(clip):
    """`render` with markers is what `render` and `draw_markers` were."""
    ball = K.SphereMarker(center=(0.5, -0.5, 0.2), radius=0.15, color=(0.9, 0.1, 0.1), alpha=0.6)
    for look in ("academic", "studio"):
        s = Shot(clip, look=look)
        together = s.picture(ball)
        s.fbo.use()
        draw = s.scene.draw_markers
        s.scene.draw_markers = lambda markers, view, proj: None
        alone = s.picture(ball)
        s.scene.draw_markers = draw
        assert (alone == s.picture()).all() and (np.abs(together - alone).max(axis=2) > 30).sum() > 100
        s.ctx.release()
