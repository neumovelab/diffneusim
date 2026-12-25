"""The dressed person of the realistic look in pictures (diffneusim/viz/person.py): which bodies it fits, and what of the bones and muscles each of its
modes shows. Its geometry is tested in test_viz_skin.py. Needs the viz extra and an OpenGL context (no GPU compute)."""
import argparse
import copy

import numpy as np
import pytest

pytest.importorskip("moderngl")
Image = pytest.importorskip("PIL.Image")

from diffneusim import model, objects  # noqa: E402
from diffneusim.viz import looks, person, render, renderer, viewer, write_record  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import load_dnmodel  # noqa: E402

W, H = 150, 300


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    out = tmp_path_factory.mktemp("rec") / "body.dnrec"
    viewer._dnmodel_to_dnrec(model.bodies()["M416C-SRC"], str(out))
    return DnRec(str(out))


class Shot:
    def __init__(self, clip, **kw):
        self.opt = renderer.RenderOptions(**{**dict(width=W, height=H, hud=False, look="realistic", place="white", subframes=1, aperture=0.0, camera=(0.0, 0.0, 3.0, 0.05), dist_scale=0.75), **kw})
        self.ctx, self.ms, self.fbo, self.scene, self.cam, _, self.proj = renderer._setup_offscreen(clip, self.opt)

    def picture(self, yaw=None):
        """The first picture of a view, not a finer one of the view before."""
        self.scene.realistic._still = None
        if yaw is not None:
            self.cam.yaw = yaw
        return renderer._render_frame(self.ctx, self.ms, self.fbo, self.scene, self.cam, self.proj, W, H, 0, self.opt.background).astype(int)

    def distance(self):
        """(H, W) how far [m] the last picture's pixels are from the camera."""
        return np.frombuffer(self.scene.realistic.targets["gbuf_t"].read(), "f4").reshape(H, W, 4)[::-1, :, 3]

    def bare(self, yaw=None):
        """The same picture without bones and muscles."""
        groups, mode = self.scene.enabled_geom_groups, self.scene.muscle_mode
        self.scene.set_enabled_geom_groups([5])                       # a group without geoms
        self.scene.set_muscle_mode("off")
        im = self.picture(yaw)
        self.scene.set_enabled_geom_groups(groups)
        self.scene.set_muscle_mode(mode)
        return im


def test_mirrored_bones_are_lit_from_outside(clip):
    """The models draw the left arm's bones as mirror images of the right ones, whose triangles run the other way round: their normals, too, face the camera."""
    s = Shot(clip, skin="off")
    s.scene.set_muscle_mode("off")
    s.picture()
    g = np.frombuffer(s.scene.realistic.targets["gbuf_t"].read(), "f4").reshape(H, W, 4)
    x, y = np.meshgrid((np.arange(W) + 0.5) / W * 2 - 1, (np.arange(H) + 0.5) / H * 2 - 1)
    far = np.stack([x, y, np.ones_like(x), np.ones_like(x)], axis=-1) @ np.linalg.inv(s.proj @ s.cam.view()).T
    ray = far[..., :3] / far[..., 3:] - s.cam.eye()
    p = s.cam.eye() + ray * (g[..., 3] / (-(ray @ s.cam.view()[2, :3])))[..., None]
    body = (g[..., 3] < 1e3) & (p[..., 2] > s.scene.ground_z + 0.05)
    toward = -np.einsum("hwk,hwk->hw", g[..., :3], ray) / np.linalg.norm(ray, axis=-1)
    assert body.sum() > 1500 and (toward[body] > 0).mean() > 0.99, (body.sum(), (toward[body] > 0).mean())
    s.ctx.release()


def test_which_bodies_it_fits():
    bodies = model.bodies()
    assert {n for n in bodies if person.fits(load_dnmodel(bodies[n]))} == set(bodies) - {"UNITREE-G1"} and not person.fits(None)
    whole = load_dnmodel(bodies["M416C-SRC"])
    for part in "talus_l", "toes_r":
        assert not person.fits(dict(whole, bodies=[b for b in whole["bodies"] if b["name"] != part])), part


@pytest.mark.parametrize("part", ["lunate", "humerus", "head"])
def test_a_body_that_lacks_a_joint(clip, part):
    """Where a limb's joints are missing it has no skin, whole; the rest is dressed as before."""
    s = Shot(clip, skin="human")
    s.picture()
    off = s.distance()
    s.ctx.release()
    less = copy.copy(clip)
    less.header = copy.deepcopy(clip.header)
    for b in less.header["model"]["bodies"]:
        if b["name"].startswith(part):
            b["name"] = "something_else"
    s = Shot(less, skin="human")
    s.picture()
    figure, changed = off < 3.5, np.abs(s.distance() - off) > 0.005
    s.ctx.release()
    top, sole = np.nonzero(figure.any(axis=1))[0][[0, -1]]
    legs = int(top + 0.6 * (sole - top))
    assert (changed & figure)[:legs].sum() > 1000 and (changed & figure)[legs:].sum() < 0.01 * figure[legs:].sum()


def test_a_robot_gets_no_skin(tmp_path):
    out = tmp_path / "g1.dnrec"
    viewer._dnmodel_to_dnrec(model.bodies()["UNITREE-G1"], str(out))
    with pytest.raises(AssertionError, match="fits records of the full-body models"):
        Shot(DnRec(str(out)), skin="human")
    with pytest.raises(AssertionError, match="realistic"):
        Shot(DnRec(str(out)), skin="human", look="academic")


def test_a_ball_beside_the_person(clip, tmp_path):
    """A free object of the model stays in sight in every mode, and the person is where they were."""
    path = objects.write_model(tmp_path / "ball.dnmodel", "M416C-SRC", objects=[dict(name="ball", geom="sphere", size=[0.12], mass=0.4, inertia="shell", rgba=[0.9, 0.1, 0.1, 1.0])])
    _, nv, nm, *_ = model.model_dims(model.read_model(path))
    q, at = clip.channel("qpos")[:, :, 0], (0.35, 0.30, 0.12)
    write_record(path, dict(q=np.hstack([q, [[*at, 1, 0, 0, 0]]]), qd=np.zeros((1, nv + 6)), lce=np.full((1, nm), 0.1), activation=np.zeros((1, nm)), dt=0.01), tmp_path / "ball.dnrec")
    chest = []
    for c in (clip, DnRec(str(tmp_path / "ball.dnrec"))):
        s = Shot(c, skin="human")
        s.cam.target[:], s.cam.distance = (0.0, 0.0, 0.9), 3.0
        for mode in ("human", "half", "glass"):
            s.scene.set_skin(mode)
            im = s.picture()
            u, v, _, w = s.proj @ s.cam.view() @ np.r_[at, 1.0]
            ball = im[int((1 - v / w) / 2 * H) - 1:, int((u / w + 1) / 2 * W) - 1:][:3, :3].mean(axis=(0, 1))
            assert (ball[0] > 1.6 * ball[1:].max()) == (c is not clip), (mode, ball)
            if mode == "human":
                chest.append(s.distance()[: H // 2])
        s.ctx.release()
    assert np.allclose(*chest, atol=1e-3)


def test_what_each_mode_shows(clip):
    """human: the person alone. half: bones and muscles on the side that faced the first camera, none in front of the dressed side. glass: all of them, through the skin."""
    right, left = -np.pi / 2, np.pi / 2                                # the camera beside the body, on its right and on its left
    s = Shot(clip, skin="human", camera=(right, 0.0, 3.0, 0.05))
    human = s.picture()
    assert (human == s.bare()).all()
    person = s.distance()
    s.scene.set_skin("off")
    naked, bones = s.picture(), s.distance()
    s.bare()
    empty = s.distance() - 0.01
    body = bones < empty
    assert body.mean() > 0.05
    assert (person < empty)[body].mean() > 0.90, "the person stands where the bones and muscles are"       # muscles of the upper back and the shins reach out of so slim a figure
    s.scene.set_skin("half")
    seen = [(np.abs(s.picture(yaw) - s.bare(yaw)) > 12).any(axis=2).mean() for yaw in (right, left)]
    assert seen[0] > 0.10 and seen[1] < 0.01, seen
    s.scene.set_skin("glass")
    glass = s.picture(right)
    assert (np.abs(glass - s.bare(right)) > 12).any(axis=2).mean() > 0.6 * body.mean()
    assert (np.abs(glass - naked) > 4).any(axis=2)[body].mean() > 0.3, "the shell is seen"
    s.ctx.release()


def test_how_the_shirt_is_sewn(clip):
    """A seam runs over the shoulder, two rows of stitches along the hem: darker lines at their places."""
    s = Shot(clip, skin="human", subframes=8)
    s.picture()
    p, k, rng = s.scene.realistic._worn()[0][0], person.S.PIECES.index("shirt"), np.random.default_rng(3)
    v = np.frombuffer(p.vbo.read(), person.S.VERTEX)
    x = np.einsum("vk,vkij,vj->vi", v["weight"] / 255.0, p._place(s.scene.poses[0], None)[v["bone"]], np.c_[v["x"], np.ones(len(v))])
    tri = np.frombuffer(p.ibo.read(), "i4")[p.first[k]:p.first[k + 1]].reshape(-1, 3)
    tri, share = np.repeat(tri, 40, axis=0), rng.dirichlet(np.ones(3), 40 * len(tri))
    rest, at, edge = (np.einsum("nk,nk...->n...", share, y[tri].astype(float)) for y in (v["x"], x, 1000 * person.S.HEM * v["zone"][:, 0] / 255.0))

    def profile(part, off, yaw, pitch):
        """The brightness of the cloth at every whole millimetre of `off`."""
        s.cam.target[:], s.cam.yaw, s.cam.pitch, s.cam.distance = at[part].mean(axis=0), yaw, pitch, 0.2
        im = s.picture().mean(axis=2)
        q = np.c_[at[part], np.ones(part.sum())] @ (s.proj @ s.cam.view()).T
        u, w = ((q[:, 0] / q[:, 3] + 1) / 2 * W).astype(int), ((1 - q[:, 1] / q[:, 3]) / 2 * H).astype(int)
        seen = (u >= 0) & (u < W) & (w >= 0) & (w < H)
        seen[seen] = np.abs(s.distance()[w[seen], u[seen]] - q[seen, 3]) < 0.002
        n = np.rint(off[part][seen]).astype(int)
        many = np.bincount(n)
        assert many[n.min():].min() > 100
        return np.bincount(n, im[w[seen], u[seen]]) / np.maximum(many, 1)

    shoulder = 1000 * (rest[:, 0] - 0.004 - 0.1 * (rest[:, 1] - 0.1))
    f = profile((rest[:, 2] > 0.5) & (np.abs(rest[:, 1] - 0.14) < 0.015) & (np.abs(shoulder) < 12), shoulder + 12, 0.0, 1.3)
    even = np.r_[f[2:9], f[16:23]]
    assert f.argmin() == 12 and f[12] < 0.8 * even.mean() and np.ptp(even) < 0.05 * even.mean(), f.round(0)
    f = profile((rest[:, 2] < 0.3) & (rest[:, 0] > 0.05) & (np.abs(rest[:, 1]) < 0.02) & (edge > 8) & (edge < 32), edge, 0.0, 0.0)
    assert all(f[k] < 0.93 * 0.5 * (f[k - 3] + f[k + 3]) for k in (15, 21)), f[8:].round(0)
    s.ctx.release()


def test_a_wipe_joins_two_pictures(clip):
    """left of the line the bones and muscles, right of it the person, each as in a picture of its own"""
    s = Shot(clip, skin="off")
    bones, far = s.picture(), s.distance()
    s.scene.set_skin("human")
    person_, near = s.picture(), s.distance()
    s.scene.set_wipe(0.0)
    assert (s.picture() == person_).all()
    s.scene.set_wipe(1.0)
    assert (s.picture() == bones).all()
    s.scene.set_wipe(0.5)
    im, d, m = s.picture(), s.distance(), W // 2
    left, right = np.abs(im - bones).max(axis=2)[:, :m - 1], np.abs(im - person_).max(axis=2)[:, m + 1:]
    assert left[:, :m - 36].max() <= 4 and right[:, 36:].max() <= 4 and (left > 8).mean() < 0.01 and (right > 8).mean() < 0.01        # near the line a little light glows across, and corners look across
    assert np.abs(bones - person_)[:, :m].max() > 60 and np.abs(bones - person_)[:, m:].max() > 60 and (im[:, m] == 255).all()
    np.testing.assert_array_equal(d[:, :m], far[:, :m])               # and what is drawn over the picture finds the right depth on either side
    np.testing.assert_array_equal(d[:, m:], near[:, m:])
    with pytest.raises(AssertionError, match="no wipe with it"):
        s.scene.set_skin("half")
    for wrong in ("human", "half"):
        with pytest.raises(AssertionError, match="a wipe joins two of"):
            s.scene.set_wipe(0.5, wrong)
    s.ctx.release()


@pytest.fixture(scope="module")
def slide(clip, tmp_path_factory):
    """The body slides sideways at 2 m/s."""
    _, nv, nm, *_ = model.model_dims(model.read_model(model.bodies()["M416C-SRC"]))
    q = np.tile(clip.channel("qpos")[:, :, 0].astype(float), (7, 1))
    q[:, 1] += 0.02 * np.arange(7)
    out = tmp_path_factory.mktemp("rec") / "slide.dnrec"
    write_record("M416C-SRC", dict(q=q, qd=np.zeros((7, nv)), lce=np.full((7, nm), 0.1), activation=np.full((7, nm), 0.4), dt=0.01), out)
    return DnRec(str(out))


@pytest.mark.parametrize("skin", ["off", "glass"])
def test_a_wipe_in_motion(slide, skin):
    """each side is blurred by its own bodies' motion"""
    def film(**look):
        s = Shot(slide, subframes=4, shutter=0.02, **look)
        out = [renderer._render_frame(s.ctx, s.ms, s.fbo, s.scene, s.cam, s.proj, W, H, f, s.opt.background).astype(int) for f in (2, 3, 4)]
        s.ctx.release()
        return out
    m = W // 2
    for person_, inside, both in zip(film(skin="human"), film(skin=skin), film(skin="human", wipe=0.5, wipe_skin=skin)):
        left, right = np.abs(both - inside).max(axis=2)[:, :m - 1], np.abs(both - person_).max(axis=2)[:, m + 1:]
        assert left[:, :m - 36].max() <= 6 and right[:, 36:].max() <= 6 and (left > 8).mean() < 0.01 and (right > 8).mean() < 0.01
        assert np.abs(person_ - inside)[:, :m].max() > 60


def test_the_footprints_beside_a_wipe(slide):
    """the shoes make them, on both sides of the line"""
    maps = []
    for look in ({}, dict(wipe=0.5)):
        s = Shot(slide, place="snow", skin="human", **look)
        for f in (2, 5):
            renderer._render_frame(s.ctx, s.ms, s.fbo, s.scene, s.cam, s.proj, W, H, f, s.opt.background)
        maps.append(np.frombuffer(s.scene.realistic.traces.map.read(), "f4").copy())
        s.ctx.release()
    np.testing.assert_array_equal(*maps)
    assert np.ptp(maps[0]) > 0.01


def test_where_the_line_is():
    at = lambda wipe: [render._wipe_of(wipe, 0.01)(f) for f in (0, 100, 150, 200, 300)]
    assert at(0.3) == [0.3] * 5 and at((1.0, 2.0)) == [0.0, 0.0, 0.5, 1.0, 1.0] and at(lambda f: f / 300) == [f / 300 for f in (0, 100, 150, 200, 300)]
    for wrong in (1.5, -0.1, (2.0, 1.0)):
        with pytest.raises(AssertionError, match="a wipe"):
            render._wipe_of(wrong, 0.01)


def test_glasses_change_the_face_alone(clip):
    s = Shot(clip, skin="human", camera=(0.0, 0.0, 3.0, 0.05))
    worn = s.picture()
    s.scene.glasses = False
    rows, cols = np.nonzero((np.abs(worn - s.picture()) > 5).any(axis=2))          # the glow and the light on the shoulders change by a few levels
    assert len(rows) > 100 and np.ptp(rows) < 0.10 * H and np.ptp(cols) < 0.20 * W, (np.ptp(rows), np.ptp(cols))
    s.ctx.release()


def test_the_balls_for_the_shadows_hold_the_person(clip):
    """The light's view is fitted round what `Person.pose` returns: a vertex outside would lose its shadow."""
    s = Shot(clip, skin="human")
    s.picture()
    p = s.scene.realistic._worn()[0][0]
    pose = s.scene.poses[0]
    centre, radius = p.pose(pose, None)
    v = np.frombuffer(p.vbo.read(), person.S.VERTEX)
    G = p._place(pose, None)
    x = np.einsum("vk,vkij,vj->vi", v["weight"] / 255.0, G[v["bone"]], np.c_[v["x"], np.ones(len(v))])
    gap = np.min(np.linalg.norm(x[:, None] - centre[None], axis=2) - radius[None], axis=1)
    assert gap.max() < 0.0, gap.max()
    s.ctx.release()


def test_a_skin_picture_of_ones_own(clip, tmp_path):
    """The picture colours the skin and nothing else; it is set before the skin, and only a dressed person wears it."""
    path = tmp_path / "blue.png"
    Image.new("RGB", (64, 64), (60, 90, 200)).save(path)
    own, blue = Shot(clip, skin="human").picture(), Shot(clip, skin="human", skin_picture=str(path))
    im = blue.picture()
    changed = np.abs(im - own).max(axis=2) > 25
    assert 0.01 < changed.mean() < 0.15, changed.mean()               # face, arms and legs
    assert (im[changed][:, 2] > im[changed][:, 0]).mean() > 0.9 and (own[changed][:, 0] > own[changed][:, 2]).mean() > 0.9
    with pytest.raises(AssertionError, match="before the skin"):
        blue.scene.set_skin_picture(path)
    ap = argparse.ArgumentParser()
    looks.add_arguments(ap)
    assert looks.options(ap.parse_args(["--look", "realistic", "--skin", "half", "--skin-picture", "a.png"]))["skin_picture"] == "a.png"
    with pytest.raises(AssertionError, match="dressed person"):
        looks.options(ap.parse_args(["--look", "realistic", "--skin", "glass", "--skin-picture", "a.png"]))
