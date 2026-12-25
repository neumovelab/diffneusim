"""The looks by name and on the command line (diffneusim/viz/looks.py), and the realistic one's places, light and still view (realistic.py, places.py,
sky.py). Needs the viz extra and an OpenGL context (no GPU compute)."""
import argparse
import os

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

from diffneusim.viz import ground, looks, places, realistic, render, renderer, sky  # noqa: E402
from diffneusim.viz.camera import CameraPose  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import write_dnrec  # noqa: E402

W, H = 160, 90
BALL, HIGH = 0.15, 0.55


def _clip(path, at=((0.0, 0.0, HIGH),), size=BALL, dt=0.01, turned=(1.0, 0.0, 0.0, 0.0), world=False):
    """Balls over the floor with one muscle in the first: three frames alike, or `at` (frames, balls, 3), turned by a quaternion, or by one each. `world`: with the
    world as the first body, as the records of a simulation have it."""
    at = np.array(at, np.float32)
    at = np.tile(at, (3, 1, 1)) if at.ndim == 2 else at
    n, balls = at.shape[:2]
    poly = np.zeros((n, 1, 7), np.float32)
    poly[:, 0, 0], poly[:, 0, 1:4], poly[:, 0, 4:7] = 2, at[:, 0] - [0.05, 0, 0], at[:, 0] + [0.05, 0, 0]
    act = np.tile(np.array([0.5, 1e-6, 0.10, 0.06], np.float32), (n, 1, 1))
    bodies = [{"name": f"b{i}", "geoms": [{"type": "sphere", "size": [size], "rgba": [0.7, 0.4, 0.3, 1]}]} for i in range(balls)]
    pose = np.concatenate([at, np.broadcast_to(np.array(turned, np.float32), (n, balls, 4))], axis=2)
    if world:
        bodies.insert(0, {"name": "world", "geoms": []})
        pose = np.concatenate([np.tile(np.eye(7, dtype=np.float32)[3], (n, 1, 1)), pose], axis=1)
    write_dnrec(str(path), pose, np.zeros((n, 6), np.float32), poly, act, np.zeros((n, 1, 7), np.float32), bodies, dt)
    return DnRec(str(path))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return _clip(tmp_path_factory.mktemp("rec") / "ball.dnrec")


class Shot:
    """One scene and its camera; `picture` draws a frame. One at a time: OpenGL calls go to the newest context, so release it before the next."""

    def __init__(self, clip, **kw):
        self.opt = renderer.RenderOptions(**{**dict(width=W, height=H, hud=False, look="realistic", subframes=1, camera=(-0.6, 0.3, 3.0)), **kw})
        self.ctx, self.ms, self.fbo, self.scene, self.cam, _, self.proj = renderer._setup_offscreen(clip, self.opt)

    def picture(self, frame=1, markers=()):
        w, h = self.opt.width, self.opt.height
        return renderer._render_frame(self.ctx, self.ms, self.fbo, self.scene, self.cam, self.proj, w, h, frame, self.opt.background, list(markers)).astype(int)

    def light(self, *args, **kw):
        """(h, w, 3) the light on the sensor of the realistic look, before the tone curve, for the arguments of `picture`."""
        self.picture(*args, **kw)
        t = self.scene.realistic.targets["hdr_t"]
        return np.frombuffer(t.read(), "f2").reshape(*t.size[::-1], -1)[::-1, :, :3].astype(float)

    def rays(self):
        """(eye, (h, w, 3) directions) of the pixels' middles, not of unit length."""
        w, h = self.opt.width, self.opt.height
        x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, 1 - (np.arange(h) + 0.5) / h * 2)
        far = np.stack([x, y, np.ones_like(x), np.ones_like(x)], axis=-1) @ np.linalg.inv(self.proj @ self.cam.view()).T
        return self.cam.eye(), far[..., :3] / far[..., 3:] - self.cam.eye()

    def pixel(self, p):
        """(column, row) where the point p is seen."""
        q = self.proj @ self.cam.view() @ np.r_[p, 1.0]
        return (q[0] / q[3] + 1) / 2 * self.opt.width, (1 - q[1] / q[3]) / 2 * self.opt.height


def test_names_and_arguments():
    """academic is the default and "paper", its first name, still means it; an option of the realistic look asks for that look"""
    assert renderer.RenderOptions().look == "academic" == renderer.RenderOptions(look="paper").look
    ap = argparse.ArgumentParser()
    looks.add_arguments(ap)
    read = lambda line: looks.options(ap.parse_args(line.split()))
    assert read("") == read("--look paper") == {"look": "academic"}
    given = read("--look realistic --place sand --place-yaw 0.5 --skin half --no-glasses --subframes 4 --shutter 0 --aperture 0")
    assert given == dict(look="realistic", place="sand", place_yaw=0.5, skin="half", glasses=False, subframes=4, shutter=0.0, aperture=0.0)
    renderer.RenderOptions(**given)
    assert read("--look realistic --place-at 1 2 --wipe 0.4") == dict(look="realistic", place_at=[1.0, 2.0], wipe=0.4)
    assert read("--look realistic --skin human --wipe 1 2.5 --wipe-skin glass") == dict(look="realistic", skin="human", wipe=(1.0, 2.5), wipe_skin="glass")
    with pytest.raises(AssertionError, match="--place: these need --look realistic"):
        read("--place sand")


def test_a_film_averages_and_a_window_does_not(clip):
    """sixteen renders a picture in films and stills, one in the window; the trail and the contact arrows wait for their switch in this look"""
    s = Shot(clip, subframes=None)
    assert s.scene.realistic.subframes == 16 and not s.scene.show_trail and not s.scene.show_contact
    assert renderer.make_scene(s.ctx, clip, s.opt).realistic.subframes == 1
    s.ctx.release()


@pytest.mark.parametrize("place", places.PLACES)
def test_every_place_gives_a_picture(clip, place):
    if places.PLACES[place].air and os.environ.get("GALLIUM_DRIVER") == "llvmpipe":
        pytest.skip("baking a sky takes a minute without a GPU")
    s = Shot(clip, place=place)
    im, r = s.picture(), s.scene.realistic
    for name, t, kind in (("picture", r.targets["hdr_t"], "f2"), ("surroundings", r.dome.glossy, "f2")):
        v = np.frombuffer(t.read(), kind)
        assert np.isfinite(v).all() and (v >= 0).all(), name
    assert np.isfinite(r.dome.sh).all() and np.isfinite(r.key_rgb).all() and r.gain > 0
    ground = im[-H // 4:].mean()
    assert ground > 12, f"the ground of {place} is black: {ground:.1f}"
    s.ctx.release()


def test_another_place_is_a_new_scene_there(clip):
    s = Shot(clip, place="white")
    white = s.picture()
    s.ctx.release()
    s = Shot(clip, place="studio")
    assert (s.picture() != white).any()
    s.scene.set_place("white")
    assert (s.picture() == white).all()
    s.ctx.release()


def test_background_colour(clip, tmp_path):
    """RenderOptions.background is what is seen behind the bodies, as the colour that was asked for; the light stays the place's"""
    s = Shot(clip, place="white", background=(0.2, 0.4, 0.8), camera=(-0.6, 0.0, 3.0))
    assert np.abs(s.picture()[2, 60:100] - np.array([51, 102, 204])).max() <= 4       # the lens darkens the corners
    s.ctx.release()


def test_a_still_view_refines_until_something_changes(clip):
    s = Shot(clip, place="white", subframes=1)
    r = s.scene.realistic
    counts = []
    for change in (None, None, None, "bundle", None, "camera", None):
        if change == "bundle":
            s.scene.muscle_bundle = 6
            s.scene.mark_muscle_dirty()
        if change == "camera":
            s.cam.yaw += 0.1
        s.picture()
        counts.append(r.refine)
    assert counts == [1, 2, 3, 1, 2, 1, 2]
    s.ctx.release()


def _photo(path, sun, wide, sky=0.5, soil=0.2, h=128):
    """A 360-degree picture with a sun of `wide` texels (an odd number) at the direction `sun`, as a Radiance .hdr file."""
    L = np.full((h, 2 * h, 3), sky)
    L[h // 2:] = soil
    row, col = int(np.arccos(sun[2]) / np.pi * h), int((0.5 - np.arctan2(sun[1], sun[0]) / (2 * np.pi)) * 2 * h)        # seen from inside, longitude runs to the left
    r = wide // 2
    L[row - r:row + r + 1, col - r:col + r + 1] = 16000.0 / wide ** 2
    e = np.ceil(np.log2(L.max(axis=2) * 1.0001))
    rgbe = np.concatenate([np.clip(L / 2.0 ** e[..., None] * 256, 0, 255), e[..., None] + 128], axis=2).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {2 * h}\n".encode())
        for line in rgbe:
            f.write(bytes([2, 2, 2 * h >> 8, 2 * h & 255]))
            for channel in line.T:                              # runs of up to 128 literal bytes
                for k in range(0, 2 * h, 128):
                    part = channel[k:k + 128].tobytes()
                    f.write(bytes([len(part)]) + part)


def test_what_is_no_photo_is_refused(tmp_path):
    """A clear error for the file, not one of the reader's: missing, not a picture, cut off, or of other proportions."""
    whole = tmp_path / "whole.hdr"
    _photo(whole, (0.6, 0.0, 0.8), 3)
    assert sky.read_photo(whole).shape == (128, 256, 3)
    data = whole.read_bytes()
    plain = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n"
    for name, content, why in (("noise.hdr", b"no picture " * 99, "ffmpeg"), ("cut.exr", b"", "ffmpeg"), ("cut.hdr", data[:len(data) // 3], "cut off"),
                               ("square.hdr", plain % (100, 100) + bytes(40000), "100 x 100"), ("night.hdr", plain % (64, 128) + bytes(4 * 64 * 128), "no light")):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(sky.UnreadablePhoto, match=why):
            sky.read_photo(tmp_path / name)
    with pytest.raises(sky.UnreadablePhoto, match="no such"):
        sky.read_photo(tmp_path / "missing.hdr")


def test_a_photo_with_holes_is_refused(tmp_path, monkeypatch):
    """An .exr may hold values that are no numbers."""
    def frames(*a, **k):
        yield {"size": (128, 64)}
        L = np.ones((3, 64, 128), "<f4")
        L[:, 20, 30] = np.nan
        yield L.tobytes()
    monkeypatch.setattr(imageio_ffmpeg, "read_frames", frames)
    (tmp_path / "holes.exr").touch()
    with pytest.raises(sky.UnreadablePhoto, match="no numbers"):
        sky.read_photo(tmp_path / "holes.exr")


@pytest.mark.parametrize("h", [16, 32, 50, 500, 1000])
def test_the_sun_is_found_in_a_photo_of_any_size(tmp_path, h):
    """Tiny ones, and widths that are no multiple of the blocks in which the sun is looked for."""
    toward = np.array([0.6, 0.0, 0.8])
    _photo(tmp_path / "field.hdr", toward, 1, h=h)
    L = sky.read_photo(tmp_path / "field.hdr")
    assert L.shape[1] == 2 * L.shape[0] >= 128
    rest, sun, light, _ = sky.split_key(L[:, ::-1])
    assert np.degrees(np.arccos(min(sun @ toward, 1.0))) < 1.5 * 180 / h
    assert light.min() > 0 and (rest.max() < 10 or h < 32), "a texel 11 degrees wide is more than a sun"


@pytest.mark.parametrize("high, wide", [(40, 1), (40, 5), (15, 1)])
def test_the_sun_of_a_photo_casts_the_shadow(tmp_path, high, wide):
    """The sun leaves the photo and shines as the key light: the balls' shadows lie where geometry puts them, and beside them the floor is as bright as without
    the balls. The floor lies behind all the shadow map holds: under a low sun it is compared with depths past the map's end, which drivers treat differently."""
    balls = np.array([[-0.8, 0.0, 0.25], [0.8, 0.0, 0.25]])                 # side by side for the light, which comes from +y
    clip, high = _clip(tmp_path / "balls.dnrec", balls), np.radians(high)
    _photo(tmp_path / "field.hdr", (np.cos(high) * np.cos(1.0), np.cos(high) * np.sin(1.0), np.sin(high)), wide)
    s = Shot(clip, place=str(tmp_path / "field.hdr"), width=320, height=240, camera=(-0.6, 0.9, 2.2), subframes=4, aperture=0.0)
    im = s.picture().mean(axis=2)
    s.scene.set_enabled_geom_groups([5])                          # a group without geoms: the bare floor
    s.scene.set_muscle_mode("off")
    im = im / s.picture().mean(axis=2)
    key = s.scene.realistic.key_dir
    assert abs(np.arcsin(key[2]) - high) < np.radians(180 / 128), "the light's height is the sun's"
    eye, d = s.rays()
    floor = eye + d * ((s.scene.ground_z - eye[2]) / d[..., 2])[..., None]
    off = lambda p, way: np.min([np.linalg.norm(np.cross(c - p, way / np.linalg.norm(way, axis=-1, keepdims=True)), axis=-1) for c in balls], axis=0)      # how far a ray passes the balls' middles
    seen = off(np.broadcast_to(eye, d.shape), d) > BALL * 1.15
    lit = off(floor, np.broadcast_to(key, d.shape))
    dark, beside = im[seen & (lit < 0.5 * BALL)], im[seen & (lit > 1.6 * BALL) & (d[..., 2] < 0)]
    assert len(dark) > 100 and len(beside) > 5000
    assert dark.max() < 0.75 and np.percentile(beside, 1) > 0.93, (dark.max(), np.percentile(beside, [0, 1, 50]))
    s.ctx.release()


@pytest.mark.skipif(os.environ.get("GALLIUM_DRIVER") == "llvmpipe", reason="baking a sky takes a minute without a GPU")
def test_light_outdoors(clip):
    """a closed layer of cloud, some 30 optical depths thick, lets a fifth to a third of the sunlight through and is grey from below; and a white thing on
    the ground looks nearly white by day"""
    s = Shot(clip, place="white")                              # for its OpenGL context
    air = dict(places.PLACES["pitch"].air, clouds=(1.7, 1.0, 1.9, 40.0), ice=(0.0, 0.0), woods=(0.0, 0.0, 0.0), hills=(0.0, 3.0, 4.0, 9.0))
    for height in (60, 36):
        dome = sky.Dome(s.ctx, places._toward(height, 122), air=air, width=1024, passes=1)
        low = dome.read(3)
        under = low[: len(low) // 8, :, :3].mean(axis=(0, 1))  # up to 22 degrees from the zenith
        share = np.pi * under / (dome.sun_rgb * np.sin(np.radians(height)))
        assert 0.18 < share[0] < 0.33 and 0.18 < share[1] < 0.33 and 0.9 < under[2] / under[0] < 1.3, (height, share, under)
    for name in ("track", "pitch", "meadow", "snow"):
        p = places.PLACES[name]
        dome = sky.Dome(s.ctx, p.key_dir, air=p.air, width=1024, passes=1)
        white = (dome.sun_rgb * p.key_dir[2] / np.linalg.norm(p.key_dir) + dome.irradiance((0.0, 0.0, 1.0))) * p.tone
        assert white.max() < 1.2 * white.min(), (name, white)  # 1.21 to 1.31 without the white balance
    s.ctx.release()


@pytest.mark.skipif(os.environ.get("GALLIUM_DRIVER") == "llvmpipe", reason="baking a sky takes a minute without a GPU")
def test_the_ground_keeps_the_way_a_ball_took(tmp_path):
    """a ball rolls through the snow at 8 m/s, then lies a metre aside: one even groove without gaps, none for the jump, the same in a film as in a
    still; when the ball is hidden nothing has trodden"""
    layer, deep, r, n = places.PLACES["snow"].soft, 0.02, 0.05, 30
    at = np.zeros((n, 1, 3))
    at[:, 0, 2] = layer - deep + r
    at[:15, 0, 0], at[15:, 0, 0] = -0.6 + 0.08 * np.arange(15), 0.52
    at[15:, 0, 1] = 1.0
    half = 0.5 * at[:, :, 0] / r
    clip = _clip(tmp_path / "way.dnrec", at, r, turned=np.stack([np.cos(half), 0 * half, np.sin(half), 0 * half], axis=-1))

    def low(x, y):                                            # lowest height so far at these points of the ground
        t = s.scene.realistic.traces
        m = np.frombuffer(t.map.read(), "f4").reshape(t.map.height, t.map.width, 4)[..., 0]
        return m[tuple((np.broadcast_arrays(v, x, y)[0] / t.texel).astype(int) - t.corner[i] for v, i in ((np.asarray(y), 1), (np.asarray(x), 0)))]

    along, aside = np.arange(-0.50, 0.42, 0.01), np.arange(0.10, 0.90, 0.01)
    for frames in range(n), [n - 1]:
        s = Shot(clip, place="snow")
        for f in frames:
            s.picture(f)
        assert np.abs(low(along, 0.0) - (layer - deep)).max() < 1e-3
        assert np.abs(low(0.52, 1.0) - (layer - deep)).max() < 1e-3
        assert np.abs(low(0.52, aside) - layer).max() < 1e-6 and np.abs(low(along, 0.06) - layer).max() < 1e-6
        if len(frames) > 1:
            s.scene.enabled_geom_groups = set()
        else:
            s.scene.geom_mask = np.zeros(1, bool)
        s.picture(n - 1)
        assert np.abs(low(along, 0.0) - layer).max() < 1e-6
        s.ctx.release()


@pytest.mark.skipif(os.environ.get("GALLIUM_DRIVER") == "llvmpipe", reason="baking a sky takes a minute without a GPU")
@pytest.mark.parametrize("place", ["sand", "snow"])
def test_a_print_stays_as_it_was_left(tmp_path, place):
    """a ball rolls through soft ground, far from the origin, past a camera that stands still: as soon as it is out of the picture the groove has its whole
    depth, and nothing of it moves while the ball goes on"""
    layer, r, n = places.PLACES[place].soft, 0.05, 56
    deep, at = 0.6 * layer, np.zeros((n, 1, 3))
    at[:, 0] = np.c_[9.5 + 0.08 * np.arange(n), np.zeros(n), np.full(n, layer - deep + r)]
    s = Shot(_clip(tmp_path / "away.dnrec", at, r, world=True), place=place, width=320, height=180)
    s.cam.target, s.cam.distance, s.cam.yaw, s.cam.pitch = np.array([10.4, 0.0, 0.0]), 1.0, -1.5, 0.7
    seen = []
    for f in 28, 34, 40, 46, n - 1:                           # 1.3 to 3.5 m past the middle of the picture
        picture = s.picture(f)
        g = np.frombuffer(s.scene.realistic.targets["gbuf_t"].read(), "f4").reshape(180, 320, 4)[::-1]
        eye, ways = s.rays()
        seen.append((picture, eye + ways * (g[..., 3] / (ways @ -s.cam.view()[2, :3]))[..., None], g[..., :3]))
    s.ctx.release()
    where = seen[0][1]
    groove = (np.abs(where[..., 1]) < 0.01) & (np.abs(where[..., 0] - 10.4) < 0.2)
    assert groove.sum() > 200 and np.abs(where[groove][:, 2] - (layer - deep)).max() < 2e-3
    for picture, there, normals in seen[1:]:
        assert np.abs(there - where).max() < 2e-4 and np.abs(normals - seen[0][2]).max() < 0.02
        assert np.abs(picture - seen[0][0]).max() <= 2


def test_the_world_is_not_a_body(tmp_path):
    """a record holds it as a body at the origin: the light and the ground go by the others, and a picture is the same with it and without"""
    still = np.eye(7)[3]
    poses = np.array([[still, still + 1, np.full(7, np.nan)], [still, still, still]])
    np.testing.assert_array_equal(realistic.not_world(poses), [[False, True, True], [True, True, True]])
    pictures = []
    for world in False, True:
        s = Shot(_clip(tmp_path / f"{world}.dnrec", ((9.0, 4.0, HIGH), (9.3, 4.2, HIGH)), world=world))
        s.cam.target, s.cam.distance = np.array([9.0, 4.0, HIGH]), 2.0
        pictures.append(s.picture())
        assert np.linalg.norm(s.scene.realistic.actor[:3] - [9.15, 4.1, HIGH]) < 0.1 and s.scene.realistic.key_fit[0, 0] < 3.0
        s.ctx.release()
    apart = np.abs(pictures[0] - pictures[1])
    assert apart.max() <= 6 and apart.mean() < 0.1            # the muscle's cross-sections are turned a little; with the world counted in: 30 and 10


class Trail:
    """A box drawn along x into the ground's memory (ground.Traces), without a scene round it. On sand it is thinner than the way it goes in a step."""
    DEEP, N, SPEED = 0.02, 1400, 0.04                                                    # metres, frames, metres a frame

    def __init__(self, monkeypatch, water, dt=0.01):
        monkeypatch.setattr(ground, "SIZE", 384)
        self.ctx, self.dt, self.half = moderngl.create_standalone_context(), dt, 0.10 if water else 0.01
        self.layer = 0.10 if water else 0.05
        self.t = ground.Traces(self.ctx, self.layer, water=water)
        self.prog = self.ctx.program(vertex_shader="#version 330\nuniform mat4 u_cam;\nin vec3 p;\nvoid main() { gl_Position = u_cam * vec4(p, 1.0); }\n",
                                     fragment_shader="#version 330\nvoid main() {}\n")
        self.buf = self.ctx.buffer(reserve=48)
        self.vao = self.ctx.vertex_array(self.prog, [(self.buf, "3f", "p")])
        self.x = self.SPEED * np.arange(self.N)
        self.drawn, self.was = [], None

    def _draw(self, f, m, swept):
        a, b = sorted((self.x[self.was] if swept else self.x[f], self.x[f]))
        self.buf.write(np.array([[u, v, self.layer - self.DEEP] for u in (a - self.half, b + self.half) for v in (-0.10, 0.10)], np.float32))
        self.prog["u_cam"].write(np.asarray(m, np.float32).T.tobytes())
        self.vao.render(self.ctx.TRIANGLE_STRIP)
        self.drawn.append(f)
        self.was = f

    def go(self, frame):
        """How many times the box was drawn on the way to this frame."""
        n = len(self.drawn)
        self.t.advance(frame, self.dt, 0.0, lambda f: np.stack([self.x[f], 0.0 * self.x[f]], axis=-1), self._draw)
        return len(self.drawn) - n

    def seen(self, x):
        """(x, y, 4) the map at these places and at y = -1 .. 1."""
        t, y = self.t, np.arange(-1.0, 1.0, 0.05)
        m = np.frombuffer(t.map.read(), "f4").reshape(t.map.height, t.map.width, 4)
        i, j = (np.floor(v / t.texel).astype(int) - c for v, c in ((x, t.corner[0]), (y, t.corner[1])))
        return m[j[None, :], i[:, None]]


@pytest.mark.parametrize("water", [False, True])
def test_a_step_back_starts_from_a_kept_map(monkeypatch, water):
    """Far into a clip a step back, or a few, draws a few frames and not the whole way once more, and shows what going there directly shows."""
    way, last = Trail(monkeypatch, water), 1390
    assert way.go(last) <= 1.3 * ground.SPAN / way.SPEED + ground.EVERY              # and none for the way that lies outside the square now
    back = [way.go(f) for f in (last - 1, last - 2, last - 50, last + 1)]
    assert max(back) <= 2 * ground.EVERY + 2, back
    x = np.arange(way.x[last] - 3.5, way.x[last] - 0.2, 0.02)
    maps = {f: (way.go(f), way.seen(x))[1] for f in (last, last - 1)}
    way.x[last + 3:] = np.nan                                                        # a simulation that blew up treads no more
    way.go(last + 5)
    maps[last + 2] = way.seen(x)
    assert np.isfinite(way.t.window).all()
    way.ctx.release()
    for f, m in maps.items():
        direct = Trail(monkeypatch, water)
        direct.go(f)
        want = direct.seen(x)
        direct.ctx.release()
        if water:
            assert np.ptp(want[..., 1]) > 2e-3 and (f > last or np.abs(m[..., 1:3] - want[..., 1:3]).max() < 0.03 * np.ptp(want[..., 1:3]))
        else:
            assert (want[:, 18:22, 0] < 0.0301).all() and (want[:, 0, 0] > 0.0499).all(), "one track without gaps, nothing beside it"
            assert np.abs(m[..., 0] - want[..., 0]).max() < 2e-4


def _passing(path, speed, camera, written="frames", dt=0.02, n=7, **kw):
    """A ball that goes along x at `speed`, 6 m in front of a camera that goes along x at `camera` [m/s], its path a function of the frame or of the time; both
    are at x = 0 in the middle frame, for which the camera is set."""
    x = np.arange(n) - n // 2
    clip = _clip(path, at=np.stack([speed * dt * x, np.full(n, 6.0), np.ones(n)], axis=1)[:, None], size=0.1, dt=dt)
    at = lambda f: CameraPose((camera * dt * (f - n // 2), 3.0, 1.0), 3.0, -np.pi / 2, 0.0, 30.0)
    s = Shot(clip, **{**dict(place="white", width=480, height=135, aperture=0.0, camera_path=(lambda fi, t: at(int(fi))) if written == "frames" else lambda fi, t: at(t / dt)), **kw})
    s.cam.set_pose(at(n // 2))
    s.proj = s.cam.proj(s.opt.width / s.opt.height)
    return s


def test_a_smear_is_the_way_past_the_camera(tmp_path):
    """What passes the camera smears by focal length x speed across the view x exposure / distance, whether the camera's path is written in frames or in time.
    Light adds up meanwhile: a post darkens the picture as much in motion as at rest."""
    v, open_for, f = 5.0, 0.02, 67.5 / np.tan(np.radians(15.0))
    seen = ((-0.5, 3.0), (0.2, 6.0), (0.6, 12.0))                 # three posts, as wide as each other in the picture: their columns over f, and how far away they are
    posts = [renderer.CylinderMarker(a=(k * z, z, -5.0), b=(k * z, z, 9.0), radius=0.012 * z, color=(0.0, 0.0, 0.0), material="matte") for k, z in seen]
    dark = {}
    for shutter, written in ((0.0, "frames"), (open_for, "frames"), (open_for, "time")):
        s = _passing(tmp_path / "c.dnrec", v, v, written, shutter=shutter, subframes=32)
        light = [s.light(3, things)[5:35, :, 1].mean(axis=0) for things in (posts, [])]
        s.ctx.release()
        d = np.maximum(1.0 - light[0] / light[1] - 0.004, 0.0)
        dark[shutter, written] = [d[int(240 + k * f) - 30:int(240 + k * f) + 31] for k, _ in seen]
    x = np.arange(61)
    spread = lambda d: 12.0 * ((d * x ** 2).sum() / d.sum() - ((d * x).sum() / d.sum()) ** 2)       # the square of an even stripe's width
    for written in ("frames", "time"):
        for (_, z), still, moved in zip(seen, dark[0.0, "frames"], dark[open_for, written]):
            smear, law = np.sqrt(max(spread(moved) - spread(still), 0.0)), f * v * open_for / z
            assert abs(smear - law) < 0.05 * law + 0.1, f"{z} m away, path in {written}: {smear:.2f} px instead of {law:.2f}"
            assert abs(moved.sum() / still.sum() - 1.0) < 0.02


def test_what_the_camera_follows_stays_sharp(tmp_path):
    """a ball in motion, before a camera that goes along with it, and before one that stands"""
    off = {}
    for camera in (5.0, 0.0):
        pics = []
        for shutter in (0.0, 0.02):
            s = _passing(tmp_path / "c.dnrec", 5.0, camera, shutter=shutter, subframes=32)
            pics.append(s.picture(3)[48:88, 215:265])
            s.ctx.release()
        off[camera] = np.abs(pics[1] - pics[0]).max()
    assert off[5.0] <= 8 and off[0.0] > 60, off


def test_nothing_smears_where_a_body_is_put_elsewhere(tmp_path):
    """The two balls of one figure stand still, then stand 4 m farther on (a reset), only one of them in a second record; a camera follows them. The shutter shows
    each picture's own side."""
    for moved in ([4.0, 0.0, 0.0], [[4.0, 0.0, 0.0], [0.4, 0.0, 0.0]]):
        at = np.tile(np.array([[0.0, 0.0, HIGH], [0.0, 0.5, HIGH]]), (6, 1, 1))
        at[3:] += moved
        for f in (2, 3):
            pics = []
            for shutter in (0.0, 0.02):
                s = Shot(_clip(tmp_path / "c.dnrec", at, dt=0.02), place="grid", subframes=8, shutter=shutter, follow=True, camera=(-0.6, 0.3, 3.0))
                renderer._aim(s.cam, s.scene.poses[f][s.scene.clip.figure])
                pics.append(s.picture(f))
                s.ctx.release()
            assert np.ptp(pics[0]) > 50 and np.abs(pics[1] - pics[0]).max() <= 2, (moved, f)


def test_far_ways_take_more_renders(tmp_path):
    """as many as leave no gap in the smear, for the bodies and for what stands behind them; a number that is asked for stays as it is"""
    def renders(speed, camera, **kw):
        s = _passing(tmp_path / "c.dnrec", speed, camera, **{**dict(width=360, height=240, shutter=0.02, subframes=None), **kw})
        s.picture(3)
        k = s.scene.realistic.renders
        s.ctx.release()
        return k
    f, v = 120.0 / np.tan(np.radians(15.0)), 25.0
    want = f * v * 0.02 / 5.9 / realistic.GAP                     # the ball's near side, 5.9 m away
    assert 20 < want < 50 and renders(3.0, 0.0) == renders(3.0, 3.0) == 16
    for camera in (0.0, v):
        assert abs(renders(v, camera) - want) <= 1, "a camera that stands, and one that goes along with the ball past the place where it was"
    assert renders(200.0, 200.0) == 64 and renders(v, 0.0, subframes=5) == 5
    other = _clip(tmp_path / "other.dnrec", at=np.stack([0.02 * v * (np.arange(7) - 3), np.zeros(7), np.ones(7)], axis=1)[:, None], size=0.1, dt=0.02)
    assert abs(renders(0.0, 0.0, extra_clips=[renderer.ExtraClip(other, offset=(0.0, 6.0, 0.0))]) - want) <= 1


def test_a_record_without_time(monkeypatch, tmp_path):
    """dt = 0, as a sequence of poses has: the ground remembers every frame, and the shutter has nothing to blend."""
    way = Trail(monkeypatch, False, dt=0.0)
    assert way.go(60) == 61
    assert np.abs(way.seen(np.arange(0.0, 2.4, 0.02))[:, 20, 0] - 0.03).max() < 1e-4
    way.ctx.release()
    s = Shot(_clip(tmp_path / "still.dnrec", dt=0.0), subframes=2)
    assert np.ptp(s.picture()) > 50
    s.ctx.release()


@pytest.mark.parametrize("look", render.RENDER_LOOKS)
def test_a_simulation_that_blew_up(tmp_path, look):
    """A body without a pose is not drawn, at a record's end none is, and the frames before are as in the record that ends there."""
    good = np.array([[[0.1 * i, 0.0, HIGH], [0.0, 0.5, HIGH]] for i in range(3)])
    lost = np.concatenate([good, good[2:], np.full((1, 2, 3), np.nan)])
    lost[3, 1] = np.nan                                           # one of the two
    s = Shot(_clip(tmp_path / "good.dnrec", good), look=look)
    want = s.picture(1)
    s.scene.geom_mask = np.array([True, False])
    one = s.picture(2)
    s.ctx.release()
    s = Shot(_clip(tmp_path / "lost.dnrec", lost), look=look)
    if look == "realistic":
        assert np.isfinite(s.scene.realistic.spot).all()
    seen, left, gone, again = (s.picture(f) for f in (1, 3, 4, 1))
    s.scene.set_enabled_geom_groups([5])                          # a group without geoms
    s.scene.set_muscle_mode("off")
    s.scene.show_shadow = False
    empty = s.picture(4)
    s.ctx.release()
    assert np.abs(seen - want).max() <= 2 and np.abs(again - want).max() <= 2
    assert (np.abs(left - one).max(axis=2) > 12).mean() < 0.003, "its shadow, too, is that of the other ball alone"
    assert np.abs(gone - empty).max() <= 2 and (np.abs(seen - empty).max(axis=2) > 12).mean() > 0.01


def test_a_shadow_is_softer_the_farther_it_falls(tmp_path):
    """A lamp that looks larger than the ball from where its shadow falls is covered in part only: high above the floor the shadow is wide and faint."""
    deep, wide = [], []
    for high in (0.25, 0.7, 1.3):
        s = Shot(_clip(tmp_path / f"{high}.dnrec", at=((0.0, 0.0, high),)), place="court", place_yaw=0.0, width=640, height=360, subframes=32, aperture=0.0, camera=(0.0, 0.6, 4.5))
        s.picture()
        key = s.scene.realistic.key_dir
        s.cam.yaw = np.arctan2(key[1], key[0]) + np.pi / 2       # seen across the light
        im = s.picture()
        s.scene.geom_mask = np.array([False])
        s.scene.set_muscle_mode("off")
        bare = s.picture()
        s.ctx.release()
        way, across = (high - s.scene.ground_z) / key[2], np.array([-key[1], key[0], 0.0]) / np.hypot(*key[:2])
        middle = np.array([0.0, 0.0, high]) - way * key
        u = np.linspace(-0.6, 0.6, 121)
        x, y = np.array([s.pixel(middle + a * across) for a in u]).round().astype(int).T
        dark = 1.0 - ((im[y, x] + 1.0) / (bare[y, x] + 1.0)).mean(axis=1) ** 2.2
        deep.append(dark[55:66].mean())
        wide.append(dark.sum() * 0.01 / deep[-1])
        assert np.abs(np.diff(dark)).max() < 0.12, "no edge but its own"
    assert deep[0] > 0.45 and deep[1] < 0.8 * deep[0] and deep[2] < 0.5 * deep[1], deep
    assert wide[0] < wide[1] < wide[2] and wide[2] > 1.3 * wide[0], wide


@pytest.mark.parametrize("w, h", [(8, 5), (16, 9), (3, 40)])
def test_a_tiny_picture(clip, w, h):
    """An icon of a few pixels: the glow and the blurred light halve the picture as often as it can be halved."""
    s = Shot(clip, width=w, height=h)
    im = s.picture()
    s.ctx.release()
    assert im.shape == (h, w, 3) and np.ptp(im.mean(axis=2)) > 10


def test_the_walls_of_the_court_stay_where_they_are(clip):
    """The hall is painted into the surroundings once and looked up where a ray meets its walls: two cameras see the same colour at the same place."""
    s = Shot(clip, place="court", width=640, height=360, place_yaw=-0.6, aperture=0.0)
    s.scene.realistic.actor = np.array([0.0, 0.0, HIGH, 1.0])
    s.scene.realistic.yaw = -0.6
    room = s.scene.realistic._room()
    axis, across = room[6:8], np.array([-room[7], room[6]])
    wall = room[4:6] + room[0] * axis
    points = [np.array([*(wall + u * across), z]) for u in (-8.0, -6.0, -4.0, 4.0, 5.0, 9.5) for z in (0.9, 2.75, 4.5)]       # pads, a painted band, the wall
    seen = []
    for side, back in ((-1.5, 3.0), (1.5, 5.0)):
        s.cam.target = np.array([*(wall - 6.0 * axis + side * across), 2.0])
        s.cam.yaw, s.cam.pitch, s.cam.distance = np.arctan2(*-axis[::-1]) + 0.1 * side, 0.02, back + 4.0
        seen.append((s.picture(), [s.pixel(p) for p in points]))
    checked = 0
    for p, *at in zip(points, *(at for _, at in seen)):
        if not all(4 < x < 636 and 4 < y < 356 for x, y in at):
            continue
        ca, cb = (im[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].mean(axis=(0, 1)) for (im, _), (x, y) in zip(seen, at))
        assert np.abs(ca - cb).max() < 14, (p, ca, cb)
        checked += 1
    assert checked >= 9
    s.ctx.release()
