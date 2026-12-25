"""Courts, pitches and tracks of the realistic look (places.Field, goals.py): their painted lines, what stands at their ends and where place_at puts them; glass;
the lawn and the end of open country. Needs the viz extra and an OpenGL context (no GPU compute)."""
import dataclasses
import itertools
import os
import types

import numpy as np
import pytest

pytest.importorskip("moderngl")

from diffneusim.viz import ground as G, markers as K, places, renderer  # noqa: E402
from diffneusim.viz.camera import OrbitCamera  # noqa: E402
import test_viz_looks as L  # noqa: E402
import test_viz_props as P  # noqa: E402

SOFTWARE = os.environ.get("GALLIUM_DRIVER") == "llvmpipe"


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return L._clip(tmp_path_factory.mktemp("rec") / "ball.dnrec")


def light(im):
    """Display values as light, green counting for most of what one sees."""
    return ((im / 255.0) ** 2.2) @ np.array([0.21, 0.72, 0.07])


def look(shot, target, eye):
    """Point the camera from `eye` to `target`."""
    d = np.asarray(eye, float) - target
    shot.cam.target, shot.cam.distance = np.asarray(target, np.float32), float(np.linalg.norm(d))
    shot.cam.yaw, shot.cam.pitch = float(np.arctan2(d[1], d[0])), float(np.arcsin(d[2] / np.linalg.norm(d)))


def floor(shot):
    """(h, w, 2) the places on the ground that the pixels show; NaN above the horizon."""
    eye, ray = shot.rays()
    t = -eye[2] / np.where(ray[..., 2] < -1e-6, ray[..., 2], np.nan)
    return eye[:2] + t[..., None] * ray[..., :2]


from_ = lambda x, y=0.0: lambda p: np.hypot(p[..., 0] - x, p[..., 1] - y)
along = lambda axis, at: lambda p: p[..., axis] - at
arc = lambda x, r, a, y=0.0: ((x + r * np.cos(np.radians(a)), y + r * np.sin(np.radians(a))), lambda p: from_(x, y)(p) - r)

# The middle of a line in the field's coordinates and how far a point is from it, across; the line's width [m]; how far along to look
LINES = {
    # FIBA: 5 cm wide. The court is measured to the inner edges of its lines, all else to the outer ones
    "court": [((3.0, 7.525), along(1, 7.525), 0.05), ((-14.025, -4.0), along(0, -14.025), 0.05), ((0.0, -4.0), along(0, 0.0), 0.05), (*arc(0, 1.775, 40), 0.05),
              ((13.3, 2.425), along(1, 2.425), 0.05), ((8.225, -1.0), along(0, 8.225), 0.05), (*arc(8.2, 1.775, 150), 0.05), (*arc(12.425, 6.725, 150), 0.05),
              ((13.0, 6.575), along(1, 6.575), 0.05), (*arc(12.425, 1.275, 140), 0.05), ((5.7, 7.625), along(0, 5.7), 0.05, 0.06), ((11.15, 2.5), along(0, 11.15), 0.40, 0.03),
              ((10.075, 2.5), along(0, 10.075), 0.05, 0.03), ((12.6, 1.275), along(1, 1.275), 0.05, 0.12)],
    # The Laws of the Game: 12 cm wide, each a part of the area it bounds
    "pitch": [((52.44, 15.0), along(0, 52.44), 0.12), ((20.0, 33.94), along(1, 33.94), 0.12), ((0.0, 20.0), along(0, 0.0), 0.12), (*arc(0, 9.09, 40), 0.12),
              ((-36.06, 14.0), along(0, -36.06), 0.12), ((45.0, 20.10), along(1, 20.10), 0.12), ((47.06, 5.0), along(0, 47.06), 0.12), ((50.0, -9.10), along(1, -9.10), 0.12),
              (*arc(41.5, 9.09, 160), 0.12), (*arc(52.5, 0.94, 225, 34.0), 0.12)],
    # lanes 1.22 m wide
    "track": [((3.0, 0.61), along(1, 0.61), 0.05), ((3.0, -0.61), along(1, -0.61), 0.05)],
}


@pytest.mark.parametrize("place", LINES)
def test_painted_lines(clip, place):
    """Each line is where the rules put it, as wide as they say: seen from straight above, with the field moved so that the line passes there."""
    s = L.Shot(clip, place=place, subframes=4, aperture=0.0, shutter=0.0, width=240, height=180)
    look(s, (2.0, 1.0, 0.0), (2.0, 0.999, 1.5))
    for q, across, wide, *reach in LINES[place]:
        s.scene.realistic.lay(None, (2.0 - q[0], 1.0 - q[1], 0.0))
        im, p = light(s.picture()), floor(s) - [2.0, 1.0] + q
        d, step = across(p), 0.01
        near = np.abs(p - q).max(axis=-1) < 0.5
        if reach:                                                     # short ones: only so far along
            near &= np.sqrt(np.maximum(((p - q) ** 2).sum(axis=-1) - d ** 2, 0.0)) < reach[0]
        bins = np.arange(-0.5 * wide - 0.15, 0.5 * wide + 0.15, step)
        seen = np.array([np.median(im[near & (d >= b) & (d < b + step)]) for b in bins])      # the median: a lamp's mirror image covers a part of the line only
        bins, k = bins + 0.5 * step, len(bins) // 2
        edges = []
        for side, ground in ((-1, np.median(seen[:8])), (1, np.median(seen[-8:]))):           # where the paint fades by half; the ground may differ on the two sides
            half, i = 0.5 * (ground + np.median(seen[np.abs(bins) < 0.25 * wide])), k
            while seen[i] > half:
                i += side
            edges.append(bins[i] - side * step * (half - seen[i]) / (seen[i - side] - seen[i]))
        middle, width = 0.5 * (edges[0] + edges[1]), edges[1] - edges[0]
        assert abs(middle) < 0.004 and abs(width - wide) < 0.006, (place, q, middle, width)
    s.ctx.release()


def on_field(at, p):
    """Points of the field's coordinates in the world, for place_at = (x, y, azimuth)."""
    p, (x, y, a) = np.asarray(p, float), at
    return np.stack([x + np.cos(a) * p[..., 0] - np.sin(a) * p[..., 1], y + np.sin(a) * p[..., 0] + np.cos(a) * p[..., 1], p[..., 2]], axis=-1)


def bare(monkeypatch, place):
    """The place without what stands at the ends of its field."""
    p = places.PLACES[place]
    monkeypatch.setitem(places.PLACES, place, dataclasses.replace(p, field=dataclasses.replace(p.field, things=None)))


circle = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
AT = {"court": ((1.0, -2.0, 0.4), [(12.422 + 0.236 * np.cos(a), 0.236 * np.sin(a), 3.041) for a in circle], [(12.422 + 0.45 * np.cos(a), 0.60 * np.sin(a), 3.041) for a in circle if abs(np.sin(a)) > 0.6], (8.0, 0.0, 3.5)),
      "pitch": ((-30.0, 5.0, 2.0), [(52.44, y, 2.5) for y in np.linspace(-3.6, 3.6, 9)] + [(52.44, s * 3.72, z) for s in (-1, 1) for z in (0.3, 1.2, 2.0)],
                [(52.44, y, 2.72) for y in np.linspace(-3.6, 3.6, 9)] + [(52.44, s * 3.95, 1.9) for s in (-1, 1)], (43.0, 0.0, 1.6))}


@pytest.mark.parametrize("place", AT)
def test_place_at_puts_the_field(clip, place, monkeypatch):
    """The ring and the goal's frame are where the field's coordinates say, at both ends, and not beside that."""
    if SOFTWARE and place == "pitch":
        pytest.skip("baking a sky takes a minute without a GPU")
    at, there, beside, eye = AT[place]
    pictures = []
    for things in (True, False):
        if not things:
            bare(monkeypatch, place)
        s = L.Shot(clip, place=place, place_at=at, subframes=4, aperture=0.0, shutter=0.0, width=480, height=270)
        for end in (at, (at[0], at[1], at[2] + np.pi)):
            look(s, on_field(end, there).mean(axis=0), on_field(end, eye))
            pictures.append((s.picture(), [[s.pixel(p) for p in on_field(end, q)] for q in (there, beside)]))
        s.ctx.release()
    for (im, (on, off)), (empty, _) in zip(pictures[:2], pictures[2:]):
        d = np.abs(im - empty).max(axis=-1)
        around = lambda x, y, r: d[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1].max()
        hit, miss = [int(around(x, y, 1)) for x, y in on], [int(around(x, y, 0)) for x, y in off]
        assert min(hit) > max(25, 2 * max(miss)), (place, hit, miss)          # a white bar differs little from a white cloud


def test_a_corner_flag_casts_its_shadow(clip, monkeypatch):
    """It belongs to what stands at the goal line, 34 m from the goal's middle, and casts a shadow where the bodies are close to the flag."""
    if SOFTWARE:
        pytest.skip("baking a sky takes a minute without a GPU")
    pictures, foot = [], np.array([1.5, 0.3])
    for things in (True, False):
        if not things:
            bare(monkeypatch, "pitch")
        s = L.Shot(clip, place="pitch", place_at=(*(foot - (52.5, 34.0)), 0.0), subframes=4, aperture=0.0, shutter=0.0, width=480, height=270)
        s.picture()                                                                                   # sets the place's azimuth
        away = -s.scene.realistic.key_dir[:2] / s.scene.realistic.key_dir[2]                          # the shadow of a point one metre up
        across = np.array([-away[1], away[0]]) / np.linalg.norm(away)
        look(s, (*(foot + 0.4 * away), 0.0), (*(foot + 0.4 * away + 1.5 * across), 4.0))              # from beside it: the pole does not hide it
        pictures.append(light(s.picture()))
        f = floor(s) - foot
        s.ctx.release()
    up, beside = (f @ away) / (away @ away), np.abs(f @ across)                                       # how high the point is whose shadow falls there; how far off the pole's
    there = lambda im, on: float(im[on & (up > 0.1) & (up < 0.8)].mean())
    dark, light_ = (there(pictures[0], on) / there(pictures[1], on) for on in (beside < 0.02, (beside > 0.15) & (beside < 0.3)))
    assert dark < 0.75 and 0.97 < light_ < 1.03, (dark, light_)


def test_place_at_says_what_it_cannot_do(clip):
    with pytest.raises(AssertionError, match="has no field; one of court, track, pitch"):
        L.Shot(clip, place="white", place_at=(0.0, 0.0))
    with pytest.raises(AssertionError, match=r"\(x, y\) or \(x, y, azimuth\)"):
        L.Shot(clip, place="court", place_at=(1.0,))
    with pytest.raises(AssertionError, match="give one of them"):
        L.Shot(clip, place="court", place_at=(0.0, 0.0, 1.0), place_yaw=0.5)


@pytest.mark.parametrize("side", ("front", "slant", "back"))
def test_one_sees_through_glass(clip, side):
    """A pane lets by all but what it mirrors, from both sides and slantwise."""
    s = L.Shot(clip, place="white", subframes=8, aperture=0.0, shutter=0.0)
    look(s, (0.0, 0.0, 1.6), {"front": (2.5, 0.0, 1.6), "slant": (1.6, 1.9, 1.6), "back": (-2.5, 0.0, 1.6)}[side])
    pane = K.BoxMarker(center=(0.0, 0.0, 1.6), size=(0.006, 0.7, 0.5), color=(0.85, 0.93, 0.91), alpha=0.03, material="glass")
    im = []
    for markers in ([], [pane]):
        s.scene.realistic._still = None
        im.append(light(renderer._render_frame(s.ctx, s.ms, s.fbo, s.scene, s.cam, s.proj, L.W, L.H, 1, s.opt.background, markers).astype(int)))
    through = im[1][30:60, 60:100] / im[0][30:60, 60:100]
    s.ctx.release()
    assert np.median(through) > 0.9 and through.min() > 0.75 and through.max() < 1.05, (side, np.percentile(through, [0, 10, 50, 90, 100]))


def lawn(shot, at, up, side, far):
    """The light before the tone curve in the middle of a picture of the ground round `at`, seen from `far` metres away, `up` degrees above it, from the azimuth `side`."""
    a, b, at = np.radians(up), np.radians(side), np.array([*at, 0.0])
    look(shot, at, at + far * np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]))
    shot.picture()
    t = shot.scene.realistic.targets["hdr_t"]
    w, h = t.size
    return np.frombuffer(t.read(), "f2").reshape(h, w, -1)[h // 4:-(h // 4), w // 4:-(w // 4), 1].astype(float)


@pytest.mark.skipif(SOFTWARE, reason="baking a sky takes a minute without a GPU")
@pytest.mark.parametrize("place", ("meadow", "pitch"))
def test_blades_are_as_bright_as_the_lawn_they_make(clip, place):
    """In a picture of 36 rows a lawn is drawn as a whole, in one of 360 blade by blade; flat or steep and from every side, both give the same light."""
    got = []
    for rows in (360, 36):
        s = L.Shot(clip, place=place, subframes=4, aperture=0.0, shutter=0.0, width=2 * rows, height=rows, place_yaw=0.0, fovy=20.0)
        got.append(np.reshape([lawn(s, (9.0, 7.0), up, side, 3.0).mean() for up, side in itertools.product((8, 25, 60), (0, 90, 180, 270))], (3, 4)))
        s.ctx.release()
    ratio = got[0] / got[1]
    assert np.abs(ratio.mean(axis=1) - 1.0).max() < 0.08 and np.abs(ratio - 1.0).max() < 0.17, ratio.round(2)


@pytest.mark.skipif(SOFTWARE, reason="baking a sky takes a minute without a GPU")
@pytest.mark.parametrize("place", ("meadow", "pitch"))
def test_a_lawn_is_dense_wherever_one_looks(clip, place):
    """Ten and thirty metres from the body there is as much fine contrast in the grass as beside it (blades used to stand round the body only), and tall grass
    has it when seen from 10 m away as well."""
    s = L.Shot(clip, place=place, subframes=4, aperture=0.0, shutter=0.0, width=720, height=360, place_yaw=0.0, fovy=20.0)

    def fine(at, up, far):
        im, k = lawn(s, at, up, 143.0, far), np.ones(9) / 9
        mean = np.apply_along_axis(np.convolve, 1, np.apply_along_axis(np.convolve, 0, im, k, "same"), k, "same")
        return (im / mean)[8:-8, 8:-8].std()

    near = np.array([[fine(at, up, 2.0) for up in (15, 45)] for at in ((-0.9, 0.0), (9.0, 7.0), (-28.0, 15.0))])
    from_far = [fine((9.0, 7.0), up, 10.0) for up in (12, 30)]
    s.ctx.release()
    assert near.min() > 0.15 and np.abs(near / near[0] - 1.0).max() < 0.2, near
    assert place == "pitch" or min(from_far) > 0.08, from_far


def test_tiles_of_grass_hold_every_blade_one_sees():
    """Wherever ground.GRASS_VS lets a blade stand there is a tile with cells of its size, also when the camera has moved a little since the tiles were chosen."""
    rng = np.random.default_rng(5)
    step = lambda a, b, x: (lambda t: t * t * (3.0 - 2.0 * t))(np.clip((x - a) / (b - a), 0.0, 1.0))
    for _ in range(80):
        blade, rows = rng.choice([0.025, 0.035, 0.060]), int(rng.choice([180, 540, 1080, 2160]))
        cam = OrbitCamera([*rng.uniform(-20.0, 20.0, 2), rng.uniform(0.05, 1.5)], 10.0 ** rng.uniform(-0.3, 1.6), rng.uniform(-np.pi, np.pi), rng.uniform(0.0, 1.5))
        cam.fovy = rng.uniform(4.0, 60.0)
        proj, tiles = cam.proj(16 / 9), None
        pixel = 2.0 / (proj[1, 1] * rows)
        for moved in (False, True):
            if moved:                                                    # nearly as far as tiles are kept
                turn = min(0.9, 1.4 / cam.distance) * G.MOVED
                cam.target, cam.yaw, cam.pitch = cam.target + rng.uniform(-1.4, 1.4, 3) * G.MOVED, cam.yaw + turn, cam.pitch + 0.5 * turn
            vp, eye = proj @ cam.view(), cam.eye().astype(float)
            if tiles is None:
                chosen = G.Grass.seen(types.SimpleNamespace(blade=blade), vp, eye, pixel, 0.0)
                tiles = {tuple(t) for t in chosen.astype(int)}
                assert len(tiles) == len(chosen) and len(chosen) * G.TILE ** 2 < 16 / 9 * rows ** 2 + 400 * G.TILE ** 2, (len(chosen), rows)
            q = np.c_[rng.uniform(-1.0, 1.0, (4000, 2)), np.zeros(4000), np.ones(4000)] @ np.linalg.inv(vp).T
            ray = q[:, :3] / q[:, 3:] - eye
            ray = ray[ray[:, 2] < 0.0]
            p = eye[:2] - eye[2] / ray[:, 2:] * ray[:, :2]
            far = np.hypot(np.hypot(*(p - eye[:2]).T), eye[2])
            wide = pixel * far
            edge, fine = wide * np.sqrt(far / np.maximum(eye[2], 0.02 * far)) / G.FULL, step(0.004, 0.009, wide)
            for level in range(G.LEVELS):
                e = edge * 0.5 ** level
                here = (1.0 - step(0.70, 0.98, e)) * (1.0 - fine if level == 0 else np.maximum(step(0.35, 0.49, e), fine * (level == 1))) * step(G.TALL, 2.0 * G.TALL, blade / wide)
                first = np.floor(p[here > 1e-6] / (G.CELL * G.TILE * 2.0 ** level)).astype(int) * G.TILE
                lost = {(x, y, level) for x, y in first} - tiles
                assert not lost, (cam, blade, rows, moved, level, len(lost), len(tiles))


@pytest.mark.skipif(SOFTWARE, reason="baking a sky takes a minute without a GPU")
@pytest.mark.parametrize("place", ("meadow", "sand", "snow"))
def test_open_country_goes_on_to_the_woods_and_hills(clip, place):
    """From 7 m up the ground two degrees below the horizon is as bright as nearer by; it used to end there, in one flat colour."""
    s = L.Shot(clip, place=place, subframes=4, aperture=0.0, shutter=0.0, width=320, height=360, place_yaw=0.0, fovy=20.0)
    for yaw in (0.0, 2.0):
        s.cam.target, s.cam.distance, s.cam.yaw, s.cam.pitch = np.array([0.0, 0.0, 7.0], np.float32), 3.0, yaw, 0.0
        im, (_, ray) = light(s.picture()), s.rays()
        down = np.degrees(np.arctan2(-ray[..., 2], np.hypot(ray[..., 0], ray[..., 1])))
        far, near = (im[np.abs(down - a) < 0.1].mean() for a in (2.0, 5.0))
        assert abs(far / near - 1.0) < 0.08, (place, yaw, far, near)
    s.ctx.release()


@pytest.mark.skipif(SOFTWARE, reason="baking a sky takes a minute without a GPU")
def test_a_backdrop_in_open_country(clip):
    """With a background of one's own there are no woods for the ground to run to: it dissolves into that colour."""
    s = L.Shot(clip, place="meadow", background=(0.2, 0.4, 0.8), camera=(-0.6, 0.0, 3.0))
    assert np.abs(s.picture()[2, 60:100] - np.array([51, 102, 204])).max() <= 4
    s.ctx.release()


def test_the_hall_is_sharp_from_near(clip):
    """Three metres from the end wall the top of its blue stripe takes a row or two. In a picture of the hall taken from its middle it took six."""
    s = L.Shot(clip, place="court", place_at=(0.0, 0.0, 0.0), subframes=4, aperture=0.0, shutter=0.0, width=320, height=180)
    look(s, (15.6, -3.0, 2.97), (12.6, -3.0, 2.97))
    im = light(s.picture())[:, 150:170].mean(axis=1)
    s.ctx.release()
    wall, stripe = im[60:75].mean(), im[105:115].mean()
    share = ((im - stripe) / (wall - stripe))[60:115]
    assert wall > 5 * stripe and abs(np.argmin(np.abs(share - 0.5)) + 60 - 89) <= 1, (wall, stripe, share)
    assert ((share > 0.1) & (share < 0.9)).sum() <= 2, share
