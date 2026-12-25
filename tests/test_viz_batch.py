"""Batched drawing (diffneusim/viz/batch.py) and the offscreen path (renderer.py) against the one-at-a-time definitions they replace: the
muscle tubes the shader sweeps against meshes.swept_tube, the rigid table against the pose chain, one draw call against one per geom, the
crease against its array form, a video's frames against stills, a panel drawn row by row against a full redraw. Needs the viz extra and an OpenGL context
(no GPU compute)."""
import json
import struct

import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
imageio = pytest.importorskip("imageio.v2")

from diffneusim.viz import batch as B, meshes, render, renderer  # noqa: E402
from diffneusim.viz.camera import CameraPose  # noqa: E402
from diffneusim.viz.dnrec import MAGIC, DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import write_dnrec  # noqa: E402

CAP = 6                                                       # most path points of a muscle in these records


def _muscles(rng, n_frames, n):
    """Random via-point paths and activation rows; muscle 1 has no path points and muscle 2 no volume."""
    poly, act = np.zeros((n_frames, n, 1 + 3 * CAP), np.float32), np.zeros((n_frames, n, 4), np.float32)
    for f in range(n_frames):
        for m in range(n):
            k = 0 if m == 1 else 2 + (m % (CAP - 1))
            step = rng.normal(size=(max(k, 1), 3)) * (0.02, 0.02, 0.07)
            step[0] = rng.uniform(-0.2, 0.2, 3) + (0.0, 0.0, 0.8)
            poly[f, m, 0], poly[f, m, 1:1 + 3 * k] = k, np.cumsum(step, axis=0)[:k].reshape(-1)
            length = np.linalg.norm(step[1:], axis=1).sum()
            act[f, m] = rng.uniform(), 0.0 if m == 2 else 10.0 ** rng.uniform(-6, -4), 1.03 * length + 1e-3, rng.uniform(0.3, 0.9) * length + 1e-3
    return poly, act


def _clip(path, n_frames=4):
    rng = np.random.default_rng(3)
    pose = np.zeros((n_frames, 3, 7), np.float32)
    pose[:, :, 0] = np.linspace(0.0, 0.1, n_frames)[:, None]
    pose[:, :, 1], pose[:, :, 2] = np.linspace(-0.4, 0.4, 3), 0.8
    q = rng.normal(size=(3, 4))
    pose[:, :, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    geoms = [dict(type="box", size=[0.1, 0.06, 0.15], rgba=[0.8, 0.5, 0.3, 1.0]), dict(type="capsule", size=[0.05, 0.12], rgba=[0.3, 0.5, 0.8, 1.0], pos=[0.0, 0.1, 0.05]),
             dict(type="ellipsoid", size=[0.12, 0.07, 0.05], rgba=[0.4, 0.8, 0.4, 0.5])]
    poly, act = _muscles(rng, n_frames, 7)
    write_dnrec(str(path), pose, np.zeros((n_frames, 6), np.float32), poly, act, np.zeros((n_frames, 1, 7), np.float32),
                [{"name": f"b{i}", "geoms": [g]} for i, g in enumerate(geoms)], 0.01)
    return DnRec(str(path))


def _reference_tube(pts, act, mi, bundle, aspect, center):
    """One muscle's tube built point by point: per rod, the wall's triangle corners as [position, normal, colour, arc] rows, and the two closing
    discs' centres as [position, normal] rows."""
    a, rad_vol, l_mtu, l_ce = (float(x) for x in act)
    P, S, acc = [], [], 0.0
    for p, q in zip(pts[:-1], pts[1:]):                       # a point every centimetre, then smoothed with the ends held
        ln = float(np.linalg.norm(q - p))
        k = max(1, int(np.ceil(ln / 0.010)))
        P += [p + (q - p) * (t / k) for t in range(k)]
        S += [acc + ln * (t / k) for t in range(k)]
        acc += ln
    P, S = np.array(P + [pts[-1]]), np.array(S + [acc])
    for _ in range(12):
        P = np.concatenate([P[:1], 0.5 * P[1:-1] + 0.25 * P[:-2] + 0.25 * P[2:], P[-1:]])
    lo = 0.5 * max(l_mtu - l_ce, 0.0) * acc / l_mtu
    hi = lo + min(l_ce, l_mtu) * acc / l_mtu
    if rad_vol > 1e-12:
        belly = float(np.clip(np.sqrt(rad_vol / l_ce) * (1.0 + 0.12 * a), B.MTU_BELLY_R_MIN, B.MTU_BELLY_R_MAX))
        tendon = float(np.clip(B.MTU_TENDON_R_FRAC * np.sqrt(rad_vol / l_mtu), 0.0015, 0.4 * belly))
    else:
        belly, tendon = 0.017 + 0.014 * a, 0.007
    belly = min(belly, 0.25 * (hi - lo))
    c = lo + (0.36 + 0.28 * ((np.sin(mi * 12.9898) * 43758.5453) % 1.0)) * (hi - lo)

    def smoother(x):
        x = np.clip(x, 0.0, 1.0)
        return x ** 3 * (x * (x * 6.0 - 15.0) + 10.0)

    def smooth(e0, e1, x):
        x = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    R = tendon + (belly - tendon) * smoother(S / c) * smoother((acc - S) / (acc - c))
    w = float(np.clip(0.04 * (hi - lo), 0.003, 0.010))
    red = (smooth(lo - w, lo + w, S) * (1.0 - smooth(hi - w, hi + w, S)))[:, None]
    color = B.TENDON_COLOR + (B.activation_color(np.array(a)) - B.TENDON_COLOR) * red
    rods = [(P, R)]
    if bundle > 1:
        T, N = meshes.parallel_frames(P)
        r = np.maximum(R / np.sqrt(bundle), 0.0015)
        ang = 2.0 * np.pi * np.arange(bundle - 1) / (bundle - 1)
        rods = [(P + (N * x + np.cross(T, N) * y) * np.maximum(R - r, 0.0)[:, None], r) for x, y in [(0.0, 0.0), *zip(np.cos(ang), np.sin(ang))]]
    out = []
    for line, r in rods:
        radial = None if aspect == 1.0 else (line - [center[0], center[1], 0.0]) * [1.0, 1.0, 0.0]
        v, n, uv, _, f = meshes.swept_tube(line, r, aspect=aspect, radial=radial)
        c = color[np.minimum(np.arange(len(v)) // (B.TUBE_SEG + 1), len(line) - 1)]
        wall = f[:(len(line) - 1) * B.TUBE_SEG * 6].reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)        # the batch winds its triangles outward
        out.append((np.concatenate([v, n, c, uv[:, 1:]], axis=1)[wall], np.concatenate([v, n], axis=1)[-2:]))
    return out


@pytest.mark.parametrize("bundle, aspect", [(1, 1.0), (6, 1.0), (1, 1.6)])
def test_shader_tubes_are_the_swept_tubes(bundle, aspect):
    poly, act = (x[0] for x in _muscles(np.random.default_rng(1), 1, 9))
    center = np.array([0.03, -0.02])
    split = B.muscle_split(poly, act)
    assert split.muscle.tolist() == [0, 2, 3, 4, 5, 6, 7, 8]  # the muscle without a path is skipped
    rings = B.muscle_rings(split, bundle=bundle, aspect=aspect, center=center)
    ctx = moderngl.create_standalone_context()
    ctx.simple_framebuffer((4, 4)).use()                                                     # a context without a window has none, and OpenGL then draws nothing
    names = ("v_pos", "v_normal", "v_color", "v_arc", "v_ok")
    prog = ctx.program(vertex_shader="#version 330\n" + B.TUBE_GLSL + """
out vec3 v_pos, v_normal, v_color; out float v_arc, v_ok;
void main() { Tube t = tube_vertex(); v_pos = t.pos; v_normal = t.normal; v_color = t.color; v_arc = t.uv.y; v_ok = t.ok ? 1.0 : 0.0; }""", varyings=names)
    prog["u_seg"].value, prog["u_axes"].value = float(B.TUBE_SEG), (np.sqrt(aspect), 1.0 / np.sqrt(aspect))
    tubes = B.TubeBatch(ctx, {"t": prog})
    tubes.upload(rings)
    piece = B.TUBE_SEG * 6
    out = ctx.buffer(reserve=(len(rings) - 1) * piece * 11 * 4)
    tubes.vaos["t"].transform(out, moderngl.TRIANGLES, vertices=piece, instances=len(rings) - 1)
    got = np.frombuffer(out.read(), "f4").reshape(len(rings) - 1, piece, 11)
    tubes.vaos["t"].transform(out, moderngl.TRIANGLES, vertices=piece // 2, first=piece, instances=len(rings) - 1)
    rough = np.frombuffer(out.read(), "f4")[:(len(rings) - 1) * piece // 2 * 11].reshape(len(rings) - 1, piece // 2, 11)
    ctx.release()
    even = got.reshape(len(rings) - 1, B.TUBE_SEG, 6, 11)                                   # the rough tube joins every other vertex of the whole one
    np.testing.assert_array_equal(rough.reshape(len(rings) - 1, B.TUBE_SEG // 2, 6, 11)[:, :, [0, 2]], even[:, ::2][:, :, [0, 2]])
    np.testing.assert_array_equal(rough.reshape(len(rings) - 1, B.TUBE_SEG // 2, 6, 11)[:, :, [1, 4]], even[:, 1::2][:, :, [1, 4]])
    ends = np.flatnonzero(rings[:, 15] == B.CAP_END)
    starts = np.concatenate([[0], ends[:-1] + 1])
    assert len(ends) == len(split.muscle) * bundle and (rings[starts, 15] == B.CAP_START).all()
    assert (got[ends[:-1], :, 10] == 0.0).all() and np.delete(got[:, :, 10], ends[:-1], axis=0).all()       # only the pieces between two muscles are dropped
    for k, mi in enumerate(split.muscle):
        n = int(poly[mi, 0])
        for b, (want, discs) in enumerate(_reference_tube(poly[mi, 1:1 + 3 * n].reshape(n, 3).astype(np.float64), act[mi], int(mi), bundle, aspect, center)):
            s, e = starts[k + b * len(split.muscle)], ends[k + b * len(split.muscle)]
            wall = got[s + 1:e - 1].reshape(-1, 11)
            assert wall.shape[0] == want.shape[0]
            for col, tol in ((slice(0, 3), 2e-6), (slice(3, 6), 1e-3), (slice(6, 9), 1e-6), (slice(9, 10), 1e-5)):
                np.testing.assert_allclose(wall[:, col], want[:, col], atol=tol, rtol=0)
            np.testing.assert_allclose(np.stack([got[s, 0, :6], got[e - 1, 2, :6]]), discs, atol=2e-6)


def test_muscle_mask_and_empty_pose():
    poly, act = (x[0] for x in _muscles(np.random.default_rng(2), 1, 6))
    mask = np.zeros(6, bool)
    assert B.muscle_split(poly, act, mask=mask) is None
    mask[[3, 5]] = True
    assert B.muscle_split(poly, act, mask=mask).muscle.tolist() == [3, 5]
    act[4, 1] = 0.05                                          # a radius in the volume's slot: an old record
    with pytest.raises(AssertionError, match="regenerate"):
        B.muscle_split(poly, act)


def test_geom_table_is_the_pose_chain():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(2, 5, 4))
    q /= np.linalg.norm(q, axis=2, keepdims=True)
    pos, lpos, scale = rng.normal(size=(5, 3)), rng.normal(size=(5, 3)), rng.uniform(0.2, 2.0, (5, 3))
    m = B.geom_models(pos, q[0], lpos, q[1], scale)
    t = B.geom_table(m, np.ones((5, 4)))
    for i in range(5):
        want = meshes.trs(pos[i], q[0, i], np.ones(3)) @ meshes.trs(lpos[i], q[1, i], scale[i])
        np.testing.assert_allclose(m[i], want, atol=1e-5)
        np.testing.assert_allclose(t[i, :4].T, m[i])
        np.testing.assert_allclose(t[i, 4:7, :3].T, np.linalg.inv(want[:3, :3]).T, atol=1e-4)
    scale[0, 2], pos[1] = 0.0, np.nan                              # one without thickness, one that a simulation has lost: hidden
    t = B.geom_table(B.geom_models(pos, q[0], lpos, q[1], scale), np.ones((5, 4)))
    up = meshes.trs(pos[0], q[0, 0], np.ones(3))[:3, :3] @ meshes.trs(lpos[0], q[1, 0], np.ones(3))[:3, 2]
    np.testing.assert_allclose(t[0, 6, :3] / np.linalg.norm(t[0, 6, :3]), up, atol=1e-5)
    assert np.isfinite(t).all() and list(t[:, 7, 3]) == [1.0, -1.0, 1.0, 1.0, 1.0]


def test_a_thinned_mesh_keeps_its_shape():
    """The rough shapes of the low-resolution shadow maps: every vertex within one cell of the full shape, in both directions, and few triangles left."""
    v, n, f = meshes.load_stl(render._resolve_mesh_path("models/fullbody_meshes/r_femur.stl"))
    cell = np.full(3, 0.02)
    p, _, t = meshes.thinned(v, n, f, cell)
    used = v[np.unique(f)]
    gap = lambda a, b: max(np.linalg.norm(q[:, None] - b[None], axis=2).min(axis=1).max() for q in np.array_split(a, max(len(a) // 500, 1)))
    assert len(t) < 0.4 * len(f) and t.max() < len(p)
    assert gap(p, used) < np.linalg.norm(cell) and gap(used, p) < np.linalg.norm(cell)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_smoothed_normals_move_no_corner(axis):
    """A twelve-sided prism, its corners at the rim of the box that the lookup of equal positions counts in."""
    a = 2 * np.pi * np.arange(12) / 12
    ring = np.stack([0.3 * np.cos(a), 0.3 * np.sin(a), np.zeros(12)], axis=1)
    lo, hi, up = ring - [0, 0, 1], ring + [0, 0, 1], np.roll(np.arange(12), -1)
    fan = lambda p, a, b: np.stack([np.tile(p[:1], (10, 1)), p[a], p[b]], axis=1)
    tri = np.concatenate([np.stack([lo, lo[up], hi[up]], axis=1), np.stack([lo, hi[up], hi], axis=1), fan(lo, slice(2, 12), slice(1, 11)), fan(hi, slice(1, 11), slice(2, 12))])
    v = np.roll(tri.reshape(-1, 3), axis, axis=1).astype(np.float32)
    f = np.arange(len(v), dtype=np.uint32)
    p, n, at = meshes.smooth_normals(v, np.zeros_like(v), f)
    np.testing.assert_allclose(p[at], v, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)


def test_one_call_draws_what_one_per_geom_draws(tmp_path):
    clip = _clip(tmp_path / "c.dnrec")
    ctx, _, _, scene, cam, _, _ = renderer._setup_offscreen(clip, renderer.RenderOptions(muscle="off", shadow=False, hud=False, look="studio"))
    scene.ground, scene.ambient = None, 0.4
    view, proj = cam.view(), cam.proj(1.0)
    p, visible = scene.lit_prog, scene._visible

    def picture(batched, one_by_one):
        fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((256, 256))], depth_attachment=ctx.depth_renderbuffer((256, 256)))
        fbo.use()
        ctx.clear(0.0, 0.0, 0.0)
        scene._visible = visible if batched else lambda: np.zeros(len(scene.geoms), dtype=bool)
        scene.render(2, view, proj, cam.eye())
        for i, body in enumerate(clip.bodies if one_by_one else []):
            g = body["geoms"][0]
            (v, n, f), scale = meshes.build_geom_mesh(g["type"], g["size"])
            lp, lq = np.array(g.get("pos", [0, 0, 0]), float), np.array(g.get("quat", [1, 0, 0, 0]), float)
            model = B.geom_models(clip.pose()[2, i:i + 1, :3], clip.pose()[2, i:i + 1, 3:], lp[None], lq[None], np.asarray(scale)[None])[0]
            p["u_model"].value = render._mat_gl(model)
            p["u_normal_mat"].value = tuple(np.linalg.inv(model[:3, :3]).astype("f4").reshape(-1))
            p["u_color"].value, p["u_alpha"].value = tuple(g["rgba"][:3]), g["rgba"][3]
            if g["rgba"][3] < 1.0:                            # the last one: a closed translucent shell shows its front faces
                ctx.enable(ctx.BLEND | ctx.CULL_FACE)
                ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
            render._Mesh(ctx, p, v, n, f, lit=True).render()
        ctx.disable(ctx.BLEND | ctx.CULL_FACE)
        return np.frombuffer(fbo.read(components=3), np.uint8).reshape(256, 256, 3).astype(int)
    batch, single, empty = picture(True, False), picture(False, True), picture(False, False)
    ctx.release()
    assert (batch != empty).any(axis=2).mean() > 0.03         # the geoms are in the picture
    assert np.abs(batch - single).max() <= 1


@pytest.mark.parametrize("look", render.RENDER_LOOKS)
def test_video_frames_are_the_stills(tmp_path, look):
    clip = _clip(tmp_path / "c.dnrec", n_frames=9)            # more frames than the readback ring holds
    seen = {}

    def hook(img, fi, t):
        seen[fi] = img.copy()
        return img
    opt = dict(width=160, height=96, look=look, follow=True, hud=False)
    renderer.to_mp4(clip, str(tmp_path / "c.mp4"), renderer.RenderOptions(frame_hook=hook, **opt))
    assert list(seen) == list(range(9))
    o = renderer.RenderOptions(**opt)
    ctx, fbo_ms, fbo, scene, cam, pose_ch, proj = renderer._setup_offscreen(clip, o)
    yaw = cam.yaw
    for fi in (0, 4, 8):
        proj = renderer._apply_dynamic_camera(cam, yaw, pose_ch, fi, clip.n_frames, o, dt=clip.dt, proj=proj)
        assert (renderer._render_frame(ctx, fbo_ms, fbo, scene, cam, proj, 160, 96, fi, o.background) == seen[fi]).all()
    ctx.release()
    assert (seen[0] != seen[8]).any()


def test_a_film_holds_what_the_hook_returns(tmp_path):
    """frame_hook may draw every frame on one array of its own, and its turn comes before the next frame's camera and markers: the file holds all frames, in order."""
    n, calls, canvas = 23, [], np.zeros((64, 96, 3), np.uint8)              # more frames than the encoder's queue and the readback ring hold

    def hook(img, fi, t):
        calls.append(("hook", fi))
        canvas[:] = 20 + 9 * fi
        return canvas

    def path(fi, t):
        calls.append(("camera", fi))
        return CameraPose((0.0, 0.0, 1.0), 3.0, 0.5, 0.2)

    def markers(fi):
        calls.append(("markers", fi))
        return []
    clip, out, opt = _clip(tmp_path / "c.dnrec", n_frames=n), str(tmp_path / "c.mp4"), dict(width=96, height=64, hud=False)
    renderer.to_mp4(clip, out, renderer.RenderOptions(frame_hook=hook, camera_path=path, markers=markers, **opt))
    assert calls == [(who, fi) for fi in range(n) for who in ("camera", "markers", "hook")]
    grey = np.array([np.asarray(f, float).mean() for f in imageio.get_reader(out)])
    assert len(grey) == n and np.abs(grey - (20 + 9 * np.arange(n))).max() < 3, grey
    with pytest.raises(AssertionError, match="frame_hook must return"):
        renderer.to_mp4(clip, out, renderer.RenderOptions(frame_hook=lambda img, fi, t: None, **opt))


class _Broken:
    """A video writer on a full disk."""
    closed = False

    def append_data(self, img):
        raise OSError("disk full")

    def close(self):
        self.closed = True
        raise OSError("still full")


def test_an_encoder_error_stops_the_render():
    w = _Broken()
    e = renderer._Encoder(w, ahead=2)
    frames = 0
    with pytest.raises(OSError, match="disk full"):
        for frames in range(100):
            e.append(np.zeros((2, 2, 3), np.uint8))
    assert frames < 5, "one that is written, two that wait, one that is handed over"
    with pytest.raises(OSError):
        e.close()
    assert w.closed and not e.thread.is_alive()


def test_a_failed_film_frees_the_graphics_card(tmp_path, monkeypatch):
    made, setup = [], renderer._setup_offscreen
    monkeypatch.setattr(renderer, "_setup_offscreen", lambda *a: made.append(setup(*a)) or made[-1])
    monkeypatch.setattr(imageio, "get_writer", lambda *a, **k: _Broken())
    with pytest.raises(OSError):
        renderer.to_mp4(_clip(tmp_path / "c.dnrec"), str(tmp_path / "c.mp4"), renderer.RenderOptions(width=96, height=64))
    assert isinstance(made[0][0].mglo, moderngl.InvalidObject)


def test_crease_is_depth_unsharp_masking(tmp_path):
    """The shader passes against the array form: two box-blurred neighbourhoods of the capped depth, the darkening smoothed over 3 x 3 pixels."""
    clip, W, H = _clip(tmp_path / "c.dnrec"), 200, 150
    o = renderer.RenderOptions(width=W, height=H, hud=False)
    ctx, fbo_ms, fbo, scene, cam, _, proj = renderer._setup_offscreen(clip, o)
    out = renderer._draw_frame(ctx, fbo_ms, fbo, scene, cam, proj, W, H, 1, o.background)
    got, img = (np.frombuffer(x.read(components=3, alignment=1), np.uint8).reshape(H, W, 3) for x in (out, fbo))
    z = np.frombuffer(scene._crease.tex["z"].read(), "f4").reshape(H, W).astype(np.float64)
    ctx.release()
    lim = z.max()

    def box(a, r):
        k = np.arange(-r, r + 1)
        for ax in (0, 1):
            i = np.clip(np.arange(a.shape[ax])[:, None] + k, 0, a.shape[ax] - 1)
            a = np.take(a, i, axis=ax).mean(axis=ax + 1)
        return a
    occ = 0.0
    for frac, weight in ((0.006, 0.6), (0.018, 0.4)):
        r = max(1, round(frac * H))
        d = z - box(box(z, r), r)
        occ = occ + weight * np.clip(d / 0.03, 0.0, 1.0) * np.clip((0.30 - d) / 0.15, 0.0, 1.0)
    want = img * box(1.0 - render.ACADEMIC_CREASE * occ * (z < lim - 1e-6), 1)[..., None]
    assert z.min() < lim - 0.2 and (img.astype(int) - got).max() > 20         # there is a body, and it is darkened somewhere
    assert np.abs(got - np.floor(want)).max() <= 1


class Shot:
    """One scene and its camera. One at a time: OpenGL calls go to the newest context, so release it before the next."""

    def __init__(self, clip, **kw):
        self.opt = renderer.RenderOptions(**{**dict(width=200, height=150, hud=False), **kw})
        self.ctx, self.ms, self.fbo, self.scene, self.cam, _, self.proj = renderer._setup_offscreen(clip, self.opt)

    def picture(self, frame=0, markers=None):
        o = self.opt
        return renderer._render_frame(self.ctx, self.ms, self.fbo, self.scene, self.cam, self.proj, o.width, o.height, frame, o.background, markers=markers).astype(int)


def test_more_copies_than_a_texture_is_high(tmp_path):
    """The table of placements is folded into blocks: a line of many segments is what the same segments drawn a few at a time are."""
    n = 2 * B.TABLE_ROWS + 300
    a = np.linspace(0.0, 60 * np.pi, n + 1)
    p = np.stack([0.7 * np.cos(a), 0.7 * np.sin(a), np.linspace(0.05, 1.6, n + 1)], axis=1)
    seg, line = np.stack([p[:-1], p[1:]], axis=1), dict(radius=0.006, color=(0.8, 0.1, 0.1))
    s = Shot(_clip(tmp_path / "c.dnrec"), muscle="off")
    bare = s.picture()
    whole = s.picture(markers=[renderer.LineSetMarker(segments=seg, **line)])
    parts = s.picture(markers=[renderer.LineSetMarker(segments=seg[i:i + 200], **line) for i in range(0, n, 200)])
    s.ctx.release()
    assert (np.abs(whole - bare).max(axis=2) > 12).mean() > 0.10
    assert (whole == parts).all()


def _raw_record(path, frames, **header):
    head = json.dumps(header).encode()
    path.write_bytes(MAGIC + struct.pack("<II", 1, len(head)) + head + frames.astype("<f4").tobytes())
    return DnRec(str(path))


@pytest.mark.parametrize("look", render.RENDER_LOOKS)
def test_geoms_without_thickness_and_muscles_without_length(tmp_path, look):
    """A box of no height, and in a record of straight muscles one whose ends meet (a row nobody filled)."""
    n, path = 2, np.array([[0.0, -0.3, 0.7, 0.0, 0.3, 0.9], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    pose = np.tile([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], (n, 1))
    act = np.tile([0.5, 2e-5, 0.63, 0.40, 0.0, 0.0, 0.0, 0.0], (n, 1))
    clip = _raw_record(tmp_path / "flat.dnrec", np.concatenate([pose, np.tile(path.reshape(-1), (n, 1)), act], axis=1), scene="x", dt=0.01, n_frames=n, n_bodies=1,
                       bodies=[dict(name="b", geoms=[dict(type="box", size=[0.2, 0.3, 0.0], rgba=[0.2, 0.4, 0.9, 1.0])])], ground=dict(z=0.0, half_extent=2.0, rgba=[0.4, 0.4, 0.5, 1.0]),
                       frame=dict(stride_floats=27, channels=dict(pose=dict(offset=0, stride_floats=7, count=1), mtu_path=dict(offset=7, stride_floats=6, count=2),
                                                                  activation=dict(offset=19, stride_floats=4, count=2))))
    s = Shot(clip, look=look, subframes=1, camera=(-0.6, 0.6, 2.5))
    full = s.picture()
    s.scene.set_enabled_geom_groups([5])                          # a group without geoms
    muscle = s.picture()
    s.scene.set_muscle_mode("off")
    empty = s.picture()
    s.ctx.release()
    assert (np.abs(full - muscle).max(axis=2) > 12).mean() > 0.01 and (np.abs(muscle - empty).max(axis=2) > 12).mean() > 0.002


def test_poses_written_in_place_keep_their_shadow(tmp_path):
    """A live simulation writes its pose into the first frame of whatever clip is open: the light's box goes along."""
    s = Shot(_clip(tmp_path / "c.dnrec", n_frames=6))
    s.picture()
    s.scene.poses[0, :, :2] += (4.0, -1.0)
    s.picture()
    at = np.concatenate([s.scene.poses[f, :, :3] for f in (0, 5)])
    q = np.c_[at, np.ones(len(at))] @ s.scene.light_vp.T
    s.ctx.release()
    assert np.abs(q[:, :3]).max() < 1.0


def test_what_a_script_may_change_in_a_scene(tmp_path):
    """The colours in `geoms`, changed in place or replaced, and which geoms and muscles are drawn."""
    s = Shot(_clip(tmp_path / "c.dnrec"))
    scene, seen = s.scene, [s.picture()]
    scene.geoms[0]["rgba"][:3] = 0.1, 0.9, 0.1
    seen.append(s.picture())
    scene.geoms[1]["rgba"] = np.array([0.9, 0.9, 0.1, 1.0], np.float32)
    seen.append(s.picture())
    scene.geom_mask = np.array([False, True, True])
    seen.append(s.picture())
    scene.muscle_mask = np.zeros(7, bool)
    seen.append(s.picture())
    scene.geom_mask = np.zeros(3, bool)
    seen.append(s.picture())
    s.ctx.release()
    assert all((np.abs(a - b).max(axis=2) > 12).sum() > 50 for a, b in zip(seen, seen[1:]))
    with pytest.raises(AssertionError):
        scene.geom_mask = np.zeros(2, bool)
        scene._visible()


def test_a_pose_between_two_frames():
    """Rotations take the short way; a body that has no pose in one of the frames, or goes farther than it may, is as in the nearer one, and so are those it
    hangs together with."""
    a, b = np.zeros((2, 3, 7), np.float32)
    a[:, 3], b[:, 0] = 1.0, 1.0
    b[:, 3], b[:, 6] = -np.cos(0.2), -np.sin(0.2)                 # 0.4 rad about z, as the other of its two quaternions
    b[1] = np.nan
    early, late = (B.pose_at(np.stack([a, b]), t) for t in (0.25, 0.75))
    assert np.allclose(early[[0, 2]], [0.25, 0, 0, np.cos(0.05), 0, 0, np.sin(0.05)], atol=2e-3)
    assert (early[1] == a[1]).all() and np.isnan(late[1]).all() and np.isfinite(late[[0, 2]]).all()
    a[1], b[1], b[2, 0] = a[0], b[0], 0.5
    for figure, held in (((), [0, 1]), ((1, 2), [0, 1, 2])):
        early, late = (B.pose_at(np.stack([a, b]), t, 0.9, figure) for t in (0.25, 0.75))
        assert (early[held] == a[held]).all() and (late[held] == b[held]).all()
        assert len(held) == 3 or (early[2, 0] == 0.125 and late[2, 0] == 0.375)
