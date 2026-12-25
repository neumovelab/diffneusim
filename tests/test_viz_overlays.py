"""CPU OpenGL tests for diffneusim.viz scene markers, camera paths, and clean resampled export.

Tests the engine-general visualization mechanisms (MuJoCo analogues: mjvScene user geoms,
mjvCamera per-frame pose paths, and offscreen media export at target frame rate).
"""
import math

import numpy as np
import pytest

pytest.importorskip("moderngl")

from diffneusim.viz import camera, meshes, renderer  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402
from diffneusim.viz.dnrec_io import write_dnrec  # noqa: E402


def _make_clip(path, n_frames=50, dt=0.01, move_x=0.0):
    pose = np.zeros((n_frames, 1, 7), np.float32)
    pose[:, 0, 0] = np.linspace(0.0, move_x, n_frames, dtype=np.float32)
    pose[:, 0, 2] = 0.8
    pose[:, 0, 3] = 1.0
    bodies = [{"name": "body", "geoms": [{"type": "sphere", "size": [0.12], "rgba": [0.5, 0.5, 0.5, 1.0]}]}]
    write_dnrec(
        str(path),
        pose,
        np.zeros((n_frames, 6), np.float32),
        np.zeros((n_frames, 0, 7), np.float32),
        np.zeros((n_frames, 0, 4), np.float32),
        np.zeros((n_frames, 1, 7), np.float32),
        bodies,
        dt,
    )
    clip = DnRec(str(path))
    clip.ground["half_extent"] = 40.0
    return clip


def test_ring_and_triangle_meshes():
    v, n, idx = meshes.unit_ring(inner_r=0.8, seg=24)
    r = np.hypot(v[:, 0], v[:, 1])
    assert np.allclose(v[:, 2], 0.0)
    assert np.allclose(n, [0.0, 0.0, 1.0])
    assert math.isclose(float(r.min()), 0.8, abs_tol=1e-5)
    assert math.isclose(float(r.max()), 1.0, abs_tol=1e-5)
    assert idx.size == 24 * 6
    with pytest.raises(AssertionError):
        meshes.unit_ring(inner_r=1.0)
    tv, tn, tidx = meshes.unit_triangle()
    assert tv.shape == (3, 3) and tn.shape == (3, 3) and tidx.size == 3


def test_camera_paths():
    T = 20
    pts = np.column_stack([np.linspace(0.0, 4.0, T), np.zeros(T)])
    yaws = np.linspace(0.0, 1.0, T)
    fp = camera.follow_path(pts, dt=0.01, target_z=0.75, yaw=yaws, pitch=0.2, distance=3.2, smooth_s=0.06)
    p0 = fp(0, 0.0)
    p10 = fp(10, 0.10)
    assert math.isclose(p10.target[2], 0.75, abs_tol=1e-6)
    assert p10.target[0] > p0.target[0]
    assert math.isclose(p10.yaw, float(yaws[10]), abs_tol=1e-6)

    # keyframe shortest-arc yaw wraparound across +-pi and smoothstep easing
    k0 = camera.CameraPose(target=(0.0, 0.0, 0.5), distance=4.0, yaw=3.0, pitch=0.1, fovy=45.0)
    k1 = camera.CameraPose(target=(2.0, 0.0, 1.0), distance=2.0, yaw=-3.0, pitch=0.3, fovy=35.0)
    kp = camera.keyframe_path([(0.0, k0), (1.0, k1)], ease="smoothstep")
    mid = kp(0, 0.5)
    assert np.allclose(mid.target, (1.0, 0.0, 0.75))
    assert math.isclose(mid.distance, 3.0, abs_tol=1e-6)
    assert math.isclose(mid.fovy, 40.0, abs_tol=1e-6)
    # shortest arc from +3.0 to -3.0 goes through +pi (~3.14159)
    assert abs(abs(mid.yaw) - math.pi) < 1e-5
    with pytest.raises(AssertionError):
        camera.keyframe_path([(1.0, k0), (0.5, k1)])


def test_a_camera_between_frames():
    """Evenly from one frame's pose to the next, the yaw by the shorter way round. A cut, in place or in the opening angle, is no way: the shot ends there."""
    at = lambda x, yaw=0.0, fovy=40.0: camera.CameraPose((x, 0.0, 1.0), 3.0, yaw, 0.1, fovy)
    way = camera.in_between([at(0.0, 3.1, 40.0), at(0.1, -3.1, 41.0), at(0.3, -3.0, 42.0)], 1)
    assert np.allclose([way(t).target[0] for t in (0.0, 0.5, 1.0, 1.5, 2.0)], [0.0, 0.05, 0.1, 0.2, 0.3])
    assert abs(abs(way(0.5).yaw) - math.pi) < 1e-9 and math.isclose(way(1.5).yaw, -3.05) and math.isclose(way(0.5).fovy, 40.5)
    for shots in ([at(0.0), at(0.1), at(5.1), at(5.2)], [at(0.0), at(0.1), at(0.2, fovy=20.0), at(0.3, fovy=20.0)]):
        before, after = camera.in_between(shots, 1), camera.in_between(shots, 2)
        assert math.isclose(before(0.5).target[0], 0.05) and before(1.6) == before(3.0) == shots[1]
        assert after(0.0) == after(1.4) == shots[2] and math.isclose(after(2.5).target[0], shots[2].target[0] + 0.05)
    assert camera.in_between([at(1.0)], 0)(0.0) == at(1.0) and camera.in_between([at(1.0)] * 3, 1)(0.7) == at(1.0)


def test_scene_markers_render_and_validate(tmp_path):
    import imageio.v2 as imageio

    clip = _make_clip(tmp_path / "m.dnrec", n_frames=3, dt=0.01)
    # overhead view onto the floor around (0, 0)
    cam = camera.CameraPose(target=(0.0, 0.0, 0.0), distance=3.5, yaw=-1.57, pitch=1.15)
    base_opt = renderer.RenderOptions(width=128, height=128, hud=False, camera_path=lambda fi, t: cam)
    base_png = renderer.snapshots(clip, str(tmp_path / "base"), frames=[0], opt=base_opt)[0]
    base_img = imageio.imread(base_png)[..., :3].astype(int)

    blue = (0.05, 0.25, 0.95)
    red = (0.95, 0.10, 0.10)
    green = (0.05, 0.85, 0.15)
    pts = np.array([[-0.8, -0.4, 0.05], [-0.4, -0.4, 0.05], [0.0, -0.4, 0.05]], dtype=np.float32)

    def mk(_fi):
        return [
            renderer.RingMarker(center=(0.0, 0.0), radius=0.65, width=0.08, color=blue, alpha=0.95),
            renderer.ArrowMarker(origin=(0.0, 0.0, 0.05), vector=(0.9, 0.0, 0.0), color=red, radius=0.05),
            renderer.TrailMarker(points=pts, color=green, radius=0.06, alpha=0.95, fade=True),
            renderer.SphereMarker(center=(0.0, 0.65, 0.15), radius=0.14, color=red),
            renderer.TriangleMarker(center=(-0.6, 0.5), direction=(1.0, 0.0), radius=0.18, color=blue),
        ]

    mk_opt = renderer.RenderOptions(width=128, height=128, hud=False, camera_path=lambda fi, t: cam, markers=mk)
    mk_png = renderer.snapshots(clip, str(tmp_path / "mk"), frames=[0], opt=mk_opt)[0]
    mk_img = imageio.imread(mk_png)[..., :3].astype(int)

    diff = np.abs(mk_img - base_img).max(axis=2)
    assert int((diff > 25).sum()) > 150
    # verify distinct colour families landed on the canvas
    assert int(((mk_img[..., 2] - mk_img[..., 0]) > 40).sum()) > 50   # blue ring + triangle
    assert int(((mk_img[..., 0] - mk_img[..., 2]) > 40).sum()) > 40   # red arrow + sphere
    assert int(((mk_img[..., 1] - mk_img[..., 0]) > 40).sum()) > 15   # green trail

    # fail-fast on invalid marker width or unsupported type
    bad_opt = renderer.RenderOptions(
        width=64, height=64, hud=False, camera_path=lambda fi, t: cam,
        markers=lambda _fi: [renderer.RingMarker(center=(0.0, 0.0), radius=0.3, width=0.3)],
    )
    with pytest.raises(AssertionError):
        renderer.snapshots(clip, str(tmp_path / "bad_ring"), frames=[0], opt=bad_opt)

    bad_type_opt = renderer.RenderOptions(
        width=64, height=64, hud=False, camera_path=lambda fi, t: cam,
        markers=lambda _fi: [object()],
    )
    with pytest.raises(TypeError):
        renderer.snapshots(clip, str(tmp_path / "bad_type"), frames=[0], opt=bad_type_opt)


def test_clean_resampled_mp4_and_grid_follow(tmp_path):
    clip = _make_clip(tmp_path / "run.dnrec", n_frames=100, dt=0.01, move_x=10.0)
    poses = clip.pose()[:, 0, :2]
    cam_path = camera.follow_path(poses, dt=clip.dt, target_z=0.6, yaw=-1.57, pitch=0.25, distance=3.2)

    # slice [20, 70) = 0.50 s at 100 Hz, resampled to 60 fps -> 30 frames
    seen_hooks = []

    def hook(img, fi, t_s):
        seen_hooks.append((fi, round(t_s, 3)))
        return img

    opt = renderer.RenderOptions(
        width=160,
        height=96,
        fps=60,
        hud=False,
        crf=20,
        preset="ultrafast",
        resample=True,
        start_frame=20,
        end_frame=70,
        grid_follow=True,
        camera_path=cam_path,
        frame_hook=hook,
    )
    sched = renderer.frame_schedule(clip, opt)
    assert len(sched) == 30
    assert sched[0] == 20 and sched[-1] <= 69

    out_mp4 = tmp_path / "clean.mp4"
    info = renderer.to_mp4(clip, out_mp4, opt)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert info["frames"] == 30 and info["fps"] == 60
    assert len(seen_hooks) == 30

    # camera_path must not combine with orbit or follow
    with pytest.raises(AssertionError, match="camera_path"):
        renderer.to_mp4(clip, tmp_path / "bad.mp4", renderer.RenderOptions(
            width=64, height=64, follow=True, camera_path=cam_path,
        ))


def test_grid_follow_keeps_grid_away_from_origin(tmp_path):
    import imageio.v2 as imageio

    clip = _make_clip(tmp_path / "far.dnrec", n_frames=2, dt=0.01, move_x=20.0)
    cam = camera.CameraPose(target=(20.0, 0.0, 0.0), distance=3.5, yaw=-1.57, pitch=1.0)
    off_png = renderer.snapshots(
        clip, str(tmp_path / "off"), frames=[1],
        opt=renderer.RenderOptions(width=128, height=128, hud=False, grid_follow=False, camera_path=lambda fi, t: cam),
    )[0]
    on_png = renderer.snapshots(
        clip, str(tmp_path / "on"), frames=[1],
        opt=renderer.RenderOptions(width=128, height=128, hud=False, grid_follow=True, camera_path=lambda fi, t: cam),
    )[0]
    off_img = imageio.imread(off_png)[..., :3].astype(int)
    on_img = imageio.imread(on_png)[..., :3].astype(int)
    # floor margin away from the central body: grid_follow=False fades to flat backdrop, True shows grid lines
    band = np.s_[:, :20, :]
    assert float(off_img[band].std()) < 0.5
    assert float(on_img[band].std()) > 1.5


def test_defaults_are_the_academic_look(tmp_path):
    """the default RenderOptions draw what the academic look draws with its options given by name"""
    import imageio.v2 as imageio

    clip = _make_clip(tmp_path / "pin.dnrec", n_frames=1, dt=0.01)
    opt_default = renderer.RenderOptions(width=64, height=64, hud=False, camera=(-1.57, 0.25, 3.0))
    opt_explicit = renderer.RenderOptions(
        width=64, height=64, hud=False, camera=(-1.57, 0.25, 3.0),
        look="academic", grid_follow=False, markers=None, camera_path=None,
    )
    img_a = imageio.imread(renderer.snapshots(clip, str(tmp_path / "a"), frames=[0], opt=opt_default)[0])[..., :3]
    img_b = imageio.imread(renderer.snapshots(clip, str(tmp_path / "b"), frames=[0], opt=opt_explicit)[0])[..., :3]
    assert np.array_equal(img_a, img_b)


def test_frustum_and_quad_meshes():
    v, n, idx = meshes.frustum(radius_bottom=0.5, radius_top=0.2, seg=16)
    assert math.isclose(float(v[:, 2].min()), 0.0, abs_tol=1e-6)
    assert math.isclose(float(v[:, 2].max()), 1.0, abs_tol=1e-6)
    assert idx.size > 0
    v0, _, _ = meshes.frustum(radius_bottom=0.5, radius_top=0.0, seg=16)
    assert math.isclose(float(v0[:, 2].max()), 1.0, abs_tol=1e-6)
    with pytest.raises(AssertionError):
        meshes.frustum(radius_bottom=0.0, radius_top=0.1)
    qv, quv, qidx = meshes.unit_quad()
    assert qv.shape == (4, 3) and quv.shape == (4, 2) and qidx.size == 6


def test_prop_markers_render_and_validate(tmp_path):
    import imageio.v2 as imageio

    clip = _make_clip(tmp_path / "props.dnrec", n_frames=2, dt=0.01)
    cam = camera.CameraPose(target=(0.0, 0.0, 0.4), distance=4.2, yaw=-1.57, pitch=0.35)
    base_png = renderer.snapshots(
        clip, str(tmp_path / "base"), frames=[0],
        opt=renderer.RenderOptions(width=128, height=128, hud=False, camera_path=lambda fi, t: cam),
    )[0]
    base_img = imageio.imread(base_png)[..., :3].astype(int)

    # vertical textured panel facing -y (toward camera at yaw=-pi/2): +90 deg around x
    q_face = (math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0)
    tex = np.zeros((16, 32, 3), dtype=np.uint8)
    tex[:, :, 1] = 220  # bright green textured panel
    segs = np.array([
        [[-1.0, 0.0, 0.05], [1.0, 0.0, 0.05]],
        [[-1.0, 0.3, 0.05], [1.0, 0.3, 0.05]],
    ], dtype=np.float32)

    def mk(_fi):
        return [
            renderer.BoxMarker(center=(-0.9, 0.0, 0.25), size=(0.15, 0.15, 0.25), color=(0.10, 0.20, 0.92)),
            renderer.CylinderMarker(a=(0.9, 0.0, 0.0), b=(0.9, 0.0, 0.7), radius=0.07, color=(0.92, 0.12, 0.12)),
            renderer.ConeMarker(base=(0.45, -0.4, 0.0), radius_bottom=0.20, radius_top=0.05, height=0.55, color=(0.95, 0.45, 0.05)),
            renderer.LineSetMarker(segments=segs, radius=0.03, color=(0.15, 0.15, 0.20)),
            renderer.QuadMarker(center=(0.0, 0.8, 0.55), size=(1.2, 0.45), image=tex, quat=q_face),
        ]

    mk_png = renderer.snapshots(
        clip, str(tmp_path / "mk"), frames=[0],
        opt=renderer.RenderOptions(width=128, height=128, hud=False, camera_path=lambda fi, t: cam, markers=mk),
    )[0]
    mk_img = imageio.imread(mk_png)[..., :3].astype(int)
    diff = np.abs(mk_img - base_img).max(axis=2)
    assert int((diff > 25).sum()) > 250
    assert int(((mk_img[..., 2] - mk_img[..., 0]) > 40).sum()) > 25   # blue box
    assert int(((mk_img[..., 0] - mk_img[..., 2]) > 40).sum()) > 35   # red cylinder + orange cone
    assert int(((mk_img[..., 1] - mk_img[..., 0]) > 50).sum()) > 60   # green textured quad

    with pytest.raises(AssertionError):
        renderer.snapshots(
            clip, str(tmp_path / "bad_box"), frames=[0],
            opt=renderer.RenderOptions(
                width=64, height=64, hud=False, camera_path=lambda fi, t: cam,
                markers=lambda _fi: [renderer.BoxMarker(center=(0, 0, 0), size=(0.0, 0.1, 0.1))],
            ),
        )
    with pytest.raises(AssertionError):
        renderer.snapshots(
            clip, str(tmp_path / "bad_cone"), frames=[0],
            opt=renderer.RenderOptions(
                width=64, height=64, hud=False, camera_path=lambda fi, t: cam,
                markers=lambda _fi: [renderer.ConeMarker(base=(0, 0, 0), radius_bottom=0.2, radius_top=0.0, height=0.0)],
            ),
        )


def test_quad_texture_cache_lru_bounded(tmp_path):
    """Per-frame changing QuadMarker images evict old GPU textures via LRU instead of leaking."""
    import moderngl
    from diffneusim.viz.camera import OrbitCamera
    from diffneusim.viz.render import QuadMarker, Scene

    clip = _make_clip(tmp_path / "lru.dnrec", n_frames=1, dt=0.01)
    ctx = moderngl.create_standalone_context()
    try:
        scene = Scene(ctx, clip)
        fbo = ctx.simple_framebuffer((64, 64))
        fbo.use()
        cam = OrbitCamera(target=np.array([0.0, 0.0, 0.4], np.float32), distance=3.0, yaw=-1.57, pitch=0.25)
        view, proj, eye = cam.view(), cam.proj(1.0), cam.eye()
        q_face = (math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0)

        n_frames = scene._tex_cache_max * 3 + 5
        for i in range(n_frames):
            img = np.zeros((16, 16, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 7) % 256
            img[:, :, 1] = (i * 13 + 3) % 256
            img[:, :, 2] = (i * 29 + 11) % 256
            scene.render(0, view, proj, eye)
            scene.draw_markers([QuadMarker(center=(0.0, 0.5, 0.4), size=(1.0, 0.6), image=img, quat=q_face)], view, proj)
            assert len(scene._tex_cache) <= scene._tex_cache_max

        assert len(scene._tex_cache) == scene._tex_cache_max
        # Reusing the most recent image hits the cache without growing it.
        prev_tex = next(reversed(scene._tex_cache.values()))
        scene.draw_markers([QuadMarker(center=(0.0, 0.5, 0.4), size=(1.0, 0.6), image=img, quat=q_face)], view, proj)
        assert len(scene._tex_cache) == scene._tex_cache_max
        assert next(reversed(scene._tex_cache.values())) is prev_tex
        fbo.release()
    finally:
        ctx.release()


def test_quad_texture_cache_single_frame_over_cap_evicts_and_releases(tmp_path):
    """One draw_markers call with >16 distinct opaque and translucent quads evicts and releases each evicted texture once."""
    import moderngl
    from diffneusim.viz.camera import OrbitCamera
    from diffneusim.viz.render import QuadMarker, Scene

    clip = _make_clip(tmp_path / "lru_one_frame.dnrec", n_frames=1, dt=0.01)
    ctx = moderngl.create_standalone_context()
    created = []

    class _TexSpy:
        def __init__(self, real):
            self._real = real
            self.release_calls = 0

        def use(self, location=0):
            return self._real.use(location=location)

        def release(self):
            self.release_calls += 1
            return self._real.release()

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __setattr__(self, name, value):
            if name in ("_real", "release_calls"):
                object.__setattr__(self, name, value)
            else:
                setattr(self._real, name, value)

    class _CtxProxy:
        def __init__(self, real):
            self._real = real

        def texture(self, *args, **kwargs):
            spy = _TexSpy(self._real.texture(*args, **kwargs))
            created.append(spy)
            return spy

        def __getattr__(self, name):
            return getattr(self._real, name)

    try:
        scene = Scene(ctx, clip)
        scene.ctx = _CtxProxy(ctx)
        fbo = ctx.simple_framebuffer((64, 64))
        fbo.use()
        cam = OrbitCamera(target=np.array([0.0, 0.0, 0.4], np.float32), distance=3.0, yaw=-1.57, pitch=0.25)
        view, proj, eye = cam.view(), cam.proj(1.0), cam.eye()
        q_face = (math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0)

        n_quads = scene._tex_cache_max + 6  # 22 distinct quads: 13 opaque + 9 translucent
        markers = []
        for i in range(n_quads):
            img = np.zeros((12, 12, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 11 + 5) % 256
            img[:, :, 1] = (i * 17 + 9) % 256
            img[:, :, 2] = (i * 23 + 13) % 256
            alpha = 1.0 if i < 13 else 0.55
            markers.append(QuadMarker(center=(-1.0 + 0.1 * i, 0.6, 0.4), size=(0.3, 0.3), image=img, quat=q_face, alpha=alpha))

        scene.render(0, view, proj, eye)
        scene.draw_markers(markers, view, proj)

        assert len(created) == n_quads
        assert len(scene._tex_cache) == scene._tex_cache_max
        live = set(scene._tex_cache.values())
        evicted = [t for t in created if t not in live]
        assert len(evicted) == n_quads - scene._tex_cache_max
        assert all(t.release_calls == 1 for t in evicted)
        assert all(t.release_calls == 0 for t in live)
        fbo.release()
    finally:
        ctx.release()


def test_multi_clip_scene_render_tint_and_shadows(tmp_path):
    """Multiple DnRec trajectories render in one Scene with shared shadows, per-character tint, and multiple balls."""
    import imageio.v2 as imageio

    clip_a = _make_clip(tmp_path / "a.dnrec", n_frames=3, dt=0.01, move_x=0.0)
    clip_b = _make_clip(tmp_path / "b.dnrec", n_frames=3, dt=0.01, move_x=0.0)
    # Place bodies symmetrically at x=-0.9 (clip_a via offset on clip_b) and x=+0.9 with a steep camera onto floor
    cam = camera.CameraPose(target=(0.6, 0.0, 0.3), distance=4.2, yaw=-1.57, pitch=0.72)

    solo_png = renderer.snapshots(
        clip_a, str(tmp_path / "solo"), frames=[0],
        opt=renderer.RenderOptions(width=160, height=120, hud=False, shadow=True, camera_path=lambda fi, t: cam),
    )[0]
    solo_img = imageio.imread(solo_png)[..., :3].astype(int)

    extra = renderer.ExtraClip(clip=clip_b, offset=(1.2, 0.0, 0.0), yaw=0.4, tint=(0.15, 0.35, 0.98))
    balls = lambda _fi: [
        renderer.SphereMarker(center=(0.3, -0.5, 0.11), radius=0.11, color=(0.95, 0.10, 0.10)),
        renderer.SphereMarker(center=(0.9, -0.5, 0.11), radius=0.11, color=(0.10, 0.85, 0.20)),
    ]
    duo_sh_png = renderer.snapshots(
        clip_a, str(tmp_path / "duo_sh"), frames=[0],
        opt=renderer.RenderOptions(
            width=160, height=120, hud=False, shadow=True,
            camera_path=lambda fi, t: cam, extra_clips=[extra], markers=balls,
        ),
    )[0]
    duo_nosh_png = renderer.snapshots(
        clip_a, str(tmp_path / "duo_nosh"), frames=[0],
        opt=renderer.RenderOptions(
            width=160, height=120, hud=False, shadow=False,
            camera_path=lambda fi, t: cam, extra_clips=[extra], markers=balls,
        ),
    )[0]
    duo_sh = imageio.imread(duo_sh_png)[..., :3].astype(int)
    duo_nosh = imageio.imread(duo_nosh_png)[..., :3].astype(int)

    # Second body + two balls visibly added in right half and lower centre
    assert int((np.abs(duo_sh - solo_img).max(axis=2) > 25).sum()) > 120
    # Blue tint on second body (right half of image)
    right = duo_sh[:, 80:, :]
    assert int(((right[..., 2] - right[..., 0]) > 35).sum()) > 30
    # Shared shadow map casts shadows from BOTH bodies (left half and right half darken under shadow=True)
    sh_diff = (duo_nosh - duo_sh).max(axis=2)
    assert int((sh_diff[:, :80] > 8).sum()) > 15
    assert int((sh_diff[:, 80:] > 8).sum()) > 15
    # Two distinct balls rendered via markers
    assert int(((duo_sh[..., 0] - duo_sh[..., 2]) > 45).sum()) > 15
    assert int(((duo_sh[..., 1] - duo_sh[..., 0]) > 45).sum()) > 15

    # Fail-fast on invalid tint
    with pytest.raises(AssertionError):
        renderer.snapshots(
            clip_a, str(tmp_path / "bad_tint"), frames=[0],
            opt=renderer.RenderOptions(
                width=64, height=64, hud=False, camera_path=lambda fi, t: cam,
                extra_clips=[renderer.ExtraClip(clip=clip_b, tint=(1.5, 0.2, 0.2))],
            ),
        )
