"""THE single renderer. Every render (mp4 / stills / interactive) goes through this module.

There is exactly one renderer: a rendering feature is added or changed here, never as a new render path, a
script-local `Scene`, or a script-local camera/muscle policy. `to_mp4.py` and the viewer's headless shot are thin
wrappers over the functions here, so the same clip renders the same way from each.

Layering:
  - `render.py::Scene` is the low-level drawing engine (geoms, muscles, contacts, shadows). Unchanged.
  - THIS module owns the *policy*: consistent muscle-mode / camera / fps / geom-group / overlay defaults,
    applied in one place so output is consistent without remembering flags.
  - Producing a `.dnrec` is the other half of the pipeline and lives in the producer path
    (`rl_env_render.py` builders + `dnrec_io.py::write_dnrec`), which stamps the
    `lce_source` provenance this module reads. New producers must call `dnrec_io.write_dnrec`, never
    hand-roll their own writer.

The muscle="auto" policy (single source of truth):
    muscle channel present (mtu_poly / mtu_path)          -> "mtu" (fusiform belly/tendon split; a
                                                              no-tendon clip just draws belly = whole path)
    no muscle channel                                      -> "off"
Explicit modes: "mtu" (smooth fusiform tube) | "capsule" (chunky capsule chain) | "off".
Analysis/training consumers must NOT treat a render_default_l_opt clip as simulator fiber state; they
assert `renderer.lce_source(clip) == "sim"` (or read the header directly) before using l_ce physically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import importlib.util

import numpy as np
assert importlib.util.find_spec("moderngl"), 'the renderer needs the viz extra: pip install "diffneusim[viz]"'
import moderngl

from diffneusim.viz import render
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.render import Scene, MUSCLE_RENDER_MODES
from diffneusim.viz.camera import make_scene_camera, OrbitCamera
from diffneusim.viz.dnrec_io import SELFCOL_RENDER_GROUP, selfcol_shown


# ------------------------------------------------------------------ options
class _RecordBackground(tuple):
    """RenderOptions.background left unset: the record's skybox, else the look's own backdrop (still a colour a caller can clear with)."""


@dataclass
class RenderOptions:
    """All render knobs, with defaults that guarantee a consistent, correct result."""
    muscle: str = "auto"                 # "auto" | off | mtu | capsule  (auto policy in module doc)
    geom_groups: Optional[Sequence[int]] = None  # None -> clip header default, minus the self-collider (dnrec_io.selfcol_shown)
    camera: Union[str, Sequence[float]] = "auto"  # "auto" (per-scene preset + bbox fit) | (yaw,pitch,dist[,z_lift])
    orbit: bool = False                  # sweep camera yaw across the clip
    follow: bool = False                 # track subject centroid each frame (long translations)
    shadow: bool = True
    contact: Union[str, bool] = "auto"   # "auto" (on iff contact channel present) | True | False
    trail: Union[str, bool] = "auto"
    width: int = 1280
    height: int = 720
    hud: bool = True                     # False -> clean hero frame (no caption/gizmo overlay)
    fps: Optional[int] = None            # None -> round(1/dt) = realtime (never a fixed 60 default)
    samples: int = 4
    dist_scale: float = 1.0              # extra zoom multiplier on the resolved distance
    fovy: Optional[float] = None         # vertical FOV deg; None -> camera default. Small fovy +
                                         # large dist = a TELEPHOTO framing, which a geometry figure
                                         # needs: at 45 deg a rod pointing at the lens fans across the
                                         # frame and an angle cannot be read off the image.
    background: tuple = _RecordBackground((1.0, 1.0, 1.0, 1.0))   # (r, g, b[, a]) for one flat backdrop; unset: render.py's skybox
    look: str = "paper"                  # "paper" (white page, light floor, soft shadows) | "studio" (the dark backdrop): render.RENDER_LOOKS


# ---------------------------------------------------------------- policies
def lce_source(clip: DnRec) -> Optional[str]:
    """Header provenance of the activation l_ce slot: "sim" | "render_default_l_opt" | None.
    Consumers needing physical MTU state must assert this == "sim"."""
    return clip.header.get("lce_source")


def resolve_muscle_mode(clip: DnRec, requested: str = "auto") -> str:
    """Single source of truth for muscle display (see module docstring for the auto policy)."""
    if requested != "auto":
        assert requested in MUSCLE_RENDER_MODES, (requested, MUSCLE_RENDER_MODES)
        return requested
    has_poly = clip.has_channel("mtu_poly") and clip.channels["mtu_poly"].count > 0
    has_path = clip.has_channel("mtu_path") and clip.channels["mtu_path"].count > 0
    if not (has_poly or has_path):
        return "off"
    return "mtu"          # the fusiform split handles no-tendon clips (belly spans the whole path)


def resolve_fps(clip: DnRec, opt: RenderOptions) -> int:
    if opt.fps:
        return int(opt.fps)
    return max(1, int(round(1.0 / clip.dt))) if clip.dt > 0 else 60


def resolve_camera(clip: DnRec, opt: RenderOptions) -> OrbitCamera:
    """One camera policy: per-scene preset + whole-clip bbox fit (`make_scene_camera`), optionally
    overridden by an explicit (yaw,pitch,dist[,z_lift]) tuple. Used identically by every entry point,
    so a still matches the mp4 matches the interactive window."""
    cam = make_scene_camera(clip)
    if isinstance(opt.camera, (tuple, list)):
        cam.yaw = float(opt.camera[0])
        cam.pitch = float(opt.camera[1])
        cam.distance = float(opt.camera[2])
        if len(opt.camera) == 6:                         # an absolute look-at target (x, y, z): one fixed frame for several clips
            cam.target[:] = [float(x) for x in opt.camera[3:6]]
        elif len(opt.camera) > 3:
            cam.target[2] += float(opt.camera[3])
    if opt.dist_scale != 1.0:
        cam.distance *= float(opt.dist_scale)
    if opt.fovy is not None:
        f = float(opt.fovy)
        assert 1.0 < f < 170.0, f
        cam.fovy = f
    return cam


# ------------------------------------------------------------------- scene
def make_scene(ctx, clip: DnRec, opt: Optional[RenderOptions] = None) -> Scene:
    """Build a `render.Scene` with the single consistent default policy applied. Every entry point
    (mp4/stills/interactive) uses this so muscle/geom-group/overlay defaults are identical."""
    opt = opt or RenderOptions()
    scene = Scene(ctx, clip, look=opt.look)
    scene.set_muscle_mode(resolve_muscle_mode(clip, opt.muscle))
    if opt.geom_groups is not None:
        scene.set_enabled_geom_groups([int(g) for g in opt.geom_groups])
    elif not selfcol_shown():
        # a clip written before the self-collider went hidden-by-default lists its group in the header default
        scene.set_enabled_geom_groups(sorted(set(scene.enabled_geom_groups) - {SELFCOL_RENDER_GROUP}))
    scene.show_shadow = bool(opt.shadow)
    if not isinstance(opt.background, _RecordBackground):
        scene.set_skybox(opt.background[:3], opt.background[:3])
    if opt.contact != "auto":
        scene.show_contact = bool(opt.contact) and clip.has_channel("contact")
    if opt.trail != "auto":
        scene.show_trail = bool(opt.trail) and clip.has_channel("com")
    return scene


# --------------------------------------------------------------- offscreen
def _make_fbos(ctx, w: int, h: int, samples: int):
    samples = samples if samples in (0, 2, 4, 8) else 4
    color_ms = ctx.renderbuffer((w, h), samples=samples)
    depth_ms = ctx.depth_renderbuffer((w, h), samples=samples)
    fbo_ms = ctx.framebuffer(color_attachments=[color_ms], depth_attachment=depth_ms)
    color = ctx.renderbuffer((w, h))
    fbo = ctx.framebuffer(color_attachments=[color])
    return fbo_ms, fbo


def _render_frame(ctx, fbo_ms, fbo, scene, cam, proj, w, h, fi, bg):
    fbo_ms.use()
    ctx.clear(*bg)
    view = cam.view()
    scene.render(fi, view, proj, cam.eye())
    if scene.show_hud:
        scene.draw_hud(w, h, fi, view, proj)
    ctx.copy_framebuffer(fbo, fbo_ms)                    # resolve MSAA -> single-sample
    data = fbo.read(components=3, alignment=1)
    img = np.flipud(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3))   # GL bottom-left -> top-left
    if scene.paper:
        img = _paper_crease(img, _paper_depth(ctx, scene, cam, proj, w, h, fi, bg), float(np.linalg.norm(cam.eye() - cam.target)), h)
    return img


def _paper_depth(ctx, scene, cam, proj, w, h, fi, bg):
    """The body's eye depth in metres per pixel, top row first: one more render into a single-sample target, since the MSAA depth buffer cannot be read."""
    if not hasattr(scene, "_paper_depth_fbo"):
        scene._paper_depth_tex = ctx.depth_texture((w, h))
        scene._paper_depth_fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h))], depth_attachment=scene._paper_depth_tex)
    scene._paper_depth_fbo.use()
    ctx.clear(*bg)
    ground, scene.ground = scene.ground, None             # the body alone: the crease shading never touches the floor
    # nor the world body's static geoms (terrain boxes). A surface that runs past the depth cap (dist + 0.7 m) creases along
    # that iso-depth line, the reason the floor is left out: on the stairs it drew a dark line across every tread and the landing
    world = [g for g in scene.geoms if g["body"] == 0]
    groups = [g["group"] for g in world]
    for g in world:
        g["group"] = -1                                    # (never an enabled group)
    scene.render(fi, cam.view(), proj, cam.eye())
    for g, grp in zip(world, groups):
        g["group"] = grp
    scene.ground = ground
    d = np.frombuffer(scene._paper_depth_tex.read(alignment=1), dtype="f4").reshape(h, w)
    z = proj[2, 3] / (proj[2, 2] + (2.0 * d - 1.0))       # ndc = -P22 - P23 / z_eye with z_eye < 0, so the distance in front of the eye is P23 / (P22 + ndc)
    assert z.min() > 0.0, z.min()
    return np.flipud(z)


def _box(a, r):
    """Mean over (2r + 1) x (2r + 1), the edges clamped."""
    for ax in (0, 1):
        c = np.cumsum(np.concatenate([np.take(a, [0] * (r + 1), axis=ax), a, np.take(a, [-1] * r, axis=ax)], axis=ax), axis=ax)
        n = a.shape[ax]
        a = (np.take(c, np.arange(2 * r + 1, n + 2 * r + 1), axis=ax) - np.take(c, np.arange(0, n), axis=ax)) / (2 * r + 1)
    return a


def _paper_crease(img, z, dist, h):
    """Depth unsharp masking (Luft, Colditz, Deussen 2006): a pixel darkens where its neighbours lie in front of it, at two radii, so ribs, spine, pelvis and joints separate.
    The depth is capped behind the body, so the page around it stays clean; a gap above 0.30 m is not a crease."""
    lim = dist + 0.7
    zc = np.minimum(z, lim)
    occ = np.zeros_like(zc)
    for frac, weight in ((0.006, 0.6), (0.018, 0.4)):
        r = max(1, round(frac * h))
        d = zc - _box(_box(zc, r), r)
        occ += weight * np.clip(d / 0.03, 0.0, 1.0) * np.clip((0.30 - d) / 0.15, 0.0, 1.0)
    shade = _box(1.0 - render.PAPER_CREASE * occ * (z < lim), 1)
    return np.clip(img * shade[..., None], 0, 255).astype(np.uint8)


def _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, n, opt):
    if opt.orbit:
        cam.yaw = base_yaw + 1.2 * (fi / max(1, n - 1))
    if opt.follow and pose_ch is not None:
        cam.target[0] = float(pose_ch[fi][:, 0].mean())
        cam.target[1] = float(pose_ch[fi][:, 1].mean())


def _open(src) -> DnRec:
    return src if isinstance(src, DnRec) else DnRec(str(src))


def _setup_offscreen(clip, opt):
    ctx = moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    fbo_ms, fbo = _make_fbos(ctx, opt.width, opt.height, opt.samples)
    scene = make_scene(ctx, clip, opt)
    scene.show_hud = opt.hud                              # clean hero frame when hud=False
    scene.show_gizmo = opt.hud
    cam = resolve_camera(clip, opt)
    pose_ch = clip.channel("pose") if opt.follow else None
    if opt.follow:                                       # frame the subject (~4 m box), not the path bbox
        assert not (isinstance(opt.camera, (tuple, list)) and len(opt.camera) == 6), "an absolute camera target does not combine with --follow"
        cam.distance = 4.0 * float(opt.dist_scale)       # the override replaced resolve_camera's scaled distance
        # the look-at height: 0.6 m, raised by an explicit camera's z_lift (yaw,pitch,dist,z_lift) when one is given
        # (a level side view at a jump's apex height); without a z_lift, unchanged
        cam.target[2] = 0.6 + (float(opt.camera[3]) if isinstance(opt.camera, (tuple, list)) and len(opt.camera) > 3 else 0.0)
    proj = cam.proj(opt.width / opt.height)
    return ctx, fbo_ms, fbo, scene, cam, pose_ch, proj


def to_mp4(src, out_path, opt: Optional[RenderOptions] = None) -> dict:
    """Render a `.dnrec` to mp4. Consistent defaults; fps defaults to realtime (round(1/dt))."""
    opt = opt or RenderOptions()
    clip = _open(src)
    ctx, fbo_ms, fbo, scene, cam, pose_ch, proj = _setup_offscreen(clip, opt)
    base_yaw = cam.yaw
    fps = resolve_fps(clip, opt)
    import imageio.v2 as imageio
    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8, macro_block_size=None)
    try:
        for fi in range(clip.n_frames):
            _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, clip.n_frames, opt)
            writer.append_data(_render_frame(ctx, fbo_ms, fbo, scene, cam, proj,
                                             opt.width, opt.height, fi, opt.background))
    finally:
        writer.close()
    return dict(out=str(out_path), frames=clip.n_frames, fps=fps,
                muscle=scene.muscle_mode, lce_source=lce_source(clip))


def snapshots(src, out_prefix, frames: Optional[Sequence[int]] = None,
              opt: Optional[RenderOptions] = None) -> list:
    """Render selected frames of a `.dnrec` to PNG stills. Same camera/muscle policy as `to_mp4`,
    so a still matches the mp4 framing (no more fixed-vs-preset mismatch)."""
    opt = opt or RenderOptions()
    clip = _open(src)
    ctx, fbo_ms, fbo, scene, cam, pose_ch, proj = _setup_offscreen(clip, opt)
    base_yaw = cam.yaw
    if frames is None:
        n = clip.n_frames
        frames = [0, n // 3, 2 * n // 3, n - 1]
    import imageio.v2 as imageio
    written = []
    for fi in frames:
        fi = max(0, min(clip.n_frames - 1, int(fi)))
        _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, clip.n_frames, opt)
        img = _render_frame(ctx, fbo_ms, fbo, scene, cam, proj, opt.width, opt.height, fi, opt.background)
        path = f"{out_prefix}_f{fi:04d}.png"
        imageio.imwrite(path, img)
        written.append(path)
    return written
