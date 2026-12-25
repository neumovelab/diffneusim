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

from collections import deque
import copy
from dataclasses import dataclass, replace
import queue
import threading
from typing import Callable, Iterator, Optional, Sequence, Union

import importlib.util

import numpy as np
assert importlib.util.find_spec("moderngl"), 'the renderer needs the viz extra: pip install "diffneusim[viz]"'
import moderngl

from diffneusim.viz import looks, render
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.render import (
    Scene, MUSCLE_RENDER_MODES, ExtraClip,
    RingMarker, ArrowMarker, TrailMarker, SphereMarker, TriangleMarker,
    BoxMarker, CylinderMarker, ConeMarker, LineSetMarker, QuadMarker, SceneMarker, recorded_groups,
)
from diffneusim.viz.camera import make_scene_camera, OrbitCamera, CameraPose, follow_path, in_between, keyframe_path
from diffneusim.viz.dnrec_io import SELFCOL_RENDER_GROUP, selfcol_shown


# ------------------------------------------------------------------ options
FILM_SUBFRAMES, FILM_MOST = 16, 64       # RenderOptions.subframes left unset, in films and stills: so many, and up to so many where something goes far across the picture
LOW_PITCH = 0.08                         # the realistic look's automatic camera [rad]: low enough for the horizon, since the place is part of the picture


class _RecordBackground(tuple):
    """RenderOptions.background left unset: the record's skybox, else the look's own backdrop (still a colour a caller can clear with)."""


@dataclass
class RenderOptions:
    """All render knobs, with defaults that guarantee a consistent, correct result."""
    muscle: str = "auto"                 # "auto" | off | mtu | capsule  (auto policy in module doc)
    geom_groups: Optional[Sequence[int]] = None  # None -> clip header default, minus the self-collider (dnrec_io.selfcol_shown)
    camera: Union[str, Sequence[float]] = "auto"  # "auto" (per-scene preset + bbox fit, from low down in the realistic look) | (yaw,pitch,dist[,z_lift])
    orbit: bool = False                  # sweep camera yaw across the clip
    follow: bool = False                 # track subject centroid each frame (long translations)
    shadow: bool = True
    contact: Union[str, bool] = "auto"   # "auto" (on iff contact channel present; off in the realistic look) | True | False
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
    look: str = "academic"               # "academic" (white page, light floor, soft shadows) | "studio" (the dark backdrop) | "realistic" (physically based light in `place`): looks.LOOKS
    # the realistic look's own options (looks.py has them for the command line)
    place: str = "studio"                # its surroundings and ground: a name in places.PLACES, or the path of a 360-degree photo (.hdr, .exr)
    place_yaw: Optional[float] = None    # its azimuth [rad], which turns the light with it; None: along the first picture's line of sight, so the body is lit well there
    place_at: Optional[Sequence[float]] = None  # where its court, pitch or track lies in the world: (x, y) of the middle [m], or (x, y, azimuth of the length [rad]); None: about the clip, the track along the x axis
    # renders averaged into each picture, for smooth edges and shadows and the two below; None: 16 in films and stills, up to 64 where something goes far
    # across the picture meanwhile, and 1 in the window
    subframes: Optional[int] = None
    shutter: float = 0.01                # its exposure time [s]: with subframes > 1, what passes the camera meanwhile smears, the more the faster and nearer it is; 0 freezes all
    aperture: float = 0.005              # its lens radius [m]: with subframes > 1, what is nearer or farther than the bodies blurs; 0 keeps all sharp
    skin: str = "off"                    # its skin and clothes over a full-body model: "off" | "human" (a dressed person) | "half" (the side toward the camera stays open) | "glass" (a clear shell)
    clothes: Optional[str] = None        # what "human" and "half" wear: a clothes file, shirt and shorts solved for this record (tools/clothes); None: they follow the bones
    skin_picture: Optional[str] = None   # a picture of your own for that person's skin, laid out for MakeHuman's base mesh (tools/humanskin/skin_picture.py); None: a computed skin
    glasses: bool = True                 # the dressed person wears sunglasses, which hide eyes that look at nothing
    wipe: Union[float, Sequence[float], Callable[[int], float], None] = None  # another skin mode, `wipe_skin`, left of a thin line at this share of the picture's width; (from, to): two clip times [s], between which the line runs across; or frame -> share
    wipe_skin: str = "off"               # "off" (bones and muscles) | "glass" | "human"
    # camera_path(fi, time_s) receives clip time (fi * clip.dt), not output video time (MuJoCo mjvCamera analogue). The realistic look asks it for
    # the frames beside a picture's as well: while the shutter is open the camera goes evenly from frame to frame, as the bodies do.
    camera_path: Optional[Callable[[int, float], CameraPose]] = None
    markers: Optional[Callable[[int], Sequence[SceneMarker]]] = None  # per-frame 3D markers (MuJoCo mjvScene user geoms)
    # frame_hook(image, fi, time_s) returns the RGB picture to write in the rendered one's place, on the caller's own array if it likes. It runs right
    # after its frame is drawn, before the next frame's camera_path and markers.
    frame_hook: Optional[Callable[[np.ndarray, int, float], np.ndarray]] = None
    crf: Optional[int] = None            # H.264 CRF (yuv420p + faststart, no size cap); None keeps legacy quality=8
    preset: str = "medium"               # x264 preset used when crf is set
    resample: bool = False               # True -> sample clip frames at t = k / fps for realtime export at target fps
    start_frame: int = 0                 # first clip frame (inclusive) for to_mp4
    end_frame: Optional[int] = None      # last clip frame (exclusive) for to_mp4; None -> clip.n_frames
    grid_follow: bool = False            # True -> centre floor grid fade on cam.target[:2] each frame
    backend: Optional[str] = None        # optional moderngl standalone context backend (e.g. "egl")
    tint: Optional[tuple[float, float, float]] = None  # optional RGB tint multiplier in [0, 1] on primary clip
    extra_clips: Optional[Sequence[ExtraClip]] = None  # additional recorded bodies rendered in the same Scene

    def __post_init__(self):
        self.look = looks.look_name(self.look)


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


def frame_schedule(clip: DnRec, opt: RenderOptions) -> list[int]:
    """Clip frame indices to export for [start_frame, end_frame), resampled to opt.fps when opt.resample is True."""
    a = int(opt.start_frame)
    b = clip.n_frames if opt.end_frame is None else int(opt.end_frame)
    assert 0 <= a < b <= clip.n_frames, f"invalid frame range [{a}, {b}) for clip of {clip.n_frames} frames"
    if opt.resample and clip.dt > 0:
        fps = resolve_fps(clip, opt)
        dur = (b - a) * float(clip.dt)
        n_out = max(1, int(round(dur * fps)))
        return [min(b - 1, a + int(round(k / (fps * float(clip.dt))))) for k in range(n_out)]
    return list(range(a, b))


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
    elif opt.look == "realistic":
        cam.pitch = min(cam.pitch, LOW_PITCH)
    if opt.dist_scale != 1.0:
        cam.distance *= float(opt.dist_scale)
    if opt.fovy is not None:
        f = float(opt.fovy)
        assert 1.0 < f < 170.0, f
        cam.fovy = f
    return cam


# ------------------------------------------------------------------- scene
def default_geom_groups(clip: DnRec, look: str) -> list[int]:
    """The geom groups a picture starts with unless the caller names some: those the record's header lists, but not its self-collision shapes
    (dnrec_io.selfcol_shown). The realistic look is a picture of the body and of the things about it: there, any other group of nothing but collision shapes waits
    for its switch, too."""
    groups = recorded_groups(clip)
    if not selfcol_shown():                                                # a clip written before the self-collider went hidden-by-default lists its group in the header
        groups = groups - {SELFCOL_RENDER_GROUP} or {0}
    if look == "realistic":
        plain = lambda free: {int(g.get("group", 0)) for b in clip.bodies if bool(b.get("free")) == free for g in b.get("geoms", []) if not g.get("collider")}
        groups = groups & (plain(False) | plain(True)) or groups if plain(False) else groups                 # a body of collision shapes alone is drawn as that
    return sorted(groups)


def make_scene(ctx, clip: DnRec, opt: Optional[RenderOptions] = None, film: bool = False) -> Scene:
    """Build a `render.Scene` with the single consistent default policy applied. Every entry point
    (mp4/stills/interactive) uses this so muscle/geom-group/overlay defaults are identical. `film`: for finished
    pictures, not for a window that has to keep up."""
    opt = opt or RenderOptions()
    scene = Scene(ctx, clip, look=opt.look, place=opt.place, subframes=opt.subframes if opt.subframes is not None else FILM_SUBFRAMES if film else 1)
    if scene.realistic is not None:
        scene.realistic.shutter, scene.realistic.aperture = float(opt.shutter), float(opt.aperture)
        scene.realistic.most = FILM_MOST if film and opt.subframes is None else 0
        scene.realistic.lay(opt.place_yaw, opt.place_at)
    scene.set_muscle_mode(resolve_muscle_mode(clip, opt.muscle))
    scene.set_enabled_geom_groups(default_geom_groups(clip, opt.look) if opt.geom_groups is None else opt.geom_groups)
    if opt.clothes is not None:
        scene.set_clothes(opt.clothes)
    if opt.skin_picture is not None:
        scene.set_skin_picture(opt.skin_picture)
    scene.set_skin(opt.skin)
    scene.glasses = bool(opt.glasses)
    scene.show_shadow = bool(opt.shadow)
    if not isinstance(opt.background, _RecordBackground):
        scene.set_skybox(opt.background[:3], opt.background[:3])
    if opt.contact != "auto" or scene.realistic is not None:               # there, the arrows and the trail wait for their switch as well
        scene.show_contact = opt.contact != "auto" and bool(opt.contact) and clip.has_channel("contact")
    if opt.trail != "auto" or scene.realistic is not None:
        scene.show_trail = opt.trail != "auto" and bool(opt.trail) and clip.has_channel("com")
    if opt.tint is not None:
        scene.set_tint(opt.tint)
    if opt.extra_clips:
        for ec in opt.extra_clips:
            assert isinstance(ec, ExtraClip), f"extra_clips entries must be ExtraClip, got {type(ec).__name__}"
            if ec.geom_groups is None:
                eclip = _open(ec.clip)
                ec = replace(ec, clip=eclip, geom_groups=default_geom_groups(eclip, opt.look))
            scene.add_clip(ec)
    if opt.wipe is not None:
        scene.set_wipe(opt.wipe, opt.wipe_skin)
    return scene


# --------------------------------------------------------------- offscreen
def _make_fbos(ctx, w: int, h: int, samples: int):
    samples = samples if samples in (0, 2, 4, 8) else 4
    color_ms = ctx.renderbuffer((w, h), samples=samples)
    depth_ms = ctx.depth_renderbuffer((w, h), samples=samples)
    fbo_ms = ctx.framebuffer(color_attachments=[color_ms], depth_attachment=depth_ms)
    fbo = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)])
    return fbo_ms, fbo


def _draw_frame(ctx, fbo_ms, fbo, scene, cam, proj, w, h, fi, bg, markers=None):
    """Draw one finished frame; returns the single-sample framebuffer that holds it."""
    fbo_ms.use()
    ctx.clear(*bg)
    view = cam.view()
    scene.render(fi, view, proj, cam.eye(), markers)
    if scene.show_hud:
        scene.draw_hud(w, h, fi, view, proj)
    ctx.copy_framebuffer(fbo, fbo_ms)                    # resolve MSAA -> single-sample
    if not scene.academic:
        return fbo
    if not hasattr(scene, "_crease"):
        scene._crease = _Crease(ctx, w, h)
    return scene._crease.apply(fbo, scene, cam, proj, fi, bg)


def _render_frame(ctx, fbo_ms, fbo, scene, cam, proj, w, h, fi, bg, markers=None):
    out = _draw_frame(ctx, fbo_ms, fbo, scene, cam, proj, w, h, fi, bg, markers)
    return _to_image(out.read(components=3, alignment=1), w, h)


def _to_image(data: bytes, w: int, h: int) -> np.ndarray:
    return np.flipud(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)).copy()          # GL bottom-left -> top-left; a hook may write into it


_FULLSCREEN_VS = """
#version 330
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }   // one triangle over the screen
"""


class _Crease:
    """The academic look's crease shading, depth unsharp masking (Luft, Colditz, Deussen 2006): a pixel darkens where its neighbours lie in front
    of it, at two radii, so ribs, spine, pelvis and joints separate. The depth is capped behind the body, so the page around it stays clean; a
    gap above 0.30 m is not a crease. The body is drawn once more for its depth alone (the MSAA depth buffer cannot be read, and the crease
    never touches the floor or a terrain's boxes)."""
    CAP = """
#version 330
uniform sampler2D u_depth;
uniform vec2 u_proj;      // P22, P23: ndc = -P22 - P23 / z_eye with z_eye < 0, so the distance in front of the eye is P23 / (P22 + ndc)
uniform float u_lim;
out float o;
void main() { o = min(u_proj.y / (u_proj.x + (2.0 * texelFetch(u_depth, ivec2(gl_FragCoord.xy), 0).r - 1.0)), u_lim); }
"""
    BOX = """
#version 330
uniform sampler2D u_src;
uniform ivec2 u_dir;
uniform int u_r;
out float o;
void main() {             // mean over 2 r + 1 texels along one axis, the edges clamped
    ivec2 p = ivec2(gl_FragCoord.xy), top = textureSize(u_src, 0) - 1;
    float s = 0.0;
    for (int i = -u_r; i <= u_r; ++i) s += texelFetch(u_src, clamp(p + i * u_dir, ivec2(0), top), 0).r;
    o = s / float(2 * u_r + 1);
}
"""
    SHADE = """
#version 330
uniform sampler2D u_z, u_fine, u_wide;
uniform float u_lim, u_strength;
out float o;
float crease(float d) { return clamp(d / 0.03, 0.0, 1.0) * clamp((0.30 - d) / 0.15, 0.0, 1.0); }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float z = texelFetch(u_z, p, 0).r;
    float occ = 0.6 * crease(z - texelFetch(u_fine, p, 0).r) + 0.4 * crease(z - texelFetch(u_wide, p, 0).r);
    o = z < u_lim ? 1.0 - u_strength * occ : 1.0;
}
"""
    APPLY = """
#version 330
uniform sampler2D u_color, u_shade;
out vec4 o;
void main() {             // in 8-bit steps, rounded down
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = floor(texelFetch(u_color, p, 0).rgb * 255.0 + 0.5);
    o = vec4(floor(c * texelFetch(u_shade, p, 0).r + 1e-3) / 255.0, 1.0);
}
"""
    RADII = (0.006, 0.018)                               # of the image height: the fine and the wide neighbourhood

    def __init__(self, ctx, w: int, h: int):
        self.ctx, self.h = ctx, h
        self.vao = {}
        for name, fs in (("cap", self.CAP), ("box", self.BOX), ("shade", self.SHADE), ("apply", self.APPLY)):
            self.vao[name] = ctx.vertex_array(ctx.program(vertex_shader=_FULLSCREEN_VS, fragment_shader=fs), [])
        self.depth = ctx.depth_texture((w, h))
        self.depth_fbo = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h))], depth_attachment=self.depth)
        self.depth.compare_func = ""                     # read as plain values
        self.tex = {k: ctx.texture((w, h), 1, dtype="f4") for k in ("z", "fine", "wide", "tmp", "shade")}
        self.fbo = {k: ctx.framebuffer(color_attachments=[t]) for k, t in self.tex.items()}
        self.out = ctx.framebuffer(color_attachments=[ctx.texture((w, h), 4)])

    def _pass(self, name: str, target, tex: dict, **uniforms) -> None:
        prog = self.vao[name].program
        for unit, (key, t) in enumerate(tex.items()):
            t.use(unit)
            prog[key].value = unit
        for key, v in uniforms.items():
            prog[key].value = v
        target.use()
        self.vao[name].render(self.ctx.TRIANGLES, vertices=3)

    def _box(self, src: str, dst: str, r: int) -> None:
        self._pass("box", self.fbo["tmp"], {"u_src": self.tex[src]}, u_dir=(1, 0), u_r=r)
        self._pass("box", self.fbo[dst], {"u_src": self.tex["tmp"]}, u_dir=(0, 1), u_r=r)

    def apply(self, fbo, scene, cam, proj, fi: int, bg):
        ctx = self.ctx
        self.depth_fbo.use()
        ctx.clear(*bg)
        ground, shadow, scene.ground, scene.show_shadow = scene.ground, scene.show_shadow, None, False
        with scene.without_terrain():                    # a tread that runs past the depth cap would crease along that line, as the floor would
            scene.render(fi, cam.view(), proj, cam.eye())
        scene.ground, scene.show_shadow = ground, shadow
        ctx.disable(ctx.DEPTH_TEST)
        lim = float(np.linalg.norm(cam.eye() - cam.target)) + 0.7
        self._pass("cap", self.fbo["z"], {"u_depth": self.depth}, u_proj=(float(proj[2, 2]), float(proj[2, 3])), u_lim=lim)
        for dst, frac in zip(("fine", "wide"), self.RADII):
            r = max(1, round(frac * self.h))
            self._box("z", dst, r)
            self._box(dst, dst, r)
        self._pass("shade", self.fbo["shade"], {"u_z": self.tex["z"], "u_fine": self.tex["fine"], "u_wide": self.tex["wide"]},
                   u_lim=lim, u_strength=render.ACADEMIC_CREASE)
        self._box("shade", "shade", 1)
        self._pass("apply", self.out, {"u_color": fbo.color_attachments[0], "u_shade": self.tex["shade"]})
        ctx.enable(ctx.DEPTH_TEST)
        return self.out


class _Readback:
    """Frames on their way from the GPU, through a ring of pixel buffers: the copy of frame k runs while frame k + 1 is being prepared."""

    def __init__(self, ctx, w: int, h: int, depth: int = 3):
        self.w, self.h = w, h
        self.free = [ctx.buffer(reserve=w * h * 3, dynamic=True) for _ in range(depth)]
        self.busy: deque = deque()

    def push(self, fbo, tag) -> Iterator[tuple]:
        """Start one copy; yields (image, tag) of the oldest frame when every buffer is in use."""
        if not self.free:
            yield self._pop()
        buf = self.free.pop()
        fbo.read_into(buf, components=3, alignment=1)
        self.busy.append((buf, tag))

    def _pop(self) -> tuple:
        buf, tag = self.busy.popleft()
        img = _to_image(buf.read(), self.w, self.h)
        self.free.append(buf)
        return img, tag

    def drain(self) -> Iterator[tuple]:
        while self.busy:
            yield self._pop()


class _Encoder:
    """The video writer on its own thread, a few frames behind the renderer. An error there stops the render at the next frame."""

    END = object()

    def __init__(self, writer, ahead: int = 8):
        self.writer, self.jobs, self.error = writer, queue.Queue(maxsize=ahead), None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while (img := self.jobs.get()) is not self.END:
            if self.error is None:
                try:
                    self.writer.append_data(img)
                except Exception as e:                   # handed to the rendering thread, which raises it
                    self.error = e

    def append(self, img: np.ndarray) -> None:
        """Queue one frame. It is written later: the array must not change any more."""
        if self.error is not None:
            raise self.error
        self.jobs.put(img)

    def close(self) -> None:
        self.jobs.put(self.END)
        self.thread.join()
        self.writer.close()
        if self.error is not None:
            raise self.error


def _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, n, opt, dt=0.0, proj=None):
    if opt.camera_path is not None:
        prev_fovy = cam.fovy
        cam.set_pose(opt.camera_path(fi, fi * float(dt)))
        if proj is not None and cam.fovy != prev_fovy:
            proj = cam.proj(opt.width / opt.height)
        return proj
    if opt.orbit:
        cam.yaw = base_yaw + 1.2 * (fi / max(1, n - 1))
    if opt.follow and pose_ch is not None:
        _aim(cam, pose_ch[fi])
    return proj


def _aim(cam, pose: np.ndarray) -> None:
    """Turn a following camera to the middle of the bodies; where a simulation blew up (NaN) it looks on at the last place."""
    middle = [float(pose[:, k].mean()) for k in (0, 1)]
    if np.isfinite(middle).all():
        cam.target[:2] = middle


def _camera_motion(cam, base_yaw, scene, clip, opt) -> Callable[[int, float, float], Callable[[float], tuple]]:
    """The camera while the shutter of the realistic look is open: (frame shown, opens, closes) -> a function of the clip time that gives (view, eye, proj),
    all times in frames. What the camera goes along with then stays sharp, and what passes it blurs. A camera_path is asked for whole frames, so
    one written in frame numbers moves the camera as well as one written in time; the shutter closes at a cut."""
    n, dt = clip.n_frames, float(clip.dt)

    def during(frame: int, opens: float, closes: float) -> Callable[[float], tuple]:
        first = max(int(opens) - 1, 0)
        if opt.camera_path is not None:
            way = in_between([opt.camera_path(i, i * dt) for i in range(first, min(int(np.ceil(closes)) + 1, n - 1) + 1)], frame - first)

        def at(t: float) -> tuple:
            c = copy.copy(cam)
            c.target = cam.target.copy()
            if opt.camera_path is not None:
                c.set_pose(way(t - first))
            if opt.orbit:
                c.yaw = base_yaw + 1.2 * (t / max(1, n - 1))
            if opt.follow:
                _aim(c, scene.pose_of(None, t)[clip.figure])
            return c.view(), c.eye(), c.proj(opt.width / opt.height)
        return at
    return during


def _hooked(opt, img: np.ndarray, fi: int, dt: float) -> np.ndarray:
    """The picture to write for a frame: the rendered one, or what the caller's frame_hook makes of it."""
    if opt.frame_hook is None:
        return img
    img = opt.frame_hook(img, fi, fi * float(dt))
    assert isinstance(img, np.ndarray), f"frame_hook must return the picture to write, an RGB array; for frame {fi} it returned {type(img).__name__}"
    return img.copy()                                    # the hook may draw the next frame on the same array


def _open(src) -> DnRec:
    return src if isinstance(src, DnRec) else DnRec(str(src))


def _setup_offscreen(clip, opt):
    if opt.camera_path is not None:
        assert not opt.orbit and not opt.follow, "camera_path does not combine with orbit or follow"
    ctx = moderngl.create_standalone_context(backend=opt.backend) if opt.backend else moderngl.create_standalone_context()
    ctx.enable(moderngl.DEPTH_TEST)
    fbo_ms, fbo = _make_fbos(ctx, opt.width, opt.height, opt.samples)
    scene = make_scene(ctx, clip, opt, film=True)
    scene.show_hud = opt.hud                              # clean hero frame when hud=False
    scene.show_gizmo = opt.hud
    cam = resolve_camera(clip, opt)
    pose_ch = clip.pose()[:, clip.figure] if opt.follow else None
    if opt.follow:                                       # frame the subject (~4 m box), not the path bbox
        assert not (isinstance(opt.camera, (tuple, list)) and len(opt.camera) == 6), "an absolute camera target does not combine with --follow"
        cam.distance = 4.0 * float(opt.dist_scale)       # the override replaced resolve_camera's scaled distance
        # the look-at height: 0.6 m, raised by an explicit camera's z_lift (yaw,pitch,dist,z_lift) when one is given
        # (a level side view at a jump's apex height); without a z_lift, unchanged
        cam.target[2] = 0.6 + (float(opt.camera[3]) if isinstance(opt.camera, (tuple, list)) and len(opt.camera) > 3 else 0.0)
    proj = cam.proj(opt.width / opt.height)
    if scene.realistic is not None and (opt.orbit or opt.follow or opt.camera_path is not None):
        scene.realistic.camera_motion = _camera_motion(cam, cam.yaw, scene, clip, opt)
    return ctx, fbo_ms, fbo, scene, cam, pose_ch, proj


def to_mp4(src, out_path, opt: Optional[RenderOptions] = None) -> dict:
    """Render a `.dnrec` to mp4. Consistent defaults; fps defaults to realtime (round(1/dt))."""
    opt = opt or RenderOptions()
    clip = _open(src)
    sched = frame_schedule(clip, opt)
    ctx, fbo_ms, fbo, scene, cam, pose_ch, proj = _setup_offscreen(clip, opt)
    base_yaw = cam.yaw
    fps = resolve_fps(clip, opt)
    import imageio.v2 as imageio
    writer = None
    try:
        if opt.crf is not None:
            assert 0 <= int(opt.crf) <= 51, opt.crf
            writer = imageio.get_writer(
                str(out_path), fps=fps, codec="libx264", quality=None, macro_block_size=None,
                output_params=["-crf", str(int(opt.crf)), "-preset", str(opt.preset),
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            )
        else:
            writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8, macro_block_size=None)
        writer = _Encoder(writer)
        ring = _Readback(ctx, opt.width, opt.height)

        def finish(frames: Iterator[tuple]) -> None:
            for img, i in frames:
                writer.append(_hooked(opt, img, i, clip.dt))

        for fi in sched:
            proj = _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, clip.n_frames, opt, dt=clip.dt, proj=proj)
            if opt.grid_follow:
                scene.grid_center = (float(cam.target[0]), float(cam.target[1]))
            mk = opt.markers(fi) if opt.markers is not None else None
            finish(ring.push(_draw_frame(ctx, fbo_ms, fbo, scene, cam, proj, opt.width, opt.height, fi, opt.background, markers=mk), fi))
            if opt.frame_hook is not None:               # its turn comes before the next frame's camera and markers: no frames under way
                finish(ring.drain())
        finish(ring.drain())
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            ctx.release()
    return dict(out=str(out_path), frames=len(sched), fps=fps,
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
    try:
        for fi in frames:
            fi = max(0, min(clip.n_frames - 1, int(fi)))
            proj = _apply_dynamic_camera(cam, base_yaw, pose_ch, fi, clip.n_frames, opt, dt=clip.dt, proj=proj)
            if opt.grid_follow:
                scene.grid_center = (float(cam.target[0]), float(cam.target[1]))
            mk = opt.markers(fi) if opt.markers is not None else None
            img = _render_frame(ctx, fbo_ms, fbo, scene, cam, proj, opt.width, opt.height, fi, opt.background, markers=mk)
            path = f"{out_prefix}_f{fi:04d}.png"
            imageio.imwrite(path, _hooked(opt, img, fi, clip.dt))
            written.append(path)
    finally:
        ctx.release()
    return written
