"""Screen-space text HUD for the renderer (caption + live readouts).

Rasterizes text to an RGBA texture with Pillow and blits it as a screen-aligned
quad over the 3D scene. Used to label each scene ("what am I looking at") and to
show live engine values (activation, contact force, ...). This is overlay chrome
only: it never touches the physics or the 3D geometry.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUD_VS = """
#version 330
in vec2 in_pos;       // [0,1] quad
in vec2 in_uv;
uniform vec4 u_rect;  // x,y,w,h in NDC-ish [0,1] screen frac
out vec2 v_uv;
void main() {
    vec2 p = u_rect.xy + in_pos * u_rect.zw;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    v_uv = in_uv;
}
"""

HUD_FS = """
#version 330
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(u_tex, v_uv);
}
"""


def _load_font(size: int, more: tuple = ()):
    # Try a few common TTFs; fall back to PIL's bitmap default (small but works).
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc", *more):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


class TextHUD:
    """Renders a small panel of text lines into a texture and blits it."""

    def __init__(self, ctx, font_size: int = 22):
        self.ctx = ctx
        self.font = _load_font(font_size)
        self.font_size = font_size
        self.prog = ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)
        # quad with uv (flip v so the PIL top-left image maps correctly)
        quad = np.array([
            # x, y, u, v
            0, 0, 0, 1,
            1, 0, 1, 1,
            1, 1, 1, 0,
            0, 0, 0, 1,
            1, 1, 1, 0,
            0, 1, 0, 0,
        ], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self._tex = None
        self._tex_wh = (0, 0)
        self._cache_key = None

    def _rasterize(self, lines, pad=10):
        # measure
        ascent, descent = self.font.getmetrics()
        line_h = ascent + descent + 4
        widths = []
        for ln in lines:
            box = self.font.getbbox(ln)
            widths.append(box[2] - box[0])
        w = max(widths) + 2 * pad if widths else 2 * pad
        h = line_h * len(lines) + 2 * pad
        img = Image.new("RGBA", (w, h), (10, 12, 16, 165))  # translucent dark panel
        draw = ImageDraw.Draw(img)
        # subtle left accent bar
        draw.rectangle([0, 0, 3, h], fill=(255, 180, 30, 220))
        y = pad
        for ln in lines:
            draw.text((pad, y), ln, font=self.font, fill=(238, 240, 244, 255))
            y += line_h
        return img

    def set_lines(self, lines):
        key = tuple(lines)
        if key == self._cache_key and self._tex is not None:
            return
        self.set_image(self._rasterize(list(lines)), key)

    def set_image(self, img, key):
        """Upload any RGBA PIL image as the panel (set_lines' text panel, or MapHUD's map)."""
        if key == self._cache_key and self._tex is not None:
            return
        data = np.asarray(img, dtype=np.uint8)
        h, w = data.shape[:2]
        if self._tex is None or self._tex_wh != (w, h):
            if self._tex is not None:
                self._tex.release()
            self._tex = self.ctx.texture((w, h), 4, data.tobytes())
            self._tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
            self._tex_wh = (w, h)
        else:
            self._tex.write(data.tobytes())
        self._cache_key = key

    def draw(self, screen_w, screen_h, corner="tl", margin_px=16, margin_y_px=None):
        """Blit the current text panel at a screen corner (margin_y_px: a separate vertical margin)."""
        if self._tex is None:
            return
        tw, th = self._tex_wh
        fw = tw / screen_w
        fh = th / screen_h
        mx = margin_px / screen_w
        my = (margin_px if margin_y_px is None else margin_y_px) / screen_h
        if corner == "tl":
            x, y = mx, 1.0 - fh - my
        elif corner == "bl":
            x, y = mx, my
        elif corner == "tr":
            x, y = 1.0 - fw - mx, 1.0 - fh - my
        elif corner == "br":
            x, y = 1.0 - fw - mx, my
        else:
            x, y = mx, 1.0 - fh - my
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(self.ctx.DEPTH_TEST)
        self._tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = (x, y, fw, fh)
        self.vao.render()
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.BLEND)


class AxisGizmo:
    """Blender-style orientation widget: three axis handles (X red, Y green, Z blue)
    rotated by the camera VIEW matrix and blitted in a screen corner, so you can always
    read which way the world axes point (and thus which side of the model you are seeing).
    Overlay chrome only: it never touches the physics or the 3D geometry.

    Rasterized with Pillow into a small RGBA texture each frame (like TextHUD), then blitted
    through the same screen-frac quad shader. CONVENTION (matches meshes.look_at): with
    R = view[:3,:3], e = R @ axis gives eye space where e[0]=screen-right, e[1]=screen-up,
    e[2]=toward-the-viewer (e[2] > 0 => the handle points at you, drawn on top)."""

    _AXES = (  # (world unit axis, ball rgb, label)
        (np.array([1.0, 0.0, 0.0]), (222, 62, 68),  "X"),
        (np.array([0.0, 1.0, 0.0]), (74, 194, 94),  "Y"),
        (np.array([0.0, 0.0, 1.0]), (60, 126, 232), "Z"),
    )

    def __init__(self, ctx, size_px: int = 108):
        self.ctx = ctx
        self.size = int(size_px)
        self.font = _load_font(max(11, self.size // 7))
        self.prog = ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)
        quad = np.array([   # v-flipped so a PIL top-left image maps upright on screen
            0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0,
            0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0,
        ], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self._tex = ctx.texture((self.size, self.size), 4)
        self._tex.filter = (ctx.LINEAR, ctx.LINEAR)

    def _rasterize(self, R):
        s = self.size
        c = np.array([s * 0.5, s * 0.5])
        L = s * 0.5 - 15.0                                   # radius the +tip reaches (room for balls)
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse([1, 1, s - 2, s - 2], fill=(16, 18, 24, 96))    # faint disc so it reads over any scene
        handles = []   # (depth_toward_viewer, is_pos, screen_xy, rgb, label)
        for axis, rgb, lab in self._AXES:
            e = R @ axis                                     # (right, up, toward-viewer)
            handles.append((float(e[2]),  True,  c + np.array([e[0], -e[1]]) * L, rgb, lab))
            handles.append((-float(e[2]), False, c + np.array([-e[0], e[1]]) * L, rgb, lab))
        for depth, is_pos, scr, rgb, lab in handles:         # radii (center -> +tip) under the balls
            if is_pos:
                d.line([tuple(c), tuple(scr)], fill=rgb + (255,), width=3)
        for depth, is_pos, scr, rgb, lab in sorted(handles, key=lambda h: h[0]):   # far -> near
            r = 9.0
            box = [scr[0] - r, scr[1] - r, scr[0] + r, scr[1] + r]
            if is_pos:                                       # +axis: filled, labeled ball
                d.ellipse(box, fill=rgb + (255,))
                tb = self.font.getbbox(lab); tw = tb[2] - tb[0]; th = tb[3] - tb[1]
                d.text((scr[0] - tw / 2 - tb[0], scr[1] - th / 2 - tb[1]), lab,
                       font=self.font, fill=(245, 247, 250, 255))
            else:                                            # -axis: hollow ball
                d.ellipse(box, fill=(22, 24, 30, 210), outline=rgb + (255,), width=2)
        return np.asarray(img, dtype=np.uint8)

    def draw(self, screen_w, screen_h, view, margin_px=14):
        R = np.asarray(view, dtype=np.float64)[:3, :3]
        self._tex.write(self._rasterize(R).tobytes())
        fw, fh = self.size / screen_w, self.size / screen_h
        x = 1.0 - fw - margin_px / screen_w
        y = 1.0 - fh - margin_px / screen_h
        ctx = self.ctx
        ctx.enable(ctx.BLEND)
        ctx.blend_func = ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA
        ctx.disable(ctx.DEPTH_TEST)
        self._tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = (x, y, fw, fh)
        self.vao.render()
        ctx.enable(ctx.DEPTH_TEST)
        ctx.disable(ctx.BLEND)


class LabelAtlas:
    """Caches small one-or-two-line text labels as textures and blits them at
    arbitrary screen positions (used for joint-gallery labels anchored over each
    pair, and for the contact side-legend rows). Overlay chrome only."""

    def __init__(self, ctx, font_size: int = 17):
        self.ctx = ctx
        self.font = _load_font(font_size)
        self.prog = ctx.program(vertex_shader=HUD_VS, fragment_shader=HUD_FS)
        quad = np.array([
            0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0,
            0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0,
        ], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")])
        self._cache = {}   # (lines, accent) -> (texture, w, h)

    def _make(self, lines, accent):
        ascent, descent = self.font.getmetrics()
        line_h = ascent + descent + 3
        pad = 7
        widths = [self.font.getbbox(ln)[2] - self.font.getbbox(ln)[0] for ln in lines]
        w = (max(widths) if widths else 0) + 2 * pad + 6
        h = line_h * len(lines) + 2 * pad
        img = Image.new("RGBA", (w, h), (10, 12, 16, 180))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 4, h], fill=tuple(int(255 * c) for c in accent) + (235,))
        y = pad
        for ln in lines:
            draw.text((pad + 6, y), ln, font=self.font, fill=(238, 240, 244, 255))
            y += line_h
        data = np.asarray(img, dtype=np.uint8)
        tex = self.ctx.texture((w, h), 4, data.tobytes())
        tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        return tex, w, h

    def draw_at(self, lines, accent, screen_w, screen_h, cx_frac, top_frac,
                anchor="center"):
        """Blit a label whose horizontal anchor is at cx_frac and whose TOP is at
        top_frac (both screen fractions, y measured from the bottom)."""
        key = (tuple(lines), tuple(np.round(accent, 3)))
        if key not in self._cache:
            self._cache[key] = self._make(list(lines), accent)
        tex, tw, th = self._cache[key]
        fw, fh = tw / screen_w, th / screen_h
        if anchor == "center":
            x = cx_frac - fw * 0.5
        elif anchor == "left":
            x = cx_frac
        else:
            x = cx_frac - fw
        x = float(np.clip(x, 0.0, 1.0 - fw))
        y = float(np.clip(top_frac - fh, 0.0, 1.0 - fh))
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(self.ctx.DEPTH_TEST)
        tex.use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_rect"].value = (x, y, fw, fh)
        self.vao.render()
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.BLEND)


# Generic FALLBACK captions, keyed by scene name -- used only when a clip's header omits its own
# `header["caption"]` (a producer-stamped list[str], see dnrec_io.write_dnrec). New producers should
# stamp their own caption; this table exists so a clip that doesn't (or predates the field) still gets
# a sensible one instead of just its bare scene name.
SCENE_CAPTIONS = {
    "free_body": [
        "FREE BODY  -  torque-free rigid body",
        "asymmetric inertia -> tumbling; gravity -> ballistic arc",
        "purple trail = center-of-mass path",
    ],
    "pendulum": [
        "DOUBLE PENDULUM  -  2 revolute hinges (fixed base)",
        "passive swing under gravity (no actuation)",
    ],
    "contact": [
        "CONTACT  -  foot sphere drops onto ground plane",
        "yellow arrow = contact normal force at the witness point",
        "settles when normal force balances body weight",
    ],
    "multibody": [
        "MULTI-BODY DROP  -  primitives fall + spin onto the ground",
        "engine collider = sphere-plane only: sphere + capsule(2-sphere) LAND",
        "box / ellipsoid have NO collider -> fall THROUGH the floor (honest)",
        "yellow arrows = ground reaction; no body-body collision (engine scope)",
    ],
    "mtu": [
        "MUSCLE-TENDON UNIT  -  biceps lifts the forearm vs GRAVITY",
        "red belly = muscle (color = activation), white = tendon (capsules)",
        "low a -> arm hangs limp; raise a -> fiber pulls, elbow flexes up",
    ],
    "joints": [
        "JOINT GALLERY  -  every joint type the engine supports",
        "each = fixed grey mount + a child driven through that joint (real engine)",
        "labels below show joint type + DOF; see how each one moves",
    ],
    "myoleg_sweep": [
        "myoLeg22_2D STRUCTURE (muscle-off)  -  kinematic ROM sweep (FK, no physics)",
        "ported sagittal 11-DOF leg: pelvis(3) + hip/knee/ankle/mtp x L/R",
        "pin-knee; moving via-points dropped; arms lumped into torso (HAT box)",
    ],
    "myoleg_settle": [
        "myoLeg22_2D STRUCTURE (muscle-off)  -  drop + settle (dynamics)",
        "placeholder joint+posture torque (NOT muscle, NOT trained)",
        "yellow arrows = foot contact-penalty GRF (~k*penetration)",
    ],
    "myoleg_muscle": [
        "myoLeg22_2D  -  22 FITTED compliant muscles active (pelvis pinned)",
        "full multi-site routing (l_mtu == MuJoCo) + engine joint limits/damping; red = activation",
        "muscle-DRIVEN leg motion in our engine; NOT validated gait",
    ],
    "myoleg_walk": [
        "myoLeg22_2D  -  GPU batched SHAC, normal-IMEX contact (analytic sim-gradient)",
        "22 compliant muscles: white = series tendon, red belly = l_ce (color = policy activation)",
        "yellow arrows = engine foot GRF (normal + friction: kinetic Coulomb or anchored stiction, mu=0.8); stored from eval",
    ],
    "fullbody_contact": [
        "FULL-BODY MUSCULOSKELETAL MODEL  -  nq129 / 156 bodies, real STL bone meshes",
        "anatomical skeleton (source STL meshes, per-body FK from the engine model)",
        "foot contact colliders: right orange, left cyan; contact forces are yellow arrows",
        "muscle paths (when enabled): pale tendon + red activation-colored fiber belly",
    ],
    "humanoid": [
        "HUMANOID  -  GPU batched SHAC (analytic sim-gradient), per-env action-grad clip",
        "21-DoF biped, anatomical multi-hinge bodies as compound scalar-hinge stacks; penalty foot contact (dnmodel k=20000)",
        "rigid capsules from the source MJCF, drawn by OUR renderer (no MuJoCo)",
    ],
}

# Human-readable DOF descriptions per engine joint type, used by the gallery
# labels (terse so adjacent labels do not overlap). Counts match
# core/kin/kinematic_tree.h (joint_nv): 6/3/1/1/0.
JOINT_DOF = {
    "free":     ("FREE", "6 DOF", "translate + rotate"),
    "ball":     ("BALL", "3 DOF", "rotate, any axis"),
    "revolute": ("REVOLUTE", "1 DOF", "hinge (1 axis)"),
    "slide":    ("SLIDE", "1 DOF", "prismatic (1 axis)"),
    "fixed":    ("FIXED", "0 DOF", "rigid (no motion)"),
}


def live_lines(clip, frame: int) -> list[str]:
    """Per-frame numeric readout lines appended under the caption. Gated on the CHANNEL SHAPE a clip
    actually carries (muscle count, contact count, root horizontal travel) instead of the scene name,
    so a new model gets the right readout for free instead of needing a new `scene == "..."` branch
    added here every time it shows up."""
    out = []
    t = frame * clip.dt
    out.append(f"t = {t:5.2f} s   frame {frame}/{clip.n_frames - 1}")
    # live forward speed: window-averaged world-x velocity of the root body. `root_index` (.dnrec
    # header, see dnrec_io.write_dnrec) declares which body that is; omitted -> body 0. Instantaneous
    # per-frame Δx is noisy, so average over ~0.25 s. Only shown if the root actually travels
    # horizontally somewhere in the clip -- a purely vertical drop or a fixed-base swing never will,
    # which replaces the old scene-name exclusion (`scene != "ball_drop"`) with a data-driven one.
    root = int(clip.header.get("root_index", 0))
    if clip.has_channel("pose") and frame > 0:
        pose = clip.channel("pose")                       # (nbody, 7): world pos3 + quat4
        xy_range = float(np.ptp(pose[:, root, 0])) + float(np.ptp(pose[:, root, 1]))
        if xy_range > 1e-3:
            w = max(1, int(round(0.25 / max(clip.dt, 1e-6))))
            f0 = max(0, frame - w)
            if frame > f0:
                vx = (pose[frame, root, 0] - pose[f0, root, 0]) / ((frame - f0) * clip.dt)
                out.append(f"forward speed = {vx:5.2f} m/s")
    act = clip.channel("activation")
    if act is not None and act.shape[1] == 1:              # exactly one muscle -> report it directly
        a = act[frame, 0]
        force = clip.channel("muscle_force")
        out.append(f"activation a = {a[0]:.2f}" + ("" if force is None else f"   F_mtu = {force[frame, 0, 0]:7.1f} N"))
        out.append(f"l_ce (fiber) = {a[3]:.3f} m   l_se (tendon) = {a[2] - a[3]:.3f} m")
    con = clip.channel("contact")
    if con is not None and con.shape[1] == 1:              # exactly one contact point
        c = con[frame, 0]
        fmag = float(np.linalg.norm(c[3:6]))
        out.append(f"contact |f| = {fmag:6.1f} N   f_n = {c[6]:6.1f} N")
    elif con is not None and con.shape[1] > 1:             # multiple contact points -> a summary
        fmag_all = np.linalg.norm(con[:, :, 3:6], axis=2)            # (N)
        n_active = int(np.sum(fmag_all[frame] > 1.0))
        # collidable = contacts that ever register a nonzero reaction somewhere in the clip (a
        # no-collider geom mixed into the same scene never will); "total" is just N.
        n_collidable = int(np.sum(np.any(fmag_all > 1.0, axis=0)))
        fmax = float(fmag_all[frame].max())
        out.append(f"active contacts = {n_active}/{n_collidable} collidable "
                   f"({con.shape[1]} total)   max |f| = {fmax:7.1f} N")
    return out


# ---------------------------------------------------------------- steering task: live map + readout
# A clip whose header carries "task" (dnrec_io.set_task, stamped from the env's heading command) gets a
# top-down map of the commanded task and the path so far (bottom-right) and task lines under the caption. The command is
# REBUILT from the record with the env's own rules (task_walk_env._tw_advance_heading): target mode points at the current
# waypoint and advances within the radius, schedule mode is the start heading plus the scheduled angle. All in the start
# pose's frame (x ahead, y to the left), as the env poses its waypoints.

def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def task_track(clip):
    """Per-frame task state of a clip with header["task"] (cached on the clip), or None."""
    task = clip.header.get("task")
    if not task or not clip.has_channel("qpos"):
        return None
    cached = getattr(clip, "_task_track", None)
    if cached is not None:
        return cached
    q = np.asarray(clip.channel("qpos"), dtype=np.float64)
    q = q.reshape(q.shape[0], -1)                             # (nq): the channel view may carry a unit middle axis
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    yaw_w = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw0 = yaw_w[0]
    c0, s0 = np.cos(yaw0), np.sin(yaw0)
    d = q[:, 0:2] - q[0, 0:2]
    p = np.stack([c0 * d[:, 0] + s0 * d[:, 1], -s0 * d[:, 0] + c0 * d[:, 1]], 1)      # start frame
    yaw = np.unwrap(yaw_w) - yaw0
    F = len(q)
    t = np.arange(F) * clip.dt
    mode = task["mode"]
    tgt = np.asarray(task.get("targets") or [], dtype=np.float64).reshape(-1, 2)
    r = float(task.get("radius", 1.0))
    idx = np.zeros(F, dtype=int)
    cmd = np.zeros(F)
    if mode == "target":
        assert len(tgt) >= 1, task
        i = 0
        for f in range(F):
            if np.linalg.norm(tgt[i] - p[f]) < r:
                i = min(i + 1, len(tgt) - 1)
            idx[f] = i
            v = tgt[i] - p[f]
            cmd[f] = np.arctan2(v[1], v[0])
    elif mode == "schedule":
        sc = np.asarray(task["schedule"], dtype=np.float64)
        sc = sc.reshape(len(sc), -1)                      # [t, deg] or [t, deg, v]: a per-segment speed (the latent task)
        k = np.clip(np.searchsorted(sc[:, 0], t, side="right") - 1, 0, None)
        cmd = np.radians(sc[k, 1])
    else:                                                     # held straight (or a random plan with no record): command 0
        cmd = np.zeros(F)
    fs = None
    if task.get("footsteps"):
        # TASKWALK_FOOTSTEPS: the plan's two targets in the start frame, and the plan's heading as the command (the plan, not the
        # waypoint, is what the policy is asked to follow)
        a = np.asarray(task["footsteps"], dtype=np.float64)[:F]
        assert a.shape[1] == 7, a.shape
        def _sf(xy):
            dd = xy - q[0, 0:2]
            return np.stack([c0 * dd[:, 0] + s0 * dd[:, 1], -s0 * dd[:, 0] + c0 * dd[:, 1]], 1)
        fs = dict(p0=_sf(a[:, 0:2]), p1=_sf(a[:, 2:4]), prov=a[:, 5] > 0.5, left=a[:, 6] > 0.5)
        cmd = np.full(F, np.nan)
        cmd[: len(a)] = a[:, 4] - yaw0
    speeds = task.get("speeds")
    v_cmd = np.asarray(speeds, dtype=np.float64)[idx] if speeds else np.full(F, float(task.get("v_fixed") or np.nan))
    if mode == "schedule" and sc.shape[1] == 3:
        v_cmd = sc[k, 2]
    win = max(1, int(round(0.25 / clip.dt)))
    v = np.full(F, np.nan)
    v[win:] = np.linalg.norm(p[win:] - p[:-win], axis=1) / (win * clip.dt)
    out = dict(p=p, yaw=yaw, cmd=cmd, err=_wrap(cmd - yaw), idx=idx, targets=tgt, radius=r, v_cmd=v_cmd, v=v, mode=mode,
               label=task.get("label", mode), fs=fs)
    clip._task_track = out
    return out


def task_lines(clip, frame):
    tr = task_track(clip)
    if tr is None:
        return []
    out = [f"TASK: {tr['label']}"]
    if tr["mode"] == "target":
        n = len(tr["targets"])
        done = int(tr["idx"][frame]) + (1 if np.linalg.norm(tr["targets"][-1] - tr["p"][frame]) < tr["radius"] else 0)
        out.append(f"waypoint {min(int(tr['idx'][frame]) + 1, n)}/{n}   reached {min(done, n)}")
    out.append(f"heading error {np.degrees(tr['err'][frame]):+6.1f} deg   (command {np.degrees(_wrap(tr['cmd'][frame])):+6.1f}, body {np.degrees(_wrap(tr['yaw'][frame])):+6.1f})")
    vc, va = tr["v_cmd"][frame], tr["v"][frame]
    out.append(f"speed command {vc:4.2f}   actual {va:4.2f} m/s" if np.isfinite(va) and np.isfinite(vc) else f"speed command {vc:4.2f} m/s")
    return out


class MapHUD(TextHUD):
    """The task's top-down map: waypoints (reached green, current orange), the path so far, the body's facing (blue) and the
    commanded heading (orange) at the current frame. Fixed scale over the clip (the bounds of the whole path and the targets)."""

    def __init__(self, ctx, size_px=300):
        super().__init__(ctx, font_size=14)
        self.size = int(size_px)

    def set_frame(self, clip, frame):
        tr = task_track(clip)
        if tr is None:
            return False
        S, pad = self.size, 18
        pts = np.vstack([tr["p"], tr["targets"]]) if len(tr["targets"]) else tr["p"]
        lo, hi = pts.min(0) - 1.2, pts.max(0) + 1.2
        span = float(max(hi - lo)); mid = (lo + hi) / 2.0
        def px(xy):                                           # start frame (x ahead, y left) -> image, x to the right, up = +x?
            # draw with +x (ahead) to the RIGHT and +y (left) UP, as the path figures do
            u = pad + (xy[..., 0] - (mid[0] - span / 2)) / span * (S - 2 * pad)
            v = S - pad - (xy[..., 1] - (mid[1] - span / 2)) / span * (S - 2 * pad)
            return np.stack([u, v], -1)
        img = Image.new("RGBA", (S, S), (14, 16, 20, 190))
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, S - 1, S - 1], outline=(255, 180, 30, 200), width=2)
        scale = (S - 2 * pad) / span
        i_cur = int(tr["idx"][frame])
        for j, (tx, ty) in enumerate(tr["targets"]):
            c = px(np.array([tx, ty]))
            rr = tr["radius"] * scale
            col = (90, 200, 120, 255) if j < i_cur else ((255, 160, 40, 255) if j == i_cur else (200, 90, 80, 255))
            dr.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], outline=col, width=1)
            dr.line([c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5], fill=col, width=2)
            dr.line([c[0] - 5, c[1] + 5, c[0] + 5, c[1] - 5], fill=col, width=2)
        fs = tr.get("fs")
        if fs is not None and frame < len(fs["p0"]):
            # the plan's targets: the last ~8 swing targets (grey), the swing target now (filled, the swing foot's side colour:
            # left cyan, right magenta) and the next one (hollow); provisional plans are not drawn
            seg = fs["p0"][max(0, frame - 400): frame + 1][~fs["prov"][max(0, frame - 400): frame + 1]]
            past = seg[np.r_[True, np.abs(np.diff(seg, axis=0)).max(1) > 1e-6]][-8:] if len(seg) else seg
            for q_ in px(past):
                dr.ellipse([q_[0] - 2, q_[1] - 2, q_[0] + 2, q_[1] + 2], fill=(150, 150, 160, 200))
            if not fs["prov"][frame]:
                sw_left = not fs["left"][frame]
                col0 = (60, 220, 230, 255) if sw_left else (235, 80, 220, 255)
                col1 = (235, 80, 220, 255) if sw_left else (60, 220, 230, 255)
                a0, a1 = px(fs["p0"][frame]), px(fs["p1"][frame])
                dr.rectangle([a0[0] - 5, a0[1] - 5, a0[0] + 5, a0[1] + 5], fill=col0)
                dr.rectangle([a1[0] - 5, a1[1] - 5, a1[0] + 5, a1[1] + 5], outline=col1, width=2)
        path = px(tr["p"][: frame + 1])
        if len(path) > 1:
            dr.line([tuple(map(float, q)) for q in path[::2]], fill=(90, 160, 255, 255), width=2)
        c = px(tr["p"][frame])
        L = 0.13 * (S - 2 * pad)                              # a fixed on-screen length, whatever the map's scale
        for ang, col in ((tr["cmd"][frame], (255, 160, 40, 255)), (tr["yaw"][frame], (90, 160, 255, 255))):
            e = (c[0] + L * np.cos(ang), c[1] - L * np.sin(ang))
            dr.line([float(c[0]), float(c[1]), float(e[0]), float(e[1])], fill=col, width=4)
            dr.ellipse([e[0] - 3, e[1] - 3, e[0] + 3, e[1] + 3], fill=col)
        dr.ellipse([c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5], fill=(240, 240, 245, 255))
        dr.text((8, 4), "blue = facing, orange = command", font=self.font, fill=(225, 228, 232, 255))
        if fs is not None:
            dr.text((8, S - 56), "squares: footsteps (filled = next)", font=self.font, fill=(185, 188, 192, 255))
        dr.text((8, S - 38), "x: green reached, orange current", font=self.font, fill=(185, 188, 192, 255))
        dr.text((8, S - 20), f"{span:.0f} m across; start facing right", font=self.font, fill=(185, 188, 192, 255))
        self.set_image(img, ("map", id(clip), frame))
        return True
