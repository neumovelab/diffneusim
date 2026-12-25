"""The interactive viewer for a record (`.dnrec`) or a body (`.dnmodel`), on Windows, macOS and Linux.

    diffneusim-view                             # a body to look at; drop a file on the window to open it
    diffneusim-view walk.dnrec                  # play a record
    diffneusim-view walk.dnrec --ghost old.dnrec                     # with a second one see-through over it, in step
    diffneusim-view walk.dnrec --look realistic --place meadow       # another look (looks.py)
    diffneusim-view walk.dnrec --shot out.png   # no window: one frame to a PNG
    diffneusim-view BODY --ref Q.npz            # a motion (T, nq) on a body
    diffneusim-view BODY --sim --hang           # live physics on the CPU engine, the body hung in the air

The same as `python -m diffneusim.viz.viewer`. `--help-all` lists every option and key (KEYS below).

The window is the picture, with one bar along the bottom (gui.py): play, step, speed, the time line with a loop, the views, Follow, and three buttons for
the rest. Plot opens curves over time, and a click in them goes to that moment. View has the overlays, the looks and the ghost. The tab at the right edge
has every muscle and joint by name, with sliders where a body can be posed. A click on a muscle names it. A dropped record opens, or becomes the ghost
of the one that is open; a dropped 360-degree photo (.hdr, .exr) becomes the place.

A `.dnmodel` shows its pose from the `*_qk.txt` beside it, else the zero pose. All is drawn by the renderer that also makes the films (renderer.py,
render.py), so the window, a still and a film look the same; this module adds the window and what a hand can do in it.

Live simulation (a shipped muscle body, key M): the CPU build of the engine (diffneusim/engine/live14.py), one world, forward only, paced by the clock. It
needs a C++ compiler once. A heavy body runs slower than the clock, so N computes a fixed number of frames first (--bake N) and then replays them.
"""
from __future__ import annotations

import argparse
import atexit
import copy
import dataclasses
import datetime
import gc
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import types
from functools import lru_cache

import numpy as np

from diffneusim import model
from diffneusim._paths import ROOT as ROOT  # the package directory


def discover_models():
    """name -> path of every body there is to look at: the shipped ones by their names (models/BODIES.toml), and any other .dnmodel in models/ by its
    file name, if it has shapes to draw"""
    out = {name: str(p) for name, p in model.bodies().items()}
    out.update((p.stem, str(p)) for p in sorted((ROOT / "models").glob("*.dnmodel"))
               if str(p) not in out.values() and '"visual_geoms"' in p.read_text())
    return out


def resolve_model(sel, models):
    """a path, or a body's name -> a path; None: a full body"""
    if sel is None:
        return models["M356C-SRC"]
    if os.path.exists(sel):
        return sel
    found = [p for name, p in models.items() if sel in (name, pathlib.Path(p).stem, pathlib.Path(p).name)]
    if not found:
        raise SystemExit(f"{sel}: no such file, and no body of that name (diffneusim-view --list)")
    return found[0]

from diffneusim.viz.dnrec_io import com_track, fk_poses, load_dnmodel, load_record, motion_half_extent, render_bodies_from_visual_geoms, write_dnrec, RECORD_SUFFIXES, MODEL_SUFFIXES  # noqa: E402
from diffneusim.viz.dnrec import DnRec  # noqa: E402

# NOTE: the viewer deliberately does NOT re-impose the Walker knee equality on the displayed pose. The
# engine integrates the knee's patella/tibia-glide secondaries as FREE dofs (no equality constraint), so
# they drift under load and the knee visibly separates -- that is a REAL model gap, and a faithful viewer
# (same pipeline as training) must SHOW it, not cosmetically hide it. The fix belongs in the model/engine.

# joint -> number of q (position) coordinates it consumes (nq dof, not nv).
_JOINT_QDOF = {"free": 7, "ball": 4, "hinge": 1, "revolute": 1, "slide": 1, "prismatic": 1, "fixed": 0}
# dnmodel-stem suffix tokens stripped when hunting for a sibling *_qk.txt (fullbody_contact -> fullbody_qk.txt).
_STEM_SUFFIXES = ("contact", "f64", "f32", "dense", "source", "aba", "compound",
                  # myoleg26 derived variants (build_myoleg.py steps 6c-6j): they share the
                  # base skeleton, so they share myoleg26_3d_qk.txt and none needs its own.
                  "selfcol", "kneeexp", "kneestop5", "kneestop12", "ankle", "oslen", "osscale", "geyerfl",
                  "bdamp01", "bfsgeyer", "geyerhalf", "geyerstr", "vasgeyer", "toelock")


KEYS = """keys in the window:
  Space         play or pause; on a body: start or pause the live simulation
  Left, Right   one frame                     [ and ]       slower, faster
  Home, End     the loop's first, last frame  I, O          loop from here, to here
  C             plot                          U             muscles and joints
  V             the whole view                K             follow the centre of mass
  P             save the picture as a PNG in ~/Pictures/diffneusim
  L, E, S       the next look; in the realistic one also the next place, the next skin
  F, G, J, B    ground reaction, muscles, muscle fibres, muscle bundles
  T, H, 0-9     path of the centre of mass, shadow, groups of shapes (1: contacts, 7: self colliders)
  M, N, R       live simulation on and off, compute frames of it and replay them, start again
  Y             hang the body in the air by its base; with Shift the base may turn
  Esc, Q        close
  Mouse         drag: turn; Shift or the right button: move; wheel: zoom; click: name a muscle"""


# ----------------------------------------------------------------------------- dnmodel -> clip
def _body_qdof(body):
    if "joints" in body:  # ordered scalar-primitive compound stack (hinge/slide, 1 q each)
        return len(body["joints"])
    return _JOINT_QDOF[body["joint"]]


def _geom_lowest_z(pose, g):
    """World z of the lowest point of a contact sphere, given the FK poses of one frame."""
    b = int(g["body"])
    c = np.asarray(g["center"], float)
    w, x, y, z = pose[b, 3:7]
    cz = (c[0] * 2 * (x * z - w * y) + c[1] * 2 * (y * z + w * x) + c[2] * (1 - 2 * (x * x + y * y)))
    return float(pose[b, 2] + cz - float(g["radius"]))


# --- root suspension: hang the model's floating base in the air --------------------------------------
# A model dropped into live physics FALLS, which is exactly right for a gait run and exactly wrong when
# the question is "what does this one muscle do to this one joint". Suspending it needs two model facts,
# and the viewer is model-agnostic, so BOTH are read off the loaded `.dnmodel`: which coordinates carry
# the floating base (`_base_dof_spec`), and which direction each of those coordinates moves the body in
# the WORLD (`_base_world_dirs`) -- myoleg26's free joint is ordered (x, z, -y) while the full body's is
# a plain (x, y, z), so "lift it straight up" is a per-model fact that differencing the real FK reads off
# instead of a per-model constant.
def _base_dof_spec(jm):
    """The model's FLOATING-BASE dofs -- the coordinates that place the whole body in the world, as
    opposed to its internal joints -- as `dict(label, body, q_pos, q_rot, v_pos, v_rot)` of q/v INDEX
    lists, or None for a world-fixed model with no base to hold. Pure (no viewer state, so testable).

      * the first `free` joint: 3 translation q + the 4 quaternion q. Its 6 velocity dofs are
        `[omega(3), v(3)]` -- ANGULAR FIRST, body frame (the previous DiffNeuSim engine's convention).
      * else the LEADING `slide`/`prismatic` dofs plus the ONE rotation dof that follows them, which is
        how a planar model carries its base (myoleg22_2d's pelvis_tx/pelvis_ty bodies, H0918's
        pelvis slide/slide/revolute stack).
    """
    for i, b in enumerate(jm["bodies"]):
        if b.get("joint") == "free":
            qa, va = int(b["qadr"]), int(b["vadr"])
            return dict(label=f"{b.get('name', '?')} free base", body=i,
                        q_pos=[qa, qa + 1, qa + 2], q_rot=[qa + 3, qa + 4, qa + 5, qa + 6],
                        v_pos=[va + 3, va + 4, va + 5], v_rot=[va, va + 1, va + 2])
    q_pos, v_pos, q_rot, v_rot, body, name = [], [], [], [], -1, "?"
    for i, b in enumerate(jm["bodies"]):
        if "coupled" in b:                                 # a driven ("mimic") joint owns no coordinate:
            continue                                       # its qadr ALIASES the next owned dof
        qa, va = int(b["qadr"]), int(b["vadr"])
        prims = list(b["joints"]) if "joints" in b else [dict(type=b.get("joint"))]
        stop = False
        for k, prim in enumerate(prims):
            t = prim.get("type")
            if t in (None, "fixed"):                       # 0 own coordinates -> nothing to hold here
                continue
            if t in ("slide", "prismatic") and not q_rot:  # a base translation
                q_pos.append(qa + k); v_pos.append(va + k); body = i
                name = b.get("name") or name
            elif t in ("hinge", "revolute") and q_pos and not q_rot:
                q_rot.append(qa + k); v_rot.append(va + k); body = i   # the tilt closes a planar base
                name = b.get("name") or name
            else:                                          # a real internal joint: the base ends here
                stop = True
                break
        if stop:
            break
    if not q_pos:
        return None
    return dict(label=f"{name} planar base ({len(q_pos)}T+{len(q_rot)}R)", body=body,
                q_pos=q_pos, q_rot=q_rot, v_pos=v_pos, v_rot=v_rot)


def _base_world_dirs(jm, q, spec):
    """(3, n) -- the WORLD direction one unit of each base TRANSLATION dof moves the body in, measured by
    differencing the real FK (a translation coordinate enters the FK linearly, so a unit step is exact,
    not a finite-difference approximation)."""
    q = np.asarray(q, dtype=np.float64)
    p0 = fk_poses(jm, q)[int(spec["body"]), :3]
    out = np.zeros((3, len(spec["q_pos"])))
    for k, i in enumerate(spec["q_pos"]):
        q2 = q.copy()
        q2[i] += 1.0
        out[:, k] = fk_poses(jm, q2)[int(spec["body"]), :3] - p0
    return out


def _base_lifts_vertically(dirs):
    """True if the base translation dofs can produce a PURE vertical world translation -- what hanging
    the model needs. A base with no vertical freedom (a body that only slides in the floor plane) can't
    be hung, and the viewer disables the control instead of moving it sideways."""
    D = np.asarray(dirs, dtype=np.float64)
    if D.size == 0:
        return False
    t = np.array([0.0, 0.0, 1.0])
    x, *_ = np.linalg.lstsq(D, t, rcond=None)
    return bool(np.linalg.norm(D @ x - t) <= 1e-6)


def _model_lowest_z(jm, pose):
    """World z of the model's lowest CONTACT sphere -- the point that meets the floor, so it is what a
    "clearance above the ground" has to be measured from. A model that declares no contact geoms has no
    contact geometry to measure, and falls back to its lowest body ORIGIN (a proxy)."""
    contact = jm.get("contact") if isinstance(jm.get("contact"), dict) else {}
    geoms = contact.get("geoms") or []
    if geoms:
        return min(_geom_lowest_z(pose, g) for g in geoms)
    return float(np.min(np.asarray(pose)[:, 2]))


def _lift_to_clearance(jm, q, spec, clearance, dirs=None):
    """`(q_lifted, dz)`: a copy of `q` whose BASE TRANSLATION dofs are moved so the model's lowest point
    sits `clearance` metres above the floor, with the POSE itself -- every internal joint, and the base
    orientation -- untouched. The required world lift is mapped onto the base dofs by least squares over
    their measured world directions, so a plain (x,y,z) free base, myoleg26's rotated one and a planar 2D
    base are all handled by the same three lines."""
    q = np.asarray(q, dtype=np.float64).copy()
    D = _base_world_dirs(jm, q, spec) if dirs is None else np.asarray(dirs, dtype=np.float64)
    dz = float(clearance) - _model_lowest_z(jm, fk_poses(jm, q))
    target = np.array([0.0, 0.0, dz])
    x, *_ = np.linalg.lstsq(D, target, rcond=None)
    err = float(np.linalg.norm(D @ x - target))
    assert err <= 1e-6 * max(1.0, abs(dz)), (
        f"base dofs {spec['q_pos']} cannot translate this model vertically (residual {err:.3g} m) -- "
        f"there is nothing to hang it by")
    q[spec["q_pos"]] += x
    return q, dz


def _identity_pose(jm):
    """A valid default pose: zeros everywhere EXCEPT free/ball joint quaternions, which get the
    identity [1,0,0,0]. A plain zero vector would leave a free/ball quat = [0,0,0,0] (norm 0) and
    `fk_poses`'s normalize would divide by zero -- so the "else zeros" default must seed identity quats."""
    bodies = jm["bodies"]
    nq = 0
    for b in bodies:
        nq = max(nq, int(b["qadr"]) + _body_qdof(b))
    q = np.zeros(nq, dtype=np.float64)
    for b in bodies:
        qa = int(b["qadr"])
        j = b.get("joint")
        if j == "free":
            q[qa + 3] = 1.0     # free: [px,py,pz, qw,qx,qy,qz] -> qw at qa+3
        elif j == "ball":
            q[qa] = 1.0         # ball: [qw,qx,qy,qz] -> qw at qa
    return q


def _find_pose_file(dnmodel_path):
    """Sibling default-pose file: `<stem>_qk.txt`, falling back to progressively suffix-stripped
    stems (so fullbody_contact.dnmodel finds fullbody_qk.txt). Returns a Path or None."""
    p = pathlib.Path(dnmodel_path)
    stem = p.stem
    seen, cands = set(), []
    while stem and stem not in seen:
        seen.add(stem)
        cands.append(stem)
        parts = stem.rsplit("_", 1)
        stem = parts[0] if len(parts) == 2 and parts[1] in _STEM_SUFFIXES else ""
    for c in cands:
        f = p.with_name(f"{c}_qk.txt")
        if f.exists():
            return f
    return None


def _load_q(path):
    """Load a pose / trajectory as (T, nq): .txt (whitespace), .npy (nq | T,nq), .npz (key `q`, opt `dt`)."""
    path = pathlib.Path(path)
    dt = None
    if path.suffix == ".npz":
        d = load_record(path)                              # canonical reader (.npz or v2 .dnrec)
        q = np.asarray(d["q"], dtype=np.float64)
        dt = float(d["dt"]) if "dt" in d else None
    elif path.suffix == ".npy":
        q = np.asarray(np.load(path), dtype=np.float64)
    else:
        q = np.asarray(np.loadtxt(path), dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    assert q.ndim == 2, q.shape
    return q, dt


def _resolve_pose(dnmodel_path, jm, pose_override=None):
    """Choose the pose/trajectory (T, nq) to show for a `.dnmodel` + a human label: an explicit override,
    then the sibling `*_qk.txt`, else the identity-quaternion default."""
    if pose_override is not None:
        q, _dt = _load_q(pose_override)
        return q, f"pose={pathlib.Path(pose_override).name}"
    pose_file = _find_pose_file(dnmodel_path)
    if pose_file is not None:
        q, _dt = _load_q(pose_file)
        return q, f"pose={pose_file.name}"
    # STAND IT ON THE GROUND. The identity pose puts a free root at z = 0, so a biped's legs -- and
    # anything drawn on them, including the self-collision capsules -- sit BELOW the floor and are
    # hidden by it. Lift the base until the lowest contact sphere just touches z = 0, through the SAME
    # base-dof mapping the viewer's "hang root" uses: the lift goes on whichever base coordinates
    # actually point up in the world, not on "the third one". (myoleg26's free joint is ordered
    # (x, z, -y), so writing q[qadr+2] moved such a model SIDEWAYS.) A model with no base dofs, no
    # vertical base freedom, or no contact geoms is left exactly as it was.
    q = _identity_pose(jm)
    spec = _base_dof_spec(jm)
    geoms = (jm.get("contact") or {}).get("geoms", []) if isinstance(jm.get("contact"), dict) else []
    if spec is not None and geoms and _base_lifts_vertically(_base_world_dirs(jm, q, spec)):
        q, dz = _lift_to_clearance(jm, q, spec, 0.0)
        return q[None, :], f"pose=identity, standing (base lifted {dz * 1000:.0f} mm)"
    return q[None, :], "pose=identity(default)"


def _muscle_channels_for(jm, q, pose, activation=0.2, act_vec=None):
    """Muscle via-point polylines for a pose-only `.dnrec` so the viewer DRAWS the model's muscles
    (myoLeg / full body). Kinematic reference -> baseline activation, OR a live per-muscle activation
    vector (`act_vec`, shape (M,)) that colors the muscles by the running sim. Empty channels for a rigid
    model. Reuses the shared torch-free `rl_env_render.muscle_channels` (no viz-only fork)."""
    T = pose.shape[0]
    muscles = jm.get("muscles")
    if not muscles:
        return np.zeros((T, 0, 7), np.float32), np.zeros((T, 0, 4), np.float32)
    from diffneusim.viz.rl_env_render import muscle_channels          # lazy: a rigid model never imports it
    act_arr = None
    if act_vec is not None:
        act_arr = np.broadcast_to(np.asarray(act_vec, np.float64).reshape(1, -1), (T, len(muscles))).copy()

    class _Ref:                                          # npz-like shim (muscle_channels reads data["q"]/["activation"] + .files)
        def __init__(self, qq, aa):
            self._q = np.asarray(qq, np.float64); self._a = aa
            self.files = ["q"] + (["activation"] if aa is not None else [])

        def __getitem__(self, k):
            if k == "q":
                return self._q
            if k == "activation" and self._a is not None:
                return self._a
            raise KeyError(k)

        def __contains__(self, k):        # muscle_channels tests `"activation" in data` (dict-style, not .files)
            return k in self.files

    mtu, act, _ = muscle_channels(jm, _Ref(q, act_arr), pose.astype(np.float64),
                                  kinematic_reference=True, reference_activation=activation)
    return mtu.astype(np.float32), act.astype(np.float32)


def _dnmodel_to_dnrec(dnmodel_path, out_dnrec, pose_override=None):
    """Pose-only `.dnrec` from a `.dnmodel` (torch-free):
    FK the pose(s) through the real body tree + carry the model's `visual_geoms` + the muscle via-point
    polylines (so muscle models draw their muscles). Returns (jm, q, n_bodies, source_label)."""
    jm = load_dnmodel(dnmodel_path)
    bodies = render_bodies_from_visual_geoms(jm)  # fail-fast if the model carries no visual_geoms
    q, src = _resolve_pose(dnmodel_path, jm, pose_override=pose_override)
    q = np.asarray(q, np.float64)   # RAW pose (no viz-only knee coupling) -> faithful to the model/physics
    # A pose/reference must match this model's DOF layout, or FK silently misassigns qpos and renders a
    # garbage pose (e.g. a myoleg26 Ball reference nq=21 played on the compound 3-hinge variant nq=19).
    _qd = {"free": 7, "ball": 4, "hinge": 1, "revolute": 1, "slide": 1, "prismatic": 1, "fixed": 0}
    nq = max((int(b["qadr"]) + (sum(_qd[j["type"]] for j in b["joints"]) if "joints" in b
                                else _qd.get(b.get("joint"), 0))) for b in jm["bodies"])
    assert q.shape[1] == nq, (
        f"pose/reference nq={q.shape[1]} != model {pathlib.Path(dnmodel_path).stem!r} nq={nq} ({src}); the "
        f"trajectory does not match this model's DOF layout (a nq=21 Ball ref can't play on the nq=19 "
        f"compound hip, etc.). Pass a matching --ref/--pose.")
    T = q.shape[0]
    pose = np.stack([fk_poses(jm, q[t]) for t in range(T)]).astype(np.float32)  # (T, nb, 7)
    dt = float(jm["dt"]) if "dt" in jm else (1.0 / 60.0)
    mtu_poly, activation = _muscle_channels_for(jm, q, pose)
    write_dnrec(out_dnrec, pose,
                np.zeros((T, 0), np.float32),          # qvel
                mtu_poly, activation,
                np.zeros((T, 0), np.float32),           # contact
                bodies, dt, scene=pathlib.Path(dnmodel_path).stem, qpos=q.astype(np.float32),
                camera=dict(yaw=0.9, pitch=0.42, dist=1.75, z_lift=0.24) if T == 1 else None,   # all of a standing body: the general view cuts it at the neck
                ground_half_extent=motion_half_extent(pose, floor=2.5, margin=1.5), model=jm,
                com=com_track(jm, pose))               # COM-trail overlay (T key); pure kinematics from the pose
    return jm, q, pose.shape[1], src


def _read_physics(jm):
    """Physics options declared in the `.dnmodel` (dt, gravity, contact mode/params, solver, precision,
    muscle coupling). Only the RUNTIME-live ones (dt) feed step() without a reload; the rest are model
    facts (change them by editing the `.dnmodel` and re-dropping it -- the engine binds params per file)."""
    contact = jm.get("contact") if isinstance(jm.get("contact"), dict) else {}
    return dict(
        dt=float(jm["dt"]) if "dt" in jm else (1.0 / 600.0),
        gravity=list(jm.get("gravity", [0.0, 0.0, -9.81])),
        contact_mode=jm.get("contact_mode", jm.get("integrator", "explicit")),
        precision=jm.get("precision", "f32"),
        muscle_coupling=jm.get("muscle_coupling"),
        contact_params=contact.get("params"),
        solver=jm.get("solver", jm.get("options")),
    )


class ClipSource:
    """Resolves a path (`.dnmodel` | `.dnrec`) to a loadable `.dnrec` on disk + human-readable meta.
    A `.dnrec` is used verbatim; a `.dnmodel` is compiled to a `.dnrec` in a private temp dir (reused
    across reloads, removed when Python ends). For a `.dnmodel` the parsed model + initial pose + declared physics are stashed in
    the meta so the live engine (LiveSim) can be seeded from the exact same source."""

    def __init__(self):
        self._tmp = pathlib.Path(tempfile.mkdtemp(prefix="diffneusim_view_"))
        atexit.register(shutil.rmtree, self._tmp, ignore_errors=True)

    def resolve(self, path, pose_override=None):
        path = pathlib.Path(path)
        assert path.exists(), f"no such file: {path}"
        suffix = path.suffix.lower()
        if suffix in RECORD_SUFFIXES:
            clip = DnRec(str(path))
            meta = dict(kind="dnrec", n_bodies=clip.header["n_bodies"],
                        scene=clip.header.get("scene", ""), source="",
                        dnmodel_path=None, jm=None, q0=None, physics=None)
            return str(path), path, clip, meta
        if suffix in MODEL_SUFFIXES:
            out = self._tmp / (path.stem + ".dnrec")
            jm, q, nb, src = _dnmodel_to_dnrec(str(path), str(out), pose_override=pose_override)
            clip = DnRec(str(out))
            meta = dict(kind="dnmodel", n_bodies=nb, scene=path.stem, source=src,
                        dnmodel_path=str(path), jm=jm, q0=q[0].copy(), physics=_read_physics(jm))
            return str(out), path, clip, meta
        raise AssertionError(f"unsupported file type {suffix!r} (expected a body {MODEL_SUFFIXES} or a record {RECORD_SUFFIXES})")


# ----------------------------------------------------------------------------- live simulation
@lru_cache(maxsize=None)
def _live14_runs(dnmodel_path) -> bool:
    from diffneusim.engine.live14 import LiveSim14
    return LiveSim14.available(dnmodel_path)


def live14_runs(meta):
    """the shipped CPU engine runs this body (a shipped muscle body, its case present, a C++ compiler): diffneusim/engine/live14.py.
    Looked up once per model file: the panel asks for every picture, and the answer takes the body tables and a search of the PATH."""
    return bool(meta) and _live14_runs(meta.get("dnmodel_path"))


def live_sim_available(meta):
    """a live sim can start for the clip's body: the CPU engine runs it (live14_runs)"""
    return live14_runs(meta)


def make_live_sim(dnmodel_path, jm, q0_np):
    """the live sim: the shipped CPU engine on a shipped muscle body (diffneusim/engine/live14.py)"""
    from diffneusim.engine.live14 import LiveSim14
    return LiveSim14(dnmodel_path, jm, q0_np)


# ----------------------------------------------------------------------------- headless shot
def render_shot(clip_path, out_png, frame=0, width=1280, height=720,
                muscles="auto", geom_groups=None, camera="auto", dist_scale=1.0, hud=True, look="academic", **realistic):
    """Render ONE frame of a clip to a PNG via the shared offscreen renderer (no window needed).
    Uses the identical camera/muscle/ground policy as to_mp4, so the still matches the mp4 look.

    The muscle/group/camera arguments are RenderOptions fields, passed through here because a `.dnmodel`
    has to come through this module's ClipSource first. Without them a model shot was stuck at muscles-on and the
    scene's default framing -- which hides exactly what a collider shot is for (the muscle volumes cover
    the capsules, and a default camera puts a leg model in the middle distance). `realistic`: that look's own
    options (place, skin, ...)."""
    from diffneusim.viz import renderer
    opt = renderer.RenderOptions(width=width, height=height, muscle=muscles, geom_groups=geom_groups,
                                 camera=camera, dist_scale=dist_scale, hud=hud, look=look, **realistic)
    prefix = str(pathlib.Path(out_png).with_suffix(""))
    written = renderer.snapshots(clip_path, prefix, frames=[int(frame)], opt=opt)
    pathlib.Path(written[0]).replace(out_png)                  # the name asked for, not the renderer's <prefix>_f<frame>.png
    return str(out_png)


_ACCEPTS_FIRST_MOUSE_IMP = None


def _install_accepts_first_mouse():
    """macOS: give pyglet's content view ``-acceptsFirstMouse: == YES`` so the FIRST click on an inactive
    window is delivered to the app (camera orbit / buttons) instead of being swallowed just to focus the
    window -- the "have to double-click first" symptom. Idempotent; keeps the IMP alive (ObjC would call a
    garbage-collected callback and crash). No-op / guarded off macOS or if the class isn't registered yet."""
    global _ACCEPTS_FIRST_MOUSE_IMP
    if _ACCEPTS_FIRST_MOUSE_IMP is not None or sys.platform != "darwin":
        return
    import pyglet.window.cocoa.pyglet_view  # noqa: F401 -- ensures the PygletView ObjC class is registered
    from pyglet.libs.darwin.cocoapy import runtime
    cls = runtime.get_class('PygletView')
    if not cls:
        return
    def _yes(self, cmd, event):            # -(BOOL)acceptsFirstMouse:(NSEvent*)  encoding B@:@
        return True
    _ACCEPTS_FIRST_MOUSE_IMP = runtime.add_method(cls, b'acceptsFirstMouse:', _yes, b'B@:@')


# ----------------------------------------------------------------------------- a second record over the first
def _x11_drops(window):
    """A function to call once a frame, so that files dropped on an X11 window arrive. pyglet has the names of the files sent to it as a SelectionNotify
    event, which its own loop reads and the one moderngl-window runs (Window.dispatch_events) leaves in the queue. And pyglet 2.1 fails on a source
    that offers three kinds of data or fewer, whose names stand in the message itself."""
    from ctypes import byref
    from pyglet.libs.x11 import xlib
    many, event = window._event_drag_enter, xlib.XEvent()

    def enter(ev):
        said = ev.xclient.data.l
        if said[1] & 1:                                  # more than three: a list on the source's window
            return many(ev)
        uri = window._xdnd_atoms["text/uri-list"]
        window._xdnd_source, window._xdnd_version, window._xdnd_format = said[0], said[1] >> 24, uri if uri in said[2:5] else None
    window._event_drag_enter = enter

    def take():
        while xlib.XCheckTypedWindowEvent(window._x_display, window._window, xlib.SelectionNotify, byref(event)):
            window.dispatch_platform_event(event)
    return take


def ghost_of(clip, rec):
    """`rec` as a second body in the scene of `clip` (render.ExtraClip): see-through and blue, at the same moments, and starting from the same spot."""
    from diffneusim.viz.render import ExtraClip
    if clip.n_frames > 1 and rec.n_frames > 1 and abs(rec.dt - clip.dt) > 1e-9:
        rec = rec.retimed(np.arange(int((rec.n_frames - 1) * rec.dt / clip.dt + 1e-6) + 1) * clip.dt, clip.dt)
    rec = copy.copy(rec)
    clear = lambda g: dict(g, rgba=[*g.get("rgba", (0.8, 0.8, 0.85))[:3], 0.3])  # noqa: E731 -- what has alpha < 1 is drawn see-through
    rec.header = dict(rec.header, bodies=[dict(b, geoms=[clear(g) for g in b.get("geoms", [])]) for b in rec.header["bodies"]])
    spot = lambda c: c.pose()[0][c.figure, :2].mean(axis=0)  # noqa: E731
    return ExtraClip(rec, offset=(*map(float, spot(clip) - spot(rec)), 0.0), tint=(0.35, 0.62, 1.0), muscle="off")


# ----------------------------------------------------------------------------- interactive window
def _run_window(init_path, pose_override, width, height, start_frame, selftest_out=None, start_sim=False,
                start_bake_frames=None, start_hang=None, ghost=None, **look):
    """`look`: fields of RenderOptions (looks.options)."""
    from importlib.util import find_spec
    if find_spec("moderngl_window") is None or find_spec("imgui_bundle") is None:
        old = "" if sys.version_info >= (3, 11) else f", on Python 3.11 or later (this is {sys.version_info[0]}.{sys.version_info[1]})"
        raise SystemExit(f'the viewer\'s window needs the gui extra: pip install "diffneusim[gui]"{old}')
    import moderngl_window as mglw
    from diffneusim.viz import looks, person, places, renderer, signals, sky
    from diffneusim.viz.gui import CLICK, Gui
    from diffneusim.viz.render import _wipe_of, recorded_groups

    class Viewer(mglw.WindowConfig):
        gl_version = (3, 3)
        title = "diffneusim viewer"
        window_size = (width, height)
        aspect_ratio = None
        resizable = True
        VIEWS = {"Front": (0.0, 0.1), "Side": (-np.pi / 2, 0.1), "Rear": (np.pi, 0.1), "Top": (-np.pi / 2, 1.5)}      # yaw, pitch; a body walks along x
        SPEEDS = 0.1, 2.0

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.wnd.exit_key = None             # Escape is ours: it stops a bake first
            self._src = ClipSource()
            self.ctx.gc_mode = "auto"            # a scene that is replaced hands its GPU memory back
            self._opt = renderer.RenderOptions(**look)
            self._fields = {self._opt.place: self._opt.place_at}       # where the places' fields were put
            self.scene = None
            self._job = None                     # what takes a few seconds, run after a frame that says so: [text, function, announced]
            self._next = None                    # the options it brings, so keys pressed meanwhile go on from there
            self._px = self.wnd.buffer_size[0] / max(1, self.wnd.size[0])      # framebuffer pixels per point of the window (retina: 2)
            self._canvas = None                  # what the scene is drawn into: the window's size, four samples a pixel
            self._note = "", 0.0                 # a line of text in the corner, and until when
            # playback and input
            self.frame = float(start_frame)
            self.playing = True
            self.speed = 1.0
            self.loop = [0, 0]                   # the first and last frame that play
            self.follow = False                  # keep the camera's target on the centre of mass (orbit and zoom still work)
            self.ghost = None                    # the second record: its name, curves, and whether it shows
            self.dropped = None                  # a record that waits for an answer: open it, or compare?
            self.coloured = True                 # muscles by their activation
            self._drag = None                    # "orbit" | "pan"
            self._press = (0, 0)
            self._shift = False
            self._mouse_xy = (0, 0)
            self._selftest_out = selftest_out    # smoke test: capture the window framebuffer + auto-close
            self._render_count = 0
            self._activated = False              # macOS: bring the window to the foreground once (see on_render)
            self._capture_pending = False
            # idle throttle: moderngl-window redraws the (heavy) scene EVERY vsync tick, so a static view
            # still pins the GPU and drains the battery. When nothing is animating and there's been no input
            # for a moment, sleep in on_render to cap the redraw rate way down (a big battery win); any input
            # or animation instantly restores full framerate. Times in seconds; rates in fps.
            self._take_drops = _x11_drops(self.wnd._window) if hasattr(getattr(self.wnd, "_window", None), "_xdnd_atoms") else None
            self._last_input_t = time.perf_counter()
            self._idle_after = 0.4              # grace before throttling (keeps interaction snappy)
            self._idle_fps = 6.0                # cap while briefly idle
            self._deep_idle_after = 5.0         # after this long idle, throttle harder
            self._deep_idle_fps = 2.0
            # live-sim state: the shipped CPU engine, off by default
            self.sim = None              # LiveSim | None
            self.sim_running = False
            self.sim_dt = 1.0 / 600.0    # the model's own step, set on load
            self._sim_budget = 0.0       # wall-clock pacing accumulator
            self._sim_cap = 8            # max engine steps per frame (never block the UI / never fake speed)
            self._bake_target = 300      # frames to pre-compute (--bake N)
            self._bake_substeps = 8      # engine steps per recorded frame (set from dt on load: replay in real time)
            self._reset_bake_state()
            # posing a body by hand (a .dnmodel only)
            self._joint_ctl = []               # its coordinates (signals.coordinates)
            self.joint_names, self.muscle_names = [], []
            self._ctrl_q = None                # (nq,) the pose
            self._ctrl_u = np.zeros(0)         # (nm,) per-muscle activation / excitation in [0,1]
            self._live_q = None                # the live simulation's q, once a frame
            # muscle-follow throttle for a JOINT drag: rebuilding all muscle via-points is cheap on a small
            # model (myoLeg ~2 ms) but not on full body (~24 ms), so during a drag we recompute muscles only
            # once at least the LAST rebuild's own duration has elapsed (<=50% duty cycle) -- self-tuning, so
            # light models follow every frame (no lag) and heavy models stay smooth.
            self._ctrl_last_muscle_t = 0.0     # perf_counter of the last in-drag muscle rebuild
            self._ctrl_muscle_ms = 0.0         # measured cost (ms) of the last muscle rebuild
            self._pose_dirty = False           # a joint/muscle edit is pending -> applied ONCE per render frame
            # root suspension ("hang the model in the air", Y): live physics makes an unsupported model
            # FALL, which hides the very thing a muscle/joint inspection wants to see. Hanging holds the
            # model's floating-base coordinates at a fixed floor clearance -- a kinematic clamp re-applied
            # after every engine step (LiveSim.set_pin), so the internal joints, muscles and contacts run
            # the normal physics while the body cannot go anywhere. Per model, no per-model constants:
            # the base dofs and their world directions come off the loaded .dnmodel (_base_dof_spec).
            self._hang = False
            self._hang_clear = 0.30            # target floor clearance (m) under the model's lowest point
            self._hang_hold_rot = True         # hold the base ORIENTATION too (a test stand) vs let it swing
            self._base_spec = None             # base-dof descriptor of the loaded model (None = nothing to hold)
            self._base_dirs = None             # (3, n) world direction of each base translation dof
            scale = self.screen_scale
            if scale > 1:                        # as large as on a plain screen, if there is room
                screen = self.wnd._window.screen
                self.wnd.size = w, h = [int(min(a * scale, 0.9 * b)) for a, b in zip(self.wnd.size, (screen.width, screen.height))]
                self.wnd.position = screen.x + (screen.width - w) // 2, screen.y + (screen.height - h) // 2
            self.gui = Gui(self, scale)
            self.load(init_path, pose_override=pose_override)
            assert self.scene is not None, f"nothing to show: {init_path}"
            if ghost is not None:
                self.set_ghost(ghost)
            if start_hang is not None:           # --hang: suspend FIRST, so a --sim/--bake seeds from it
                self._hang_clear = float(start_hang)
                self.toggle_hang()
            if start_bake_frames:                # --bake N: launch straight into a bake -> instant replay
                self._bake_target = int(start_bake_frames)
                self._start_bake()
            elif start_sim or selftest_out:      # --sim: launch straight into live simulation; the smoke test runs it too
                self.toggle_sim()

        # --- what is shown now ------------------------------------------------
        @property
        def moving(self) -> bool:
            """Is a record (or a bake) shown, with frames to go through?"""
            return self.sim is None and not self._baking and self.clip.n_frames > 1

        @property
        def now(self) -> int:
            """The frame that shows; a live simulation and a pose write theirs into the first."""
            return min(int(self.frame), self.clip.n_frames - 1) if self.moving else 0

        @property
        def status(self) -> str:
            """What the bar says when there is no time line."""
            if self._baking:
                return f"Computing frame {self._bake_i} of {self._bake_target} (Esc stops)"
            if self.sim is not None:
                return f"Live simulation, {self.sim.n_steps * self.sim_dt:.2f} s" + ("" if self.sim_running else ", paused")
            return "Drop a record (.dnrec) here to play it"

        @property
        def message(self) -> str:
            return self._job[0] + " …" if self._job is not None else self._note[0] if time.perf_counter() < self._note[1] else ""

        def notice(self, text):
            """Say something in the corner for a few seconds, and in the terminal."""
            print(text)
            self._note = text, time.perf_counter() + 4.0

        def seek(self, frame):
            self.playing, self.frame = False, float(np.clip(frame, 0, self.clip.n_frames - 1))

        def set_loop(self, end, frame):
            """The first (end 0) or last (1) frame that plays."""
            n = self.clip.n_frames - 1
            self.loop[end] = int(np.clip(round(frame), *((0, self.loop[1] - 1) if end == 0 else (self.loop[0] + 1, n))))

        # --- (re)load a file ------------------------------------------------
        def load(self, path, pose_override=None):
            try:
                clip_path, orig_path, clip, meta = self._src.resolve(path, pose_override=pose_override)
            except Exception as e:                       # a bad/unrenderable model must not kill the viewer
                self.notice(f"could not load {pathlib.Path(path).name}: {e}")
                return
            self.clip_path = clip_path
            self.orig_path = pathlib.Path(orig_path)
            self.meta = meta
            self.ghost, self._job, self._next = None, None, None
            self._opt = dataclasses.replace(self._opt, extra_clips=None)
            self.sim, self.sim_running, self._sim_budget = None, False, 0.0
            self._reset_bake_state()
            self._hang = False                   # a different model is not silently left hanging
            self._ctrl_q = self._base_spec = self._base_dirs = self._live_q = None
            self._ctrl_u = np.zeros(0)
            self._install_clip(clip, reset_cam=True)
            if meta.get("physics"):
                self.sim_dt = float(meta["physics"]["dt"])
            self._bake_substeps = max(1, round((1.0 / 60.0) / max(self.sim_dt, 1e-9)))  # ~real-time replay
            self.name = next((name for name, p in model.bodies().items() if p == self.orig_path), self.orig_path.stem)
            self.wnd.title = f"{self.name} - diffneusim"
            print(f"loaded {self.orig_path.name}: {meta['kind']} scene={meta['scene']} "
                  f"frames={clip.n_frames} bodies={meta['n_bodies']} "
                  f"channels={list(clip.channels)} {meta['source']}")

        def _install_clip(self, clip, reset_cam):
            """Swap in a clip (loaded file OR a freshly baked trajectory) and rebuild the render Scene from
            it, WITHOUT touching `self.meta` -- so a bake keeps the source `.dnmodel` meta (for re-baking /
            live-sim) while replaying the recorded frames. `reset_cam` refits the camera (a fresh file), or
            leaves it put (a bake, so the view doesn't jump)."""
            if getattr(self, "clip", clip) is not clip:
                self._opt = dataclasses.replace(self._opt, clothes=None)      # they were solved for the record before
            self.clip = clip
            self._plain = None                   # the activations of a body at rest: what `coloured` off shows
            self._open_scene(self._opt)
            gc.collect()                         # the scene before this one
            self.fps_clip = 1.0 / clip.dt if clip.dt > 0 else 60.0
            self.frame = min(self.frame, max(0, clip.n_frames - 1))
            self.loop = [0, clip.n_frames - 1]
            self.curves = signals.Curves(clip)
            self._build_dof_controls()
            self.gui.new_clip()
            if reset_cam:                        # a body that goes somewhere is followed, else it would be small
                com = self.scene.com
                self.follow = com is not None and len(com) > 1 and float(np.ptp(com[:, 0, :2], axis=0).max()) > 1.5
                self.reset_camera()
            self.wnd.use()                       # the new scene drew into textures of its own

        def _open_scene(self, opt):
            """The renderer's scene for this clip and these options."""
            self.scene = s = renderer.make_scene(self.ctx, self.clip, self._worn(opt))
            self._lay_wipe(self._worn(opt))
            s.show_hud = False                   # the captions belong to stills and films
            jm = self.clip.header.get("model")
            if s.com is None and jm is not None:
                s.com = signals.centre_of_mass(jm, self.clip.pose())[:, None].astype(np.float32)
            self._opened = self._switches()

        # --- the ghost --------------------------------------------------------
        def set_ghost(self, path):
            """A second record over this one, see-through and in step with it; None takes it away."""
            extra = self.ghost = None
            if path is not None:
                try:
                    rec = DnRec(str(path))
                except (AssertionError, OSError, ValueError) as e:             # not a record: the window goes on
                    self.notice(f"could not load {pathlib.Path(path).name}: {e}")
                    return
                extra = [ghost_of(self.clip, rec)]
                self.ghost = types.SimpleNamespace(name=pathlib.Path(path).name, curves=signals.Curves(rec), shown=True)
            self._set_look(extra_clips=extra)

        def show_ghost(self, on):
            self.ghost.shown = on
            for other in self.scene._extras:
                other["enabled_geom_groups"] = recorded_groups(other["clip"]) if on else set()

        # --- the look, the place and the skin ---------------------------------
        def _can_dress(self):
            return person.fits(self.clip.header.get("model"))

        def _worn(self, opt):
            """The options for this clip: skin only where it fits."""
            return opt if opt.look == "realistic" and self._can_dress() else dataclasses.replace(opt, skin="off", clothes=None, skin_picture=None, wipe=None)

        def _later(self, text, job):
            """Run `job` after the next frame, which says `text`: it holds the window up for a few seconds."""
            self._job = [text, job, False]

        def _run_job(self):
            text, job, announced = self._job
            if not announced:                    # this frame shows the text, the next one does the work
                self._job[2] = True
                return
            self._job = self._next = None
            try:
                job()
            except sky.UnreadablePhoto as e:     # what was shown stays
                self.notice(f"{text}: {e}")
            self.wnd.use()                       # the job drew into textures of its own

        def _switches(self):
            s = self.scene
            return dict(show_shadow=s.show_shadow, show_trail=s.show_trail, show_contact=s.show_contact, muscle_mode=s.muscle_mode,
                        fascicle_strength=s.fascicle_strength, muscle_bundle=s.muscle_bundle, enabled_geom_groups=set(s.enabled_geom_groups))

        def _set_look(self, **change):
            """Another look, place, skin or ghost around the same clip. Each look opens with its own switches and view; what was changed by hand stays."""
            opt = dataclasses.replace(self._next or self._opt, **change)
            if "place" in change:                # a place one comes back to has its field where it was; the azimuth of a room's is that of the room
                at = self._fields.get(opt.place)
                walls = at is not None and len(at) == 3 and places.get(opt.place).room is not None
                opt = dataclasses.replace(opt, place_at=at, place_yaw=None if walls else opt.place_yaw)
            self._next = opt

            def job():
                if opt.look == "realistic" == self._opt.look and opt.extra_clips is self._opt.extra_clips:
                    if opt.place != self._opt.place:
                        self.scene.set_place(opt.place)
                        self.scene.realistic.lay(opt.place_yaw, opt.place_at)
                    worn = self._worn(opt)
                    self.scene.set_wipe(None)
                    self.scene.set_skin(worn.skin)
                    self._lay_wipe(worn)
                    self._opt = opt
                else:
                    old, now = self.scene, self._switches()
                    mine = {k: v for k, v in now.items() if v != self._opened[k]}
                    seen = self._view_key() == self._view_opened
                    self._open_scene(opt)
                    self._opt = opt
                    self.scene.show_state_of(old)                       # sliders, the hang and a live simulation write what they show into the scene
                    for k, v in mine.items():
                        setattr(self.scene, k, v)
                    if self.ghost is not None:
                        self.show_ghost(self.ghost.shown)
                    if seen:
                        self.reset_camera()
                gc.collect()
                print(f"look: {opt.look}" + (f", {places.get(opt.place).label}, skin {self.scene.skin}" if opt.look == "realistic" else ""))
            self._later("preparing " + ("the skin" if "skin" in change else "the ghost" if "extra_clips" in change else
                                        places.get(opt.place).label if opt.look == "realistic" else opt.look), job)

        def _next_of(self, what):
            """The next look, place or skin."""
            every = {"look": looks.LOOKS, "place": tuple(places.PLACES), "skin": looks.SKINS}[what]
            opt = self._next or self._opt
            now = getattr(opt, what)
            new = every[(every.index(now) + 1) % len(every)] if now in every else every[0]
            if what != "look" and opt.look != "realistic":
                self.notice(f"{what}: needs the realistic look (L)")
            elif what == "skin" and not self._can_dress():
                self.notice("skin: needs a full-body model")
            else:
                self._set_look(**({"skin": new, "wipe": None} if what == "skin" else {what: new}))

        def _lay_wipe(self, opt):
            """The options' line between open and dressed: a share of what no panel covers."""
            if self.scene.realistic is not None:
                line = _wipe_of(opt.wipe, float(self.clip.dt))
                self.scene.set_wipe(line and (lambda f: line(f) * self.gui.free[0] / self.wnd.size[0]), opt.wipe_skin)

        @property
        def open_share(self) -> float:
            """The share of the picture, from the left, that shows a dressed person open: bones and muscles. 1 without skin."""
            if self._opt.skin == "off":
                return 1.0
            line = _wipe_of(self._opt.wipe, float(self.clip.dt))
            return 0.0 if line is None else min(max(float(line(self.now)), 0.0), 1.0)

        @open_share.setter
        def open_share(self, share):
            share = min(max(float(share), 0.0), 1.0)
            if (self._next or self._opt).skin != "human":
                self._set_look(skin="human", wipe=share or None)
            else:
                self._opt = dataclasses.replace(self._opt, wipe=share or None)
                if self._next is not None:
                    self._next = None
                    self._set_look(skin="human", wipe=share or None)    # the skin is still on its way
                else:
                    self._lay_wipe(self._opt)

        # --- posing a body ----------------------------------------------------
        def _build_dof_controls(self):
            """The names of the clip's joints and muscles, and for a `.dnmodel` the pose and the activations that sliders change; a bake keeps those."""
            jm, q0 = self.meta["jm"], self.meta["q0"]
            body = jm or self.clip.header.get("model")
            self._joint_ctl = [c for c in signals.coordinates(body) if jm is not None or c["name"] in self.curves] if body is not None else []
            self.joint_names = [c["name"] for c in self._joint_ctl]
            muscles = (body or {}).get("muscles") or []
            n = 0 if self.scene.mtu_poly is None else self.scene.mtu_poly.shape[1]
            self.muscle_names = [muscles[i].get("name", f"muscle {i}") if i < len(muscles) else f"muscle {i}" for i in range(n)]
            if jm is not None and self._ctrl_q is None:
                self._ctrl_u = np.zeros(len(muscles))             # start relaxed (0 = passive)
                self._base_spec = _base_dof_spec(jm)              # the floating base the Y key hangs the model by
                if self._base_spec is not None:
                    self._base_dirs = _base_world_dirs(jm, q0, self._base_spec)
                self._ctrl_q = np.asarray(q0, dtype=np.float64).copy()

        def coordinate(self, kind, i):
            """A "joint" or "muscle" by its number: its value now, a slider's ends, how it is written, and what changes it (None: nothing here can).
            Angles are in degrees."""
            posing = self.meta["jm"] is not None and self.clip.n_frames == 1 and not self._baking
            if kind == "muscle":
                if posing:
                    return self._ctrl_u[i], 0.0, 1.0, "%.2f", lambda v: self.set_muscle(i, v)
                return float(self.scene.activation[self.now, i, 0]), 0.0, 1.0, "%.2f", None
            c = self._joint_ctl[i]
            k, form = (180.0 / np.pi, "%.1f°") if c["kind"] != "slide" else (1.0, "%.3f m")
            if self.sim is not None:                       # its state; of a joint with a PD motor the target, which can be moved
                posing = posing and self.sim.pd is not None and c["kind"] != "turn" and c["q"] in self._pd_qadr()
            if posing or self.sim is not None:
                value = k * float(signals.get(c, self._ctrl_q if posing else self._live_q))
            else:
                value = float(self.curves[c["name"]][self.now])
            value = 0.0 if abs(value) < 0.05 / (1.0 if k != 1.0 else 100.0) else value             # not "-0.0"
            return value, k * c["lo"], k * c["hi"], form, (lambda v: self.set_joint(i, v / k)) if posing else None

        def set_joint(self, i, value):
            """Pose a joint [rad, m]; in a live simulation it moves the target of the joint's PD motor."""
            signals.put(self._joint_ctl[i], self._ctrl_q, value)
            if self.sim is not None:
                self.sim.set_pd_targets(self._ctrl_q)
            self._pose_dirty = True

        def set_muscle(self, i, value):
            """A muscle's activation: its colour in a pose, its excitation in a live simulation."""
            self._ctrl_u[i] = min(1.0, max(0.0, float(value)))
            self._pose_dirty = True

        def reset_pose(self):
            self._ctrl_q[:] = np.asarray(self.meta["q0"], dtype=np.float64)
            self._ctrl_u[:] = 0.0
            self._hang, self._pose_dirty = False, True

        def _pd_qadr(self):
            """The q indices a PD actuator drives (the model's `actuators` block), as a set."""
            return {int(a["qadr"]) for a in self.meta["jm"].get("actuators", [])}

        def _cap_cpu_pd_dt(self):
            """A PD model on the CPU ext keeps dt <= 1 ms: that path steps contact explicitly and cannot take the PD's
            dt * kd armature fold. At the G1's own 5 ms it bounces and diverges; at 1 ms its root height follows
            MuJoCo's (implicitfast, 5 ms) to ~5 mm over the first second of a PD hold."""
            fd = getattr(self.sim, "fixed_dt", None)   # the CPU engine steps its model's substep only (live14.py)
            if fd is not None and self.sim_dt != fd:
                print(f"live-sim on {self.sim.label}: dt {self.sim_dt:.1e} -> {fd:.1e} (the model's substep)")
                self.sim_dt = fd
                self._bake_substeps = max(1, round((1.0 / 60.0) / self.sim_dt))
            if self.sim.pd is not None and self.sim.backend == "cpu" and self.sim_dt > 1e-3:
                print(f"PD model on the CPU ext: dt {self.sim_dt:.1e} -> 1.0e-03 (explicit contact and PD damping)")
                self.sim_dt = 1e-3
                self._bake_substeps = max(1, round((1.0 / 60.0) / self.sim_dt))

        def _maybe_apply_pose_edit(self):
            """Apply a pending pose/muscle edit ONCE per render frame (coalesced). FK is cheap and always
            runs; the ~2-24 ms muscle via-point rebuild is SKIPPED ENTIRELY when the muscle render is off
            (that was the joint-drag lag "even with muscles off"), and during a drag is throttled to <=50%
            of its own cost so a heavy model still drags smoothly (a later frame catches the muscles up)."""
            if not self._pose_dirty or self._ctrl_q is None or self.sim is not None or self._baking:
                return
            if self.scene.poses.shape[0] != 1:                     # only the static single-frame pose is editable
                self._pose_dirty = False
                return
            self._pose_dirty = False
            muscles = self.scene.muscle_mode != "off"
            if muscles and self.gui.dragging:
                now = time.perf_counter()
                if (now - self._ctrl_last_muscle_t) * 1000.0 < self._ctrl_muscle_ms:
                    muscles = False                                # skip this frame; revisit to refresh muscles
                    self._pose_dirty = True
                else:
                    self._ctrl_last_muscle_t = now
            self._refresh_pose_edit(muscles=muscles)

        def _refresh_pose_edit(self, muscles=True):
            """Push the editable kinematic pose `_ctrl_q` (+ `_ctrl_u` muscle colours) into the Scene.
            Only meaningful for a static single-frame dnmodel pose that no live-sim / bake owns -- so it is
            a no-op during live-sim, baking, or trajectory playback (those drive frame 0 themselves)."""
            if (self._ctrl_q is None or self.sim is not None or self._baking
                    or self.scene.poses.shape[0] != 1):
                return
            jm = self.meta["jm"]
            qc = self._ctrl_q
            self.scene.poses[0, :, :] = fk_poses(jm, qc).astype(np.float32)
            # rebuild muscle via-points ONLY when the muscles are actually drawn (mode != off) -- the whole-
            # model rebuild is the expensive part, and computing it for a hidden overlay is pure waste.
            if (muscles and self.scene.muscle_mode != "off"
                    and self.scene.mtu_poly is not None and self.scene.mtu_poly.shape[1] > 0):
                _t = time.perf_counter()
                mtu, act = _muscle_channels_for(jm, qc[None, :], self.scene.poses[0][None, :],
                                                act_vec=(self._ctrl_u if self._ctrl_u.size else None))
                self.scene.mtu_poly[0] = mtu[0]
                if self.scene.activation is not None:
                    self.scene.activation[0] = act[0]
                self.scene.mark_muscle_dirty()
                self._ctrl_muscle_ms = (time.perf_counter() - _t) * 1000.0   # feeds the drag throttle above

        # --- root suspension: hang the model in the air (Y) ------------------
        def _hang_why_not(self):
            """Empty when this model can be hung, else the short reason."""
            if self.meta["kind"] != "dnmodel":
                return "needs a .dnmodel"
            if self._base_spec is None:
                return "no floating base"
            if not _base_lifts_vertically(self._base_dirs):
                return "base has no vertical dof"
            return ""

        def toggle_hang(self):
            """Suspend the model by its floating base, or release it (releasing
            leaves it where it hangs -- the next step drops it from there, same as stopping the sim)."""
            if self._baking:                         # the pin is part of the physics being recorded
                self.notice("frames are being computed: Esc stops that first")
                return
            if self._hang:
                self._hang = False
                if self.sim is not None:
                    self.sim.set_pin(None)
                return
            why = self._hang_why_not()
            if why:
                self.notice(f"cannot hang this: {why}")
                return
            self._hang = True
            self._hang_refit()

        def _hang_refit(self):
            """Fit the suspension to the CURRENT pose: lift the base until the model's lowest point sits
            `_hang_clear` above the floor, then hold those base coordinates -- as a pin the engine step
            cannot move (live-sim / bake) and/or on the static editable pose (which is also what a later
            live-sim seeds from). Re-called whenever the clearance or the hold-orientation setting
            changes and after a sim (re)start / reset, so the pin always matches the pose it was hung in.
            A no-op when nothing is hanging."""
            if not self._hang or self._base_spec is None:
                return
            jm, spec = self.meta["jm"], self._base_spec
            live = self.sim is not None
            if not live and self._ctrl_q is None:
                return
            if live and not self.sim.finite():       # a diverged qpos has no lowest point to measure
                self.notice("the simulation has diverged: start it again (R) first")
                return
            q = self.sim.q_np().astype(np.float64) if live else np.asarray(self._ctrl_q, np.float64)
            qh, dz = _lift_to_clearance(jm, q, spec, self._hang_clear)   # dirs measured at THIS pose
            q_idx = list(spec["q_pos"]) + (list(spec["q_rot"]) if self._hang_hold_rot else [])
            v_idx = list(spec["v_pos"]) + (list(spec["v_rot"]) if self._hang_hold_rot else [])
            if live:
                self.sim.set_pin(q_idx, qh[q_idx], v_idx)
                self._push_sim_pose()                 # show the lift immediately, even while paused
            else:
                self._ctrl_q[:] = qh
                self._pose_dirty = True
            print(f"root hang ON: {spec['label']} held at {self._hang_clear:.2f} m clearance "
                  f"(lifted {dz * 1000:+.0f} mm), orientation "
                  f"{'held' if self._hang_hold_rot else 'free (swings from the pin)'}")

        # --- live simulation: the shipped CPU engine ---------------------------
        def toggle_sim(self):
            """Start/stop live physics on the shipped CPU engine (diffneusim/engine/live14.py). dnmodel-only. An unsupported CPU model is reported and the tool stays a viewer."""
            if self._baking:                         # a bake owns the sim; don't yank it out mid-record
                self.notice("frames are being computed: Esc stops that first")
                return
            if self.sim is not None:                 # already live -> stop, FREEZE at the current pose
                self.sim = None
                self.sim_running = False
                # keep the last simulated pose (bones AND muscles stay put) rather than snapping back to
                # the loaded model pose -- stopping should freeze the result, not teleport to reset.
                return
            if self.meta["kind"] != "dnmodel":
                self.notice("a live simulation needs a body (.dnmodel), not a record")
                return
            if not live_sim_available(self.meta):
                self.notice("no live simulation: it runs the shipped muscle bodies (models/BODIES.toml) and needs a C++ compiler (CXX) once")
                return
            try:
                self.sim = make_live_sim(self.meta["dnmodel_path"], self.meta["jm"],
                                   self._ctrl_q if self._ctrl_q is not None else self.meta["q0"])
            except Exception as e:                              # e.g. CPU ext has no backend for this size
                self.notice(f"live simulation not started: {e}")
                self.sim = None
                return
            self._cap_cpu_pd_dt()
            self.sim.dt = self.sim_dt
            self.sim_running = True
            self._sim_budget = 0.0
            self.scene._trail_pts = []           # fresh COM track for this live-sim run (T-key overlay)
            # live contact-force arrows: the dnmodel clip carries no contact channel, so allocate one
            # (1, ncon, 7) and drive it from the engine's own contact force each step (see _sim_advance).
            # Default ON so contacts are visible immediately; the F key still hides them.
            if self.sim.ncon > 0:
                self.scene.contact = np.zeros((1, self.sim.ncon, 7), np.float32)
                self.scene.show_contact = True
            print(f"live-sim ON [{self.sim.backend}]: {self.meta['scene']} nq={self.sim.nq} nv={self.sim.nv} "
                  f"muscles={self.sim.nm} contacts={self.sim.ncon} dt={self.sim_dt:.2e}")
            self._hang_refit()                   # a fresh LiveSim carries no pin: re-install it if hung

        def _sim_advance(self, frametime):
            """Wall-clock-paced forward stepping of the real engine. Steps to consume the elapsed wall
            time (x speed) at the true engine rate -- capped per frame so a heavy model just runs in
            slow motion (its real speed) instead of blocking the UI. Then push the live qpos into the
            Scene pose buffer, FK'd through the same body tree as playback."""
            self.sim.dt = self.sim_dt
            if self.sim.has_muscle:                        # per-muscle drive from the sliders
                self.sim.excitation_vec = self._ctrl_u if self._ctrl_u.size == self.sim.nm else None
            self._sim_budget += frametime * self.speed
            nsteps = min(self._sim_cap, int(self._sim_budget / max(self.sim_dt, 1e-6)))
            self._sim_budget -= nsteps * self.sim_dt
            for _ in range(nsteps):
                self.sim.step(self.sim_dt)
                if not self.sim.finite():
                    self.sim_running = False
                    self.notice(f"the simulation diverged at step {self.sim.n_steps}: paused")
                    return           # freeze at the last good pose; NEVER FK / muscle-channel a non-finite
                    #                  qpos (the via-points collapse -> muscle_channels asserts -> viewer dies)
            # FK the engine's live qpos and drive the Scene's frame-0 pose buffer (same visual_geoms path).
            # FAITHFUL: the RAW engine qpos is shown -- no viz-only correction. (The free knee-glide dofs
            # drift under load = a real model gap; the viewer must show it, not hide it. Fix belongs in the
            # model/engine so training benefits too.)
            self._push_sim_pose()

        def _push_sim_pose(self):
            """FK the engine's current qpos into the Scene (bones + muscles + contact). Shared by the live
            step loop AND reset, so a paused reset snaps the view back to the reset pose immediately
            (previously reset changed the sim state but not the display until you resumed stepping)."""
            qc = self.sim.q_np()
            pose = fk_poses(self.meta["jm"], qc).astype(np.float32)
            self.scene.poses[0, :, :] = pose
            if self.scene.show_trail:                     # live COM trail (frame-0-pinned sim accumulates it)
                self.scene._trail_pts.append(com_track(self.meta["jm"], pose[None])[0, 0])
                if len(self.scene._trail_pts) > 400:
                    del self.scene._trail_pts[0]
            if self.scene.mtu_poly is not None and self.scene.mtu_poly.shape[1] > 0:   # live muscles follow the pose
                mtu, act = _muscle_channels_for(self.meta["jm"], qc[None, :], pose[None, :],
                                                act_vec=self.sim.act_np() if self.sim.has_muscle else None)
                self.scene.mtu_poly[0] = mtu[0]
                if self.scene.activation is not None:
                    self.scene.activation[0] = act[0]
                self.scene.mark_muscle_dirty()   # in-place mutation at frame 0 -> rebuild the cached tubes
            if self.scene.show_contact and self.scene.contact is not None and self.sim.ncon > 0:   # live GRF arrows
                try:
                    c = self.sim.contact_np()
                    if c is not None:
                        self.scene.contact[0] = c
                except Exception as e:
                    self.scene.show_contact = False
                    print(f"contact-force readout unavailable ({e}); arrows off")

        # --- bake (pre-compute N frames -> instant replay) -------------------
        def _reset_bake_state(self):
            self._baking = False
            self._bake_i = 0
            self._bake_pose = []; self._bake_q = []
            self._bake_mtu = []; self._bake_act = []; self._bake_con = []

        def _start_bake(self):
            """Kick off a non-blocking bake: (re)seed a LiveSim at the model's initial pose and record
            `_bake_target` frames (each = `_bake_substeps` engine steps) with the current dt/excitation.
            The frames are accumulated incrementally by `_bake_step` (called from on_render), so the window
            stays live while a heavy model bakes."""
            if self.meta["kind"] != "dnmodel":
                self.notice("computing frames needs a body (.dnmodel), not a record")
                return
            if self._baking:
                return
            if not live_sim_available(self.meta):
                self.notice("no simulation: it runs the shipped muscle bodies (models/BODIES.toml) and needs a C++ compiler (CXX) once")
                return
            try:
                if self.sim is None:
                    self.sim = make_live_sim(self.meta["dnmodel_path"], self.meta["jm"],
                                   self._ctrl_q if self._ctrl_q is not None else self.meta["q0"])
                else:
                    self.sim.reset()                  # deterministic: every bake starts from the same q0
            except Exception as e:                    # e.g. CPU ext has no backend for this size
                self.notice(f"computing not started: {e}")
                self.sim = None
                return
            self._cap_cpu_pd_dt()
            if self.sim.pd is not None and self._ctrl_q is not None:   # the sliders' targets, not the reset's
                self.sim.set_pd_targets(self._ctrl_q)
            self.sim.dt = self.sim_dt
            self._hang_refit()                        # bake the SUSPENDED model when the root is hung
            self.sim_running = False                  # the bake loop drives stepping, not the live-sim loop
            self._reset_bake_state()
            self._baking = True
            self._bake_has_muscle = bool(self.meta["jm"].get("muscles"))
            self._bake_ncon = self.sim.ncon
            print(f"baking {self._bake_target} frames x {self._bake_substeps} steps @ dt={self.sim_dt:.3e} "
                  f"[{self.sim.backend}] -> replay dt={self.sim_dt * self._bake_substeps:.3e}")

        def _bake_step(self):
            """Advance the bake by a wall-time-budgeted chunk (keeps the window responsive): step the engine
            `_bake_substeps` per recorded frame, FK + muscle + contact each frame, and mirror the latest
            pose into the Scene, so it can be watched. Finishes / diverges -> assemble the clip."""
            if self.sim.has_muscle:                    # per-muscle drive from the sliders
                self.sim.excitation_vec = self._ctrl_u if self._ctrl_u.size == self.sim.nm else None
            jm = self.meta["jm"]
            t_end = time.perf_counter() + 0.08        # ~80 ms/frame budget -> UI still refreshes during bake
            last = None
            while self._bake_i < self._bake_target and time.perf_counter() < t_end:
                for _ in range(self._bake_substeps):
                    self.sim.step(self.sim_dt)
                if not self.sim.finite():
                    self.notice(f"the simulation diverged at frame {self._bake_i}: the frames before it stay")
                    self._bake_target = self._bake_i
                    break
                qc = self.sim.q_np()
                pose = fk_poses(jm, qc).astype(np.float32)
                mtu = act = None
                if self._bake_has_muscle:
                    mtu, act = _muscle_channels_for(jm, qc[None, :], pose[None, :],
                                                    act_vec=self.sim.act_np() if self.sim.has_muscle else None)
                    self._bake_mtu.append(mtu[0]); self._bake_act.append(act[0])
                if self._bake_ncon > 0:
                    c = self.sim.contact_np()
                    self._bake_con.append(c if c is not None else np.zeros((self._bake_ncon, 7), np.float32))
                self._bake_pose.append(pose); self._bake_q.append(qc.astype(np.float32))
                self._bake_i += 1
                last = (pose, mtu, act)
            if last is not None:                      # show the bake progressing (bones + muscles follow)
                pose, mtu, act = last
                self.scene.poses[0, :, :] = pose
                if mtu is not None and self.scene.mtu_poly is not None and self.scene.mtu_poly.shape[1] > 0:
                    self.scene.mtu_poly[0] = mtu[0]
                    if self.scene.activation is not None:
                        self.scene.activation[0] = act[0]
                    self.scene.mark_muscle_dirty()
            if self._bake_i >= self._bake_target:
                self._finish_bake()

        def _finish_bake(self):
            """Assemble the recorded frames into a `.dnrec` (shared writer -> identical render path) and
            install it as the current clip, so playback is now instant. Keeps the `.dnmodel` meta so
            it can be computed or simulated again."""
            jm = self.meta["jm"]
            T = self._bake_i
            if T < 2:
                self.notice("fewer than two frames: nothing to replay")
                self.sim = None
                self._reset_bake_state()
                return
            poses = np.stack(self._bake_pose[:T]).astype(np.float32)
            qpos = np.stack(self._bake_q[:T]).astype(np.float32)
            if self._bake_has_muscle and self._bake_mtu:
                mtu = np.stack(self._bake_mtu[:T]).astype(np.float32)
                act = np.stack(self._bake_act[:T]).astype(np.float32)
            else:
                mtu = np.zeros((T, 0, 7), np.float32); act = np.zeros((T, 0, 4), np.float32)
            con = (np.stack(self._bake_con[:T]).astype(np.float32)
                   if self._bake_ncon > 0 and self._bake_con else np.zeros((T, 0, 7), np.float32))
            bodies = render_bodies_from_visual_geoms(jm)
            dt_clip = self.sim_dt * self._bake_substeps
            out = self._src._tmp / f"{self.meta['scene']}_bake.dnrec"
            write_dnrec(str(out), poses, np.zeros((T, 0), np.float32), mtu, act, con, bodies, dt_clip,
                        scene=self.meta["scene"], qpos=qpos,
                        ground_half_extent=motion_half_extent(poses), com=com_track(jm, poses), model=jm)
            self.sim = None                           # baking done: back to (fast) playback of the clip
            self.sim_running = False
            self._reset_bake_state()
            self._install_clip(DnRec(str(out)), reset_cam=False)
            self.frame = 0.0
            self.playing = True
            print(f"baked {T} frames @ dt={dt_clip:.3e} ({T * dt_clip:.2f}s) -> replaying")

        def _cancel_bake(self):
            self._reset_bake_state()
            self.sim = None

        # --- the frame ----------------------------------------------------------
        def _animating(self):
            """True when the view is genuinely changing on its own and must keep rendering at full rate:
            playing a multi-frame clip, live-sim stepping, baking, mid-drag, a still view of the realistic look
            getting finer, or a pending look, capture or selftest."""
            return bool(
                self._baking
                or self._job is not None
                or (self.scene.realistic is not None and self.scene.realistic.refine < 64)
                or (self.sim is not None and self.sim_running)
                or (self.moving and self.playing)
                or self._drag is not None
                or self._capture_pending
                or self._selftest_out)

        def reset_camera(self):
            """The whole body or movement in view; of one that is followed, the body as it starts."""
            clip = self.clip.retimed([0.0], self.clip.dt) if self.follow and self.clip.n_frames > 1 else self.clip
            self.cam = renderer.resolve_camera(clip, self._opt)
            self._view_opened = self._view_key()

        def _view_key(self):
            c = self.cam
            return (c.yaw, c.pitch, c.distance, c.fovy, *(() if self.follow else map(float, c.target)))

        def set_view(self, name):
            """Look from one of VIEWS at the body where it is now, from the same distance."""
            self.cam.yaw, self.cam.pitch = self.VIEWS[name]
            c = self._current_com()
            if c is not None:
                self.cam.target = c

        @property
        def view_name(self) -> str:
            """The one of VIEWS the camera is at, or nothing."""
            at = lambda y, p: abs((self.cam.yaw - y + np.pi) % (2 * np.pi) - np.pi) + abs(self.cam.pitch - p) < 1e-3  # noqa: E731
            return next((k for k, v in self.VIEWS.items() if at(*v)), "")

        def _current_com(self):
            """World COM the camera tracks. A live-sim computes it from the current pose (so tracking is
            independent of the COM-trail toggle); playback reads the com channel. None if the
            clip carries no COM (camera stays put)."""
            if self.sim is not None:
                c = com_track(self.meta["jm"], self.scene.poses[0][None])[0, 0]
            elif self.scene.com is not None:
                c = self.scene.com[self.now, 0]
            else:
                return None
            return np.asarray(c, np.float32) if np.isfinite(c).all() else None

        def on_render(self, t, frametime):
            _t0 = time.perf_counter()
            self._other_screen()
            if self._take_drops is not None:
                self._take_drops()
            if self._job is not None:
                self._run_job()
            if not self._activated:
                self._activated = True
                # moderngl-window runs its OWN loop, NOT pyglet.app.run(), so pyglet's macOS app setup --
                # set the NSApplication activation policy to Regular + finishLaunching + activate -- never
                # runs. Without it a terminal-launched process stays an "accessory" app whose window only
                # INTERMITTENTLY becomes key, so keyboard/mouse (orbit, buttons) intermittently drop out
                # (render is clock-driven so it still animates). Run that setup once here.
                if sys.platform == "darwin":
                    try:
                        import pyglet
                        # accessing platform_event_loop constructs it -> its __init__ sets the Regular
                        # activation policy; start() then finishLaunching + activateIgnoringOtherApps (once).
                        pyglet.app.platform_event_loop.start()
                        self.wnd._window.activate()
                        _install_accepts_first_mouse()   # first click on an inactive window registers (no double-click)
                    except Exception:
                        pass
            if self._baking:                             # pre-computing frames (non-blocking)
                self._bake_step()
            elif self.sim is not None:                   # the engine drives frame 0
                if self.sim_running:
                    self._sim_advance(frametime)
            elif self.moving and self.playing:
                self.frame += frametime * self.fps_clip * self.speed
                if not self.loop[0] <= self.frame < self.loop[1] + 1:
                    self.frame = float(self.loop[0])
            if self.sim is not None:
                self._live_q = self.sim.q_np()
            w, h = self.wnd.buffer_size
            self._px = w / max(1, self.wnd.size[0])
            self.gui.build(frametime)                    # first, so what a hand does there shows in this picture
            self._maybe_apply_pose_edit()                # coalesce joint/muscle slider edits -> one FK/frame
            fi = self.now
            if self.follow:                              # orbit/zoom stay relative to the COM
                c = self._current_com()
                if c is not None:
                    self.cam.target = c
            if self._canvas is None or self._canvas.size != (w, h):
                self._canvas = self.ctx.framebuffer([self.ctx.renderbuffer((w, h), 4, samples=4)], self.ctx.depth_renderbuffer((w, h), samples=4))
            self._canvas.use()
            self.ctx.clear(1.0, 1.0, 1.0, 1.0)           # covered by the scene's backdrop
            view, proj, scene = self.cam.view(), self.gui.lens(self.cam.proj(w / h)), self.scene
            acts = scene.activation
            if not self.coloured and acts is not None:   # every muscle in the colour of one at rest
                if self._plain is None:
                    self._plain = acts.copy()
                    self._plain[..., 0] = 0.0
                self._plain[fi, :, 1:] = acts[fi, :, 1:]
                scene.activation = self._plain
            scene.grid_center = tuple(float(k) for k in self.cam.target[:2])          # the floor grid is around what one looks at
            scene.render(fi, view, proj, self.cam.eye())
            scene.activation = acts
            self.ctx.copy_framebuffer(self.wnd.fbo, self._canvas)
            self.wnd.use()
            if self._capture_pending:                    # the picture alone, before the panels are drawn
                self._capture_pending = False
                fw, fh = (int(round(k * self._px)) for k in self.gui.free)
                self._save_capture(self._read()[:fh, :fw])
            self.gui.draw(view, proj)
            self._render_count += 1
            if self._selftest_out and self._render_count >= 5 and not self._baking:  # let a --bake finish first
                # Prove the real window GL context rendered: read its framebuffer, save, close.
                from PIL import Image
                Image.fromarray(self._read()).save(self._selftest_out)
                print(f"selftest window framebuffer -> {self._selftest_out}")
                self.wnd.close()
            # idle throttle: when nothing is animating and there's been no recent input, sleep out the rest
            # of a slow frame so the heavy scene stops redrawing at full refresh (battery). The moderngl-window
            # loop dispatches input right after this returns, so the next event wakes us straight back to full
            # framerate; the worst-case wake latency is one throttled frame (~0.17s idle, ~0.5s deep-idle).
            if not self.wnd.is_closing and not self._animating():
                idle = time.perf_counter() - self._last_input_t
                if idle > self._idle_after:
                    fps = self._deep_idle_fps if idle > self._deep_idle_after else self._idle_fps
                    rest = (1.0 / fps) - (time.perf_counter() - _t0)
                    if rest > 0.0:
                        time.sleep(rest)

        def _other_screen(self):
            """macOS: a window moved to a screen with other pixels keeps its size in points and gets another framebuffer, which moderngl-window is not
            told."""
            window = getattr(self.wnd, "_window", None)
            if sys.platform == "darwin" and window is not None and tuple(window.get_framebuffer_size()) != tuple(self.wnd.buffer_size):
                self.wnd.on_resize(*window.get_size())

        # --- the picture as a file ----------------------------------------------
        @property
        def screen_scale(self) -> float:
            """How much larger than at 96 dots an inch the window's screen draws things: 1.5 at 150 % on Windows and X11. A Mac's window counts in points."""
            if sys.platform == "darwin":                 # and pyglet keeps the dpi of the screen the window was made on
                return 1.0
            return max(1.0, getattr(getattr(self.wnd, "_window", None), "dpi", 96) / 96 / self._px)

        def _read(self) -> np.ndarray:
            """What is drawn in the window now, (h, w, 3) uint8."""
            w, h = self.wnd.buffer_size                  # its framebuffer keeps the size it began with
            return np.flipud(np.frombuffer(self.wnd.fbo.read((w, h), components=3, alignment=1), np.uint8).reshape(h, w, 3))

        def capture(self):
            """Save the next picture, without the controls."""
            self._capture_pending = True

        def _save_capture(self, picture):
            """Save a timestamped PNG under ~/Pictures/diffneusim/, and reveal it in the OS file browser."""
            from PIL import Image
            out_dir = pathlib.Path.home() / "Pictures" / "diffneusim"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out = out_dir / f"{self.name}_{stamp}.png"
            Image.fromarray(np.ascontiguousarray(picture)).save(out)
            self.notice(f"saved {out}")
            self._reveal_in_file_browser(out)

        @staticmethod
        def _reveal_in_file_browser(path: pathlib.Path):
            """Select the file in the OS file browser: Finder (macOS), Explorer (Windows), else open the
            folder (Linux). check=False so a non-zero exit never disturbs the viewer."""
            if sys.platform == "darwin":
                subprocess.run(["open", "-R", str(path)], check=False)
            elif sys.platform.startswith("win"):
                subprocess.run(["explorer", f"/select,{path}"], check=False)
            elif shutil.which("xdg-open"):
                subprocess.Popen(["xdg-open", str(path.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # --- input ----------------------------------------------------------
        def _note_input(self):
            """Mark 'the user just interacted' -> restore full framerate (called from every input handler)."""
            self._last_input_t = time.perf_counter()

        def on_files_dropped_event(self, x, y, paths):
            self._note_input()
            if not paths:
                return
            paths = [pathlib.Path(str(p)) for p in paths]
            records = [p.suffix.lower() in RECORD_SUFFIXES for p in paths]
            if paths[0].suffix.lower() in places.PHOTOS:
                self._set_look(look="realistic", place=str(paths[0]), place_yaw=None)
            elif records[0] and len(paths) == 1 and self.clip.n_frames > 1:
                self.dropped = paths[0]                  # the window asks: open it, or compare?
            else:
                self.load(paths[0])
                if len(paths) > 1 and all(records[:2]):
                    self.set_ghost(paths[1])

        def on_unicode_char_entered(self, char):
            self._note_input()
            self.gui.on_text(char)

        def on_key_event(self, key, action, modifiers):
            self._note_input()
            keys, scene = self.wnd.keys, self.scene
            self._shift = modifiers.shift
            typing = self.gui.typing
            self.gui.on_key(key, action != keys.ACTION_RELEASE, modifiers)
            if action != keys.ACTION_PRESS or typing:
                return
            digit = self._digit(key, keys)
            if digit is not None:
                self._toggle_group(digit)
            elif key in (keys.ESCAPE, keys.Q):
                if self._baking:                          # Esc first cancels an in-progress bake, not the app
                    self._cancel_bake()
                elif self.dropped is not None:
                    self.dropped = None
                else:
                    self.wnd.close()
            elif key == keys.SPACE:
                if self.sim is not None:
                    self.sim_running = not self.sim_running
                elif self.meta["kind"] == "dnmodel" and self.clip.n_frames == 1 and live_sim_available(self.meta):
                    self.toggle_sim()                     # MuJoCo-style: Space starts the live sim on a static model
                else:
                    self.playing = not self.playing
            elif key in (keys.LEFT, keys.RIGHT, keys.HOME, keys.END, keys.I, keys.O):
                if self.moving and key in (keys.I, keys.O):
                    self.set_loop(int(key == keys.O), self.frame)
                elif self.moving:
                    self.seek({keys.LEFT: int(self.frame) - 1, keys.RIGHT: int(self.frame) + 1, keys.HOME: self.loop[0], keys.END: self.loop[1]}[key])
            elif key in (keys.LEFT_BRACKET, keys.RIGHT_BRACKET):
                self.speed = float(np.clip(self.speed * (1.5 if key == keys.RIGHT_BRACKET else 1 / 1.5), *self.SPEEDS))
            elif key == keys.C:
                self.gui.toggle_plot()
            elif key == keys.U:
                self.gui.inspect = not self.gui.inspect
            elif key == keys.K:
                self.follow = not self.follow
            elif key == keys.V:
                self.reset_camera()
            elif key == keys.P:
                self.capture()
            elif key == keys.L:
                self._next_of("look")
            elif key == keys.E:
                self._next_of("place")
            elif key == keys.S:
                self._next_of("skin")
            elif key == keys.F:
                scene.show_contact = not scene.show_contact
            elif key == keys.G:
                self.notice(f"muscles: {scene.cycle_muscle_mode()}")
            elif key in (keys.J, keys.H) and scene.realistic is not None:
                self.notice("the realistic look always has its shadows and muscle fibres")
            elif key == keys.J:
                self.notice(f"muscle fibres: {scene.toggle_fascicle()}")
            elif key == keys.H:
                scene.show_shadow = not scene.show_shadow
            elif key == keys.B:
                self.notice(f"muscle bundle: {scene.toggle_bundle()} rods")
            elif key == keys.T:
                scene.show_trail = not scene.show_trail
            elif key == keys.M:
                self.toggle_sim()
            elif key == keys.N:
                self._start_bake()
            elif key == keys.R:
                self._reset(modifiers.shift)
            elif key == keys.Y and modifiers.shift:       # the base's orientation held (a test stand), or free to swing
                self._hang_hold_rot = not self._hang_hold_rot
                self.notice(f"hanging: the base's orientation is {'held' if self._hang_hold_rot else 'free'}")
                self._hang_refit()
            elif key == keys.Y:
                self.toggle_hang()

        def _reset(self, pose):
            """Play or simulate from the start; `pose`: leave the frames a bake computed, back to the body itself."""
            if self._baking:
                return                                    # a bake resets from q0 on its own; don't disturb it
            if pose and self.meta["jm"] is not None:
                self.load(self.orig_path)
            elif self.sim is not None:
                self.sim.reset(); self._sim_budget = 0.0
                if self.sim.pd is not None and self._ctrl_q is not None:       # keep the sliders' PD targets
                    self.sim.set_pd_targets(self._ctrl_q)
                self.scene._trail_pts = []                # fresh COM trail from the reset pose
                self._hang_refit()                        # reset to the HUNG pose when suspended
                self._push_sim_pose()                     # snap the view back to the reset pose immediately
            else:
                self.frame, self.playing = float(self.loop[0]), True

        def _toggle_group(self, digit):
            groups = set(self.scene.enabled_geom_groups) ^ {digit}
            if groups:                                    # the last group stays
                self.scene.set_enabled_geom_groups(groups)
            self.notice(f"groups of shapes: {sorted(self.scene.enabled_geom_groups)}")

        def on_mouse_press_event(self, x, y, button):
            self._note_input()
            self.gui.on_mouse(x, y)
            self.gui.on_button(button, True)
            if self.gui.over(x, y):
                self._drag = None
                return
            self._press = x, y, button
            self._drag = "pan" if self._shift or button == self.wnd.mouse.right else "orbit"

        def on_mouse_release_event(self, x, y, button):
            self._note_input()
            self.gui.on_button(button, False)
            if self._drag is not None and button == self.wnd.mouse.left and button == self._press[2] and \
                    np.hypot(x - self._press[0], y - self._press[1]) < CLICK * self.gui.s:
                self.gui.click(x, y)
            self._drag = None

        def on_mouse_position_event(self, x, y, dx, dy):
            if dx or dy:                                  # ignore zero-delta events (macOS activation churn)
                self._note_input()                        # so an untouched window settles to the idle rate
            self._mouse_xy = x, y                         # the wheel's event does not say where it is
            self.gui.on_mouse(x, y)

        def on_mouse_drag_event(self, x, y, dx, dy):
            self._note_input()
            self._mouse_xy = x, y
            self.gui.on_mouse(x, y)
            if self._drag == "orbit":
                self.cam.orbit(-dx * 0.01, dy * 0.01)
            elif self._drag == "pan":
                self.cam.pan(dx, dy)

        def on_mouse_scroll_event(self, x_offset, y_offset):
            self._note_input()
            if self.gui.over(*self._mouse_xy):
                self.gui.on_wheel(x_offset, y_offset)
            else:
                self.cam.zoom(0.9 ** y_offset)

        def on_close(self):
            """The window's OpenGL context goes with it, so what Python collects from now on must not be freed: a window opened later may have
            things of its own under the same OpenGL names. The rest of the input that came with the closing key (its release) must not reach the panels."""
            if self.ctx.gc_mode is not None:              # once
                for kind in ("key_event", "unicode_char_entered", "files_dropped_event", *(f"mouse_{k}_event" for k in ("position", "press", "release", "drag", "scroll"))):
                    setattr(self.wnd, f"{kind}_func", lambda *a: None)
                self.gui.close()
                self.ctx.gc_mode = None

        @staticmethod
        def _digit(key, keys):
            for n in range(10):
                for name in (f"NUMBER_{n}", f"KEY_{n}", f"NUM_{n}", f"DIGIT_{n}"):
                    if getattr(keys, name, None) == key:
                        return n
                if key == ord(str(n)):
                    return n
            return None

    # Force the pyglet backend (installed on Mac + Windows; glfw is absent here). run_window_config
    # parses `args` for window flags, so pass ours explicitly instead of leaking into sys.argv.
    if sys.platform == "darwin":                         # the window in points and its framebuffer in pixels, as a Mac's own programs have it
        import pyglet
        pyglet.options.dpi_scaling = "stretch"
    mglw.run_window_config(Viewer, args=["--window", "pyglet"])


# ----------------------------------------------------------------------------- CLI
EVERYDAY = ("help", "help_all", "path", "ghost", "look", "place", "skin", "shot", "frame", "list_models")      # what -h shows; --help-all shows the rest too


def main():
    from diffneusim.viz import looks
    ap = argparse.ArgumentParser(prog="diffneusim-view", description="Look at a record (.dnrec) or a body (.dnmodel).", epilog=KEYS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default=None, help="a .dnrec or .dnmodel file, or the name of a shipped body")
    ap.add_argument("--ghost", default=None, metavar="RECORD", help="a second .dnrec, see-through over the first and in step with it")
    ap.add_argument("--shot", default=None, metavar="PNG", help="no window: save one frame as a picture")
    ap.add_argument("--frame", type=int, default=0, help="the frame to start at, or of --shot")
    ap.add_argument("--list", action="store_true", dest="list_models", help="the names of the shipped bodies")
    ap.add_argument("--help-all", action="store_true", help="every option, and the keys")
    ap.add_argument("--model", default=None, help="the same as the path")
    ap.add_argument("--pose", default=None,
                    help="a body: pose or trajectory file (.txt/.npy/.npz) to view (overrides the *_qk.txt sibling)")
    ap.add_argument("--ref", default=None, metavar="PATH", help="a body: play a reference motion (.npz of q) on it")
    ap.add_argument("--sim", action="store_true",
                    help="a body: start with the live simulation on (the shipped CPU engine; a C++ compiler once)")
    ap.add_argument("--hang", nargs="?", type=float, const=0.30, default=None, metavar="M",
                    help="a body: open it HUNG in the air, its floating base pinned so the lowest point sits M metres above the floor (0.30). "
                         "With --sim: watch the muscles act without the body falling")
    ap.add_argument("--bake", type=int, default=None, metavar="N",
                    help="a body: compute N frames of physics first and replay them (avoids slow live stepping)")
    ap.add_argument("--cpu-no-varinit", action="store_true",
                    help="--sim, --bake: build the CPU engine without -ftrivial-auto-var-init (a compiler without it, GCC < 12)")
    ap.add_argument("--selftest", default=None, metavar="PNG", help="open the window, draw a few frames, save what it shows, close")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    # --shot framing pass-throughs (RenderOptions fields)
    ap.add_argument("--muscles", choices=["auto", "off", "mtu", "capsule"], default="auto",
                    help="--shot: muscle display; `off` is what a collider/bone shot wants")
    ap.add_argument("--geom-groups", default=None, help="--shot: comma list of geom groups (7 = the self-collision capsules)")
    ap.add_argument("--camera", default=None, help="--shot: yaw,pitch,dist[,zlift] (default = scene preset)")
    ap.add_argument("--dist-scale", type=float, default=1.0, help="--shot: extra zoom on the resolved distance")
    ap.add_argument("--no-hud", action="store_true", help="--shot: drop the caption/gizmo overlay")
    looks.add_arguments(ap)
    if "--help-all" in sys.argv[1:]:
        ap.print_help()
        return
    ap.epilog = None
    for a in ap._actions:
        if a.dest not in EVERYDAY:
            a.help = argparse.SUPPRESS
    args = ap.parse_args()
    if args.cpu_no_varinit:
        from diffneusim import options as _options
        _options.set(DN_CPU_NO_VARINIT="1")

    models = discover_models()
    if args.list_models:
        print(*models, sep="\n")
        return
    init_path = resolve_model(args.model or args.path, models)       # name | path | None -> default
    assert args.pose is None or args.ref is None, "pass only one of --pose / --ref"
    pose = args.pose or args.ref                         # a reference is a (T, nq) trajectory, so it goes the way of --pose

    if args.shot:
        # Compile the clip through the exact same path the window uses, then render offscreen.
        clip_path, _orig, clip, meta = ClipSource().resolve(init_path, pose_override=pose)
        out = render_shot(clip_path, args.shot, frame=args.frame, width=args.width, height=args.height,
                          muscles=args.muscles,
                          geom_groups=[int(x) for x in args.geom_groups.split(",") if x.strip()]
                          if args.geom_groups else None,
                          camera=[float(x) for x in args.camera.split(",")] if args.camera else "auto",
                          dist_scale=args.dist_scale, hud=not args.no_hud,
                          extra_clips=[ghost_of(clip, DnRec(args.ghost))] if args.ghost else None, **looks.options(args))
        print(f"wrote {out}  ({meta['kind']} scene={meta['scene']} bodies={meta['n_bodies']} {meta['source']})")
        return
    print("Space plays, a drag turns, C plots; --help-all lists every key")
    _run_window(init_path, pose, args.width, args.height, args.frame,
                selftest_out=args.selftest, start_sim=args.sim, start_bake_frames=args.bake,
                start_hang=args.hang, ghost=args.ghost, **looks.options(args))


if __name__ == "__main__":
    main()
