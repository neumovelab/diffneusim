"""Interactive cross-platform viewer for `.dnmodel` / `.dnrec` (Blender + MuJoCo-viewer style).

    python -m diffneusim.viz.viewer <path.dnmodel|.dnrec>      # pops a live native window
    python -m diffneusim.viz.viewer <model.dnmodel> --ref       # play the model's imitation REFERENCE motion
    python -m diffneusim.viz.viewer <model.dnmodel> --sim        # live physics (real engine; needs CUDA)
    python -m diffneusim.viz.viewer <model.dnmodel> --sim --hang # ... with the model HUNG in the air (cannot fall)
    python -m diffneusim.viz.viewer <path> --shot out.png       # headless: render one frame to PNG and exit
                        [--muscles off] [--geom-groups 0,7] [--camera yaw,pitch,dist] [--dist-scale S]

A `.dnmodel` shows a default STATIC pose (auto-loaded from a sibling `*_qk.txt`, else an
identity-quaternion zero pose). A `.dnrec` animates its trajectory in a loop. `--ref` plays the
imitation reference clip the model trains against (bare = the per-model default, or `--ref PATH`)
on the model's own bones/muscles, with the normal playback controls. Drag & drop ANY
`.dnmodel`/`.dnrec` onto the window to (re)load it.

Everything draws through the SINGLE shared render path -- `tools/viz/dnrec_io.py`
(`fk_poses` + `render_bodies_from_visual_geoms` + `write_dnrec`) produces a `.dnrec` clip and
`tools/viz/renderer.py` (`make_scene` / `resolve_camera` / the `render.Scene`) draws it, so the
window matches the mp4 renderer's look (camera framing, lighting, ground grid, geom colors) exactly.
This module adds only the interactive shell (window, Blender-style navigation, axis gizmo, HUD,
drag&drop, playback) -- it never forks the renderer. Torch-free: numpy + moderngl(-window) only.

Live simulation (Phase 2, .dnmodel only): press M to step the model live through the REAL production
engine (`diffneusim.load(path).step()/.activate()` — single-env, forward-only, wall-clock-paced). This is
CUDA-only; on a machine with no NVIDIA GPU it prints "live-sim needs CUDA" and stays a viewer. Press O
for a physics-options panel (dt / muscle excitation / speed are live-editable and feed the same engine;
gravity / contact / precision are model-file facts — change them by editing the .dnmodel and re-dropping).

BAKE (.dnmodel only): live physics is slow on a heavy model, so press N (or click "Bake") to PRE-COMPUTE
a fixed number of frames once through the real engine, assemble them into an in-memory `.dnrec`, and then
replay/scrub that instantly — you pay the physics cost a single time and get smooth playback. "frames"
and "steps/frame" are editable numbers (click the value to TYPE, or use the −/+ steppers); the bake runs
non-blocking with a progress bar and starts from the model's initial pose with the current dt/excitation.
Runs on CUDA (production `diffneusim.load()`) OR, with no GPU (Mac), the engine's forward-only CPU ext
(`diffneusim.ext`, same core physics) for fullbody / myoLeg26 / myoLeg22 / ant — build it once with
`cmake --build bindings/build_cpu --target _diffneusim_rl`.

Controls
  A control panel (top-left) shows EVERY control with its current state; CLICK any row to toggle/run it.
  The keyboard shortcuts below are just accelerators (each is shown as a chip on its row).
  Model          click the "Model:" row (FILE section) to switch to any registered models/*.dnmodel live
                 (CLI: `view.py NAME` or `--model NAME` to preselect; `--list` to see the registry)
  Space          START / pause the live sim (MuJoCo-style, on a static model) · play/pause a clip
  Left / Right   step one frame (playback)        Home/End  jump to start/end
  M              toggle live sim on/off (stop = freeze at the current pose; Space also starts it)
  N              bake N frames of physics -> fast replay (see BAKE above)
  R              restart / reset sim              V         reset camera to fit
  K              camera tracks the COM (follows the subject; orbit/zoom stay relative to it)
  Y              HANG the model in the air (.dnmodel): its floating base is pinned at a fixed floor
                 clearance, so live physics still drives every internal joint / muscle / contact while
                 the body cannot fall over -- the way to watch ONE muscle pull ONE joint. "clearance"
                 is editable; turn "hold base orientation" off and it swings from the pin instead.
                 Per model with no per-model constants: which coordinates carry the base, and which way
                 they move it in the world, are read off the loaded .dnmodel.
  [ / ]          speed down / up                  O or C    show/hide the control panel
  U              show/hide the right-side JOINT / MUSCLE control panel (.dnmodel). Drag a joint slider to
                 POSE the model (kinematic: sets qpos + re-FK; ball/free joints expose 3 rotation-vector
                 sliders) -- available on the static pose (also seeds live-sim). Drag a muscle slider to
                 set its activation: it COLOURS the muscle when static, and drives THAT muscle's excitation
                 during live-sim. Wheel over the panel scrolls it; click a slider's value to type a number.
                 A PD-actuated model (the G1's `actuators` block, diffneusim.pd) holds its start pose in
                 live-sim, and dragging an actuated joint's slider moves that joint's PD TARGET (on the
                 CPU ext dt is capped at 1 ms: explicit contact and PD damping there). The left panel
                 scrolls under the wheel too (the model picker).
  Drag LMB/MMB   orbit                            Shift+drag (or RMB)  pan            Wheel  zoom
  F contact arrow · G muscle mode · J muscle fibres · B muscle bundle · T COM trail · H shadow · 0-9 groups
                 (1 ground contacts · 7 self colliders)
  P              capture PNG -> ~/Pictures/diffneusim/ and reveal it in Finder
  Esc / Q        cancel bake · cancel edit · quit
Editable numbers (dt / speed / excitation / bake frames / steps): CLICK the value to type it in, press
Enter to commit / Esc to cancel, or click the −/+ steppers to nudge. A scrub bar along the bottom shows
the timeline; click / drag it to seek.
"""
from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
# The shared render modules import each other by bare name (`from dnrec import DnRec`), so both
# tools/ and tools/viz/ must be on sys.path -- exactly what tools/render_fullbody.py does.
# (3a) was: sys.path.insert(0, str(ROOT / "tools"))
# (3a) was: sys.path.insert(0, str(ROOT / "tools" / "viz"))
# The engine package of THIS checkout, ahead of the venv's editable install: a worktree that shares the main
# checkout's venv would otherwise live-sim on the main checkout's `diffneusim` (its CPU dispatch and ext).
# (3a) was: sys.path.insert(0, str(ROOT / "python"))


def discover_models():
    """General model registry for the viewer: RENDERABLE ``models/*.dnmodel`` as (name=stem, path), sorted.
    Model-agnostic by design -- nothing is hardcoded per model, so dropping a new ``.dnmodel`` into
    ``models/`` registers it automatically. Models with no ``visual_geoms`` block (the renderer needs real
    per-body geometry) are skipped so the picker never offers a model it can't draw."""
    out = []
    for p in sorted((ROOT / "models").glob("*.dnmodel")):
        try:
            if '"visual_geoms"' in p.read_text():
                out.append((p.stem, str(p)))
        except OSError:
            pass
    return out


def _wrap_at_underscores(text, font, maxw, indent="    "):
    """Split a model name into lines no wider than `maxw` px in `font`, breaking after an underscore; continuation
    lines are indented. A single token wider than the line is cut by characters rather than dropped."""
    fits = lambda s: font.getbbox(s)[2] <= maxw  # noqa: E731
    tokens = [t for t in re.split(r"(?<=_)", text) if t]
    lines, line = [], ""
    for t in tokens:
        pre = indent if lines else ""
        if fits(pre + line + t):
            line += t
            continue
        if line:
            lines.append(pre + line)
            pre, line = indent, ""
        while not fits(pre + t) and len(t) > 1:          # a token too long for any line: hard-cut it
            k = len(t)
            while k > 1 and not fits(pre + t[:k]):
                k -= 1
            lines.append(pre + t[:k])
            t = t[k:]
        line = t
    if line:
        lines.append((indent if lines else "") + line)
    return lines


def resolve_model(sel, models):
    """Resolve a CLI selector to a model path: a registered NAME, an explicit .dnmodel/.dnrec PATH, or
    None. None -> the canonical coupled full-body if registered, else the first model."""
    by_name = dict(models)
    if sel is None:
        return by_name.get("fullbody_contact_spinecoupled_lspine_girdle_osimeq") or (models[0][1] if models else None)
    if os.path.exists(sel):
        return sel
    if sel in by_name:
        return by_name[sel]
    if pathlib.Path(sel).stem in by_name:
        return by_name[pathlib.Path(sel).stem]
    raise SystemExit(f"unknown model {sel!r}; run with --list to see the registry, or pass a file path")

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


# --- quaternion <-> rotation-vector (exp/log map) for the joint sliders -------------------------------
# A ball / free-base orientation is a unit quaternion, which has no intuitive per-component slider (the 4
# components must stay normalized). Exposing the 3-vector log map (axis * angle, radians) instead gives
# three independent, gimbal-free sliders that round-trip cleanly for |angle| < pi -- exactly what an
# interactive posing control wants. `q` is [w, x, y, z], matching dnrec_io's quat convention.
def _quat_to_rotvec(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.zeros(3)
    q = q / n
    if q[0] < 0.0:                       # canonical hemisphere (q and -q are the same rotation)
        q = -q
    w = min(1.0, max(-1.0, float(q[0])))
    s = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if s < 1e-8:                         # near-identity: axis ill-defined, angle ~ 0
        return np.zeros(3)
    return (q[1:4] / s) * (2.0 * np.arccos(w))


def _rotvec_to_quat(v):
    v = np.asarray(v, dtype=np.float64)
    ang = float(np.linalg.norm(v))
    if ang < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = v / ang
    return np.concatenate([[np.cos(ang / 2.0)], ax * np.sin(ang / 2.0)])


def _dof_slider_range(rng, lo_default, hi_default):
    """A joint's slider (lo, hi): the model's declared `range` if it is a real 2-tuple with hi > lo (and
    not the [0,0] placeholder), else the passed defaults (hinge = ±pi, slide = ±0.5, rotvec = ±pi)."""
    if (isinstance(rng, (list, tuple)) and len(rng) == 2
            and float(rng[1]) > float(rng[0]) and (float(rng[0]) != 0.0 or float(rng[1]) != 0.0)):
        return float(rng[0]), float(rng[1])
    return lo_default, hi_default


def _joint_slider_descriptors(jm):
    """Per-DOF joint slider descriptors for a parsed `.dnmodel` (pure -- no viewer state, so unit-testable).
    Each is a dict: `kind` ('scalar'|'pos'|'rotvec') + a `label` + the slider range (`lo`,`hi`) + either an
    `idx` into q (scalar/pos) or a quaternion base `base` + component `comp` (rotvec). Order follows body
    order; `fixed` joints (0 DOF) are skipped; a `ball` becomes 3 rotation-vector sliders and a `free` base
    3 translation + 3 rotation-vector sliders. Resolved by the viewer's `_dof_get/_dof_set`."""
    pi = float(np.pi)
    out = []

    def rng(src):                                          # model range, but only when the joint is limited
        return src.get("range") if src.get("limited", True) is not False else None

    for b in jm["bodies"]:
        nm = b.get("name", "?")
        qa = b.get("qadr")
        if "coupled" in b:                                 # driven ("mimic") joint: 0 own coords, its angle is
            continue                                       # poly(q_master). Its qadr ALIASES the next owned dof,
                                                           # so a slider here would drive THAT dof (e.g. a Ball hip).
        if "joints" in b:                                  # compound scalar-primitive stack (hinge/slide)
            if qa is None:
                continue
            off = 0
            for prim in b["joints"]:
                t = prim.get("type")
                if t in ("hinge", "revolute"):
                    lo, hi = _dof_slider_range(rng(prim), -pi, pi)
                elif t in ("slide", "prismatic"):
                    lo, hi = _dof_slider_range(rng(prim), -0.5, 0.5)
                else:
                    off += 1
                    continue
                out.append(dict(kind="scalar", idx=int(qa) + off, lo=lo, hi=hi,
                                label=f"{nm}.{prim.get('name', t)}"))
                off += 1
            continue
        j = b.get("joint")
        if j in (None, "fixed") or qa is None:
            continue
        qa = int(qa)
        if j in ("hinge", "revolute"):
            lo, hi = _dof_slider_range(rng(b), -pi, pi)
            out.append(dict(kind="scalar", idx=qa, lo=lo, hi=hi, label=nm))
        elif j in ("slide", "prismatic"):
            lo, hi = _dof_slider_range(rng(b), -0.5, 0.5)
            out.append(dict(kind="scalar", idx=qa, lo=lo, hi=hi, label=nm))
        elif j == "ball":                                  # quat -> 3 rotation-vector sliders
            for k in range(3):
                out.append(dict(kind="rotvec", base=qa, comp=k, lo=-pi, hi=pi, label=f"{nm}.r{'xyz'[k]}"))
        elif j == "free":                                  # 3 translation + 3 rotation-vector
            for k in range(3):
                out.append(dict(kind="pos", idx=qa + k, lo=-2.0, hi=2.0, label=f"{nm}.{'xyz'[k]}"))
            for k in range(3):
                out.append(dict(kind="rotvec", base=qa + 3, comp=k, lo=-pi, hi=pi, label=f"{nm}.r{'xyz'[k]}"))
    return out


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
        `[omega(3), v(3)]` -- ANGULAR FIRST, body frame (core/dyn/articulated.h).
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
        d = load_record(path)                              # canonical reader (.npz or v2 .dnrec); dnrec-format.md P4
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


# The imitation REFERENCE clip to play for each model. These are the LOOP refs (start pose ~= end pose,
# tools/reference/make_loopable_ref.py; docs/training/concepts/loopable-refs.md) that training uses -- so a bare `--ref`
# plays a motion that WRAPS SEAMLESSLY (the playback loops the clip, exactly like the imitation phase-wrap).
# Matches the training ref_path defaults (diffneusim.rl/gpu_*_vec_env.py). $DN_REF overrides. A reference
# is just a (T, nq) qpos trajectory .npz, so `--ref` plays it like a `--pose` trajectory through normal playback.
_MODEL_DEFAULT_REF = {
    "myoleg26": "data/reference/cmu/35_01_loop_myoleg26_ref.npz",
    "myoleg22": "data/reference/cmu/07_01_loop_myoleg22_ref_global.npz",
    # 35_01 is the shared USER-selected default for both leg + full body (matches gpu_*_vec_env.py).
    "fullbody": "data/reference/cmu/35_01_loop_fullbody_ref.npz",
}


def _default_ref_for_model(dnmodel_path):
    """Resolve the training reference clip for a `.dnmodel`: $DN_REF if set, else the per-model default.
    Fail-fast (dev-rules) listing the available refs when the model has no mapping."""
    env = os.environ.get("DN_REF")
    if env:
        assert pathlib.Path(env).exists(), f"$DN_REF does not exist: {env}"
        return env
    stem = pathlib.Path(dnmodel_path).stem
    for key, rel in _MODEL_DEFAULT_REF.items():
        if key in stem:
            p = ROOT / rel
            assert p.exists(), f"default reference for {key} not found: {p} (pass --ref <path>)"
            return str(p)
    avail = sorted((ROOT / "data/reference/cmu").glob("*ref*.npz"))
    raise AssertionError(
        f"no default reference mapping for model {stem!r}; pass an explicit --ref <path>. Available:\n  "
        + "\n  ".join(str(a.relative_to(ROOT)) for a in avail))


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
    """Pose-only `.dnrec` from a `.dnmodel` (torch-free), mirroring tools/render_fullbody.build_dnrec:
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
                ground_half_extent=motion_half_extent(pose, floor=2.5, margin=1.5),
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
    across reloads). For a `.dnmodel` the parsed model + initial pose + declared physics are stashed in
    the meta so the live engine (LiveSim) can be seeded from the exact same source."""

    def __init__(self):
        self._tmp = pathlib.Path(tempfile.mkdtemp(prefix="diffneusim_view_"))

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
def live14_runs(meta):
    """the shipped CPU engine runs this body (a shipped muscle body, its case present, a C++ compiler): diffneusim/engine/live14.py"""
    from diffneusim.engine.live14 import LiveSim14
    return bool(meta) and LiveSim14.available(meta.get("dnmodel_path"))


def live_sim_available(meta):
    """a live sim can start for the clip's body: the CPU engine runs it (live14_runs)"""
    return live14_runs(meta)


def make_live_sim(dnmodel_path, jm, q0_np):
    """the live sim: the shipped CPU engine on a shipped muscle body (diffneusim/engine/live14.py)"""
    from diffneusim.engine.live14 import LiveSim14
    return LiveSim14(dnmodel_path, jm, q0_np)


# ----------------------------------------------------------------------------- headless shot
def render_shot(clip_path, out_png, frame=0, width=1280, height=720,
                muscles="auto", geom_groups=None, camera="auto", dist_scale=1.0, hud=True):
    """Render ONE frame of a clip to a PNG via the shared offscreen renderer (no window needed).
    Uses the identical camera/muscle/ground policy as to_mp4, so the still matches the mp4 look.

    The muscle/group/camera arguments are the SAME RenderOptions fields tools/viz/snapshot.py exposes;
    they are passed through here because snapshot.py only takes a `.dnrec`, and a `.dnmodel` has to come
    through this module's ClipSource first. Without them a model shot was stuck at muscles-on and the
    scene's default framing -- which hides exactly what a collider shot is for (the muscle volumes cover
    the capsules, and a default camera puts a leg model in the middle distance)."""
    from diffneusim.viz import renderer
    opt = renderer.RenderOptions(width=width, height=height, muscle=muscles, geom_groups=geom_groups,
                                 camera=camera, dist_scale=dist_scale, hud=hud)
    prefix = str(pathlib.Path(out_png).with_suffix(""))
    written = renderer.snapshots(clip_path, prefix, frames=[int(frame)], opt=opt)
    return written[0]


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


# ----------------------------------------------------------------------------- interactive window
def _run_window(init_path, pose_override, width, height, start_frame, selftest_out=None, start_sim=False,
                start_bake_frames=None, start_hang=None, start_picker=False):
    import moderngl
    import moderngl_window as mglw
    from diffneusim.viz.camera import OrbitCamera  # noqa: F401 (re-exported for reset via resolve_camera)
    from diffneusim.viz.hud import AxisGizmo
    from diffneusim.viz.ui import ControlPanel, Row
    from diffneusim.viz.render import MUSCLE_RENDER_MODES
    from diffneusim.viz import renderer

    class Viewer(mglw.WindowConfig):
        gl_version = (3, 3)
        title = "diffneusim viewer"
        window_size = (width, height)
        aspect_ratio = None
        resizable = True

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._src = ClipSource()
            # Modern control panel (Blender/MuJoCo style): every control shown with its live state, and
            # each row is clickable (the keyboard shortcut, shown as a chip, is just an accelerator).
            self._panel = ControlPanel(self.ctx, width_px=384, font_size=19)
            self._panel_visible = True
            self._hover_row = -1
            # inline numeric editor: which value row is being typed into (its `action`) + the keystroke buffer.
            self._edit_action = ""
            self._edit_buf = ""
            self._px = 1.0               # framebuffer-px / window-pt (retina); set each render
            self._make_overlays()
            # playback / input state
            self.frame = float(start_frame)
            self.playing = True
            self.speed = 1.0
            self._drag = None            # 'orbit' | 'pan' | 'scrub'
            self._shift = False
            self._last = (0, 0)
            self._cam_track = False      # K: keep the camera target locked on the COM (orbit/zoom still work)
            self._selftest_out = selftest_out   # smoke test: capture the window framebuffer + auto-close
            self._render_count = 0
            self._activated = False             # macOS: bring the window to the foreground once (see on_render)
            self._capture_pending = False       # P / Capture button: grab the frame BEFORE the panel draws
            # idle throttle: moderngl-window redraws the (heavy) scene EVERY vsync tick, so a static view
            # still pins the GPU and drains the battery. When nothing is animating and there's been no input
            # for a moment, sleep in on_render to cap the redraw rate way down (a big battery win); any input
            # or animation instantly restores full framerate. Times in seconds; rates in fps.
            self._last_input_t = time.perf_counter()
            self._idle_after = 0.4              # grace before throttling (keeps interaction snappy)
            self._idle_fps = 6.0                # cap while briefly idle
            self._deep_idle_after = 5.0         # after this long idle, throttle harder
            self._deep_idle_fps = 2.0
            # live-sim (Phase 2) state: real engine, CUDA-only, off by default
            self.sim = None              # LiveSim | None
            self.sim_running = False
            self.sim_dt = 1.0 / 600.0    # editable step dt (feeds the real step())
            self.sim_excite = 0.0        # editable muscle excitation u in [0,1]
            self._sim_budget = 0.0       # wall-clock pacing accumulator
            self._sim_cap = 8            # max engine steps per frame (never block the UI / never fake speed)
            # bake (pre-compute N frames of physics, then replay them instantly): editable frame count +
            # steps/frame (steps/frame auto-tracks dt for ~real-time replay until the design brief sets it).
            self._bake_target = 300      # frames to record
            self._bake_substeps = 8      # engine steps per recorded frame (auto-set from dt on load)
            self._bake_substeps_user = False
            self._baked = False          # the current clip is a baked trajectory (not the static pose)
            self._reset_bake_state()
            # right-side JOINT / MUSCLE control panel (dnmodel only): a scrollable panel of per-DOF joint
            # sliders (kinematic pose-edit) + per-muscle activation sliders. Off by default (U toggles it).
            self._ctrl_panel = ControlPanel(self.ctx, width_px=404, font_size=17, viewport_h=100)
            self._ctrl_visible = True           # on by default (dnmodel); U or the left-panel button hides it
            self._ctrl_hover = -1
            self._mouse_xy = (0, 0)            # last cursor pos (window pt) -> route the wheel to the panel it's over
            self._joint_ctl = []               # per-DOF slider descriptors (built per model in _build_dof_controls)
            self._ctl_by_action = {}           # action-id -> descriptor
            self._ctrl_q = None                # (nq,) editable kinematic pose (None until a dnmodel is loaded)
            self._ctrl_u = np.zeros(0)         # (nm,) per-muscle activation / excitation in [0,1]
            self._muscle_names = []
            # muscle-follow throttle for a JOINT drag: rebuilding all muscle via-points is cheap on a small
            # model (myoLeg ~2 ms) but not on full body (~24 ms), so during a drag we recompute muscles only
            # once at least the LAST rebuild's own duration has elapsed (<=50% duty cycle) -- self-tuning, so
            # light models follow every frame (no lag) and heavy models stay smooth. Release does a final one.
            self._ctrl_last_muscle_t = 0.0     # perf_counter of the last in-drag muscle rebuild
            self._ctrl_muscle_ms = 0.0         # measured cost (ms) of the last muscle rebuild
            self._ctrl_live_q = None           # throttled snapshot of the live sim q (read-only joint tracking)
            self._ctrl_live_t = 0.0
            self._pose_dirty = False           # a joint/muscle edit is pending -> applied ONCE per render frame
            self._models = discover_models()   # general registry for the in-viewer Model picker
            self._model_picker = bool(start_picker)   # picker overlay open? (click the Model row to toggle; --pick)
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
            self.load(init_path, pose_override=pose_override)
            print(__doc__.split("Controls")[1])
            if start_hang is not None:           # --hang: suspend FIRST, so a --sim/--bake seeds from it
                self._hang_clear = float(start_hang)
                self.toggle_hang()
            if start_bake_frames:                # --bake N: launch straight into a bake -> instant replay
                self._bake_target = int(start_bake_frames)
                self._start_bake()
            elif start_sim:                      # --sim: launch straight into live simulation
                self.toggle_sim()
            elif selftest_out:                   # smoke test also exercises the Phase-2 UI + CUDA gate
                self._ctrl_visible = self.meta["kind"] == "dnmodel"   # + the joint/muscle control panel
                self.toggle_sim()

        # --- (re)load a file ------------------------------------------------
        def load(self, path, pose_override=None):
            try:
                clip_path, orig_path, clip, meta = self._src.resolve(path, pose_override=pose_override)
            except Exception as e:                       # a bad/unrenderable model must not kill the viewer
                print(f"could not load {pathlib.Path(path).name}: {e}")
                return
            self.clip_path = clip_path
            self.orig_path = pathlib.Path(orig_path)
            self.meta = meta
            self._opt = renderer.RenderOptions()
            self._install_clip(clip, reset_cam=True)
            # reset any live-sim / bake on (re)load; seed the editable dt from the model's declared physics.
            self.sim = None
            self.sim_running = False
            self._sim_budget = 0.0
            self._baked = False
            self._hang = False                   # a different model is not silently left hanging
            self._edit_action = ""; self._edit_buf = ""
            self._reset_bake_state()
            if meta.get("physics"):
                self.sim_dt = float(meta["physics"]["dt"])
            self._bake_substeps = max(1, round((1.0 / 60.0) / max(self.sim_dt, 1e-9)))  # ~real-time replay
            self._bake_substeps_user = False
            self._build_dof_controls()           # rebuild the joint/muscle sliders for the new model
            self._ctrl_panel.scroll = 0.0
            print(f"loaded {self.orig_path.name}: {meta['kind']} scene={meta['scene']} "
                  f"frames={clip.n_frames} bodies={meta['n_bodies']} "
                  f"channels={list(clip.channels)} {meta['source']}")

        def _install_clip(self, clip, reset_cam):
            """Swap in a clip (loaded file OR a freshly baked trajectory) and rebuild the render Scene from
            it, WITHOUT touching `self.meta` -- so a bake keeps the source `.dnmodel` meta (for re-baking /
            live-sim) while replaying the recorded frames. `reset_cam` refits the camera (a fresh file), or
            leaves it put (a bake, so the view doesn't jump)."""
            self.clip = clip
            self.scene = renderer.make_scene(self.ctx, clip, self._opt)
            self.scene.show_hud = False          # this module owns the HUD (its own info line)
            self.fps_clip = 1.0 / clip.dt if clip.dt > 0 else 60.0
            self.frame = min(self.frame, max(0, clip.n_frames - 1))
            if reset_cam:
                self.reset_camera()

        # --- joint / muscle control panel (right side) -----------------------
        def _build_dof_controls(self):
            """Build the per-DOF joint slider descriptors + the per-muscle activation vector for the
            current model, from the parsed `.dnmodel`. Called on every (re)load. A `.dnrec` (no jm) or a
            rigid model yields empty joint/muscle lists (the panel then just shows a hint). Descriptors are
            plain dicts (kind + indices + range) resolved by `_dof_get/_dof_set` -- no per-DOF closures."""
            self._joint_ctl = []
            self._ctl_by_action = {}
            self._muscle_names = []
            self._base_spec = None
            self._base_dirs = None
            jm = self.meta.get("jm")
            q0 = self.meta.get("q0")
            if jm is None or q0 is None:                       # a .dnrec: nothing to pose-edit
                self._ctrl_q = None
                self._ctrl_u = np.zeros(0)
                return
            self._base_spec = _base_dof_spec(jm)               # the floating base the Y key hangs the model by
            if self._base_spec is not None:
                self._base_dirs = _base_world_dirs(jm, q0, self._base_spec)
            self._ctrl_q = np.asarray(q0, dtype=np.float64).copy()
            for k, desc in enumerate(_joint_slider_descriptors(jm)):
                desc["action"] = f"j{k}"
                self._joint_ctl.append(desc)
                self._ctl_by_action[desc["action"]] = desc
            muscles = jm.get("muscles") or []
            self._muscle_names = [m.get("name", f"m{i}") for i, m in enumerate(muscles)]
            self._ctrl_u = np.zeros(len(muscles), dtype=np.float64)   # start relaxed (0 = passive)

        def _dof_get(self, c, q=None):
            q = self._ctrl_q if q is None else q            # read from an explicit q (live tracking) or the edit pose
            if c["kind"] in ("scalar", "pos"):
                return float(q[c["idx"]])
            return float(_quat_to_rotvec(q[c["base"]:c["base"] + 4])[c["comp"]])

        def _dof_set(self, c, v):
            q = self._ctrl_q
            v = min(c["hi"], max(c["lo"], float(v)))
            if c["kind"] in ("scalar", "pos"):
                q[c["idx"]] = v
            else:                                              # rotvec component -> recompose the quat
                rv = _quat_to_rotvec(q[c["base"]:c["base"] + 4])
                rv[c["comp"]] = v
                q[c["base"]:c["base"] + 4] = _rotvec_to_quat(rv)

        def _slider_spec(self, action):
            """(lo, hi, getter, setter) for a slider `action` (joint DOF or `mus<i>` muscle), or None."""
            if action.startswith("mus"):
                i = int(action[3:])
                if not (0 <= i < self._ctrl_u.size):
                    return None
                return (0.0, 1.0, (lambda: float(self._ctrl_u[i])), (lambda v: self._set_muscle(i, v)))
            c = self._ctl_by_action.get(action)
            if c is None:
                return None
            return (c["lo"], c["hi"], (lambda: self._dof_get(c)), (lambda v: self._dof_set(c, v)))

        def _set_muscle(self, i, v):
            self._ctrl_u[i] = min(1.0, max(0.0, float(v)))

        def _set_slider(self, action, frac):
            """Set a slider from a track fraction in [0,1] (click / drag), then refresh the view."""
            spec = self._slider_spec(action)
            if spec is None:
                return
            lo, hi, _get, setter = spec
            setter(lo + frac * (hi - lo))
            self._after_ctrl_edit(action)

        def _pd_qadr(self):
            """The q indices a PD actuator drives (the model's `actuators` block), as a set."""
            return {int(a["qadr"]) for a in self.meta["jm"].get("actuators", [])}

        def _cap_cpu_pd_dt(self):
            """A PD model on the CPU ext keeps dt <= 1 ms: that path steps contact explicitly and cannot take the PD's
            dt * kd armature fold. At the G1's own 5 ms it bounces and diverges; at 1 ms its root height follows
            MuJoCo's (implicitfast, 5 ms) to ~5 mm over the first second of a PD hold."""
            fd = getattr(self.sim, "fixed_dt", None)   # the D16 CPU engine steps its law's substep only (live14.py)
            if fd is not None and self.sim_dt != fd:
                print(f"live-sim on {self.sim.label}: dt {self.sim_dt:.1e} -> {fd:.1e} (the law's substep)")
                self.sim_dt = fd
                if not self._bake_substeps_user:
                    self._bake_substeps = max(1, round((1.0 / 60.0) / self.sim_dt))
            if self.sim.pd is not None and self.sim.backend == "cpu" and self.sim_dt > 1e-3:
                print(f"PD model on the CPU ext: dt {self.sim_dt:.1e} -> 1.0e-03 (explicit contact and PD damping)")
                self.sim_dt = 1e-3
                if not self._bake_substeps_user:                          # keep steps/frame ~real-time
                    self._bake_substeps = max(1, round((1.0 / 60.0) / self.sim_dt))

        def _after_ctrl_edit(self, action):
            """Flag the edit for a SINGLE coalesced apply in `on_render` (so a fast slider drag, which fires
            many mouse events per frame, can't stack FK + muscle rebuilds and stall the loop). A muscle edit
            during live-sim needs nothing here (the engine reads `_ctrl_u` each step)."""
            if action.startswith("mus") and self.sim is not None:
                return
            if self.sim is not None and self.sim.pd is not None:   # live PD: a joint slider moves its TARGET
                self.sim.set_pd_targets(self._ctrl_q)
                return
            self._pose_dirty = True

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
            dragging = isinstance(self._drag, tuple) and self._drag and self._drag[0] == "slider"
            if muscles and dragging:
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

        def _build_control_rows(self, fi):
            """Rows for the right-side control panel: per-DOF joint sliders (static pose-edit) + per-muscle
            activation sliders (colour when static, per-muscle drive during live-sim)."""
            rows = [Row("header", "CONTROL"), Row("button", "✕ close", key="U", action="ctrlpanel")]
            if self.meta.get("jm") is None:
                rows.append(Row("text", "controls", value="need a .dnmodel"))
                return rows
            static = self.sim is None and not self._baking and self.clip.n_frames == 1
            live = self.sim is not None
            if self._joint_ctl:
                pd_q = self._pd_qadr() if live and self.sim.pd is not None else set()
                rows.append(Row("header", "JOINTS" + (" · PD targets (live)" if pd_q else
                                                      " · live (read-only)" if live else "")))
                if static or live:
                    qsrc = None
                    if static:
                        rows.append(Row("button", "Reset pose", action="ctrl_reset"))
                    else:                                    # live-sim: the joint VALUES track the sim (no edit)
                        now = time.perf_counter()            # throttle the GPU->CPU q read to ~15 fps
                        if self._ctrl_live_q is None or now - self._ctrl_live_t > 0.066:
                            self._ctrl_live_q = self.sim.q_np(); self._ctrl_live_t = now
                        qsrc = self._ctrl_live_q
                    for c in self._joint_ctl:
                        target = c["kind"] == "scalar" and c["idx"] in pd_q      # a live PD target: editable
                        v = self._dof_get(c, None if target else qsrc)
                        lo, hi = c["lo"], c["hi"]
                        frac = (v - lo) / (hi - lo) if hi > lo else 0.5
                        rows.append(Row("slider", c["label"], value=f"{v:+.2f}",
                                        frac=min(1.0, max(0.0, frac)), action=c["action"],
                                        enabled=static or target))   # other live rows are read-only (value follows)
                else:
                    rows.append(Row("text", "joints", value="static pose or live-sim"))
            if self._muscle_names:
                rows.append(Row("header", f"MUSCLES · {'drive' if live else 'colour'}"))
                if static or live:                       # actionable: colour the static pose, or drive live-sim
                    rows += [Row("button", "Relax all (0)", action="mus_zero"),
                             Row("button", "Set all 0.5", action="mus_half")]
                    for i, nm in enumerate(self._muscle_names):
                        u = float(self._ctrl_u[i])
                        rows.append(Row("slider", nm, value=f"{u:.2f}", frac=u, action=f"mus{i}"))
                else:                                    # baked replay owns frame 0 -> sliders can't update it
                    rows.append(Row("text", "muscles", value="static pose or live-sim"))
            return rows

        # --- root suspension: hang the model in the air (Y) ------------------
        def _hang_why_not(self):
            """Empty when this model can be hung, else the short reason (shown on the disabled row)."""
            if self.meta["kind"] != "dnmodel":
                return "needs a .dnmodel"
            if self._base_spec is None:
                return "no floating base"
            if not _base_lifts_vertically(self._base_dirs):
                return "base has no vertical dof"
            return ""

        def toggle_hang(self):
            """Y / the panel toggle: suspend the model by its floating base, or release it (releasing
            leaves it where it hangs -- the next step drops it from there, same as stopping the sim)."""
            if self._baking:                         # the pin is part of the physics being recorded
                print("bake in progress — cancel it (Esc) first")
                return
            if self._hang:
                self._hang = False
                if self.sim is not None:
                    self.sim.set_pin(None)
                print("root hang OFF (base released)")
                return
            why = self._hang_why_not()
            if why:
                print(f"root hang unavailable: {why}")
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
                print("root hang: the sim has diverged (non-finite qpos); reset it (R) first")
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

        # --- live simulation (Phase 2): the REAL engine, CUDA-only -----------
        def toggle_sim(self):
            """Start/stop live physics through the REAL engine (`diffneusim.load()` on CUDA, or the CPU ext
            on a no-GPU Mac). dnmodel-only. An unsupported CPU model is reported and the tool stays a viewer."""
            if self._baking:                         # a bake owns the sim; don't yank it out mid-record
                print("bake in progress — cancel it (Esc) first")
                return
            if self.sim is not None:                 # already live -> stop, FREEZE at the current pose
                self.sim = None
                self.sim_running = False
                # keep the last simulated pose (bones AND muscles stay put) rather than snapping back to
                # the loaded model pose -- stopping should freeze the result, not teleport to reset.
                print("live-sim stopped (frozen at current pose)")
                return
            if self.meta["kind"] != "dnmodel":
                print("live-sim needs a .dnmodel (a .dnrec is a recorded trajectory -- just play it)")
                return
            if not live_sim_available(self.meta):
                print("live-sim unavailable: no CUDA GPU and the CPU ext is not built. Build it with "
                      "`cmake -S bindings -B bindings/build_cpu -GNinja -DPython_EXECUTABLE=$(pwd)/python/"
                      ".venv/bin/python && cmake --build bindings/build_cpu --target _diffneusim_rl`.")
                return
            try:
                self.sim = make_live_sim(self.meta["dnmodel_path"], self.meta["jm"],
                                   self._ctrl_q if self._ctrl_q is not None else self.meta["q0"])
            except Exception as e:                              # e.g. CPU ext has no backend for this size
                print(f"live-sim not started: {e}")
                self.sim = None
                return
            self._cap_cpu_pd_dt()
            self.sim.dt = self.sim_dt
            self.sim_running = True
            self._sim_budget = 0.0
            self.scene._trail_pts = []           # fresh COM track for this live-sim run (T-key overlay)
            # live contact-force arrows: the dnmodel clip carries no contact channel, so allocate one
            # (1, ncon, 7) and drive it from the engine's own contact force each step (see _sim_advance).
            # Default ON so contacts are visible immediately; the F key / panel toggle still hides them.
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
            self.sim.excitation = self.sim_excite
            if self.sim.has_muscle:                        # per-muscle drive from the control-panel sliders
                self.sim.excitation_vec = self._ctrl_u if self._ctrl_u.size == self.sim.nm else None
            self._sim_budget += frametime * self.speed
            nsteps = min(self._sim_cap, int(self._sim_budget / max(self.sim_dt, 1e-6)))
            self._sim_budget -= nsteps * self.sim_dt
            for _ in range(nsteps):
                self.sim.step(self.sim_dt)
                if not self.sim.finite():
                    self.sim_running = False
                    print(f"live-sim diverged (non-finite qpos) at step {self.sim.n_steps}; paused")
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
            The frames are accumulated incrementally by `_bake_step` (called from on_render), so the UI /
            progress bar stay live while a heavy model bakes."""
            if self.meta["kind"] != "dnmodel":
                print("bake needs a .dnmodel (a .dnrec is already a recorded trajectory -- just play it)")
                return
            if self._baking:
                return
            if not live_sim_available(self.meta):
                print("bake unavailable: no CUDA GPU and the CPU ext is not built (see the live-sim hint).")
                return
            try:
                if self.sim is None:
                    self.sim = make_live_sim(self.meta["dnmodel_path"], self.meta["jm"],
                                   self._ctrl_q if self._ctrl_q is not None else self.meta["q0"])
                else:
                    self.sim.reset()                  # deterministic: every bake starts from the same q0
            except Exception as e:                    # e.g. CPU ext has no backend for this size
                print(f"bake not started: {e}")
                self.sim = None
                return
            self._cap_cpu_pd_dt()
            if self.sim.pd is not None and self._ctrl_q is not None:   # the panel's targets, not the reset's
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
            pose into the Scene so the design brief watches it build. Finishes / diverges -> assemble the clip."""
            self.sim.excitation = self.sim_excite     # live edits to excitation apply as the bake runs
            if self.sim.has_muscle:                    # per-muscle drive from the control-panel sliders
                self.sim.excitation_vec = self._ctrl_u if self._ctrl_u.size == self.sim.nm else None
            jm = self.meta["jm"]
            t_end = time.perf_counter() + 0.08        # ~80 ms/frame budget -> UI still refreshes during bake
            last = None
            while self._bake_i < self._bake_target and time.perf_counter() < t_end:
                for _ in range(self._bake_substeps):
                    self.sim.step(self.sim_dt)
                if not self.sim.finite():
                    print(f"bake diverged (non-finite qpos) at frame {self._bake_i}; keeping the good frames")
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
            install it as the current clip, so playback/scrub is now instant. Keeps the `.dnmodel` meta so
            the BAKE / live-sim controls stay available for another run."""
            jm = self.meta["jm"]
            T = self._bake_i
            if T < 2:
                print("bake produced <2 frames; nothing to replay")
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
                        ground_half_extent=motion_half_extent(poses), com=com_track(jm, poses))
            self.sim = None                           # baking done: back to (fast) playback of the clip
            self.sim_running = False
            self._reset_bake_state()
            self._install_clip(DnRec(str(out)), reset_cam=False)
            self._baked = True
            self.frame = 0.0
            self.playing = True
            print(f"baked {T} frames @ dt={dt_clip:.3e} ({T * dt_clip:.2f}s) -> replaying")

        def _cancel_bake(self):
            self._reset_bake_state()
            self.sim = None
            print("bake cancelled")

        # --- idle detection (drives the on_render battery throttle) ----------
        def _note_input(self):
            """Mark 'the user just interacted' -> restore full framerate (called from every input handler)."""
            self._last_input_t = time.perf_counter()

        def _animating(self):
            """True when the view is genuinely changing on its own and must keep rendering at full rate:
            playing a multi-frame clip, live-sim stepping, baking, mid-drag, or a pending capture/selftest."""
            return bool(
                self._baking
                or (self.sim is not None and self.sim_running)
                or (self.sim is None and self.playing and self.clip.n_frames > 1)
                or self._drag is not None
                or self._capture_pending
                or self._selftest_out)

        def reset_camera(self):
            self.cam = renderer.resolve_camera(self.clip, self._opt)

        def _current_com(self, fi):
            """World COM the camera tracks. A live-sim computes it from the current pose (so tracking is
            independent of the COM-trail toggle); playback reads the precomputed com channel. None if the
            clip carries no COM (camera stays put)."""
            if self.sim is not None:
                return com_track(self.meta["jm"], self.scene.poses[0][None])[0, 0]
            if self.scene.com is not None:
                return np.asarray(self.scene.com[fi, 0], np.float32)
            return None

        # --- overlay GL resources (scrub bar + axis gizmo; controls via ui.ControlPanel) --
        def _make_overlays(self):
            self._bar_prog = self.ctx.program(
                vertex_shader="""#version 330
                    in vec2 in_pos; uniform vec4 u_rect;
                    void main(){ vec2 p=u_rect.xy+in_pos*u_rect.zw; gl_Position=vec4(p*2.0-1.0,0.0,1.0); }""",
                fragment_shader="""#version 330
                    uniform vec4 u_color; out vec4 f; void main(){ f=u_color; }""")
            quad = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], dtype="f4")
            self._bar_vao = self.ctx.vertex_array(
                self._bar_prog, [(self.ctx.buffer(quad.tobytes()), "2f", "in_pos")])
            # axis gizmo: the SHARED renderer widget (labeled X/Y/Z balls, top-right) so the window's
            # orientation cue matches the mp4 renderer's exactly (one implementation, one look).
            self._gizmo = AxisGizmo(self.ctx, size_px=108)

        # --- per-frame ------------------------------------------------------
        def on_render(self, t, frametime):
            _t0 = time.perf_counter()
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
            if self._baking:                             # bake mode: pre-computing frames (non-blocking)
                self._bake_step()
                fi = 0
            elif self.sim is not None:                   # live-sim mode: engine drives frame 0
                if self.sim_running:
                    self._sim_advance(frametime)
                fi = 0
            else:                                        # playback / static mode
                if self.playing and self.clip.n_frames > 1:
                    self.frame += frametime * self.fps_clip * self.speed
                    if self.frame >= self.clip.n_frames:
                        self.frame = 0.0
                fi = int(self.frame) % self.clip.n_frames
            self._maybe_apply_pose_edit()                # coalesce joint/muscle slider edits -> one FK/frame
            if self._cam_track:                          # lock the orbit target on the COM so it stays framed
                c = self._current_com(fi)                # while walking (orbit/zoom stay relative to the COM)
                if c is not None:
                    self.cam.target = c.astype(np.float32)
            self.ctx.clear(0.10, 0.11, 0.13, 1.0)
            w, h = self.wnd.buffer_size
            self._px = w / max(1, self.wnd.size[0])       # framebuffer px per window pt (retina = 2.0)
            proj = self.cam.proj(w / h)
            view = self.cam.view()
            self.scene.render(fi, view, proj, self.cam.eye())
            if self.scene.show_hud:
                self.scene.draw_hud(w, h, fi, view, proj)
            self._draw_gizmo(w, h, view)                  # top-right (panel is top-left -> no conflict)
            if self._capture_pending:                     # grab the clean render+HUD frame (no panel/scrub)
                self._capture_pending = False
                self._save_capture(w, h)
            if self._panel_visible:
                # capped at the window (above the bottom scrub bar) so a long panel -- the model picker -- scrolls
                self._panel.viewport_h = max(120, h - int(14 * self._px) - int(max(46 * self._px, h * 0.06)))
                self._panel.layout(self._build_rows(fi))
                self._panel.draw(w, h, int(14 * self._px), int(14 * self._px), hover=self._hover_row,
                                 edit_action=self._edit_action, edit_buf=self._edit_buf)
            if self._ctrl_visible and self.meta["kind"] == "dnmodel":     # right-side joint/muscle panel (scrollable)
                cp = self._ctrl_panel
                top = int(130 * self._px)                                # clear the top-right axis gizmo
                margin = int(12 * self._px)
                bottom = int(max(46 * self._px, h * 0.06))               # keep clear of the bottom scrub bar
                cp.viewport_h = max(120, h - top - bottom)
                cp.layout(self._build_control_rows(fi))
                cp.draw(w, h, w - cp.W - margin, top, hover=self._ctrl_hover,
                        edit_action=self._edit_action, edit_buf=self._edit_buf)
            if self.sim is None and not self._baking:
                self._draw_scrub(fi)
            self._render_count += 1
            if self._selftest_out and self._render_count >= 5 and not self._baking:  # let a --bake finish first
                # Prove the real window GL context rendered: read its framebuffer, save, close.
                data = self.ctx.screen.read(components=3, alignment=1)
                img = np.flipud(np.frombuffer(data, np.uint8).reshape(h, w, 3))
                from PIL import Image
                Image.fromarray(img).save(self._selftest_out)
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

        def _build_rows(self, fi):
            """Flat list of control Rows built from the live state -- every action is shown with its
            current value + the key that triggers it, and (via `action`) is clickable."""
            s = self.scene
            if self._model_picker:                       # picker overlay owns the panel while open
                return self._model_picker_rows()
            is_dnmodel = self.meta["kind"] == "dnmodel"
            has_muscle = bool(self.meta.get("jm") and self.meta["jm"].get("muscles"))
            rows = [Row("header", "FILE"),
                    Row("text", self.orig_path.name),                    # full width (may be long; no chip to collide)
                    Row("text", f"{self.meta['n_bodies']} bodies · {self.meta['kind']}", value=self.meta["scene"]),
                    Row("button", f"Model: {self.orig_path.stem}  ▸", action="modelpick")]
            if is_dnmodel:                                                # right-side joint/muscle control panel
                rows.append(Row("button", ("▾ " if self._ctrl_visible else "▸ ") + "Joint / Muscle control",
                                key="U", action="ctrlpanel"))
            # --- SIMULATE (dnmodel only): live-sim controls + the editable engine params (dt/excitation) ---
            if is_dnmodel:
                rows.append(Row("header", f"SIMULATE{' · ' + self.sim.backend if self.sim else ''}"))
                if self._baking:                                         # baking: no live-sim controls (they'd kill it)
                    rows.append(Row("text", "state", value="baking…"))
                elif self.sim is not None:                               # live simulation running
                    rows += [Row("button", "Stop live-sim", key="M", action="sim"),
                             Row("button", "Pause stepping" if self.sim_running else "Resume stepping",
                                 key="Space", action="playpause"),
                             Row("button", "Reset to initial", key="R", action="reset"),
                             Row("text", "step", value=f"{self.sim.n_steps}  "
                                 + ("running" if self.sim_running else "paused"))]
                else:
                    ok = live_sim_available(self.meta)
                    rows.append(Row("button", "Start live-sim (real engine)" + ("" if ok else " — no GPU/ext"),
                                    key="M", action="sim", enabled=ok))
                rows.append(Row("value", "dt", value=f"{self.sim_dt:.3e}", action="dt"))
                if has_muscle:
                    rows.append(Row("value", "excitation", value=f"{self.sim_excite:.2f}", action="excite"))
                # root suspension: hold the floating base in the air so the model cannot fall
                why = self._hang_why_not()
                rows.append(Row("toggle", "Hang root in air", key="Y", checked=self._hang,
                                action="hang", enabled=not why))
                if why:
                    rows.append(Row("text", "hang", value=why))
                elif self._hang:
                    rows += [Row("value", "clearance", value=f"{self._hang_clear:.2f} m", action="hangclear"),
                             Row("toggle", "hold base orientation", checked=self._hang_hold_rot,
                                 action="hangrot")]
                # --- BAKE: pre-compute N frames of physics, then replay them instantly ---
                rows.append(Row("header", "BAKE"))
                if self._baking:
                    rows.append(Row("progress", "baking",
                                    value=f"{self._bake_i}/{self._bake_target}",
                                    frac=self._bake_i / max(1, self._bake_target)))
                    rows.append(Row("button", "Cancel bake", key="Esc", action="bakecancel"))
                else:
                    okb = live_sim_available(self.meta)
                    dt_clip = self.sim_dt * self._bake_substeps
                    rows += [Row("value", "frames", value=str(self._bake_target), action="bakeframes"),
                             Row("value", "steps/frame", value=str(self._bake_substeps), action="bakesubsteps"),
                             Row("text", "≈ motion", value=f"{self._bake_target * dt_clip:.2f}s · {1.0 / max(dt_clip, 1e-9):.0f}fps"),
                             Row("button", "Bake » record & replay" + ("" if okb else " — no GPU/ext"),
                                 key="N", action="bake", enabled=okb)]
                    if self._baked:
                        rows.append(Row("text", "replaying bake", value=f"{self.clip.n_frames} frames"))
                        rows.append(Row("button", "Reload model pose", action="reload"))
            # --- PLAYBACK (any clip that isn't live-sim / baking): scrub the current trajectory ---
            if self.sim is None and not self._baking:
                rows.append(Row("header", "PLAYBACK"))
                if self.clip.n_frames <= 1:
                    rows.append(Row("text", "static pose", value="1 frame — bake or live-sim it"))
                else:
                    rows += [Row("button", "Pause" if self.playing else "Play", key="Space", action="playpause"),
                             Row("button", "Restart", key="R", action="reset"),
                             Row("text", "frame", value=f"{fi + 1}/{self.clip.n_frames}  {int(round(self.fps_clip))}fps"),
                             Row("value", "speed", value=f"{self.speed:.2f}x", key="[ ]", action="speed")]
            elif self.sim is not None:                                   # live-sim: speed paces the wall clock
                rows.append(Row("value", "speed", value=f"{self.speed:.2f}x", key="[ ]", action="speed"))
            rows.append(Row("header", "DISPLAY"))
            # A group is named by what its geoms ARE (the `collider` tag dnrec_io stamps on the overlays),
            # not by its number: the self-collision capsules live in group 7, which a bare "group 7" hid.
            cname = {"sphere": "Ground contacts", "self": "Self colliders"}
            for gi in sorted({int(g["group"]) for g in s.geoms}):        # geom render groups (labeled + stateful)
                members = [g for g in s.geoms if int(g["group"]) == gi]
                accent = tuple(members[0]["rgba"][:3])
                kinds = {g["collider"] for g in members}
                label = ("Model" if gi == 0
                         else cname[next(iter(kinds))] if len(kinds) == 1 and next(iter(kinds)) in cname
                         else f"group {gi}")
                rows.append(Row("toggle", label, key=str(gi),
                                checked=gi in s.enabled_geom_groups, action=f"group{gi}", accent=accent))
            rows += [Row("toggle", "Shadow", key="H", checked=s.show_shadow, action="shadow"),
                     Row("toggle", "COM trail", key="T", checked=s.show_trail, action="trail"),
                     Row("toggle", "Contact arrows", key="F", checked=s.show_contact, action="contact")]
            if s._has_muscle_data():
                rows.append(Row("segmented", "Muscle render", key="G",
                                 options=MUSCLE_RENDER_MODES, value=s.muscle_mode, action="muscle"))
                rows.append(Row("toggle", "Muscle fibres", key="J",
                                 checked=s.fascicle_strength > 0.0, action="fascicle"))
                rows.append(Row("toggle", "Muscle bundle", key="B",
                                 checked=s.muscle_bundle > 1, action="bundle"))
            rows.append(Row("button", "Capture PNG → Finder", key="P", action="capture"))
            rows += [Row("header", "CAMERA"),
                     Row("button", "Reset view (fit)", key="V", action="cam"),
                     Row("toggle", "Track COM", key="K", checked=self._cam_track, action="camtrack"),
                     Row("text", "drag orbit · shift pan · wheel zoom")]
            phys = self.meta.get("physics")
            rows.append(Row("header", "PHYSICS"))
            if phys is not None:
                g = phys["gravity"]
                rows += [Row("text", "gravity", value=f"[{g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f}]"),
                         Row("text", "contact", value=str(phys["contact_mode"])),
                         Row("text", "precision", value=str(phys["precision"]))]
            live = "D16 CPU engine" if live14_runs(self.meta) else "no (a shipped muscle body only)"
            rows.append(Row("text", "live-sim", value=live))
            return rows

        def _model_picker_rows(self):
            """Panel content while the model picker is open: one clickable button per registered model
            (current marked), replacing the normal sections; the panel scrolls when the list is taller than
            the window. A name wider than the panel wraps at its underscores onto continuation rows that pick
            the same model (the full-body variants share a 40-character prefix, so a truncated name cannot
            tell them apart), and a gap separates name families (the first `_` token)."""
            cur = pathlib.Path(self.orig_path).resolve()
            p = self._panel
            rows = [Row("header", f"select model ({len(self._models)})"), Row("button", "✕ close", action="modelpick")]
            family = None
            for i, (name, path) in enumerate(self._models):
                is_cur = pathlib.Path(path).resolve() == cur
                if family is not None and name.split("_")[0] != family:
                    rows.append(Row("gap"))
                family = name.split("_")[0]
                swatch = int(p.row_h * 0.34) + 8 if is_cur else 0         # the accent swatch before the label
                lines = _wrap_at_underscores(("● " if is_cur else "") + name, p.font, p.W - 2 * p.pad - 16 - swatch)
                for k, line in enumerate(lines):
                    rows.append(Row("button", line, action=f"model:{i}",
                                    accent=(1.0, 0.71, 0.18) if is_cur and k == 0 else ()))
            return rows

        def _dispatch(self, action):
            """Apply a clicked/keyed control action (same effect as its keyboard accelerator)."""
            s = self.scene
            if action == "modelpick":                    # toggle the general model picker overlay
                self._model_picker = not self._model_picker
                self._panel.scroll = 0.0
                return
            if action.startswith("model:"):              # load a picked model (swaps the whole clip/scene)
                self._model_picker = False
                self._panel.scroll = 0.0
                self.load(self._models[int(action.split(":", 1)[1])][1])
                return
            if action == "sim":
                self.toggle_sim()
            elif action == "playpause":
                if self.sim is not None:
                    self.sim_running = not self.sim_running
                elif (not self._baking and self.meta["kind"] == "dnmodel"
                      and self.clip.n_frames <= 1 and live_sim_available(self.meta)):
                    self.toggle_sim()                       # MuJoCo-style: Space starts the live sim on a static model
                else:
                    self.playing = not self.playing
            elif action == "reset":
                if self._baking:
                    return                                  # a bake resets from q0 on its own; don't disturb it
                if self.sim is not None:
                    self.sim.reset(); self._sim_budget = 0.0
                    if self.sim.pd is not None and self._ctrl_q is not None:   # keep the panel's PD targets
                        self.sim.set_pd_targets(self._ctrl_q)
                    self.scene._trail_pts = []              # fresh COM trail from the reset pose
                    self._hang_refit()                      # reset to the HUNG pose when suspended
                    self._push_sim_pose()                   # snap the view back to the reset pose immediately
                else:
                    self.frame = 0; self.playing = True
            elif action == "hang":
                self.toggle_hang()
            elif action == "hangrot":                    # held base orientation (test stand) vs free to swing
                self._hang_hold_rot = not self._hang_hold_rot
                if self._hang:
                    self._hang_refit()                   # reinstall the pin with/without the rotation dofs
                else:
                    print(f"root hang: base orientation {'held' if self._hang_hold_rot else 'free (swings)'}")
            elif action == "bake":
                self._start_bake()
            elif action == "bakecancel":
                self._cancel_bake()
            elif action == "reload":                    # drop the baked clip, show the model's static pose again
                self.load(str(self.meta["dnmodel_path"]))
            elif action.startswith("group"):
                self._toggle_group(int(action[5:]))
            elif action == "shadow":
                s.show_shadow = not s.show_shadow
            elif action == "trail":
                s.show_trail = not s.show_trail
            elif action == "contact":
                s.show_contact = not s.show_contact
            elif action == "muscle":
                print(f"muscle render: {s.cycle_muscle_mode()}")
            elif action == "fascicle":
                print(f"muscle fibres: {s.toggle_fascicle()}")
            elif action == "bundle":
                print(f"muscle bundle: {s.toggle_bundle()} rods")
            elif action == "capture":
                self._request_capture()
            elif action == "cam":
                self.reset_camera()
            elif action == "camtrack":
                self._cam_track = not self._cam_track
                print(f"camera track COM: {'on' if self._cam_track else 'off'}")
            elif action == "ctrlpanel":                  # show/hide the right-side joint/muscle panel
                self._ctrl_visible = not self._ctrl_visible
                if self._ctrl_visible:
                    self._ctrl_panel.scroll = 0.0
                    self._pose_dirty = True              # sync the shown pose/colours to the editable state
            elif action == "ctrl_reset":                 # restore the model's initial pose + relax muscles
                if self._ctrl_q is not None:
                    self._ctrl_q[:] = np.asarray(self.meta["q0"], dtype=np.float64)
                    self._ctrl_u[:] = 0.0
                    self._pose_dirty = True
            elif action == "mus_zero":
                if self._ctrl_u.size:
                    self._ctrl_u[:] = 0.0; self.sim_excite = 0.0
                    self._after_ctrl_edit("mus0")
            elif action == "mus_half":
                if self._ctrl_u.size:
                    self._ctrl_u[:] = 0.5; self.sim_excite = 0.5
                    self._after_ctrl_edit("mus0")

        # --- editable numeric fields (dt / speed / excitation / bake frames+steps) -----
        # An editable `value` row supports two gestures: click −/+ to NUDGE, or click the value to TYPE a
        # number in (Enter commits, Esc cancels). `_apply_value` is the single place a parsed/clamped number
        # is written back to the matching state, shared by the editor commit and the steppers.
        def _apply_value(self, action, v):
            """Write a validated float `v` to the state behind `action`, clamped to a sane range."""
            if action == "dt":
                self.sim_dt = float(min(1e-1, max(1e-6, v)))
                if not self._bake_substeps_user:                          # keep steps/frame ~real-time
                    self._bake_substeps = max(1, round((1.0 / 60.0) / max(self.sim_dt, 1e-9)))
                if self.sim is not None:
                    self.sim.dt = self.sim_dt
            elif action == "speed":
                self.speed = float(min(64.0, max(0.01, v)))
            elif action == "excite":
                self.sim_excite = float(min(1.0, max(0.0, v)))
                if self._ctrl_u.size:                                     # "excitation" is a SET-ALL for the per-muscle vector
                    self._ctrl_u[:] = self.sim_excite
                if self.sim is not None:
                    self.sim.excitation = self.sim_excite
                self._after_ctrl_edit("mus0")                             # static: recolour; live: no-op
            elif action == "hangclear":
                self._hang_clear = float(min(5.0, max(0.0, v)))
                self._hang_refit()
            elif action == "bakeframes":
                self._bake_target = int(min(200000, max(1, round(v))))
            elif action == "bakesubsteps":
                self._bake_substeps = int(max(1, round(v)))
                self._bake_substeps_user = True
            else:                                                         # joint / muscle slider (typed value)
                spec = self._slider_spec(action)
                if spec is not None:
                    _lo, _hi, _get, setter = spec
                    setter(v)
                    self._after_ctrl_edit(action)

        def _nudge(self, action, up):
            """−/+ stepper: multiplicative for dt/speed/steps (span decades cleanly), additive for the rest."""
            if action == "dt":
                self._apply_value("dt", self.sim_dt * (1.5 if up else 1 / 1.5))
            elif action == "speed":
                self._apply_value("speed", self.speed * (1.5 if up else 1 / 1.5))
            elif action == "excite":
                self._apply_value("excite", self.sim_excite + (0.05 if up else -0.05))
            elif action == "hangclear":
                self._apply_value("hangclear", self._hang_clear + (0.05 if up else -0.05))
            elif action == "bakeframes":
                self._apply_value("bakeframes", self._bake_target + (50 if up else -50))
            elif action == "bakesubsteps":
                self._apply_value("bakesubsteps", round(self._bake_substeps * (1.5 if up else 1 / 1.5))
                                  if up else max(1, round(self._bake_substeps / 1.5)))

        def _begin_edit(self, action):
            """Open the inline editor on `action`'s value row (committing any editor already open)."""
            self._commit_edit()
            self._edit_action = action
            self._edit_buf = ""

        def _commit_edit(self):
            """Parse the typed buffer and apply it; a blank/invalid buffer just closes the editor (keeps
            the old value). User keyboard input is untrusted I/O, so the float parse is guarded (a typo like
            "1.2.3" must not crash the viewer) -- this is input validation, not swallowing a logic error."""
            action, buf = self._edit_action, self._edit_buf.strip()
            self._edit_action = ""; self._edit_buf = ""
            if not action or not buf:
                return
            try:
                v = float(buf)
            except ValueError:
                print(f"ignored invalid number for {action!r}: {buf!r}")
                return
            self._apply_value(action, v)

        def _handle_edit_key(self, key, keys):
            """Keys while the inline editor is open. Number entry reads PHYSICAL key codes (digits / . / -
            / e / +) rather than composed unicode, so a non-Latin input mode (e.g. a Korean keyboard layout)
            can't turn a keystroke into a Hangul character -- the numeric field stays usable in any IME
            state. Enter commits, Esc cancels, Backspace deletes."""
            if key in (keys.ENTER, getattr(keys, "NUMPAD_ENTER", -1)):
                self._commit_edit()
                return
            if key == keys.ESCAPE:
                self._edit_action = ""; self._edit_buf = ""
                return
            if key == keys.BACKSPACE:
                self._edit_buf = self._edit_buf[:-1]
                return
            ch = self._edit_char_for(key, keys)
            if ch and len(self._edit_buf) < 16:
                self._edit_buf += ch

        def _edit_char_for(self, key, keys):
            """Map a PHYSICAL key code to the character it contributes to a numeric field, or None.
            Layout-independent (uses key codes, not the IME's composed text)."""
            d = self._digit(key, keys)
            if d is not None:
                return str(d)
            table = {getattr(keys, "PERIOD", -9): ".", getattr(keys, "NUMPAD_DECIMAL", -9): ".",
                     getattr(keys, "MINUS", -9): "-", getattr(keys, "NUMPAD_SUBTRACT", -9): "-",
                     getattr(keys, "PLUS", -9): "+", getattr(keys, "NUMPAD_ADD", -9): "+",
                     getattr(keys, "E", -9): "e"}
            return table.get(key)

        def on_unicode_char_entered(self, char):
            """Numeric entry is driven from PHYSICAL key codes in `_handle_edit_key` (IME-independent), so
            composed unicode characters are intentionally ignored here (a Korean layout would otherwise
            insert Hangul); we only note the keystroke for the idle throttle."""
            self._note_input()

        def _draw_gizmo(self, w, h, view):
            self._gizmo.draw(w, h, view)         # shared labeled X/Y/Z widget, top-right

        def _draw_scrub(self, fi):
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            self._bar_prog["u_rect"].value = (0.04, 0.028, 0.92, 0.016)
            self._bar_prog["u_color"].value = (0.25, 0.25, 0.30, 0.8)
            self._bar_vao.render(moderngl.TRIANGLES)
            frac = fi / max(1, self.clip.n_frames - 1)
            self._bar_prog["u_rect"].value = (0.04, 0.028, 0.92 * frac, 0.016)
            self._bar_prog["u_color"].value = ((1.0, 0.7, 0.1, 0.95) if self.playing
                                               else (0.6, 0.6, 0.65, 0.95))
            self._bar_vao.render(moderngl.TRIANGLES)
            self.ctx.disable(moderngl.BLEND)
            self.ctx.enable(moderngl.DEPTH_TEST)

        # --- input ----------------------------------------------------------
        def on_files_dropped_event(self, x, y, paths):
            self._note_input()
            if not paths:
                return
            try:                                  # a bad drop should not kill the window; keep the current clip
                self.load(paths[0])
            except Exception as e:                # noqa: BLE001 (interactive UX: report + keep running)
                print(f"drop load failed for {paths[0]}: {e}")

        def on_key_event(self, key, action, modifiers):
            self._note_input()
            keys = self.wnd.keys
            self._shift = modifiers.shift
            if action != keys.ACTION_PRESS:
                return
            if self._edit_action:                         # inline numeric editor owns the keyboard
                self._handle_edit_key(key, keys)
                return
            digit = self._digit(key, keys)
            if digit is not None:
                self._toggle_group(digit)
                return
            if key in (keys.ESCAPE, keys.Q):
                if self._baking:                          # Esc first cancels an in-progress bake, not the app
                    self._cancel_bake()
                else:
                    self.wnd.close()
            elif key == keys.M:
                self.toggle_sim()
            elif key == keys.N:
                self._start_bake()
            elif key in (keys.O, keys.C):                 # show/hide the control panel (clean view)
                self._panel_visible = not self._panel_visible
            elif key == keys.U:                           # show/hide the joint/muscle control panel
                self._dispatch("ctrlpanel")
            elif key == keys.SPACE:
                self._dispatch("playpause")
            elif key == keys.RIGHT and self.sim is None:
                self.playing = False; self.frame = min(self.clip.n_frames - 1, int(self.frame) + 1)
            elif key == keys.LEFT and self.sim is None:
                self.playing = False; self.frame = max(0, int(self.frame) - 1)
            elif key == keys.HOME and self.sim is None:
                self.frame = 0
            elif key == keys.END and self.sim is None:
                self.frame = self.clip.n_frames - 1
            elif key == keys.R:
                self._dispatch("reset")
            elif key == keys.V:
                self.reset_camera()
            elif key == keys.RIGHT_BRACKET:
                self.speed = min(8.0, self.speed * 1.5); print(f"speed {self.speed:.2f}x")
            elif key == keys.LEFT_BRACKET:
                self.speed = max(0.05, self.speed / 1.5); print(f"speed {self.speed:.2f}x")
            elif key == keys.F:
                self._dispatch("contact")
            elif key == keys.G:
                self._dispatch("muscle")
            elif key == keys.J:
                self._dispatch("fascicle")
            elif key == keys.B:
                self._dispatch("bundle")
            elif key == keys.T:
                self._dispatch("trail")
            elif key == keys.K:
                self._dispatch("camtrack")
            elif key == keys.Y:
                self._dispatch("hang")
            elif key == keys.H:
                self._dispatch("shadow")
            elif key == keys.P:
                self._request_capture()

        def _toggle_group(self, digit):
            groups = set(self.scene.enabled_geom_groups)
            if digit in groups:
                if len(groups) == 1:
                    print(f"geom groups: {sorted(groups)} (refusing to hide the last group)")
                    return
                groups.remove(digit)
            else:
                groups.add(digit)
            self.scene.set_enabled_geom_groups(groups)
            print(f"geom groups: {sorted(groups)}")

        def _request_capture(self):
            """Defer the grab to the render loop so we capture the clean render+HUD frame (before the
            control panel / scrub bar are drawn), not the window with its chrome."""
            self._capture_pending = True

        def _save_capture(self, w, h):
            """Read the current framebuffer, save a timestamped PNG under ~/Pictures/diffneusim/, and
            reveal it in the OS file browser (Finder on macOS)."""
            from PIL import Image
            data = self.ctx.screen.read(components=3, alignment=1)
            img = np.flipud(np.frombuffer(data, np.uint8).reshape(h, w, 3))
            out_dir = pathlib.Path.home() / "Pictures" / "diffneusim"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out = out_dir / f"{self.orig_path.stem}_{stamp}.png"
            Image.fromarray(img).save(out)
            print(f"capture -> {out}")
            self._reveal_in_file_browser(out)

        @staticmethod
        def _reveal_in_file_browser(path: pathlib.Path):
            """Select the file in the OS file browser: Finder (macOS), Explorer (Windows), else open the
            folder (Linux). check=False so a non-zero exit never disturbs the viewer."""
            if sys.platform == "darwin":
                subprocess.run(["open", "-R", str(path)], check=False)
            elif sys.platform.startswith("win"):
                subprocess.run(["explorer", f"/select,{path}"], check=False)
            else:
                subprocess.run(["xdg-open", str(path.parent)], check=False)

        def _ctrl_panel_active(self):
            return self._ctrl_visible and self.meta["kind"] == "dnmodel"

        def on_mouse_press_event(self, x, y, button):
            self._note_input()
            self._last = (x, y)
            mx, my = x * self._px, y * self._px
            in_panel = self._panel_visible and self._panel.contains(mx, my)
            in_ctrl = self._ctrl_panel_active() and self._ctrl_panel.contains(mx, my)
            if self._edit_action and not in_panel and not in_ctrl:   # click off any panel commits the open editor
                self._commit_edit()
            if in_panel:
                opt = self._panel.segmented_option_at(mx, my)
                if opt is not None:                              # clicked a specific muscle-mode pill
                    self._commit_edit()
                    self.scene.set_muscle_mode(opt); print(f"muscle render: {opt}")
                    self._drag = None
                    return
                vh = self._panel.value_hit(mx, my)               # an editable value row (-/+ stepper or edit box)
                if vh is not None:
                    zone, act = vh
                    if zone == "edit":
                        self._begin_edit(act)
                    else:
                        self._commit_edit(); self._nudge(act, zone == "inc")
                    self._drag = None
                    return
                i = self._panel.hit(mx, my)                      # a clickable row -> run its action
                if i >= 0:
                    self._commit_edit()
                    self._dispatch(self._panel._rows[i].action)
                self._drag = None
                return                                   # click consumed by the panel (never orbits the view)
            if in_ctrl:                                  # right-side joint/muscle panel: sliders + buttons
                sh = self._ctrl_panel.slider_hit(mx, my)
                if sh is not None:
                    zone, act, frac, track = sh
                    if zone == "edit":                           # click the value box -> type an exact number
                        self._begin_edit(act)
                    else:                                        # click / drag the track -> set from fraction
                        self._commit_edit(); self._set_slider(act, frac)
                        self._drag = ("slider", act, track[0], track[1])
                    return
                i = self._ctrl_panel.hit(mx, my)
                if i >= 0:
                    self._commit_edit()
                    self._dispatch(self._ctrl_panel._rows[i].action)
                self._drag = None
                return
            if y > self.wnd.size[1] * 0.94:              # bottom strip = scrub bar
                self._drag = "scrub"; self._scrub_to(x)
            elif self._shift or button == self.wnd.mouse.right:
                self._drag = "pan"
            else:                                        # LMB / MMB = orbit
                self._drag = "orbit"

        def on_mouse_release_event(self, x, y, button):
            self._note_input()
            was_slider = isinstance(self._drag, tuple) and self._drag and self._drag[0] == "slider"
            self._drag = None
            if was_slider:                               # final apply next frame (drag now cleared -> full muscles)
                self._pose_dirty = True

        def on_mouse_position_event(self, x, y, dx, dy):
            if dx or dy:                                  # ignore zero-delta events (macOS activation churn)
                self._note_input()                        # so an untouched window settles to the idle rate
            self._mouse_xy = (x, y)                        # remembered so the wheel routes to the panel it's over
            mx, my = x * self._px, y * self._px
            self._hover_row = self._panel.hit(mx, my) if self._panel_visible else -1
            self._ctrl_hover = self._ctrl_panel.hit(mx, my) if self._ctrl_panel_active() else -1

        def on_mouse_drag_event(self, x, y, dx, dy):
            self._note_input()
            if self._drag == "orbit":
                self.cam.orbit(-dx * 0.01, dy * 0.01)
            elif self._drag == "pan":
                self.cam.pan(dx, dy)
            elif self._drag == "scrub":
                self._scrub_to(x)
            elif isinstance(self._drag, tuple) and self._drag and self._drag[0] == "slider":
                _tag, act, tx0, tx1 = self._drag
                ax = self._ctrl_panel._anchor[0]
                frac = min(1.0, max(0.0, ((x * self._px) - ax - tx0) / max(1.0, tx1 - tx0)))
                self._set_slider(act, frac)

        def on_mouse_scroll_event(self, x_offset, y_offset):
            self._note_input()
            mx, my = self._mouse_xy[0] * self._px, self._mouse_xy[1] * self._px
            if self._panel_visible and self._panel.contains(mx, my):
                p = self._panel                           # the left panel (the model picker): scroll it, don't zoom
                p.scroll = min(p.max_scroll, max(0.0, p.scroll - y_offset * 48.0))
                return
            if self._ctrl_panel_active() and self._ctrl_panel.contains(mx, my):
                cp = self._ctrl_panel                     # scroll the panel the cursor is over (don't zoom)
                cp.scroll = min(cp.max_scroll, max(0.0, cp.scroll - y_offset * 48.0))
                return
            self.cam.zoom(0.9 ** y_offset)

        def _scrub_to(self, x):
            frac = np.clip((x / self.wnd.size[0] - 0.04) / 0.92, 0.0, 1.0)
            self.frame = frac * (self.clip.n_frames - 1)
            self.playing = False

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
    mglw.run_window_config(Viewer, args=["--window", "pyglet"])


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Interactive .dnmodel / .dnrec viewer.")
    ap.add_argument("path", nargs="?", default=None,
                    help="a .dnmodel/.dnrec file OR a registered model NAME (see --list); omit to open the "
                         "default model and pick another in-viewer (Model row in the panel)")
    ap.add_argument("--model", default=None,
                    help="registered model NAME to open (same as the positional arg; --list shows names)")
    ap.add_argument("--list", action="store_true", dest="list_models",
                    help="print the model registry (models/*.dnmodel) and exit")
    ap.add_argument("--pose", default=None,
                    help=".dnmodel only: pose/trajectory file (.txt/.npy/.npz) to view (overrides the *_qk.txt sibling)")
    ap.add_argument("--ref", nargs="?", const="__auto__", default=None,
                    help=".dnmodel only: play the imitation REFERENCE motion on the model. Bare --ref = the "
                         "model's training reference ($DN_REF or the per-model default); --ref PATH = a "
                         "specific reference .npz. Plays through the normal playback controls (space/scrub/[ ]).")
    ap.add_argument("--shot", default=None, help="headless: render one frame to this PNG and exit (no window)")
    ap.add_argument("--selftest", default=None,
                    help="open the window, render a few frames, save the window framebuffer to this PNG, then close")
    ap.add_argument("--frame", type=int, default=0, help="frame index for --shot / initial frame")
    ap.add_argument("--pick", action="store_true", help="window: open with the model picker showing")
    ap.add_argument("--sim", action="store_true",
                    help=".dnmodel only: launch straight into live simulation (real engine; needs CUDA)")
    ap.add_argument("--hang", nargs="?", type=float, const=0.30, default=None, metavar="M",
                    help=".dnmodel only (window): open with the model HUNG in the air -- its floating base "
                         "pinned so the lowest point sits M metres above the floor (bare --hang = 0.30). "
                         "Pairs with --sim to watch the muscles act without the model falling.")
    ap.add_argument("--bake", type=int, default=None, metavar="N",
                    help=".dnmodel only: on launch, pre-compute N frames of physics through the real engine "
                         "and replay them instantly (avoids slow live stepping; frames/steps are editable in-UI)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    # --shot framing pass-throughs (the same RenderOptions fields tools/viz/snapshot.py exposes)
    ap.add_argument("--muscles", choices=["auto", "off", "mtu", "capsule"], default="auto",
                    help="--shot: muscle display; `off` is what a collider/bone shot wants")
    ap.add_argument("--geom-groups", default=None,
                    help="--shot: comma list of geom groups (7 = the self-collision capsules)")
    ap.add_argument("--camera", default=None, help="--shot: yaw,pitch,dist[,zlift] (default = scene preset)")
    ap.add_argument("--dist-scale", type=float, default=1.0, help="--shot: extra zoom on the resolved distance")
    ap.add_argument("--no-hud", action="store_true", help="--shot: drop the caption/gizmo overlay")
    args, _unknown = ap.parse_known_args()

    models = discover_models()
    if args.list_models:
        print("registered models (models/*.dnmodel):")
        for name, _p in models:
            print(f"  {name}")
        return
    init_path = resolve_model(args.model or args.path, models)   # name | path | None -> default

    # --ref: play the imitation reference motion. A reference is a (T, nq) trajectory, so it feeds the same
    # pose_override path as --pose; bare --ref auto-resolves the model's training reference.
    pose = args.pose
    if args.ref is not None:
        assert args.pose is None, "pass only one of --pose / --ref"
        pose = _default_ref_for_model(init_path) if args.ref == "__auto__" else args.ref
        print(f"reference motion: {pose}")

    if args.shot:
        # Compile the clip through the exact same path the window uses, then render offscreen.
        clip_path, _orig, _clip, meta = ClipSource().resolve(init_path, pose_override=pose)
        out = render_shot(clip_path, args.shot, frame=args.frame, width=args.width, height=args.height,
                          muscles=args.muscles,
                          geom_groups=[int(x) for x in args.geom_groups.split(",") if x.strip()]
                          if args.geom_groups else None,
                          camera=[float(x) for x in args.camera.split(",")] if args.camera else "auto",
                          dist_scale=args.dist_scale, hud=not args.no_hud)
        print(f"wrote {out}  ({meta['kind']} scene={meta['scene']} bodies={meta['n_bodies']} {meta['source']})")
        return
    _run_window(init_path, pose, args.width, args.height, args.frame,
                selftest_out=args.selftest, start_sim=args.sim, start_bake_frames=args.bake,
                start_hang=args.hang, start_picker=args.pick)


if __name__ == "__main__":
    main()
