"""Model-agnostic DeepMimic imitation (Peng et al. 2018) for the muscle vec-envs.

Composition, not inheritance. An env owns:
  * a `Morphology` -- model facts as DATA, mostly derived from the dnmodel (quaternion DoF spans,
    per-body mass/COM, the tracked-pose index set). The two facts that CANNOT be safely auto-derived
    stay explicit: the end-effector bodies (a full humanoid tracks hands, which never contact the
    ground, so contact-based derivation is wrong) and the root fwd/height/lat q-layout.
  * an optional `ImitationTask` -- the DeepMimic logic. It is STATELESS w.r.t. per-step state: the
    ENV owns every mutable value (phase, prev_phase, h_prev, eval_mode) and the shared RNG and threads
    them through the task's pure methods. This keeps the RNG stream and the autograd graph byte-for-byte
    identical to the pre-refactor inline/mixin code (verified max|delta|=0, gradients included), and
    lets a new model (e.g. full-body) drop in by supplying only its Morphology.

Gated by DN_IMITATION at the env level; when off the env uses its own reward (bit-parity).

The math here mirrors the pre-refactor mixin op-for-op (float addition order, left-fold reductions,
and the dnmodel-body iteration order of the quaternion blocks are load-bearing under fp32).
"""
import dataclasses
import json
import math
import os
import pathlib
import re
from typing import List, Optional, Tuple

import numpy as np
import torch

from diffneusim.rl.imitation_reward_v2 import GROUPS, GroupedAdaptiveReward, _fd_authority
from diffneusim.rl.imitation_reward_v3 import GROUPS as GROUPS3, JacobianAbsoluteReward, build_component_weights
from diffneusim.rl import mvae_recon as _R

# "hinge" is the primitive spelling inside a compound `joints` array; "revolute" is the body-level one.
_JOINT_WIDTH = {"free": (7, 6), "freejoint": (7, 6), "ball": (4, 3), "revolute": (1, 1),
                "hinge": (1, 1), "slide": (1, 1), "fixed": (0, 0)}
from diffneusim._paths import ROOT as _ROOT  # (3a) the repo root


def _resolve_ref_paths(ref_path):
    """One reference, several comma-separated ones, or a .txt listing one per line -> a list of paths.

    A LIST FILE rather than a very long env var: the multi-clip corpus is ~170 entries, and a run's identity
    is its env vars (docs), so a 12 kB DN_REF would make run_config.json unreadable. The file is named in
    the env var, so the run still records exactly which set it used.
    """
    raw = str(ref_path)
    if raw.endswith(".txt"):
        lines = [ln.strip() for ln in pathlib.Path(raw).read_text().splitlines()]
        out = [ln for ln in lines if ln and not ln.startswith("#")]
        assert out, f"{raw}: no clip paths in the list file"
    else:
        out = [x.strip() for x in raw.split(",") if x.strip()]
    for o in out:
        assert pathlib.Path(o).exists(), f"reference not found: {o}"
    return out


def _owned_dof_layout(jm):
    """[(body_idx, qadr, vadr, wq, wv)] for owned (non-fixed, non-coupled) bodies + running (nq, nv).
    Mirrors the engine's DOF counter (fixed & coupled bodies do not advance it).

    A COMPOUND body carries an ordered `joints` array instead of a scalar `joint`, and each primitive
    in it advances the counter. Without this branch myoleg26_3d_compound reports nq=13 against a real
    19 -- silently, since every downstream slice stays in range. It is the reason `adapt_reference`
    appeared to run on the compound model while writing into the wrong columns."""
    q = v = 0
    out = []
    for i, b in enumerate(jm["bodies"]):
        if "coupled" in b:
            continue
        if b.get("joints"):
            assert "joint" not in b, f"body {b.get('name')} declares both `joint` and `joints`"
            wq = wv = 0
            for prim in b["joints"]:
                pq, pv = _JOINT_WIDTH[prim["type"]]
                wq += pq
                wv += pv
        elif b.get("joint", "fixed") != "fixed":
            wq, wv = _JOINT_WIDTH[b["joint"]]
        else:
            continue
        out.append((i, q, v, wq, wv))
        q += wq
        v += wv
    return out, q, v


def _find_ref_source_jm(ref_nq):
    """The committed full-body model whose OWNED nq == ref_nq -- the model a mismatched reference was
    retargeted for. Every full-body variant shares one 156-body skeleton (reductions only weld/couple
    joints, never delete bodies), so a richer parent ref can be column-selected onto any reduction."""
    # myoleg26* too, not just fullbody*: `data/reference/cmu/*_myoleg26_ref.npz` is retargeted to the
    # Ball-hip myoleg26_3d, and a myoleg26 VARIANT (compound hip) has no fullbody parent to source from.
    cand = sorted((_ROOT / "models").glob("fullbody*.dnmodel")) + sorted((_ROOT / "models").glob("myoleg26*.dnmodel"))
    hit = []
    for p in cand:
        jm = json.loads(re.sub(r"^\s*//.*$", "", p.read_text(), flags=re.M))
        if _owned_dof_layout(jm)[1] == ref_nq:
            hit.append((p, jm))
    assert hit, f"no models/{{fullbody,myoleg26}}*.dnmodel with owned nq={ref_nq} to source the reference from"
    # Ambiguity must not be resolved by glob order -- two skeletons can share an nq and differ in LAYOUT.
    names = {tuple((b["name"], b.get("joint", "fixed")) for b in jm["bodies"]) for _, jm in hit}
    assert len(names) == 1, f"nq={ref_nq} matches incompatible sources: {[p.name for p, _ in hit]}"
    return hit[0][1]


def _time_derivative(x, dt, loop):
    """d/dt along axis 0 of a per-frame reference array, by central difference.

    A LOOP reference is periodic, so the difference wraps (frame T-1 is followed by frame 0). A WHOLE clip
    (`loop=False` in its npz) and an OPEN clip (a single step of the step library, ImitationTask cyclic=False) are
    not: the last frame jumps back to a different pose, so a wrap there puts a spurious velocity spike on both end
    frames (the CMU steps on 14t: Ball-hip |omega| 53 rad/s at the ends against 2.4 inside). Those two use
    one-sided differences instead (numpy's first-order edge rule); every interior frame gets the same central
    difference either way."""
    if loop:
        return (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / (2.0 * dt)
    assert x.shape[0] >= 2, f"a whole or open clip needs >= 2 frames to difference, got {x.shape[0]}"
    return np.gradient(x, dt, axis=0, edge_order=1)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _tq_conj(q):
    """Conjugate of quaternions (4, ...) (torch, wxyz)."""
    return torch.cat([q[:1], -q[1:]], 0)


def _tq_log(q):
    """Rotation vector of unit quaternions (4, ...) -> (3, ...), shortest arc; finite value and gradient at identity."""
    q = torch.where(q[:1] < 0.0, -q, q)
    nv = (q[1:] ** 2).sum(0, keepdim=True).clamp_min(1e-24).sqrt()
    return q[1:] * (2.0 * torch.atan2(nv, q[:1]) / nv)


def _tq_angle(a, b):
    """Geodesic angle between unit quaternions (4, n) -> (n,), from the relative quaternion (exact near 0)."""
    w = (a * b).sum(0)
    c = torch.stack([a[0] * b[1] - a[1] * b[0] - a[2] * b[3] + a[3] * b[2],
                     a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1],
                     a[0] * b[3] - a[1] * b[2] + a[2] * b[1] - a[3] * b[0]], 0)   # vec part of conj(a) (x) b
    return 2.0 * torch.atan2((c ** 2).sum(0).clamp_min(1e-24).sqrt(), w.abs())


def _axis_angle_quat(axis, ang):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / n
    return np.concatenate([[np.cos(ang / 2.0)], np.sin(ang / 2.0) * axis])


def _coincident_revolute_stack(jm, head):
    """[head, followers...] -- the coincident (pos~0) revolute chain a Ball joint replaced (the euler
    stack). FK-verified that composing these axes' angles reproduces the Ball orientation exactly."""
    B = jm["bodies"]
    ch = {}
    for i, b in enumerate(B):
        ch.setdefault(b.get("parent", -1), []).append(i)
    chain = [head]
    while True:
        kids = [c for c in ch.get(chain[-1], []) if B[c].get("joint") == "revolute" and "coupled" not in B[c]
                and max(abs(float(x)) for x in B[c].get("pos", [0, 0, 0])) < 1e-9]
        if len(kids) == 1:
            chain.append(kids[0])
        else:
            break
    return chain


def _ball_to_stack(quat, axes, ref_dt, loop=True):
    """Ball quaternion trajectory -> the angles of an ordered scalar-hinge stack about `axes`, plus rates.

    The INVERSE of the euler->Ball compose below. Needed because myoleg26_3d_compound carries its hip as
    an ordered `joints` stack while every committed reference is retargeted to the Ball-hip model, and
    without this the compound cell has to run reference-free -- which is not a fair comparison against a
    cell that has one.

    Exactness: an n=3 stack spans SO(3), so this is a decomposition and the round-trip is machine-exact.
    That is ASSERTED here, not assumed: this repo has already produced 'flexion -178 deg' from a hip
    chart with the wrong order, and an assert is cheaper than finding that again in a gait.
    """
    from scipy.spatial.transform import Rotation
    assert len(axes) == 3, f"only a 3-hinge stack spans SO(3); got {len(axes)}"
    seq, sign = "", []
    for a in axes:
        a = [float(x) for x in a]
        nz = [k for k in range(3) if abs(a[k]) > 1e-9]
        assert len(nz) == 1 and abs(abs(a[nz[0]]) - 1.0) < 1e-9, f"stack axis {a} is not a signed unit axis"
        seq += "XYZ"[nz[0]]
        sign.append(1.0 if a[nz[0]] > 0 else -1.0)
    # Consecutive axes must differ or the stack is rank-deficient and cannot represent a general
    # rotation. scipy raises a ValueError here; assert first so the message names the MODEL fault.
    assert seq[0] != seq[1] and seq[1] != seq[2], \
        f"stack axes {seq} repeat consecutively -- this hinge stack does not span SO(3)"
    # scipy spells INTRINSIC in UPPERCASE (lowercase is extrinsic), and intrinsic Z-X-Y is the matrix
    # product Rz . Rx . Ry -- the compose order used below. Lowercase here fails the round-trip by only
    # ~1e-2, because at frame 0 the hip angles are small and the two orders agree to first order; the
    # gate below is what separates "wrong convention" from "small angles" at all.
    ang = Rotation.from_quat(np.column_stack([quat[:, 1], quat[:, 2], quat[:, 3], quat[:, 0]])).as_euler(seq)
    ang = ang * np.array(sign)[None, :]
    # ROUND-TRIP GATE: recompose with the same primitive the forward path uses and demand the original back.
    for t in range(0, len(quat), max(1, len(quat) // 16)):
        q = _axis_angle_quat(axes[0], ang[t, 0])
        q = _qmul(q, _axis_angle_quat(axes[1], ang[t, 1]))
        q = _qmul(q, _axis_angle_quat(axes[2], ang[t, 2]))
        d = min(np.abs(q - quat[t]).max(), np.abs(q + quat[t]).max())    # q and -q are the same rotation
        # 1e-6, not 1e-9: the references are stored f32 (|q|-1 measures 1.2e-7), so the round-trip
        # floors at ~2e-8 and a tighter bar only fails on the data's own precision. The WRONG axis
        # order measured 1.0e-2 on this same clip, so this leaves four orders of margin.
        assert d < 1e-6, f"ball->stack round-trip off by {d:.3e} at frame {t}; axis order {seq} is wrong"
    rate = _time_derivative(ang, ref_dt, loop)          # wraps only on a periodic (loop) reference
    return ang, rate


def adapt_reference(ref_q, ref_qd, model_jm, ref_dt=None, loop=True):
    """Adapt a reference (retargeted for a richer parent model, e.g. coupled nq=100) onto `model_jm` (a
    reduction of the SAME skeleton) BY BODY, so ONE committed clip serves every reduction with no per-model
    ref file. Two per-body cases: (1) same joint width -> COLUMN-COPY (armless/fused reductions); (2) dst
    body is a native Ball where src was a 3-revolute euler stack (ballified hip) -> COMPOSE the 3 src euler
    columns into the Ball quaternion (FK-exact) + body-frame angular velocity via central FD of that
    quaternion trajectory (a loop ref is periodic -> wrap; a whole or open clip, `loop=False`, takes one-sided
    differences at its two ends, see _time_derivative). dst-owned bodies must ⊆ src-owned bodies."""
    src_jm = _find_ref_source_jm(ref_q.shape[1])
    assert len(src_jm["bodies"]) == len(model_jm["bodies"]), \
        "reference-source and model do not share the body list (not the same skeleton)"
    src, snq, snv = _owned_dof_layout(src_jm)
    dst, dnq, dnv = _owned_dof_layout(model_jm)
    assert ref_q.shape[1] == snq and ref_qd.shape[1] == snv, (ref_q.shape, snq, ref_qd.shape, snv)
    srcmap = {i: (qa, va, wq, wv) for (i, qa, va, wq, wv) in src}
    T = ref_q.shape[0]
    out_q = np.zeros((T, dnq), dtype=np.float64)
    out_qd = np.zeros((T, dnv), dtype=np.float64)
    for (i, qa, va, wq, wv) in dst:
        assert i in srcmap, f"model body {i} is a DOF but is welded/absent in the reference-source model"
        sqa, sva, swq, swv = srcmap[i]
        if model_jm["bodies"][i].get("joints") and src_jm["bodies"][i].get("joint") == "ball":
            # the reverse of the ballified-hip case: src is a native Ball, dst an ordered scalar stack
            # (myoleg26_3d_compound's hip). Decompose the quaternion onto the dst's declared axes.
            prim = model_jm["bodies"][i]["joints"]
            assert (wq, wv) == (len(prim), len(prim)), (i, wq, wv, len(prim))
            assert ref_dt is not None, "compound-hip reference needs ref_dt for the angle-rate FD"
            ang, rate = _ball_to_stack(ref_q[:, sqa:sqa + 4], [p["axis"] for p in prim], ref_dt, loop)
            out_q[:, qa:qa + wq] = ang
            out_qd[:, va:va + wv] = rate
        elif model_jm["bodies"][i].get("joint") == "ball" and src_jm["bodies"][i].get("joint") == "revolute":
            # ballified hip: compose the src 3-revolute euler columns -> Ball quaternion (+ body omega)
            stack = _coincident_revolute_stack(src_jm, i)
            assert len(stack) == 3 and wq == 4 and wv == 3, (i, len(stack), wq, wv)
            axes = [src_jm["bodies"][b]["axis"] for b in stack]
            eq = [srcmap[b][0] for b in stack]
            quat = np.empty((T, 4))
            for t in range(T):
                q = _axis_angle_quat(axes[0], ref_q[t, eq[0]])
                q = _qmul(q, _axis_angle_quat(axes[1], ref_q[t, eq[1]]))
                q = _qmul(q, _axis_angle_quat(axes[2], ref_q[t, eq[2]]))
                quat[t] = q
            out_q[:, qa:qa + 4] = quat
            assert ref_dt is not None, "ball-hip reference needs ref_dt for the angular-velocity FD"
            qdot = _time_derivative(quat, ref_dt, loop)
            for t in range(T):
                cq = quat[t] * np.array([1.0, -1.0, -1.0, -1.0])          # conjugate (unit quat)
                out_qd[t, va:va + 3] = (2.0 * _qmul(cq, qdot[t]))[1:4]    # body-frame right-triv omega
        elif (rr := _reread_girdle_source(model_jm, src_jm, i)) is not None:
            # a shoulder-girdle master re-read as the topmost girdle joint (decisions/0027): theta = c_top * the
            # source's shoulder elevation, which is the coordinate the source's rhythm follows. The reference
            # carries shoulder_elv (the retarget swings the arm) and leaves the girdle joints at 0, so copying the
            # master's own column would drop the elevation. Same rule as build_fullbody._reduce_keyframe.
            assert (wq, wv) == (1, 1), (i, wq, wv)
            (eqa, eva), coef = rr
            out_q[:, qa] = ref_q[:, eqa] / coef
            out_qd[:, va] = ref_qd[:, eva] / coef
        else:
            assert (wq, wv) == (swq, swv), (i, (wq, wv), (swq, swv))
            out_q[:, qa:qa + wq] = ref_q[:, sqa:sqa + swq]
            out_qd[:, va:va + wv] = ref_qd[:, sva:sva + swv]
    return out_q, out_qd


def _reread_girdle_source(model_jm, src_jm, i):
    """((src qadr, src vadr) of shoulder_elv, its coupling coefficient) if model body i is a girdle master that
    drives a coupled `shoulder_elv*` which the reference-source model owns as its own coordinate, else None."""
    B = model_jm["bodies"]
    if "coupled" in B[i] or B[i].get("joint") != "revolute":
        return None
    deps = [j for j, b in enumerate(B) if "coupled" in b and int(b["coupled"]["master_qadr"]) == int(B[i]["qadr"])
            and b.get("joint_name", "").startswith("shoulder_elv")]
    if not deps:
        return None
    assert len(deps) == 1, (i, deps)
    j = deps[0]
    sb = src_jm["bodies"][j]
    assert "coupled" not in sb and sb.get("joint") == "revolute", (j, sb.get("joint_name"))
    c = [float(v) for v in B[j]["coupled"]["coef"]]
    assert c[0] == 0.0 and all(v == 0.0 for v in c[2:]) and c[1] != 0.0, (j, c)
    return (int(sb["qadr"]), int(sb["vadr"])), c[1]


@dataclasses.dataclass
class Morphology:
    """Per-model kinematic facts consumed by ImitationTask. Built once from the dnmodel + a few explicit
    (non-derivable) declarations. No per-model CODE lives here -- only data."""
    nq: int
    nv: int
    nbody: int
    root_fwd: int                        # q index of forward (world-x) translation (excluded from pose)
    root_height: int                     # q index of vertical (world-up) translation (height ET + anti-sink)
    root_lat: Optional[int]              # q index of lateral translation, or None (planar model)
    root_body: int                       # body index used as root for root-relative end-effectors
    feet: List[int]                      # end-effector body indices (feet [+ hands for a full humanoid])
    quat_blocks: List[Tuple[int, int]]   # (start, len=4) quat spans in dnmodel body order (empty => planar)
    body_mass: torch.Tensor              # (nbody,) fp32
    body_com: torch.Tensor               # (nbody,3) fp32, body-frame COM offset
    mass_tot: float
    pose_scalar_idx: torch.Tensor        # (k,) long: scalar q-dims tracked in the pose term
    root_quat: Optional[Tuple[int, int]] = None   # (start,4) span of the FREE-joint (root/pelvis) quat, or None
    q_joint: Optional[List[str]] = None  # (nq,) owning joint NAME per q index -- lets a reward config name a
                                         # DOF ("knee_angle_r") instead of an index that rots on a model change

    @staticmethod
    def build(jm, *, nq, nv, root_fwd, root_height, root_lat, root_body, feet, device):
        # Quaternion spans, iterated in dnmodel body order -- identical to the pre-refactor _quat_blocks so
        # the pose-error quat sum keeps its float op-order. Free -> root quat at qadr+3; Ball -> qadr.
        quat_blocks = []
        root_quat = None
        for b in jm["bodies"]:
            qa = int(b["qadr"]); j = b.get("joint")
            if j == "free":
                quat_blocks.append((qa + 3, 4))
                root_quat = (qa + 3, 4)          # the pelvis/root orientation span (for the separable root term)
            elif j == "ball":
                quat_blocks.append((qa, 4))
        body_mass = torch.tensor([float(b.get("mass", 0.0)) for b in jm["bodies"]],
                                 dtype=torch.float32, device=device)
        body_com = torch.tensor([list(b.get("com", [0.0, 0.0, 0.0])) for b in jm["bodies"]],
                                dtype=torch.float32, device=device)      # (nbody,3)
        mass_tot = float(body_mass.sum()) + 1e-9
        quat_dims = {i for (s, L) in quat_blocks for i in range(s, s + L)}
        excl = quat_dims | {root_fwd} | ({root_lat} if root_lat is not None else set())
        pose_scalar_idx = torch.tensor([i for i in range(nq) if i not in excl],
                                       dtype=torch.long, device=device)
        # Owning joint name per q index. COUPLED bodies are skipped: their qadr ALIASES the driving joint's
        # (an aliased spine dof shares the Ball hip's quat span in the armless_ball model), so including them
        # would mislabel real dofs. Widths mirror the engine's q layout, not the velocity layout.
        q_width = {"free": 7, "ball": 4, "revolute": 1, "slide": 1, "fixed": 0}
        q_joint: List[Optional[str]] = [None] * nq
        for b in jm["bodies"]:
            # A COMPOUND body carries `joints: [...]` (an ordered scalar stack) and NO `joint` key, so
            # `b.get("joint", "fixed")` read it as fixed, gave it width 0, and left its q slots
            # unlabelled -- `unlabelled q dims: [7, 8, 9, 13, 14, 15]` on myoleg26_3d_compound, which is
            # exactly the two 3-hinge hips. bug-grad-audits.md:33 lists the python plumbing for the
            # compound conversion as done; this path was not in that list.
            stack = b.get("joints")
            if stack:
                qa = b["qadr"]
                name = b.get("joint_name") or b["name"]
                for k, prim in enumerate(stack):
                    w = q_width[prim["type"] if prim["type"] != "hinge" else "revolute"]
                    assert w == 1, f"{name}: compound primitive {prim['type']!r} is not scalar"
                    assert q_joint[qa + k] is None, (
                        f"q[{qa + k}] claimed by both {q_joint[qa + k]!r} and {name!r} -- aliased qadr")
                    q_joint[qa + k] = name
                continue
            jt = b.get("joint", "fixed")
            if jt == "fixed" or "coupled" in b:
                continue
            w = q_width[jt]
            name = b.get("joint_name") or b["name"]
            qa = int(b["qadr"])
            for k in range(w):
                assert q_joint[qa + k] is None, (
                    f"q[{qa + k}] claimed by both {q_joint[qa + k]!r} and {name!r} -- aliased qadr")
                q_joint[qa + k] = name
        assert all(x is not None for x in q_joint), (
            "unlabelled q dims: " + str([i for i, x in enumerate(q_joint) if x is None]))
        return Morphology(nq, nv, len(jm["bodies"]), root_fwd, root_height, root_lat, root_body,
                          list(feet), quat_blocks, body_mass, body_com, mass_tot, pose_scalar_idx,
                          root_quat=root_quat, q_joint=q_joint)


def clip_frame_idx(phase, start, T, cyclic):
    """(i0, i1, wf) GLOBAL frame indices bracketing `phase` in each env's clip (starting at global frame `start`, T frames long),
    plus the blend toward i1. A CYCLIC clip (a closed loop: frame T would be frame 0) maps phase [0, 1) onto its T intervals,
    the last one blending frame T-1 into frame 0. An OPEN clip (a single step) maps phase [0, 1] onto its T-1 intervals from the
    first frame to the last and holds the last one at phase 1: the cyclic map would blend a step's last frame 90-96% back into its
    first at the phase the step library clamps to (0.999), i.e. ask the swing leg to return to where the step began."""
    if cyclic:
        f = (phase % 1.0) * T.to(phase.dtype)
        k = torch.floor(f).long()
        return start + (k % T), start + ((k + 1) % T), f - torch.floor(f)
    assert bool((T >= 2).all()), "an open clip needs two frames to interpolate"
    f = phase.clamp(0.0, 1.0) * (T - 1).to(phase.dtype)
    k = torch.minimum(torch.floor(f).long(), T - 2)
    return start + k, start + k + 1, f - k.to(phase.dtype)


class ImitationTask:
    """Stateless DeepMimic tracking. Holds immutable config (reference clip, weights, FK monitor,
    morphology) only; the env passes mutable state (q, qd, phase, ...) in and gets updated values back.
    Every method mirrors the pre-refactor mixin op-for-op so the refactor is bit-parity (fwd + grad)."""

    def __init__(self, morph: Morphology, ref_path: str, monitor, device, model_jm=None, cyclic=True):
        # cyclic=True: every clip is a closed loop (the _loop_ references), phase [0, 1) spans T frame intervals and the last
        # interval blends frame T-1 into frame 0. cyclic=False: open clips (the step library's single steps), phase [0, 1]
        # spans the T-1 intervals between the first and the last frame, which is held at phase 1 (clip_frame_idx).
        self.cyclic = bool(cyclic)
        self.m = morph
        self.monitor = monitor
        self.device = device
        self.m_jm = model_jm        # kept for the variance floor: joint ranges are a MODEL fact, not a clip one
        # SEPARABLE foot-ORIENTATION term (opt-in anti-tiptoe): track each foot body's FK world quat vs the ref
        # clip's foot quat (geodesic), reusing the WTORSO machinery. The EE term is position-only + single-site
        # per foot so a TIPTOE satisfies it; foot orientation is the only DIRECT anti-plantarflexion signal, and
        # its gradient is clean (foot quat is smooth in ankle/shank -> bypasses the discontinuous contact force).
        # The reference (heel-strike/foot-flat) IMPORTS the correct contact orientation with no hand-tuned target.
        # FOOT_BODIES = comma list of body idx (fullbody calcn "137,151"). Read here so the ref foot quats cache
        # in the same batched ref-FK below. Default empty => OFF => byte-identical.
        self.IM_FOOT_BODIES = []
        self.IM_WFOOT = 0.0
        # SEPARABLE horizontal-COM term (opt-in anti-lean): track (COM_xy - root_xy) vs the ref. The COM Jacobian
        # d(COM)/dq_j = (M_subtree/M)*(axis x (COM_sub - p_j)) auto-weights each joint by its mass-MOMENT (its
        # mechanical leverage on whole-body balance) -- the balance signal the equal-weighted pose term dilutes.
        # root-RELATIVE xy: penalizes the lean (mass ahead of base) but NOT global forward drift (locomotion).
        # Read here so the ref COM_rel_xy caches in the ref-FK below. Default 0 => OFF => byte-identical.
        self.IM_WCOM_XY = 0.0
        # v2 (#44) is read HERE, with the other flags that decide what the one-shot reference FK caches:
        # its pos group always reads the horizontal COM, and its ang group reads the torso/foot quats
        # whenever those bodies are declared -- independently of the v1 weights that used to gate them.
        self.IM_V2 = False
        # v3 (docs/training/concepts/imitation-reward.md): jacobian-mapped joint error, ABSOLUTE exponents, split
        # value/gradient. Separate switch from v2 on purpose -- v2 holds the best full-body result on record
        # (fb_v9_imv2 ep3600: 5/5 x 1000 steps, 14.288 m) and stays reproducible as the baseline.
        self.IM_V3 = False
        # MULTI-CLIP. `ref_path` may name several clips (comma-separated, or a .txt with one path per line).
        # They are CONCATENATED along the time axis rather than padded to a common length: clip lengths are
        # ragged (107-187 frames across the CMU walk set) and padding would either waste memory or need a
        # mask on every gather. With a concatenation plus per-clip (start, T), the frame index becomes
        # `clip_start[c] + (floor(phase*T[c]) % T[c])`, which is a GLOBAL index -- so every existing
        # `A[..., i0]` gather over the per-frame precomputes keeps working untouched, for one clip or a
        # hundred. A single path therefore takes exactly the old path with n_clips == 1.
        paths = _resolve_ref_paths(ref_path)
        self.clip_mix = None            # set by the env when TASKWALK_RSI_MIX_STEPS is configured
        self.clip_paths = [str(p) for p in paths]
        self.n_clips = len(paths)
        qs, qds, starts, Ts, dts = [], [], [], [], []
        grfs = []
        ankles = []
        loops = []
        off = 0
        for p in paths:
            _ref = np.load(p)
            # LOOP OR WHOLE CLIP, per clip, from the file itself. Every reference before the LaFAN1 line is a
            # closed loop (tools/reference/make_loopable_ref.py) and carries no `loop` key, so a missing key
            # means a loop and every existing file keeps its behaviour. A whole clip (`loop=False`, e.g. a
            # 240 s LaFAN1 take) jumps from its last frame back to a different first pose, so it must never
            # wrap: frame lookup clamps at the last frame, RSI keeps a margin before the end, and the env ends
            # the episode there as a TRUNCATION (see advance_phase / clip_end, ControlVAE / MuscleVAE convention).
            lp = bool(_ref["loop"]) if "loop" in _ref.files else True
            # loop_start / loop_stop name a loop's window inside its SOURCE frames (make_loopable_ref.py). On a
            # file that also says loop=False the two facts contradict each other; refuse rather than pick one.
            assert lp or not ({"loop_start", "loop_stop"} & set(_ref.files)), (
                f"{p}: loop=False but the file carries a loop_start/loop_stop window")
            # A RE-FRAMED MODEL TAKES ONLY A RE-FRAMED CLIP. tools/reframe_zup.py moved the myoLeg26 family to a
            # z-up root (2026-09-23) and stamped `_frame` on the model and `frame` on every converted clip. The
            # clip's shape does not change, so without this an old y-up file would load and train silently:
            # its height slot read as lateral, its pelvis orientation 90 deg off.
            if model_jm is not None and "_frame" in model_jm:
                _want = model_jm["_frame"]["convention"]
                _got = str(_ref["frame"]) if "frame" in _ref.files else None
                assert _got == _want, (
                    f"{p}: reference frame {_got!r} but the model is {_want!r}. Convert it with "
                    f"`tools/reframe_zup.py convert-refs {p}`")
            d = float(_ref["dt"]) if "dt" in _ref.files else 1.0 / 120.0
            rq, rqd = np.asarray(_ref["q"]), np.asarray(_ref["qd"])
            if rq.shape[1] != morph.nq or rqd.shape[1] != morph.nv:
                # A richer parent clip (e.g. the coupled nq=100 walk) adapted onto THIS reduction BY BODY --
                # one committed ref serves every reduction, no per-model file (column-copy, or euler->Ball
                # compose for a ballified hip). ref_dt feeds the Ball angular-velocity FD.
                assert model_jm is not None, (
                    f"{p}: reference nq={rq.shape[1]}/nv={rqd.shape[1]} != model nq={morph.nq}/nv={morph.nv} "
                    f"and no model_jm passed to adapt from")
                rq, rqd = adapt_reference(rq, rqd, model_jm, d, loop=lp and self.cyclic)   # a whole clip and an open step clip never wrap
            assert rq.shape[1] == morph.nq and rqd.shape[1] == morph.nv, (
                f"{p}: reference {rq.shape}/{rqd.shape} != model nq={morph.nq}/nv={morph.nv}")
            qs.append(rq); qds.append(rqd); starts.append(off); Ts.append(rq.shape[0]); dts.append(d)
            loops.append(lp)
            off += rq.shape[0]
        assert len(set(dts)) == 1, (
            "clips must share a frame rate -- phase advances at dt/clip_secs and a per-clip dt would make "
            f"the same phase mean different things: {dict(zip(self.clip_paths, dts))}")
        ref_dt = dts[0]
        self.ref_q = torch.tensor(np.concatenate(qs, 0), dtype=torch.float32, device=device)    # (sum_T, nq)
        # GROUND-REACTION TRACKING (DN_IM_WGRF, default 0 = off and bit-identical): the per-foot VERTICAL ground
        # reaction against the clip's measured force plates, in body weights. 2026-10-08: the kinematic imitation of a
        # kinematic reference reproduced the human knee angles on this body with a flat 0.74-0.85 BW vertical force
        # (the human's per-foot curve: 1.06 / 0.71 / 1.03), so the force gets its own term when the reference carries one.
        # Scale: A = 1 / (2 sigma^2) with sigma = 0.071 BW, the median between-subject SD of the per-foot vertical GRF over
        # stance at 1.3 m/s (Fukuchi 2018, data/reference/human/fukuchi2018_grf_moments_1p3.npz, grf_vert_bw_r_sd): a
        # one-SD error on both feet gives exp(-1). The weight is a design choice, stated in the cell, not a sourced value.
        self.IM_WGRF = 0.0
        self.IM_AGRF = 1.0 / (2.0 * 0.071 ** 2)
        # ANKLE-MOMENT TRACKING (DN_IM_WANK, default 0 = off and bit-identical): the per-foot ankle moment the ground
        # reaction demands (the in-graph GRF moment about the talus origin, N.m/kg, + = plantarflexion) against the subject's
        # own inverse dynamics. 2026-10-09: every imitation of the RRA walk held the centre of pressure ~2 cm ahead of the ankle
        # from 10 to 30% of the stride (the subject rolls it 1 -> 70 mm) and so carried no mid-stance plantarflexor moment
        # (subject 11: 0.21 / 0.41 / 0.71 N.m/kg at 10-30%); static optimisation charged the tibialis for it. Scale: A = 1 /
        # (2 sigma^2), sigma = 0.215 N.m/kg, the median between-subject SD of the ankle moment over stance at 1.3 m/s (Fukuchi
        # 2018, data/reference/human/fukuchi2018_moments_1p3_hka.npz, ankle_moment_rl_sd, 0-60%). The weight is a design choice.
        self.IM_WANK = 0.0
        self.IM_AANK = 1.0 / (2.0 * 0.215 ** 2)
        self.ref_qd = torch.tensor(np.concatenate(qds, 0), dtype=torch.float32, device=device)  # (sum_T, nv)
        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_T = torch.tensor(Ts, dtype=torch.long, device=device)
        self.clip_secs = self.clip_T.float() * ref_dt
        self.ref_dt = ref_dt
        # Per-clip loop flag, and ONE host-side bool that gates every non-loop code path. A corpus of loop
        # references never enters those paths, so its lookups, RNG stream and rewards stay byte-identical to the
        # loop-only code. A MIXED list (loops + whole clips) is supported: each env reads its own clip's flag.
        self.clip_loop = torch.tensor(loops, dtype=torch.bool, device=device)
        self.any_nonloop = not all(loops)
        # Set by the env (set_control_dt) before the first reset; the non-loop RSI range and the clip-end
        # truncation are in CONTROL steps, which the task cannot know on its own.
        self.dt_ctrl = None
        self._rsi_phase_max = None
        # RSI MARGIN for a whole clip, in control steps: a start is drawn so that at least this many steps
        # remain before the clip-end truncation. Default 32 = the full-body SAPO BPTT window (cfg.steps_num in
        # tools/rl_algorithm_suite.py; the env cannot see the trainer's DN_STEPS_NUM). It is an efficiency
        # knob, not a correctness one: an episode that does reach the end inside a window is bootstrapped there
        # like a time limit, it only wastes the rest of that window's credit.
        self.RSI_END_MARGIN = 32
        # DN_RSI_WINDOW="T0,T1,P" (2026-11-20, KICK360-...-PUSHRSI; default UNSET = the original RSI, no extra RNG draw, bit-identical):
        # a fraction P of the RSI starts is drawn uniformly from clip time [T0, T1] s instead of uniform over the clip (one clip only; the
        # window start is capped by the whole-clip RSI end margin). For the 360 kick: half the starts in the plant + push, 1.95-2.40 s.
        self.RSI_WINDOW = None
        if os.environ.get("DN_RSI_WINDOW"):
            w_ = [float(x) for x in os.environ["DN_RSI_WINDOW"].split(",")]
            assert len(w_) == 3 and 0.0 <= w_[0] < w_[1] and 0.0 < w_[2] <= 1.0, w_
            self.RSI_WINDOW = tuple(w_)
        # Single-clip aliases. Everything that predates multi-clip reads these; with n_clips == 1 they are
        # the same numbers as before, and with more they describe clip 0 and are only used where a scalar
        # genuinely is wanted (the authority FD sweep's frame cap, the banner).
        self.ref_T = int(Ts[0])
        self.ref_secs = float(Ts[0] * ref_dt)
        self.ref_T_total = int(off)
        # TASK CONDITIONING (v_fwd, cadence), one row per clip, MEASURED FROM THE REFERENCE ITSELF rather
        # than read from catalog.csv -- the catalog was computed on the myoleg26 retarget, and what the policy
        # must reproduce is the clip as THIS model sees it.
        #   v_fwd   NET DISPLACEMENT / duration, not the mean of the body-frame qd[3]. Measured over the v9
        #           corpus, the two disagree: 132_54 has qd[3] = -0.962 m/s against a net +0.996 (same
        #           magnitude, opposite sign -- its pelvis is yawed ~180 deg against its travel) and 35_22
        #           reads +5.237 against +3.571. Net displacement is heading-free by construction, is what a
        #           user would actually specify as a target speed, and cannot be fooled by a yawed pelvis.
        #   cadence steps/s. A loop reference is exactly ONE gait cycle = two steps, so 2 / clip_secs.
        # NOT stride: speed = cadence * step_length holds to a median 0.0% relative error over the corpus, so
        # stride is algebraically determined by these two and adds a third input carrying no new information.
        # NOT v_lat either: every clip walks essentially straight, so it would be a constant ~0 input. Making
        # it non-zero needs motions where the body faces one way and travels another, which cannot be
        # manufactured by rotating a forward walk -- that rotates heading and travel together.
        vf, cad = [], []
        for c in range(self.n_clips):
            s0, T = starts[c], Ts[c]
            d = self.ref_q[s0 + T - 1, :2] - self.ref_q[s0, :2]     # net travel in the horizontal plane
            vf.append(float(d.norm()) / (T * ref_dt))
            cad.append(2.0 / (T * ref_dt))
        self.clip_vfwd = torch.tensor(vf, dtype=torch.float32, device=device)
        self.clip_cadence = torch.tensor(cad, dtype=torch.float32, device=device)
        # Normalised for the network: zero-mean/unit-scale over the corpus it will actually see. Constants
        # are recorded so an eval can ask for a speed in m/s and get the same encoding.
        self.cond_mean = torch.stack([self.clip_vfwd.mean(), self.clip_cadence.mean()])
        self.cond_std = torch.stack([self.clip_vfwd.std(unbiased=False).clamp_min(1e-3),
                                     self.clip_cadence.std(unbiased=False).clamp_min(1e-3)])
        self.COND_OBS = False
        self._clip_only = None
        # DN_CLIP_DRAW: how rsi() picks the clip. "clip" (the default) gives every clip the same probability,
        # so a 3 s clip gets as many starts as a 60 s one. "frame" draws clip c in proportion to the frames a start
        # can land on (_rsi_start_frames), which, with the phase uniform inside the clip, makes every start-able
        # frame of the corpus equally likely. That is the start rule of MuscleVAE and ControlVAE
        # (index_counter.random_select over the concatenated dataset's feasible frames). Their default also
        # reweights it by "balance" (p ~ 1 / the frame's running return), which is NOT ported here.
        self.CLIP_DRAW = "clip"
        # Which clip each env is tracking. Assigned in rsi(); until then everything is clip 0, which keeps
        # a bare ref_at(phase) call (tests, tools) working exactly as it did.
        self.clip_id = torch.zeros(1, dtype=torch.long, device=device)
        if self.n_clips > 1:
            print(f"[imitation] multi-clip: {self.n_clips} clips, {off} frames total "
                  f"({min(Ts)}-{max(Ts)} per clip, dt={ref_dt:.5g})", flush=True)
        # Precompute the reference FK-derived reward targets per clip frame ONCE (the ref clip is fixed).
        # The hot reward path otherwise ran a SECOND per-control-step 156-body monitor FK on q_ref
        # (body_poses is a Python per-body loop) -- measured ~30% of full-body imitation training cost. Here
        # body_poses is batched over the frame axis, so all T frames are done in ONE call at init; the reward
        # then just gathers+lerps these constants by phase (no grad needed -- the ref is a target). This
        # interpolates world poses (vs interp-q-then-FK) -- a negligible, principled change for a soft target.
        # DN_IM_RECON=mvae: MuscleVAE's reconstruction objective is the whole reward (mvae_recon.py, `_recon_reward`);
        # unset, every path below is unchanged.
        self.IM_RECON = ""
        assert self.IM_RECON in ("", "mvae"), f"DN_IM_RECON is '' or 'mvae', got {self.IM_RECON!r}"
        with torch.no_grad():
            from diffneusim.model.monitor import _quat_rotate
            pos_r, quat_r = self.monitor.body_poses(self.ref_q.t().contiguous())     # lists of (3,T)/(4,T)
            root_r = pos_r[morph.root_body]                                          # (3,T)
            self._ref_root = root_r.contiguous()
            self._ref_ee = [(pos_r[b] - root_r).contiguous() for b in morph.feet]    # per foot, root-relative (3,T)
            com_r = sum(morph.body_mass[b] * (pos_r[b] + _quat_rotate(
                        quat_r[b], morph.body_com[b][:, None].expand(3, self.ref_T_total)))
                        for b in range(morph.nbody)) / morph.mass_tot                # (3,T)
            self._ref_com_z = com_r[2].contiguous()                                  # (T,)
            # rel-site tracking targets (opt-in): mass-bearing bodies' ROOT-RELATIVE positions across ref
            # frames, from replaying the ref through OUR model's FK (self-consistent target, not mocap sites).
            # Cartesian POSITION only -> forgiving of axial rotations the muscle model may not hit (forearm
            # pronation etc.), so a hard rotation does not false-trigger the ET. Precomputed in-memory at init
            # (NOT a file), like _ref_ee; the reward reuses its OWN body_poses(q) for the current sites so
            # there is no extra per-step FK.
            self.sites = [b for b in range(morph.nbody) if float(morph.body_mass[b]) > 1e-6]
            if self.IM_RECON:   # MuscleVAE's bodies on ours: COM positions (B,3,T) and body quaternions (B,4,T) per frame
                self._rc_idx, self._rc_com = _R.body_layout(self.monitor.jm, device)
                P, Q = _R.com_poses(pos_r, quat_r, self._rc_idx, self._rc_com)
                self._ref_rc_P, self._ref_rc_Q = P.contiguous(), Q.contiguous()
                self._rc_sum, self._rc_n = None, 0
        self.PHASE_OBS = False
        # DeepMimic (Peng 2018) reward weights + exp scales (env-tunable; justify changes in METHODS.md)
        self.IM_WP = 0.65   # pose
        self.IM_WV = 0.1   # velocity
        self.IM_WE = 0.15   # end-effector (feet)
        self.IM_WC = 0.1   # com
        self.IM_AP = 2.0
        self.IM_AV = 0.1
        self.IM_AE = 40.0
        self.IM_AC = 10.0
        self.IM_ACT_PEN = -0.001
        # Anneal the effort price in over this many env steps (0 => full strength from step 0). Effort
        # pressure works AGAINST the raised operating point (DN_OUT_BIAS=-0.6 idles every muscle at
        # 0.231, so mean(a^2) has a 0.053 floor the policy can only shed by driving activations back toward
        # ~0.05 -- the regime where the pathwise gradient was measured to be exactly zero). Ramping lets the
        # gait form first and only then charges for it.
        self.IM_ACT_PEN_ANNEAL_STEPS = 0
        # SEPARABLE root/pelvis-orientation term (opt-in, default 0.0 => OFF => byte-identical). The root quat
        # is otherwise ONE (1-|dot|) term diluted among ~100 scalar-joint terms inside the single pose exp, so
        # its gradient is both diluted AND killed by the pose exp's saturation when the joints are off-ref (a
        # 30 deg pelvis tilt adds only ~0.03 to e_pose). Since the pelvis is the global BALANCE frame (not just
        # another limb DoF) and everything is tracked root-RELATIVE (so a root tilt is invisible to the EE/site
        # terms), it deserves its OWN exp term: r += IM_WROOT*exp(-IM_AROOT*(1-|dot(root_quat)|)). When ON, the
        # root quat is ALSO dropped from the lumped pose_error (no double-count). DeepMimic-faithful (Peng 2018
        # separates root); NOT an anti-symptom penalty -- it restores tracking of a signal the ref genuinely
        # carries (the ref pelvis is a clean near-upright walk, ~8.6 deg mean tilt).
        self.IM_WROOT = 0.0    # root-orientation reward weight
        self.IM_AROOT = 2.0    # exp scale on theta^2 (rad^2); 2 = DeepMimic
        # SEPARABLE torso-orientation reward (own exp; needs DN_IM_TORSO_BODY>=0). Tracks the trunk body's
        # world quaternion vs the ref via geodesic angle theta^2 -- the trunk carries the flex/bend + the newly
        # retargeted axial TWIST (lumbar q9), which is otherwise only diluted scalar joints in the pose term.
        # Default IM_WTORSO=0 => byte-identical.
        self.IM_WTORSO = 0.0   # torso-orientation reward weight
        # DECOUPLE the pose term (opt-in, default 0 => byte-identical). The lumped exp-of-sum
        # WP*exp(-AP*Sum_j err_j) has dr/derr_i = -AP*r, so ONE large joint error drives r->0 and zeroes
        # EVERY joint's pathwise gradient (coupling). Replace it with the per-joint sum-of-exp
        # WP*mean_j exp(-A_DEC*err_j): each joint's gradient depends only on its own error. Per-joint err_j
        # is small (single joint), so it needs a LARGER alpha than the aggregate -> IM_AP_DECOUPLE (default
        # 10, tune by ep1 reward scale). Affects the exp VALUE path only (IM_TRACK=exp); the huber/mse
        # straight-through still uses the lumped e_pose gradient.
        self.IM_POSE_DECOUPLE = False
        self.IM_AP_DECOUPLE = 10.0
        # Split tracking-gradient (DiffMimic/DiffMJX-grounded): the pathwise ACTOR gradient can use a
        # non-saturating MSE/Huber tracking signal while the critic/GAE/return accounting keep the bounded
        # EXP reward VALUE (realized by a straight-through swap in reward()). "exp" (default) is byte-identical
        # to the pure DeepMimic reward (bit-parity / FD gate); "huber"/"mse" ONLY change the actor backward
        # signal. Reuses the a_k/w_k knobs; huber caps the far-from-ref gradient at the delta, mse leaves it
        # linear (unbounded, relies on the trainer grad-norm clip). See imitation-appropriate-algorithm memo.
        self.IM_TRACK = "exp"
        self.IM_UPRIGHT_W = 0.0
        self.IM_SINK_W = 0.0
        # LATERAL-drift term (opt-in, default 0 => bit-parity). The pose term EXCLUDES the lateral root DOF
        # (Morphology.build: excl = quat_dims | {root_fwd} | {root_lat}) and the COM_xy term tracks COM
        # RELATIVE TO ROOT, so a root veering sideways in the world is invisible to the whole reward. Measured
        # on the armless_ball ep720 policy: it veers 1.0-2.0 m sideways (always the same sign) against 2.4-3.7 m
        # of forward travel and falls over laterally (roll 45-55 deg) -- while the ref clip is straight to
        # within |y| <= 0.034 m. Unlike absolute HEIGHT (morphology-sensitive => DN_IM_NO_HEIGHT), absolute
        # LATERAL position is morphology-FREE: a straight walk is straight at any leg length. Straight-through
        # like the CART term: bounded exp for the critic, non-saturating MSE gradient for the actor -- a plain
        # exp(-A*e) is already flat by ~0.5 m, i.e. no gradient exactly where the drift needs correcting.
        # (Why not DN_IM_CART_W, which also sees y: its ABSOLUTE world target includes the ref's x, and a
        # _loop_ ref resets x to 0 every 1.52 m/1.075 s while the policy's x keeps growing -- the x error then
        # exceeds the lateral one and grows with episode length, i.e. it penalizes walking longer.)
        self.IM_WLAT = 0.0
        self.IM_TASK_W = 0.0
        self.IM_ET_H = 0.35    # early-term: |root height - ref|
        self.IM_ET_POSE = 0.25  # early-term: tracked-pose dev
        # rel-site (Cartesian, root-relative, MEAN-over-sites) tracking -- opt-in, MIXED with the q-pose terms
        # (added, not replacing). MuscleMimic-grounded: matches marker/site positions (task-relevant, smoother
        # than joint angles). IM_WSITE=0 (default) => off / bit-parity. When IM_ET_SITE>0 the desync ET uses
        # rel-site deviation INSTEAD of q-pose, so a hard-to-imitate axial rotation (position ~unchanged) no
        # longer false-terminates training.
        self.IM_WSITE = 0.0       # rel-site reward weight (mix)
        self.IM_ET_SITE = 0.0   # rel-site desync threshold (0=use q-pose)
        # End-effector desync ET (opt-in, 0=off): terminate on the MAX over end-effectors (morph.feet =
        # feet [+ hands]) of the root-relative Cartesian squared error. MAX (not mean) so a single desynced
        # EE -- e.g. a swing foot when the policy stands still while the ref walks -- terminates, which the
        # mean-over-all-bodies rel-site ET averages away (freeload). This is the DeepMimic end-effector
        # criterion; unlike MuscleMimic (loco_mujoco) which uses root fall/topple ET + reward-only tracking,
        # this ADDS a per-EE tracking gate to catch standing directly. Reuses reward()'s _ref_ee (no extra FK).
        self.IM_ET_EE = 0.0       # max-over-EE desync threshold (0=off)
        # TRUNK-ORIENTATION ET + non-saturating trunk gradient (both opt-in, default 0 => bit-parity).
        # The trunk is otherwise UNCONSTRAINED: the EE term compares feet in ROOT-RELATIVE WORLD axes (not
        # rotated into the root frame, so it is blind to trunk/pelvis rotation), the pose term EXCLUDES all
        # quaternion dims, and with IM_ET_EE set desync_mask returns on the EE branch so pose_desync never
        # even runs. The only trunk signal is IM_WTORSO's exp(-a*theta^2), which is FLAT once theta is large
        # -- i.e. no gradient exactly where the trunk needs pulling back. Measured on the sustained-walk
        # policy (sapo_fb_svd20 ep2000, 10 s / 15.2 m): torso pitch swung -14..+85 deg (99 deg p2p, mean
        # +40) at 0.80 Hz, decoupled from the 1.40 Hz gait = a passive counterweight, while the REFERENCE
        # torso stays within 9.7 deg p2p (mean -6.8). The env fall gate cannot see it either: its
        # _upright() reads the ROOT quaternion (despite the "torso" comment) and needs >60 deg of PELVIS
        # tilt, and its margin never dropped below 0.756 (fires at 0.5) during that 99 deg trunk swing.
        self.IM_ET_TORSO = 0.0   # rad of geodesic trunk-vs-ref deviation; 0 = off
        self.IM_TORSO_ST = False  # straight-through trunk gradient (bounded exp value, linear grad)
        # P1 (DiffMimic-grounded): ABSOLUTE (root-inclusive) per-body Cartesian tracking with a NON-SATURATING
        # gradient. The known failure = exp(-a*e) has ~0 gradient far from ref (the flat 0.42 plateau); a
        # Cartesian MSE gradient stays proportional to the position error and back-props through FK to the
        # muscles (coupled chain; sink shows as vertical error). Straight-through keeps the critic/return on a
        # bounded EXP value while the actor gets the MSE gradient (skeptic: don't feed unbounded MSE to the TD
        # critic). IM_CART_W=0 (default) => off / bit-parity. This is the highest-EV escape lever.
        self.IM_CART_W = 0.0     # abs-Cartesian reward weight
        # Dimension-anchored desync ET (opt-in, default OFF => raw-sum threshold / bit-parity). pose_error is
        # a RAW SUM over pose terms, so its scale grows with model DoF: IM_ET_POSE=0.25 (tuned on myoLeg26's
        # ~10 terms) is ~(n_fullbody/n_myoleg ~15x) too TIGHT on the ~109-term full body -> every full-body
        # imitation episode desync-died at ~5 steps (fullbody-imitation-sink-lurch-localmin). When ON, the
        # desync COMPARISON divides pose_error by the pose-term count so IM_ET_POSE is a PER-DIM threshold
        # (transferable across models). The REWARD's e_pose is untouched (raw), so myoLeg26 reward stays
        # bit-identical either way; only the ET gate changes.
        self.IM_ET_NORM = False
        self._n_pose_terms = int(self.m.pose_scalar_idx.numel()) + len(self.m.quat_blocks)
        assert self._n_pose_terms > 0, self._n_pose_terms
        # RUNNING fix (opt-in, default OFF => RSI unchanged / bit-parity): restrict reference-state-init to
        # STANCE phases so envs don't start mid-FLIGHT (aerial), which topple-lunges on a run clip. Stance
        # ~ the lower half of the reference root-height cycle (root is low at contact, high at flight) -- a
        # no-FK proxy for foot-ground contact. Threshold tunable via DN_RSI_STANCE_Q (quantile).
        self.RSI_STANCE = False
        # It draws from stance frames over the WHOLE clip, which on a whole clip includes the end margin that
        # the non-loop RSI range keeps clear. Not ported: refuse rather than start envs at the clip's end.
        assert not (self.RSI_STANCE and self.any_nonloop), (
            "DN_RSI_STANCE samples frames without the whole-clip end margin (DN_RSI_END_MARGIN)")
        if self.RSI_STANCE:
            h = self.ref_q[:, morph.root_height]
            q = 0.5
            self._stance_frames = torch.nonzero(h < torch.quantile(h, q), as_tuple=False).squeeze(-1)
            if self._stance_frames.numel() < 2:
                self._stance_frames = torch.arange(self.ref_T_total, device=device)
        # ET-tolerance curriculum (opt-in, default OFF => fixed thresholds / bit-parity): shrink-then-grow
        # the imitation "tube". Start the desync-ET thresholds TIGHT (any deviation terminates -> the return
        # depends sharply on ref-proximity, injecting a low-variance signal that even score-function PPO can
        # follow) and anneal to the normal IM_ET_* over the first ET_ANNEAL_STEPS env.step() calls. Start not
        # too tight (RSI begins on-ref, but the policy still needs a few surviving steps to learn to correct).
        self.ET_ANNEAL = False
        self.ET_ANNEAL_STEPS = 1500.0
        # EE-tube curriculum: the EE (end-effector) desync ET BYPASSES pose_desync (see desync_mask), so the
        # pose/height anneal above never reaches it. ET_EE_START_FRAC scales the per-EE threshold from
        # START_FRAC*thr (tight) up to the full thr over ET_ANNEAL_STEPS -- start tight (force close
        # ref-tracking so the gait is learned on-ref), release late (episodes then run LONG past the point a
        # fixed ET would clip -> the policy practises SUSTAINED balance, the regime that decides eval
        # survival; a real fall is still caught by the model fall gate + height ET). 1.0 (default) = no EE anneal.
        self.ET_EE_START_FRAC = 1.0
        # --- MuscleMimic's tracking MDP (docs/training/campaigns/fullbody/e0-musclemimic-task.md) -----------
        # DN_IM_MIMIC=1: MuscleMimic's MimicReward on its 17 mimic sites (own return path, no effort term, as its
        # full-body config), its deviation terminations, and its concise lookahead goal as an extra observation.
        # Default off: nothing below runs and every other reward is unchanged.
        self.IM_MIMIC = bool(int(os.environ.get("DN_IM_MIMIC", "0")))
        # FUSED MimicReward (opt-in, DN_MIMIC_COMPILE=1): _mimic_core (the twists, the site quantities, every error
        # and the exp sum) traced once per call signature by torch.compile, on the calls whose output enters the
        # backward, as DnModelMonitor does for the FK and the twists. Eager it is ~1,000 backward and ~900 forward
        # launches per control step, and the step is launch-bound there. Same maths reassociated: equal to roundoff.
        _mc = os.environ.get("DN_MIMIC_COMPILE", "0")
        assert _mc in ("0", "1"), f"DN_MIMIC_COMPILE={_mc!r} must be exactly '0' or '1'"
        self._mm_compile = _mc == "1"
        assert not (self._mm_compile and not self.IM_MIMIC), "DN_MIMIC_COMPILE=1 compiles DN_IM_MIMIC's reward"
        self._mm_compiled = {}                         # (n_env, dtype, device) -> compiled _mimic_core
        if self.IM_MIMIC:
            self._mimic_build()
        # --- reward-FK plan (throughput; see DnModelMonitor.body_poses_subset) -------------------------
        # reward() only ever reads a HANDFUL of body poses (root, end-effectors, torso, optional sites)
        # plus the whole-body COM. The full 156-body Python FK + the per-body COM sum cost ~29k aten
        # dispatches per control step and dominated training wall-clock; declare exactly what this
        # config needs so the monitor evaluates only the moving frames on those paths. Must be computed
        # AFTER every IM_* weight above (they decide what is read).
        _need = {int(self.m.root_body), *(int(b) for b in self.m.feet)}
        if self.IM_RECON:
            # The recon reward is the WHOLE reward: every other term and every ET input it would not compute is refused, not
            # silently dropped. The EE ET stays (it is computed here from the same FK); the collection protocol replaces it.
            off = {"DN_IM_V2": self.IM_V2, "DN_IM_V3": self.IM_V3, "DN_IM_WGRF": self.IM_WGRF,
                   "DN_IM_WANK": self.IM_WANK, "DN_IM_WROOT": self.IM_WROOT, "DN_IM_WTORSO": self.IM_WTORSO,
                   "DN_IM_WFOOT": self.IM_WFOOT, "DN_IM_WCOM_XY": self.IM_WCOM_XY, "DN_IM_WSITE": self.IM_WSITE,
                   "DN_IM_CART_W": self.IM_CART_W, "DN_IM_UPRIGHT_W": self.IM_UPRIGHT_W, "DN_IM_WLAT": self.IM_WLAT,
                   "DN_IM_SINK_W": self.IM_SINK_W, "DN_IM_TASK_W": self.IM_TASK_W, "DN_IM_ET_TORSO": self.IM_ET_TORSO,
                   "DN_IM_ET_SITE": self.IM_ET_SITE, "DN_IM_TRACK!=exp": self.IM_TRACK != "exp",
                   "DN_IM_POSE_W": False}
            on = [k for k, v in off.items() if v]
            assert not on, f"DN_IM_RECON=mvae replaces the tracking reward; unset {on}"
            _need.update(self._rc_idx)
        if self.IM_MIMIC:
            _need.update(self._mm_body)
            _need.add(self._mm_root_body)
        self._fk_bodies = sorted(_need)
        # COM is read by the height term (only when it is actually weighted) and by the horizontal-COM term
        self._fk_need_com = True   # v2/v3 pos group tracks the horizontal COM
        # --- per-joint pose weights (opt-in) ----------------------------------------------------------
        # The pose term weights every tracked dof EQUALLY, so a full-body model spends most of its pose
        # budget on dofs that do not decide the gait: armless_ball tracks 14 terms of which only 4 are
        # knee/ankle, i.e. the joints that produce push-off and ground clearance. `knee:2,ankle:2` doubles
        # their share (4/14 -> 8/18 of the pose reward). Matched by JOINT NAME so it survives a model change.
        # Applies to the REWARD only -- the desync ET and the DiffMimic snap drift keep calling pose_error()
        # unweighted, so their thresholds keep their meaning. Unset => the original code path (bit-parity).
        # Must come after IM_WROOT/IM_POSE_DECOUPLE: they decide the reward's term order.
        self._pose_w = None
        # --- per-dim exponents for the two RAW-SUM tracking terms (opt-in, 0 => byte-identical) ----------
        # `exp(-alpha * sum_i e_i)` scales its exponent with the DOF COUNT, so one alpha means different
        # things on different models and the term can saturate to a flat zero as the model grows. Measured
        # on real rollouts: the velocity term delivers 1.1% of the reward on myoLeg26 (nv=18, e_vel 45) but
        # **0.01%** on armless_ball (nv=23, e_vel 239) -- exp(-0.1*239) = 4e-11, so halving the velocity
        # error buys +1.6e-6 of reward. That is not a weak term, it is an absent one: no value, no gradient.
        # Dividing by the term count revives it and makes alpha mean the same thing on every model, so a
        # value validated on myoLeg26 transfers. Same treatment `IM_ET_NORM` already gives the ET threshold
        # ("dimension-anchored, model-transferable") -- this is that, applied to the reward.
        # NOTE this adds no expressive power: exp(-a*S/n) == exp(-(a/n)*S). It buys transferability and a
        # READABLE alpha (a per-dof tolerance), and an unreadable alpha is one nobody recomputes on a model
        # change -- which is precisely how the reward gets silently re-tuned underneath a run.
        # Must come after IM_POSE_DECOUPLE / IM_WROOT: both decide what this may normalize.
        self.IM_AP_NORM = False
        self.IM_AV_NORM = False
        # Count of terms pose_error ACTUALLY sums. NOT _n_pose_terms: that one counts the root quat, which
        # pose_error skips whenever IM_WROOT gives the root its own term -- so with IM_WROOT>0 the ET's
        # existing per-dim division is off by one term. Left alone (changing it would move every ET threshold
        # on runs that use IM_ET_NORM); this knob uses the count that matches its own sum.
        self._n_pose_terms_reward = (int(self.m.pose_scalar_idx.numel()) + len(self.m.quat_blocks)
                                     - 0)
        assert self._n_pose_terms_reward > 0, self._n_pose_terms_reward
        self.IM_VARNORM_FLOOR = 0.05
        self._pose_scale = None
        # --- v2: dimension-grouped, authority-weighted, online-adaptive reward (#44) --------------------
        # Replaces the 7 hand-tuned exp terms with 4 dimension groups whose scales adapt during training.
        # Opt-in; 0 keeps every path above byte-identical. See imitation_reward_v2.py for the rationale.
        self._v2 = None                       # IM_V2/IM_V3 were read before the reference FK precompute
        self._v3 = None

    # ---------------------------------------------------------------- v2 (#44)
    def _v2_build(self):
        """Lay out the 4 dimension groups, measure the static authority `c`, and open the adaptive state.

        Runs once. The authority FD sweep is the only expensive part (one batched FK over
        nq*2*n_frames columns) and it is what makes `c` a MEASUREMENT rather than another hand-set weight.
        """
        m = self.m
        jm = self.m_jm or getattr(self.monitor, "jm", None)
        assert jm is not None, (
            "DN_IM_V2 needs a dnmodel to measure joint authority; the task got neither model_jm nor a "
            "monitor carrying .jm")
        layout, _nq_owned, _nv_owned = _owned_dof_layout(jm)
        lam = 1.0
        A = _fd_authority(self.monitor, m, self.ref_q, layout,
                          lam=lam, n_frames=8)
        amax = max(A.values()) if A else 1.0
        # Floor at a small fraction of the strongest joint: a dof with ~zero measured authority still has to
        # be tracked (it just must not set the agenda), and c=0 would drop it from the group entirely.
        afloor = 0.01 * amax

        def auth(qi_or_vi, by_q=True):
            for (bi, qadr, vadr, wq, wv) in layout:
                lo, w = (qadr, wq) if by_q else (vadr, wv)
                if lo <= qi_or_vi < lo + w:
                    return max(A.get(bi, 0.0), afloor)
            return afloor

        names = {g: [] for g in GROUPS}
        cs = {g: [] for g in GROUPS}
        # ANG: scalar joint angles (height moved to pos), then the quat blocks, then the FK orientations.
        self._v2_ang_scalars = torch.tensor(
            [int(i) for i in m.pose_scalar_idx.tolist() if int(i) != m.root_height],
            dtype=torch.long, device=self.device)
        for i in self._v2_ang_scalars.tolist():
            names["ang"].append(m.q_joint[i]); cs["ang"].append(auth(i))
        self._v2_quat_blocks = list(m.quat_blocks)
        for (s, _L) in self._v2_quat_blocks:
            names["ang"].append(f"{m.q_joint[s]}:quat"); cs["ang"].append(auth(s))
        self._v2_feet_q = list(self.IM_FOOT_BODIES)
        for b in self._v2_feet_q:
            names["ang"].append(f"fk:foot{b}_quat"); cs["ang"].append(1.0)
        # POS: end-effectors, horizontal COM, height -- all FK outputs, all c = 1.
        for b in m.feet:
            names["pos"].append(f"fk:ee{b}"); cs["pos"].append(1.0)
        names["pos"].append("fk:com_xy"); cs["pos"].append(1.0)
        names["pos"].append("root_height"); cs["pos"].append(1.0)
        # ANGVEL / LINVEL: split by what the dof actually is. A free joint is [omega(3), v(3)] (the layout
        # free_q_to_qd writes and the engine consumes); ball/revolute are angular; slide is linear.
        ang_v, lin_v = [], []
        for (bi, _qadr, vadr, _wq, wv) in layout:
            jt = jm["bodies"][bi].get("joint")
            if jt in ("free", "freejoint"):
                ang_v += list(range(vadr, vadr + 3)); lin_v += list(range(vadr + 3, vadr + 6))
            elif jt == "slide":
                lin_v += list(range(vadr, vadr + wv))
            else:
                ang_v += list(range(vadr, vadr + wv))
        self._v2_angvel_idx = torch.tensor(ang_v, dtype=torch.long, device=self.device)
        self._v2_linvel_idx = torch.tensor(lin_v, dtype=torch.long, device=self.device)
        for vi in ang_v:
            names["angvel"].append(f"qd{vi}"); cs["angvel"].append(auth(vi, by_q=False))
        for vi in lin_v:
            names["linvel"].append(f"qd{vi}"); cs["linvel"].append(auth(vi, by_q=False))
        self._v2 = GroupedAdaptiveReward(comp_names=names, comp_c=cs, device=self.device)
        self._v2_last_E = None
        print(f"[imitation] IM_V2 on: " + ", ".join(
            f"{g}={len(names[g])}" for g in GROUPS if names[g])
            + f" | W={ {g: round(v, 3) for g, v in self._v2.W.items()} }"
            + f" | authority span {min(A.values()):.4g}..{max(A.values()):.4g} m/rad"
            + f" | s_spread<={self._v2.S_SPREAD:g} s_beta={self._v2.S_BETA:g} a_beta={self._v2.A_BETA:g}"
            + ' | ET=v1', flush=True)

    # ---------------------------------------------------------------- v3
    def _v3_build(self):
        """Lay out v3's groups and their per-component multipliers. See imitation_reward_v3 for the design.

        The multiplier is `A_j^2` for a joint (converting rad^2 of joint error into m^2 of contact-point
        displacement) and 1.0 for an FK output already in the group's unit. That single number replaces v2's
        `c_j` and `1/s_j`, which multiplied the same error on one axis.
        """
        m = self.m
        jm = self.m_jm or getattr(self.monitor, "jm", None)
        assert jm is not None, (
            "DN_IM_V3 needs a dnmodel to measure joint authority; the task got neither model_jm nor a "
            "monitor carrying .jm")
        layout, _nq, _nv = _owned_dof_layout(jm)
        lam = 1.0
        # every reference frame by default: measured cost 0.07 s vs 0.02 s for 8 frames, and it removes the
        # sampling question permanently. n_frames is clamped by min(n_frames, T) inside _fd_authority.
        nf = 100000
        A = _fd_authority(self.monitor, m, self.ref_q, layout, lam=lam, n_frames=nf)
        names = {g: [] for g in GROUPS3}
        ws = {g: [] for g in GROUPS3}
        # --- JOINT (m^2): jacobian-mapped joint position error --------------------------------------
        self._v3_pos_scalars = torch.tensor(
            [int(i) for i in m.pose_scalar_idx.tolist() if int(i) != m.root_height],
            dtype=torch.long, device=self.device)
        sq = build_component_weights(A, layout, jm, q_index_of=self._v3_pos_scalars.tolist())
        for i, w in zip(self._v3_pos_scalars.tolist(), sq):
            names["joint"].append(m.q_joint[i]); ws["joint"].append(w)
        # The root quat is a DOF, so it is jacobian-mapped into `joint` -- it must NOT also appear as an
        # FK orientation in `ang`, or the same error is priced twice with two different weights. (v2 had the
        # mirror of this guard: it skipped the root quat from the pose terms when IM_WROOT rewarded it
        # separately. That guard was not carried over and the double count was live until it was audited.)
        self._v3_quat_blocks = list(m.quat_blocks)
        # qadr of the FREE joint's quaternion -- the only absolute-world orientation among the blocks
        _free = [bi for (bi, qa, _v, _wq, _wv) in layout
                 if jm["bodies"][bi].get("joint") in ("free", "freejoint")]
        assert len(_free) == 1, ("expected exactly one free joint", _free)
        self._v3_root_quat_adr = next(qa + 3 for (bi, qa, _v, _wq, _wv) in layout if bi == _free[0])
        assert any(s == self._v3_root_quat_adr for (s, _L) in self._v3_quat_blocks), (
            "the free joint's quat is not among quat_blocks", self._v3_root_quat_adr,
            self._v3_quat_blocks)
        qw = build_component_weights(A, layout, jm, q_index_of=[s for (s, _L) in self._v3_quat_blocks])
        for (s, _L), w in zip(self._v3_quat_blocks, qw):
            names["joint"].append(f"{m.q_joint[s]}:quat"); ws["joint"].append(w)
        # --- TASK (m^2): the same displacement MEASURED, not proxied through the diagonal form -------
        for b in m.feet:                                  # FK end-effectors: already m^2
            names["task"].append(f"fk:ee{b}"); ws["task"].append(1.0)
        names["task"].append("fk:com_xy"); ws["task"].append(1.0)
        names["task"].append("root_height"); ws["task"].append(1.0)
        self._v3_feet_q = list(self.IM_FOOT_BODIES)
        for b in self._v3_feet_q:
            names["ang"].append(f"fk:foot{b}_quat"); ws["ang"].append(1.0)
        # (no fk:root_quat here -- see the note above _v3_quat_blocks; posture is carried by the torso and
        # foot orientations, and the root's own orientation is already in `pos` as a mapped dof)
        # --- velocities. Same joint/task split one derivative up: joint rates mapped by A^2 land in
        # `jointvel` (the DIAGONAL form of the EE velocity error), the root's own linear rate and the
        # measured EE velocities land in `taskvel` (the same quantity WITHOUT that approximation), and the
        # root's angular rate keeps its own group because it is the only (rad/s)^2 quantity.
        ang_v, jnt_v, root_lin_v = [], [], []
        for (bi, _qadr, vadr, _wq, wv) in layout:
            jt = jm["bodies"][bi].get("joint")
            if jt in ("free", "freejoint"):
                ang_v += list(range(vadr, vadr + 3))
                root_lin_v += list(range(vadr + 3, vadr + 6))   # [w_body; v_body], see core/dyn/articulated.h
            else:
                jnt_v += list(range(vadr, vadr + wv))     # a joint RATE maps through A -> a linear speed
        self._v3_jointvel_idx = torch.tensor(jnt_v, dtype=torch.long, device=self.device)
        self._v3_rootlin_idx = torch.tensor(root_lin_v, dtype=torch.long, device=self.device)
        self._v3_angvel_idx = torch.tensor(ang_v, dtype=torch.long, device=self.device)
        body_of_v = {}
        for (bi, _q, vadr, _wq, wv) in layout:
            for k in range(wv):
                body_of_v[vadr + k] = bi
        for vi in jnt_v:
            bi = body_of_v.get(vi, -1)
            jt = jm["bodies"][bi].get("joint") if bi >= 0 else None
            a = A.get(bi, 0.0)
            names["jointvel"].append(f"qd{vi}")
            # A SLIDE joint's rate is already m/s; only an angular rate needs the jacobian to become one.
            # Multiplying a slide by A^2 would convert twice. (No slide dofs exist in armless_ball, so this
            # was a dormant bug rather than a live one.)
            ws["jointvel"].append(1.0 if jt == "slide" else a * a)
        # TASKVEL. The EE velocities need d/dt of the FK, which is a forward-mode directional derivative of
        # body_poses_subset along the q-tangent of qd -- one extra FK-equivalent pass. Opt-out because that
        # cost is real: the reduced FK is the training bottleneck.
        # HEADING-FREE task space. Measured: 51% of v3's error signal was expressed in WORLD axes -- the
        # end-effector offsets, the COM offset, the EE velocities and every FK quaternion -- so the reward
        # demanded the CLIP'S ABSOLUTE COMPASS DIRECTION. That is fatal for multi-clip (each clip walks a
        # different way) and it blocks ever asking the policy to walk in a chosen direction. With this on,
        # every task-space quantity is expressed in the ROOT'S OWN heading frame -- the policy's in its own,
        # the reference in the reference's -- so rotating either about world z changes nothing.
        # The observation must agree (DN_YAW_FREE in the env drops the yaw from the root quat there);
        # one flag drives both so they cannot disagree.
        self.IM_YAW_FREE = False
        self.IM_V3_TASKVEL = True
        if self.IM_V3_TASKVEL:
            for b in m.feet:
                names["taskvel"].append(f"fk:eevel{b}"); ws["taskvel"].append(1.0)
        # ROOTVEL: the root's own linear velocity, its OWN group. It used to ride along in `taskvel`, where
        # the two foot velocities took 95.9% and the three root dofs 4.1% -- so the root shared an exponent
        # calibrated almost entirely by the feet. The lateral component in particular was 1.4% of that group
        # and 34.3% of its own, and the lateral channel is what separates a rollout that falls from one that
        # does not (AUC 0.995 over 50 rollouts). Same argument as the joint/task split: two scales in one
        # group means the smaller one is never read at its own scale.
        for vi in root_lin_v:                             # already m/s, MEASURED, body frame (fwd, lat, vert)
            names["rootvel"].append(f"qd{vi}"); ws["rootvel"].append(1.0)
        for vi in ang_v:
            names["angvel"].append(f"qd{vi}"); ws["angvel"].append(1.0)
        self._v3_build_ref_eevel()
        # PER CLIP, not pooled: the whole point of the clip normalization is that the reference's own
        # scale varies 1.74-3.09x across clips, and averaging them back together throws that away.
        scale = [self._v3_reference_scale(names, ws,
                                          slice(int(self.clip_start[c]),
                                                int(self.clip_start[c]) + int(self.clip_T[c])))
                 for c in range(self.n_clips)]
        self._v3 = JacobianAbsoluteReward(comp_names=names, comp_w=ws, device=self.device,
                                          clip_scale=scale)
        self._v3_last_E = None
        self._v3_acc_contrib = {g: None for g in self._v3.active}   # running sum of w_j * e_j per component
        self._v3_acc_E = {g: [] for g in self._v3.active}           # E_g batches, for mean/p50/p90
        self._v3_acc_n = 0
        # EPOCH accumulation, always on. `_v3_last_E` is one control step's batch out of the ~32 x n_env an
        # epoch takes, which is a noisy sample to call a time series. These stay on the DEVICE (sum only, no
        # .item()), so there is no per-step sync; the logger syncs once per logged epoch and resets. E_g's mean
        # is derived from these because E_g = sum_j w_j e_j is LINEAR in e, so one accumulator per group covers
        # both the group mean and the per-component breakdown -- and the breakdown is the diagnostic that
        # matters here, `joint` being 82% the two hip quaternions.
        self._v3_ep_sum = {g: None for g in self._v3.active}
        self._v3_ep_n = 0
        prov = self._v3.alpha_provisional
        print("[imitation] IM_V3 on: " + ", ".join(f"{g}={len(names[g])}" for g in GROUPS3 if names[g])
              + f" | alpha={ {g: float(f'{v:.4g}') for g, v in self._v3.alpha.items()} }"
              + f" | track={self._v3.TRACK} delta={self._v3.DELTA:g}"
              + f" | taskvel={int(self.IM_V3_TASKVEL)}"
              + f" | A span {min(A.values()):.4g}..{max(A.values()):.4g} m/rad"
              + f" | authority frames {min(nf, self.ref_T)}", flush=True)
        # The clip factors are the one thing here that changes with the reference, so print them next to the
        # exponents they scaled: reading a run's alpha without them says nothing about what it actually used.
        print(f"[imitation] IM_V3 clip_norm={int(self._v3.CLIP_NORM)}"
              + f" | ref_scale={ {g: float(f'{v:.4g}') for g, v in self._v3.clip_scale.items()} }"
              + f" | factor={ {g: float(f'{v:.3f}') for g, v in self._v3.clip_factor.items()} }"
              + f" | alpha_base={ {g: float(f'{v:.4g}') for g, v in self._v3.alpha_base.items()} }",
              flush=True)
        if prov:
            print("[imitation] IM_V3 WARNING: alpha is PROVISIONAL for "
                  + ", ".join(f"{g}({self._v3.alpha_src[g]})" for g in prov)
                  + " -- run tools/im_v3_calibrate.py against a known-good checkpoint and set "
                  + " ".join(f"DN_IM_V3_ALPHA_{g.upper()}" for g in prov)
                  + " before reading this run as evidence about the reward's shape.", flush=True)

    def _v3_build_ref_eevel(self):
        """Reference root-relative END-EFFECTOR VELOCITY per frame, (3,T) per foot.

        Cyclic CENTRAL difference of the already-precomputed reference EE positions: error O(dt^2) and
        aligned at frame t. This deliberately does NOT reproduce the operator that produced `ref_qd`, which
        is a FORWARD difference -- fitting `ref_qd[t]` against a central difference centred at t+s gives
        cos 0.9134 / 0.9553 / 0.9872 / 0.9979 / 0.9872 for s = -1, -0.5, 0, +0.5, +1 on the hinge dofs
        (identity-mapped, so no convention enters), i.e. `ref_qd[t]` is the velocity at t+0.5, half a frame
        late and 6.5% off in norm. `jointvel` inherits that bias; `taskvel` does not. Fixing `ref_qd` is a
        retargeter change and is tracked separately.

        The wrap is exact rather than an approximation because the training references are closed loops, and
        because the reward already indexes the reference cyclically (`i0 = floor(f) % T`). A WHOLE clip
        (loop=False) does not wrap: its two end frames take the one-sided difference (see _time_derivative).
        Open clips (cyclic=False) are indexed first-to-last frame (clip_frame_idx), so their ends are differenced
        one-sided.
        """
        # WRAP WITHIN EACH CLIP. The clips are concatenated along time, so a global (t+-1) would difference
        # the end of one clip against the start of the next and put a spurious velocity spike at every seam.
        # An OPEN clip (self.cyclic False, the step library) is differenced one-sided at its two ends instead.
        dev = self._ref_ee[0].device
        ip = torch.empty(self.ref_T_total, dtype=torch.long, device=dev)
        im = torch.empty_like(ip)
        for c in range(self.n_clips):
            s0, T = int(self.clip_start[c]), int(self.clip_T[c])
            t = torch.arange(T, device=dev)
            if not self.cyclic:                      # an open clip (the step library): its two ends one-sided
                ip[s0:s0 + T] = s0 + (t + 1).clamp(max=T - 1)
                im[s0:s0 + T] = s0 + (t - 1).clamp(min=0)
            elif bool(self.clip_loop[c]):
                ip[s0:s0 + T] = s0 + (t + 1) % T
                im[s0:s0 + T] = s0 + (t - 1) % T
            else:                                    # clamp at the ends: frames 0 and T-1 difference one step
                assert T >= 2, (self.clip_paths[c], T)
                ip[s0:s0 + T] = s0 + (t + 1).clamp(max=T - 1)
                im[s0:s0 + T] = s0 + (t - 1).clamp(min=0)
        if not self.cyclic:
            span = (ip - im).to(self._ref_ee[0].dtype) * self.ref_dt
            self._ref_ee_vel = [((e[:, ip] - e[:, im]) / span).contiguous() for e in self._ref_ee]
            return
        self._ref_ee_vel = [((e[:, ip] - e[:, im]) / (2.0 * self.ref_dt)).contiguous()
                            for e in self._ref_ee]
        if self.any_nonloop:
            # The two clamped end frames of a whole clip span ONE frame, not two, so their central-difference
            # quotient is half the one-sided one: scale those columns by 2 (exact in floating point). Loop frames
            # and interior frames are multiplied by exactly 1, so they keep the bits of the loop-only code.
            loop_f = torch.repeat_interleave(self.clip_loop, self.clip_T)            # (sum_T,) per-frame flag
            span = torch.where(loop_f, torch.full_like(ip, 2), ip - im)
            fix = (2.0 / span.to(self._ref_ee_vel[0].dtype))[None, :]
            self._ref_ee_vel = [(v * fix).contiguous() for v in self._ref_ee_vel]

    def _v3_build_ref_yawfree(self):
        """Re-express every REFERENCE task-space target in the REFERENCE's own heading frame, once at init.

        The policy's side is rotated per step by its OWN heading (see _v3_components). Comparing
        `R_yaw(policy)^T (p_b - root)` against `R_yaw(ref)^T (p_b - root)_ref` is invariant to rotating
        either about world z, which is what makes one clip usable at any compass heading and what lets
        clips that walk different ways share a reward.
        """
        from diffneusim.model.monitor import DnModelMonitor as _M
        with torch.no_grad():
            rq = self.ref_q.t().contiguous()                    # (nq,T)
            root_q = rq[3:7]                                    # the reference root's world orientation
            self._ref_ee_yf = [_M.to_yaw_frame(root_q, e) for e in self._ref_ee]
            self._ref_ee_vel_yf = [_M.to_yaw_frame(root_q, v) for v in self._ref_ee_vel]
            com3 = torch.cat([self._ref_com_rel_xy,
                              torch.zeros_like(self._ref_com_rel_xy[:1])], 0)   # xy -> a 3-vector to rotate
            self._ref_com_rel_xy_yf = _M.to_yaw_frame(root_q, com3)[:2].contiguous()
            self._ref_foot_q_yf = [_M.yaw_free_quat(q) for q in getattr(self, "_ref_foot_q", [])]

    def _v3_reference_scale(self, names, ws, sl=None):
        """The REFERENCE's own natural scale per group -- what a policy tracking with a fixed RELATIVE error
        would put into E_g. `alpha` is divided by this (relative to 07_01's) so an exponent means the same
        thing on a slow clip and a fast one.

        Measured over 18 CMU walk clips (0.92-1.84 m/s): the position groups spread 1.74-1.86x and the
        velocity groups 2.56-3.09x, the latter roughly with the square of gait speed. Applying 07_01's
        alpha_taskvel to 08_08 would put alpha*E at 3.09x, i.e. exp(-3.09) = 0.045 -- the saturation this
        design exists to avoid, arriving from nothing but a change of clip.

        This is NOT the adaptation that was deleted. It reads the REFERENCE, once, at init; it never sees the
        policy, so the reward cannot become a function of its own history. Same category as the static
        feasibility check that docs/training/concepts/imitation-reward.md prefers over an adaptive s_j.

        The estimator per group mirrors the reward's own aggregation with the SAME w_j, using a variance (or a
        mean square, for the rates) in place of the tracking error:

            joint      sum_j w_j * var(q_ref,j); quaternion blocks: mean squared geodesic to the mean
            task       var of the root-relative EE positions + COM_xy + height
            ang        mean squared geodesic of each FK orientation to its own mean
            jointvel   sum_j w_j * mean(qd_ref,j^2)
            taskvel    mean|v_ee_ref|^2 per foot + mean(root linear rate^2)
            angvel     mean(root angular rate^2)
        """
        with torch.no_grad():
            # On the HOST deliberately: this runs once at init on a (nq, T) reference, so the device buys
            # nothing, and mixing a device reference with the host-side `ws` lists is a CUDA-only crash that a
            # CPU test cannot see (it was one -- caught by the neu smoke run, not by the suite).
            sl = sl if sl is not None else slice(None)
            q = self.ref_q.t().contiguous().cpu()[:, sl]          # (nq,T) of ONE clip when sl is given
            qd = self.ref_qd.t().contiguous().cpu()[:, sl]        # (nv,T)
            pos_scalars = self._v3_pos_scalars.cpu()
            jointvel_idx = self._v3_jointvel_idx.cpu()
            rootlin_idx = self._v3_rootlin_idx.cpu()
            angvel_idx = self._v3_angvel_idx.cpu()

            def geo_var(qq):                                      # mean squared geodesic angle to the mean quat
                mu = qq.mean(dim=1, keepdim=True)
                mu = mu / mu.norm(dim=0, keepdim=True).clamp_min(1e-12)
                dot = (qq * mu).sum(0).abs().clamp(max=1.0 - 1e-6)
                return float(((2.0 * torch.acos(dot)) ** 2).mean())

            wj = {g: torch.tensor(ws[g], dtype=torch.float32) for g in ws if ws[g]}
            parts = [q[pos_scalars].var(dim=1).float()]
            parts += [torch.tensor([geo_var(q[s:s + L])]) for (s, L) in self._v3_quat_blocks]
            sc = {"joint": float((wj["joint"] * torch.cat(parts)).sum())}
            ee = [e.cpu()[:, sl] for e in self._ref_ee]
            com_xy = self._ref_com_rel_xy.cpu()[:, sl]
            task = sum(float((e - e.mean(dim=1, keepdim=True)).pow(2).sum(0).mean()) for e in ee)
            task += float((com_xy - com_xy.mean(dim=1, keepdim=True)).pow(2).sum(0).mean())
            task += float(q[self.m.root_height].var())
            sc["task"] = task
            ang = [] \
                + [geo_var(x.cpu()[:, sl]) for x in getattr(self, "_ref_foot_q", [])]
            sc["ang"] = float(sum(ang))
            sc["jointvel"] = float((wj["jointvel"]
                                    * qd[jointvel_idx].pow(2).mean(dim=1).float()).sum())
            sc["taskvel"] = sum(float(v.cpu()[:, sl].pow(2).sum(0).mean()) for v in self._ref_ee_vel)
            sc["rootvel"] = float(qd[rootlin_idx].pow(2).mean(dim=1).sum())
            sc["angvel"] = float(qd[angvel_idx].pow(2).mean(dim=1).sum())
        for g in GROUPS3:
            if names[g]:
                assert sc[g] > 0.0, (g, sc[g], "a reference with zero excursion in a rewarded group")
        return sc

    def _v3_fk_with_velocity(self, q, qd):
        """The reduced FK plus the EXACT instantaneous velocity of the bodies the task terms read.

        `d/dt pos_b = J_b(q) qd`, assembled from the jacobian columns of the chain by
        `body_velocities_from_poses` -- not a finite difference across control steps, and differentiable in
        both q and qd, which BPTT needs. Only the root and the feet are asked for; the whole reduced FK is
        NOT re-evaluated (see that method for the +320% forward-mode measurement that ruled out the
        torch.func.jvp version).
        """
        pos, quat, com = self.monitor.body_poses_subset(q, self._fk_bodies, self._fk_need_com)
        want = [self.m.root_body] + [int(b) for b in self.m.feet]
        dpos = self.monitor.body_velocities_from_poses(pos, quat, qd, want)
        return pos, quat, com, dpos

    def ankle_moment(self, pos, quat, cf):
        """Per-foot ankle moment the ground reaction demands, N.m/kg, + = plantarflexion, (2, n) [right, left]: sum over the
        foot's contact spheres of (x_i - x_a) F_z,i - (z_i - z_a) F_x,i, the force applied at the sphere's ground point (centre -
        radius along the ground normal), x_a / z_a the talus origin. One batched evaluation from the reward's own reduced FK;
        equals the env's loop reference (GpuFullBodyVecEnv._im_ankle_moment_reference) to float roundoff."""
        from diffneusim.model.monitor import _quat_rotate_batched
        P = torch.stack([pos[b] for b in self._ank_body])                     # (K, 3, n)
        Q = torch.stack([quat[b] for b in self._ank_body])                    # (K, 4, n)
        p = P + _quat_rotate_batched(Q, self._ank_cen.to(P.dtype))            # sphere centres, (K, 3, n)
        pa = torch.stack([pos[t] for t in self._ank_talus])[self._ank_foot]  # each sphere's ankle, (K, 3, n)
        off = self._ank_off.to(P.dtype)
        rx = p[:, 0] - off[:, 0] - pa[:, 0]
        rz = p[:, 2] - off[:, 1] - pa[:, 2]
        F = cf[self._ank_rows].to(P.dtype)                                    # (K, 3, n), the foot rows in sphere order
        m = rx * F[:, 2] - rz * F[:, 0]                                        # (K, n)
        return (self._ank_sel.to(P.dtype) @ m) / self._ank_mass

    def _v3_components(self, q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf, dpos):
        """Per-component RAW errors per group; the group's multiplier turns them into its unit."""
        m = self.m
        out = {}
        # --- JOINT (m^2 after x A^2): the jacobian-mapped proxy -------------------------------------
        p = [(q[self._v3_pos_scalars] - q_ref[self._v3_pos_scalars]) ** 2]        # rad^2 -> x A^2
        for (s, L) in self._v3_quat_blocks:
            a, b = q[s:s + L], q_ref[s:s + L]
            dot = (a * b).sum(0).abs().clamp(max=1.0 - 1e-6)
            p.append(((2.0 * torch.acos(dot)) ** 2)[None, :])
        out["joint"] = torch.cat(p, 0)
        # --- TASK (m^2): the same displacement measured directly ------------------------------------
        # Under IM_YAW_FREE each side is expressed in its OWN heading frame, so the comparison no longer
        # asks the policy to face the clip's compass direction (see _v3_build_ref_yawfree).
        ee_ref, com_ref = self._ref_ee, self._ref_com_rel_xy
        def _tf(v):
            return v
        k_ = [((_tf(pos[b] - root) - _lerp(ee_ref[k])) ** 2).sum(0)[None, :]
              for k, b in enumerate(m.feet)]
        com_rel = com[:2] - root[:2]
        k_.append(((com_rel - _lerp(com_ref)) ** 2).sum(0)[None, :])
        k_.append(((q[m.root_height] - q_ref[m.root_height]) ** 2)[None, :])
        out["task"] = torch.cat(k_, 0)
        a = []
        fq = [quat[b] for b in self._v3_feet_q]
        tref, fref = getattr(self, "_ref_torso_q", None), getattr(self, "_ref_foot_q", [])
        for k in range(len(fq)):
            a.append(self._v2_geodesic(fq[k], fref[k], i0, i1, wf)[None, :])
        out["ang"] = torch.cat(a, 0) if a else torch.zeros(0, q.shape[1], device=q.device)
        dv = (qd - qd_ref) ** 2
        out["jointvel"] = dv[self._v3_jointvel_idx]
        tv = []
        if self.IM_V3_TASKVEL:
            assert dpos is not None, "IM_V3_TASKVEL needs the forward-mode FK derivative"
            v_root = dpos[m.root_body]
            vref = self._ref_ee_vel
            for k, b in enumerate(m.feet):
                tv.append(((_tf(dpos[b] - v_root) - _lerp(vref[k])) ** 2).sum(0)[None, :])
        out["taskvel"] = torch.cat(tv, 0) if tv else torch.zeros(0, q.shape[1], device=q.device)
        out["rootvel"] = dv[self._v3_rootlin_idx]
        out["angvel"] = dv[self._v3_angvel_idx]
        return {g: out[g] for g in GROUPS3 if g in out and out[g].shape[0]}

    def _v3_epoch_errors(self):
        """Per-component MEAN raw error since the last call, then reset. One host sync, at log time.

        Returns `{group: {component_name: mean_e}}`. The group mean follows as `sum_j w_j * mean(e_j)` because
        E_g is linear in e -- so the caller gets both from this one read.
        """
        if not self._v3_ep_n:
            return {}
        n = float(self._v3_ep_n)
        out = {}
        for g in self._v3.active:
            v = (self._v3_ep_sum[g] / n).float().cpu()
            out[g] = {nm: float(x) for nm, x in zip(self._v3.names[g], v)}
            self._v3_ep_sum[g] = None
        self._v3_ep_n = 0
        return out

    def _v3_accumulate(self, e, E):
        """Sum each component's CONTRIBUTION (w_j * e_j) and keep every E_g batch, for the calibrator.

        The contribution, not the raw error: `w_j` spans four orders of magnitude, so a share table built
        from raw `e_j` would rank components by their natural scale instead of by what they actually put into
        E_g -- which is the mistake v2's `1/var` normalization made in a different costume.
        """
        with torch.no_grad():
            for g in self._v3.active:
                c = (self._v3.w[g][:, None] * e[g]).sum(1).float().cpu()
                self._v3_acc_contrib[g] = c if self._v3_acc_contrib[g] is None \
                    else self._v3_acc_contrib[g] + c
                self._v3_acc_E[g].append(E[g].detach().float().cpu())
            self._v3_acc_n += int(E[self._v3.active[0]].numel())

    def _v3_reward(self, q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf,
                   a_mean, train_steps, dpos=None):
        """r = sum_g W_g * exp(-alpha_g * E_g) - effort, with the actor's gradient split off per group."""
        e = self._v3_components(q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf, dpos)
        r = None
        E = {}
        for g in self._v3.active:
            E[g] = self._v3.group_error(g, e[g])
            term = self._v3.group_reward(g, E[g], self._clip_of(E[g]))
            r = term if r is None else r + term
        self._v3_last_E = {g: E[g].detach() for g in self._v3.active}
        with torch.no_grad():                       # device-resident, no sync: the logger syncs and resets
            for g in self._v3.active:
                s = e[g].detach().sum(1)
                self._v3_ep_sum[g] = s if self._v3_ep_sum[g] is None else self._v3_ep_sum[g] + s
            self._v3_ep_n += int(e[self._v3.active[0]].shape[1])
        return self._effort(r, a_mean, train_steps)

    def _v2_components(self, q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf):
        """Per-component squared errors for each dimension group, in the order _v2_build named them.

        Every entry is a (k, n) tensor in that group's own units -- rad^2, m^2, (rad/s)^2, (m/s)^2 -- which
        is the whole point of grouping: v1 compared rad^2 against m^2 inside one sum and the comparison was
        meaningless. Differentiable in q/qd (SHAC/RPO pathwise): nothing here is detached.
        """
        m = self.m
        out = {}
        ang = [(q[self._v2_ang_scalars] - q_ref[self._v2_ang_scalars]) ** 2]          # (k,n) rad^2
        for (s, L) in self._v2_quat_blocks:
            dot = (q[s:s + L] * q_ref[s:s + L]).sum(0).abs().clamp(max=1.0 - 1e-6)
            ang.append(((2.0 * torch.acos(dot)) ** 2)[None, :])                        # squared geodesic
        for k, b in enumerate(self._v2_feet_q):
            ang.append(self._v2_geodesic(quat[b], self._ref_foot_q[k], i0, i1, wf)[None, :])
        out["ang"] = torch.cat(ang, 0)
        ee = [(((pos[b] - root) - _lerp(self._ref_ee[k])) ** 2).sum(0)[None, :]
              for k, b in enumerate(m.feet)]                                           # (1,n) m^2 each
        com_xy = ((com[:2] - root[:2]) - _lerp(self._ref_com_rel_xy)) ** 2
        ee.append(com_xy.sum(0)[None, :])
        ee.append(((q[m.root_height] - q_ref[m.root_height]) ** 2)[None, :])
        out["pos"] = torch.cat(ee, 0)
        dv = (qd - qd_ref) ** 2
        out["angvel"] = dv[self._v2_angvel_idx]
        out["linvel"] = dv[self._v2_linvel_idx]
        return {g: out[g] for g in GROUPS if out[g].shape[0]}

    def _v2_geodesic(self, cq, ref_q4, i0, i1, wf):
        """Squared geodesic angle (rad^2) between an FK quat (4,n) and the phase-interpolated ref (4,T)."""
        a4 = ref_q4[:, i0]; b4 = ref_q4[:, i1]
        b4 = torch.where((a4 * b4).sum(0, keepdim=True) < 0.0, -b4, b4)     # shortest-arc sign align
        rq = a4 * (1.0 - wf) + b4 * wf
        rq = rq / (rq.norm(dim=0, keepdim=True) + 1e-9)
        dot = (cq * rq).sum(0).abs().clamp(max=1.0 - 1e-6)
        return (2.0 * torch.acos(dot)) ** 2

    def _pose_term_names(self):
        """Joint name per pose TERM, in the exact order reward()/pose_error() accumulate them:
        the scalar dofs (pose_scalar_idx), then the quat blocks minus the root quat when IM_WROOT rewards
        it separately. One list serves both the lumped sum and the IM_POSE_DECOUPLE per-joint terms."""
        m = self.m
        assert m.q_joint is not None, "Morphology has no q_joint names -- rebuild it (Morphology.build)"
        names = [m.q_joint[int(i)] for i in m.pose_scalar_idx.tolist()]
        for (s, L) in m.quat_blocks:
            names.append(m.q_joint[s])
        return names

    def _joint_ranges(self):
        """Per-q travel from the dnmodel, for the variance floor. Unlimited/absent -> a full turn.
        The myoLeg envs construct the task without `model_jm`; every dof then takes the full-turn default,
        which makes the floor loose rather than wrong (a loose floor only under-weights a pinned dof)."""
        rng = {}
        for b in (self.m_jm or {}).get("bodies", []):
            jt = b.get("joint", "fixed")
            if jt == "fixed" or "coupled" in b:
                continue
            r = b.get("range")
            span = float(r[1] - r[0]) if (r and b.get("limited", True)) else 2.0 * math.pi
            for k in range({"free": 7, "ball": 4, "revolute": 1, "slide": 1}[jt]):
                rng[int(b["qadr"]) + k] = span
        return rng

    def _pose_var_scale(self):
        """(n_terms,) reference variance per POSE term, floored at (frac*range)^2. Term order == the
        reward's (pose_scalar_idx, then quat_blocks minus the separately-rewarded root quat)."""
        m, rng = self.m, self._joint_ranges()
        out = []
        for i in m.pose_scalar_idx.tolist():
            v = float(self.ref_q[:, i].var(unbiased=False))
            out.append(max(v, (self.IM_VARNORM_FLOOR * rng.get(i, 2.0 * math.pi)) ** 2))
        for (s, L) in m.quat_blocks:
            rq = self.ref_q[:, s:s + L]                       # geodesic spread about the mean rotation
            mu = rq.mean(0); mu = mu / mu.norm().clamp_min(1e-12)
            d = (rq @ mu).abs().clamp(max=1.0 - 1e-6)
            v = float(((2.0 * torch.acos(d)) ** 2).mean())    # rad^2, same units as the scalar terms
            out.append(max(v, (self.IM_VARNORM_FLOOR * math.pi) ** 2))
        t = torch.tensor(out, dtype=torch.float32, device=self.ref_q.device)
        assert t.numel() == self._n_pose_terms_reward and bool((t > 0).all()), (t.numel(), t)
        return t

    def _vel_var_scale(self):
        """(nv,) reference velocity variance per dof, floored at a fraction of the clip's own peak so a
        dof the reference holds still does not dominate. Same rationale as the pose floor."""
        v = self.ref_qd.var(dim=0, unbiased=False)
        floor = (self.IM_VARNORM_FLOOR * self.ref_qd.abs().max()) ** 2
        return v.clamp_min(floor.clamp_min(1e-9))

    def _build_pose_weights(self, spec):
        """Parse `<substring>:<multiplier>[,...]` into a per-term weight vector (unmatched terms = 1.0).

        Substring match on the joint name, case-insensitive, so `knee:2` catches knee_angle_r and _l without
        naming either. Fails loudly on a pattern that matches nothing -- a typo must not silently train the
        unweighted reward for hours."""
        names = self._pose_term_names()
        w = [1.0] * len(names)
        for item in spec.split(","):
            if not item.strip():
                continue
            pat, sep, mul = item.partition(":")
            assert sep and pat.strip(), f"DN_IM_POSE_W item must be '<joint>:<mult>', got {item!r}"
            mul = float(mul)
            assert mul > 0.0, f"pose weight must be > 0 (it scales a weighted mean), got {mul} for {pat!r}"
            pat = pat.strip().lower()
            hit = [k for k, nm in enumerate(names) if pat in nm.lower()]
            assert hit, (f"DN_IM_POSE_W pattern {pat!r} matched no tracked pose dof; "
                         f"tracked: {sorted(set(names))}")
            for k in hit:
                w[k] *= mul
        print("[imitation] pose term weights: "
              + ", ".join(f"{nm}={x:g}" for nm, x in zip(names, w) if x != 1.0)
              + f" (rest 1.0, {len(names)} terms, weight sum {sum(w):g})", flush=True)
        return torch.tensor(w, dtype=torch.float32, device=self.m.pose_scalar_idx.device)

    def frame_idx(self, phase):
        """(i0, i1, wf) GLOBAL frame indices bracketing `phase` in each env's OWN clip, plus the blend.

        The clips are concatenated along time, so `clip_start[c] + (k % clip_T[c])` addresses the whole
        corpus with one index -- which is what lets every per-frame precompute stay a single tensor and every
        `A[..., i0]` gather stay untouched from the single-clip code.

        A WHOLE clip (loop=False) never wraps: its phase is not taken mod 1 and both indices CLAMP at the last
        frame, so at or past frame T-1 the target is the last frame itself, never a blend with frame 0. The env
        truncates the episode before the phase can leave the clip (clip_end), so the clamp only absorbs float
        round-off at the final step.
        """
        cid = self._clip_of(phase)
        if not self.cyclic:                                  # open clips (the step library), clip_frame_idx
            return clip_frame_idx(phase, self.clip_start[cid], self.clip_T[cid], False)
        T = self.clip_T[cid]
        if not self.any_nonloop:
            f = (phase % 1.0) * T.to(phase.dtype)
            k = torch.floor(f).long()
            i0 = self.clip_start[cid] + (k % T)
            i1 = self.clip_start[cid] + ((k + 1) % T)
            return i0, i1, f - torch.floor(f)
        loop = self.clip_loop[cid]
        f = torch.where(loop, phase % 1.0, phase) * T.to(phase.dtype)
        k = torch.floor(f).long()
        last = T - 1
        i0 = self.clip_start[cid] + torch.where(loop, k % T, torch.minimum(k, last))
        i1 = self.clip_start[cid] + torch.where(loop, (k + 1) % T, torch.minimum(k + 1, last))
        return i0, i1, f - torch.floor(f)

    def _clip_of(self, phase):
        """Per-env clip ids, broadcast to match `phase`. A scalar/short clip_id (the single-clip case, or a
        bare ref_at before any reset) expands rather than erroring, so tools and tests need no clip bookkeeping."""
        cid = self.clip_id
        if cid.numel() == phase.shape[0]:
            return cid
        assert cid.numel() == 1 or self.n_clips == 1, (
            f"clip_id has {cid.numel()} entries for {phase.shape[0]} envs; call rsi() to assign clips")
        return cid[:1].expand(phase.shape[0]) if cid.numel() else \
            torch.zeros(phase.shape[0], dtype=torch.long, device=phase.device)

    def ref_at(self, phase):
        """Reference (q, qd) at continuous phase of each env's own clip: CYCLIC in [0,1) on a loop, clamped at the
        last frame on a whole clip, and [0,1] from the first to the last frame on an open one (self.cyclic,
        clip_frame_idx); see frame_idx. Linear interp on scalars; sign-aligned nlerp on quat blocks. Returns
        (q_ref (nq,n), (nv,n))."""
        return self._ref_at_frames(*self.frame_idx(phase))

    def _ref_at_frames(self, i0, i1, wf):
        """ref_at on frames frame_idx already bracketed (a caller that also needs the frames takes them once)."""
        w = wf.unsqueeze(0)                                  # (1,n)
        q0 = self.ref_q[i0].t(); q1 = self.ref_q[i1].t()     # (nq,n)
        qd0 = self.ref_qd[i0].t(); qd1 = self.ref_qd[i1].t()
        q = q0 * (1.0 - w) + q1 * w
        qd = qd0 * (1.0 - w) + qd1 * w
        for (s, L) in self.m.quat_blocks:
            a = q0[s:s + L]; b = q1[s:s + L]
            b = torch.where((a * b).sum(0, keepdim=True) < 0.0, -b, b)   # shortest-arc sign align
            blend = a * (1.0 - w) + b * w
            q[s:s + L] = blend / (blend.norm(dim=0, keepdim=True) + 1e-9)
        return q, qd

    def rsi(self, n, rng, stochastic):
        """Reference-state-init: phi ~ U[0,1) (a whole clip: U[0, phase_max], see set_control_dt) then
        (q0,qd0) ON the clip (+ optional reset noise, quat
        blocks renormalized). Draws from the PASSED (shared env) generator in a fixed order -- the env
        MUST have already consumed its own _start_state draws before calling this (RNG-stream parity)."""
        # MULTI-CLIP: pick each env's clip first, then a phase within it. Drawn from the SAME shared
        # generator in a fixed order, so the RNG-stream parity contract above still holds -- a single-clip
        # run draws nothing extra (the branch is skipped), keeping its stream bit-identical.
        # RETURNED, not stored: reset() is called for a SUBSET of envs (`env_ids`), so writing clip_id
        # wholesale here replaced all n_env entries with just that subset -- caught by _clip_of's own assert
        # ("clip_id has 14 entries for 2048 envs"). The env scatters it into clip_id[env_ids], exactly as it
        # already does for phase.
        # DN_CLIP_ONLY restricts the draw to a subset (comma-separated indices into the corpus list).
        # A multi-clip EVAL that samples uniformly reports the average over 115 different motions, which is not
        # a number anything can be concluded from -- "did it learn to walk at 0.5 m/s" needs the 0.5 m/s clip.
        # Training leaves it unset and draws from the whole corpus.
        if getattr(self, "clip_mix", None) is not None:
            # CURRICULUM OVER THE RSI POOL. `clip_mix = (n_first, p)`: clips [0, n_first) are the STARTING
            # pool and [n_first, n_clips) the FINAL one, and `p` is the probability of drawing from the
            # final pool. The env advances p from 0 to 1 on a schedule declared in the config, so the
            # whole thing reproduces from config + seed -- which is the line between a curriculum and a
            # warm start (see `every-knob-must-survive-a-writeup`).
            #
            # TWO DRAWS, not one, and only on this branch: the uniform picks the pool and the randint
            # picks within it. Gated so a run without a mix takes the original single-draw path and stays
            # bit-identical.
            n_first, p = self.clip_mix
            assert 0 < n_first < self.n_clips, (n_first, self.n_clips)
            use_final = torch.rand(n, generator=rng, device=self.device) < float(p)
            lo = torch.randint(n_first, (n,), generator=rng, device=self.device)
            hi = n_first + torch.randint(self.n_clips - n_first, (n,), generator=rng, device=self.device)
            cid = torch.where(use_final, hi, lo)
        elif self._clip_only is not None:
            sel = torch.randint(len(self._clip_only), (n,), generator=rng, device=self.device)
            cid = self._clip_only[sel]
        elif self.n_clips > 1:
            cid = torch.randint(self.n_clips, (n,), generator=rng, device=self.device)
        else:
            cid = torch.zeros(n, dtype=torch.long, device=self.device)
        self._rsi_clip_id = cid
        assert not (getattr(self, "RSI_STANCE", False) and self.n_clips > 1), (
            "RSI_STANCE indexes frames and turns them into a phase by dividing by ONE clip's length; that is "
            "meaningless across a concatenated corpus. Port it to per-clip stance frames before combining.")
        if getattr(self, "RSI_STANCE", False):   # running: sample only stance phases (avoid mid-flight RSI)
            sel = torch.randint(len(self._stance_frames), (n,), generator=rng, device=self.device)
            phi = self._stance_frames[sel].float() / self.ref_T
        else:
            phi = torch.rand(n, generator=rng, device=self.device)
            if self.any_nonloop:
                # WHOLE CLIP: the same single draw, scaled into [0, phase_max] so the start keeps
                # RSI_END_MARGIN control steps before the clip end (set_control_dt). A loop clip's cap is
                # exactly 1.0, so its draw is unchanged in a mixed corpus.
                assert self._rsi_phase_max is not None, (
                    "a whole clip (loop=False) needs the control dt for its RSI range; the env must call "
                    "ImitationTask.set_control_dt before the first reset")
                phi = phi * self._rsi_phase_max[cid]
            if self.RSI_WINDOW is not None:
                assert self.n_clips == 1 and self.any_nonloop, "DN_RSI_WINDOW: one whole clip only"
                t0_, t1_, pw_ = self.RSI_WINDOW
                assert t1_ < self.ref_secs, (t1_, self.ref_secs)
                use_ = torch.rand(n, generator=rng, device=self.device) < pw_
                u_ = torch.rand(n, generator=rng, device=self.device)
                phw_ = torch.minimum((t0_ + u_ * (t1_ - t0_)) / self.ref_secs, self._rsi_phase_max[cid])
                phi = torch.where(use_, phw_, phi)
        prev, self.clip_id = self.clip_id, cid      # ref_at must read the clips just drawn, not the stored ones
        try:
            q0, qd0 = self.ref_at(phi)
        finally:
            self.clip_id = prev
        # DN_RSI_NO_NOISE: skip the Gaussian reset noise so q0 sits EXACTLY on the clip. The 0.02-rad
        # per-DOF noise looks tiny at the root but COMPOUNDS up the spine chain to ~15 cm at the head, so a
        # ghost-overlay eval must disable it for frame-0 to coincide with the reference (RNG-stream parity
        # is irrelevant in eval). Still draws the randn so the shared-rng stream advances identically.
        # RSI reset noise: a SMALL Gaussian perturbation so the value fn / policy don't overfit to the exact
        # clip frames. A little is enough -- the rollout diverges from the clip anyway, we only need "not
        # bit-identical". The old 0.02 rad compounded up the spine/neck to a ~10 cm head offset at reset
        # (visible in the ghost overlay); default reduced to 0.005 (~0.3 deg/joint -> ~2 cm head), runtime-
        # configurable via DN_RSI_NOISE. The FREE BASE (root pos q[0:3]+quat q[3:7], vel qd[0:6]) is
        # skipped (a root tilt levers the whole body; the qk-drop reset excludes it too). DN_RSI_NO_NOISE
        # forces 0 (exact-on-clip, for ghost overlays).
        rsi_sd = 0.0 if os.environ.get("DN_RSI_NO_NOISE") else 0.005
        if stochastic and rsi_sd > 0.0:
            nq0 = rsi_sd * torch.randn(self.m.nq, n, generator=rng, device=self.device)
            nqd0 = (2.5 * rsi_sd) * torch.randn(self.m.nv, n, generator=rng, device=self.device)
            nq0[:7] = 0.0
            nqd0[:6] = 0.0
            q0 = q0 + nq0
            qd0 = qd0 + nqd0
            for (s, L) in self.m.quat_blocks:
                q0[s:s + L] = q0[s:s + L] / (q0[s:s + L].norm(dim=0, keepdim=True) + 1e-9)
        return q0, qd0, phi, cid

    def pose_error(self, q, q_ref, w=None, scale=None):
        """Lumped squared pose error. `w` (per-term, from _build_pose_weights) re-weights the sum for the
        REWARD; callers that define a THRESHOLD (desync ET, DiffMimic snap drift) pass nothing, so their
        metric stays the plain sum. w=None keeps the original op order (bit-parity)."""
        idx = self.m.pose_scalar_idx
        sq = (q[idx] - q_ref[idx]) ** 2
        k = idx.numel()
        if scale is not None:                       # per-joint variance normalization (dimensionless)
            sq = sq / scale[:k].unsqueeze(1)
        if w is None:
            e_pose = sq.sum(0)
        else:
            assert w.numel() >= k, (w.numel(), k)
            e_pose = (w[:k].unsqueeze(1) * sq).sum(0)
        j = idx.numel()                                                     # next weight slot = first quat term
        for (s, L) in self.m.quat_blocks:
            dot = (q[s:s + L] * q_ref[s:s + L]).sum(0).abs()
            term = (1.0 - dot.clamp(max=1.0))                           # legacy (1-|dot|); bit-parity
            if scale is not None:
                term = term / scale[j]
            e_pose = e_pose + (term if w is None else w[j] * term)
            j += 1
        if w is not None:
            assert j == w.numel(), (j, w.numel())                           # term order must match the weights
        return e_pose

    def advance_phase(self, phase, dt_ctrl):
        """Advance phase one control step. Returns (new_phase, wrapped). The env stores prev_phase=phase
        and self.phase=new_phase; reward/desync use the NEW phase (scores q_{t+1} vs ref(phi_{t+1})).

        The `% 1.0` LOOPS the clip: at the wrap the tracking target jumps from ref(1-eps) back to ref(0).
        TRAINING INVARIANT: a clip that wraps MUST therefore be a LOOP ref (start pose ~= end pose) made by
        tools/reference/make_loopable_ref.py -- otherwise the target teleports here and the walk dies at the
        first seam. All env defaults + training runs use data/reference/cmu/<clip>_loop_<model>_ref.npz.
        A WHOLE clip (`loop=False` in its npz) is the other answer to the same seam: its phase is NOT wrapped
        (so `wrapped` is False for it), and the env ends the episode at the clip's last frame as a truncation
        (clip_end). See docs/training/concepts/loopable-refs.md."""
        secs = self.clip_secs[self._clip_of(phase)] if self.n_clips > 1 else self.ref_secs
        if not self.any_nonloop:
            new_phase = (phase + dt_ctrl / secs) % 1.0
            wrapped = new_phase < phase                      # crossed the clip seam (closed on a _loop_ ref)
            return new_phase, wrapped
        adv = phase + dt_ctrl / secs
        new_phase = torch.where(self.clip_loop[self._clip_of(phase)], adv % 1.0, adv)
        wrapped = new_phase < phase                          # only a loop clip's phase can decrease
        return new_phase, wrapped

    # A whole clip ends when one more control step would carry the phase past its last frame. Float32 phase
    # round-off is ~5e-4 frames per ulp on a 7840-frame clip; this tolerance keeps an exactly representable
    # final frame from ending the episode one step early, and frame_idx's clamp absorbs the residual overshoot.
    _CLIP_END_TOL_FRAMES = 1e-3

    def set_control_dt(self, dt_ctrl):
        """Bind the env's control step. A whole clip's RSI range and its end are counted in control steps.

        Per clip: the latest start frame that still leaves RSI_END_MARGIN whole control steps before the
        clip-end truncation is f_max = (T - 1) - margin * df, with df = dt_ctrl / ref_dt reference frames per
        control step, i.e. phase_max = f_max / T (phase = frame / T, as on a loop). Started at f_max, an episode
        reaches the last frame after exactly `margin` steps and is truncated there. A loop clip's cap is 1.0.
        """
        assert dt_ctrl > 0.0, dt_ctrl
        self.dt_ctrl = float(dt_ctrl)
        if not self.any_nonloop:
            return
        df = self.dt_ctrl / self.ref_dt
        T = self.clip_T.to(torch.float64)
        f_max = (T - 1.0) - self.RSI_END_MARGIN * df
        short = [(self.clip_paths[c], int(self.clip_T[c])) for c in range(self.n_clips)
                 if not bool(self.clip_loop[c]) and float(f_max[c]) < 0.0]
        assert not short, (
            f"whole clips shorter than DN_RSI_END_MARGIN={self.RSI_END_MARGIN} control steps "
            f"({df:.4g} frames each): {short}")
        self._rsi_phase_max = torch.where(self.clip_loop, torch.ones_like(T), f_max / T).to(torch.float32)

    def _rsi_start_frames(self):
        """(n_clips,) float: the frames rsi() can start on in each clip, clip_T times the whole-clip cap
        (DN_CLIP_DRAW=frame weights the clip draw by it)."""
        T = self.clip_T.to(torch.float32)
        if not self.any_nonloop:
            return T
        assert self._rsi_phase_max is not None, (
            "a whole clip (loop=False) needs the control dt for its RSI range; the env must call "
            "ImitationTask.set_control_dt before the first reset")
        return T * self._rsi_phase_max

    def clip_end(self, phase, dt_ctrl):
        """(n,) bool: the env tracks a WHOLE clip and its next control step would pass the clip's last frame.

        Called on the POST-step phase, after this step's reward scored a target inside the clip. The env ends
        those episodes as a TRUNCATION (episode_end, the flag SAPO bootstraps V(s') on, like its time limit),
        not as a fall: the policy did nothing wrong, the reference simply has no frame beyond this one.
        Always False on a loop clip. Pure tensor ops, no host sync."""
        cid = self._clip_of(phase)
        T = self.clip_T[cid].to(phase.dtype)
        df = dt_ctrl / self.ref_dt
        return ~self.clip_loop[cid] & (phase * T + df > T - 1.0 + self._CLIP_END_TOL_FRAMES)

    def desync_mask(self, q, phase, height, train_steps=0):
        """Imitation desync mask (pose OR root-height deviation). The env applies `& ~wrapped`, the
        `not eval_mode` gate, and ORs it into its own (model-specific) fall gate. When ET_ANNEAL, the
        thresholds tighten early and grow to IM_ET_* over ET_ANNEAL_STEPS (env passes its step counter)."""
        if self.IM_MIMIC:   # MuscleMimic's deviation terminations, on what reward() measured this step
            return self.mimic_failed()
        et_pose, et_h = self.IM_ET_POSE, self.IM_ET_H
        q_ref, _ = self.ref_at(phase)
        pose_err = self.pose_error(q, q_ref)
        pose_desync = pose_err > et_pose
        height_desync = (height - q_ref[self.m.root_height]).abs() > et_h
        # TRUNK ET (opt-in): geodesic trunk-vs-ref deviation, cached by reward() so it costs no extra FK.
        # ORed into every return below -- with IM_ET_EE set this function returns on the EE branch, so a
        # trunk check placed only at the end would be dead code (as pose_desync already is in that config).
        torso_desync = torch.zeros_like(height_desync)
        return pose_desync | height_desync | torso_desync

    # ------------------------------------------------------------------ MuscleMimic's MDP (DN_IM_MIMIC=1)
    # MimicReward with MuscleMimic's full-body weights (w_sum) and kernels (w_exp): fullbody/conf_fullbody.yaml and
    # musclemimic/core/reward/trajectory_based.py, use_mean_exp_reward=False, i.e. exp(-w_exp * mean squared error).
    # rvel's w_sum applies to its angular and to its linear half separately, as there. No effort term (the config's
    # action_rate_coeff and activation_energy_coeff are 0).
    MM_TERMS = (("qpos", 0.1, 10.0), ("qvel", 0.1, 2.0), ("root_pos", 0.1, 10.0), ("root_vel", 0.1, 10.0),
                ("rpos", 0.6, 100.0), ("rquat", 0.01, 10.0), ("rvel_rot", 0.1, 0.1), ("rvel_lin", 0.1, 0.1))
    MM_ET = (1.0, 1.0, 1.0)            # MeanRelativeSiteDeviationWithRoot: mean site (m), root position (m), root angle (rad)
    MM_LOOKAHEAD, MM_STRIDE = 5, 20    # GoalTrajMimic: n_step_lookahead, n_step_stride (frames; 0.2 s at 100 Hz)
    MM_CHUNK = 32768                   # reference frames per FK pass at build time (the corpus is ~5e5 frames)

    def _mimic_build(self):
        from diffneusim.model.monitor import _quat_rotate
        assert abs(self.ref_dt - 0.01) < 1e-9, (
            f"MuscleMimic's goal strides 20 frames = 0.2 s at its 100 Hz; this corpus has dt {self.ref_dt}")
        # DN_MM_ET="site,root,angle" (m, m, rad; inf = that check off) overrides MM_ET, e.g. to score a checkpoint under
        # the MuscleMimic paper's Table 2 rule "0.5,0.5,inf" (opt-in; unset = MM_ET, the code's training thresholds)
        et = os.environ.get("DN_MM_ET")
        if et is not None:
            self.MM_ET = tuple(float(x) for x in et.split(","))
            assert len(self.MM_ET) == 3 and min(self.MM_ET) > 0.0, f"DN_MM_ET={et!r} needs three positive thresholds"
        path = str(_ROOT / "data/reference/musclemimic/myofullbody_mimic_sites.json")
        spec = json.loads(pathlib.Path(path).read_text())["sites"]
        names = [b["name"] for b in self.monitor.bodies]
        last = {n: i for i, n in enumerate(names)}      # a split stack's LAST body = the frame after all of its joints
        self.mm_site_names = [s["site"] for s in spec]
        assert self.mm_site_names[0] == "pelvis_mimic", "the first site is MuscleMimic's main (root-relative) site"
        self._mm_body = [last[s["body"]] for s in spec]
        dev = self.device
        self._mm_spos = torch.tensor([s["pos"] for s in spec], dtype=torch.float32, device=dev).t()[:, :, None]    # (3,S,1)
        self._mm_squat = torch.tensor([s["quat"] for s in spec], dtype=torch.float32, device=dev).t()[:, :, None]  # (4,S,1)
        free = [i for i, b in enumerate(self.monitor.bodies) if b.get("joint") in ("free", "freejoint")]
        assert len(free) == 1, free
        fb = self._mm_root_body = free[0]
        qa, va = int(self.monitor.bodies[fb]["qadr"]), int(self.monitor.bodies[fb]["vadr"])
        self._mm_root_va = va
        quat_dims = {i for (s, L) in self.m.quat_blocks for i in range(s, s + L)}
        self._mm_q_scalar = torch.tensor([i for i in range(self.m.nq) if i not in quat_dims], dtype=torch.long, device=dev)
        self._mm_qd_rest = torch.tensor([i for i in range(self.m.nv) if not va <= i < va + 6], dtype=torch.long, device=dev)
        self._mm_tw_bodies = sorted(set(self._mm_body) | {fb})
        self.mm_max_step_reward = float(sum(w for _, w, _ in self.MM_TERMS))
        # per-frame reference quantities, in FK chunks over the concatenated corpus
        out = {k: [] for k in ("rpos", "rrot", "ang", "lin", "root_p", "root_q", "root_vw")}
        with torch.no_grad():
            for a in range(0, self.ref_T_total, self.MM_CHUNK):
                Q = self.ref_q[a:a + self.MM_CHUNK].t().contiguous()
                QD = self.ref_qd[a:a + self.MM_CHUNK].t().contiguous()
                pos, quat = self.monitor.body_poses(Q)
                tw = self.monitor.body_twists_from_poses(pos, quat, Q, QD, self._mm_tw_bodies)
                rpos, rrot, ang, lin = self._mm_sites(pos, quat, tw)
                for k, v in (("rpos", rpos), ("rrot", rrot), ("ang", ang), ("lin", lin), ("root_p", pos[fb]),
                             ("root_q", quat[fb]), ("root_vw", _quat_rotate(quat[fb], QD[va + 3:va + 6]))):
                    out[k].append(v)
        self._mm_ref = {k: torch.cat(v, -1).contiguous() for k, v in out.items()}       # (..., T_total)
        # GoalTrajMimic's concise lookahead reads, per frame: the site rpos (world frame), the root position and the
        # free joint's qvel in MuJoCo's convention [v world, w body]
        R = self._mm_ref
        self._mm_goal_rpos = R["rpos"].permute(2, 0, 1).reshape(self.ref_T_total, -1).contiguous()    # (T, 3(S-1))
        self._mm_goal_root_p = R["root_p"].t().contiguous()                                            # (T, 3)
        self._mm_goal_root_qvel = torch.cat([R["root_vw"], self.ref_qd[:, va:va + 3].t()], 0).t().contiguous()  # (T, 6)
        self._mm_goal_steps = torch.arange(1, self.MM_LOOKAHEAD, device=dev) * self.MM_STRIDE                # (L-1,) frames ahead
        print(f"[imitation] MuscleMimic MDP: {len(spec)} mimic sites, max step reward {self.mm_max_step_reward:.2f}, "
              f"goal dim {self.mimic_goal_dim()}", flush=True)

    def _mm_sites(self, pos, quat, tw):
        """MuscleMimic's calculate_relative_site_quantities on our bodies, quirks included (loco_mujoco/core/utils/math.py):
        rpos = p_s - p_main in the WORLD frame; rrot = log(R_main^T R_s); rvel = [R_rel^T w_s - w_main, R_main (v_main - v_s)]
        with R_rel = R_main^T R_s and every velocity a world one (MuscleMimic's linear part applies R_main, not its
        transpose). Returns four (S-1, 3, n). The sites are stacked along a second axis and every quaternion op runs ONCE
        on (k, S*n): one dispatch per op instead of one per site (the hot reward path is launch-bound)."""
        from diffneusim.model.monitor import _quat_mul, _quat_rotate
        B = self._mm_body
        S = len(B)
        n = pos[B[0]].shape[-1]
        pb = torch.stack([pos[b] for b in B], 1)                 # (3,S,n)
        qb = torch.stack([quat[b] for b in B], 1)                # (4,S,n)
        vb = torch.stack([tw[b][0] for b in B], 1)
        W = torch.stack([tw[b][1] for b in B], 1)

        def flat(x):
            return x.reshape(x.shape[0], -1)
        off = _quat_rotate(flat(qb), flat(self._mm_spos.expand(3, S, n))).reshape(3, S, n)
        P = pb + off
        Qs = _quat_mul(flat(qb), flat(self._mm_squat.expand(4, S, n))).reshape(4, S, n)
        V = vb + torch.cross(W, off, dim=0)
        q0 = Qs[:, :1].expand(4, S - 1, n)
        qrel = _quat_mul(flat(_tq_conj(q0)), flat(Qs[:, 1:]))                                  # (4,(S-1)n)
        rpos = P[:, 1:] - P[:, :1]
        rrot = _tq_log(qrel).reshape(3, S - 1, n)
        ang = _quat_rotate(_tq_conj(qrel), flat(W[:, 1:])).reshape(3, S - 1, n) - W[:, :1]
        lin = _quat_rotate(flat(q0), flat(V[:, :1] - V[:, 1:])).reshape(3, S - 1, n)
        return tuple(x.permute(1, 0, 2) for x in (rpos, rrot, ang, lin))

    def _mimic_reward(self, q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf):
        """MimicReward (see MM_TERMS) at the post-step state, differentiable in q and qd. Caches the three deviation
        measures mimic_failed() terminates on."""
        core = self._mimic_core
        if self._mm_compile and torch.is_grad_enabled() and (q.requires_grad or qd.requires_grad):
            key = (int(q.shape[1]), q.dtype, q.device.type)
            core = self._mm_compiled.get(key)
            if core is None:
                core = self._mm_compiled[key] = torch.compile(self._mimic_core, fullgraph=True, dynamic=False)
        r, e, d_rpos, root_p_ref, root_q_ref = core(q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf)
        fb = self._mm_root_body
        with torch.no_grad():
            self._mm_last = (d_rpos.norm(dim=1).mean(0), (pos[fb] - root_p_ref).norm(dim=0), _tq_angle(quat[fb], root_q_ref))
            self._mm_last_terms = {name: torch.exp(-k * e[name]).detach() for name, _, k in self.MM_TERMS}
        return r

    def _mimic_core(self, q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf):
        """The differentiable part of _mimic_reward: (r, the eight errors by term, d_rpos, and the root position and
        orientation targets the deviation measures read). Runs eager, or compiled under DN_MIMIC_COMPILE=1, where
        the twists are traced inline (their own compiled callable is not nested in this trace)."""
        from diffneusim.model.monitor import _quat_rotate
        R = self._mm_ref

        def lerp(A):
            return A[..., i0] * (1.0 - wf) + A[..., i1] * wf
        fb, va = self._mm_root_body, self._mm_root_va
        # qpos: every scalar coordinate (root xyz, hinges) squared, mean; plus the mean geodesic angle of the quaternions
        e_qpos = ((q[self._mm_q_scalar] - q_ref[self._mm_q_scalar]) ** 2).mean(0)
        e_qpos = e_qpos + torch.stack([_tq_angle(q[s:s + L], q_ref[s:s + L]) for (s, L) in self.m.quat_blocks], 0).mean(0)
        # qvel: the free joint in MuJoCo's [v world, w body] convention, then every other dof rate
        root_q_ref = lerp(R["root_q"])
        root_q_ref = root_q_ref / root_q_ref.norm(dim=0, keepdim=True)
        v_w = _quat_rotate(quat[fb], qd[va + 3:va + 6])
        qv = torch.cat([v_w, qd[va:va + 3], qd[self._mm_qd_rest]], 0)
        qv_ref = torch.cat([lerp(R["root_vw"]), qd_ref[va:va + 3], qd_ref[self._mm_qd_rest]], 0)
        e_qvel = ((qv - qv_ref) ** 2).mean(0)
        root_p_ref = lerp(R["root_p"])
        e_root_pos = ((pos[fb] - root_p_ref) ** 2).mean(0)
        # root_vel: [R^T v world, w body] = the free joint's own [v body, w body]
        e_root_vel = ((qd[va:va + 6] - qd_ref[va:va + 6]) ** 2).mean(0)
        twists = (self.monitor._body_twists_from_poses_eager if self._mm_compile else self.monitor.body_twists_from_poses)
        tw = twists(pos, quat, q, qd, self._mm_tw_bodies)
        rpos, rrot, ang, lin = self._mm_sites(pos, quat, tw)
        d_rpos = rpos - lerp(R["rpos"])
        e = {"qpos": e_qpos, "qvel": e_qvel, "root_pos": e_root_pos, "root_vel": e_root_vel,
             "rpos": (d_rpos ** 2).mean((0, 1)), "rquat": ((rrot - lerp(R["rrot"])) ** 2).mean((0, 1)),
             "rvel_rot": ((ang - lerp(R["ang"])) ** 2).mean((0, 1)), "rvel_lin": ((lin - lerp(R["lin"])) ** 2).mean((0, 1))}
        r = sum(w * torch.exp(-k * e[name]) for name, w, k in self.MM_TERMS)
        return r, e, d_rpos, root_p_ref, root_q_ref

    def mimic_failed(self):
        """(n,) bool: MuscleMimic's MeanRelativeSiteDeviationWithRoot on the state reward() just scored."""
        assert getattr(self, "_mm_last", None) is not None, "mimic_failed reads what reward() measured; call reward first"
        site, root, ang = self._mm_last
        t_site, t_root, t_ang = self.MM_ET
        return (site > t_site) | (root > t_root) | (ang > t_ang)

    def mimic_goal_dim(self):
        n = self._mm_goal_rpos.shape[1]
        return n + (self.MM_LOOKAHEAD - 1) * (3 + 6 + n) + 1

    def mimic_goal_obs(self, phase):
        """GoalTrajMimic's concise lookahead (use_concise_lookahead, enable_motion_phase), (n, mimic_goal_dim()): the
        reference site rpos at the current frame, then for 4 frames 0.2 s apart (clamped at the clip end) the root
        position and root-qvel deltas from the current frame and that frame's site rpos, then the motion phase. Frames
        are ROUNDED from the phase: control and reference share the 100 Hz clock, so a floor would lag one frame on
        float round-off."""
        cid = self._clip_of(phase)
        T = self.clip_T[cid]
        k = torch.clamp(torch.round(phase * T.to(phase.dtype)).long(), min=torch.zeros_like(T), max=T - 1)
        f = self.clip_start[cid] + k
        end = self.clip_start[cid] + T - 1
        G, RP, RV = self._mm_goal_rpos, self._mm_goal_root_p, self._mm_goal_root_qvel
        # the lookahead frames as one (n, L-1) index: each block is [RP[g] - RP[f], RV[g] - RV[f], G[g]] for g = frame j,
        # laid out j-major exactly as a loop over j would concatenate them (gathers and one subtraction each: exact)
        g = torch.minimum(f[:, None] + self._mm_goal_steps, end[:, None])
        look = torch.cat([RP[g] - RP[f][:, None], RV[g] - RV[f][:, None], G[g]], -1).reshape(f.shape[0], -1)
        return torch.cat([G[f], look, (k.to(phase.dtype) / T.to(phase.dtype)).unsqueeze(-1)], -1)

    def phase_obs(self, phase):
        """The opt-in DeepMimic phase clock (sin,cos of 2*pi*phi), or None when disabled."""
        return None
        ph = (2.0 * 3.141592653589793) * phase
        return torch.cat([torch.sin(ph)[:, None], torch.cos(ph)[:, None]], dim=1)

    def cond_obs(self, n):
        """Per-env task conditioning (v_fwd, cadence) of the clip that env is tracking, normalised, or None.

        This is what makes a multi-clip policy a CONTROLLER rather than an averager: without it the policy
        sees the same observation for a slow walk and a run and can only learn their mean. With it, the two
        scalars say which locomotion is being asked for, and at eval they can be set to ask for a speed the
        corpus never contained exactly."""
        return None
        cid = self.clip_id if self.clip_id.numel() == n else self.clip_id[:1].expand(n)
        raw = torch.stack([self.clip_vfwd[cid], self.clip_cadence[cid]], dim=1)      # (n,2)
        return (raw - self.cond_mean) / self.cond_std

    def _effort(self, r, a_mean, train_steps):
        """The effort price, shared by every reward version. DN_IM_ACT_PEN_VOL > 0 prices it in the TASKWALK
        currency instead -- the volume-weighted L1 mean sum V_i a_i / sum V_i, V_i = F_max_i l_opt_i (task_walk_reward's
        `_muscle_mass` up to a constant) -- and REPLACES the L2 forms; else MEAN replaces the sum form, as before."""
        r = r + self.IM_ACT_PEN * (a_mean ** 2).t().sum(dim=1)
        return r

    def act_pen_scale(self, train_steps):
        """Anneal factor for the mean-form effort price (1.0 when no anneal is configured)."""
        return 1.0
        return min(1.0, max(0, int(train_steps)) / self.IM_ACT_PEN_ANNEAL_STEPS)

    def reward(self, q, qd, a_mean, phase, prev_phase, h_prev, x_prev, upright, dt_ctrl,
               train_steps=0, foot_grf_z=None, foot_contact_f=None, q_prev=None):
        """DeepMimic tracking reward: w_p*r_pose + w_v*r_speed_track + w_e*r_endeff + w_c*r_com - act cost, each
        r_* = exp(-alpha*sq_err). Feet (root-relative) + COM via differentiable FK; COM tracks world-z
        height only. Optional upright/anti-sink/task terms (default off). Differentiable in q,qd (SHAC/RPO
        pathwise) -- do NOT detach/clone the inputs. Mirrors the mixin op-for-op (addition order).
        DN_IM_RECON=mvae returns MuscleVAE's reconstruction objective instead (`_recon_reward`; needs q_prev)."""
        if self.IM_RECON:
            return self._recon_reward(q, q_prev, a_mean, phase, prev_phase, dt_ctrl, train_steps)
        m = self.m
        if self.IM_MIMIC:   # MuscleMimic's MimicReward: its own return path, reading none of the DeepMimic errors below
            i0, i1, wf = self.frame_idx(phase)
            q_ref, qd_ref = self._ref_at_frames(i0, i1, wf)
            pos, quat, _com = self.monitor.body_poses_subset(q, self._fk_bodies, self._fk_need_com)
            return self._mimic_reward(q, qd, q_ref, qd_ref, pos, quat, i0, i1, wf)
        q_ref, qd_ref = self.ref_at(phase)                             # (nq,n), (nv,n)
        e_pose = self.pose_error(q, q_ref, w=self._pose_w, scale=self._pose_scale)   # w/scale None => raw
        sq_vel = (qd - qd_ref) ** 2
        e_vel = sq_vel.sum(0)
        # differentiable FK (current state only), REDUCED to the frames this reward config reads:
        # welded subtrees are pre-composed and the COM is regrouped by composite body -- same values and
        # same gradient as the full 156-body walk, ~7x fewer kernel launches (the training bottleneck).
        pos, quat, com = self.monitor.body_poses_subset(q, self._fk_bodies, self._fk_need_com)
        n = q.shape[1]
        # reference FK targets: gather+lerp the per-frame precompute by phase (no second 156-body FK). Same
        # phase indexing as ref_at (cyclic linear interp), but on the precomputed world-pose targets.
        i0, i1, wf = self.frame_idx(phase)          # clip-aware GLOBAL indices; see frame_idx
        def _lerp(A):   # A:(...,T) -> (...,n): gather frames i0,i1 on the last axis and linearly blend
            return A[..., i0] * (1.0 - wf) + A[..., i1] * wf
        root = pos[m.root_body]                                        # (3,n)
        ee_rel_r = [_lerp(e) for e in self._ref_ee]                    # per foot, root-relative (3,n)
        ee_errs = torch.stack([(((pos[b] - root) - ee_rel_r[k]) ** 2).sum(0)
                               for k, b in enumerate(m.feet)], 0)      # (n_ee, n) per-EE squared error
        e_ee = ee_errs.sum(0)                                          # reward term: sum over EEs (unchanged)

        wc = self.IM_WC                 # drop the inaccurate absolute-height COM target
        com_z_r = _lerp(self._ref_com_z)                          # (n,)
        e_com = (com[2] - com_z_r) ** 2                           # height component only (world z-up)
        r_pose = torch.exp(-self.IM_AP * e_pose)                  # lumped exp-of-sum (coupled; bit-parity default)
        r = (self.IM_WP * r_pose
             + self.IM_WV * torch.exp(-self.IM_AV * e_vel)
             + self.IM_WE * torch.exp(-self.IM_AE * e_ee))
        r = r + wc * torch.exp(-self.IM_AC * e_com)
        return self._effort(r, a_mean, train_steps)

    def _recon_reward(self, q, q_prev, a_mean, phase, prev_phase, dt_ctrl, train_steps):
        """r = 1 - pose_err / 20 - effort: MuscleVAE's per-step reconstruction loss (mvae_recon.py) on the post-step state against
        ref(phi_{t+1}), its velocities a backward difference over this control step as their `resample` takes them.

        THE FORM. Their policy minimises sum_t 0.95^t (pose_err_t + beta KL_t + l1 |a|_1 + l2 |a|^2) through a world model; SAPO
        maximises sum_t gamma^t (r_t - beta' KL_t) through the engine, so r_t = -pose_err_t / 20 - effort / 20 hands the actor
        their loss's gradient, scaled by 1/20, which Adam does not see (the KL weight and the effort prices then carry the same
        1/20: beta' = beta / 20, DN_IM_ACT_PEN(_L1) = -l2 / 20, -l1 / 20). The constant 1 is the zeroth-order term of
        their own reward of this error, exp(-pose_err / 20) (`cal_rwd`): it changes no gradient inside a window, and it keeps a
        surviving step worth more than termination wherever pose_err < 20 (lumb3ne's own readout tracks at 2.3 on walk1 and 4.1
        on run1 per 20 Hz step; the reference against itself lagged 0.5 s reads 7 and 12). Linear, not exp: their loss does not
        saturate, and 1 - x / 20 is within 3% of exp(-x / 20) below x = 5.

        q_prev is the pre-step state IN THE GRAPH (the env's q before this step's substeps): a detached previous sample would
        over-count the velocity terms' gradient under BPTT (docs/logs/bug-grad-audits.md 2026-09-28). The EE desync ET keeps
        its input, from the same FK."""
        assert q_prev is not None and prev_phase is not None, "DN_IM_RECON needs the env's pre-step q and phase"
        m = self.m
        pos, quat, _ = self.monitor.body_poses_subset(q, self._fk_bodies, False)
        pos0, quat0, _ = self.monitor.body_poses_subset(q_prev, self._rc_idx, False)
        P, Q = _R.com_poses(pos, quat, self._rc_idx, self._rc_com)
        P0, Q0 = _R.com_poses(pos0, quat0, self._rc_idx, self._rc_com)
        i0, i1, wf = self.frame_idx(phase)
        j0, j1, wg = self.frame_idx(prev_phase)
        A, A0 = self._ref_rc_P, self._ref_rc_Q
        Pr = A[..., i0] * (1.0 - wf) + A[..., i1] * wf
        Pr0 = A[..., j0] * (1.0 - wg) + A[..., j1] * wg
        Qr, Qr0 = _R.nlerp(A0[..., i0], A0[..., i1], wf), _R.nlerp(A0[..., j0], A0[..., j1], wg)
        t = _R.l1_terms(_R.features(P, Q, P0, Q0, dt_ctrl), _R.features(Pr, Qr, Pr0, Qr0, dt_ctrl), dt_ctrl)
        L = _R.weighted(t)
        with torch.no_grad():   # per-term means for the training log, summed on the device (pop_recon_stats reads them)
            s = torch.stack([(_R.MVAE_WEIGHT[k] * t[k]).mean() for k in _R.TERMS] + [L.mean()])
            self._rc_sum = s if self._rc_sum is None else self._rc_sum + s
            self._rc_n += 1
        return self._effort(1.0 - L / _R.MVAE_RWD_SCALE, a_mean, train_steps)

    def head_height_error(self, q, phase):
        """|head height - the reference's| per env (n,): MuscleVAE's termination quantity (muscle_env.py cal_done: the head body's
        world height against the target frame's), on the head's centre of mass as their state's body position. No gradient."""
        h = self._head_body
        pos, quat, _ = self.monitor.body_poses_subset(q, [h], False)
        z = (pos[h] + _R._qrot(quat[h], self._head_com.to(q.dtype).expand(3, q.shape[1])))[2]
        i0, i1, wf = self.frame_idx(phase)
        return (z - (self._ref_head_z[i0] * (1.0 - wf) + self._ref_head_z[i1] * wf)).abs()

    def pop_recon_stats(self):
        """Mean weighted pose_err terms (pos, rot, vel, avel, height, up_dir) and their sum per env-step since the last call,
        then reset (one host read per call)."""
        n = max(self._rc_n, 1)
        v = (self._rc_sum / n).tolist() if self._rc_sum is not None else [0.0] * (len(_R.TERMS) + 1)
        self._rc_sum, self._rc_n = None, 0
        return dict(zip(list(_R.TERMS) + ["L"], v))

    def _v2_reward(self, q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf,
                   a_mean, train_steps):
        """r = sum_g W_g * exp(-alpha_g * E_g) - effort,  E_g = sum_j c_j * e_j / s_j   (#44).

        The effort penalty is carried over UNCHANGED from v1: it is not a tracking term, it has no
        reference to be dimensionless against, and its mean form is already model-size invariant.
        """
        e = self._v2_components(q, q_ref, qd, qd_ref, pos, quat, com, root, _lerp, i0, i1, wf)
        E, r = {}, None
        for g in self._v2.active:
            E[g] = self._v2.group_error(g, e[g])
            term = self._v2.W[g] * torch.exp(-self._v2.alpha(g) * E[g])
            r = term if r is None else r + term
        with torch.no_grad():   # adaptation rides along with the rollout, no separate diagnostic pass
            self._v2.observe({g: e[g].detach() for g in self._v2.active},
                             {g: E[g].detach() for g in self._v2.active})
            self._v2_last_E = {g: E[g].detach() for g in self._v2.active}
        return self._effort(r, a_mean, train_steps)
