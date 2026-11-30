"""Unitree G1 one-clip tracking on the D16 soft law (line 23, docs/training/campaigns/g1/seconds.md; the design's G1 trainer port).

Physics is the production law (models/derived/unitree_g1_soft_law.json) in MuJoCo's native layout, batch-first:
  qpos [n, 36] = root position, root quaternion (w x y z), the 29 joints; qvel [n, 35] = root linear velocity (world), root angular
  velocity (body), the 29 joint rates; warm [n, 35] the solver's warm start; ctrl [n, 29] the position actuators' setpoints in the
  law's ACTUATOR order (LawMap.ctrl permutes from the joint order). The law's joint order is the dnmodel's actuator order (asserted).
Backends share one signature (tools/d16/soft_capi.py Soft.control_step_batch):
  CpuLaw   the f64 CPU law (soft_capi), for the Mac's tests; values only
  GpuLaw   the production GPU extension (tools/d16_binding/soft_engine.py's ext), with one output / tape / foot-friction slot per
           window step, so that step k's adjoint reads step k's own buffers (the reading of the extension, 11-10: the adjoint reads only
           what it is passed, except the foot friction, which SoftEngine keeps global). Host-side only: no kernel is touched.
The env (G1SoftTrack) is the same for both arms:
  action     residual PD: setpoint = q_ref(t + 1) + half_range * a, clamped to the joint range (InstantMimic's
             _apply_action_ref_kernel, with the next reference frame as NablaMimic's residual recipe)
  reward     InstantMimic's body-state power sum (envs/tracking/reward_kernels.py, base.yaml weights): E = 100 e_pos + 5 e_rot +
             0.1 e_lin + 0.1 e_ang, each a mean over the tracked bodies and 3 components of the squared world-frame error (rotation:
             the axis-angle of the quaternion difference), r = 1 / (1 + E). Deviation (labelled): their simulated linear velocity is
             MuJoCo's cvel (at the root subtree's COM); here both sim and reference use the body origin's world velocity
  terminate  BeyondMimic's G1 terms (mjlab 15ebce88 tracking_env_cfg.py / config/g1/env_cfgs.py): anchor (torso_link) height
             error > 0.25 m, anchor projected-gravity z error > 0.8, any end effector's height error > 0.25 m; plus, in training
             only and when enabled, InstantMimic's early termination (reward < 0.15 for 4 consecutive steps)
  observe    obs_phc below: InstantMimic's feature set (snu_imitation/observation_runtime.py, future_observation_kernels.py
             phc_v6: joint state; the bodies' heading-frame position, 6D rotation, linear and angular velocity; per future body
             the 24 features diff pos / diff rot 6D / diff lin vel / diff ang vel / local ref pos / local ref rot 6D; the previous
             action). Representation differences (labelled): joint angles raw (theirs 6D), body positions root-relative with the root
             height apart (theirs relative to the root's ground point), velocities unscaled (theirs x 0.1; the standardiser absorbs
             a scale), the 14 tracked bodies
  reset      the reference state at a frame, masked (torch.where; no host sync), warm start zeroed (mj_resetData)
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
LAW = ROOT / "models" / "derived" / "unitree_g1_soft_law.json"
DNMODEL = ROOT / "models" / "unitree_g1.dnmodel"
NQ, NV, NU = 36, 35, 29
CONTROL_DT = 0.02
TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link",
           "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
           "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")     # mjlab's G1 motion body_names
ANCHOR = "torso_link"
EE = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
TERM_ANCHOR_Z, TERM_ANCHOR_ORI, TERM_EE_Z = 0.25, 0.8, 0.25
REW_W = dict(pos=100.0, rot=5.0, lin=0.1, ang=0.1)           # InstantMimic humanoid/imitation/base.yaml reward.tracking.weights
ET_REWARD, ET_STEPS = 0.15, 4                                  # its termination.early (type reward)


def _load_json_c(path):
    t = pathlib.Path(path).read_text()
    return json.loads("\n".join(l for l in t[t.index("{"):].splitlines() if not l.lstrip().startswith("//")))


# ---------------------------------------------------------------------------------------------- quaternions (w x y z), batch-last
def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    # no host constant: a tensor built from host data is a host-to-device copy, which CUDA graph capture forbids (W1's G4, 11-10)
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def qrot(q, v):
    u, w = q[..., 1:], q[..., :1]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def qrot_inv(q, v):
    return qrot(qconj(q), v)


def quat_axis_angle(q, eps=1e-8):
    """The rotation vector of unit quaternions (shortest rotation), differentiable at 0."""
    q = torch.where(q[..., :1] < 0, -q, q)
    s = q[..., 1:].norm(dim=-1, keepdim=True)
    ang = 2.0 * torch.atan2(s, q[..., :1])
    scale = torch.where(s > eps, ang / s.clamp_min(eps), 2.0 + 0.0 * s)
    return q[..., 1:] * scale


def quat_mat6(q):
    """The first two columns of the rotation matrix, [..., 6]."""
    o = torch.ones_like(q[..., :1])                             # the unit axes on the device (no host constant: capturable)
    z = torch.zeros_like(o)
    ex = qrot(q, torch.cat([o, z, z], -1))
    ey = qrot(q, torch.cat([z, o, z], -1))
    return torch.cat([ex, ey], -1)


def yaw_quat(q):
    """The heading of q as a rotation about world z: the yaw of its x axis, atan2(R10, R00) (PHC's calc_heading, mjlab's yaw_quat);
    undefined when the x axis is vertical."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = torch.zeros_like(w)
    return torch.stack([torch.cos(0.5 * yaw), zero, zero, torch.sin(0.5 * yaw)], -1)


# ---------------------------------------------------------------------------------------------- the law's layout
class LawMap:
    def __init__(self, law_path=LAW, dnmodel_path=DNMODEL, device="cpu"):
        L = json.loads(pathlib.Path(law_path).read_text())
        jm = _load_json_c(dnmodel_path)
        self.L = L
        assert L["nq"] == NQ and L["nv"] == NV and len(L["actuators"]) == NU
        self.joints = [j["name"] for j in L["joints"]]
        assert all(j["dof"] == 6 + i and j["qadr"] == 7 + i for i, j in enumerate(L["joints"])), "joint i at qpos 7+i / qvel 6+i"
        assert self.joints == [a["joint"] for a in jm["actuators"]], "the law's joint order is not the dnmodel's actuator order"
        act_of_dof = {a["dof"]: a["index"] for a in L["actuators"]}
        assert sorted(act_of_dof.values()) == list(range(NU)) and sorted(act_of_dof) == list(range(6, 6 + NU))
        joint_of_act = [None] * NU
        for d, k in act_of_dof.items():
            joint_of_act[k] = d - 6
        self.joint_of_act = torch.tensor(joint_of_act, dtype=torch.long, device=device)   # ctrl[:, k] = sp[:, joint_of_act[k]]
        self.act_of_joint = torch.tensor([act_of_dof[6 + i] for i in range(NU)], dtype=torch.long, device=device)
        rng = torch.tensor([j["range"] for j in L["joints"]], dtype=torch.float64, device=device)
        assert all(j["limited"] for j in L["joints"])
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        self.half_range = 0.5 * (self.hi - self.lo)
        self.body = {b["name"].removeprefix("robot/"): i for i, b in enumerate(L["bodies"])}
        self.nb = len(L["bodies"])
        assert len(L["train_foot_friction"]) == 1, L["train_foot_friction"]
        self.train_foot_friction = float(L["train_foot_friction"][0])

    def ids(self, names):
        return [self.body[n] for n in names]

    def ctrl(self, sp):
        """[n, 29] joint order -> [n, 29] the law's actuator order (a gather: differentiable)."""
        return sp.index_select(1, self.joint_of_act)

    def to_joint_order(self, u_act):
        return u_act.index_select(1, self.act_of_joint)


# ---------------------------------------------------------------------------------------------- the reference
class Motion:
    """A 50 Hz motion file of tools/g1_lafan1_convert.py's format (mjlab's keys; bodies in MuJoCo order without the world, which is
    the dnmodel's body order) mapped onto the law's body indices."""

    def __init__(self, npz_path, lawmap, device="cpu", dtype=torch.float64, dnmodel_path=DNMODEL):
        d = np.load(npz_path, allow_pickle=False)
        assert int(d["fps"][0]) == 50, d["fps"]
        jm = _load_json_c(dnmodel_path)
        jnames = [b["name"] for b in jm["bodies"]]
        T, nbj = d["body_pos_w"].shape[:2]
        assert nbj == len(jnames), (nbj, len(jnames))
        idx = [lawmap.body[n] for n in jnames]
        self.T = T
        t = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=dtype, device=device)  # noqa: E731
        self.joint_pos, self.joint_vel = t(d["joint_pos"]), t(d["joint_vel"])
        assert self.joint_pos.shape == (T, NU)
        full = lambda a, w: torch.zeros(T, lawmap.nb, w, dtype=dtype, device=device).index_copy_(1, torch.tensor(idx, device=device), t(a))  # noqa: E731
        self.bpos, self.bquat = full(d["body_pos_w"], 3), full(d["body_quat_w"], 4)
        self.bvel, self.bang = full(d["body_lin_vel_w"], 3), full(d["body_ang_vel_w"], 3)
        self.bquat[:, : min(idx)] = torch.tensor([1.0, 0, 0, 0], dtype=dtype, device=device)   # world / terrain rows: identity
        self.pelvis = lawmap.body["pelvis"]
        assert self.pelvis == 2

    def state(self, f):
        """The reference's law state at frames f [n] (long): qpos [n, 36], qvel [n, 35] (root angular velocity in the body frame)."""
        p, q = self.bpos[f, self.pelvis], self.bquat[f, self.pelvis]
        v, w = self.bvel[f, self.pelvis], self.bang[f, self.pelvis]
        qpos = torch.cat([p, q, self.joint_pos[f]], -1)
        qvel = torch.cat([v, qrot_inv(q, w), self.joint_vel[f]], -1)
        return qpos, qvel


# ---------------------------------------------------------------------------------------------- backends
class CpuLaw:
    """The f64 CPU law (soft_capi), values only; the Mac's reference backend for the env's tests."""

    def __init__(self, bodies, law_path=None):
        # (3a) was: sys.path.insert(0, str(ROOT / "tools" / "d16"))
        from diffneusim.engine import soft_capi  # noqa: E402
        soft_capi.build()
        self.soft = soft_capi.Soft(law_path) if law_path else soft_capi.Soft()
        self.bodies = np.asarray(bodies, np.int32)
        self.anchor_body = [i for i, b in enumerate(self.soft.L["bodies"]) if b["name"].removeprefix("robot/") == ANCHOR]
        assert len(self.anchor_body) == 1, self.anchor_body
        self.anchor_body = self.anchor_body[0]
        self.anchor_ipos_offset = None

    def set_anchor_ipos_offset(self, off):
        """COMDR (tools/g1_seconds/COMDR_DESIGN.md): the anchor body's (ANCHOR, torso_link) ipos += off[i] for world i of every later
        step, set once after construction; off [n, 3] (m) in any float dtype / device, or None: nominal. Zeros go through the offset
        path (the macro-on-at-zero gate). Mass, inertia, iquat and the invweight0-derived constants stay nominal."""
        if off is None:
            self.soft.set_anchor_ipos_offset(0, None)
            self.anchor_ipos_offset = None
            return
        assert off.dim() == 2 and off.shape[1] == 3, tuple(off.shape)
        self.soft.set_anchor_ipos_offset(self.anchor_body, off.detach().cpu().double().numpy())
        self.anchor_ipos_offset = off.detach().clone()

    def step(self, slot, qpos, qvel, warm, ctrl, foot):
        o = self.soft.control_step_batch(qpos.detach().cpu().double().numpy(), qvel.detach().cpu().double().numpy(),
                                         warm.detach().cpu().double().numpy(), ctrl.detach().cpu().double().numpy(),
                                         foot.detach().cpu().double().numpy(), bodies=self.bodies)
        dev, dt = qpos.device, qpos.dtype
        return {k: torch.as_tensor(o[k], dtype=dt, device=dev) for k in ("qpos", "qvel", "warm", "xpos", "xquat", "xvel", "xangvel")}

    def frames(self, qpos, qvel):
        o = self.soft.body_frames(qpos.detach().cpu().double().numpy(), qvel.detach().cpu().double().numpy(), self.bodies)
        return {k: torch.as_tensor(o[k], dtype=qpos.dtype, device=qpos.device) for k in o}


class GpuLaw:
    """The production GPU extension with per-slot buffers (one slot per window step; slots=1 for values-only rollouts). Every buffer
    is allocated here once, so step() and adjoint() only launch (graph-capturable). Outputs are views of slot buffers: a caller that
    keeps them past the slot's next use clones them."""

    def __init__(self, n, bodies, slots=1, tape=False, device="cuda", com_dr=False):
        # (3a) was: sys.path.insert(0, str(ROOT / "tools" / "d16_binding"))
        from diffneusim.engine import soft_engine as SE  # noqa: E402
        self.SE = SE
        self.com_dr = bool(com_dr)                    # COMDR (tools/g1_seconds/COMDR_DESIGN.md): the deck-only macro build
        self.ext, self.soft = SE.load_ext(True, comdr=self.com_dr)
        self.n, self.slots, self.taped = int(n), int(slots), bool(tape)
        K = int(self.ext.tail()[0])
        cc = tuple(torch.cuda.get_device_capability(torch.device(device)))
        self.parts = SE.TA if (n > K and cc not in SE.ROWS_ARCHS) else SE.ROWS     # SoftEngine's production dispatch
        f = lambda *s: torch.zeros(*s, dtype=torch.float32, device=device)  # noqa: E731
        i = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        hw, tw = int(self.ext.hand_words()), int(self.ext.tape_words())
        self.bodies = torch.as_tensor(np.asarray(bodies, np.int32), device=device)
        nbt = len(self.bodies)
        self.w = dict(hand=f(n, hw), nefc=i(n), a_adv=f(n, NV), qfrc_c=f(0), LH=f(0), LQ=f(0), zone=i(0), niter=i(n), kflags=i(n),
                      nls=i(n), nfact=i(n), cycles=i(n, dt=torch.int64), flags=i(n), stats=i(n, SE.NSUB, 6), order=i(n), nbig=i(1))
        S = self.slots
        self.o = dict(oq=f(S, n, NQ), ov=f(S, n, NV), ow=f(S, n, NV), sq=f(n, NQ), sv=f(n, NV), sw=f(n, NV),
                      xpos=f(S, n, nbt, 3), xquat=f(S, n, nbt, 4), xvel=f(S, n, nbt, 3), xangvel=f(S, n, nbt, 3))
        self.tape = f(S, n, SE.NSUB, tw) if tape else f(0)
        self.foot = torch.zeros(S, n, dtype=torch.float64, device=device)
        self.adj = dict(q_bar=f(n, NV), v_bar=f(n, NV), u_bar=f(n, NU), aflags=i(n)) if tape else None
        self.empty = f(0)
        # the fix (c), 11-11: the adjoint's per-world aflags (bit 0 kShellBadRecord: some substep's tape record overflowed, its VJP
        # the identity of the forward's hold; bit 8 kRowsNoContact) accumulated ON THE DEVICE after every adjoint call (static tensors:
        # capture-safe); read_aflags() returns and zeroes them, one host read per update, outside the clock
        self.aflag_bad = torch.zeros((), dtype=torch.long, device=device)
        self.aflag_or = torch.zeros((), dtype=torch.int32, device=device)
        ab = [i for i, b in enumerate(self.soft.L["bodies"]) if b["name"].removeprefix("robot/") == ANCHOR]
        assert len(ab) == 1, ab
        self.anchor_body = ab[0]
        self.anchor_ipos_offset = None
        # the worlds' anchor CoM offsets [n, 3], one static tensor (written in place: capture-safe), passed to every step and adjoint
        self.ipo = f(n, 3) if self.com_dr else None

    def set_anchor_ipos_offset(self, off):
        """COMDR: the anchor body's (ANCHOR) ipos += off[i] for world i of every later step and adjoint, set once after
        construction; off [n, 3] (m), or None: nominal. A law built without com_dr=True refuses a nonzero offset."""
        if off is None:
            if self.com_dr:
                self.ipo.zero_()
            self.anchor_ipos_offset = None
            return
        assert off.dim() == 2 and tuple(off.shape) == (self.n, 3), tuple(off.shape)
        if not self.com_dr:
            assert not bool((off != 0).any()), "a nonzero anchor CoM offset on a law built without com_dr=True (the COMDR build)"
            self.anchor_ipos_offset = off.detach().clone()
            return
        self.ipo.copy_(off.detach().to(self.ipo.dtype))
        self.anchor_ipos_offset = off.detach().clone()

    def step(self, slot, qpos, qvel, warm, ctrl, foot):
        o, w = self.o, self.w
        tape = self.tape[slot] if self.taped else self.empty
        self.ext.control_step(qpos, qvel, warm, ctrl, foot, o["oq"][slot], o["ov"][slot], o["ow"][slot], o["sq"], o["sv"], o["sw"],
                              w["hand"], w["nefc"], w["a_adv"], w["qfrc_c"], w["LH"], w["LQ"], w["zone"], w["niter"], w["kflags"],
                              w["nls"], w["nfact"], w["cycles"], w["flags"], w["stats"], self.bodies, o["xpos"][slot],
                              o["xquat"][slot], o["xvel"][slot], o["xangvel"][slot], w["order"], w["nbig"], tape, self.SE.NSUB,
                              self.parts, *((self.ipo, self.anchor_body) if self.com_dr else ()))
        if self.taped:
            self.foot[slot].copy_(foot)                              # the adjoint reads the forward's friction in f64
        return dict(qpos=o["oq"][slot], qvel=o["ov"][slot], warm=o["ow"][slot], xpos=o["xpos"][slot], xquat=o["xquat"][slot],
                    xvel=o["xvel"][slot], xangvel=o["xangvel"][slot])

    def adjoint(self, slot, wq, wv, xpos_bar=None, xrot_bar=None, vb_bar=None, wb_bar=None):
        """Step `slot`'s VJP: wq, wv [n, 35] (the output q's cotangent in its tangent), the output frames' cotangents [n, 32, 3]
        (world frame, every law body). Returns views of shared buffers (q_bar [n, 35] tangent, v_bar, u_bar [n, 29] actuator
        order, aflags): clone before the next adjoint."""
        assert self.taped, "GpuLaw(tape=True) first"
        a, e = self.adj, self.empty
        self.ext.adjoint(self.tape[slot], self.o["oq"][slot], self.o["ov"][slot], wq, wv, self.foot[slot],
                         e if xpos_bar is None else xpos_bar, e if xrot_bar is None else xrot_bar, e if vb_bar is None else vb_bar,
                         e if wb_bar is None else wb_bar, a["q_bar"], a["v_bar"], a["u_bar"], a["aflags"], e, self.SE.NSUB,
                         *((self.ipo, self.anchor_body) if self.com_dr else ()))
        return a

    def frames(self, qpos, qvel):
        """The tracked bodies' frames and world velocities at given states (no step), into buffers of their own."""
        if not hasattr(self, "_fr"):
            f = lambda *s: torch.zeros(*s, dtype=torch.float32, device=qpos.device)  # noqa: E731
            nbt = len(self.bodies)
            self._fr = dict(xpos=f(self.n, nbt, 3), xquat=f(self.n, nbt, 4), xvel=f(self.n, nbt, 3), xangvel=f(self.n, nbt, 3))
        r = self._fr
        self.ext.frames(qpos, qvel, self.bodies, r["xpos"], r["xquat"], r["xvel"], r["xangvel"])
        return dict(r)

    def note_aflags(self):
        """After an adjoint call: the worlds with kShellBadRecord counted and every aflags bit OR-ed, in place on the device."""
        af = self.adj["aflags"]
        self.aflag_bad += ((af & 1) != 0).sum()
        bits = torch.stack([((af >> b) & 1).amax() << b for b in range(16)]).sum().to(self.aflag_or.dtype)
        self.aflag_or.copy_(self.aflag_or | bits)

    def read_aflags(self):
        """(world-steps with kShellBadRecord, the OR of the aflags bits) since the last read; a host read, then both zeroed."""
        v = (int(self.aflag_bad), int(self.aflag_or))
        self.aflag_bad.zero_()
        self.aflag_or.zero_()
        return v

    def flags(self):
        """The OR of every world's flag word since the last zero_flags (a host sync: read once per iteration)."""
        return int(np.bitwise_or.reduce(self.w["flags"].cpu().numpy()))

    def zero_flags(self):
        self.w["flags"].zero_()


# ---------------------------------------------------------------------------------------------- the task
def obs_phc(lm, tracked, xpos, xquat, xvel, xang, qpos, qvel, a_prev, ref):
    """PHC-style observation in the sim root's heading frame H (yaw of the pelvis):
      self: root height; tracked bodies' positions relative to the root, 6D rotations, linear and angular velocities (all in H);
            joint positions and velocities
      task: the next reference frame's tracked bodies: positions relative to the sim root, position errors, 6D of the reference
            rotations and of the rotation errors, linear and angular velocity errors (all in H)
      the previous action"""
    root_p, root_q = xpos[:, :1], xquat[:, :1]                 # tracked[0] is the pelvis
    H = yaw_quat(root_q).expand_as(xquat)
    rel = lambda v: qrot_inv(H, v)  # noqa: E731
    n = xpos.shape[0]
    rp, rq, rv, rw = ref
    self_obs = [qpos[:, 2:3], rel(xpos - root_p).reshape(n, -1), quat_mat6(qmul(qconj(H), xquat)).reshape(n, -1),
                rel(xvel).reshape(n, -1), rel(xang).reshape(n, -1), qpos[:, 7:], qvel[:, 6:]]
    task_obs = [rel(rp - root_p).reshape(n, -1), rel(rp - xpos).reshape(n, -1), quat_mat6(qmul(qconj(H), rq)).reshape(n, -1),
                quat_mat6(qmul(qconj(H), qmul(qmul(rq, qconj(xquat)), H))).reshape(n, -1), rel(rv - xvel).reshape(n, -1),
                rel(rw - xang).reshape(n, -1)]
    return torch.cat(self_obs + task_obs + [a_prev], -1)


class G1SoftTrack:
    """One clip, n worlds. State lives here; the arms drive step() (values) or their own differentiable wrapper over the same parts."""

    def __init__(self, backend, motion, lawmap, n, foot_friction=None, early_termination=True, device="cpu", dtype=torch.float64):
        self.be, self.m, self.lm, self.n = backend, motion, lawmap, int(n)
        self.dev, self.dt = device, dtype
        self.tr = lawmap.ids(TRACKED)
        assert list(np.asarray(backend.bodies.cpu() if torch.is_tensor(backend.bodies) else backend.bodies)) == self.tr, \
            "the backend's frame bodies must be TRACKED in order"
        self.i_anchor, self.i_ee = TRACKED.index(ANCHOR), [TRACKED.index(e) for e in EE]
        # index and constant tensors on the device: a Python list index or a host constant inside step() is a host-to-device
        # copy, which CUDA graph capture forbids (W1's G4 failed on it, 11-10)
        self.tr_t = torch.tensor(self.tr, dtype=torch.long, device=device)
        self.i_ee_t = torch.tensor(self.i_ee, dtype=torch.long, device=device)
        self.g_down = torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=device)
        self.early = bool(early_termination)
        # in the engine's dtype: the GPU forward takes its friction in f32 (GpuLaw keeps the adjoint's f64 copy per slot)
        self.foot = torch.full((n,), lawmap.train_foot_friction if foot_friction is None else float(foot_friction), dtype=dtype,
                               device=device)
        z = lambda *s, dt=dtype: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.qpos, self.qvel, self.warm = z(n, NQ), z(n, NV), z(n, NV)
        self.t = torch.zeros(n, dtype=torch.long, device=device)
        self.a_prev = z(n, NU)
        self.et_timer = torch.zeros(n, dtype=torch.long, device=device)
        self.half = lawmap.half_range.to(device=device, dtype=dtype)
        self.lo, self.hi = lawmap.lo.to(device=device, dtype=dtype), lawmap.hi.to(device=device, dtype=dtype)
        self.frames = None

    # -- reference at frames f
    def ref(self, f):
        tr = self.tr_t
        return (self.m.bpos[f][:, tr], self.m.bquat[f][:, tr], self.m.bvel[f][:, tr], self.m.bang[f][:, tr])

    def reset(self, mask, frames, q_noise=None, qd_noise=None):
        """Worlds under `mask` [n] bool start at the reference state of `frames` [n] (+ joint noise); others are untouched."""
        qp, qv = self.m.state(frames)
        if q_noise is not None:
            qp = torch.cat([qp[:, :7], qp[:, 7:] + q_noise], -1)
        if qd_noise is not None:
            qv = torch.cat([qv[:, :6], qv[:, 6:] + qd_noise], -1)
        mk = mask.view(-1, 1)
        self.qpos = torch.where(mk, qp.to(self.dt), self.qpos)
        self.qvel = torch.where(mk, qv.to(self.dt), self.qvel)
        self.warm = torch.where(mk, torch.zeros_like(self.warm), self.warm)
        self.a_prev = torch.where(mk, torch.zeros_like(self.a_prev), self.a_prev)
        self.t = torch.where(mask, frames, self.t)
        self.et_timer = torch.where(mask, torch.zeros_like(self.et_timer), self.et_timer)
        self.frames = None

    def setpoint(self, a):
        """Residual PD: q_ref(t + 1) + half_range * a, clamped to the joint range."""
        t1 = (self.t + 1).clamp_max(self.m.T - 1)
        return torch.minimum(torch.maximum(self.m.joint_pos[t1].to(self.dt) + self.half * a, self.lo), self.hi)

    def reward(self, fr, f):
        rp, rq, rv, rw = self.ref(f)
        nb3 = 3.0 * len(self.tr)
        e_pos = (fr["xpos"] - rp).square().sum((1, 2)) / nb3
        e_rot = quat_axis_angle(qmul(fr["xquat"], qconj(rq))).square().sum((1, 2)) / nb3
        e_lin = (fr["xvel"] - rv).square().sum((1, 2)) / nb3
        e_ang = (fr["xangvel"] - rw).square().sum((1, 2)) / nb3
        E = REW_W["pos"] * e_pos + REW_W["rot"] * e_rot + REW_W["lin"] * e_lin + REW_W["ang"] * e_ang
        return (1.0 / (1.0 + E)).clamp_min(1e-6), dict(e_pos=e_pos, e_rot=e_rot, e_lin=e_lin, e_ang=e_ang)

    def fails(self, fr, f):
        """BeyondMimic's G1 terminations at frames f: (anchor height, anchor orientation, end-effector height) masks [n]."""
        rp, rq, _, _ = self.ref(f)
        ia = self.i_anchor
        g = self.g_down.to(fr["xpos"].dtype)
        az = (fr["xpos"][:, ia, 2] - rp[:, ia, 2]).abs() > TERM_ANCHOR_Z
        gs, gr = qrot_inv(fr["xquat"][:, ia], g.expand(self.n, 3)), qrot_inv(rq[:, ia], g.expand(self.n, 3))
        ao = (gr[:, 2] - gs[:, 2]).abs() > TERM_ANCHOR_ORI
        ee = (fr["xpos"][:, self.i_ee_t, 2] - rp[:, self.i_ee_t, 2]).abs().gt(TERM_EE_Z).any(1)
        return az, ao, ee

    def step(self, a, slot=0):
        """One control step under action a [n, 29] (joint order, values only). Returns (obs-ready frames, reward, terminated,
        time_out, info); the state advances to t + 1. Worlds stay where they are: the caller resets under a mask."""
        ctrl = self.lm.ctrl(self.setpoint(a))
        o = self.be.step(slot, self.qpos, self.qvel, self.warm, ctrl.to(self.qpos.dtype), self.foot)
        self.t = (self.t + 1).clamp_max(self.m.T - 1)
        fr = {k: o[k] for k in ("xpos", "xquat", "xvel", "xangvel")}
        r, terms = self.reward(fr, self.t)
        az, ao, ee = self.fails(fr, self.t)
        term = az | ao | ee
        if self.early:
            self.et_timer = torch.where(r < ET_REWARD, self.et_timer + 1, torch.zeros_like(self.et_timer))
            term = term | (self.et_timer >= ET_STEPS)
        time_out = self.t >= self.m.T - 1
        nonfinite = ~torch.isfinite(o["qpos"]).all(1) | ~torch.isfinite(o["qvel"]).all(1)
        # copies, not the backend's slot buffers: a state that aliased them would be the next step's input AND output buffer
        self.qpos, self.qvel, self.warm = o["qpos"].clone(), o["qvel"].clone(), o["warm"].clone()
        self.a_prev = a
        self.frames = fr
        return fr, r, term | nonfinite, time_out, dict(anchor_z=az, anchor_ori=ao, ee_z=ee, nonfinite=nonfinite, **terms)

    def observe(self):
        fr = self.frames if self.frames is not None else self.be.frames(self.qpos, self.qvel)
        t1 = (self.t + 1).clamp_max(self.m.T - 1)
        return obs_phc(self.lm, self.tr, fr["xpos"], fr["xquat"], fr["xvel"], fr["xangvel"], self.qpos, self.qvel, self.a_prev,
                       self.ref(t1))
