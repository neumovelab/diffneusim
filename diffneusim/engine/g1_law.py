"""The Unitree G1 soft law in MuJoCo's native layout, batch-first: the law's layout (LawMap: joint, actuator and body order, ranges)
and its backends, the f64 CPU law (CpuLaw, values only) and the GPU law (GpuLaw: the production engine, its tape and adjoint), with the
quaternion helpers they use. Moved here from the learn layer's G1 tracking env in the engine split, unchanged.
  qpos [n, 36] = root position, root quaternion (w x y z), the 29 joints; qvel [n, 35] = root linear velocity (world), root angular
  velocity (body), the 29 joint rates; warm [n, 35] the solver's warm start; ctrl [n, 29] the position actuators' setpoints."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # the package directory
ANCHOR = "torso_link"   # the COM-DR anchor body (the tracking task's anchor too)
LAW = ROOT / "models" / "derived" / "unitree_g1_soft_law.json"
DNMODEL = ROOT / "models" / "unitree_g1.dnmodel"
NQ, NV, NU = 36, 35, 29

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
    # no host constant: a tensor built from host data is a host-to-device copy, which CUDA graph capture forbids
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def qrot(q, v):
    u, w = q[..., 1:], q[..., :1]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def qrot_inv(q, v):
    return qrot(qconj(q), v)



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



# ---------------------------------------------------------------------------------------------- backends
class CpuLaw:
    """The f64 CPU law (soft_capi), values only; the Mac's reference backend for the env's tests."""

    def __init__(self, bodies, law_path=None):
        from diffneusim.engine import soft_capi  # noqa: E402
        soft_capi.build()
        self.soft = soft_capi.Soft(law_path) if law_path else soft_capi.Soft()
        self.bodies = np.asarray(bodies, np.int32)
        self.anchor_body = [i for i, b in enumerate(self.soft.L["bodies"]) if b["name"].removeprefix("robot/") == ANCHOR]
        assert len(self.anchor_body) == 1, self.anchor_body
        self.anchor_body = self.anchor_body[0]
        self.anchor_ipos_offset = None

    def set_anchor_ipos_offset(self, off):
        """COMDR: the anchor body's (ANCHOR, torso_link) ipos += off[i] for world i of every later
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

    def __init__(self, n, bodies, slots=1, tape=False, device="cuda", com_dr=False, law_path=None):
        from diffneusim.engine import soft_engine as SE  # noqa: E402
        self.SE = SE
        self.com_dr = bool(com_dr)                    # COMDR: the deck-only macro build
        # law_path: the G1's law file (None: the production law); another one differs from it in its contact pairs only (load_ext)
        self.ext, self.soft = SE.load_ext(True, comdr=self.com_dr, law_path=law_path)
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
        # the adjoint's per-world aflags (bit 0 kShellBadRecord: some substep's tape record overflowed, its VJP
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
