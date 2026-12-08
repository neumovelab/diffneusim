"""The differentiable G1 control step: one torch.autograd.Function over g1_soft_env's backends.

Forward: the law's control step (values, and on the GPU the step's own tape slot). Backward: the step's VJP with the cotangents of
the next state AND of the tracked bodies' frames, so a reward computed on the engine's frames needs no FK of its own.

Conventions (soft_capi.py; core/soft/adj/out_adj.h; the reading of the extension):
  state tangent   [root world translation 3, root body-frame rotation d 3, joints 29]: dquat = 0.5 quat (x) (0, d)
                  raw qpos cotangent g -> tangent: g_d = 0.5 Im(conj(quat) (x) g) (the transpose of that map)
                  tangent cotangent -> raw: g = 2 quat (x) (0, g_d) (zero along quat: no radial component)
  frame rotation  the adjoint's xrot_bar is the cotangent of a world-frame rotation theta: dq_b = 0.5 (0, theta) (x) q_b, so a raw
                  quaternion cotangent g maps to g_theta = 0.5 Im(g (x) conj(q_b))
  ctrl            the law's actuator order (g1_soft_env.LawMap.ctrl gathers it from the joint order, autograd carries the rest)
  constants       the warm start and the foot friction (no gradient), as the binding's adjoint
Backends: GpuLaw (production, per-slot tapes) and CpuJacLaw (the f64 CPU law's full step Jacobian from its batched JVP, small n:
the reference for the tests and for the GPU gate).
"""
from __future__ import annotations

import numpy as np
import torch

from diffneusim.engine import g1_law as G   # the G1 law (the step, its law and this module are the engine's)


def _qm(a, b):
    return G.qmul(a, b)


def quat_cot_raw_to_tangent(q, g):
    """[n, 4] quaternion and its raw cotangent -> the body-frame rotation's cotangent [n, 3]."""
    return 0.5 * _qm(G.qconj(q), g)[..., 1:]


def quat_cot_tangent_to_raw(q, gd):
    z = torch.zeros_like(gd[..., :1])
    return 2.0 * _qm(q, torch.cat([z, gd], -1))


def frame_quat_cot_to_theta(q, g):
    """Raw cotangents of world-frame body quaternions [..., 4] -> world rotation cotangents [..., 3]."""
    return 0.5 * _qm(g, G.qconj(q))[..., 1:]


def qpos_cot_to_tangent(qpos, g):
    """Raw qpos cotangent [n, 36] -> tangent cotangent [n, 35]."""
    return torch.cat([g[:, :3], quat_cot_raw_to_tangent(qpos[:, 3:7], g[:, 3:7]), g[:, 7:]], -1)


def tangent_cot_to_qpos(qpos, gt):
    """Tangent cotangent [n, 35] -> raw qpos cotangent [n, 36] (zero along the root quaternion)."""
    return torch.cat([gt[:, :3], quat_cot_tangent_to_raw(qpos[:, 3:7], gt[:, 3:6]), gt[:, 6:]], -1)


class CpuJacLaw:
    """The f64 CPU law with each step's full Jacobian (99 input directions: the state tangent, the velocities, the actuators;
    outputs: the next state's tangent at the output qpos, its velocities, and the tracked frames with raw quaternions), built from
    the batched JVP, 4 directions per call. For tests and the GPU gate at small n only."""

    def __init__(self, bodies, slots=1, law_path=None):
        self.cpu = G.CpuLaw(bodies, law_path=law_path)   # law_path: the G1's law file (None: the production law)
        self.soft, self.bodies = self.cpu.soft, self.cpu.bodies
        self.J = [None] * slots

    def set_anchor_ipos_offset(self, off):
        """COMDR: CpuLaw.set_anchor_ipos_offset on the shared CPU model (the JVP batch reads it as the step does)"""
        self.cpu.set_anchor_ipos_offset(off)

    @property
    def anchor_ipos_offset(self):
        return self.cpu.anchor_ipos_offset

    def step(self, slot, qpos, qvel, warm, ctrl, foot):
        S = self.soft
        q, v, w, c = (x.detach().cpu().double().numpy() for x in (qpos, qvel, warm, ctrl))
        f = foot.detach().cpu().double().numpy()
        n, nv, nu, nb = q.shape[0], G.NV, G.NU, len(self.bodies)
        D = 2 * nv + nu
        eye = np.eye(D)
        cols = []
        for k in range(0, D, 4):
            d = eye[k:k + 4]
            nd = d.shape[0]
            vq = np.broadcast_to(d[:, :nv], (n, nd, nv)).copy()
            vv = np.broadcast_to(d[:, nv:2 * nv], (n, nd, nv)).copy()
            vu = np.broadcast_to(d[:, 2 * nv:], (n, nd, nu)).copy()
            o = S.control_step_jvp_batch(q, v, w, c, vq, vv, vu, f, bodies=self.bodies)
            dq_t = np.stack([S.qpos_raw_to_tangent(o["qpos"][i], o["dq"][i]) for i in range(n)])      # [n, nd, 35]
            cols.append(np.concatenate([dq_t, o["dv"], o["dxpos"].reshape(n, nd, -1), o["dxquat"].reshape(n, nd, -1),
                                        o["dxvel"].reshape(n, nd, -1), o["dxangvel"].reshape(n, nd, -1)], -1))
            last = o
        self.J[slot] = np.concatenate(cols, 1)                       # [n, D in, outputs]
        self.nb = nb
        dev, dt = qpos.device, qpos.dtype
        return {k: torch.as_tensor(last[k], dtype=dt, device=dev) for k in ("qpos", "qvel", "warm", "xpos", "xquat", "xvel", "xangvel")}

    def frames(self, qpos, qvel):
        return self.cpu.frames(qpos, qvel)

    def vjp(self, slot, qpos_out, wq, wv, gxpos, gxquat_raw, gxvel, gxang, xquat_out):
        n = wq.shape[0]
        g = torch.cat([wq, wv, gxpos.reshape(n, -1), gxquat_raw.reshape(n, -1), gxvel.reshape(n, -1), gxang.reshape(n, -1)], -1)
        Jt = torch.as_tensor(self.J[slot], dtype=torch.float64)
        r = torch.einsum("nio,no->ni", Jt, g.detach().cpu().double()).to(wq)
        nv = G.NV
        return r[:, :nv], r[:, nv:2 * nv], r[:, 2 * nv:]


def gpu_vjp(law, slot, qpos_out, wq, wv, gxpos, gxquat_raw, gxvel, gxang, xquat_out):
    """GpuLaw's adjoint with the frame cotangents scattered onto every law body (world frame) and the rotation converted."""
    n, nb = wq.shape[0], law.ext_nb if hasattr(law, "ext_nb") else 32
    idx = law.bodies.long()
    full = lambda x: torch.zeros(n, nb, 3, dtype=x.dtype, device=x.device).index_copy_(1, idx, x)  # noqa: E731
    a = law.adjoint(slot, wq.contiguous(), wv.contiguous(), full(gxpos).contiguous(),
                    full(frame_quat_cot_to_theta(xquat_out, gxquat_raw)).contiguous(), full(gxvel).contiguous(),
                    full(gxang).contiguous())
    law.note_aflags()                                # the fix (c): the overflowed-record count, on the device
    return a["q_bar"].clone(), a["v_bar"].clone(), a["u_bar"].clone()


class StepFn(torch.autograd.Function):
    """(qpos [n, 36], qvel [n, 35], ctrl [n, 29] actuator order) -> (qpos', qvel', warm', xpos, xquat, xvel, xangvel)."""

    @staticmethod
    def forward(ctx, qpos, qvel, ctrl, law, slot, warm, foot):
        o = law.step(slot, qpos.detach(), qvel.detach(), warm.detach(), ctrl.detach(), foot)
        outs = tuple(o[k].clone() for k in ("qpos", "qvel", "warm", "xpos", "xquat", "xvel", "xangvel"))
        ctx.law, ctx.slot = law, slot
        ctx.save_for_backward(qpos.detach(), outs[0], outs[4])
        ctx.mark_non_differentiable(outs[2])
        return outs

    @staticmethod
    def backward(ctx, gq, gv, gw, gxp, gxq, gxv, gxa):
        q_in, q_out, xq_out = ctx.saved_tensors
        law = ctx.law
        wq = qpos_cot_to_tangent(q_out, gq)
        if isinstance(law, CpuJacLaw):
            qb, vb, ub = law.vjp(ctx.slot, q_out, wq, gv, gxp, gxq, gxv, gxa, xq_out)
        else:
            qb, vb, ub = gpu_vjp(law, ctx.slot, q_out, wq, gv, gxp, gxq, gxv, gxa, xq_out)
        return tangent_cot_to_qpos(q_in, qb), vb, ub, None, None, None, None


def step(law, slot, qpos, qvel, ctrl, warm, foot):
    return StepFn.apply(qpos, qvel, ctrl, law, slot, warm, foot)
