"""The 14x training path's binding (2026-11-03; board item 4, the GO): the cotangent charts at the autograd Function's
boundary, the tape window and the Function (forward = engine14.control_step on a tape slot, backward = the adj14_control_step).

Charts. The engine's q [n, 40] holds quaternions (the free root's and the two hip balls'); the adjoint's cotangents are in the
tangent chart [n, 37] (the and jvp14.h's): the root's world translation and body-frame rotation, each ball's body-frame
rotation, quat <- quat (x) exp(delta / 2) (right-trivialized), translations and hinges additive.
  out  a cotangent g of q1 (raw, from the loss) -> the tangent's: delta-bar = 1/2 Im(conj(q1) (x) g_quat)   (q1 unit)
  in   a tangent cotangent at q -> q's raw cotangent: g_quat = (2 / |q|) q^ (x) (0, delta-bar)   (q^ = q / |q|; the engine
       normalizes its input quaternions, so the raw cotangent is tangent to the sphere)
"""
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
# (3a) was: sys.path.insert(0, str(HERE))
from diffneusim.engine import engine14  # noqa: E402


class Chart14:
    """The law's coordinate map (soft14's law JSON): raw q index sets and their tangent indices"""
    def __init__(self, law):
        self.nq, self.nv = law["nq"], law["nv"]
        lin_q, lin_t, quats = [], [], []
        for b in law["bodies"][1:]:
            qa, da = b["qadr"], b["dadr"]
            if b["jtype"] == "free":
                lin_q += [qa, qa + 1, qa + 2]; lin_t += [da, da + 1, da + 2]
                quats.append((qa + 3, da + 3))
            elif b["jtype"] == "ball":
                quats.append((qa, da))
            elif b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:
                lin_q.append(qa); lin_t.append(da)
        self.lin_q, self.lin_t, self.quats = lin_q, lin_t, quats
        assert len(lin_q) + 4 * len(quats) == self.nq and len(lin_t) + 3 * len(quats) == self.nv, "every coordinate is mapped once"
        self._dev = {}

    def idx(self, device):
        """index tensors on a device (the batched conversions: one gather per block, all quaternions at once)"""
        if device not in self._dev:
            L = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
            self._dev[device] = dict(lq=L(self.lin_q), lt=L(self.lin_t), qq=L([[qa + k for k in range(4)] for qa, _ in self.quats]),
                                     qt=L([[da + k for k in range(3)] for _, da in self.quats]),
                                     conj=torch.tensor([1.0, -1.0, -1.0, -1.0], device=device))
        return self._dev[device]


def _qmul(a, b):   # [..., 4] wxyz
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def q_cot_to_tangent(C, q1, g):
    """g [n, nq] (the loss's gradient in q1's raw coordinates) -> [n, nv] in q1's tangent chart (all quaternions in one batch)"""
    I = C.idx(g.device)
    out = torch.empty(g.shape[0], C.nv, dtype=g.dtype, device=g.device)
    out[:, I["lt"]] = g[:, I["lq"]]
    r = _qmul(q1[:, I["qq"]] * I["conj"].to(q1.dtype), g[:, I["qq"]])   # [n, nquat, 4]
    out[:, I["qt"]] = 0.5 * r[..., 1:]
    return out


def tangent_cot_to_q(C, q, gt):
    """gt [n, nv] (a cotangent in q's tangent chart) -> [n, nq] in q's raw coordinates (through the engine's normalization; all
    quaternions in one batch)"""
    I = C.idx(gt.device)
    out = torch.empty(gt.shape[0], C.nq, dtype=gt.dtype, device=gt.device)
    out[:, I["lq"]] = gt[:, I["lt"]]
    Q = q[:, I["qq"]]                                     # [n, nquat, 4]
    r = torch.linalg.norm(Q, dim=-1, keepdim=True)
    pure = torch.nn.functional.pad(gt[:, I["qt"]], (1, 0))   # (0, delta-bar)
    out[:, I["qq"]] = (2.0 / r) * _qmul(Q / r, pure)
    return out


class Window14:
    """One BPTT window's tape: H control steps' records (engine14.alloc_tape under tape_plan's 16 GB rule), a slot per forward
    in order; the adjoint's flags OR-ed on the device (no sync per backward) and asserted by check() / reset() at the window's
    end (after the trainer's backward)."""
    def __init__(self, n, horizon, word_bytes=4, device="cuda"):
        self.plan = engine14.tape_plan(n, horizon, word_bytes=word_bytes)
        self.rec = engine14.alloc_tape(self.plan, device)
        self.H, self.t = horizon, 0
        self.flags = torch.zeros(n, dtype=torch.int32, device=device)

    def next_slot(self):
        assert self.t < self.H, f"the window's {self.H} control steps are used: reset() at the window's start"
        s = self.t
        self.t += 1
        return s

    def check(self):
        bad = int((self.flags != 0).sum())
        assert bad == 0, (f"the adjoint flagged {bad} worlds (1: a contact slot not reproduced, 2: a limit-row count, 4: a bad "
                          f"record): {torch.nonzero(self.flags).flatten()[:8].tolist()}")

    def reset(self):
        self.check()
        self.t = 0


class Step14(torch.autograd.Function):
    """One engine14 control step on the training path (board item 4). forward: control_step on the window's next tape slot;
    the outputs are copies (the engine reuses its buffers). backward: the composed adjoint (step 4: the rigid adjoint and the
    muscle_adj per substep) from that slot's records, the cotangents converted at the boundary in the binding (q1's raw -> its
    tangent chart; q's tangent -> raw). Gradients reach q, v, lce, a and u; warm carries none.
      q1, v1, lce1, a1, warm1 = Step14.apply(q, v, lce, a, u, warm, eng, win, chart)"""
    @staticmethod
    def forward(ctx, q, v, lce, a, u, warm, eng, win, C):
        slot = win.next_slot()
        o = eng.control_step(q.detach(), v.detach(), warm, lce.detach(), a.detach(), u.detach(), tape=win.rec[slot])
        q1, v1, l1, a1, w1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "a", "warm"))
        ctx.save_for_backward(q.detach(), a.detach(), u.detach(), q1, l1)
        ctx.eng, ctx.win, ctx.slot, ctx.C = eng, win, slot, C
        ctx.mark_non_differentiable(w1)
        return q1, v1, l1, a1, w1

    @staticmethod
    def backward(ctx, gq1, gv1, gl1, ga1, gw1):
        q, a0, u, q1, l1 = ctx.saved_tensors
        z = lambda ref: torch.zeros_like(ref)  # noqa: E731   (the launcher takes zeros, not null, for an absent cotangent)
        g1 = gq1.contiguous() if gq1 is not None else z(q1)
        wv = gv1.contiguous() if gv1 is not None else torch.zeros(q.shape[0], ctx.C.nv, dtype=q.dtype, device=q.device)
        wl = gl1.contiguous() if gl1 is not None else z(l1)
        wa = ga1.contiguous() if ga1 is not None else z(a0)
        gq, vbar, lbar, abar, ubar, flags = ctx.eng.adjoint_mus_raw(ctx.win.rec[ctx.slot], a0, u, l1, q, q1, g1, wv, wl, wa)
        fl = flags[0]
        for k in range(1, flags.shape[0]):
            fl = fl | flags[k]
        ctx.win.flags.bitwise_or_(fl)
        return gq, vbar, lbar, abar, ubar, None, None, None, None
