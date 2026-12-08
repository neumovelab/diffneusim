"""The 14x training path's binding: the cotangent charts at the autograd Function's
boundary, the tape window and the Function (forward = engine14.control_step on a tape slot, backward = the adj14_control_step).

Charts. The engine's q [n, 40] holds quaternions (the free root's and the two hip balls'); the adjoint's cotangents are in the
tangent chart [n, 37] (the and jvp14.h's): the root's world translation and body-frame rotation, each ball's body-frame
rotation, quat <- quat (x) exp(delta / 2) (right-trivialized), translations and hinges additive.
  out  a cotangent g of q1 (raw, from the loss) -> the tangent's: delta-bar = 1/2 Im(conj(q1) (x) g_quat)   (q1 unit)
  in   a tangent cotangent at q -> q's raw cotangent: g_quat = (2 / |q|) q^ (x) (0, delta-bar)   (q^ = q / |q|; the engine
       normalizes its input quaternions, so the raw cotangent is tangent to the sphere)
"""
import os
import pathlib

import torch

HERE = pathlib.Path(__file__).resolve().parent
from diffneusim.engine import divergence, engine14  # noqa: E402
assert engine14.DT == divergence.H, "the divergence bound's substep is the engine's"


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
    end (after the trainer's backward).

    The divergence check (on by default): each forward ORs kDiverged into the same word for a world whose step output is non-finite
    (q, v, lce, a) or has a speed past VMAX = pi / h (a joint turning more than half a revolution in one substep, past anything the
    integrator represents); check() refuses it with the other flags. allow_diverged=True opts out: check() records each such window in
    self.diverged instead of refusing, and a run that ends diverged worlds itself says so in its output. A divergence the engine
    cannot see (an observation past the caller's bound, a state of the caller's own) is the caller's to mark: Tape.mark_diverged(mask) after the
    step that showed it, recorded and dropped the same way; each entry names its worlds' source (engine, caller).

    A diverged world's gradient (allow_diverged=True, diverged_grad="drop", the default): every cotangent the world's backward emits
    at its last diverged step of the window and at every earlier step is zeroed, as on_adjoint_flag="drop_world" treats a replay
    mismatch. A world that ran away hands back a gradient that is non-finite, or finite and huge, either of which wrecks the update it
    enters; a world the caller ends at its divergence (an env's reset) starts its later steps from constants, so their contributions,
    computed first in the backward, are exact and kept. diverged_grad="keep" is the explicit opt-out (the gradient as the adjoint
    returns it); each entry of self.diverged records which one applied: dict(window, steps, worlds, last_step, grad)."""
    kDiverged = 8
    kDroppable = 1 | 2      # the adjoint's replay mismatches: a contact slot not reproduced (1), a limit-row count (2)
    VMAX = divergence.VMAX
    ON_FLAG = ("raise", "drop_world")

    DIVERGED_GRAD = ("drop", "keep")
    kNonconv = 1 << 9        # the record's flags word: the substep's Newton solve stopped at the iteration cap (tape.h kTapeNonconv)

    def __init__(self, n, horizon, word_bytes=4, device="cuda", allow_diverged=False, on_adjoint_flag="raise", max_dropped=None,
                 flag_dump=None, diverged_grad="drop"):
        self.plan = engine14.tape_plan(n, horizon, word_bytes=word_bytes)
        self.flag_word = self.plan["layout"]["flags"]               # the record's flags word (its bit 0: the substep overflowed)
        self.rec = engine14.alloc_tape(self.plan, device)
        self.H, self.t = horizon, 0
        self.flags = torch.zeros(n, dtype=torch.int32, device=device)
        self.allow_diverged, self.diverged = bool(allow_diverged), []
        assert diverged_grad in self.DIVERGED_GRAD, f"diverged_grad={diverged_grad!r}: one of {self.DIVERGED_GRAD}"
        self.diverged_grad = diverged_grad
        # per world, the window's last forward slot whose output diverged (-1: none); the backward's drop reads it (on the device)
        self.div_last = torch.full((n,), -1, dtype=torch.int32, device=device)
        # the worlds the caller marked diverged in this window (mark_caller): a divergence the engine cannot see (an observation bound,
        # a state of the caller's own), recorded and dropped as the engine's own
        self.caller_marked = torch.zeros(n, dtype=torch.bool, device=device)
        self.engine_marked = torch.zeros(n, dtype=torch.bool, device=device)     # the worlds the engine's own check marked
        # the adjoint flag opt-out (off by default: "raise"). "drop_world": a world the adjoint flags with a replay mismatch
        # (kDroppable) gets every cotangent its backward emits from the flagged step back to the window's start zeroed (the
        # gradient through the step that could not be replayed, and through every earlier step of the window); the
        # contributions of the window's later steps, which the backward computed before it reached the flagged step, are exact and
        # kept. Every dropped world is recorded in .dropped (window: the reset() calls before it, world, reason bits); a run stops once the dropped worlds
        # exceed max_dropped (required, counted over the Window's life). A bad record (4) and divergence are not droppable.
        assert on_adjoint_flag in self.ON_FLAG, f"on_adjoint_flag={on_adjoint_flag!r}: one of {self.ON_FLAG}"
        assert on_adjoint_flag == "raise" or (isinstance(max_dropped, int) and max_dropped >= 0), \
            "on_adjoint_flag='drop_world' needs an explicit cap: max_dropped=<int >= 0>"
        self.on_flag, self.max_dropped = on_adjoint_flag, max_dropped
        self.drop = torch.zeros(n, dtype=torch.int32, device=device) if on_adjoint_flag == "drop_world" else None
        self.dropped, self.n_dropped, self.n_windows = [], 0, 0
        # flag_dump (off by default): a directory; when the adjoint flags worlds (dropped or refused), check() first saves their
        # records of the window (rec[:t, :, worlds]: every substep's record the adjoint replays), their flag words and the layout,
        # so the flagged window can be replayed offline
        self.flag_dump = None if flag_dump is None else pathlib.Path(flag_dump)
        # capped solves (the record's kNonconv: a substep's Newton solve stopped at the model's iteration cap, so a* is off the optimum and
        # the implicit-function gradient through it is not the forward's): every capped world is counted per step in .capped_log
        # (window, step, n, worlds); its gradient is kept. Each slot's capped worlds are written in place by its backward into a buffer
        # the window owns, so a backward captured in a CUDA graph writes a buffer that lives as long as the window, and its replays are
        # counted, not its capture
        self.cap_capped = torch.zeros(horizon, n, dtype=torch.bool, device=device)
        self.capped_log, self.n_capped = [], 0

    def next_slot(self):
        assert self.t < self.H, f"the window's {self.H} control steps are used: reset() at the window's start"
        s = self.t
        self.t += 1
        return s

    def mark_diverged(self, q1, v1, l1, a1, slot):
        """a forward's outputs at window slot `slot`: OR kDiverged into the flags of the worlds whose state is non-finite or past VMAX,
        and note the slot as their last diverged one (on the device)"""
        ok = divergence.ok(q1, v1, l1, a1)
        self.flags.bitwise_or_(torch.where(ok, 0, self.kDiverged).to(torch.int32))
        self.div_last.copy_(torch.where(ok, self.div_last, torch.full_like(self.div_last, slot)))   # (in place: the window's buffer)
        self.engine_marked |= ~ok

    def mark_caller(self, mask):
        """the caller's own divergence (allow_diverged only): the worlds of mask (n,) diverged at this window's last forward step, in
        a quantity the engine does not see (an observation past the caller's bound, a state of the caller's own). They are recorded and,
        under diverged_grad="drop", their cotangents from that step back to the window's start are zeroed, as the engine's own
        divergence (a world whose body state stays finite can still hand back a non-finite gradient through such a quantity)"""
        assert self.allow_diverged, "mark_diverged: a window made without allow_diverged=True refuses diverged worlds"
        assert self.t > 0, "mark_diverged: no forward step in this window yet"
        m = mask.to(device=self.flags.device, dtype=torch.bool)
        self.flags.bitwise_or_(torch.where(m, self.kDiverged, 0).to(torch.int32))
        self.div_last.copy_(torch.where(m, torch.clamp(self.div_last, min=self.t - 1), self.div_last))
        self.caller_marked |= m

    def keep_grad(self, slot):
        """(n,) bool: the worlds whose cotangents at window slot `slot` are kept (allow_diverged with diverged_grad="drop": a world's
        are zeroed at its last diverged slot and every earlier one); None when nothing is dropped for divergence"""
        if not (self.allow_diverged and self.diverged_grad == "drop"):
            return None
        return self.div_last < slot

    def dump_flagged(self):
        """save the flagged worlds' records of this window (flag_dump); returns the file, or None when nothing is flagged"""
        adj = (self.flags & ~self.kDiverged) | (self.drop if self.drop is not None else 0)
        ws = torch.nonzero(adj).flatten()
        if ws.numel() == 0:
            return None
        self.flag_dump.mkdir(parents=True, exist_ok=True)
        f = self.flag_dump / f"adjoint_flag_win{self.n_windows}_pid{os.getpid()}.pt"
        torch.save(dict(rec=self.rec[:self.t, :, ws].cpu(), worlds=ws.cpu(), flags=self.flags[ws].cpu(),
                        drop=None if self.drop is None else self.drop[ws].cpu(), window=self.n_windows, steps=self.t,
                        layout=self.plan["layout"], n_worlds=self.flags.shape[0]), f)
        return f

    def capped_mask(self, slot):
        """[n] bool for step slot from its records: some substep's Newton solve stopped at the cap"""
        rec = self.rec[slot]
        iv = torch.int32 if rec.dtype == torch.float32 else torch.int64
        nc = (rec[:, :, self.flag_word].contiguous().view(iv) & self.kNonconv) != 0    # (nsub, n)
        return nc.any(0)

    def note_capped(self, slot, capped):
        """record a step's capped worlds in the window's buffer (on the device, in place; read in check())"""
        self.cap_capped[slot].copy_(capped)

    def _log_capped(self):
        """the window's capped worlds into capped_log, per step in backward order (one read of the buffer), then the buffer zeroed"""
        sl, ws = torch.nonzero(self.cap_capped, as_tuple=True)    # (slot, world) pairs, slot-major
        if sl.numel():
            sl, ws = sl.tolist(), ws.tolist()
            runs = {}                                              # slot -> its pairs' index range
            for j, s in enumerate(sl):
                runs[s] = (runs[s][0] if s in runs else j, j + 1)
            for s in sorted(runs, reverse=True):
                a, b = runs[s]
                self.capped_log.append(dict(window=self.n_windows, step=s, n=b - a, worlds=ws[a:b]))
                self.n_capped += b - a
        self.cap_capped.zero_()

    def check(self):
        self._log_capped()
        if self.flag_dump is not None:
            self.dump_flagged()
        div = (self.flags & self.kDiverged) != 0
        ndiv = int(div.sum())
        if ndiv:
            assert self.allow_diverged, (
                f"{ndiv} worlds diverged in this window (a step's output non-finite or a speed past pi / h = {self.VMAX:.0f}): "
                f"{torch.nonzero(div).flatten()[:8].tolist()}. A run that ends diverged worlds itself makes its window with "
                f"allow_diverged=True (Tape(..., allow_diverged=True)), which records them in .diverged")
            ws = torch.nonzero(div).flatten()
            self.diverged.append(dict(window=self.n_windows, steps=self.t, worlds=ws.tolist(),
                                      last_step=self.div_last[ws].tolist(), grad=self.diverged_grad,
                                      engine=torch.nonzero(self.engine_marked).flatten().tolist(),
                                      caller=torch.nonzero(self.caller_marked).flatten().tolist()))
            self.flags.bitwise_and_(~self.kDiverged)
        if self.drop is not None:
            ws = torch.nonzero(self.drop).flatten()
            if ws.numel():
                why = self.drop[ws].tolist()
                for w, b in zip(ws.tolist(), why):
                    self.dropped.append(dict(window=self.n_windows, world=w, reason=b))
                self.n_dropped += len(why)
                assert self.n_dropped <= self.max_dropped, (
                    f"on_adjoint_flag='drop_world': {self.n_dropped} worlds dropped, past max_dropped={self.max_dropped} (the last: "
                    f"window {self.n_windows}, worlds {ws[:8].tolist()}, reasons {why[:8]}; 1: a contact slot not reproduced, 2: a "
                    f"limit-row count)")
                self.drop.zero_()
        bad = int((self.flags != 0).sum())
        if bad:
            ws = torch.nonzero(self.flags).flatten()[:8]
            bits = self.flags[ws].tolist()
            assert bad == 0, (f"the adjoint flagged {bad} worlds (1: a contact slot not reproduced, 2: a limit-row count, 4: a bad "
                              f"record, e.g. a substep past the contact capacity): " + ", ".join(f"world {w} bits {b}" for w, b in
                                                                                                zip(ws.tolist(), bits)))

    def reset(self):
        self.check()
        self.div_last.fill_(-1)
        self.caller_marked.zero_()
        self.engine_marked.zero_()
        self.t = 0
        self.n_windows += 1


class Step14(torch.autograd.Function):
    """One engine14 control step on the training path. forward: control_step on the window's next tape slot;
    the outputs are copies (the engine reuses its buffers). backward: the composed adjoint (the rigid adjoint and the
    muscle_adj per substep) from that slot's records, the cotangents converted at the boundary in the binding (q1's raw -> its
    tangent chart; q's tangent -> raw). Gradients reach q, v, lce, a and u; warm carries none.
      q1, v1, lce1, a1, warm1 = Step14.apply(q, v, lce, a, u, warm, eng, win, chart)"""
    @staticmethod
    def forward(ctx, q, v, lce, a, u, warm, eng, win, C):
        slot = win.next_slot()
        o = eng.control_step(q.detach(), v.detach(), warm, lce.detach(), a.detach(), u.detach(), tape=win.rec[slot])
        q1, v1, l1, a1, w1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "a", "warm"))
        win.mark_diverged(q1, v1, l1, a1, slot)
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
        win = ctx.win
        kd = win.keep_grad(ctx.slot)                                  # a diverged world's cotangents (allow_diverged, "drop")
        if kd is not None:
            # the adjoint's own flags on a diverged world's dropped steps are not checked: replaying a runaway state (1e7 rad/s) can
            # leave its contact slots and limit rows unreproduced (bits 1, 2) or its record past the capacity (4), and the gradient
            # they would invalidate is the one dropped here; recorded as the world's divergence (check), not as an adjoint flag
            fl = torch.where(kd, fl, torch.zeros((), dtype=fl.dtype, device=fl.device))
        win.note_capped(ctx.slot, win.capped_mask(ctx.slot))           # counted; the gradient kept
        if win.drop is None:
            win.flags.bitwise_or_(fl)
            if kd is None:   # (the default: every gradient as before, bit for bit)
                return gq, vbar, lbar, abar, ubar, None, None, None, None
            keep = kd[:, None]
            zd = lambda x: torch.where(keep, x, torch.zeros((), dtype=x.dtype, device=x.device))  # noqa: E731
            return zd(gq), zd(vbar), zd(lbar), zd(abar), zd(ubar), None, None, None, None
        # on_adjoint_flag='drop_world' (on the device, no sync): the droppable bits mark the world for the rest of this window's
        # backward; every cotangent it emits from here back to the window's start is zeroed; other bits are refused as always
        # a bad record (4) is droppable only for a world whose record of this step overflowed the contact capacity (the record's own
        # overflow bit, tape.h FLAG_OVERFLOW = 1 << 0: the forward held the world, so its gradient through this step is not usable)
        rec = ctx.win.rec[ctx.slot]                                   # (nsub, n, words)
        iv = torch.int32 if rec.dtype == torch.float32 else torch.int64   # an int word: a u32 in a float word, zero-extended in a double
        ov = ((rec[:, :, win.flag_word].contiguous().view(iv) & 1) != 0).any(0)
        droppable = torch.where(ov, win.kDroppable | 4, win.kDroppable).to(fl.dtype)
        win.drop.bitwise_or_(fl & droppable)
        win.flags.bitwise_or_(fl & ~droppable)
        keep = (win.drop == 0)[:, None] if kd is None else ((win.drop == 0) & kd)[:, None]
        z = lambda x: torch.where(keep, x, torch.zeros((), dtype=x.dtype, device=x.device))  # noqa: E731
        return z(gq), z(vbar), z(lbar), z(abar), z(ubar), None, None, None, None

