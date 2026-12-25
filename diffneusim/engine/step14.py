"""The 14x training path's binding: the cotangent charts at the autograd Function's
boundary, the tape window and the Function (forward = engine14.control_step on a tape slot, backward = the adj14_control_step).

Charts. The engine's q [n, 40] holds quaternions (the free root's and the two hip balls'); the adjoint's cotangents are in the
tangent chart [n, 37] (the and jvp14.h's): the root's world translation and body-frame rotation, each ball's body-frame
rotation (a hinge, slide or ball root is charted as that joint; a body may have no quaternion at all), quat <- quat (x) exp(delta / 2) (right-trivialized), translations, hinges and slides additive.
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
            elif b["jtype"] in ("hinge", "slide") and b.get("master_dadr", -1) < 0:   # additive
                lin_q.append(qa); lin_t.append(da)
        self.lin_q, self.lin_t, self.quats = lin_q, lin_t, quats
        assert len(lin_q) + 4 * len(quats) == self.nq and len(lin_t) + 3 * len(quats) == self.nv, "every coordinate is mapped once"
        self._dev = {}

    def idx(self, device):
        """index tensors on a device (the batched conversions: one gather per block, all quaternions at once)"""
        if device not in self._dev:
            L = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
            # qq [nquat, 4] and qt [nquat, 3], also with no quaternion (a hinge or slide root and no ball: [0, 4] and [0, 3])
            self._dev[device] = dict(lq=L(self.lin_q), lt=L(self.lin_t),
                                     qq=L([[qa + k for k in range(4)] for qa, _ in self.quats]).reshape(-1, 4),
                                     qt=L([[da + k for k in range(3)] for _, da in self.quats]).reshape(-1, 3),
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
    if C.quats:   # (a body without quaternions: no rotation chart)
        r = _qmul(q1[:, I["qq"]] * I["conj"].to(q1.dtype), g[:, I["qq"]])   # [n, nquat, 4]
        out[:, I["qt"]] = 0.5 * r[..., 1:]
    return out


def tangent_cot_to_q(C, q, gt):
    """gt [n, nv] (a cotangent in q's tangent chart) -> [n, nq] in q's raw coordinates (through the engine's normalization; all
    quaternions in one batch)"""
    I = C.idx(gt.device)
    out = torch.empty(gt.shape[0], C.nq, dtype=gt.dtype, device=gt.device)
    out[:, I["lq"]] = gt[:, I["lt"]]
    if C.quats:   # (a body without quaternions: no rotation chart)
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
    cannot see (a coupled object, an observation past the caller's bound) is the caller's to mark: Tape.mark_diverged(mask) after the
    step that showed it, recorded and dropped the same way; each entry names its worlds' source (engine, caller).

    A diverged world's gradient (allow_diverged=True, diverged_grad="drop", the default): every cotangent the world's backward emits
    at its last diverged step of the window and at every earlier step is zeroed, as on_adjoint_flag="drop_world" treats a replay
    mismatch. A world that ran away hands back a gradient that is non-finite, or finite and huge, either of which wrecks the update it
    enters; a world the caller ends at its divergence (an env's reset) starts its later steps from constants, so their contributions,
    computed first in the backward, are exact and kept. diverged_grad="keep" is the explicit opt-out (the gradient as the adjoint
    returns it); each entry of self.diverged records which one applied: dict(window, steps, worlds, last_step, grad)."""
    kDiverged = 8
    kDroppable = 1 | 2      # the adjoint's replay mismatches: a contact slot not reproduced (1), a limit-row count (2)
    kAdjImpactCap = 16      # adj14.cuh: a substep's record carries kTapeOverflow | kTapeImpactCap (impact sweep cap)
    VMAX = divergence.VMAX
    ON_FLAG = ("raise", "drop_world")

    DIVERGED_GRAD = ("drop", "keep")
    kNonconv = 1 << 9        # the record's flags word: the substep's Newton solve stopped at the iteration cap (tape.h kTapeNonconv)
    kTapeImpactCap = 1 << 16  # the record's flags word: the impact phase's solve stopped at the sweep cap (tape.h kTapeImpactCap)
    CAPPED = ("drop", "keep")

    def __init__(self, n, horizon, word_bytes=4, device="cuda", allow_diverged=False, on_adjoint_flag="raise", max_dropped=None,
                 flag_dump=None, diverged_grad="drop", rec_words=None, capped_gradients=None):
        self.plan = engine14.tape_plan(n, horizon, word_bytes=word_bytes, rec_words=rec_words)   # rec_words: the objects build's stride
        self.flag_word = self.plan["layout"]["flags"]               # the record's flags word (its bit 0: the substep overflowed)
        self.rec = engine14.alloc_tape(self.plan, device)
        self.H, self.t = horizon, 0
        self.flags = torch.zeros(n, dtype=torch.int32, device=device)
        self.allow_diverged, self.diverged = bool(allow_diverged), []
        assert diverged_grad in self.DIVERGED_GRAD, f"diverged_grad={diverged_grad!r}: one of {self.DIVERGED_GRAD}"
        self.diverged_grad = diverged_grad
        # per world, the window's last forward slot whose output diverged (-1: none); the backward's drop reads it (on the device)
        self.div_last = torch.full((n,), -1, dtype=torch.int32, device=device)
        # the worlds the caller marked diverged in this window (mark_caller): a divergence the engine cannot see (a coupled object, an
        # observation bound), recorded and dropped as the engine's own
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
        # (window, step, n, worlds, gradient "dropped" or "kept"). capped_gradients=None: the path's default; on the objects path
        # (Step14Obj) a world whose capped substep was coupled to an object gets its cotangents from that step back to the window's start
        # zeroed, as a dropped world's (its later steps' contributions, computed first, are kept); every other capped world keeps its
        # gradient (the body path's gradients unchanged). "drop": every capped world dropped; "keep": none (recorded as kept).
        assert capped_gradients is None or capped_gradients in self.CAPPED, f"capped_gradients={capped_gradients!r}: None or one of {self.CAPPED}"
        self.capped_gradients = capped_gradients
        self.capped = torch.zeros(n, dtype=torch.int32, device=device)   # the window's dropped capped worlds (backward order)
        # each slot's capped and dropped worlds, written in place by its backward and read by check(): the window owns them, so a
        # backward captured in a CUDA graph writes buffers that live as long as the window, and its replays are counted, not its capture
        self.cap_capped = torch.zeros(horizon, n, dtype=torch.bool, device=device)
        self.cap_dropped = torch.zeros(horizon, n, dtype=torch.bool, device=device)
        self.capped_log, self.n_capped, self.n_capped_dropped = [], 0, 0
        # the model's fibre option (fibre_tolerance, fibre_iterations): a step whose fibre ended at the option's cap above its tolerance
        # flags its world (engine14.FLAG_FIBRE_CAP); every such world is counted per step in .fibre_capped_log (window, step, n, worlds).
        # The gradient is kept and the run goes on, as for the solve's capped worlds by default: the fibre's reverse differentiates its
        # last iterate as a root, which bounds the error by the tolerance wherever the solve converged. Each slot's flagged worlds are
        # written in place by its forward into fib_capped, which the window owns (as the capped solves' masks), and read by check()
        self.fib_capped = torch.zeros(horizon, n, dtype=torch.bool, device=device)
        self._fib_on, self.fibre_capped_log, self.n_fibre_capped = False, [], 0
        # the impact phase: a step whose impact sweeps stopped at the cap without meeting tolerance holds the world and sets
        # engine14.FLAG_IMPACT_CAP (beside overflow, so the adjoint never differentiates the non-fixed point); every such world is
        # counted per step in .impact_capped_log (window, step, n, worlds), updated in place per slot as fib_capped is
        self.imp_capped = torch.zeros(horizon, n, dtype=torch.bool, device=device)
        self._imp_on, self.impact_capped_log, self.n_impact_capped = False, [], 0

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
        a quantity the engine does not see (a coupled object's state, an observation past the caller's bound). They are recorded and,
        under diverged_grad="drop", their cotangents from that step back to the window's start are zeroed, as the engine's own
        divergence (a world whose body state stays finite can still hand back a non-finite gradient through such a quantity)"""
        assert self.allow_diverged, "mark_diverged: a window made without allow_diverged=True refuses diverged worlds"
        assert self.t > 0, "mark_diverged: no forward step in this window yet"
        m = mask.to(device=self.flags.device, dtype=torch.bool)
        self.flags.bitwise_or_(torch.where(m, self.kDiverged, 0).to(torch.int32))
        self.div_last.copy_(torch.where(m, torch.clamp(self.div_last, min=self.t - 1), self.div_last))
        self.caller_marked |= m

    def mark_diverged_objects(self, oq1, ov1, slot):
        """the objects' outputs (the engine's objects): a world whose object state is non-finite or spins past VMAX diverged too, as the
        engine's own divergence (recorded under engine, not caller)"""
        ok = torch.isfinite(oq1).flatten(1).all(1) & torch.isfinite(ov1).flatten(1).all(1) & (ov1[..., 3:6].abs().flatten(1).amax(1) <= self.VMAX)
        self.flags.bitwise_or_(torch.where(ok, 0, self.kDiverged).to(torch.int32))
        self.div_last.copy_(torch.where(ok, self.div_last, torch.full_like(self.div_last, slot)))   # (in place: the window's buffer)
        self.engine_marked |= ~ok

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

    def capped_mask(self, slot, coupled=None):
        """(capped, dropped) [n] bool for step slot from its records: capped = some substep stopped at the cap; dropped by the window's
        rule (coupled [nsub, n]: the objects path's per-substep coupled masks, None on the body path)"""
        rec = self.rec[slot]
        iv = torch.int32 if rec.dtype == torch.float32 else torch.int64
        nc = (rec[:, :, self.flag_word].contiguous().view(iv) & self.kNonconv) != 0    # (nsub, n)
        capped = nc.any(0)
        if self.capped_gradients == "keep":
            return capped, torch.zeros_like(capped)
        if self.capped_gradients == "drop":
            return capped, capped
        return capped, ((coupled != 0) & nc).any(0) if coupled is not None else torch.zeros_like(capped)

    def note_fibre(self, slot, flags):
        """a forward's engine flag word: its worlds with a fibre at the option's cap (on the device; counted in check()). The bit is then
        cleared in the word, so each step's are its own; the word's other bits accumulate as before"""
        self.fib_capped[slot].copy_((flags & engine14.FLAG_FIBRE_CAP) != 0)
        flags.bitwise_and_(~engine14.FLAG_FIBRE_CAP)
        self._fib_on = True

    def note_impact(self, slot, flags):
        """a forward's engine flag word: its worlds whose impact solve stopped at the sweep cap (on the device, in place; counted in
        check()). The bit is then cleared in the word, so each step's are its own; the word's other bits accumulate as before"""
        self.imp_capped[slot].copy_((flags & engine14.FLAG_IMPACT_CAP) != 0)
        flags.bitwise_and_(~engine14.FLAG_IMPACT_CAP)
        self._imp_on = True

    def note_capped(self, slot, capped, dropped):
        """record a step's capped worlds in the window's buffers (on the device, in place; read in check()) and mark the dropped ones
        for the rest of the backward"""
        self.cap_capped[slot].copy_(capped)
        self.cap_dropped[slot].copy_(dropped)
        self.capped.bitwise_or_(dropped.to(torch.int32))
        return (self.capped == 0)[:, None]

    def _log_capped(self):
        """the window's capped worlds into capped_log, per step in backward order (one read of the buffers), then the buffers zeroed"""
        sl, ws = torch.nonzero(self.cap_capped, as_tuple=True)    # (slot, world) pairs, slot-major
        if sl.numel():
            dr = self.cap_dropped[sl, ws]
            sl, ws, dr = sl.tolist(), ws.tolist(), [bool(x) for x in dr.tolist()]
            runs = {}                                              # slot -> its pairs' index range
            for j, s in enumerate(sl):
                runs[s] = (runs[s][0] if s in runs else j, j + 1)
            for s in sorted(runs, reverse=True):
                a, b = runs[s]
                self.capped_log.append(dict(window=self.n_windows, step=s, n=b - a, worlds=ws[a:b], dropped=dr[a:b],
                                            rule=self.capped_gradients or "default"))
                self.n_capped += b - a
                self.n_capped_dropped += sum(dr[a:b])
        self.cap_capped.zero_()
        self.cap_dropped.zero_()
        self.capped.zero_()

    def _log_fibre(self):
        """the window's fibres at the option's cap into fibre_capped_log, per step in step order (one read of the buffer; counted and
        kept: never a stop), then the buffer zeroed; nothing to read while no step has noted one (no fibre option)"""
        if not self._fib_on:
            return
        per = {}
        for s, w in torch.nonzero(self.fib_capped).tolist():     # (slot, world) pairs, slot-major
            per.setdefault(s, []).append(w)
        for s in sorted(per):
            self.fibre_capped_log.append(dict(window=self.n_windows, step=s, n=len(per[s]), worlds=per[s]))
            self.n_fibre_capped += len(per[s])
        self.fib_capped.zero_()

    def _log_impact(self):
        """the window's worlds whose impact solve stopped at the sweep cap into impact_capped_log, per step in step order (one read
        of the buffer), then the buffer zeroed; nothing to read while no step has noted one (no coupled objects)"""
        if not self._imp_on:
            return
        per = {}
        for s, w in torch.nonzero(self.imp_capped).tolist():     # (slot, world) pairs, slot-major
            per.setdefault(s, []).append(w)
        for s in sorted(per):
            self.impact_capped_log.append(dict(window=self.n_windows, step=s, n=len(per[s]), worlds=per[s]))
            self.n_impact_capped += len(per[s])
        self.imp_capped.zero_()

    def check(self):
        self._log_capped()
        self._log_fibre()
        self._log_impact()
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
                    f"limit-row count, 4: overflow record, 16: impact sweep cap)")
                self.drop.zero_()
        bad = int((self.flags != 0).sum())
        if bad:
            ws = torch.nonzero(self.flags).flatten()[:8]
            bits = self.flags[ws].tolist()
            assert bad == 0, (f"the adjoint flagged {bad} worlds (1: a contact slot not reproduced, 2: a limit-row count, 4: a bad "
                              f"record, e.g. a substep past the contact capacity, 16: impact sweep cap): " + ", ".join(
                                  f"world {w} bits {b}" for w, b in zip(ws.tolist(), bits)))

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
      q1, v1, lce1, a1, warm1 = Step14.apply(q, v, lce, a, u, warm, eng, win, chart)
    With the model's sensors (sens: diffneusim.sensors.Sensors), their values at (q1, v1) are a sixth output, one launch; the backward
    adds their cotangent's VJP into q1's and v1's cotangents (one launch) before the engine's adjoint:
      q1, v1, lce1, a1, warm1, sensordata1 = Step14.apply(q, v, lce, a, u, warm, eng, win, chart, sens)
    With the muscle read's build (eng.muscle_read, the model option muscle_read), mread=True adds the step's read [n, NM, 4] as the
    last output (sens None or the sensors); its cotangent goes into the engine's adjoint at the last substep (k_mus.cuh):
      q1, v1, lce1, a1, warm1, [sensordata1,] read1 = Step14.apply(q, v, lce, a, u, warm, eng, win, chart, sens, True)
    A body with torque actuators (eng.qfrc_build) takes each substep's applied generalized force qfrc [nsub, n, NV]
    (diffneusim.engine.motors14) as the last input (sens and mread as above); its gradient is the adjoint's tau_bar of each substep:
      q1, v1, lce1, a1, warm1, [sensordata1,] [read1] = Step14.apply(q, v, lce, a, u, warm, eng, win, chart, sens, mread, qfrc)"""
    @staticmethod
    def forward(ctx, q, v, lce, a, u, warm, eng, win, C, sens=None, mread=False, qfrc=None):
        if eng.timer is not None:   # the engine's timer (Data(m, n, timer=True)): the forward step's stage
            eng.timer.begin("step")
        slot = win.next_slot()
        assert (qfrc is not None) == eng.qfrc_build, "Step14: qfrc is a body with torque actuators' input, and that body needs it"
        o = eng.control_step(q.detach(), v.detach(), warm, lce.detach(), a.detach(), u.detach(), tape=win.rec[slot],
                             **({"qfrc": qfrc.detach()} if qfrc is not None else {}))
        if eng.fibre_option:   # the step's fibres at the option's cap: counted per step, never a stop
            win.note_fibre(slot, o["flags"])
        q1, v1, l1, a1, w1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "a", "warm"))
        win.mark_diverged(q1, v1, l1, a1, slot)
        ctx.sens = sens
        assert mread == eng.muscle_read, "Step14: mread=True is the muscle read's build's, and that build needs it"
        ctx.mread = mread
        ctx.nx = 2 if mread else (1 if sens is not None else 0)   # the extra inputs given (the backward's Nones)
        ctx.qfrc = qfrc is not None
        if ctx.qfrc:   # (sens and mread then given too, as the inputs' positions require)
            ctx.nx = 3
        r1 = (o["read"].clone(),) if mread else ()
        if mread:
            ctx.set_materialize_grads(False)
        if sens is None:
            ctx.save_for_backward(q.detach(), a.detach(), u.detach(), q1, l1)
        else:   # (an output nothing reads gets None, not zeros: no sensors' launch in the backward of a loss that does not read them)
            s1 = sens.forward(q1, v1, torch.empty(q1.shape[0], sens.nsd, dtype=q1.dtype, device=q1.device))
            ctx.save_for_backward(q.detach(), a.detach(), u.detach(), q1, l1, v1)
            ctx.set_materialize_grads(False)
        ctx.eng, ctx.win, ctx.slot, ctx.C = eng, win, slot, C
        ctx.mark_non_differentiable(w1)
        if eng.timer is not None:
            eng.timer.end("step")
        return ((q1, v1, l1, a1, w1) if sens is None else (q1, v1, l1, a1, w1, s1)) + r1

    @staticmethod
    def backward(ctx, gq1, gv1, gl1, ga1, gw1, *gs1):
        if ctx.eng.timer is None:
            return Step14._backward(ctx, gq1, gv1, gl1, ga1, gw1, *gs1)
        ctx.eng.timer.begin("adjoint")
        g = Step14._backward(ctx, gq1, gv1, gl1, ga1, gw1, *gs1)
        ctx.eng.timer.end("adjoint")
        return g

    @staticmethod
    def _backward(ctx, gq1, gv1, gl1, ga1, gw1, *gs1):
        q, a0, u, q1, l1 = ctx.saved_tensors[:5]
        z = lambda ref: torch.zeros_like(ref)  # noqa: E731   (the launcher takes zeros, not null, for an absent cotangent)
        g1 = gq1.contiguous() if gq1 is not None else z(q1)
        wv = gv1.contiguous() if gv1 is not None else torch.zeros(q.shape[0], ctx.C.nv, dtype=q.dtype, device=q.device)
        if ctx.sens is not None and gs1[0] is not None:   # the sensors' cotangent into q1's and v1's (one launch)
            g1, wv = ctx.sens.backward(q1, ctx.saved_tensors[5], gs1[0], g1, wv)
        wl = gl1.contiguous() if gl1 is not None else z(l1)
        wa = ga1.contiguous() if ga1 is not None else z(a0)
        gr = gs1[-1] if ctx.mread else None   # the muscle read's cotangent (None: the loss does not read it)
        qb = torch.empty(ctx.win.rec[ctx.slot].shape[0], q.shape[0], ctx.C.nv, dtype=q.dtype, device=q.device) if ctx.qfrc else None
        gq, vbar, lbar, abar, ubar, flags = ctx.eng.adjoint_mus_raw(ctx.win.rec[ctx.slot], a0, u, l1, q, q1, g1, wv, wl, wa,
                                                                    **({"gread": gr} if ctx.mread else {}),
                                                                    **({"qfrcbar": qb} if ctx.qfrc else {}))

        def tail(keep):   # the extra inputs' gradients: None each, and the applied force's (masked as the others) last
            if not ctx.qfrc:
                return (None,) * ctx.nx
            return (None, None, qb if keep is None else torch.where(keep[None], qb, torch.zeros((), dtype=qb.dtype, device=qb.device)))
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
        capped, dropped = win.capped_mask(ctx.slot)
        keep_c = win.note_capped(ctx.slot, capped, dropped)
        if win.drop is None:
            win.flags.bitwise_or_(fl)
            if kd is None and win.capped_gradients != "drop":   # (the body path's default: every gradient as before, bit for bit)
                return (gq, vbar, lbar, abar, ubar, None, None, None, None) + tail(None)
            keep = keep_c if kd is None else (keep_c & kd[:, None])
            zd = lambda x: torch.where(keep, x, torch.zeros((), dtype=x.dtype, device=x.device))  # noqa: E731
            return (zd(gq), zd(vbar), zd(lbar), zd(abar), zd(ubar), None, None, None, None) + tail(keep)
        # on_adjoint_flag='drop_world' (on the device, no sync): the droppable bits mark the world for the rest of this window's
        # backward; every cotangent it emits from here back to the window's start is zeroed; other bits are refused as always
        # a bad record (4) is droppable only for a world whose record of this step overflowed without kTapeImpactCap (the record's
        # own overflow bit, tape.h kTapeOverflow = 1 << 0: the forward held the world, so its gradient through this step is not usable);
        # impact sweep cap (16) is droppable only when the record carries both kTapeOverflow and kTapeImpactCap (1 << 16)
        rec = ctx.win.rec[ctx.slot]                                   # (nsub, n, words)
        iv = torch.int32 if rec.dtype == torch.float32 else torch.int64   # an int word: a u32 in a float word, zero-extended in a double
        rfl = rec[:, :, win.flag_word].contiguous().view(iv)
        ov = (((rfl & 1) != 0) & ((rfl & win.kTapeImpactCap) == 0)).any(0)
        ic = (((rfl & 1) != 0) & ((rfl & win.kTapeImpactCap) != 0)).any(0)
        droppable = torch.where(ov, win.kDroppable | 4, win.kDroppable)
        droppable = torch.where(ic, droppable | win.kAdjImpactCap, droppable).to(fl.dtype)
        win.drop.bitwise_or_(fl & droppable)
        win.flags.bitwise_or_(fl & ~droppable)
        keep = ((win.drop == 0)[:, None] if kd is None else ((win.drop == 0) & kd)[:, None]) & keep_c
        z = lambda x: torch.where(keep, x, torch.zeros((), dtype=x.dtype, device=x.device))  # noqa: E731
        return (z(gq), z(vbar), z(lbar), z(abar), z(ubar), None, None, None, None) + tail(keep)


class DropDiverged(torch.autograd.Function):
    """identity forward; backward zeroes the rows of the worlds whose cotangents the window drops at `slot` (allow_diverged with
    diverged_grad="drop": the world's last diverged step and every earlier one). On the stage-2 object path (objects without pairs with
    the body) it sits on the objects' step inputs, so a diverged world's object gradient is dropped with its body's."""
    @staticmethod
    def forward(ctx, x, win, slot):
        ctx.win, ctx.slot = win, slot
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        kd = ctx.win.keep_grad(ctx.slot)
        if kd is None or g is None:
            return g, None, None
        return torch.where(kd.view(-1, *([1] * (g.dim() - 1))), g, torch.zeros((), dtype=g.dtype, device=g.device)), None, None


def _qmul4(a, b):   # [..., 4] wxyz (objects14_gpu._qmul's)
    from diffneusim.engine import objects14_gpu
    return objects14_gpu._qmul(a, b)


class Step14Obj(torch.autograd.Function):
    """Step14 with free objects coupled to the body (the engine's objects build, docs/free-objects.md): the body and the
    objects step together on the window's tape (each substep's record holds the object block), and the backward is the composed
    adjoint with the objects' reverse inside it. The objects' state: oq [n, K, 7], ov, ow [n, K, 6]; their cotangents cross the
    binding in the tangent chart (ObjStep's charts). obj: dict(active, pk, goff, geoms) (Data's tables).
      q1, v1, lce1, a1, warm1, oq1, ov1, ow1 = Step14Obj.apply(q, v, lce, a, u, warm, oq, ov, ow, eng, win, chart, obj)
    With the model's sensors (sens), their values at the body's (q1, v1) are a ninth output, as Step14's sixth."""
    @staticmethod
    def forward(ctx, q, v, lce, a, u, warm, oq, ov, ow, eng, win, C, obj, sens=None):
        if eng.timer is not None:   # the engine's timer (Data(m, n, timer=True)): the forward step's stage
            eng.timer.begin("step")
        slot = win.next_slot()
        oq1, ov1, ow1 = (x.detach().clone().contiguous() for x in (oq, ov, ow))   # stepped in place by the engine
        if eng.impact_option:
            eng.i["flags"].bitwise_and_(~engine14.FLAG_IMPACT_CAP)   # clear any bit from an earlier untaped step before this step ORs into it
        o = eng.control_step(q.detach(), v.detach(), warm, lce.detach(), a.detach(), u.detach(), tape=win.rec[slot],
                             obj=dict(q=oq1, v=ov1, warm=ow1, active=obj["active"], pk=obj["pk"], goff=obj["goff"], geoms=obj["geoms"],
                                      contact=obj.get("contact")))   # (the opt-in contact output, forward only: Data's object_contact)
        q1, v1, l1, a1, w1 = (o[k].clone() for k in ("qpos", "qvel", "lce", "a", "warm"))
        if eng.fibre_option:
            win.note_fibre(slot, o["flags"])
        if eng.impact_option:
            win.note_impact(slot, o["flags"])
        win.mark_diverged(q1, v1, l1, a1, slot)
        win.mark_diverged_objects(oq1, ov1, slot)
        ctx.coupled = o["coupled"].clone()   # [nsub, n]: the substeps' coupled masks (the capped rule)
        ctx.sens = sens
        if sens is None:
            ctx.save_for_backward(q.detach(), a.detach(), u.detach(), q1, l1, oq.detach(), oq1)
        else:   # (Step14's rule: an output nothing reads gets None)
            s1 = sens.forward(q1, v1, torch.empty(q1.shape[0], sens.nsd, dtype=q1.dtype, device=q1.device))
            ctx.save_for_backward(q.detach(), a.detach(), u.detach(), q1, l1, oq.detach(), oq1, v1)
            ctx.set_materialize_grads(False)
        ctx.eng, ctx.win, ctx.slot, ctx.C, ctx.pk = eng, win, slot, C, obj["pk"]
        ctx.mark_non_differentiable(w1, ow1)
        if eng.timer is not None:
            eng.timer.end("step")
        return (q1, v1, l1, a1, w1, oq1, ov1, ow1) if sens is None else (q1, v1, l1, a1, w1, oq1, ov1, ow1, s1)

    @staticmethod
    def backward(ctx, gq1, gv1, gl1, ga1, gw1, goq1, gov1, gow1, *gs1):
        if ctx.eng.timer is None:
            return Step14Obj._backward(ctx, gq1, gv1, gl1, ga1, gw1, goq1, gov1, gow1, *gs1)
        ctx.eng.timer.begin("adjoint")
        g = Step14Obj._backward(ctx, gq1, gv1, gl1, ga1, gw1, goq1, gov1, gow1, *gs1)
        ctx.eng.timer.end("adjoint")
        return g

    @staticmethod
    def _backward(ctx, gq1, gv1, gl1, ga1, gw1, goq1, gov1, gow1, *gs1):
        q, a0, u, q1, l1, oq, oq1 = ctx.saved_tensors[:7]
        z = lambda ref: torch.zeros_like(ref)  # noqa: E731
        g1 = gq1.contiguous() if gq1 is not None else z(q1)
        wv = gv1.contiguous() if gv1 is not None else torch.zeros(q.shape[0], ctx.C.nv, dtype=q.dtype, device=q.device)
        if ctx.sens is not None and gs1[0] is not None:   # the sensors' cotangent into the body's q1 and v1 (one launch)
            g1, wv = ctx.sens.backward(q1, ctx.saved_tensors[7], gs1[0], g1, wv)
        wl = gl1.contiguous() if gl1 is not None else z(l1)
        wa = ga1.contiguous() if ga1 is not None else z(a0)
        goq1 = z(oq1) if goq1 is None else goq1
        gov1 = z(oq1[..., :6]) if gov1 is None else gov1
        q1c = torch.cat([oq1[..., 3:4], -oq1[..., 4:7]], -1)                          # q1's conjugate (on the device: no host copy)
        dbar1 = 0.5 * _qmul4(q1c, goq1[..., 3:7])[..., 1:]                            # the chart out (q1 unit)
        obar = torch.cat([goq1[..., 0:3], dbar1, gov1], -1).contiguous()
        gq, vbar, lbar, abar, ubar, flags = ctx.eng.adjoint_mus_raw(ctx.win.rec[ctx.slot], a0, u, l1, q, q1, g1, wv, wl, wa,
                                                                    obj=(ctx.pk, obar))
        qn = oq[..., 3:7] / oq[..., 3:7].norm(dim=-1, keepdim=True)
        zero = torch.zeros_like(obar[..., :1])
        gquat = (2.0 / oq[..., 3:7].norm(dim=-1, keepdim=True)) * _qmul4(qn, torch.cat([zero, obar[..., 3:6]], -1))   # the chart in
        goq = torch.cat([obar[..., 0:3], gquat], -1)
        gov = obar[..., 6:12]
        fl = flags[0]
        for k in range(1, flags.shape[0]):
            fl = fl | flags[k]
        win = ctx.win
        kd = win.keep_grad(ctx.slot)          # a diverged world's cotangents (allow_diverged, "drop"), body and objects alike (Step14's rule)
        if kd is not None:                    # (the adjoint's own flags on its dropped steps are not checked: Step14's reason)
            fl = torch.where(kd, fl, torch.zeros((), dtype=fl.dtype, device=fl.device))
        if win.drop is None:
            win.flags.bitwise_or_(fl)
        else:   # on_adjoint_flag='drop_world', Step14's rule: a world the forward held for overflow without kTapeImpactCap (contact
            # capacity, support slots, impact impulse past NFIRE, sphere inside ellipsoid) is dropped with reason 4, and one held for
            # the impact phase's sweep cap (kTapeOverflow | kTapeImpactCap) is dropped with reason 16, body and objects alike, from this
            # step back to the window's start; replay mismatches (1, 2) as always
            rec = ctx.win.rec[ctx.slot]
            iv = torch.int32 if rec.dtype == torch.float32 else torch.int64
            rfl = rec[:, :, win.flag_word].contiguous().view(iv)
            ov = (((rfl & 1) != 0) & ((rfl & win.kTapeImpactCap) == 0)).any(0)
            ic = (((rfl & 1) != 0) & ((rfl & win.kTapeImpactCap) != 0)).any(0)
            droppable = torch.where(ov, win.kDroppable | 4, win.kDroppable)
            droppable = torch.where(ic, droppable | win.kAdjImpactCap, droppable).to(fl.dtype)
            win.drop.bitwise_or_(fl & droppable)
            win.flags.bitwise_or_(fl & ~droppable)
        capped, dropped = win.capped_mask(ctx.slot, ctx.coupled)
        keep = win.note_capped(ctx.slot, capped, dropped)
        if kd is not None:
            keep = keep & kd[:, None]
        if win.drop is not None:
            keep = keep & (win.drop == 0)[:, None]
        z = lambda x: torch.where(keep if x.dim() == 2 else keep[:, :, None], x, torch.zeros((), dtype=x.dtype, device=x.device))  # noqa: E731
        return ((z(gq), z(vbar), z(lbar), z(abar), z(ubar), None, z(goq), z(gov), None, None, None, None, None)
                + ((None,) if ctx.sens is not None else ()))
