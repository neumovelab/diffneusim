"""env14's CPU backend (E0_ENV14_BACKEND=cpu): Engine14's interface on the CPU engine (core/cpu_engine: the GPU binding's own
kernels, x14_engine_kernels.cuh, through the fiber shim). Forward only: there is no CPU
adjoint, so env14 refuses a gradient-enabled step on it. The engine's dtype is the env's tensors' (float32 by default) and its device the
CPU. E0_ENV14_CPU_LIB names the built library (diffneusim.engine.cpu_lib.build(tag, ...); the body's tag must match D16_BODY)."""
import importlib.util
import math
from diffneusim.options import OPTIONS as _OPT, parse_schedule

import numpy as np
import torch

from diffneusim._paths import ROOT as _ROOT  # the package directory
_s = importlib.util.spec_from_file_location("x14cpu", _ROOT / "engine" / "x14cpu.py")
X = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X)
# engine14.EQUIL_DT_MILLARD, EQUIL_POLISH_MILLARD, written out here because engine14 loads the
# CUDA extension at import; a development gate asserts they equal engine14's
EQUIL_DT_MILLARD, EQUIL_POLISH_MILLARD = (0.1, 2.0), 4


def equil_residual_refusal(h, law):
    """the message of engine14's and this module's equil_residual at a substep under the law's"""
    return (f"equil_residual: one round of the fibre solve at the step's substep {h!r} s runs on the reset's kernel, which takes a dt of the "
            f"law's timestep {law!r} s or more (a static reset): a model whose option block sets a shorter timestep has no such residual. "
            f"For the fibre state after a reset at this substep, step the model and read lce")


def reset_launches(millard, compliant, f32, rounds=8, schedule=None, reset_f32=False, dt_law=0.002):
    """dn.reset's fibre equilibrium as the GPU engine runs it (engine14.Engine14.equil_lce), for the CPU engine: (launches, f64), the
    launches [(rounds, dt)] of k_mus_equil (the first from the seed, the rest in place) and whether they run on float64 copies rounded
    to float32 once at the end. millard: the case's law; compliant: at least one compliant muscle; f32: the engine's precision is
    float32; rounds, schedule, reset_f32: the model's options reset_rounds, reset_schedule ([[rounds, dt], ...] or None) and reset_f32;
    dt_law: the law's timestep (the Geyer default's dt)."""
    dt_law = float(dt_law)
    assert math.isfinite(dt_law) and dt_law > 0, f"dt_law {dt_law}"
    assert not reset_f32 or millard, "reset_f32 is the Millard reset's option (Model.load, engine14 refuse it on a Geyer law)"
    if schedule is not None:
        assert int(rounds) == 8, f"reset_schedule with reset_rounds {rounds}: the schedule sets the rounds"
        sch = [(int(r), float(d)) for r, d in schedule]
        assert sch and all(r >= 1 and math.isfinite(d) and d >= dt_law for r, d in sch), (
            f"{sch}: rounds >= 1, a finite dt at least the law's {dt_law} (the GPU's equil_t refuses less)")
        return sch, bool(millard and compliant and f32 and not reset_f32)
    assert not reset_f32, "reset_f32 sets the precision of reset_schedule's rounds: set the schedule too"
    assert int(rounds) >= 1, f"reset_rounds {rounds}: at least 1 (the GPU's equil_t refuses 0)"
    if not millard:
        return [(int(rounds), float(dt_law))], False
    return [(int(rounds), EQUIL_DT_MILLARD[0]), (EQUIL_POLISH_MILLARD, EQUIL_DT_MILLARD[1])], bool(compliant and f32)


def reset_lce(E, q, lce, a0, launches, f64, E64=None):
    """reset_launches' launches on the CPU engine E (an X14Cpu): q [n, nq] (the law chart), lce (the seed) and a0 [n, nm] -> lce [n, nm]
    in E's precision. f64: on E64, the same library and case at float64 (X14Cpu(lib, case, 1)), rounded to E's precision once at the
    end, as the GPU engine's float32 Millard reset runs its rounds."""
    assert not f64 or (E64 is not None and E64.prec == 1 and E.prec == 0), "f64 rounds: E64 is the float64 engine of a float32 E"
    assert launches and all(int(k) >= 1 and math.isfinite(d) and d > 0 for k, d in launches), launches
    X = E64 if f64 else E
    q, a0, r = (np.ascontiguousarray(x, dtype=X.ft) for x in (q, a0, lce))
    for k, d in launches:
        r = X.equil(q, r, a0, int(k), dt=d)
    return r.astype(E.ft)


class CpuExt:
    """the binding's act / act_vjp signatures (lists of [n, NM] tensors, in place)"""

    def __init__(self, E):
        self.E = E

    def act(self, b, dt):
        b[2].copy_(torch.from_numpy(self.E.act(b[0].numpy(), b[1].numpy(), dt)))

    def act_vjp(self, b, dt):
        ub, ab = self.E.act_vjp(b[0].numpy(), b[1].numpy(), b[2].numpy(), dt)
        b[3].copy_(torch.from_numpy(ub))
        b[4].copy_(torch.from_numpy(ab))


class CpuEngine14:
    def __init__(self, n, dtype, case_dir, lib):
        self.E = X.X14Cpu(lib, case_dir, 1 if dtype == torch.float64 else 0)
        assert self.E.has_flags, f"{lib} predates the flag word (x14cpu_run_flags): rebuild the CPU engine with build.sh"
        self.case = X.KG.load_case(case_dir)
        # a Millard case runs on a Millard build of the CPU engine (X14Cpu asserts the pairing); its reset is engine14's Millard schedule.
        # X14_EQUIL_SCHEDULE (engine14's Geyer-root reset, unset by default): a Geyer case's reset as these launches, mirrored here; a
        # Millard case refuses it, as engine14 does
        self.millard, self.equil_log, self.equil_kfib = X.KG.is_millard(self.case), [], X.KFIB
        sch = _OPT.get("X14_EQUIL_SCHEDULE", "")
        self.equil_schedule = parse_schedule("X14_EQUIL_SCHEDULE", sch)
        assert self.equil_schedule is None or not self.millard, f"X14_EQUIL_SCHEDULE={sch!r}: Geyer cases only (engine14)"
        assert self.millard == self.E.millard
        import os
        # X14_MILLARD_EQUIL_SCHEDULE (engine14's option, OFF by default): a Millard case's reset as these launches instead of
        # the Millard schedule, mirrored here so a CPU dry run follows the same reset (a float32 engine's rounds on float64 copies unless
        # X14_MILLARD_RESET_F32, as below)
        msch = _OPT.get("X14_MILLARD_EQUIL_SCHEDULE", "")
        self.millard_schedule = [(int(r), float(d)) for r, d in (x.split(":") for x in msch.split(","))] if msch else None
        assert self.millard_schedule is None or (self.millard and all(r >= 1 and d > 0 for r, d in self.millard_schedule)), \
            f"X14_MILLARD_EQUIL_SCHEDULE={msch!r}: Millard cases only, rounds >= 1, dt > 0 (engine14)"
        self.n, self.dt = n, dtype
        # a float32 engine's Millard reset rounds on float64 copies (engine14's millard_f64_reset), unless X14_MILLARD_RESET_F32 keeps a
        # schedule's at float32
        r32 = _OPT.get("X14_MILLARD_RESET_F32", "0")
        assert r32 in ("0", "1"), f"X14_MILLARD_RESET_F32={r32!r}: 0 or 1"
        self.reset_f32 = r32 == "1"
        assert not self.reset_f32 or self.millard_schedule is not None, "X14_MILLARD_RESET_F32 needs X14_MILLARD_EQUIL_SCHEDULE (engine14)"
        self.compliant = bool(not np.all(np.asarray(self.case["rigid"]) != 0))
        self.lib, self.case_dir, self.E64 = lib, case_dir, None
        self.ext = CpuExt(self.E)
        self.calls = dict(control_step=0, equil=0)
        # the engine's flag word per world, as engine14's i["flags"]: OR-ed over every control step since zero_flags() (the CPU engine
        # runs the binding's tail14, so the bits are the binding's: kFlagOverflow 1, kFlagCap 4, kFlagHandOverflow 256, ...)
        self.i = dict(flags=torch.zeros(n, dtype=torch.int32))

    def control_step(self, q, v, warm, lce, a, u, record=False, parts=15, tape=None, qfrc=None):
        assert not record and tape is None, "the CPU backend is untaped (forward only)"
        assert not torch.is_grad_enabled(), "the CPU backend has no adjoint: run the dry-run under no_grad"
        assert (qfrc is None) != self.E.qfrc_build, "qfrc= is a body with torque actuators' (the law's motors), and that body needs it"
        ns = self.E.nsub()   # the library's substeps (its X14_NSUB flag's, else the law's), whenever this module was imported
        if qfrc is not None:   # [nsub, n, nv]: this control step's applied force (engine14's control_step)
            assert qfrc.shape[0] == ns, f"qfrc [nsub, n, nv]: the CPU engine's control step runs {ns} substeps, got {tuple(qfrc.shape)}"
            self.E.set_qfrc(qfrc.detach().numpy()[None], nsub=ns)
        outs, stats, _, fl = self.E.run_flags(*(x.detach().numpy() for x in (q, v, warm, lce, a, u)), nsub=ns)
        self.calls["control_step"] += 1
        assert fl.max(initial=0) < 2 ** 31, "a flag bit above the int32 word"
        self.i["flags"] |= torch.from_numpy(fl.astype(np.int32))
        t = [torch.from_numpy(x).to(self.dt) for x in outs]
        return dict(qpos=t[0], qvel=t[1], warm=t[2], lce=t[3], a=t[4], stats=torch.from_numpy(stats[:, 0]), flags=self.i["flags"])

    def zero_flags(self):
        self.i["flags"].zero_()

    def equil_lce(self, q, lce, a0, mask, outer=8, out=None):
        """engine14.equil_lce on the CPU engine: reset_launches' launches for this case and the model's options (X14_MILLARD_EQUIL_SCHEDULE
        or X14_EQUIL_SCHEDULE, X14_MILLARD_RESET_F32), a float32 engine's Millard rounds on float64 copies as the GPU engine's"""
        assert bool(mask.all()), "the CPU backend equilibrates every world"
        sch = self.millard_schedule if self.millard else self.equil_schedule
        launches, f64 = reset_launches(self.millard, self.compliant, self.E.prec == 0, int(outer), sch, self.reset_f32, self.E.law_timestep())
        if f64 and self.E64 is None:
            self.E64 = X.X14Cpu(self.lib, self.case_dir, 1)
        r = torch.from_numpy(reset_lce(self.E, q.numpy(), lce.numpy(), a0.numpy(), launches, f64, self.E64)).to(self.dt)
        if not self.equil_log:
            self.equil_log.extend(launches)
        self.calls["equil"] += 1
        if out is None:
            return r
        out.copy_(r)
        return out

    def imbalance(self, q, lce, a0, bound32=False):
        """engine14.Engine14.imbalance on the CPU engine (X14Cpu.imbalance; a library built with -DD16_X14_RESET_READ): in the inputs'
        dtype, whatever the engine's (float64 inputs on a float32 engine read on a float64 copy of it, as Engine14's do)"""
        assert q.dtype == lce.dtype == a0.dtype and q.dtype in (torch.float32, torch.float64), (q.dtype, lce.dtype, a0.dtype)
        prec = 1 if q.dtype == torch.float64 else 0
        if prec == self.E.prec:
            e = self.E
        elif prec == 1:
            if self.E64 is None:
                self.E64 = X.X14Cpu(self.lib, self.case_dir, 1)
            e = self.E64
        else:
            if getattr(self, "E32", None) is None:
                self.E32 = X.X14Cpu(self.lib, self.case_dir, 0)
            e = self.E32
        return torch.from_numpy(e.imbalance(q.numpy(), lce.numpy(), a0.numpy(), bound32))

    def equil_residual(self, q, lce, a0, mask):
        # one round at the step's substep, as engine14.Engine14.equil_residual (DT): the library's (the option's, else the law's), refused
        # below the law's as the GPU engine refuses it
        h = self.E.timestep()
        assert h >= self.E.law_timestep(), equil_residual_refusal(h, self.E.law_timestep())
        return (torch.from_numpy(self.E.equil(q.numpy(), lce.numpy(), a0.numpy(), 1, dt=h)).to(self.dt) - lce).abs()
