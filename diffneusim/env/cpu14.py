"""env14's CPU backend (feat/d16-taskwalk step 5, the Mac dry-run; E0_ENV14_BACKEND=cpu): Engine14's interface on the CPU engine
(tools/d16_unify/cpu_engine: the GPU binding's own kernels, x14_engine_kernels.cuh, through the fiber shim). Forward only: there is no CPU
adjoint, so env14 refuses a gradient-enabled step on it. The engine's dtype is the env's tensors' (float32 by default) and its device the
CPU. E0_ENV14_CPU_LIB names the built library (tools/d16_unify/cpu_engine/build.sh TAG DIR; the body's tag must match D16_BODY)."""
import importlib.util

import numpy as np
import torch

from diffneusim._paths import ROOT as _ROOT  # (3a) the repo root
_s = importlib.util.spec_from_file_location("x14cpu", _ROOT / "engine" / "x14cpu.py")
X = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X)
# engine14.EQUIL_DT_MILLARD, EQUIL_POLISH_MILLARD (the review's decision (a), 11-05; MILLARD14.md gate 6), written out here because engine14 loads the
# CUDA extension at import; tools/millard_m0/cpu_millard_gate.py asserts they equal engine14's
EQUIL_DT_MILLARD, EQUIL_POLISH_MILLARD = (0.1, 2.0), 4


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
        assert self.E.has_flags, f"{lib} predates the flag word (x14cpu_run_flags, 11-11): rebuild the CPU engine with build.sh"
        self.case = X.KG.load_case(case_dir)
        # a Millard case (11-17, M0) runs on a Millard build of the CPU engine (X14Cpu asserts the pairing); its reset is engine14's
        # Millard schedule, so X14_EQUIL_SCHEDULE (the Geyer-root arm) is refused here as engine14 refuses it
        self.millard, self.equil_schedule, self.equil_log, self.equil_kfib = X.KG.is_millard(self.case), None, [], X.KFIB
        assert self.millard == self.E.millard
        import os
        # X14_MILLARD_EQUIL_SCHEDULE (2026-11-18; engine14's option, OFF by default): a Millard case's reset as these launches instead of
        # the Millard schedule, mirrored here so a CPU dry run follows the same reset (at the CPU engine's own precision)
        msch = os.environ.get("X14_MILLARD_EQUIL_SCHEDULE", "")
        self.millard_schedule = [(int(r), float(d)) for r, d in (x.split(":") for x in msch.split(","))] if msch else None
        assert self.millard_schedule is None or (self.millard and all(r >= 1 and d > 0 for r, d in self.millard_schedule)), \
            f"X14_MILLARD_EQUIL_SCHEDULE={msch!r}: Millard cases only, rounds >= 1, dt > 0 (engine14)"
        self.n, self.dt = n, dtype
        self.ext = CpuExt(self.E)
        self.calls = dict(control_step=0, equil=0)
        # the engine's flag word per world, as engine14's i["flags"]: OR-ed over every control step since zero_flags() (the CPU engine
        # runs the binding's tail14, so the bits are the binding's: kFlagOverflow 1, kFlagCap 4, kFlagHandOverflow 256, ...)
        self.i = dict(flags=torch.zeros(n, dtype=torch.int32))

    def control_step(self, q, v, warm, lce, a, u, record=False, parts=15, tape=None):
        assert not record and tape is None, "the CPU backend is untaped (forward only)"
        assert not torch.is_grad_enabled(), "the CPU backend has no adjoint: run the dry-run under no_grad"
        outs, stats, _, fl = self.E.run_flags(*(x.detach().numpy() for x in (q, v, warm, lce, a, u)))
        self.calls["control_step"] += 1
        assert fl.max(initial=0) < 2 ** 31, "a flag bit above the int32 word"
        self.i["flags"] |= torch.from_numpy(fl.astype(np.int32))
        t = [torch.from_numpy(x).to(self.dt) for x in outs]
        return dict(qpos=t[0], qvel=t[1], warm=t[2], lce=t[3], a=t[4], stats=torch.from_numpy(stats[:, 0]), flags=self.i["flags"])

    def zero_flags(self):
        self.i["flags"].zero_()

    def equil_lce(self, q, lce, a0, mask, outer=8, out=None):
        assert bool(mask.all()), "the CPU backend equilibrates every world"
        if self.millard and self.millard_schedule is not None:   # engine14's X14_MILLARD_EQUIL_SCHEDULE: its launches, the first from the seed
            assert int(outer) == 8, f"X14_MILLARD_EQUIL_SCHEDULE with outer {outer}: the schedule sets the rounds"
            r = lce.numpy()
            for k, d in self.millard_schedule:
                r = self.E.equil(q.numpy(), r, a0.numpy(), int(k), dt=d)
            r = torch.from_numpy(r).to(self.dt)
            if not self.equil_log:
                self.equil_log.extend(self.millard_schedule)
            self.calls["equil"] += 1
            if out is None:
                return r
            out.copy_(r)
            return out
        if self.millard:   # engine14.equil_lce's Millard path: `outer` rounds at EQUIL_DT_MILLARD[0], then EQUIL_POLISH_MILLARD in place at [1]
            r0 = self.E.equil(q.numpy(), lce.numpy(), a0.numpy(), int(outer), dt=EQUIL_DT_MILLARD[0])
            r = torch.from_numpy(self.E.equil(q.numpy(), r0, a0.numpy(), EQUIL_POLISH_MILLARD, dt=EQUIL_DT_MILLARD[1])).to(self.dt)
            if len(self.equil_log) < 2:
                self.equil_log += [(int(outer), EQUIL_DT_MILLARD[0]), (EQUIL_POLISH_MILLARD, EQUIL_DT_MILLARD[1])]
            self.calls["equil"] += 1
            if out is None:
                return r
            out.copy_(r)
            return out
        r = torch.from_numpy(self.E.equil(q.numpy(), lce.numpy(), a0.numpy(), int(outer))).to(self.dt)
        if len(self.equil_log) < 2:
            self.equil_log.append((int(outer), 0.002))
        self.calls["equil"] += 1
        if out is None:
            return r
        out.copy_(r)
        return out

    def equil_residual(self, q, lce, a0, mask):
        return (torch.from_numpy(self.E.equil(q.numpy(), lce.numpy(), a0.numpy(), 1)).to(self.dt) - lce).abs()
