"""The viewer's live simulation on the shipped CPU engine (core/cpu_engine: the GPU engine's own kernels through the fiber shim), labelled.
LiveSim14 has the interface the viewer drives (reset, set_pin, step, finite, q_np, act_np, contact_np and the attributes it reads) and runs a
shipped muscle body (models/BODIES.toml) on its paper build (the body's tag) and its muscle case, one 2 ms substep per step, u held between
steps.
  - The start state is the viewer's pose, v = 0, warm 0, a = A0, and the fibres at k_mus_equil's equilibrium (8 rounds, as the training
    env's reset).
  - Precision: f32 (the production engine's) unless DN_VIEW_CPU_F64=1.
  - Not wired: the contact-force arrows (ncon = 0 here) and PD actuators (the muscle bodies have none).
  - The CPU engine library is built once per source or compiler change into $XDG_CACHE_HOME/diffneusim/cpu_engine (default
    ~/.cache/diffneusim; needs a C++ compiler, CXX)."""
import os
import re
import pathlib
import shutil
import subprocess

import numpy as np

from diffneusim._paths import ROOT
from diffneusim.model import body_info, body_of
from diffneusim.model.case import read_case

LABEL = "D16 engine on the CPU (the GPU kernels through the fiber shim)"


def _body(dnmodel_path):
    """the shipped muscle body at this path, as (name, its BODIES.toml entry), or None"""
    name = body_of(dnmodel_path) if dnmodel_path else None
    if name is None:
        return None
    b = body_info(name)
    return (name, b) if "tag" in b else None


class LiveSim14:
    A0 = 0.05            # the training env's baseline activation (GpuFullBodyVecEnv.A0)
    fixed_dt = 0.002     # the law's substep: the viewer sets its sim dt to this
    backend = "cpu-d16"
    pd = None

    @staticmethod
    def accepts(dnmodel_path):
        """a shipped muscle body (models/BODIES.toml)"""
        return _body(dnmodel_path) is not None

    @staticmethod
    def available(dnmodel_path):
        b = _body(dnmodel_path)
        return b is not None and (b[1]["case"] / "case.bin").exists() and shutil.which(os.environ.get("CXX", "c++")) is not None

    def __init__(self, dnmodel_path, jm, q0_np):
        hit = _body(dnmodel_path)
        assert hit is not None, f"live14: {dnmodel_path} is not a shipped muscle body (models/BODIES.toml)"
        name, b = hit
        from diffneusim.engine import x14cpu
        from diffneusim.engine import build_tag as BT
        tag, case = b["tag"], b["case"]
        header = ROOT / "core" / "soft" / "gpu" / "generated" / f"body_{tag}.cuh"
        V = {k: int(v) for k, v in re.findall(r"^#define D16_BODY_(\w+) (\d+)\s*$", header.read_text(), re.M)}
        self._quats = (3, V["BQ0"], V["BQ1"])           # the root's and the two balls' quaternion addresses (d16_body.QUATS)
        flags = ["-DD16_X14_MILLARD"] if "law" in read_case(case) else []
        CE = ROOT / "core" / "cpu_engine"
        src = [CE / "x14_cpu.cpp", CE / "fiber" / "cuda_runtime.h", CE / "build.sh", header]
        from diffneusim import _cache                   # the user's build cache (XDG_CACHE_HOME), never the package
        out = _cache.root() / "cpu_engine" / BT.tag(ROOT, src, [tag] + flags + _cache.compiler(os.environ.get("CXX", "c++")))
        lib = out / f"libx14cpu_{tag}.so"
        if not lib.exists():
            print(f"live14: building the CPU engine for {name} into {out} (once per source change)", flush=True)
            subprocess.run(["bash", str(CE / "build.sh"), tag, str(out)] + flags, check=True, capture_output=True)
        assert lib.exists(), lib
        self.prec = 1 if os.environ.get("DN_VIEW_CPU_F64", "0") == "1" else 0
        self.E = x14cpu.X14Cpu(lib, case, self.prec)
        self.ft = self.E.ft
        self.nq, self.nv, self.nm, self.ncon = self.E.nq, self.E.nv, self.E.nm, 0
        assert (self.nq, self.nv) == (V["NQ"], V["NV"]), ((self.nq, self.nv), V["NQ"], V["NV"])
        self.has_muscle = True
        self.label = f"{LABEL}, {name}" + (" f64" if self.prec else " f32")
        self.jm = jm
        self.dt = self.fixed_dt
        lo_case = np.asarray(self.E.keep[1], np.float64)   # TABLE[1] = lopt, in the case's muscle order
        from diffneusim.viz.dnrec_io import muscle_l_opts
        lo_model = np.asarray(muscle_l_opts(jm), np.float64)
        assert lo_model.shape == lo_case.shape and float(np.abs(lo_model - lo_case).max()) < 1e-6,             "live14: the case's l_opt is not the model's (env14.install_equil14's check)"
        self.l_opt = lo_case.astype(self.ft)
        self.q0_np = np.array(q0_np, dtype=np.float64)
        assert self.q0_np.shape == (self.nq,), f"live14: q0 has {self.q0_np.shape}, the engine nq {self.nq}"
        self.excitation, self.excitation_vec, self.pin, self.n_steps = 0.0, None, None, 0
        self.reset()

    def _law_q(self, q):
        """env14.old_to_law's q: the root and the two ball quaternions normalized"""
        q = np.array(q, dtype=np.float64)
        for k in self._quats:
            q[k:k + 4] = q[k:k + 4] / np.linalg.norm(q[k:k + 4])
        return q

    def reset(self):
        self.n_steps = 0
        self.q = self._law_q(self.q0_np).astype(self.ft).reshape(1, -1)
        self.v = np.zeros((1, self.nv), self.ft)
        self.w = np.zeros((1, self.nv), self.ft)
        self.a = np.full((1, self.nm), self.A0, self.ft)
        self._apply_pin()
        n = int(os.environ.get("DN_VIEW_FIBER_INIT_ITERS", "8"))
        seed = self.l_opt.reshape(1, -1).copy()
        self.lce = self.E.equil(self.q, seed, self.a, outer=n) if n > 0 else seed

    def set_pin(self, q_idx=None, q_val=None, v_idx=None):
        """as LiveSim.set_pin: hold coordinates kinematically and zero their velocity dofs (here in the law's chart; zero is zero in both)"""
        if q_idx is None:
            self.pin = None
            return
        qi, qv = np.asarray(q_idx, np.int64), np.asarray(q_val, np.float64)
        vi = np.asarray(v_idx if v_idx is not None else [], np.int64)
        assert qi.shape == qv.shape and (qi.size == 0 or (qi.min() >= 0 and qi.max() < self.nq)) and (vi.size == 0 or (vi.min() >= 0 and vi.max() < self.nv))
        self.pin = dict(q_idx=qi, v_idx=vi, q_val=qv)
        self._apply_pin()

    def set_pd_targets(self, q_np):
        raise AssertionError("live14: the muscle bodies have no PD actuators")

    def _apply_pin(self):
        p = self.pin
        if p is None:
            return
        self.q[0, p["q_idx"]] = p["q_val"]
        self.v[0, p["v_idx"]] = 0.0

    def step(self, dt):
        assert abs(dt - self.fixed_dt) < 1e-12, f"live14: the engine steps the law's {self.fixed_dt} s substep, the viewer asked {dt}"
        if self.excitation_vec is not None:
            u = np.clip(np.asarray(self.excitation_vec, np.float64).reshape(1, self.nm), 0.0, 1.0).astype(self.ft)
        else:
            u = np.full((1, self.nm), float(self.excitation), self.ft)
        (self.q, self.v, self.w, self.lce, self.a), _, _ = self.E.run(self.q, self.v, self.w, self.lce, self.a, u, steps=1, nsub=1)
        self._apply_pin()
        self.n_steps += 1

    def finite(self):
        return bool(np.isfinite(self.q).all())

    def q_np(self):
        return np.asarray(self.q, np.float64).reshape(-1)

    def act_np(self):
        return np.asarray(self.a, np.float64).reshape(-1)

    def contact_np(self):
        return None
