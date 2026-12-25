"""The viewer's live simulation on the shipped CPU engine (core/cpu_engine: the GPU engine's own kernels through the fiber shim), labelled.
LiveSim14 has the interface the viewer drives (reset, set_pin, step, finite, q_np, act_np, contact_np and the attributes it reads) and runs
a shipped muscle body (models/BODIES.toml, or a MODEL_BLOCKS copy of one) or an outside body directory holding body.toml (or a .dnmodel
inside it) on its build and muscle case, one substep per step, u held between steps: the model file's timestep (its option block's
"timestep" and "nsub", under Model.load's checks; the library is built with them), else the law's 2 ms. fixed_dt is the library's readback.
  - The start state is the viewer's pose, v = 0, warm 0, a = A0, and the fibres at the model's reset as dn.reset runs it on the GPU
    (cpu14.reset_launches from its options reset_rounds, reset_schedule and reset_f32: a Millard body's rounds at 0.1 s and 2 s, on
    float64 copies in float32).
  - Precision: f32 (the production engine's) unless DN_VIEW_CPU_F64=1 (a viewer setting, as Data's dtype is the training state's; the
    label the viewer prints names it).
  - Not wired: the contact-force arrows (ncon = 0 here) and PD actuators (the muscle bodies have none).
  - The CPU engine library is built once per source or compiler change into $XDG_CACHE_HOME/diffneusim/cpu_engine (default
    ~/.cache/diffneusim; needs a C++ compiler, CXX)."""
import json
import os
from diffneusim.options import OPTIONS as _OPT
import re
import pathlib
import shutil

import numpy as np

from diffneusim._paths import ROOT
from diffneusim.model import find_body_spec, model_option
from diffneusim.model.case import read_case

LABEL = "D16 engine on the CPU (the GPU kernels through the fiber shim)"


def _body(dnmodel_path):
    """the muscle body at this path (a shipped body in models/BODIES.toml, a MODEL_BLOCKS copy of one, or an outside body directory holding
    body.toml / a .dnmodel inside it), as (spec, model_file), or None"""
    hit = find_body_spec(dnmodel_path) if dnmodel_path else None
    if hit is None or "tag" not in hit[0]:
        return None
    return hit


def library(dnmodel_path, read=False):
    """the CPU engine library of the muscle body at this path, built on first use: dict(lib, case, name, mopt, law (its JSON's path), sizes (NQ, NV, ...),
    quats (the q addresses of its quaternions), root (it has a free root), sub (the model's (timestep, nsub) or None)). read: with the per-muscle read, on
    a Millard case (a Geyer case has none), by any compiler, as the walking reads are built (cpu_lib)"""
    hit = _body(dnmodel_path)
    assert hit is not None, (
        f"live14: {dnmodel_path} is neither a shipped muscle body (models/BODIES.toml) nor an outside body directory (body.toml)")
    spec, model_file = hit
    name, case = spec["name"], spec["case"]
    mopt = model_option(model_file)
    floor = mopt.get("floor")
    tags = [spec["tag"], *spec.get("floors", [])]
    tag = spec["tag"] if floor is None else next((t for t in tags if t.endswith("_" + floor)), None)
    assert tag is not None, f"live14: {model_file}: no floor {floor!r} among {name}'s builds {tags}"
    if spec["external"]:
        from diffneusim.engine import gen_body
        hdr = gen_body.ensure_headers(spec["laws"][tag], case, spec["model"], build=spec["build"])
        header, x14_header, header_root, headers = hdr["body"], hdr["x14"], hdr["header_root"], hdr["headers"]
    else:
        header = ROOT / "core" / "soft" / "gpu" / "generated" / f"body_{tag}.cuh"
        x14_header = ROOT / "core" / "soft" / "gpu" / "generated" / f"x14_soft_{tag}.cuh"
        header_root, headers = None, ()
    ht = header.read_text()
    V = {k: int(v) for k, v in re.findall(r"^#define D16_BODY_(\w+) (\d+)\s*$", ht, re.M)}
    if re.search(r"^#define D16_BODY_BALLS\b", ht, re.M):
        xt = x14_header.read_text()
        bq_m = re.search(r"constexpr int kBallQ\[(\d+)\] = \{([^}]*)\};", xt)
        assert bq_m is not None, f"{x14_header}: missing kBallQ under D16_BODY_BALLS"
        bq = [int(x) for x in bq_m.group(2).split(",")]
        assert len(bq) == int(bq_m.group(1)) == max(1, V["NBALL"]), (x14_header.name, bq, V["NBALL"])
        root = () if re.search(r"^#define D16_BODY_NOFREE_ROOT\b", xt, re.M) else (3,)   # a non-free root has no quaternion of its own
        quats = (*root, *bq[:V["NBALL"]])     # the root's and the balls' quaternion addresses (d16_body.QUATS)
    else:
        quats = (3, V["BQ0"], V["BQ1"])       # the root's and the two balls' quaternion addresses (d16_body.QUATS)
    flags = ["-DD16_X14_MILLARD"] if "law" in read_case(case) else []
    flags += ["-DD16_X14_MUSCLE_READ"] if read and flags else []
    # the model's substeps (its option block's timestep and nsub) and control step, as Model.load checks them; an X14_TIMESTEP /
    # X14_NSUB / X14_CONTROL_TIMESTEP already set in the process must be the model's (cpu_lib.build adds the first two too)
    from diffneusim import options
    sub = (float(mopt["timestep"]), int(mopt["nsub"])) if "timestep" in mopt else None
    got = options.substeps()
    assert got is None or got == sub, (f"live14: X14_TIMESTEP / X14_NSUB {got} are set in this process, but {model_file} has "
                                       f"{'no substep option' if sub is None else sub}: the viewer runs the model's substep")
    ctl, mctl = _OPT.get("X14_CONTROL_TIMESTEP"), mopt.get("control_timestep")
    assert ctl is None or (mctl is not None and float(ctl) == float(mctl)), (
        f"live14: X14_CONTROL_TIMESTEP={ctl!r} is set in this process, but {model_file} has "
        f"{'no control_timestep' if mctl is None else repr(mctl)}: the viewer runs the model's")
    if sub is not None:
        options.check_substep_law(sub[0], sub[1], mopt.get("control_timestep"), json.loads(pathlib.Path(spec["laws"][tag]).read_text()),
                                  str(model_file))
        flags += options.substep_flags(sub)
    from diffneusim.engine import cpu_lib            # the user's build cache (XDG_CACHE_HOME), never the package
    lib = cpu_lib.build(tag, flags, no_varinit=read or _OPT.get("DN_CPU_NO_VARINIT", "0") == "1",
                        header_root=header_root, headers=headers)
    return dict(lib=lib, case=case, name=name, mopt=mopt, law=spec["laws"][tag], sizes=V, quats=quats, sub=sub,
                root=re.search(r"^#define D16_BODY_NOFREE_ROOT\b", x14_header.read_text(), re.M) is None)


class LiveSim14:
    A0 = 0.05            # the training env's baseline activation (GpuFullBodyVecEnv.A0)
    fixed_dt = 0.002     # the law's substep; an instance's is its library's (the model's timestep): the viewer sets its sim dt to it
    backend = "cpu-d16"
    pd = None

    @staticmethod
    def accepts(dnmodel_path):
        """a shipped muscle body (models/BODIES.toml) or an outside muscle body directory holding body.toml (or a .dnmodel inside it)"""
        return _body(dnmodel_path) is not None

    @staticmethod
    def available(dnmodel_path):
        hit = _body(dnmodel_path)
        return hit is not None and (hit[0]["case"] / "case.bin").exists() and shutil.which(os.environ.get("CXX", "c++")) is not None

    def __init__(self, dnmodel_path, jm, q0_np):
        from diffneusim.engine import x14cpu
        L = library(dnmodel_path)
        lib, case, name, mopt, V, sub, self._quats = (L[k] for k in ("lib", "case", "name", "mopt", "sizes", "sub", "quats"))
        self.prec = 1 if _OPT.get("DN_VIEW_CPU_F64", "0") == "1" else 0
        self.E = x14cpu.X14Cpu(lib, case, self.prec)
        self.ft = self.E.ft
        self.nq, self.nv, self.nm, self.ncon = self.E.nq, self.E.nv, self.E.nm, 0
        assert (self.nq, self.nv) == (V["NQ"], V["NV"]), ((self.nq, self.nv), V["NQ"], V["NV"])
        self.has_muscle = True
        self.label = f"{LABEL}, {name}" + (" f64" if self.prec else " f32")
        self.jm = jm
        self.reset_rounds = int(mopt.get("reset_rounds", 8))   # the model's (a shipped body: 8)
        from diffneusim.engine import cpu14
        compliant = bool(not np.all(np.asarray(read_case(case)["rigid"]) != 0))
        self.reset_plan = cpu14.reset_launches(self.E.millard, compliant, self.prec == 0, self.reset_rounds, mopt.get("reset_schedule"),
                                               bool(mopt.get("reset_f32", False)), self.E.law_timestep())
        self.E64 = x14cpu.X14Cpu(lib, case, 1) if self.reset_plan[1] else None   # the reset's float64 rounds (dn.reset's)
        self.fixed_dt = self.E.timestep()   # the substep the library runs (the model's, else the law's), which step() takes
        assert self.fixed_dt == (sub[0] if sub is not None else self.E.law_timestep()), (self.fixed_dt, sub, self.E.law_timestep())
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
        seed = self.l_opt.reshape(1, -1).copy()
        from diffneusim.engine import cpu14
        self.lce = cpu14.reset_lce(self.E, self.q, seed, self.a, *self.reset_plan, E64=self.E64)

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
        assert abs(dt - self.fixed_dt) < 1e-12, f"live14: the engine steps the model's {self.fixed_dt} s substep, the viewer asked {dt}"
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
