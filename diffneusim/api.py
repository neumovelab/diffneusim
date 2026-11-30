"""The engine's public API, after MuJoCo's model / data split, batched and torch-native, over the engine's own kernels.

    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")                      # a shipped body (models/BODIES.toml); floor="rhlsdef_n6t12" picks a contact floor
    m.opt.reset_rounds = 8                              # runtime options (fibre equilibrium, Newton count), see Options
    d = dn.Data(m, n=512)                               # batch-first state on the GPU: q, v, warm, lce, act
    dn.reset(m, d, q0)                                  # pose, v = 0, warm start 0, fibres to their equilibrium
    dn.reset(m, d, q0, lce=dn.load_fibre_state(f, m))   # or fibres set to a recorded state (no equilibrium computed)
    dn.step(m, d, u)                                    # one control step (m.nsub substeps of m.timestep), in place
    tape = dn.Tape(m, d, horizon=64)                    # gradients through step: the autograd Function on a tape window
    q1, v1, lce1, a1, w1 = dn.diff.step(m, tape, q, v, lce, a, u, warm)
    a1 = dn.diff.activation(m, d, u, a)                 # the activation step and its VJP

One muscle body per process: the body build is compiled into the engine extension and read once, when the engine is first imported
(Model.load does that). The Unitree G1 (Model.load("unitree_g1")) is the robot soft law: diffneusim.engine.g1_law / g1_step.
Options come from the model's load arguments and the API (diffneusim.options), never from the environment. Wherever a faster
implementation exists it is the default; the paper's is an explicit option (diffneusim.options.FAST_DEFAULTS).
"""
import dataclasses
import json
import pathlib

import torch

from diffneusim import options as _options
from diffneusim._paths import ROOT


@dataclasses.dataclass
class Options:
    """runtime options (the counterpart of mjModel.opt): set before Data is made"""
    fibre_newton_iters: int = 6          # ENGINE14_KFIB: read when the engine is first imported (set it in Model.load(opt=...))
    reset_rounds: int = 8                # DN_FIBER_INIT_ITERS: the reset equilibrium's rounds
    millard_schedule: tuple = ()         # X14_MILLARD_EQUIL_SCHEDULE: ((rounds, dt), ...) for a Millard case's reset; () = the default
    millard_f32: bool = False            # X14_MILLARD_RESET_F32: run that schedule's rounds at the engine's precision


class Model:
    """a loaded muscle body: sizes, files and options (constant once Data is made)"""

    @classmethod
    def load(cls, body, floor=None, opt=None):
        from diffneusim.model import body_info, read_case
        info = body_info(body)
        assert info.get("tag"), f"{body} has no muscle build (the G1: diffneusim.engine.g1_law)"
        tags = [info["tag"], *info.get("floors", [])]
        tag = info["tag"] if floor is None else next((t for t in tags if t.endswith("_" + floor)), None)
        assert tag is not None, f"{body}: no floor {floor!r} among {tags}"
        opt = opt or Options()
        _options.set(D16_BODY=tag, ENGINE14_KFIB=str(opt.fibre_newton_iters))
        from diffneusim.engine import d16_body as B, engine14 as E   # the first engine import reads the options above
        m = cls()
        m.body, m.build, m.opt = body, tag, opt
        m.model_path, m.case_dir, m.law_path = pathlib.Path(info["model"]), pathlib.Path(info["case"]), B.LAW
        m.case = read_case(m.case_dir)
        m.nq, m.nv, m.nmus = B.NQ, B.NV, B.NM
        m.timestep, m.nsub = E.DT, E.NSUB
        m.law = "millard" if E.KG.is_millard(m.case) else "geyer"
        return m


_CASE = []   # the muscle case the engine extension's device tables hold (set by the first Data): one per process


class Data:
    """the state of n worlds (law chart, batch first) and the engine that steps them. One muscle case per process: the engine
    extension keeps the case's tables in global device memory, so a second Data with another case (e.g. M356R-SRC after M356C-SRC,
    which share one build) would make the first step with the second's case; it is refused."""

    def __init__(self, m, n, dtype=torch.float32, device="cuda"):
        assert device == "cuda", "Data runs on the GPU; the CPU build is diffneusim.engine.cpu14 (forward only)"
        assert torch.cuda.is_available(), "DiffNeuSim needs an NVIDIA GPU with CUDA 12.8 (torch.cuda.is_available() is False)"
        sched = ",".join(f"{r}:{d}" for r, d in m.opt.millard_schedule)
        _options.OPTIONS._d.pop("X14_MILLARD_EQUIL_SCHEDULE", None)
        if sched:
            _options.set(X14_MILLARD_EQUIL_SCHEDULE=sched)
        _options.set(X14_MILLARD_RESET_F32="1" if m.opt.millard_f32 else "0")
        case = str(pathlib.Path(m.case_dir).resolve())
        assert not _CASE or _CASE[0] == case, (f"one muscle case per process: the engine's device tables hold {_CASE[0]}, and a Data for "
                                               f"{case} would overwrite them for every Data (start another process for {m.body})")
        _CASE[:1] = [case]
        from diffneusim.engine import engine14 as E
        self.engine = E.Engine14(n, dtype, case_dir=str(m.case_dir), device=device)
        f = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        self.n = n
        self.q, self.v, self.warm = f(n, m.nq), f(n, m.nv), f(n, m.nv)
        self.lce, self.act = f(n, m.nmus), f(n, m.nmus)
        self.l_opt = torch.as_tensor(m.case["lopt"], dtype=dtype, device=device)


def reset(m, d, q, mask=None, act=None, lce=None):
    """worlds in mask (all if None) to pose q [n, nq] (law chart), v = 0, warm start 0 (MuJoCo's mj_resetData), activation act (kept if
    None), and fibres: from l_opt to their equilibrium under m.opt, or, with lce given ([n, nmus] or [nmus], e.g. a recorded state from
    load_fibre_state), exactly that state with no equilibrium computed (as MuJoCo lets a caller set mjData's state)"""
    mask = torch.ones(d.n, dtype=torch.bool, device=d.q.device) if mask is None else mask
    w = mask.view(-1, 1)
    d.q.copy_(torch.where(w, q, d.q))
    d.v.masked_fill_(w, 0.0)
    d.warm.masked_fill_(w, 0.0)
    if act is not None:
        d.act.copy_(torch.where(w, act, d.act))
    if lce is not None:
        lce = torch.as_tensor(lce, dtype=d.lce.dtype, device=d.lce.device)
        assert lce.shape in ((m.nmus,), tuple(d.lce.shape)), f"a given fibre state is [nmus] or [n, nmus] = {tuple(d.lce.shape)}, got {tuple(lce.shape)}"
        assert bool(torch.isfinite(lce).all()) and bool((lce > 0).all()), "a given fibre state must be finite and positive"
        d.lce.copy_(torch.where(w, lce.expand_as(d.lce), d.lce))
        return
    d.lce.copy_(torch.where(w, d.l_opt.expand_as(d.lce), d.lce))
    equilibrate(m, d, mask)


def save_fibre_state(path, m, lce, source=""):
    """write a fibre state ([n, nmus] or [nmus]) with the model it belongs to (body, build, muscle count) and where it came from"""
    lce = torch.as_tensor(lce).detach().cpu()
    assert lce.shape[-1] == m.nmus, (tuple(lce.shape), m.nmus)
    torch.save({"format": "diffneusim-fibre-state/1", "body": m.body, "build": m.build, "nmus": m.nmus, "lce": lce, "source": source}, path)


def load_fibre_state(path, m):
    """a fibre state written by save_fibre_state, refused unless it belongs to this model (body, build and muscle count)"""
    s = torch.load(path, map_location="cpu", weights_only=True)
    assert s.get("format") == "diffneusim-fibre-state/1", f"{path}: not a fibre state file"
    assert (s["body"], s["build"], s["nmus"]) == (m.body, m.build, m.nmus),         f"{path}: the state is for {s['body']} / {s['build']} ({s['nmus']} muscles), the model is {m.body} / {m.build} ({m.nmus})"
    return s["lce"]


def equilibrate(m, d, mask=None):
    """the fibre equilibrium of the worlds in mask at their (q, act), in place"""
    mask = torch.ones(d.n, dtype=torch.bool, device=d.q.device) if mask is None else mask
    d.engine.equil_lce(d.q, d.lce, d.act, mask, outer=m.opt.reset_rounds, out=d.lce)


def step(m, d, u):
    """one control step (m.nsub substeps) with excitation u [n, nmus], in place; returns this step's stats and flags (copies: the
    engine ORs flags into a persistent word and reuses both buffers, so they are cleared before the step and copied after it)"""
    d.engine.zero_flags()
    o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u)
    for k, dst in (("qpos", d.q), ("qvel", d.v), ("warm", d.warm), ("lce", d.lce), ("a", d.act)):
        dst.copy_(o[k])
    return o["stats"].clone(), o["flags"].clone()


class Tape:
    """one BPTT window's tape (horizon control steps) for diff.step"""

    def __init__(self, m, d, horizon):
        from diffneusim.engine import step14 as S14
        self.engine, self.window = d.engine, S14.Window14(d.n, horizon, word_bytes=d.q.element_size(), device=d.q.device)
        self.chart = S14.Chart14(json.loads(pathlib.Path(m.law_path).read_text()))

    def reset(self):
        self.window.reset()


class diff:
    """gradients through the engine"""

    @staticmethod
    def step(m, tape, q, v, lce, a, u, warm):
        """one taped control step: (q1, v1, lce1, a1, warm1); backward is the engine's adjoint (gradients reach q, v, lce, a, u)"""
        from diffneusim.engine.step14 import Step14
        return Step14.apply(q, v, lce, a, u, warm, tape.engine, tape.window, tape.chart)

    @staticmethod
    def activation(m, d, u, a, dt=None):
        """the activation step on [nmus, n] tensors with its VJP"""
        from diffneusim.engine.act14 import Act14
        return Act14.apply(u, a, d.engine.ext, m.timestep if dt is None else dt)


def kinematics(m, device="cuda"):
    """the body's kinematics (forward kinematics, COM, twists) on [nq, n] poses: diffneusim.model.monitor.DnModelMonitor, compiled by
    default (DN_FK_COMPILE / DN_FK_POINTWISE / DN_TWIST_COMPILE in diffneusim.options: "0" for the eager form)"""
    from diffneusim.model.monitor import DnModelMonitor
    return DnModelMonitor(ROOT / "models" / m.model_path.name, device=device)


def contact_query(m, monitor, device="cuda", dtype=torch.float32):
    """each foot's floor contact from poses, in the law's own colliders (diffneusim.engine.kin_contact14.FootTouch14)"""
    from diffneusim.engine.kin_contact14 import FootTouch14
    return FootTouch14(m.law_path, monitor, device, dtype)
