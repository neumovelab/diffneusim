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
from diffneusim import rom as _rom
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
        if m.opt.millard_schedule is not None:   # None keeps the schedule set through diffneusim.options (none by default)
            sched = ",".join(f"{r}:{d}" for r, d in m.opt.millard_schedule)
            assert sched or "X14_MILLARD_EQUIL_SCHEDULE" not in _options.OPTIONS,                 f"millard_schedule=() but X14_MILLARD_EQUIL_SCHEDULE={_options.OPTIONS['X14_MILLARD_EQUIL_SCHEDULE']!r} was set explicitly"
            if sched:
                _options.set(X14_MILLARD_EQUIL_SCHEDULE=sched)
        f32 = _options.value("X14_MILLARD_RESET_F32") if m.opt.millard_f32 is None else ("1" if m.opt.millard_f32 else "0")
        _options.set(X14_MILLARD_RESET_F32=f32)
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
        self.rom_excess = []   # resets let past the ball-joint range check (reset's allow_rom_excess): dict(worlds, max_excess)
        self.diverged = []     # steps let past the divergence check (step's allow_diverged): the diverged worlds' count per step


def reset(m, d, q, mask=None, act=None, lce=None):
    """worlds in mask (all if None) to pose q [n, nq] (law chart), v = 0, warm start 0 (MuJoCo's mj_resetData), activation act (kept if
    None), and fibres: from l_opt to their equilibrium under m.opt, or, with lce given ([n, nmus] or [nmus], e.g. a recorded state from
    load_fibre_state), exactly that state with no equilibrium computed (as MuJoCo lets a caller set mjData's state).

    The ball-joint range check (on by default): a world whose ball joint (a hip) is past one of its angle bounds by more than
    m.rom_tolerance is refused. The engine bounds a ball by an explicit exponential spring, which its 2 ms step cannot integrate far past
    the bound (diffneusim.rom). project_rom(m, q) moves such a pose inside the ranges; allow_rom_excess=True sets it as given and records
    the reset in d.rom_excess (the worlds past the tolerance and the largest excess)."""
    mask = torch.ones(d.n, dtype=torch.bool, device=d.q.device) if mask is None else mask
    w = mask.view(-1, 1)
    x = torch.where(mask, _rom.excess(m.roms, q), torch.zeros((), dtype=torch.float64, device=q.device))
    past = x > m.rom_tolerance
    npast = int(past.sum())
    if npast:
        worst = float(x.max())
        assert allow_rom_excess, (
            f"reset: {npast} worlds have a ball joint (hip) past its angle range by more than {m.rom_tolerance:.3f} rad (largest "
            f"{worst:.3f} rad; worlds {torch.nonzero(past).flatten()[:8].tolist()}): the engine's explicit range spring cannot integrate "
            f"such a state at its step and the world diverges. Move the poses inside the ranges with diffneusim.project_rom(m, q), or "
            f"pass allow_rom_excess=True, which records the reset in d.rom_excess")
        d.rom_excess.append(dict(worlds=npast, max_excess=worst))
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


def rom_excess(m, q):
    """[n] the largest angle (rad) by which a ball joint (a hip) of q [n, nq] is past one of its bounds, as the engine reads them (0 inside
    every range; diffneusim.rom)"""
    return _rom.excess(m.roms, q)


def project_rom(m, q):
    """q [n, nq] with every ball joint past a bound turned to the nearest angles inside its ranges, as the engine reads them (a ball
    inside its ranges keeps its bits; diffneusim.rom): the projection a reset pose needs, as a hinge's is a clamp to its range"""
    return _rom.project(m.roms, q)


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


def step(m, d, u, allow_diverged=False):
    """one control step (m.nsub substeps) with excitation u [n, nmus], in place; returns this step's stats and flags (copies: the
    engine ORs flags into a persistent word and reuses both buffers, so they are cleared before the step and copied after it).

    The divergence check (on by default, as the taped step's: engine.step14.Window14): a world whose new state is non-finite or has a
    speed past pi / h is refused (one host sync per step). allow_diverged=True opts out and records the step's count in d.diverged."""
    from diffneusim.engine import divergence
    d.engine.zero_flags()
    o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u)
    for k, dst in (("qpos", d.q), ("qvel", d.v), ("warm", d.warm), ("lce", d.lce), ("a", d.act)):
        dst.copy_(o[k])
    ok = divergence.ok(d.q, d.v, d.lce, d.act)
    ndiv = int((~ok).sum())
    if ndiv:
        assert allow_diverged, (f"step: {ndiv} worlds diverged (state non-finite or a speed past pi / h = {divergence.VMAX:.0f}): "
                                f"{torch.nonzero(~ok).flatten()[:8].tolist()}; step(..., allow_diverged=True) records them in d.diverged")
        d.diverged.append(ndiv)
    return o["stats"].clone(), o["flags"].clone()


class Tape:
    """one BPTT window's tape (horizon control steps) for diff.step.

    The window's graph check (on by default): inside a window, with gradients enabled, a step whose body state input (q or v) lost the
    graph that the same quantity's output of the previous step had is refused. The muscle state (lce, a) is not checked: a caller may keep
    it out of the gradient on purpose at every step. That is a cut of every world's gradient, the way a reset written as
    `with torch.no_grad(): state = torch.where(done, start, state)` makes one for the worlds that did not reset (a reset that keeps the
    graph writes the same torch.where with gradients on: the reset worlds then start from constants, the others keep their graph).
    allow_cut=True opts out: a cut is then recorded in tape.cuts (window step index, which inputs) instead of refused, and a run that
    truncates its gradient on purpose says so in its output.

    The window's divergence check (on by default; engine.step14.Window14): a step whose output state is non-finite or has a speed past
    pi / h flags its world on the device, and reset() at the next window's start refuses the window. allow_diverged=True opts out: the
    window records them in tape.window.diverged instead (a run that ends such worlds itself says so), and by default zeroes each
    diverged world's gradient from its last diverged step back to the window's start (diverged_grad="drop"; "keep" is the explicit
    opt-out, recorded with each entry).

    The adjoint's flags (on by default): a world whose step the adjoint could not replay as the forward ran it (1: a contact slot
    not reproduced, 2: a limit-row count) or whose record is bad (4) makes reset() refuse the window. on_adjoint_flag="drop_world"
    with max_dropped=<int> opts out for the replay mismatches only: the flagged world's gradient through the flagged step and every
    earlier step of the window is zeroed (its later steps' contributions, computed first, are exact and kept), each drop is
    recorded in tape.dropped (window, world, reason), and a run stops once the drops exceed max_dropped. flag_dump=<dir> (off by
    default) saves the flagged worlds' records of the window there before either, for an offline replay of the flagged step.

    Capped solves (engine.step14.Window14): a substep whose Newton solve stopped at the model's iteration cap leaves a* off the optimum,
    so the implicit-function gradient through it is not the forward's. Every capped world is counted per step in tape.capped; its
    gradient is kept."""

    def __init__(self, m, d, horizon, allow_cut=False, allow_diverged=False, on_adjoint_flag="raise", max_dropped=None,
                 flag_dump=None, diverged_grad="drop"):
        from diffneusim.engine import step14 as S14
        self.engine = d.engine
        self.window = S14.Window14(d.n, horizon, word_bytes=d.q.element_size(), device=d.q.device, allow_diverged=allow_diverged,
                                   on_adjoint_flag=on_adjoint_flag, max_dropped=max_dropped, flag_dump=flag_dump,
                                   diverged_grad=diverged_grad)
        self.chart = S14.Chart14(json.loads(pathlib.Path(m.law_path).read_text()))
        self.allow_cut, self.cuts = bool(allow_cut), []
        self._prev_graph = {}

    def reset(self):
        self.window.reset()
        self._prev_graph = {}

    def mark_diverged(self, mask):
        """the caller's own divergence (allow_diverged=True only): the worlds of mask diverged at this window's last step in a quantity
        the engine does not see (an observation past the caller's bound, a state of the caller's own); recorded in window.diverged
        (their worlds also in its "caller" list) and, under diverged_grad="drop", their gradient zeroed from that step back to the
        window's start, as the engine's own divergence"""
        self.window.mark_caller(mask)

    @property
    def capped(self):
        """the capped solves, per step: dict(window, step, n, worlds) each (materialized at reset() / check())"""
        return self.window.capped_log

    @property
    def dropped(self):
        """the worlds on_adjoint_flag='drop_world' dropped: dict(window, world, reason) each, in order"""
        return self.window.dropped

    def _check_chain(self, ins):
        """called by diff.step before the step: the body state inputs (q, v) against the same quantities' outputs of the previous
        step in this window"""
        if not torch.is_grad_enabled():
            self._prev_graph = {}
            return
        lost = [k for k, x in ins.items() if self._prev_graph.get(k) and not x.requires_grad]
        if lost:
            t = self.window.t
            assert self.allow_cut, (
                f"diff.step: window step {t}'s input {', '.join(lost)} has no graph, but step {t - 1}'s output had one: the gradient "
                f"of every world was cut inside the window (a reset under torch.no_grad() does this; write it with gradients enabled). "
                f"A run that truncates on purpose makes its Tape with allow_cut=True, which records each cut in tape.cuts")
            self.cuts.append(dict(step=t, inputs=lost))


class diff:
    """gradients through the engine"""

    @staticmethod
    def step(m, tape, q, v, lce, a, u, warm):
        """one taped control step: (q1, v1, lce1, a1, warm1); backward is the engine's adjoint (gradients reach q, v, lce, a, u)"""
        from diffneusim.engine.step14 import Step14
        tape._check_chain(dict(q=q, v=v))
        out = Step14.apply(q, v, lce, a, u, warm, tape.engine, tape.window, tape.chart)
        g = torch.is_grad_enabled()
        tape._prev_graph = {k: g and x.requires_grad for k, x in zip(("q", "v"), out[:2])}
        return out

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
