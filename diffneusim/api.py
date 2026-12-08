"""The engine's public API, after MuJoCo's model / data split, batched and torch-native, over the engine's own kernels.

    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")                      # a shipped body (models/BODIES.toml), or a copy of its .dnmodel with an
                                                        # "option" block (diffneusim.model.write_model): every setting that changes
                                                        # results, e.g. "floor": "rhlsdef_n6t12" (another contact floor); m.opt
    d = dn.Data(m, n=512)                               # batch-first state on the GPU: q, v, warm, lce, act (dtype=torch.float64:
                                                        # the reference precision; d.dtype)
    dn.settings(m, d)                                   # the run's settings, to record with it
    dn.reset(m, d, q0)                                  # pose, v = 0, warm start 0, fibres to their equilibrium
    dn.reset(m, d, q0, lce=dn.load_fibre_state(f, m))   # or fibres set to a recorded state (no equilibrium computed)
    dn.step(m, d, u)                                    # one control step (m.nsub substeps of m.timestep), in place
    tape = dn.Tape(m, d, horizon=64)                    # gradients through step: the autograd Function on a tape window
    q1, v1, lce1, a1, w1 = dn.diff.step(m, tape, q, v, lce, a, u, warm)
    a1 = dn.diff.activation(m, d, u, a)                 # the activation step and its VJP

One muscle body per process: the body build is compiled into the engine extension and read once, when the engine is first imported
(Model.load does that). The Unitree G1 (Model.load("unitree_g1")) is the robot soft law: diffneusim.engine.g1_law / g1_step.
Every setting that changes results comes from the model file's option block, as MuJoCo reads <option>; the state's precision is
chosen on Data; nothing is read from the environment. Wherever a faster implementation exists it is the default; the paper's is an
explicit model option (diffneusim.options.FAST_DEFAULTS).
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
    """the former runtime options, kept so that a call which passes one is refused with the model option that took its place: every
    setting that changes results comes from the model file's option block (a copy of a shipped body's .dnmodel;
    diffneusim.model.model_option), as MuJoCo reads <option>. Options() with every field left None sets nothing; the model's settings
    are m.opt (read-only)."""
    fibre_newton_iters: int = None       # refused: the model option fibre_newton_iters
    reset_rounds: int = None             # refused: the model option reset_rounds
    millard_schedule: tuple = None       # refused: the model option reset_schedule
    millard_f32: bool = None             # refused: the model option reset_f32
    rom_knee: str = None                 # refused: the model option rom_knee


# Options' fields -> the model option that took the place of each
_OPTIONS_MOVED = {"fibre_newton_iters": "fibre_newton_iters", "reset_rounds": "reset_rounds", "millard_schedule": "reset_schedule",
                  "millard_f32": "reset_f32", "rom_knee": "rom_knee"}


class ModelOpt:
    """m.opt, the model's runtime settings (the counterpart of mjModel.opt) as its file's option block gives them, defaults filled in,
    read-only: fibre_newton_iters (6), reset_rounds (8), reset_schedule (None: the law's own reset; else ((rounds, dt), ...)) and
    reset_f32 (False). A setting changes in the model file, never here."""
    __slots__ = ("fibre_newton_iters", "reset_rounds", "reset_schedule", "reset_f32")

    def __init__(self, **kw):
        assert set(kw) == set(self.__slots__), sorted(kw)
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        raise AssertionError(f"m.opt.{k} = {v!r}: the model's settings are read-only. Put \"option\": {{\"{k}\": ...}} in a copy of the "
                             f".dnmodel and load that copy (diffneusim.model.write_model writes one)")

    def __repr__(self):
        return "ModelOpt(" + ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__) + ")"


def _model_sets(name, want, model_file, mopt, keys):
    """the engine option `name` (a string) as the model file's option block gives it: want, or with None the option's default, left
    unset; the same option set directly (diffneusim.options.set) to another value is refused, so a run's settings are its model file's"""
    got = _options.OPTIONS.get(name)
    has = {k: mopt[k] for k in keys if k in mopt}
    assert got is None or got == (want if want is not None else _options.DEFAULTS.get(name)), (
        f"{name}={got!r} is set, but {model_file} has {has if has else 'no ' + ' or '.join(keys) + ' option'}: a run's settings come "
        f"from its model file. Put the setting in the \"option\" block ({', '.join(keys)}) of a copy of the .dnmodel and load that copy "
        f"(diffneusim.model.write_model writes one), instead of setting {name}")
    if want is not None:
        _options.set(**{name: want})


class Model:
    """a loaded muscle body: sizes, files and options (constant once Data is made). Settings that change results come from the model
    file's option block (a copy of a shipped body's .dnmodel; diffneusim.model.model_option), as MuJoCo reads <option>."""

    @classmethod
    def load(cls, body, floor=None, opt=None):
        from diffneusim.model import body_info, model_option, read_case, resolve_body
        _options.check_environment()
        body, model_file = resolve_body(body)   # a shipped body's name, its .dnmodel, or a copy differing in its option block
        info = body_info(body)
        mopt = model_option(model_file)
        # the Newton cap comes only from the model file: an X14_ITERATIONS set directly must be the model's option iterations
        explicit = _options.OPTIONS.get("X14_ITERATIONS")
        assert explicit is None or str(mopt.get("iterations")) == explicit, (
            f"X14_ITERATIONS={explicit!r} is set, but {model_file} has "
            f"{'no option block' if 'iterations' not in mopt else repr(mopt)}: a run's Newton cap comes from its model file. Put "
            f"\"option\": {{\"iterations\": {explicit}}} in a copy of the .dnmodel and load that copy (Model.load takes it), instead of "
            f"setting X14_ITERATIONS")
        if "iterations" in mopt:   # the model's Newton cap (X14_ITERATIONS, the build's flag; an explicit other value is refused above)
            _options.set(X14_ITERATIONS=str(mopt["iterations"]))
        # the control step's substeps too (the engine checks them against the law at its import)
        sh = repr(float(mopt["timestep"])) if "timestep" in mopt else None
        sn = str(mopt["nsub"]) if "nsub" in mopt else None
        for k, want in (("X14_TIMESTEP", sh), ("X14_NSUB", sn)):
            got = _options.OPTIONS.get(k)
            assert got is None or got == want, (
                f"{k}={got!r} is set, but {model_file} has {'no substep option' if want is None else repr(mopt)}: a run's substeps "
                f"come from its model file. Put \"option\": {{\"timestep\": h, \"nsub\": N}} in a copy of the .dnmodel and load "
                f"that copy, instead of setting {k}")
        if sh is not None:
            _options.set(X14_TIMESTEP=sh, X14_NSUB=sn)
        # the hips' range law too: the model's rom_knee ("legacy" without it); an X14_ROM_KNEE set directly must be the model's
        rk = mopt.get("rom_knee", "legacy")
        got = _options.OPTIONS.get("X14_ROM_KNEE")
        assert got is None or got == rk, (
            f"X14_ROM_KNEE={got!r} is set, but {model_file} has {'no rom_knee option (legacy)' if 'rom_knee' not in mopt else repr(mopt)}"
            f": a run's hip law comes from its model file. Put \"option\": {{\"rom_knee\": {got!r}}} in a copy of the .dnmodel and load "
            f"that copy (diffneusim.model.write_model writes one), instead of setting X14_ROM_KNEE")
        # Options' fields are the model's settings now: each is refused with the model option that took its place
        given = {k: getattr(opt, k) for k in _OPTIONS_MOVED if opt is not None and getattr(opt, k) is not None}
        assert not given, ("; ".join(f"Options({k}={v!r}): the setting is the model option {_OPTIONS_MOVED[k]}" for k, v in given.items())
                           + ". Put it in the \"option\" block of a copy of the .dnmodel and load that copy (diffneusim.model.write_model "
                             "writes one)")
        # the contact floor: the model's floor (the body's own build without it); the load argument may only repeat it
        assert floor is None or floor == mopt.get("floor"), (
            f"Model.load(floor={floor!r}): the contact floor is the model option floor. Put \"option\": {{\"floor\": {floor!r}}} in a "
            f"copy of the .dnmodel and load that copy (diffneusim.model.write_model writes one)")
        floor = mopt.get("floor")
        # the fibre solve's fixed Newton count, in the step and the reset: the model's (6 without it), read when the engine is imported
        kfib = str(mopt.get("fibre_newton_iters", _options.DEFAULTS["ENGINE14_KFIB"]))
        _model_sets("ENGINE14_KFIB", kfib, model_file, mopt, ("fibre_newton_iters",))
        # X14_VARIANT selects the bodiless 14x law of the engine's own tests: a body never reads it, so another value is refused
        got = _options.OPTIONS.get("X14_VARIANT")
        assert got is None or got == _options.DEFAULTS["X14_VARIANT"], (
            f"X14_VARIANT={got!r} is set: it selects the bodiless 14x law of the engine's own tests, which a body never reads (its build "
            f"and law are its own). A body's contact floor is the model option floor; unset X14_VARIANT")
        assert info.get("tag"), f"{body} has no muscle build (the G1: diffneusim.engine.g1_law)"
        tags = [info["tag"], *info.get("floors", [])]
        tag = info["tag"] if floor is None else next((t for t in tags if t.endswith("_" + floor)), None)
        assert tag is not None, f"{model_file}: no floor {floor!r} among {body}'s builds {tags}"
        _options.set(D16_BODY=tag, X14_ROM_KNEE=rk)
        from diffneusim.engine import d16_body as B, engine14 as E   # the first engine import reads the options above
        m = cls()
        m.body, m.build, m.floor = body, tag, floor   # floor: the model's option floor, None for the body's own build
        # the reset's fibre equilibrium: the model's rounds (8 without them), or its schedule (a Millard case's), which Model.load turns
        # into X14_MILLARD_EQUIL_SCHEDULE (read when the engine is made: Data), and the schedule's precision (reset_f32)
        case = read_case(info["case"])
        millard = E.KG.is_millard(case)
        sched = _options.schedule_option(mopt["reset_schedule"], f"{model_file}: option reset_schedule") if "reset_schedule" in mopt else None
        assert sched is None or millard, f"{model_file}: option reset_schedule is a Millard case's ({body}'s is Geyer: reset_rounds)"
        assert not mopt.get("reset_f32") or millard, f"{model_file}: option reset_f32 is a Millard case's ({body}'s is Geyer)"
        _model_sets("X14_MILLARD_EQUIL_SCHEDULE", sched, model_file, mopt, ("reset_schedule",))
        _model_sets("X14_MILLARD_RESET_F32", "1" if mopt.get("reset_f32") else "0", model_file, mopt, ("reset_f32",))
        m.opt = ModelOpt(fibre_newton_iters=int(kfib), reset_rounds=int(mopt.get("reset_rounds", 8)),
                         reset_schedule=None if sched is None else tuple((int(r), float(d)) for r, d in mopt["reset_schedule"]),
                         reset_f32=bool(mopt.get("reset_f32", False)))
        m.rom_knee = rk   # the hips' range law the engine is built with (the model option rom_knee, "legacy" without it)
        m.model_path, m.case_dir, m.law_path = pathlib.Path(info["model"]), pathlib.Path(info["case"]), B.LAW
        m.model_file, m.model_option = pathlib.Path(model_file), mopt   # the file loaded (the body's, or a copy with its own options)
        m.case = case
        m.nq, m.nv, m.nmus = B.NQ, B.NV, B.NM
        m.timestep, m.nsub = E.DT, E.NSUB
        m.law = "millard" if E.KG.is_millard(m.case) else "geyer"
        law = json.loads(pathlib.Path(m.law_path).read_text())
        m.roms = _rom.roms(law)   # the ball joints' ranges (diffneusim.rom)
        m.rom_tolerance = _rom.tolerance(m.roms, m.timestep)
        # the 14x Newton solve's iteration cap: the model's option iterations (X14_ITERATIONS), else the law's
        it = _options.value("X14_ITERATIONS")
        m.iterations = int(it) if it is not None else int(law["opt"]["iterations"])
        return m

_CASE = []   # the muscle case the engine extension's device tables hold (set by the first Data): one per process


class Data:
    """the state of n worlds (law chart, batch first) and the engine that steps them. One muscle case per process: the engine
    extension keeps the case's tables in global device memory, so a second Data with another case (e.g. M356R-SRC after M356C-SRC,
    which share one build) would make the first step with the second's case; it is refused."""

    def __init__(self, m, n, dtype=torch.float32, device="cuda"):
        assert device == "cuda", "Data runs on the GPU; the CPU build is diffneusim.engine.cpu14 (forward only)"
        assert torch.cuda.is_available(), "DiffNeuSim needs an NVIDIA GPU with CUDA 12.8 (torch.cuda.is_available() is False)"
        case = str(pathlib.Path(m.case_dir).resolve())
        assert not _CASE or _CASE[0] == case, (f"one muscle case per process: the engine's device tables hold {_CASE[0]}, and a Data for "
                                               f"{case} would overwrite them for every Data (start another process for {m.body})")
        _CASE[:1] = [case]
        from diffneusim.engine import engine14 as E
        self.engine = E.Engine14(n, dtype, case_dir=str(m.case_dir), device=device)
        assert int(self.engine.ext.newton_iterations()) == m.iterations,             (f"the engine runs the Newton solve to {int(self.engine.ext.newton_iterations())} iterations, the model asks for "
             f"{m.iterations}")
        got = (float(self.engine.ext.timestep()), int(self.engine.sizes["nsub"]))
        assert got == (m.timestep, m.nsub), f"the engine runs {got[1]} substeps of {got[0]!r} s, the model asks for {m.nsub} of {m.timestep!r} s"
        # the fibre count and the reset the engine runs, read back against the model's (m.opt)
        got = (E.KFIB_RUN, self.engine.equil_kfib)
        assert got == (m.opt.fibre_newton_iters,) * 2, (f"the engine runs the fibre solve's fixed count {got} (step, reset), the model asks "
                                                        f"for {m.opt.fibre_newton_iters}")
        sch = self.engine.millard_schedule if self.engine.millard else self.engine.equil_schedule
        got = (None if sch is None else tuple((int(r), float(dt)) for r, dt in sch), bool(self.engine.millard_reset_f32))
        assert got == (m.opt.reset_schedule, m.opt.reset_f32), (f"the engine resets with schedule {got[0]} (reset_f32 {got[1]}), the model "
                                                                f"asks for {m.opt.reset_schedule} ({m.opt.reset_f32})")
        f = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        self.n = n
        self.dtype = dtype   # the state's precision, chosen here (float32 the fast default, float64 the reference; settings(m, d) records it)
        self.q, self.v, self.warm = f(n, m.nq), f(n, m.nv), f(n, m.nv)
        self.lce, self.act = f(n, m.nmus), f(n, m.nmus)
        self.l_opt = torch.as_tensor(m.case["lopt"], dtype=dtype, device=device)
        self.rom_excess = []   # resets let past the ball-joint range check (reset's allow_rom_excess): dict(worlds, max_excess)
        self.diverged = []     # steps let past the divergence check (step's allow_diverged): the diverged worlds' count per step


def settings(m, d=None):
    """the run's settings, for its record: the model file loaded, its body and build, and every setting of the model's option block
    (diffneusim.model.OPTION_KEYS) with the value the run uses (the block's, else the default the engine runs; None: not in use), and,
    with d, the state's precision (Data's dtype: float32 the fast default, float64 the reference). What a bitwise rerun needs besides
    is the engine builds' flags (compiled_options()) and the execution environment (diffneusim.run_env.run_env())."""
    from diffneusim.model import KINEMATICS_KEYS, OPTION_KEYS
    mo = m.model_option
    o = dict(iterations=m.iterations, fibre_newton_iters=m.opt.fibre_newton_iters, timestep=m.timestep, nsub=m.nsub,
             **{k: mo.get(k, True) for k in KINEMATICS_KEYS}, rom_knee=m.rom_knee, reset_rounds=None if m.opt.reset_schedule else m.opt.reset_rounds,
             reset_schedule=None if m.opt.reset_schedule is None else [list(x) for x in m.opt.reset_schedule],
             reset_f32=m.opt.reset_f32, floor=m.floor)
    assert sorted(o) == sorted(OPTION_KEYS), sorted(set(o) ^ set(OPTION_KEYS))
    out = dict(model_file=str(m.model_file), body=m.body, build=m.build, option=o)
    if d is not None:
        out["precision"] = str(d.dtype).removeprefix("torch.")
    return out


def compiled_options():
    """{build name: [compiler flags]} of every engine build loaded in this process (diffneusim.options.compiled_options): what the
    engine runs, as built, e.g. "-DD16_ROM_KNEE_REFSAFE" in the extension's flags under X14_ROM_KNEE="refsafe" """
    return _options.compiled_options()


def reset(m, d, q, mask=None, act=None, lce=None, allow_rom_excess=False):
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
    default; the model file's option block sets fk_compile, fk_pointwise and twist_compile (false: the eager form, the paper's)"""
    from diffneusim.model import KINEMATICS_KEYS
    from diffneusim.model.monitor import DnModelMonitor
    _options.check_environment()
    kin = {k: m.model_option.get(k, True) for k in KINEMATICS_KEYS}
    return DnModelMonitor(ROOT / "models" / m.model_path.name, device=device, **kin)


def contact_query(m, monitor, device="cuda", dtype=torch.float32):
    """each foot's floor contact from poses, in the law's own colliders (diffneusim.engine.kin_contact14.FootTouch14)"""
    from diffneusim.engine.kin_contact14 import FootTouch14
    return FootTouch14(m.law_path, monitor, device, dtype)
