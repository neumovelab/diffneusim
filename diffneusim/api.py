"""The engine's public API, after MuJoCo's model / data split, batched and torch-native, over the engine's own kernels.

    import diffneusim as dn
    m = dn.Model.load("M290C-SRC")                      # a shipped body (models/BODIES.toml), a copy of its .dnmodel with an
                                                        # "option" block (diffneusim.model.write_model), or an outside body directory
                                                        # holding body.toml (as MuJoCo's mj_loadXML loads from any path); m.opt
    d = dn.Data(m, n=512)                               # batch-first state on the GPU: q, v, warm, lce, act (dtype=torch.float64:
                                                        # the reference precision; d.dtype)
    dn.settings(m, d)                                   # the run's settings, to record with it
    dn.reset(m, d, q0)                                  # pose, v = 0, warm start 0, fibres to their equilibrium
    dn.reset(m, d, q0, lce=dn.load_fibre_state(f, m))   # or fibres set to a recorded state (no equilibrium computed)
    dn.step(m, d, u)                                    # one control step (m.nsub substeps of m.timestep), in place
    tape = dn.Tape(m, d, horizon=64)                    # gradients through step: the autograd Function on a tape window
    q1, v1, lce1, a1, w1 = dn.diff.step(m, tape, q, v, lce, a, u, warm)
    a1 = dn.diff.activation(m, d, u, a)                 # the activation step and its VJP
    bank = dn.get_state(m, d, dn.State.INTEGRATION)     # MuJoCo's mj_getState / mj_setState, batched: [n, state_size] rows of states,
    dn.set_state(m, d, bank[idx], dn.State.INTEGRATION, mask)   # and the masked worlds set to them in place (no host read)
    q, v, lce, a, w = dn.diff.set_state(m, (q, v, lce, a, w), bank[idx], spec, mask)   # the same on the taped path (torch.where)
    m = dn.Model.load("sphere.dnmodel")                 # free objects after the body in q and v, declared in the model file
                                                        # (diffneusim.objects: the format; docs/free-objects.md): m.objects,
                                                        # d.object_active, reset(..., objects=...)
    m = dn.Model.load("sensors.dnmodel")                # sensors declared in the model file, as MuJoCo's <sensor> (diffneusim.sensors):
                                                        # m.sensors, m.nsensordata; d.sensordata [n, nsensordata] written by step;
                                                        # diff.step returns them as a sixth output, their gradient through the adjoint

One muscle body per process: the body build is compiled into the engine extension and read once, when the engine is first imported
(Model.load does that). The Unitree G1 (Model.load("unitree_g1")) is the robot soft law: diffneusim.engine.g1_law / g1_step.
Every setting that changes results comes from the model file's option block, as MuJoCo reads <option>; the state's precision is
chosen on Data; nothing is read from the environment. Wherever a faster implementation exists it is the default; the paper's is an
explicit model option (diffneusim.options.FAST_DEFAULTS).
"""
import dataclasses
import enum
import json
import pathlib

import torch

from diffneusim import objects as _objects
from diffneusim import options as _options
from diffneusim import rom as _rom
from diffneusim import sensors as _sensors
from diffneusim.engine import transmission14 as _transmission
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
    """a loaded muscle body: sizes, files and options (constant once Data is made). Free objects are declared in the model file (a copy
    of a shipped body's .dnmodel with "objects" and "object_pairs" blocks; diffneusim.objects: the format) and follow the body in q
    and v: m.nq_body / m.nv_body are the body's sizes, m.nq / m.nv include the objects, m.objects gives each object's qadr and dadr (7
    coordinates: position, quaternion wxyz; 6 dofs: world linear, own-frame angular velocity), m.scene the scene record and
    m.scene_hash its sha256. An object with a floor pair takes its substeps on the GPU in bindings/objects14_ext.cu beside the body; an
    object with body pairs ("with": "body" or body and geom names) is stepped with the body by the engine's objects build
    (core/soft/gpu/objx14.cuh), substep by substep, and diff.step differentiates through it (docs/free-objects.md); the CPU
    reference (engine/soft14.py) simulates both."""

    @classmethod
    def load(cls, body, floor=None, opt=None, objects=None, contact=None, pairs=None):
        """load a muscle body (MuJoCo analogue: mj_loadXML from any path): a shipped body's name (models/BODIES.toml), its .dnmodel, a
        copy differing only in MODEL_BLOCKS, or an outside body directory holding body.toml (or a .dnmodel inside it). Outside bodies'
        generated headers are written into the user's build cache ($XDG_CACHE_HOME/diffneusim/bodies/), never into the package."""
        from diffneusim.model import model_option, read_case, read_model, resolve_body_spec
        _options.check_environment()
        assert objects is None and contact is None and pairs is None, (
            "Model.load: objects, their contact parameters and their pairs are declared in the model file (\"objects\" and "
            "\"object_pairs\" blocks in a copy of the body's .dnmodel; diffneusim.objects.write_model writes one), not passed as "
            "arguments: load that file")
        info, model_file = resolve_body_spec(body)   # shipped body, copy differing in MODEL_BLOCKS, or outside body directory (body.toml)
        body = info["name"]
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
        # the fibre solve's tolerance and cap come only from the model file too
        ft = repr(float(mopt["fibre_tolerance"])) if "fibre_tolerance" in mopt else None
        fi = str(mopt["fibre_iterations"]) if "fibre_iterations" in mopt else None
        for k, want in (("X14_FIBRE_TOL", ft), ("X14_FIBRE_ITERS", fi)):
            got = _options.OPTIONS.get(k)
            assert got is None or got == want, (
                f"{k}={got!r} is set, but {model_file} has {'no fibre option' if want is None else repr(mopt)}: a run's fibre solve "
                f"comes from its model file. Put \"option\": {{\"fibre_tolerance\": tol, \"fibre_iterations\": N}} in a copy of the "
                f".dnmodel and load that copy, instead of setting {k}")
        if ft is not None:
            _options.set(X14_FIBRE_TOL=ft, X14_FIBRE_ITERS=fi)
        # the activation law comes only from the model file too: its activation_smoothing (the smooth law's b; without it the default)
        act = repr(float(mopt["activation_smoothing"])) if "activation_smoothing" in mopt else None
        got = _options.OPTIONS.get("X14_ACT_SMOOTHING")
        assert got is None or got == act, (
            f"X14_ACT_SMOOTHING={got!r} is set, but {model_file} has {'no activation option' if act is None else repr(mopt)}: a run's "
            f"activation law comes from its model file. Put \"option\": {{\"activation_smoothing\": b}} in a copy of the .dnmodel and "
            f"load that copy, instead of setting X14_ACT_SMOOTHING")
        if act is not None:
            _options.set(X14_ACT_SMOOTHING=act)
        # the activation step comes only from the model file too: its activation_integrator ("euler" or none: no option, the default)
        integ = mopt.get("activation_integrator", "euler")
        integ_opt = None if integ == "euler" else integ
        got = _options.OPTIONS.get("X14_ACT_INTEGRATOR")
        assert got is None or got == integ_opt, (
            f"X14_ACT_INTEGRATOR={got!r} is set, but {model_file} has {'no activation integrator option' if integ_opt is None else repr(mopt)}: "
            f"a run's activation step comes from its model file. Put \"option\": {{\"activation_integrator\": {got!r}}} in a copy of the "
            f".dnmodel and load that copy, instead of setting X14_ACT_INTEGRATOR")
        if integ_opt is not None:
            _options.set(X14_ACT_INTEGRATOR=integ_opt)
        # the impact phase's sweep cap and stopping tolerance come only from the model file too (independent, each optional)
        ii = str(mopt["impact_iterations"]) if "impact_iterations" in mopt else None
        itol = repr(float(mopt["impact_tolerance"])) if "impact_tolerance" in mopt else None
        for k, want, key in (("X14_IMPACT_ITERS", ii, "impact_iterations"), ("X14_IMPACT_TOL", itol, "impact_tolerance")):
            got = _options.OPTIONS.get(k)
            assert got is None or got == want, (
                f"{k}={got!r} is set, but {model_file} has {'no ' + key + ' option' if want is None else repr(mopt)}: a run's impact "
                f"solve comes from its model file. Put \"option\": {{{key!r}: ...}} in a copy of the .dnmodel and load that copy, "
                f"instead of setting {k}")
        # and the fraction below which a dependent contact of an impact round is dropped (0 or absent: none dropped)
        has_imt = "impact_merge_tol" in mopt   # set to 0 too: it asks for objects as a positive value does
        imt = repr(float(mopt["impact_merge_tol"])) if mopt.get("impact_merge_tol") else None
        got = _options.OPTIONS.get("X14_IMPACT_MERGE_TOL")
        assert got is None or got == imt, (
            f"X14_IMPACT_MERGE_TOL={got!r} is set, but {model_file} has {'no impact_merge_tol option' if imt is None else repr(mopt)}: a run's "
            f"impact solve comes from its model file. Put \"option\": {{\"impact_merge_tol\": ...}} in a copy of the .dnmodel and load "
            f"that copy, instead of setting X14_IMPACT_MERGE_TOL")
        if ii is not None or itol is not None or has_imt:
            assert read_model(model_file).get("objects"), (
                f"{model_file}: options impact_iterations / impact_tolerance / impact_merge_tol need a model with objects (the body's "
                f"contact solve uses iterations)")
        if ii is not None:
            _options.set(X14_IMPACT_ITERS=ii)
        if itol is not None:
            _options.set(X14_IMPACT_TOL=itol)
        if imt is not None:
            _options.set(X14_IMPACT_MERGE_TOL=imt)
        # the control step's substeps too (the engine checks them against the law at its import)
        sh = repr(float(mopt["timestep"])) if "timestep" in mopt else None
        sn = str(mopt["nsub"]) if "nsub" in mopt else None
        sc = repr(float(mopt["control_timestep"])) if "control_timestep" in mopt else None
        for k, want in (("X14_TIMESTEP", sh), ("X14_NSUB", sn), ("X14_CONTROL_TIMESTEP", sc)):
            got = _options.OPTIONS.get(k)
            assert got is None or got == want, (
                f"{k}={got!r} is set, but {model_file} has {'no substep option' if want is None else repr(mopt)}: a run's substeps "
                f"come from its model file. Put \"option\": {{\"timestep\": h, \"nsub\": N}} (and \"control_timestep\") in a copy of the .dnmodel and load "
                f"that copy, instead of setting {k}")
        if sh is not None:
            _options.set(X14_TIMESTEP=sh, X14_NSUB=sn)
        if sc is not None:
            _options.set(X14_CONTROL_TIMESTEP=sc)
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
        # the substep's contact capacity: the model's nconmax / njmax (64/255 without them); an X14_CAPACITY set directly must be the same
        cap = _options.capacity_option(mopt["nconmax"], mopt["njmax"]) if "nconmax" in mopt else None
        _model_sets("X14_CAPACITY", cap, model_file, mopt, ("nconmax", "njmax"))
        # the fibre solve's fixed Newton count, in the step and the reset: the model's (6 without it), read when the engine is imported
        kfib = str(mopt.get("fibre_newton_iters", _options.DEFAULTS["ENGINE14_KFIB"]))
        _model_sets("ENGINE14_KFIB", kfib, model_file, mopt, ("fibre_newton_iters",))
        # the muscle stage's layout: a world per lane with the model's lane_world (the default stage without it)
        lw = bool(mopt.get("lane_world", False))
        _model_sets("X14_LANE_WORLD", "1" if lw else None, model_file, mopt, ("lane_world",))
        # X14_VARIANT selects the bodiless 14x law of the engine's own tests: a body never reads it, so another value is refused
        got = _options.OPTIONS.get("X14_VARIANT")
        assert got is None or got == _options.DEFAULTS["X14_VARIANT"], (
            f"X14_VARIANT={got!r} is set: it selects the bodiless 14x law of the engine's own tests, which a body never reads (its build "
            f"and law are its own). A body's contact floor is the model option floor; unset X14_VARIANT")
        assert info.get("tag"), f"{body} has no muscle build (the G1: diffneusim.engine.g1_law)"
        tags = [info["tag"], *info.get("floors", [])]
        tag = info["tag"] if floor is None else next((t for t in tags if t.endswith("_" + floor)), None)
        assert tag is not None, f"{model_file}: no floor {floor!r} among {body}'s builds {tags}"
        if info["external"]:
            want_dir = str(info["body_dir"])
            got_dir = _options.OPTIONS.get("D16_BODY_DIR")
            assert got_dir is None or got_dir == want_dir, (
                f"D16_BODY_DIR={got_dir!r} is set, but Model.load was given outside body directory {want_dir!r}: one body per process")
            _options.set(D16_BODY=tag, D16_BODY_DIR=want_dir, X14_ROM_KNEE=rk)
        else:
            got_dir = _options.OPTIONS.get("D16_BODY_DIR")
            assert not got_dir, (
                f"D16_BODY_DIR={got_dir!r} is set for an outside body, but Model.load was given shipped body {body!r}: one body per process")
            _options.set(D16_BODY=tag, X14_ROM_KNEE=rk)
        from diffneusim.engine import d16_body as B, engine14 as E   # the first engine import reads the options above
        m = cls()
        m.body, m.build, m.floor = body, tag, floor   # floor: the model's option floor, None for the body's own build
        m.body_dir, m.headers = info["body_dir"], B.HEADERS
        # the reset's fibre equilibrium: the model's rounds (8 without them), or its schedule, which Model.load turns into the schedule
        # option of the case's law (read when the engine is made: Data), and the schedule's precision (reset_f32, a Millard case's)
        case = read_case(info["case"])
        millard = E.KG.is_millard(case)
        sched = _options.schedule_option(mopt["reset_schedule"], f"{model_file}: option reset_schedule") if "reset_schedule" in mopt else None
        assert not mopt.get("reset_f32") or millard, f"{model_file}: option reset_f32 is a Millard case's ({body}'s is Geyer)"
        _model_sets("X14_MILLARD_EQUIL_SCHEDULE", sched if millard else None, model_file, mopt, ("reset_schedule",))
        _model_sets("X14_EQUIL_SCHEDULE", None if millard else sched, model_file, mopt, ("reset_schedule",))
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
        m.control_timestep = E.CONTROL_DT   # seconds between two excitations: nsub x timestep, the law's unless the model states another
        m.capacity = tuple(E.CAPACITY)   # (contacts, rows) per substep: the model's nconmax / njmax, else 64 / 255
        m.law = "millard" if E.KG.is_millard(m.case) else "geyer"
        # the per-muscle read (the model option muscle_read): the engine's read build, Data.muscle_read, diff.step's last output
        m.muscle_read = bool(mopt.get("muscle_read", False))
        assert not m.muscle_read or m.law == "millard", f"{model_file}: option muscle_read is the Millard law's ({body}'s is Geyer)"
        # the muscle stage with a world per lane (the model option lane_world), for the cases that stage covers
        m.lane_world = lw
        if lw:
            from diffneusim.engine import lane_world
            lane_world.check(m.case, f"{model_file}: option lane_world")
            assert m.nv <= 64, f"{model_file}: option lane_world is a body's of nv <= 64 ({body} has {m.nv})"
        law = json.loads(pathlib.Path(m.law_path).read_text())
        m.roms = _rom.roms(law)   # the ball joints' ranges (diffneusim.rom)
        m.rom_tolerance = _rom.tolerance(m.roms, m.timestep)
        m.nq_body, m.nv_body = m.nq, m.nv
        m.moment_rownnz, m.moment_rowadr, m.moment_colind, m._moment_slot_to_csr = _transmission.moment_csr(m.case, m.nv_body)
        m.nJmom = int(m.moment_colind.shape[0])
        m.gravity = tuple(float(x) for x in law["opt"]["gravity"])
        m.body_names = tuple(b["name"] for b in law["bodies"])   # the engine's bodies (the law's), as Data's object_contact indexes them
        # the 14x Newton solve's iteration cap: the model's option iterations (X14_ITERATIONS), else the law's
        it = _options.value("X14_ITERATIONS")
        m.iterations = int(it) if it is not None else int(law["opt"]["iterations"])
        # the step's fibre solve: (tolerance, cap) from the model's option block, (0.0, 0) for the fixed count
        m.fibre = (float(ft), int(fi)) if ft is not None else (0.0, 0)
        assert m.fibre == (0.0, 0) or m.law == "millard", f"{model_file}: the fibre option is the Millard law's (this case is {m.law})"
        # the activation law: the smooth law's b from the model's option block, None for the default law
        m.activation_smoothing = None if act is None else float(act)
        if act is not None:   # the smooth law divides by both time constants (the default law floors its tau at 1e-12 as MuJoCo does)
            for k in ("tau_act", "tau_deact"):
                bad = [i for i, t in enumerate(case[k]) if not float(t) > 0]
                assert not bad, f"{model_file}: option activation_smoothing needs every muscle's {k} > 0; muscles {bad[:8]} have none"
        # the activation step: "euler" (explicit Euler, the default) or the model option's other integrator
        m.activation_integrator = integ
        m.objects, m.scene, m.scene_hash, m.scene_key = [], None, None, None
        jm = read_model(model_file)
        # the controls (the actuators, MuJoCo's nu): the muscles', then the torque actuators' (the law's motors, diffneusim.engine.motors14),
        # each in MJCF order: u [n, nu], m.ctrl_names and m.ctrl_range [nu, 2] per column (a muscle's excitation in [0, 1], a motor's
        # control in [-1, 1], its force gear times its activation)
        m.motors = list(law.get("motors", []))
        m.nmot = len(m.motors)
        m.nu = m.nmus + m.nmot
        names = [mu["name"] for mu in jm.get("muscles", [])]
        assert len(names) == m.nmus, f"{model_file}: {len(names)} named muscles, the case has {m.nmus}"
        m.ctrl_names = tuple(names) + tuple(mo["name"] for mo in m.motors)
        m.ctrl_range = torch.tensor([[0.0, 1.0]] * m.nmus + [[-1.0, 1.0]] * m.nmot, dtype=torch.float64)
        # the sensors the model file declares (MuJoCo's <sensor>; diffneusim.sensors): MuJoCo's nsensor, nsensordata, sensor_adr / _dim
        m.sensors = _sensors.read(jm.get("sensor", []), law, model_file)
        m.nsensor, m.nsensordata = len(m.sensors), sum(s["dim"] for s in m.sensors)
        objs, _ = _object_layout(m, jm, law)
        assert not (objs and m.motors), f"{model_file}: torque actuators with objects are not supported yet"
        assert not (objs and law.get("terrain")), f"{model_file}: free objects on a terrain floor are not supported yet (an object meets the floor plane only, not the boxes)"
        m.impact_iterations = int(ii) if ii is not None else (_options.IMPACT_ITERS_DEFAULT if objs else None)
        m.impact_tolerance = float(itol) if itol is not None else None
        m.impact_merge_tol = float(imt) if imt is not None else None
        assert not (objs and sh is not None), f"{model_file}: the substep option (timestep, nsub) is a body without objects' (their steps take the law's timestep)"
        if objs:
            from diffneusim.engine import objects14_gpu
            m.object_pack = objects14_gpu.pack(m.objects, law)   # the GPU path's per-object constants (objects14_gpu.pack)
            m.scene, m.scene_hash, m.scene_key = _objects.scene(objs, {o["name"]: o["contact"] for o in m.objects},
                                                                {o["name"]: o["body_geoms"] for o in m.objects},
                                                                full=_objects.full_record(m.objects, m.object_object))
            m.nq, m.nv = m.nq_body + 7 * len(objs), m.nv_body + 6 * len(objs)
        return m

    def object(self, name):
        """an object's layout entry (name, geom, qadr, dadr, mass, inertia, size)"""
        hit = [o for o in self.objects if o["name"] == name]
        assert hit, f"no object {name!r} (objects: {[o['name'] for o in self.objects]})"
        return hit[0]


def _object_layout(m, jm, law):
    """the objects the model file jm declares (diffneusim.objects.from_model; refused by check_supported where the engine does not run
    them yet), laid out after m's body into m.objects; returns (objects [Object], pairs)"""
    objs, fluid, pairs = _objects.from_model(jm, law)
    _objects.check_supported(objs, fluid, pairs)
    rho = (jm.get("option") or {}).get("density")   # the medium's density (the option block), the objects' air forces'
    m.objects, m.object_object = (_objects.layout_model(objs, pairs, m.nq_body, m.nv_body, law, fluid=fluid, density=rho) if objs
                                  else ([], []))
    return objs, pairs


def _check_object_tables(m, d):
    """the engine's object tables read back from the device against the model file read again from disk: the per-object constants
    (bitwise), each object's pair geoms, and the objects build's object count; a mismatch is refused (a model edited after the load, a
    Data or table from another model)"""
    import numpy as np
    from diffneusim.engine import objects14_gpu
    from diffneusim.model import read_model
    law = json.loads(pathlib.Path(m.law_path).read_text())
    fresh = Model.__new__(Model)
    fresh.nq_body, fresh.nv_body = m.nq_body, m.nv_body
    _object_layout(fresh, read_model(m.model_file), law)
    assert fresh.objects == m.objects, f"{m.model_file}: its objects are not the loaded model's (the file changed after Model.load?)"
    want = np.ascontiguousarray(objects14_gpu.pack(fresh.objects, law), np.float64)
    got = np.ascontiguousarray(d.object_pk.cpu().numpy(), np.float64)
    assert got.shape == want.shape and got.tobytes() == want.tobytes(), (
        f"the engine's object constants (read back from the device) are not {m.model_file}'s: refused")
    if d.coupling:
        bg = [o["body_geoms"] for o in fresh.objects]
        goff = [sum(len(g) for g in bg[:i]) for i in range(len(bg) + 1)]
        assert d.object_goff.cpu().tolist() == goff and d.object_geoms.cpu().tolist() == ([x for g in bg for x in g] or [0]), (
            f"the engine's object pair geoms (read back from the device) are not {m.model_file}'s: refused")
        assert int(d.engine.ext.objects()) == len(fresh.objects), (
            f"the engine's objects build steps {int(d.engine.ext.objects())} objects, {m.model_file} declares {len(fresh.objects)}")


def _check_scene(m, d, what):
    """m and d are the same model's: its objects' scene (None without objects)"""
    assert d.scene_hash == m.scene_hash, (f"{what}: the Data was made for another model's objects (scene {d.scene_hash}), not this "
                                          f"model's ({m.scene_hash})")


_CASE = []   # the muscle case the engine extension's device tables hold (set by the first Data): one per process


class Data:
    """the state of n worlds (law chart, batch first) and the engine that steps them. One muscle case per process: the engine
    extension keeps the case's tables in global device memory, so a second Data with another case (e.g. M356R-SRC after M356C-SRC,
    which share one build) would make the first step with the second's case; it is refused.

    timer=True keeps MuJoCo's mjData.timer: d.timer is {"step": TimerStat(duration, number), "adjoint": ...}, the GPU time of the
    engine's forward steps and of the taped steps' backward, and their counts, accumulated on the device from the last reset_timer()
    (diffneusim.engine.timer14; captured calls add theirs at every replay). Off by default: nothing is launched for it.

    d.mact [n, m.nmot]: the torque actuators' activation (diffneusim.engine.motors14; MuJoCo holds it in act after the muscles'), written
    by step; [n, 0] for a model without motors, for which nothing is launched.

    d.sensordata [n, m.nsensordata] (MuJoCo's mjData.sensordata): the model's sensors, written by step at its end state; [n, 0] for a
    model without sensors, for which nothing is loaded or launched.

    d.muscle_read [n, nmus, 4] (the model option muscle_read; None without it): per muscle, as the control step's last substep's fibre
    solve ended, the tendon force F_max f_T (N, the force the engine applies), the fibre force F_max (A f_L f_V + f_PE + beta v0) along
    the fibre (N), the fibre length l_ce (m) and the fibre velocity (l_ce - l_ce_prev) / dt (m/s); MUSCLE_READ names them. Written by
    step; diff.step returns it as its last output, differentiable.

    object_contact=True (a model whose objects have pairs with the body, the engine's objects build) keeps d.object_contact [n, K, nbody,
    5], written by step and diff.step at every control step (forward only, as MuJoCo's mj_contactForce and cfrc_ext are; no gradient
    through it): for object k and body b (m.body_names[b], the engine's bodies: the body of the geom touched), [0:3] the linear
    impulse on object k from body b's geoms over the control step (world frame, N s: the impact phase's impulses and the coupled solve's
    contact forces times the substep), [3] the largest substep normal force (the substep's normal impulse over its length, N), [4] the
    last substep's. Off by default: nothing is allocated, launched or changed for it (the step's results are bit for bit the same with
    it on)."""

    def __init__(self, m, n, dtype=torch.float32, device="cuda", timer=False, object_contact=False):
        assert device == "cuda", "Data runs on the GPU; the CPU build is diffneusim.engine.cpu14 (forward only)"
        assert torch.cuda.is_available(), "DiffNeuSim needs an NVIDIA GPU with CUDA 12.8 (torch.cuda.is_available() is False)"
        case = str(pathlib.Path(m.case_dir).resolve())
        assert not _CASE or _CASE[0] == case, (f"one muscle case per process: the engine's device tables hold {_CASE[0]}, and a Data for "
                                               f"{case} would overwrite them for every Data (start another process for {m.body})")
        _CASE[:1] = [case]
        from diffneusim.engine import engine14 as E
        # objects that touch the body (pairs=): the engine's objects build steps them with the body (docs/free-objects.md)
        self.coupling = bool(m.objects) and any(o["body_geoms"] for o in m.objects)
        assert not (m.sensors and self.coupling), (
            "sensors with objects that touch the body (the objects build) are not supported yet; sensors with objects on the floor alone "
            "are (diffneusim.sensors)")
        assert not (m.muscle_read and self.coupling), "the muscle read with objects that touch the body (the objects build) is not supported"
        self.engine = E.Engine14(n, dtype, case_dir=str(m.case_dir), device=device, objects=len(m.objects) if self.coupling else None,
                                 muscle_read=m.muscle_read)
        assert hasattr(self.engine.ext, "muscle_read") == m.muscle_read, (
            f"the engine {'has' if hasattr(self.engine.ext, 'muscle_read') else 'lacks'} the muscle read, the model asks for "
            f"{'it' if m.muscle_read else 'none'}")
        assert hasattr(self.engine.ext, "init_lane_world") == m.lane_world, (
            f"the engine runs the muscle stage with a world per {'lane' if hasattr(self.engine.ext, 'init_lane_world') else 'warp'}, the "
            f"model asks for lane_world {m.lane_world}")
        assert self.engine.qfrc_build == bool(m.nmot), (
            f"the engine {'takes' if self.engine.qfrc_build else 'has no'} applied force (torque actuators), the model has {m.nmot} motors")
        assert int(self.engine.ext.newton_iterations()) == m.iterations,             (f"the engine runs the Newton solve to {int(self.engine.ext.newton_iterations())} iterations, the model asks for "
             f"{m.iterations}")
        got = (float(self.engine.ext.fibre_tolerance()), int(self.engine.ext.fibre_iterations()))
        assert got == m.fibre, f"the engine runs the fibre solve at (tolerance, cap) {got}, the model asks for {m.fibre} ((0.0, 0): the fixed count)"
        got = float(self.engine.ext.activation_smoothing()) if hasattr(self.engine.ext, "activation_smoothing") else None
        assert got == m.activation_smoothing, (f"the engine runs the activation law with b {got!r}, the model asks for "
                                               f"{m.activation_smoothing!r} (None: the default law)")
        got = int(self.engine.ext.activation_integrator()) if hasattr(self.engine.ext, "activation_integrator") else None
        got = {v: k for k, v in _options.ACT_INTEGRATORS.items()}.get(got, got)   # the build's code -> the model option's name
        assert got == m.activation_integrator, (f"the engine runs the activation step {got!r}, the model asks for "
                                                f"{m.activation_integrator!r}")
        got = (float(self.engine.ext.timestep()), int(self.engine.sizes["nsub"]))
        assert got == (m.timestep, m.nsub), f"the engine runs {got[1]} substeps of {got[0]!r} s, the model asks for {m.nsub} of {m.timestep!r} s"
        got = tuple(int(x) for x in self.engine.ext.capacity())
        assert got == m.capacity, f"the engine holds {got[0]} contacts and {got[1]} rows per substep, the model asks for {m.capacity}"
        if self.coupling:
            got_it, got_tol = int(self.engine.ext.impact_iterations()), float(self.engine.ext.impact_tolerance())
            want_tol = 0.0 if m.impact_tolerance is None else m.impact_tolerance
            assert (got_it, got_tol) == (m.impact_iterations, want_tol), (
                f"the engine runs the impact solve to {got_it} sweeps at tolerance {got_tol!r}, the model asks for "
                f"{(m.impact_iterations, want_tol)} (0.0: precision default)")
            got_mt, want_mt = float(self.engine.ext.impact_merge_tolerance()), 0.0 if m.impact_merge_tol is None else m.impact_merge_tol
            assert got_mt == want_mt, (
                f"the engine drops the contacts of an impact round below the Schur fraction {got_mt!r}, the model asks for {want_mt!r} "
                f"(0.0: none dropped)")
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
        self.mact = f(n, m.nmot)   # the torque actuators' activation ([n, 0] without them; diffneusim.engine.motors14)
        self.motors = None
        if m.nmot:
            from diffneusim.engine.motors14 import Motors
            self.motors = Motors(m.motors, m.nv, m.timestep, dtype, device)
        self.l_opt = torch.as_tensor(m.case["lopt"], dtype=dtype, device=device)
        self.rom_excess = []   # resets let past the ball-joint range check (reset's allow_rom_excess): dict(worlds, max_excess)
        self.diverged = []     # steps let past the divergence check (step's allow_diverged): the diverged worlds' count per step
        self.fibre_capped = []  # with the model's fibre option: per step, the worlds whose fibre ended at the option's cap (never a stop)
        self.impact_capped = []  # with coupled objects: per step, the worlds whose impact solve stopped at the sweep cap (held and flagged)
        # the objects (m.objects): a per-world mask (an inactive object keeps its state; reset's object_active sets it) and their tables
        self.object_active = torch.ones(n, len(m.objects), dtype=torch.bool, device=device)
        if m.objects:
            self.object_pk = torch.as_tensor(m.object_pack, dtype=torch.float64, device=device)   # (objects14_gpu: always float64)
            if self.coupling:   # each object's pair geoms, geoms[goff[k]:goff[k + 1]] (objx14.cuh ObjTab)
                bg = [o["body_geoms"] for o in m.objects]
                self.object_goff = torch.tensor([sum(len(g) for g in bg[:i]) for i in range(len(bg) + 1)], dtype=torch.int32, device=device)
                self.object_geoms = torch.tensor([x for g in bg for x in g] or [0], dtype=torch.int32, device=device)
                self.object_coupled = torch.zeros(m.nsub, n, dtype=torch.int32, device=device)   # the last step's per-substep masks
            self.object_nonconv = torch.zeros(n, len(m.objects), dtype=torch.int32, device=device)   # the last step's per-object count
            # (the stage-2 path's; a scene with pairs leaves it 0: its objects step inside the engine)
            for o in m.objects:   # MuJoCo's qpos0 for a free joint: at the origin, the identity quaternion
                self.q[:, o["qadr"] + 3] = 1.0
            _check_object_tables(m, self)   # what the engine will run, read back against the model file
        self.scene_hash = m.scene_hash
        self.sensordata = f(n, m.nsensordata)
        self.muscle_read = f(n, m.nmus, E.MUSCLE_READ_N) if m.muscle_read else None
        self.sensors = None
        if m.sensors:   # the sensors' tables and extension (diffneusim.sensors), set up before any capture
            self.sensors = _sensors.Sensors(m, dtype, device)
        if timer:
            from diffneusim.engine.timer14 import Timer
            self.engine.timer = Timer(device)
        self._object_contact = None
        if object_contact:   # the engine fills [n, K, nbody, 6] (objx14.cuh kCfW: a sixth word, its substep scratch); the API shows five
            assert self.coupling, ("object_contact: the contact output of objects that touch the body (the engine's objects build); this "
                                   "model's objects have no pairs with the body")
            self._object_contact = f(n, *self.engine.contact_shape)
            assert self._object_contact.shape[1:] == (len(m.objects), len(m.body_names), 6), (self._object_contact.shape, len(m.body_names))

    @property
    def object_contact(self):
        """[n, K, nbody, 5]: the last control step's contact output (Data(..., object_contact=True)); a view of the engine's buffer"""
        assert self._object_contact is not None, "d.object_contact: this Data was made without it (Data(m, n, object_contact=True))"
        return self._object_contact[..., :5]

    @property
    def timer(self):
        """{stage: TimerStat(duration in s, number of calls)} for "step" and "adjoint" since the last reset_timer() (one copy to the
        host); Data(..., timer=True) only"""
        assert self.engine.timer is not None, "d.timer: this Data was made without its timer (Data(m, n, timer=True))"
        return self.engine.timer.read()

    def reset_timer(self):
        """the timer's durations and counts to zero, in place"""
        assert self.engine.timer is not None, "d.reset_timer: this Data was made without its timer (Data(m, n, timer=True))"
        self.engine.timer.reset()


def settings(m, d=None):
    """the run's settings, for its record: the model file loaded, its body and build, and every setting of the model's option block
    (diffneusim.model.OPTION_KEYS) with the value the run uses (the block's, else the default the engine runs; None: not in use), and,
    with d, the state's precision (Data's dtype: float32 the fast default, float64 the reference). What a bitwise rerun needs besides
    is the engine builds' flags (compiled_options()) and the execution environment (diffneusim.run_env.run_env())."""
    from diffneusim.model import KINEMATICS_KEYS, OPTION_KEYS
    mo, fib = m.model_option, m.fibre != (0.0, 0)
    o = dict(iterations=m.iterations, fibre_newton_iters=m.opt.fibre_newton_iters, fibre_tolerance=m.fibre[0] if fib else None,
             fibre_iterations=m.fibre[1] if fib else None, activation_smoothing=m.activation_smoothing,
             activation_integrator=m.activation_integrator, impact_iterations=m.impact_iterations, impact_tolerance=m.impact_tolerance,
             impact_merge_tol=m.impact_merge_tol,
             timestep=m.timestep, nsub=m.nsub, control_timestep=m.control_timestep, density=mo.get("density"),
             **{k: mo.get(k, True) for k in KINEMATICS_KEYS}, rom_knee=m.rom_knee, nconmax=m.capacity[0], njmax=m.capacity[1],
             reset_rounds=None if m.opt.reset_schedule else m.opt.reset_rounds,
             reset_schedule=None if m.opt.reset_schedule is None else [list(x) for x in m.opt.reset_schedule],
             reset_f32=m.opt.reset_f32, floor=m.floor, muscle_read=m.muscle_read, lane_world=m.lane_world)
    assert sorted(o) == sorted(OPTION_KEYS), sorted(set(o) ^ set(OPTION_KEYS))
    out = dict(model_file=str(m.model_file), body=m.body, build=m.build, option=o)
    if d is not None:
        out["precision"] = str(d.dtype).removeprefix("torch.")
    return out


def compiled_options():
    """{build name: [compiler flags]} of every engine build loaded in this process (diffneusim.options.compiled_options): what the
    engine runs, as built, e.g. "-DD16_ROM_KNEE_REFSAFE" in the extension's flags under X14_ROM_KNEE="refsafe" """
    return _options.compiled_options()


def _object_reset_state(m, d, q, objects):
    """the full (q, v) a reset writes when the model has objects: q [n, nq_body] keeps the objects' poses, q [n, nq] sets them; every
    velocity 0; then objects = {name: dict(pos, quat, linvel, angvel)} (each optional, [3] / [4] or batched [n, 3] / [n, 4]) sets those"""
    assert q.shape[1] in (m.nq_body, m.nq), f"reset: q is [n, nq_body] = {m.nq_body} or [n, nq] = {m.nq} wide, got {tuple(q.shape)}"
    qf = d.q.clone()
    qf[:, :q.shape[1]] = q
    vf = torch.zeros_like(d.v)
    for name, st in (objects or {}).items():
        o = m.object(name)
        unknown = set(st) - {"pos", "quat", "linvel", "angvel"}
        assert not unknown, f"reset: object {name!r} takes pos, quat, linvel, angvel; got {sorted(unknown)}"
        for key, dst, off, k in (("pos", qf, o["qadr"], 3), ("quat", qf, o["qadr"] + 3, 4), ("linvel", vf, o["dadr"], 3),
                                 ("angvel", vf, o["dadr"] + 3, 3)):
            if key in st:
                x = torch.as_tensor(st[key], dtype=dst.dtype, device=dst.device)
                assert x.shape in ((k,), (d.n, k)), f"reset: {name}.{key} is [{k}] or [n, {k}], got {tuple(x.shape)}"
                dst[:, off:off + k] = x
    for o in m.objects:
        quat = qf[:, o["qadr"] + 3:o["qadr"] + 7]
        assert bool(torch.isfinite(qf).all()) and bool((quat.norm(dim=1) > 0).all()), f"reset: object {o['name']}'s pose must be finite, its quaternion nonzero"
    return qf, vf


def reset(m, d, q, mask=None, act=None, lce=None, allow_rom_excess=False, objects=None, object_active=None, mact=None):
    """worlds in mask (all if None) to pose q [n, nq] (law chart), v = 0, warm start 0 (MuJoCo's mj_resetData), activation act (kept if
    None), the torque actuators' activation mact [n, nmot] (kept if None), and fibres: from l_opt to their equilibrium under m.opt, or, with lce given ([n, nmus] or [nmus], e.g. a recorded state from
    load_fibre_state), exactly that state with no equilibrium computed (as MuJoCo lets a caller set mjData's state).

    The ball-joint range check (on by default): a world whose ball joint (a hip) is past one of its angle bounds by more than
    m.rom_tolerance is refused. The engine bounds a ball by an explicit exponential spring, which its 2 ms step cannot integrate far past
    the bound (diffneusim.rom). project_rom(m, q) moves such a pose inside the ranges; allow_rom_excess=True sets it as given and records
    the reset in d.rom_excess (the worlds past the tolerance and the largest excess).

    With objects (m.objects): q is [n, nq_body] (the objects keep their poses) or [n, nq]; every velocity of a reset world is 0, then
    objects = {name: dict(pos, quat, linvel, angvel)} sets those parts, and object_active [n, nobj] (bool) sets the objects' per-world
    mask (kept if None)."""
    mask = torch.ones(d.n, dtype=torch.bool, device=d.q.device) if mask is None else mask
    w = mask.view(-1, 1)
    assert m.objects or (objects is None and object_active is None), "reset: objects / object_active need a model with objects"
    if m.objects:
        q, vf = _object_reset_state(m, d, q, objects)
        if object_active is not None:
            oa = torch.as_tensor(object_active, dtype=torch.bool, device=d.q.device)
            assert oa.shape == d.object_active.shape, f"reset: object_active is [n, nobj] = {tuple(d.object_active.shape)}"
            d.object_active.copy_(torch.where(w, oa, d.object_active))
    if m.roms:
        x = torch.where(mask, _rom.excess(m.roms, q), torch.zeros((), dtype=torch.float64, device=q.device))
        past = x > m.rom_tolerance
        npast = int(past.sum())
        if npast:
            worst = float(x.max())
            assert allow_rom_excess, (
                f"reset: {npast} worlds have a ball joint past its angle range by more than {m.rom_tolerance:.3f} rad (largest "
                f"{worst:.3f} rad; worlds {torch.nonzero(past).flatten()[:8].tolist()}): the engine's explicit range spring cannot integrate "
                f"such a state at its step and the world diverges. Move the poses inside the ranges with diffneusim.project_rom(m, q), or "
                f"pass allow_rom_excess=True, which records the reset in d.rom_excess")
            d.rom_excess.append(dict(worlds=npast, max_excess=worst))
    d.q.copy_(torch.where(w, q, d.q))
    if m.objects:
        d.v.copy_(torch.where(w, vf, d.v))
    else:
        d.v.masked_fill_(w, 0.0)
    d.warm.masked_fill_(w, 0.0)
    if act is not None:
        d.act.copy_(torch.where(w, act, d.act))
    if mact is not None:
        assert m.nmot, "reset: mact is a model with torque actuators' (this one has none)"
        mact = torch.as_tensor(mact, dtype=d.mact.dtype, device=d.mact.device)
        assert tuple(mact.shape) in ((d.n, m.nmot), (m.nmot,)), f"reset: mact is [n, nmot] = [{d.n}, {m.nmot}] or [nmot], got {tuple(mact.shape)}"
        assert bool(torch.isfinite(mact).all()), "reset: mact must be finite"
        d.mact.copy_(torch.where(w, mact, d.mact))
    if lce is not None:
        lce = torch.as_tensor(lce, dtype=d.lce.dtype, device=d.lce.device)
        assert lce.shape in ((m.nmus,), tuple(d.lce.shape)), f"a given fibre state is [nmus] or [n, nmus] = {tuple(d.lce.shape)}, got {tuple(lce.shape)}"
        assert bool(torch.isfinite(lce).all()) and bool((lce > 0).all()), "a given fibre state must be finite and positive"
        d.lce.copy_(torch.where(w, lce.expand_as(d.lce), d.lce))
        return
    d.lce.copy_(torch.where(w, d.l_opt.expand_as(d.lce), d.lce))
    equilibrate(m, d, mask)


class State(enum.IntFlag):
    """the state elements of state_size, get_state and set_state, as MuJoCo's mjtState: an element MuJoCo has keeps its mjtState bit,
    and a state is its elements' concatenation in the order of their bits, low to high (mj_getState's order). The objects' poses and
    velocities are in QPOS, QVEL and WARMSTART, as a MuJoCo free joint's are in qpos, qvel and qacc_warmstart."""
    QPOS = 1 << 1             # mjSTATE_QPOS: d.q [n, nq], the body's coordinates, then each object's position and quaternion
    QVEL = 1 << 2             # mjSTATE_QVEL: d.v [n, nv]
    ACT = 1 << 3              # mjSTATE_ACT: d.act [n, nmus], the muscles' activation
    WARMSTART = 1 << 4        # mjSTATE_WARMSTART: d.warm [n, nv], the contact solve's warm start (MuJoCo's qacc_warmstart)
    FIBRE = 1 << 13           # d.lce [n, nmus], the muscles' fibre lengths, integrated as act is (MuJoCo's muscles have no fibre state)
    OBJECT_ACTIVE = 1 << 14   # d.object_active [n, nobj] as 0 / 1: each object's per-world mask, as mjSTATE_EQ_ACTIVE is the
                              # equality constraints'
    MACT = 1 << 15            # d.mact [n, nmot], the torque actuators' activation (MuJoCo's act after the muscles'; width 0 without motors)
    PHYSICS = QPOS | QVEL | ACT | FIBRE | MACT  # mjSTATE_PHYSICS, with the fibres
    USER = OBJECT_ACTIVE                       # the part of mjSTATE_USER this engine's Data holds
    INTEGRATION = PHYSICS | USER | WARMSTART   # mjSTATE_INTEGRATION: everything a step reads besides the control, so a world set
                                               # to it steps on as the world it was read from


_ELEMENTS = (State.QPOS, State.QVEL, State.ACT, State.WARMSTART, State.FIBRE, State.OBJECT_ACTIVE, State.MACT)   # in bit order
_NOT_HELD = {0: "time", 5: "ctrl (a step's control is its argument)", 6: "qfrc_applied", 7: "xfrc_applied", 8: "eq_active", 9: "mocap_pos",
             10: "mocap_quat", 11: "userdata", 12: "plugin state"}
# the element's place in diff.step's tuple (q, v, lce, a, warm), with a model's motors (q, v, lce, a, warm, mact)
_DIFF = {State.QPOS: 0, State.QVEL: 1, State.FIBRE: 2, State.ACT: 3, State.WARMSTART: 4, State.MACT: 5}


def _state_fields(m, spec):
    """[(element, width)] of spec in mj_getState's order; a bit this engine's Data does not hold is refused"""
    spec = int(spec)
    assert spec >= 0, f"state spec {spec}: State bits"
    bad = [b for b in range(spec.bit_length()) if spec >> b & 1 and not (1 << b) & int(State.INTEGRATION)]
    assert not bad, (f"state spec {spec}: bit(s) {bad} ({', '.join(_NOT_HELD.get(b, 'not an mjtState element') for b in bad)}) are "
                     f"not in this engine's Data; its elements: {', '.join(e.name for e in _ELEMENTS)}")
    width = {State.QPOS: m.nq, State.QVEL: m.nv, State.ACT: m.nmus, State.WARMSTART: m.nv, State.FIBRE: m.nmus,
             State.OBJECT_ACTIVE: len(m.objects), State.MACT: m.nmot}
    return [(e, width[e]) for e in _ELEMENTS if spec & e]


def state_size(m, spec):
    """MuJoCo's mj_stateSize: one world's state width for the elements of spec (State bits)"""
    return sum(k for _, k in _state_fields(m, spec))


def _data_field(d, e):
    return {State.QPOS: d.q, State.QVEL: d.v, State.ACT: d.act, State.WARMSTART: d.warm, State.FIBRE: d.lce,
            State.OBJECT_ACTIVE: d.object_active, State.MACT: d.mact}[e]


def _check_state(state, n, size, like, what):
    """state is [n, size] or [size] (one state for every world), like's dtype and device: host metadata only, nothing read"""
    assert torch.is_tensor(state) and state.dtype == like.dtype and state.device == like.device, (
        f"{what}: the state is a {like.dtype} tensor on {like.device} (the Data's), got "
        f"{(state.dtype, state.device) if torch.is_tensor(state) else type(state)}")
    assert tuple(state.shape) in ((n, size), (size,)), f"{what}: the state is [n, size] = [{n}, {size}] or [size], got {tuple(state.shape)}"


def _check_mask(mask, n, like, what):
    assert mask.dtype == torch.bool and tuple(mask.shape) == (n,) and mask.device == like.device, (
        f"{what}: mask is a bool [n] = [{n}] tensor on {like.device}, got {mask.dtype} {tuple(mask.shape)} on {mask.device}")
    return mask.view(n, 1)


def get_state(m, d, spec, out=None):
    """MuJoCo's mj_getState, batched: the state of the elements of spec (State bits) of every world, [n, state_size(m, spec)] in the
    Data's dtype, its elements concatenated in the order of their bits (OBJECT_ACTIVE as 0 / 1). out: a [n, size] tensor to write
    instead of a new one (mj_getState's caller's buffer). No host read: a captured graph may call it. A bank of states is the caller's
    tensor of such rows; set_state sets worlds to them."""
    fields = _state_fields(m, spec)
    size = sum(k for _, k in fields)
    parts = [_data_field(d, e).to(d.q.dtype) if e == State.OBJECT_ACTIVE else _data_field(d, e) for e, _ in fields]
    if out is not None:
        assert out.dtype == d.q.dtype and out.device == d.q.device and tuple(out.shape) == (d.n, size), (
            f"get_state: out is a {d.q.dtype} [n, size] = [{d.n}, {size}] tensor on {d.q.device}, got {out.dtype} {tuple(out.shape)}")
        return torch.cat(parts, 1, out=out) if parts else out
    return torch.cat(parts, 1) if parts else d.q.new_zeros(d.n, 0)


def set_state(m, d, state, spec, mask=None):
    """MuJoCo's mj_setState, batched and in place: the worlds in mask (bool [n]; every world if None) take the state of the elements of
    spec (State bits) from state, [n, state_size(m, spec)] (row i for world i) or [state_size(m, spec)] (one state for every world),
    laid out as get_state writes it; every other world and every element outside spec keep their bits. Nothing is computed and no
    host read is made, so a captured graph may call it: as mj_setState, the state is set as given, without dn.reset's ball-joint
    range check or fibre equilibrium (a bank's rows are states get_state read from worlds the engine stepped). With State.INTEGRATION,
    a world set to a state steps on bit for bit as the world it was read from. One launch per element (two for OBJECT_ACTIVE).

    Without a gradient: on the taped path the state is diff.step's tensors, and diff.set_state sets them."""
    fields = _state_fields(m, spec)
    size = sum(k for _, k in fields)
    _check_state(state, d.n, size, d.q, "set_state")
    assert not (state.requires_grad and torch.is_grad_enabled()), (
        "set_state writes the Data in place, without a gradient; on the taped path dn.diff.set_state sets diff.step's tensors")
    w = None if mask is None else _check_mask(mask, d.n, d.q, "set_state")
    off = 0
    for e, k in fields:
        src, dst = state[..., off:off + k], _data_field(d, e)
        off += k
        if e == State.OBJECT_ACTIVE:
            src = src != 0
        if w is None:
            dst.copy_(src.expand_as(dst))
        else:
            torch.where(w, src, dst, out=dst)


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
    qb = d.q if not m.objects else d.q[:, :m.nq_body].contiguous()   # the body's coordinates (the objects follow them)
    d.engine.equil_lce(qb, d.lce, d.act, mask, outer=m.opt.reset_rounds, out=d.lce)


def reset_imbalance(m, d, per_muscle=False):
    """how far each world's fibres are from their equilibrium at its (q, act): the fibre-tendon force imbalance with the fibres at rest,
    in F_max units, the residual the reset's rounds drive to zero. [n] the largest |imbalance| over the muscles (per_muscle: [n, nmus],
    signed: positive where the tendon pulls harder than the fibre holds). Rigid tendons and Millard fibres held on their bound lce_min
    read 0. Right after dn.reset it is the reset's final imbalance (a reset whose rounds stopped short reads large); it reads Data's
    state as held (float32 by default) in float64, so the readout adds no rounding of its own, with a float32 state's bound at
    float32(lce_min) (where its fibres on the bound sit). The kernel is the engine's (k_mus_imbalance) in a build of its own, compiled on first use; the stepping build is not
    touched and no state is written."""
    qb = d.q if not m.objects else d.q[:, :m.nq_body].contiguous()
    r = d.engine.imbalance(qb.double(), d.lce.double(), d.act.double(), bound32=d.lce.dtype == torch.float32)
    return r if per_muscle else r.abs().amax(1)


def step(m, d, u, allow_diverged=False):
    """one control step (m.nsub substeps) with controls u [n, nu] (the muscles' excitations, then the torque actuators' controls: m.ctrl_names,
    m.ctrl_range; nu = nmus without motors), in place; returns this step's stats and flags (copies: the
    engine ORs flags into a persistent word and reuses both buffers, so they are cleared before the step and copied after it).

    The divergence check (on by default, as the taped step's: engine.step14.Window14): a world whose new state is non-finite or has a
    speed past pi / h is refused (one host sync per step). allow_diverged=True opts out and records the step's count in d.diverged."""
    from diffneusim.engine import divergence
    _check_scene(m, d, "step")
    assert (d.muscle_read is not None) == m.muscle_read, (
        f"the model {'asks for' if m.muscle_read else 'has no'} muscle_read, the Data was built {'without' if d.muscle_read is None else 'with'} it")
    if d.engine.timer is not None:
        d.engine.timer.begin("step")
    d.engine.zero_flags()
    if not m.objects:
        mot = {}
        if m.nmot:   # the torque actuators' force per substep (motors14), the engine's applied force
            assert tuple(u.shape) == (d.n, m.nu), f"step: u is [n, nu] = [{d.n}, {m.nu}] (the muscles' then the motors' controls), got {tuple(u.shape)}"
            qfrc, mact1 = d.motors.forces(u[:, m.nmus:], d.mact, m.nsub)
            u, mot = u[:, :m.nmus].contiguous(), dict(qfrc=qfrc)
        o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u, **mot)
        if m.nmot:
            d.mact.copy_(mact1)
        if d.sensors is not None:   # the sensors at the step's end state (one launch)
            d.sensors.forward(o["qpos"], o["qvel"], d.sensordata)
        if d.muscle_read is not None:
            d.muscle_read.copy_(o["read"])
        for k, dst in (("qpos", d.q), ("qvel", d.v), ("warm", d.warm), ("lce", d.lce), ("a", d.act)):
            dst.copy_(o[k])
    elif d.coupling:   # objects that touch the body: the engine's objects build steps them with the body, substep by substep
        nqb, nvb, k = m.nq_body, m.nv_body, len(m.objects)
        # clone (not .contiguous()): at n = 1 the slice is already contiguous, so .contiguous() aliases d.q / d.v / d.warm
        oq = d.q[:, nqb:].reshape(d.n, k, 7).clone(memory_format=torch.contiguous_format)
        ov = d.v[:, nvb:].reshape(d.n, k, 6).clone(memory_format=torch.contiguous_format)
        ow = d.warm[:, nvb:].reshape(d.n, k, 6).clone(memory_format=torch.contiguous_format)
        obj = dict(q=oq, v=ov, warm=ow, active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms,
                   contact=d._object_contact)
        o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u, obj=obj)
        if d.sensors is not None:
            d.sensors.forward(o["qpos"], o["qvel"], d.sensordata)
        for kk, dst in (("qpos", d.q[:, :nqb]), ("qvel", d.v[:, :nvb]), ("warm", d.warm[:, :nvb]), ("lce", d.lce), ("a", d.act)):
            dst.copy_(o[kk])
        d.q[:, nqb:] = oq.reshape(d.n, 7 * k)
        d.v[:, nvb:] = ov.reshape(d.n, 6 * k)
        d.warm[:, nvb:] = ow.reshape(d.n, 6 * k)
        d.object_coupled.copy_(o["coupled"])
    else:   # the body on the engine, then the objects' own substeps (they touch only the floor: their own islands)
        from diffneusim.engine import objects14_gpu
        nqb, nvb = m.nq_body, m.nv_body
        o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u)
        if d.sensors is not None:
            d.sensors.forward(o["qpos"], o["qvel"], d.sensordata)
        if d.muscle_read is not None:
            d.muscle_read.copy_(o["read"])
        for k, dst in (("qpos", d.q[:, :nqb]), ("qvel", d.v[:, :nvb]), ("warm", d.warm[:, :nvb]), ("lce", d.lce), ("a", d.act)):
            dst.copy_(o[k])
        if d.engine.timer is not None:   # (objects that touch only the floor step in their own kernels, outside the engine's timer)
            d.engine.timer.end("step")
        k = len(m.objects)
        q1, v1, w1, d.object_nonconv = objects14_gpu.control_step(d.object_pk, d.q[:, nqb:].reshape(d.n, k, 7), d.v[:, nvb:].reshape(d.n, k, 6),
                                                                  d.warm[:, nvb:].reshape(d.n, k, 6), d.object_active, m.nsub)
        d.q[:, nqb:] = q1.reshape(d.n, 7 * k)
        d.v[:, nvb:] = v1.reshape(d.n, 6 * k)
        d.warm[:, nvb:] = w1.reshape(d.n, 6 * k)
    if d.engine.timer is not None and not (m.objects and not d.coupling):
        d.engine.timer.end("step")
    ok = divergence.ok(d.q, d.v, d.lce, d.act)
    if d.engine.fibre_option or d.engine.impact_option:   # flagged worlds counted in the same sync as divergence.ok
        counts = [(~ok).sum()]
        if d.engine.fibre_option:
            counts.append(((o["flags"] & _options.FLAG_FIBRE_CAP) != 0).sum())
        if d.engine.impact_option:
            counts.append(((o["flags"] & _options.FLAG_IMPACT_CAP) != 0).sum())
        vals = torch.stack(counts).tolist()
        ndiv, idx = vals[0], 1
        if d.engine.fibre_option:
            d.fibre_capped.append(vals[idx])
            idx += 1
        if d.engine.impact_option:
            d.impact_capped.append(vals[idx])
    else:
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
    it out of the gradient on purpose at every step (diffneusim-experiments' env14 passes lce and a detached). That is a cut of every world's gradient, the way a reset written as
    `with torch.no_grad(): state = torch.where(done, start, state)` makes one for the worlds that did not reset (a reset that keeps the
    graph writes the same torch.where with gradients on: the reset worlds then start from constants, the others keep their graph).
    allow_cut=True opts out: a cut is then recorded in tape.cuts (window step index, which inputs) instead of refused, and a run that
    truncates its gradient on purpose says so in its output. diffneusim.checks.grad_flow checks the same per reward term.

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
    so the implicit-function gradient through it is not the forward's. Every capped world is counted per step in tape.capped. By
    default (capped_gradients=None), with objects coupled to the body a world whose capped substep was coupled is dropped from the
    gradient (from that step back to the window's start, as on_adjoint_flag's drop); other capped worlds keep theirs (the body path
    unchanged). capped_gradients="drop" drops every capped world; "keep" drops none; both are recorded in tape.capped."""

    def __init__(self, m, d, horizon, allow_cut=False, allow_diverged=False, on_adjoint_flag="raise", max_dropped=None,
                 flag_dump=None, diverged_grad="drop", capped_gradients=None):
        from diffneusim.engine import step14 as S14
        _check_scene(m, d, "Tape")
        self.engine = d.engine
        self.data = d   # the objects' per-world mask and tables (diff.step with objects)
        self.window = S14.Window14(d.n, horizon, word_bytes=d.q.element_size(), device=d.q.device, allow_diverged=allow_diverged,
                                   on_adjoint_flag=on_adjoint_flag, max_dropped=max_dropped, flag_dump=flag_dump,
                                   diverged_grad=diverged_grad,
                                   rec_words=int(d.engine.ext.rec_words()) if d.coupling else None,   # (the objects build's record stride)
                                   capped_gradients=capped_gradients)
        self.chart = S14.Chart14(json.loads(pathlib.Path(m.law_path).read_text()))
        self.allow_cut, self.cuts = bool(allow_cut), []
        self._prev_graph = {}

    def reset(self):
        self.window.reset()
        self._prev_graph = {}

    def mark_diverged(self, mask):
        """the caller's own divergence (allow_diverged=True only): the worlds of mask diverged at this window's last step in a quantity
        the engine does not see (a coupled object, an observation past the caller's bound); recorded in window.diverged (their worlds
        also in its "caller" list) and, under diverged_grad="drop", their gradient zeroed from that step back to the window's start,
        as the engine's own divergence"""
        self.window.mark_caller(mask)

    @property
    def capped(self):
        """the capped solves, per step: dict(window, step, n, worlds, dropped, rule) each (materialized at reset() / check())"""
        return self.window.capped_log

    @property
    def fibre_capped(self):
        """with the model's fibre option, the worlds whose fibre ended at the option's cap, per step: dict(window, step, n, worlds) each
        (materialized at reset() / check()); counted, their gradients kept, the run not stopped"""
        return self.window.fibre_capped_log

    @property
    def impact_capped(self):
        """with coupled objects, the worlds whose impact solve stopped at the sweep cap without meeting tolerance, per step:
        dict(window, step, n, worlds) each (materialized at reset() / check()); those worlds are held and never differentiated"""
        return self.window.impact_capped_log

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
    def step(m, tape, q, v, lce, a, u, warm, mact=None):
        """one taped control step: (q1, v1, lce1, a1, warm1); backward is the engine's adjoint (gradients reach q, v, lce, a, u). With
        the model's torque actuators, u is [n, nu] (the muscles' then the motors' controls), mact [n, nmot] their activation, and mact1
        is the last output: the motors' force per substep (diffneusim.engine.motors14) enters the engine as its applied force, whose
        cotangent the adjoint returns, so gradients reach both groups of u and mact (the filter's own path is torch's, outside the
        window's drop masks). With
        the model's sensors, (q1, v1, lce1, a1, warm1, sensordata1): their values at the step's end state, an output of the taped step
        whose cotangent the backward adds into q1's and v1's before the engine's adjoint (one launch each way). With the model's
        muscle read (the option muscle_read), its value [n, nmus, 4] (Data.muscle_read's) is the last output, its cotangent taken by
        the engine's adjoint at the control step's last substep"""
        from diffneusim.engine.step14 import Step14
        _check_scene(m, tape.data, "diff.step")
        tape._check_chain(dict(q=q, v=v))
        sens = tape.data.sensors
        extra = (sens,) if sens is not None else ()   # (without sensors the calls are today's)
        if m.muscle_read:
            extra = (sens, True)
        s1, m1 = (), ()
        assert (mact is not None) == bool(m.nmot), f"diff.step: mact [n, nmot] is a model with torque actuators' (this one has {m.nmot})"
        if m.nmot:   # (objects with motors are refused by Model.load)
            assert tuple(u.shape) == (q.shape[0], m.nu) and tuple(mact.shape) == (q.shape[0], m.nmot), (
                f"diff.step: u [n, nu] = [{q.shape[0]}, {m.nu}] and mact [n, nmot], got {tuple(u.shape)} and {tuple(mact.shape)}")
            qfrc, mact1 = tape.data.motors.forces(u[:, m.nmus:], mact, m.nsub)
            u, extra, m1 = u[:, :m.nmus].contiguous(), (sens, m.muscle_read, qfrc), (mact1,)
        if not m.objects:
            out = Step14.apply(q, v, lce, a, u, warm, tape.engine, tape.window, tape.chart, *extra)
            out, s1 = out[:5], out[5:]
        elif tape.data.coupling:   # objects with pairs with the body: one step and one adjoint for both (Step14Obj)
            from diffneusim.engine.step14 import Step14Obj
            nqb, nvb, k, d = m.nq_body, m.nv_body, len(m.objects), tape.data
            n = q.shape[0]
            obj = dict(active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms, contact=d._object_contact)
            qb1, vb1, l1, a1, wb1, qo1, vo1, wo1, *s1 = Step14Obj.apply(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), lce, a, u,
                                                                       warm[:, :nvb].contiguous(), q[:, nqb:].reshape(n, k, 7),
                                                                       v[:, nvb:].reshape(n, k, 6), warm[:, nvb:].reshape(n, k, 6),
                                                                       tape.engine, tape.window, tape.chart, obj, *extra)
            out = (torch.cat([qb1, qo1.reshape(n, 7 * k)], 1), torch.cat([vb1, vo1.reshape(n, 6 * k)], 1), l1, a1,
                   torch.cat([wb1, wo1.reshape(n, 6 * k)], 1))
        else:   # the body through the engine's adjoint; the objects through theirs (objects14_gpu: the transposed tangent maps)
            from diffneusim.engine import objects14_gpu
            nqb, nvb, k, d = m.nq_body, m.nv_body, len(m.objects), tape.data
            n = q.shape[0]
            qb1, vb1, l1, a1, wb1, *s1 = Step14.apply(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), lce, a, u, warm[:, :nvb].contiguous(),
                                                      tape.engine, tape.window, tape.chart, *extra)
            from diffneusim.engine.step14 import DropDiverged
            win, slot = tape.window, tape.window.t - 1   # (the slot Step14 just took)
            qo, vo = (DropDiverged.apply(x, win, slot) for x in (q[:, nqb:].reshape(n, k, 7), v[:, nvb:].reshape(n, k, 6)))
            qo1, vo1, wo1 = objects14_gpu.ObjStep.apply(qo, vo, warm[:, nvb:].reshape(n, k, 6), d.object_active, d.object_pk, m.nsub)
            win.mark_diverged_objects(qo1.detach(), vo1.detach(), slot)
            out = (torch.cat([qb1, qo1.reshape(n, 7 * k)], 1), torch.cat([vb1, vo1.reshape(n, 6 * k)], 1), l1, a1,
                   torch.cat([wb1, wo1.reshape(n, 6 * k)], 1))
        g = torch.is_grad_enabled()
        tape._prev_graph = {k: g and x.requires_grad for k, x in zip(("q", "v"), out[:2])}
        return tuple(out) + tuple(s1) + m1

    @staticmethod
    def get_state(m, x, spec):
        """get_state on the taped path: x = (q, v, lce, a, warm) as diff.step takes and returns them, (q, v, lce, a, warm, mact) with
        the model's motors; [n, state_size(m, spec)] in get_state's layout (torch.cat: the gradient flows back to x). OBJECT_ACTIVE, the
        Data's, is refused for a model with objects (get_state reads it)."""
        fields = _state_fields(m, spec)
        assert not any(e == State.OBJECT_ACTIVE and k for e, k in fields), (
            "diff.get_state: OBJECT_ACTIVE is the Data's, not diff.step's (dn.get_state reads it)")
        assert len(x) == 5 + bool(m.nmot), f"diff.get_state: x is (q, v, lce, a, warm{', mact' if m.nmot else ''}), diff.step's order"
        parts = [x[_DIFF[e]] for e, k in fields if e != State.OBJECT_ACTIVE and not (e == State.MACT and not k)]
        return torch.cat(parts, 1) if parts else x[0].new_zeros(x[0].shape[0], 0)

    @staticmethod
    def set_state(m, x, state, spec, mask=None):
        """set_state on the taped path, as torch.where: x = (q, v, lce, a, warm) as diff.step takes and returns them ((q, v, lce, a, warm,
        mact) with the model's motors); returns the new
        tuple, in which the worlds in mask (bool [n]; every world if None) hold the elements of spec from state ([n, size] or [size],
        get_state's layout) and every other world holds x's. The set worlds' cotangent is cut (their earlier steps get none through
        the set elements) and every other world's passes unchanged; a state that requires grad gets the set worlds'. No host read, so
        a captured window may call it. OBJECT_ACTIVE, the Data's, is refused for a model with objects: the steps and the floor objects'
        backward read the Data's mask, so it is set with dn.set_state between windows."""
        fields = _state_fields(m, spec)
        assert len(x) == 5 + bool(m.nmot), f"diff.set_state: x is (q, v, lce, a, warm{', mact' if m.nmot else ''}), diff.step's order"
        assert not any(e == State.OBJECT_ACTIVE and k for e, k in fields), (
            "diff.set_state: OBJECT_ACTIVE is the Data's mask, read by the window's steps and the floor objects' backward: set it with "
            "dn.set_state between windows (a spec without it, e.g. State.INTEGRATION & ~State.OBJECT_ACTIVE, on the taped path)")
        n = x[0].shape[0]
        _check_state(state, n, sum(k for _, k in fields), x[0], "diff.set_state")
        w = None if mask is None else _check_mask(mask, n, x[0], "diff.set_state")
        out, off = list(x), 0
        for e, k in fields:
            src = state[..., off:off + k]
            off += k
            if e == State.OBJECT_ACTIVE or (e == State.MACT and not k):
                continue
            i = _DIFF[e]
            assert tuple(out[i].shape) == (n, k), f"diff.set_state: x[{i}] is [n, {k}], got {tuple(out[i].shape)}"
            out[i] = src.expand(n, k).clone(memory_format=torch.contiguous_format) if w is None else torch.where(w, src, out[i])
        return tuple(out)

    @staticmethod
    def activation(m, d, u, a, dt=None):
        """the activation step on [nmus, n] tensors with its VJP: one explicit Euler step of dt seconds; dt None is one substep,
        m.timestep (not the control step, m.control_timestep, which runs m.nsub of them)"""
        from diffneusim.engine.act14 import Act14
        return Act14.apply(u, a, d.engine.ext, m.timestep if dt is None else dt)


def kinematics(m, device="cuda"):
    """the body's kinematics (forward kinematics, COM, twists) on [nq, n] poses: diffneusim.model.monitor.DnModelMonitor, compiled by
    default; the model file's option block sets fk_compile, fk_pointwise and twist_compile (false: the eager form, the paper's)"""
    from diffneusim.model import KINEMATICS_KEYS
    from diffneusim.model.monitor import DnModelMonitor
    _options.check_environment()
    kin = {k: m.model_option.get(k, True) for k in KINEMATICS_KEYS}
    return DnModelMonitor(m.model_path, device=device, **kin)


def contact_query(m, monitor, device="cuda", dtype=torch.float32):
    """each foot's floor contact from poses, in the law's own colliders (diffneusim.engine.kin_contact14.FootTouch14)"""
    from diffneusim.engine.kin_contact14 import FootTouch14
    return FootTouch14(m.law_path, monitor, device, dtype)


def actuator_length(m, q):
    """Muscle-tendon length l_MTU [n, nmus] (the muscles' columns) at body poses q [n, nq_body] (or [n, nq] with objects).
    MuJoCo analogue: mjData.actuator_length (batched, gear 1 only; diffneusim.engine.transmission14)."""
    return _transmission.actuator_length(m, q)


def actuator_moment(m, q, sparse=False):
    """Muscle-tendon moment-arm matrix dl/dq at body poses q [n, nq_body] (or [n, nq] for a model with objects),
    dense [n, nmus, nv_body] or CSR [n, nJmom] matching (m.moment_rownnz, m.moment_rowadr, m.moment_colind) when sparse=True.
    MuJoCo analogue: mjData.actuator_moment (batched, gear 1 only; diffneusim.engine.transmission14)."""
    return _transmission.actuator_moment(m, q, sparse=sparse)


def transmission(m, q, sparse=False):
    """Muscle-tendon lengths and moment arms (L, R) from one launch at body poses q [n, nq_body] (or [n, nq] with objects).
    MuJoCo analogue: mj_transmission (batched, gear 1 only; diffneusim.engine.transmission14)."""
    return _transmission.transmission(m, q, sparse=sparse)
