"""The engine's options: one process-wide store the engine reads its options from, set through the API (Model.load, or
diffneusim.options.set), never from the process environment.

Keys are the option names, values strings (the form the engine parses, as it parsed its environment before the split). An unset
option takes the reading site's default. The engine reads some options at import (the body build, the fibre Newton count), so they
must be set before the first engine import; set() refuses a change to one of those once the
module that reads it is imported. Build-flag variables (D16_ENGINE_EXTRA, SOFT14_EXTRA, SOFT_CAPI_EXTRA) and the process's own
variables (CXX, CUDA_HOME, XDG_CACHE_HOME, OMP_NUM_THREADS, CUDA_VISIBLE_DEVICES) stay process environment variables, documented in
the README, as MuJoCo keeps MUJOCO_PLUGIN_PATH.

Every engine option, with the module that reads it:
  D16_BODY                    the body build (engine/d16_body.py, at import)
  D16_BODY_DIR                the outside body directory holding body.toml when loading a body outside the package (engine/d16_body.py,
                              at import; unset for shipped bodies)
  ENGINE14_KFIB               the fibre solve's fixed Newton count, in the step and the reset (engine/engine14.py at import,
                              engine/x14cpu.py); default 6. A run sets it in its model file, "option": {"fibre_newton_iters": N},
                              which Model.load turns into this option; set directly, Model.load refuses it unless the model's option
                              block carries the same value (6 without one); the engine's count is read back and a mismatch refused
  X14_VARIANT                 the contact set of the bodiless 14x law the engine's own tests build (engine/engine14.py,
                              engine/soft14.py); default "mm". A body never reads it (its build and law are its own), so Model.load
                              refuses another value: a body's contact floor is the model option floor
  X14_CAPACITY                the substep's contacts / constraint rows, "64/255" (the default) or a larger build such as "128/511" or
                              "192/831" (96 to 192 contacts in 32-contact words, 287 to 1023 rows one short of a 32-row word;
                              engine/engine14.py, at import). A run sets it in its model file, "option": {"nconmax": C, "njmax": R},
                              which Model.load turns into this option; set directly, Model.load refuses it unless the model's option
                              block carries the same capacity (64/255 without one). The loaded build's capacity is read back and a
                              mismatch refused
  X14_ROM_KNEE                the hips' ball_rom spring past its bound: "legacy" (the default: exponential up to x / w = 12, linear past
                              it, as every release) or "refsafe" (linear past the knee where its explicit step reaches omega h = 1/2,
                              stable far past the bound; a separate build, -DD16_ROM_KNEE_REFSAFE; engine/engine14.py, engine/soft14.py,
                              engine/cpu_lib.py; at import). A run sets it in its model file, "option": {"rom_knee": "refsafe"} in a
                              copy of the .dnmodel, which Model.load turns into this option; set directly, Model.load refuses it unless
                              the model's option block carries the same value
  X14_ITERATIONS              the 14x Newton solve's iteration cap, an integer; unset: the law's (6 in the n6t12 laws); a separate
                              build (-DD16_X14_ITERATIONS=N; engine/engine14.py, engine/cpu_lib.py; at import). A run sets the cap
                              in its model file, "option": {"iterations": N} in a copy of the .dnmodel, which Model.load turns into
                              this option; set directly, Model.load refuses it unless the model's option block carries the same
                              value (the low-level builds, cpu_lib.build and engine14.load_ext, take it as given: the measurement
                              tools'); the loaded build's cap is read back and a mismatch refused
  X14_FIBRE_TOL, X14_FIBRE_ITERS   the step's Millard fibre solve to a tolerance: the fixed count's iterations (ENGINE14_KFIB), and a
                              fibre whose residual before the last of them was at or above X14_FIBRE_TOL (F_max units, a positive
                              number) goes on until |R| < X14_FIBRE_TOL or X14_FIBRE_ITERS projected Newton iterations in all (an
                              integer past the fixed count; engine14 refuses one at or below it); every other fibre ends where it does
                              without the option, and a fibre that ends at the cap sets bit 1 << 9 of its world's flag word
                              (engine14.FLAG_FIBRE_CAP). Both or neither; unset: the fixed count. A separate build
                              (-DD16_X14_FIBRE_TOL, -DD16_X14_FIBRE_ITERS; engine/engine14.py, engine/cpu_lib.py; at import). A run sets
                              them in its model file, "option": {"fibre_tolerance": tol, "fibre_iterations": N}, which Model.load turns
                              into these options; set directly, Model.load refuses them unless the model's option block carries the same
                              values; the loaded build's values are read back and a mismatch refused
  X14_LANE_WORLD              "1": the GPU step and its adjoint run the muscle stage with a world per lane (core/soft/gpu/k_mus_lw.cuh:
                              one warp steps the same muscle of 32 worlds) in place of a world per warp; "0" (the default): as every
                              release. The same law and the same roots, in another order of operations: float64 results equal to
                              rounding, float32 results not bit for bit. A Millard body of nv <= 64, with or without coupled objects,
                              without polynomial paths, moving-site intervals, the fibre tolerance, the smooth activation or the muscle
                              read (each refused); the CPU engine and the reset are not affected. A separate build
                              (-DD16_X14_LANE_WORLD; engine/engine14.py, at import). A run sets it in its model file, "option":
                              {"lane_world": true}, which Model.load turns into this option; set directly, Model.load refuses it
                              unless the model's option block carries the same value. Experimental: off by default
  X14_ACT_SMOOTHING           the muscles' activation law: unset, the default (MuJoCo's muscle activation, with tausmooth); set, the
                              smooth law of OpenSim's DeGrooteFregly2016Muscle with this tanh steepness b (a positive number, written as
                              repr(float) writes it; core/soft/muscle.h muscle_dynamics), for every muscle of the body, in the step and
                              its adjoint, on the GPU and the CPU engine alike. A separate build (-DD16_X14_ACT_SMOOTHING=b;
                              engine/engine14.py, engine/cpu_lib.py; at import). A run sets it in its model file, "option":
                              {"activation_smoothing": b}, which Model.load turns into this option; set directly, Model.load refuses it
                              unless the model's option block carries the same value; the loaded build's value is read back (an option
                              build exports it, the default build does not) and a mismatch refused
  X14_ACT_INTEGRATOR          the step that advances every muscle's activation over a substep: unset, explicit Euler (MuJoCo's, the
                              default); "implicit_exp_midpoint", the implicit exponential midpoint step (second order, its result between
                              the previous activation and the excitation; core/soft/muscle.h act_root), with either activation law, in the
                              step and its adjoint, on the GPU and the CPU engine alike. A separate build (-DD16_X14_ACT_INTEGRATOR=1;
                              engine/engine14.py, engine/cpu_lib.py; at import). A run sets it in its model file, "option":
                              {"activation_integrator": "implicit_exp_midpoint"}, which Model.load turns into this option ("euler", or
                              no key, leaves it unset); set directly, Model.load refuses it unless the model's option block carries the
                              same value; the loaded build's integrator is read back and a mismatch refused
  X14_IMPACT_ITERS, X14_IMPACT_TOL   the impact phase's sweep cap and stopping tolerance (obj14.h kImpactSweeps, kImpactTol; objx14.cuh
                              obj_impact): independent and each optional; unset keeps 20,000 sweeps and 1e-6 float32 / 1e-13 float64.
                              A solve that reaches the cap without meeting tolerance holds the world (body and objects) and sets bit
                              1 << 10 of its world's flag word (engine14.FLAG_IMPACT_CAP) beside overflow; never differentiated. A
                              separate objects build (-DD16_X14_IMPACT_ITERS=N, -DD16_X14_IMPACT_TOL=tol; engine/engine14.py,
                              engine/objects14_gpu.py, engine/cpu_lib.py; read when an objects extension is loaded). A run sets them in its model file,
                              "option": {"impact_iterations": N, "impact_tolerance": tol} (either or both), which Model.load turns
                              into these options; set directly, Model.load refuses them unless the model's option block carries the
                              same values; the loaded build's values are read back and a mismatch refused
  X14_IMPACT_MERGE_TOL        the impact phase drops dependent contacts from a round (core/soft/x14/impact_merge14.h; obj14.h
                              kImpactMergeTol; objx14.cuh obj_impact): the round's contacts are taken deepest first (the one whose
                              touch sets the round's event first), and a contact whose rows the kept ones already span is not fired:
                              its Schur complement given the kept contacts has a trace below this fraction of the trace of its own
                              3 x 3 block. The dropped contact leaves the round's rows, impulses and fired record and stays in the soft
                              solve, as a contact left closing at the fired-contact cap does. Several contacts of one body whose rows
                              are dependent (geoms of one bone touched at the same instant) make an impulse system the sweeps
                              solve very slowly; unset or 0 keeps every contact (the solve is then the one without this option, bit
                              for bit). A positive number, written as repr(float) writes it. No value is a default: 1e-3 was derived
                              from a float64 replica of held impacts and of policy rollouts (it is far above float32 rounding; a few
                              rounds of independent contacts have fractions below it, and their impulse then changes by a fraction of a
                              metre per second). A separate objects build (-DD16_X14_IMPACT_MERGE_TOL=f); a run sets it in its
                              model file, "option": {"impact_merge_tol": f}, which Model.load turns into this option; set directly,
                              Model.load refuses it unless the model's option block carries the same value; the loaded build's value is
                              read back and a mismatch refused
  X14_TIMESTEP, X14_NSUB      the control step's substeps: X14_NSUB substeps of X14_TIMESTEP seconds (a positive number, written as
                              repr(float) writes it) in place of the law's (5 of 0.002 s). The control step they make is the law's
                              0.01 s (to 1e-12) unless X14_CONTROL_TIMESTEP states another. Every contact and limit solref time constant at
                              least 2 x X14_TIMESTEP (refsafe would raise it), and no objects. The rigid step, the muscle stage,
                              the limits' and contacts' refsafe, the adjoint and the divergence bound (pi / X14_TIMESTEP) run the
                              option's substep;
                              the reset keeps the law's. Both or neither; unset: the law's. A separate build (-DD16_X14_TIMESTEP,
                              -DD16_X14_NSUB; engine/engine14.py, engine/cpu_lib.py, engine/divergence.py; at import). A run sets them
                              in its model file, "option": {"timestep": h, "nsub": N}, which Model.load turns into these options; set
                              directly, Model.load refuses them unless the model's option block carries the same values; the loaded
                              build's values are read back and a mismatch refused
  X14_CONTROL_TIMESTEP        the control step in seconds (written as repr(float) writes it), the interval at which the excitation is
                              applied and the sensors are read, when it is not the law's 0.01 s: X14_NSUB x X14_TIMESTEP must equal it
                              exactly, as decimal numbers, and nothing is rounded or derived. Needs both of them. Not a compiler flag:
                              the engine runs X14_NSUB substeps whatever their sum (engine/engine14.py; at import). A run sets it in
                              its model file, "option": {"timestep": h, "nsub": N, "control_timestep": T}, under the same rules
  X14_TAPE_BUDGET_GB         the 14x tape's budget in decimal GB, a positive number (engine/engine14.py tape_budget_bytes, read when a
                              tape is planned); unset: 16, a 24 GB card's. Not checked against the device: a budget the card cannot
                              hold fails at the tape's allocation
  X14_EQUIL_SCHEDULE          a Geyer case's reset schedule "rounds:dt,...", dt in seconds (the Geyer-root reset: these launches of the
                              fibre solve, the first from the seed, the rest in place, instead of the unset reset's 8 rounds at
                              dt 0.002 s; e.g. "8:0.1,4:2.0", 8 rounds at 0.1 s then 4 at 2.0 s, which brings a Geyer case's fibres
                              to the static root; engine/engine14.py, engine/cpu14.py, read when the engine is made); default none
                              (the reset unchanged); a Millard case refuses it
  X14_MILLARD_EQUIL_SCHEDULE  a Millard case's reset schedule "rounds:dt,..." (engine/engine14.py, engine/cpu14.py); default none
  X14_MILLARD_RESET_F32       that schedule's rounds at the engine's precision ("1") or on float64 copies ("0"); default "0".
                              A run sets these three in its model file, "option": {"reset_schedule": [[rounds, dt], ...],
                              "reset_f32": true}, which Model.load turns into the schedule option of the case's law and
                              X14_MILLARD_RESET_F32; set directly, Model.load refuses them unless the model's option block carries
                              the same values; the engine's schedule and precision are read back and a mismatch refused
  D16_ENGINE_SRC_ROOT         another source tree for the G1 extension (engine/soft_engine.py; a test option)
  DN_VIEW_CPU_F64             "1": the viewer's live simulation in float64 (engine/live14.py; the viewer's label shows its precision),
                              as Data's dtype chooses the training state's
  DN_CPU_NO_VARINIT           "1": the viewer's CPU engine built without -ftrivial-auto-var-init (a GCC < 12 compiler; engine/cpu_lib.py)
  DN_CPU_THREADS              the OS threads the CPU engine spreads the worlds of a step over (engine/x14cpu.py, read when an engine is made);
                              default "1". The results do not depend on it
  DN_RENDER_SELFCOL, DN_GEOM_DEBUG, DN_DNREC_MTU   the renderer and records (viz/)
  DN_DNREC_VEC                "0": a record is built frame by frame, "1" (default): over all frames at once; the same bytes, only slower
                              with "0" (viz/rl_env_render.py)
  FULLBODY_DNMODEL            the body file of the renderer's fullbody records (viz/rl_env_render.py, at import); no default

Settings that change results are not options here: they stay with the model, in its file's "option" block (diffneusim.model.
model_option, as MuJoCo reads <option>), or with the render, in diffneusim.viz.renderer.RenderOptions. MOVED names the options that
became such settings; set() and check_environment() refuse them with where each went.
"""

ENGINE_OPTIONS = ("D16_BODY", "D16_BODY_DIR", "ENGINE14_KFIB", "X14_VARIANT", "X14_CAPACITY", "X14_ROM_KNEE", "X14_ITERATIONS", "X14_FIBRE_TOL", "X14_FIBRE_ITERS",
                  "X14_ACT_SMOOTHING", "X14_ACT_INTEGRATOR", "X14_LANE_WORLD", "X14_IMPACT_ITERS", "X14_IMPACT_TOL", "X14_IMPACT_MERGE_TOL", "X14_TIMESTEP", "X14_NSUB", "X14_CONTROL_TIMESTEP", "X14_TAPE_BUDGET_GB", "X14_EQUIL_SCHEDULE",
                  "X14_MILLARD_EQUIL_SCHEDULE", "X14_MILLARD_RESET_F32",
                  "D16_ENGINE_SRC_ROOT", "DN_VIEW_CPU_F64", "DN_CPU_NO_VARINIT", "DN_CPU_THREADS", "DN_RENDER_SELFCOL", "DN_GEOM_DEBUG", "DN_DNREC_MTU", "DN_DNREC_VEC",
                  "FULLBODY_DNMODEL")
# the model options whose faster implementation is the default (a .dnmodel's "option" block, diffneusim.model.model_option); a
# paper-exact run loads a copy of its model whose option block sets each of them to the paper's value
FAST_DEFAULTS = {"fk_compile": (True, False), "fk_pointwise": (True, False), "twist_compile": (True, False)}   # key: (default, paper)
# former options that are now model or render settings: name -> where the setting is now
MOVED = {"DN_FK_COMPILE": 'the model option "fk_compile" (the "option" block of a copy of the .dnmodel; diffneusim.model.write_model)',
         "DN_FK_POINTWISE": 'the model option "fk_pointwise" (the "option" block of a copy of the .dnmodel; diffneusim.model.write_model)',
         "DN_TWIST_COMPILE": 'the model option "twist_compile" (the "option" block of a copy of the .dnmodel; diffneusim.model.write_model)',
         "DN_RENDER_LOOK": "the render option RenderOptions.look (diffneusim.viz.renderer; the viewer's and to_mp4's --look)",
         "D16_G1_LAW": ("the G1's law file itself, given where the law is made (diffneusim.engine.g1_law.CpuLaw / GpuLaw(..., law_path=...)): "
                        "a law with other contact pairs is another model file"),
         "DN_VIEW_FIBER_INIT_ITERS": ("the model option \"reset_rounds\" (the viewer's live simulation resets as its model file says; a "
                                      "shipped body: 8 rounds)")}
# the engine options Model.load sets from the model file's option block: name -> the block's key (set another way, refused at Model.load)
MODEL_SET = {"X14_ITERATIONS": "iterations", "ENGINE14_KFIB": "fibre_newton_iters", "X14_FIBRE_TOL": "fibre_tolerance",
             "X14_FIBRE_ITERS": "fibre_iterations", "X14_ACT_SMOOTHING": "activation_smoothing", "X14_ACT_INTEGRATOR": "activation_integrator", "X14_IMPACT_ITERS": "impact_iterations", "X14_IMPACT_TOL": "impact_tolerance",
             "X14_IMPACT_MERGE_TOL": "impact_merge_tol", "X14_TIMESTEP": "timestep", "X14_NSUB": "nsub", "X14_CONTROL_TIMESTEP": "control_timestep", "X14_ROM_KNEE": "rom_knee",
             "X14_CAPACITY": "nconmax / njmax", "X14_EQUIL_SCHEDULE": "reset_schedule", "X14_MILLARD_EQUIL_SCHEDULE": "reset_schedule",
             "X14_MILLARD_RESET_F32": "reset_f32", "X14_LANE_WORLD": "lane_world", "D16_BODY": "floor (and the body loaded)",
             "D16_BODY_DIR": "the outside body directory loaded"}
# options read once, at the import of the module (or modules) that read them
_AT_IMPORT = {"D16_BODY": "diffneusim.engine.d16_body", "D16_BODY_DIR": "diffneusim.engine.d16_body", "ENGINE14_KFIB": ("diffneusim.engine.engine14", "diffneusim.engine.x14cpu", "diffneusim.engine.cpu14"), "X14_CAPACITY": "diffneusim.engine.engine14",
              "X14_ROM_KNEE": "diffneusim.engine.engine14", "X14_ITERATIONS": "diffneusim.engine.engine14",
              "X14_FIBRE_TOL": "diffneusim.engine.engine14", "X14_FIBRE_ITERS": "diffneusim.engine.engine14",
              "X14_ACT_SMOOTHING": "diffneusim.engine.engine14", "X14_ACT_INTEGRATOR": "diffneusim.engine.engine14",
              "X14_CONTROL_TIMESTEP": "diffneusim.engine.engine14",
              "X14_LANE_WORLD": "diffneusim.engine.engine14",
              "FULLBODY_DNMODEL": "diffneusim.viz.rl_env_render"}


class _Store:
    """a str -> str mapping with the read interface the engine used on its environment (get, [], in, items)"""

    def __init__(self):
        self._d = {}

    def get(self, k, default=None):
        return self._d.get(k, default)

    def __getitem__(self, k):
        return self._d[k]

    def __contains__(self, k):
        return k in self._d

    def __iter__(self):
        return iter(list(self._d))

    def items(self):
        return list(self._d.items())


# options that enter a compiled build (the engine extension's flags or headers, a CPU build's flags), with the modules that build or load
# one from them at import: once one of those is imported, its build follows the value it read, and a change could no longer reach it
COMPILE_TIME = {"D16_BODY": ("diffneusim.engine.d16_body",),
                "D16_BODY_DIR": ("diffneusim.engine.d16_body",),
                "X14_VARIANT": ("diffneusim.engine.engine14", "diffneusim.engine.soft14"),
                "X14_CAPACITY": ("diffneusim.engine.engine14",),
                "X14_TIMESTEP": ("diffneusim.engine.engine14", "diffneusim.engine.divergence"),
                "X14_NSUB": ("diffneusim.engine.engine14", "diffneusim.engine.divergence"),
                "X14_ROM_KNEE": ("diffneusim.engine.engine14", "diffneusim.engine.soft14"),
                "D16_ENGINE_SRC_ROOT": ("diffneusim.engine.soft_engine",),
                "DN_CPU_NO_VARINIT": ("diffneusim.engine.live14",)}
# the value an unset option takes where it is read (setting that value is no change)
DEFAULTS = {"X14_VARIANT": "mm", "X14_CAPACITY": "64/255", "X14_ROM_KNEE": "legacy", "ENGINE14_KFIB": "6", "X14_MILLARD_RESET_F32": "0", "X14_LANE_WORLD": "0",
            "DN_CPU_NO_VARINIT": "0", "DN_CPU_THREADS": "1"}


OPTIONS = _Store()
_BUILT = {}   # name: compiler flags of every engine build loaded in this process (record_build)
_IMPACT_LOCKED = False   # set once an objects extension reads X14_IMPACT_ITERS / X14_IMPACT_TOL


def lock_impact():
    """mark X14_IMPACT_ITERS and X14_IMPACT_TOL locked once an objects extension has read them"""
    global _IMPACT_LOCKED
    _IMPACT_LOCKED = True


def value(k):
    """the value option k has where the engine reads it: the one set, else its default (None: no default)"""
    return OPTIONS.get(k, DEFAULTS.get(k))


def set(**opts):
    """set engine options (strings). Refused: a name outside ENGINE_OPTIONS, a non-string value, a different value for an option set
    before (an explicit value is never replaced, by a caller or by Model.load's defaults: the run would use one of them silently), and
    a change to an option that enters a build or is read at import once a module that reads it is imported (it could not take effect)"""
    import sys
    for k, v in opts.items():
        assert k not in MOVED, f"{k} is no longer an engine option: the setting is {MOVED.get(k)}"
        assert k in ENGINE_OPTIONS, f"{k} is not an engine option ({ENGINE_OPTIONS})"
        assert isinstance(v, str), f"engine option {k}: values are strings, got {v!r}"
        assert k not in OPTIONS or OPTIONS[k] == v, \
            f"engine option {k} was set to {OPTIONS[k]!r} and is now given {v!r}: an option set explicitly is never replaced; set it once"
        at = _AT_IMPORT.get(k, ())
        readers = [m for m in COMPILE_TIME.get(k, ()) + ((at,) if isinstance(at, str) else at) if m in sys.modules]
        assert not readers or value(k) == v, \
            (f"engine option {k} is read when {readers[0]} is imported, which has happened (with {value(k)!r}): {v!r} could not take "
             f"effect; set it before the engine's first import")
        if k in ("X14_IMPACT_ITERS", "X14_IMPACT_TOL", "X14_IMPACT_MERGE_TOL"):
            assert not _IMPACT_LOCKED or value(k) == v, (
                f"engine option {k} is read when an objects extension is loaded, which has happened (with {value(k)!r}): {v!r} could "
                f"not take effect; set it before loading an objects build")
        OPTIONS._d[k] = v


def record_build(name, flags):
    """called by the engine's builders when a build is loaded: its name and the compiler flags it was built with"""
    _BUILT[name] = tuple(flags)


def compiled_options():
    """{build name: [compiler flags]} of every engine build loaded in this process (the GPU extension, the CPU builds), so a job can
    assert what it runs, e.g. that "-DD16_ROM_KNEE_REFSAFE" is in the extension's flags for X14_ROM_KNEE="refsafe" """
    return {k: list(v) for k, v in _BUILT.items()}


def rom_knee_flags():
    """the compiler flags of X14_ROM_KNEE (the GPU extension, the CPU law and the CPU engine build the same law)"""
    v = OPTIONS.get("X14_ROM_KNEE", "legacy")
    assert v in ("legacy", "refsafe"), f"X14_ROM_KNEE={v!r}: legacy or refsafe"
    return ["-DD16_ROM_KNEE_REFSAFE"] if v == "refsafe" else []


def iterations_flags():
    """the compiler flags of X14_ITERATIONS (the GPU extension and the CPU engine build the same cap); unset: none (the law's cap)"""
    v = OPTIONS.get("X14_ITERATIONS")
    if v is None:
        return []
    assert str(v).isdigit() and int(v) > 0, f"X14_ITERATIONS={v!r}: a positive integer"
    return [f"-DD16_X14_ITERATIONS={int(v)}"]


def lane_world():
    """X14_LANE_WORLD: whether the GPU extension runs the muscle stage with a world per lane"""
    v = OPTIONS.get("X14_LANE_WORLD", "0")
    assert v in ("0", "1"), f"X14_LANE_WORLD={v!r}: 0 or 1"
    return v == "1"


def parse_schedule(name, v):
    """a reset schedule option's value "rounds:dt,..." -> [(rounds, dt), ...]: rounds a positive integer, dt a positive number of seconds
    (e.g. "8:0.1,4:2.0": 8 rounds at 0.1 s, then 4 at 2.0 s); None for "" (unset); anything else is refused"""
    if not v:
        return None
    out = []
    for part in v.split(","):
        r, sep, d = part.partition(":")
        ok = sep == ":" and r.isdigit() and int(r) >= 1 and d.replace(".", "", 1).isdigit() and float(d) > 0
        assert ok, f"{name}={v!r}: \"rounds:dt,...\" with rounds a positive integer and dt a positive number, e.g. \"8:0.1,4:2.0\""
        out.append((int(r), float(d)))
    return out


def schedule_option(rows, what):
    """a reset schedule option's value ("rounds:dt,...", parse_schedule's form) for a model's option reset_schedule, [[rounds, dt], ...]
    (rounds a positive integer, dt a positive number of seconds), checked; anything else is refused"""
    ok = isinstance(rows, list) and len(rows) > 0 and all(
        isinstance(x, list) and len(x) == 2 and isinstance(x[0], int) and not isinstance(x[0], bool) and x[0] > 0
        and isinstance(x[1], (int, float)) and not isinstance(x[1], bool) and 0 < x[1] < float("inf") for x in rows)
    assert ok, f"{what} is [[rounds, dt], ...], rounds a positive integer and dt a positive number of seconds, got {rows!r}"
    s = ",".join(f"{r}:{float(d)!r}" for r, d in rows)
    assert parse_schedule(what, s) == [(r, float(d)) for r, d in rows], f"{what}: {rows!r} does not read back as {s!r}"
    return s


def fibre_flags():
    """the compiler flags of X14_FIBRE_TOL and X14_FIBRE_ITERS (the GPU extension and the CPU engine build the same solve); unset: none
    (the fixed count)"""
    tol, it = OPTIONS.get("X14_FIBRE_TOL"), OPTIONS.get("X14_FIBRE_ITERS")
    assert (tol is None) == (it is None), f"X14_FIBRE_TOL={tol!r}, X14_FIBRE_ITERS={it!r}: both or neither"
    if tol is None:
        return []
    t = float(tol)
    assert 0.0 < t < float("inf") and repr(t) == tol, f"X14_FIBRE_TOL={tol!r}: a positive number, written as repr(float) writes it"
    assert str(it).isdigit() and int(it) > 0, f"X14_FIBRE_ITERS={it!r}: a positive integer"
    return [f"-DD16_X14_FIBRE_TOL={tol}", f"-DD16_X14_FIBRE_ITERS={int(it)}"]


def check_fibre(tol, iters, flags, what):
    """refuse a build whose fibre solve (its fibre_tolerance / fibre_iterations readback) is not the one its flags ask for (0 and 0: the
    fixed count)"""
    want_t = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_FIBRE_TOL=")]
    want_i = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_FIBRE_ITERS=")]
    assert len(want_t) <= 1 and len(want_i) == len(want_t), f"{what}: the fibre flags {want_t}, {want_i}"
    want = (want_t[0], want_i[0]) if want_t else (0.0, 0)
    assert (float(tol), int(iters)) == want, (f"{what} runs the fibre solve at tolerance {float(tol)!r} and cap {int(iters)}, but its flags "
                                             f"ask for {want}: a stale or foreign build; rebuild it")
    return want


# the activation option's b: float32's normal range (FLT_MIN, FLT_MAX), as the float kernels narrow it (core/soft/muscle.h checks the same)
ACT_SMOOTHING_RANGE = (1.1754943508222875e-38, 3.4028234663852886e+38)


# the activation integrator option's values: the model option's name -> its build's D16_X14_ACT_INTEGRATOR (None: no flag, Euler)
ACT_INTEGRATORS = {"euler": None, "implicit_exp_midpoint": 1}


def activation_flags():
    """the compiler flags of X14_ACT_SMOOTHING and X14_ACT_INTEGRATOR (the GPU extension and the CPU engine build the same activation
    law and step); unset: none (the default law, explicit Euler)"""
    import re
    i = OPTIONS.get("X14_ACT_INTEGRATOR")
    assert i is None or ACT_INTEGRATORS.get(i) is not None, \
        (f"X14_ACT_INTEGRATOR={i!r}: one of {[k for k, v in ACT_INTEGRATORS.items() if v is not None]} (unset: explicit Euler, "
         f"\"euler\" in a model file)")
    integ = [] if i is None else [f"-DD16_X14_ACT_INTEGRATOR={ACT_INTEGRATORS[i]}"]
    b = OPTIONS.get("X14_ACT_SMOOTHING")
    if b is None:
        return integ
    assert re.fullmatch(r"[0-9]+\.[0-9]*(e[+-][0-9]+)?|[0-9]e[+-][0-9]+", b), \
        f"X14_ACT_SMOOTHING={b!r}: a positive number, written as repr(float) writes it"
    v = float(b)
    assert ACT_SMOOTHING_RANGE[0] <= v <= ACT_SMOOTHING_RANGE[1] and repr(v) == b, \
        f"X14_ACT_SMOOTHING={b!r}: a positive number in float32's normal range {list(ACT_SMOOTHING_RANGE)}, written as repr(float) writes it"
    return [f"-DD16_X14_ACT_SMOOTHING={b}"] + integ


def check_activation(got, flags, what):
    """refuse a build whose activation law (its activation_smoothing readback, None where the build exports none: the default law) is
    not the one its flags ask for"""
    want = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_ACT_SMOOTHING=")]
    assert len(want) <= 1, f"{what}: the activation flags {want}"
    want = want[0] if want else None
    got = None if got is None else float(got)
    assert got == want, (f"{what} runs the activation law {'default' if got is None else 'smooth, b = ' + repr(got)}, but its flags ask "
                         f"for {'the default' if want is None else 'b = ' + repr(want)}: a stale or foreign build; rebuild it")
    return want


def check_integrator(got, flags, what):
    """refuse a build whose activation step (its activation_integrator readback, None where the build exports none: explicit Euler) is
    not the one its flags ask for; returns the model option's name of it"""
    want = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_ACT_INTEGRATOR=")]
    assert len(want) <= 1, f"{what}: the activation integrator flags {want}"
    want = want[0] if want else None
    got = None if got is None else int(got)
    name = {v: k for k, v in ACT_INTEGRATORS.items()}
    assert got == want, (f"{what} runs the activation step {name.get(got, got)!r}, but its flags ask for {name.get(want, want)!r}: a "
                         f"stale or foreign build; rebuild it")
    return name[want]


FLAG_FIBRE_CAP = 1 << 9        # a world's flag-word bit: a step's fibre ended at the cap above its tolerance (k_mus.cuh kFlagFibreCap)
FLAG_IMPACT_CAP = 1 << 10      # a world's flag-word bit: the impact phase's sweeps reached the cap without meeting tolerance (kFlagImpactCap)
IMPACT_ITERS_DEFAULT = 20000   # core/soft/x14/obj14.h kImpactSweeps when D16_X14_IMPACT_ITERS is unset


def impact_flags():
    """the compiler flags of X14_IMPACT_ITERS, X14_IMPACT_TOL and X14_IMPACT_MERGE_TOL (independent, each optional; unset: none,
    keeping 20,000 sweeps, 1e-6 float32 / 1e-13 float64 and every contact of a round)"""
    it, tol, mt = OPTIONS.get("X14_IMPACT_ITERS"), OPTIONS.get("X14_IMPACT_TOL"), OPTIONS.get("X14_IMPACT_MERGE_TOL")
    out = []
    if mt is not None:
        m = float(mt)
        assert 0.0 < m < 1.0 and repr(m) == mt, f"X14_IMPACT_MERGE_TOL={mt!r}: a number in (0, 1), written as repr(float) writes it"
        out.append(f"-DD16_X14_IMPACT_MERGE_TOL={mt}")
    if it is not None:
        assert str(it).isdigit() and int(it) > 0, f"X14_IMPACT_ITERS={it!r}: a positive integer"
        out.append(f"-DD16_X14_IMPACT_ITERS={int(it)}")
    if tol is not None:
        t = float(tol)
        assert 0.0 < t < float("inf") and repr(t) == tol, (
            f"X14_IMPACT_TOL={tol!r}: a positive number, written as repr(float) writes it")
        out.append(f"-DD16_X14_IMPACT_TOL={tol}")
    return out


def impact_cap_built_in():
    """True when the objects build holds the impact sweep cap's flag and latch (X14_IMPACT_ITERS or X14_IMPACT_TOL set); the merge
    fraction alone does not build them"""
    return any(f.startswith(("-DD16_X14_IMPACT_ITERS=", "-DD16_X14_IMPACT_TOL=")) for f in impact_flags())


def check_impact(iters, tol, flags, what, merge=0.0):
    """refuse a build whose impact solve (its impact_iterations / impact_tolerance / impact_merge_tolerance readback) is not the one
    its flags ask for (20,000 sweeps, 0.0 for the precision default, and 0.0 for no dropped contacts when unset); returns the sweep
    cap and tolerance wanted"""
    want_i = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_IMPACT_ITERS=")]
    want_t = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_IMPACT_TOL=")]
    want_m = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_IMPACT_MERGE_TOL=")]
    assert len(want_i) <= 1 and len(want_t) <= 1 and len(want_m) <= 1, f"{what}: the impact flags {want_i}, {want_t}, {want_m}"
    want = (want_i[0] if want_i else IMPACT_ITERS_DEFAULT, want_t[0] if want_t else 0.0, want_m[0] if want_m else 0.0)
    assert (int(iters), float(tol), float(merge)) == want, (
        f"{what} runs the impact solve to {int(iters)} sweeps at tolerance {float(tol)!r} dropping contacts below {float(merge)!r}, "
        f"but its flags ask for {want}: a stale or foreign build; rebuild it")
    return want[:2]


def substeps():
    """(timestep, nsub) of X14_TIMESTEP and X14_NSUB, or None when neither is set (the law's substeps)"""
    h, n = OPTIONS.get("X14_TIMESTEP"), OPTIONS.get("X14_NSUB")
    assert (h is None) == (n is None), f"X14_TIMESTEP={h!r}, X14_NSUB={n!r}: both or neither"
    if h is None:
        return None
    t = float(h)
    assert 0.0 < t < float("inf") and repr(t) == h, f"X14_TIMESTEP={h!r}: a positive number of seconds, written as repr(float) writes it"
    assert str(n).isdigit() and int(n) > 0, f"X14_NSUB={n!r}: a positive integer"
    return t, int(n)


def substep_flags(s=None):
    """the compiler flags of the substeps s, (timestep, nsub); None: X14_TIMESTEP's and X14_NSUB's (the GPU extension and the CPU engine
    build the same step), none when they are unset (the law's substeps)"""
    s = substeps() if s is None else s
    return [] if s is None else [f"-DD16_X14_TIMESTEP={s[0]!r}", f"-DD16_X14_NSUB={s[1]}"]


def control_timestep():
    """X14_CONTROL_TIMESTEP in seconds, or None when unset (the control step is the law's). It needs X14_TIMESTEP and X14_NSUB"""
    t = OPTIONS.get("X14_CONTROL_TIMESTEP")
    if t is None:
        return None
    assert substeps() is not None, f"X14_CONTROL_TIMESTEP={t!r} without X14_TIMESTEP and X14_NSUB: the control step is their product"
    c = float(t)
    assert 0.0 < c < float("inf") and repr(c) == t, (
        f"X14_CONTROL_TIMESTEP={t!r}: a positive number of seconds, written as repr(float) writes it")
    return c


def check_control_timestep(h, n, control, what):
    """refuse n substeps of h seconds that do not make the control step `control` (seconds) exactly. The comparison is of the decimal
    numbers as written (repr(float)), so 3 x 0.0001 is 0.0003 although the binary product is 0.00030000000000000003; nothing is
    rounded to fit"""
    import decimal
    got = decimal.Context(prec=100, traps=[decimal.Inexact]).multiply(decimal.Decimal(repr(float(h))), decimal.Decimal(int(n)))
    assert got == decimal.Decimal(repr(float(control))), (
        f"{what}: nsub {n} x timestep {float(h)!r} = {got} s is not the control_timestep {float(control)!r} s")


def check_substep_law(h, n, control, law, what, law_substep=(0.002, 5)):
    """refuse n substeps of h seconds that the law (its file's dict) does not admit: a law recorded at another substep than law_substep
    (timestep, nsub); a control step other than `control` seconds, or, with control None, other than the law's; a contact or limit solref
    time constant under 2 h, which refsafe would raise"""
    lh, ln = law_substep
    assert (law["opt"]["timestep"], law["opt"]["nsub"]) == (lh, ln), (what, law["opt"])
    if control is None:
        assert abs(n * h - ln * lh) <= 1e-12 * ln * lh, (
            f"{what}: nsub {n} x timestep {h!r} = {n * h!r} s: without control_timestep the control step's duration is the law's, {ln} x "
            f"{lh} s; a model states another one in its option block's control_timestep")
    else:
        check_control_timestep(h, n, control, what)
    tc = min(x["solref"][0] for x in law["pairs"] + law["limits"] if x["solref"][0] > 0)
    assert tc >= 2 * h, (f"{what}: timestep {h!r}: the law has a solref time constant {tc!r} under 2 x {h!r} (refsafe would raise it): a "
                         f"timestep of at most {tc / 2!r}")


def check_substeps(h, n, law, flags, what):
    """refuse a build whose substep (its timestep / nsub readback) is not the one its flags ask for, else the law's (law: (timestep,
    nsub))"""
    want_h = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_TIMESTEP=")]
    want_n = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_NSUB=")]
    assert len(want_h) <= 1 and len(want_n) == len(want_h), f"{what}: the substep flags {want_h}, {want_n}"
    assert not want_h or (want_h[0] > 0 and want_n[0] >= 1), f"{what}: the substep flags ask for {want_n} substeps of {want_h} s"
    want = (want_h[0], want_n[0]) if want_h else (float(law[0]), int(law[1]))
    assert (float(h), int(n)) == want, (f"{what} runs {int(n)} substeps of {float(h)!r} s, but its flags ask for {want[1]} of "
                                        f"{want[0]!r} s: a stale or foreign build; rebuild it")
    return want


def check_capacity(got, flags, what):
    """refuse a build whose contact and row capacity (its capacity readback) is not the one its flags ask for: -DD16_X14_NC / -DD16_X14_NR,
    else the default 64 / 255"""
    nc = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_NC=")]
    nr = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_NR=")]
    assert len(nc) <= 1 and len(nr) == len(nc), f"{what}: the capacity flags {nc}, {nr}"
    want = (nc[0], nr[0]) if nc else (64, 255)
    assert tuple(int(x) for x in got) == want, (f"{what} holds {int(got[0])} contacts and {int(got[1])} rows per substep, but its flags ask "
                                                f"for {want[0]} / {want[1]}: a stale or foreign build; rebuild it")
    return want


def capacity_option(nconmax, njmax):
    """X14_CAPACITY's value for a model's option nconmax / njmax (the substep's contacts and constraint rows), checked as engine14 checks
    the option: "64/255" (the default), or 96, 128, 160 or 192 contacts with 287..1023 rows, one short of a 32-row word"""
    ok = (nconmax, njmax) == (64, 255) or (nconmax in (96, 128, 160, 192) and 255 < njmax <= 1023 and (njmax + 1) % 32 == 0)
    assert ok, (f"option nconmax {nconmax}, njmax {njmax}: 64 and 255 (the default), or nconmax 96, 128, 160 or 192 with njmax in 287..1023, one "
                f"short of a 32-row word (as 255)")
    return f"{nconmax}/{njmax}"


def check_iterations(got, law, flags, what):
    """refuse a build whose Newton cap (its newton_iterations readback) is not the one its flags ask for: -DD16_X14_ITERATIONS=N's N,
    else the law's own (law_iterations)"""
    asked = [f for f in flags if str(f).startswith("-DD16_X14_ITERATIONS=")]
    assert len(asked) <= 1, f"{what}: more than one iteration cap in its flags: {asked}"
    want = int(asked[0].split("=", 1)[1]) if asked else int(law)
    src = asked[0] if asked else "the law's own cap"
    assert int(got) == want, (f"{what} runs the Newton solve to {int(got)} iterations, but {want} was asked for ({src}): a stale or "
                              f"foreign build; rebuild it")
    return want


def current():
    """{name: value} of every option set"""
    return dict(OPTIONS._d)


def check_environment(environ=None):
    """refuse an engine option set as a process environment variable: the engine reads its options only through set() (and
    Model.load), so `ENGINE14_KFIB=8 python train.py`, or os.environ["ENGINE14_KFIB"] = "8" in a script, would change nothing while
    looking as if it did; a former option (MOVED) is refused with where its setting is now. Called by Model.load and kinematics(). The variables the engine does read from the environment (the build
    flags D16_ENGINE_EXTRA, SOFT14_EXTRA, SOFT_CAPI_EXTRA and the process variables CXX, CUDA_HOME, XDG_CACHE_HOME, OMP_NUM_THREADS,
    CUDA_VISIBLE_DEVICES) are not options and are not refused; neither is any other name, which the engine cannot know is unread."""
    import os
    environ = os.environ if environ is None else environ
    moved = sorted(k for k in MOVED if k in environ)
    assert not moved, "; ".join(f"{k}={environ[k]!r} is set in the process environment, which the engine never reads: the setting is "
                                f"{MOVED[k]}" for k in moved)
    model = sorted(k for k in MODEL_SET if k in environ)
    assert not model, "; ".join(f"{k}={environ[k]!r} is set in the process environment, which the engine never reads: the setting is the "
                                f"model option {MODEL_SET[k]} (the \"option\" block of a copy of the .dnmodel; diffneusim.model.write_model)"
                                for k in model)
    bad = sorted(k for k in ENGINE_OPTIONS if k in environ)
    assert not bad, (f"engine option{'s' if len(bad) > 1 else ''} {', '.join(f'{k}={environ[k]!r}' for k in bad)} set in the process "
                     f"environment, which the engine never reads (it would change nothing): set "
                     f"{'them' if len(bad) > 1 else 'it'} with diffneusim.options.set({', '.join(f'{k}={environ[k]!r}' for k in bad)}) "
                     f"before the engine's first import, and unset the variable")
