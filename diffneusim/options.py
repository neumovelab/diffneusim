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
  ENGINE14_KFIB               the fibre solve's fixed Newton count, in the step and the reset (engine/engine14.py at import,
                              engine/x14cpu.py); default 6. A run sets it in its model file, "option": {"fibre_newton_iters": N},
                              which Model.load turns into this option; set directly, Model.load refuses it unless the model's option
                              block carries the same value (6 without one); the engine's count is read back and a mismatch refused
  X14_VARIANT                 the contact set of the bodiless 14x law the engine's own tests build (engine/engine14.py,
                              engine/soft14.py); default "mm". A body never reads it (its build and law are its own), so Model.load
                              refuses another value: a body's contact floor is the model option floor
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
  X14_TIMESTEP, X14_NSUB      the control step's substeps: X14_NSUB substeps of X14_TIMESTEP seconds (a positive number, written as
                              repr(float) writes it) in place of the law's (5 of 0.002 s), the control step's duration unchanged
                              (X14_NSUB x X14_TIMESTEP equals the law's, to 1e-12), every contact and limit solref time constant at
                              least 2 x X14_TIMESTEP (the build's precomputed solref terms assume it). The rigid step,
                              the muscle stage, the adjoint and the divergence bound (pi / X14_TIMESTEP) run the option's substep;
                              the reset keeps the law's. Both or neither; unset: the law's. A separate build (-DD16_X14_TIMESTEP,
                              -DD16_X14_NSUB; engine/engine14.py, engine/cpu_lib.py, engine/divergence.py; at import). A run sets them
                              in its model file, "option": {"timestep": h, "nsub": N}, which Model.load turns into these options; set
                              directly, Model.load refuses them unless the model's option block carries the same values; the loaded
                              build's values are read back and a mismatch refused
  X14_TAPE_BUDGET_GB         the 14x tape's budget in decimal GB, a positive number (engine/engine14.py tape_budget_bytes, read when a
                              tape is planned); unset: 16, a 24 GB card's. Not checked against the device: a budget the card cannot
                              hold fails at the tape's allocation
  X14_MILLARD_EQUIL_SCHEDULE  a Millard case's reset schedule "rounds:dt,..." (engine/engine14.py, engine/cpu14.py); default none
  X14_MILLARD_RESET_F32       that schedule's rounds at the engine's precision ("1") or on float64 copies ("0"); default "0".
                              A run sets these two in its model file, "option": {"reset_schedule": [[rounds, dt], ...],
                              "reset_f32": true}, which Model.load turns into X14_MILLARD_EQUIL_SCHEDULE and
                              X14_MILLARD_RESET_F32; set directly, Model.load refuses them unless the model's option block carries
                              the same values; the engine's schedule and precision are read back and a mismatch refused
  D16_ENGINE_SRC_ROOT         another source tree for the G1 extension (engine/soft_engine.py; a test option)
  DN_VIEW_CPU_F64             "1": the viewer's live simulation in float64 (engine/live14.py; the viewer's label shows its precision),
                              as Data's dtype chooses the training state's
  DN_CPU_NO_VARINIT           "1": the viewer's CPU engine built without -ftrivial-auto-var-init (a GCC < 12 compiler; engine/cpu_lib.py)
  DN_RENDER_SELFCOL, DN_GEOM_DEBUG, DN_DNREC_MTU, DN_DNREC_VEC   the renderer and records (viz/)
  FULLBODY_DNMODEL            the body file of the renderer's fullbody records (viz/rl_env_render.py, at import); no default

Settings that change results are not options here: they stay with the model, in its file's "option" block (diffneusim.model.
model_option, as MuJoCo reads <option>), or with the render, in diffneusim.viz.renderer.RenderOptions. MOVED names the options that
became such settings; set() and check_environment() refuse them with where each went.
"""

ENGINE_OPTIONS = ("D16_BODY", "ENGINE14_KFIB", "X14_VARIANT", "X14_ROM_KNEE", "X14_ITERATIONS", "X14_TIMESTEP", "X14_NSUB",
                  "X14_TAPE_BUDGET_GB", "X14_MILLARD_EQUIL_SCHEDULE", "X14_MILLARD_RESET_F32",
                  "D16_ENGINE_SRC_ROOT", "DN_VIEW_CPU_F64", "DN_CPU_NO_VARINIT", "DN_RENDER_SELFCOL", "DN_GEOM_DEBUG", "DN_DNREC_MTU", "DN_DNREC_VEC",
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
MODEL_SET = {"X14_ITERATIONS": "iterations", "ENGINE14_KFIB": "fibre_newton_iters", "X14_TIMESTEP": "timestep", "X14_NSUB": "nsub",
             "X14_ROM_KNEE": "rom_knee", "X14_MILLARD_EQUIL_SCHEDULE": "reset_schedule", "X14_MILLARD_RESET_F32": "reset_f32",
             "D16_BODY": "floor (and the body loaded)"}
# options read once, at the import of the module (or modules) that read them
_AT_IMPORT = {"D16_BODY": "diffneusim.engine.d16_body", "ENGINE14_KFIB": ("diffneusim.engine.engine14", "diffneusim.engine.x14cpu"),
              "X14_ROM_KNEE": "diffneusim.engine.engine14", "X14_ITERATIONS": "diffneusim.engine.engine14",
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
                "X14_VARIANT": ("diffneusim.engine.engine14", "diffneusim.engine.soft14"),
                "X14_TIMESTEP": ("diffneusim.engine.engine14", "diffneusim.engine.divergence", "diffneusim.engine.x14cpu"),
                "X14_NSUB": ("diffneusim.engine.engine14", "diffneusim.engine.divergence", "diffneusim.engine.x14cpu"),
                "X14_ROM_KNEE": ("diffneusim.engine.engine14", "diffneusim.engine.soft14"),
                "D16_ENGINE_SRC_ROOT": ("diffneusim.engine.soft_engine",),
                "DN_CPU_NO_VARINIT": ("diffneusim.engine.live14",)}
# the value an unset option takes where it is read (setting that value is no change)
DEFAULTS = {"X14_VARIANT": "mm", "X14_ROM_KNEE": "legacy", "ENGINE14_KFIB": "6", "X14_MILLARD_RESET_F32": "0",
            "DN_CPU_NO_VARINIT": "0"}


OPTIONS = _Store()
_BUILT = {}   # name: compiler flags of every engine build loaded in this process (record_build)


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


def schedule_option(rows, what):
    """a reset schedule option's value ("rounds:dt,...", X14_MILLARD_EQUIL_SCHEDULE's form) for a model's option reset_schedule,
    [[rounds, dt], ...] (rounds a positive integer, dt a positive number of seconds), checked; anything else is refused"""
    ok = isinstance(rows, list) and len(rows) > 0 and all(
        isinstance(x, list) and len(x) == 2 and isinstance(x[0], int) and not isinstance(x[0], bool) and x[0] > 0
        and isinstance(x[1], (int, float)) and not isinstance(x[1], bool) and 0 < x[1] < float("inf") for x in rows)
    assert ok, f"{what} is [[rounds, dt], ...], rounds a positive integer and dt a positive number of seconds, got {rows!r}"
    s = ",".join(f"{r}:{float(d)!r}" for r, d in rows)
    back = [(int(r), float(d)) for r, d in (x.split(":") for x in s.split(","))]   # as engine14 and cpu14 read it
    assert back == [(r, float(d)) for r, d in rows], f"{what}: {rows!r} does not read back as {s!r}"
    return s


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


def substep_flags():
    """the compiler flags of X14_TIMESTEP and X14_NSUB (the GPU extension and the CPU engine build the same step); unset: none (the
    law's substeps)"""
    s = substeps()
    return [] if s is None else [f"-DD16_X14_TIMESTEP={s[0]!r}", f"-DD16_X14_NSUB={s[1]}"]


def check_substeps(h, n, law, flags, what):
    """refuse a build whose substep (its timestep / nsub readback) is not the one its flags ask for, else the law's (law: (timestep,
    nsub))"""
    want_h = [float(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_TIMESTEP=")]
    want_n = [int(f.split("=", 1)[1]) for f in flags if str(f).startswith("-DD16_X14_NSUB=")]
    assert len(want_h) <= 1 and len(want_n) == len(want_h), f"{what}: the substep flags {want_h}, {want_n}"
    want = (want_h[0], want_n[0]) if want_h else (float(law[0]), int(law[1]))
    assert (float(h), int(n)) == want, (f"{what} runs {int(n)} substeps of {float(h)!r} s, but its flags ask for {want[1]} of "
                                        f"{want[0]!r} s: a stale or foreign build; rebuild it")
    return want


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
