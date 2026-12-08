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
  ENGINE14_KFIB               the fibre solve's Newton count (engine/engine14.py, at import); default 6
  X14_VARIANT                 the contact floor variant of the default law (engine/engine14.py, engine/soft14.py); default "mm"
  X14_MILLARD_EQUIL_SCHEDULE  a Millard case's reset schedule "rounds:dt,..." (engine/engine14.py, engine/cpu14.py); default none
  X14_MILLARD_RESET_F32       that schedule's rounds at the engine's precision ("1") or on float64 copies ("0"); default "0"
  D16_G1_LAW                  another G1 law file with the production law's model (engine/soft_capi.py, at import)
  D16_ENGINE_SRC_ROOT         another source tree for the G1 extension (engine/soft_engine.py; a test option)
  DN_VIEW_CPU_F64, DN_VIEW_FIBER_INIT_ITERS   the viewer's live simulation (engine/live14.py)
  DN_CPU_NO_VARINIT           "1": the viewer's CPU engine built without -ftrivial-auto-var-init (a GCC < 12 compiler; engine/cpu_lib.py)
  DN_RENDER_LOOK, DN_RENDER_SELFCOL, DN_GEOM_DEBUG, DN_DNREC_MTU, DN_DNREC_VEC   the renderer and records (viz/)
  FULLBODY_DNMODEL            the body file of the renderer's fullbody records (viz/rl_env_render.py, at import); no default

"""

ENGINE_OPTIONS = ("D16_BODY", "ENGINE14_KFIB", "X14_VARIANT", "X14_MILLARD_EQUIL_SCHEDULE", "X14_MILLARD_RESET_F32", "D16_G1_LAW",
                  "D16_ENGINE_SRC_ROOT", "DN_FK_COMPILE", "DN_FK_POINTWISE", "DN_TWIST_COMPILE", "DN_VIEW_CPU_F64",
                  "DN_VIEW_FIBER_INIT_ITERS", "DN_CPU_NO_VARINIT", "DN_RENDER_LOOK", "DN_RENDER_SELFCOL", "DN_GEOM_DEBUG", "DN_DNREC_MTU", "DN_DNREC_VEC",
                  "FULLBODY_DNMODEL")
# the options whose faster implementation is the default; a paper-exact run sets each of them explicitly to the paper's value
FAST_DEFAULTS = {"DN_FK_COMPILE": ("1", "0"), "DN_FK_POINTWISE": ("1", "0"), "DN_TWIST_COMPILE": ("1", "0")}   # name: (default, paper)
# options read once, at the import of the module that reads them
_AT_IMPORT = {"D16_BODY": "diffneusim.engine.d16_body", "ENGINE14_KFIB": "diffneusim.engine.engine14",
              "DN_FK_POINTWISE": "diffneusim.model.monitor", "D16_G1_LAW": "diffneusim.engine.soft_capi",
              "FULLBODY_DNMODEL": "diffneusim.viz.rl_env_render", "DN_RENDER_LOOK": "diffneusim.viz.render"}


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
        assert k in ENGINE_OPTIONS, f"{k} is not an engine option ({ENGINE_OPTIONS})"
        assert isinstance(v, str), f"engine option {k}: values are strings, got {v!r}"
        assert k not in OPTIONS or OPTIONS[k] == v, \
            f"engine option {k} was set to {OPTIONS[k]!r} and is now given {v!r}: an option set explicitly is never replaced; set it once"
        readers = [m for m in COMPILE_TIME.get(k, ()) + ((_AT_IMPORT[k],) if k in _AT_IMPORT else ()) if m in sys.modules]
        assert not readers or value(k) == v, \
            (f"engine option {k} is read when {readers[0]} is imported, which has happened (with {value(k)!r}): {v!r} could not take "
             f"effect; set it before the engine's first import")
        OPTIONS._d[k] = v


def record_build(name, flags):
    """called by the engine's builders when a build is loaded: its name and the compiler flags it was built with"""
    _BUILT[name] = tuple(flags)




def current():
    """{name: value} of every option set"""
    return dict(OPTIONS._d)

