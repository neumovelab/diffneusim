"""The CPU engine library for a body build (core/cpu_engine/build.sh), built once per source, flag or compiler change into the user's
build cache ($XDG_CACHE_HOME/diffneusim/cpu_engine, never the package), as the CUDA extensions are.

build.sh compiles with -ftrivial-auto-var-init=pattern, so a read of an uninitialized local shows as a pattern instead of a lucky zero; a
compiler without it (GCC < 12) is refused unless the caller asks for the build without it (no_varinit=True: the option
DN_CPU_NO_VARINIT=1 for the viewer's live simulation; the walking reads in diffneusim-experiments's eval/walk use it, as the paper's reads
did). The choice is part of the library's cache key. A failed build stops with the script's own explanation.
"""
import ctypes
import os
import pathlib
import subprocess
import tempfile

from diffneusim import _cache, options
from diffneusim._paths import ROOT
from diffneusim.engine import build_tag as BT


def build(tag, flags=(), no_varinit=False, header_root=None, headers=()):
    """the path of libx14cpu_<tag>.so for body build `tag` with compiler flags `flags` (e.g. ["-DD16_X14_MILLARD"]); for an outside body,
    header_root is the build-cache root holding soft/gpu/generated/{body,x14_soft,split}_<tag>.cuh and headers lists those files"""
    flags = list(flags) + [f for f in options.rom_knee_flags() if f not in flags]   # X14_ROM_KNEE: the same law as the GPU's
    flags = flags + [f for f in options.iterations_flags() if f not in flags]        # X14_ITERATIONS: the same cap as the GPU's
    flags = flags + [f for f in options.fibre_flags() if f not in flags]             # X14_FIBRE_TOL / _ITERS: the same fibre solve
    flags = flags + [f for f in options.substep_flags() if f not in flags]           # X14_TIMESTEP / X14_NSUB: the same substeps
    flags = flags + [f for f in options.activation_flags() if f not in flags]        # X14_ACT_SMOOTHING, X14_ACT_INTEGRATOR: the same activation law and step
    has_obj = any(str(f).startswith("-DD16_X14_OBJ") for f in flags)
    if has_obj:
        flags = flags + [f for f in options.impact_flags() if f not in flags]        # X14_IMPACT_ITERS / _TOL: the same impact solve
    CE = ROOT / "core" / "cpu_engine"
    opts = ["--no-varinit"] if no_varinit else []
    tag_flags = [tag] + opts + list(flags) + _cache.compiler(os.environ.get("CXX", "c++"))
    if header_root is not None:
        hroot = pathlib.Path(header_root).resolve()
        header = hroot / "soft" / "gpu" / "generated" / f"body_{tag}.cuh"
        assert header.exists(), f"no body header for build {tag}: {header}"
        extra_hdrs = tuple(pathlib.Path(p).resolve() for p in headers) if headers else (header,)
        assert header in extra_hdrs, f"body header {header} must be in headers {extra_hdrs}"
        src = [CE / "x14_cpu.cpp", CE / "fiber" / "cuda_runtime.h", CE / "build.sh"]
        out = _cache.root() / "cpu_engine" / BT.tag(ROOT, src, tag_flags, extra_headers=extra_hdrs, include_dirs=(hroot,))
        bopts = opts + ["--header-root", str(hroot)]
    else:
        assert not headers, "headers require header_root"
        header = ROOT / "core" / "soft" / "gpu" / "generated" / f"body_{tag}.cuh"
        assert header.exists(), f"no body header for build {tag}: {header}"
        src = [CE / "x14_cpu.cpp", CE / "fiber" / "cuda_runtime.h", CE / "build.sh", header]
        out = _cache.root() / "cpu_engine" / BT.tag(ROOT, src, tag_flags)
        bopts = opts
    lib = out / f"libx14cpu_{tag}.so"
    if not lib.exists():
        print(f"cpu_lib: building the CPU engine for {tag} into {out} (once per source change)", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="build.", dir=out) as tmp:   # its own folder: another process may build the same library now
            r = subprocess.run(["bash", str(CE / "build.sh"), tag, tmp] + bopts + list(flags), capture_output=True, text=True)
            assert r.returncode == 0, f"the CPU engine build failed (rc {r.returncode}):\n{r.stdout}{r.stderr}"
            _cache.publish(os.path.join(tmp, lib.name), lib)
    assert lib.exists(), lib
    options.record_build(lib.name, opts + list(flags))   # diffneusim.compiled_options()
    L = ctypes.CDLL(str(lib))   # the cap the library runs, against the one its flags ask for
    options.check_iterations(L.x14cpu_newton_iterations(), L.x14cpu_law_iterations(), flags, lib.name)
    L.x14cpu_fibre_tolerance.restype = ctypes.c_double
    options.check_fibre(L.x14cpu_fibre_tolerance(), L.x14cpu_fibre_iterations(), flags, lib.name)
    if hasattr(L, "x14cpu_activation_smoothing"):
        L.x14cpu_activation_smoothing.restype = ctypes.c_double
    options.check_activation(L.x14cpu_activation_smoothing() if hasattr(L, "x14cpu_activation_smoothing") else None, flags, lib.name)
    options.check_integrator(L.x14cpu_activation_integrator() if hasattr(L, "x14cpu_activation_integrator") else None, flags, lib.name)
    L.x14cpu_timestep.restype = L.x14cpu_law_timestep.restype = ctypes.c_double
    options.check_substeps(L.x14cpu_timestep(), L.x14cpu_nsub(), (L.x14cpu_law_timestep(), L.x14cpu_law_nsub()), flags, lib.name)
    assert hasattr(L, "x14cpu_muscle_read") == ("-DD16_X14_MUSCLE_READ" in flags), (
        f"{lib.name}: the muscle read's export {'present' if hasattr(L, 'x14cpu_muscle_read') else 'absent'}, the flags "
        f"{'ask for' if '-DD16_X14_MUSCLE_READ' in flags else 'omit'} it")
    if has_obj:
        L.x14cpu_impact_tolerance.restype = ctypes.c_double
        L.x14cpu_impact_merge_tolerance.restype = ctypes.c_double
        options.check_impact(L.x14cpu_impact_iterations(), L.x14cpu_impact_tolerance(), flags, lib.name,
                             merge=L.x14cpu_impact_merge_tolerance())
    return lib
