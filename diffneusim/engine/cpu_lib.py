"""The CPU engine library for a body build (core/cpu_engine/build.sh), built once per source, flag or compiler change into the user's
build cache ($XDG_CACHE_HOME/diffneusim/cpu_engine, never the package), as the CUDA extensions are.

build.sh compiles with -ftrivial-auto-var-init=pattern, so a read of an uninitialized local shows as a pattern instead of a lucky zero; a
compiler without it (GCC < 12) is refused unless the caller asks for the build without it (no_varinit=True: the option
DN_CPU_NO_VARINIT=1 for the viewer's live simulation; the walking reads in diffneusim-experiments's eval/walk use it, as the paper's reads
did). The choice is part of the library's cache key. A failed build stops with the script's own explanation.
"""
import ctypes
import os
import subprocess

from diffneusim import _cache, options
from diffneusim._paths import ROOT
from diffneusim.engine import build_tag as BT


def build(tag, flags=(), no_varinit=False):
    """the path of libx14cpu_<tag>.so for body build `tag` with compiler flags `flags` (e.g. ["-DD16_X14_MILLARD"])"""
    flags = list(flags) + [f for f in options.rom_knee_flags() if f not in flags]   # X14_ROM_KNEE: the same law as the GPU's
    flags = flags + [f for f in options.iterations_flags() if f not in flags]        # X14_ITERATIONS: the same cap as the GPU's
    flags = flags + [f for f in options.substep_flags() if f not in flags]           # X14_TIMESTEP / X14_NSUB: the same substeps
    CE = ROOT / "core" / "cpu_engine"
    header = ROOT / "core" / "soft" / "gpu" / "generated" / f"body_{tag}.cuh"
    assert header.exists(), f"no body header for build {tag}: {header}"
    opts = ["--no-varinit"] if no_varinit else []
    src = [CE / "x14_cpu.cpp", CE / "fiber" / "cuda_runtime.h", CE / "build.sh", header]
    out = _cache.root() / "cpu_engine" / BT.tag(ROOT, src, [tag] + opts + list(flags) + _cache.compiler(os.environ.get("CXX", "c++")))
    lib = out / f"libx14cpu_{tag}.so"
    if not lib.exists():
        print(f"cpu_lib: building the CPU engine for {tag} into {out} (once per source change)", flush=True)
        r = subprocess.run(["bash", str(CE / "build.sh"), tag, str(out)] + opts + list(flags), capture_output=True, text=True)
        assert r.returncode == 0, f"the CPU engine build failed (rc {r.returncode}):\n{r.stdout}{r.stderr}"
    assert lib.exists(), lib
    options.record_build(lib.name, opts + list(flags))   # diffneusim.compiled_options()
    L = ctypes.CDLL(str(lib))   # the cap the library runs, against the one its flags ask for
    options.check_iterations(L.x14cpu_newton_iterations(), L.x14cpu_law_iterations(), flags, lib.name)
    L.x14cpu_timestep.restype = L.x14cpu_law_timestep.restype = ctypes.c_double
    options.check_substeps(L.x14cpu_timestep(), L.x14cpu_nsub(), (L.x14cpu_law_timestep(), L.x14cpu_law_nsub()), flags, lib.name)
    return lib
