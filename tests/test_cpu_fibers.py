"""The CPU engine's fiber shim (core/cpu_engine/fiber/cuda_runtime.h) and its threads, CPU only:

  1. tests/data/fiber_check.cpp, compiled with the engine: every collective against its definition on the device, bit for bit, with more
     values held across it than a processor has registers; blocks of 1 to 32 warps; several OS threads at once; the order of the worlds
     against the kernel's; the fibre's Newton, which stops here once an iterate comes back, against all its rounds.
  2. Lanes that disagree at a collective, or warps at a block's barrier, stop the process with a message instead of a wrong number.
  3. A world's result does not depend on the worlds beside it or on the number of threads: a batch on one thread, on fewer threads than
     worlds and on more, and every world alone, bit for bit, in float32 and float64.

    python -m pytest tests/test_cpu_fibers.py -s
"""
import os
import pathlib
import subprocess

import numpy as np
import pytest

import diffneusim as dn
from diffneusim import _cache
from diffneusim._paths import ROOT as PKG
from diffneusim.engine import cpu_lib, x14cpu

BODY = "M356C-SRC"                # the body the other files of a whole run set: one body per process
CXX = os.environ.get("CXX", "c++")
VARINIT = "-ftrivial-auto-var-init=pattern"
NO_VARINIT = subprocess.run([CXX, "-x", "c++", VARINIT, "-fsyntax-only", "-"], input="int main() { return 0; }\n", text=True,
                            capture_output=True).returncode != 0


@pytest.fixture(scope="module")
def check(tmp_path_factory):
    out = tmp_path_factory.mktemp("fiber_check")
    tag, core = dn.Model.load(BODY).build, PKG / "core"
    # build.sh writes the two parts of the engine it generates into its folder; the library itself is not needed here
    r = subprocess.run(["bash", str(core / "cpu_engine" / "build.sh"), tag, str(out), *(["--no-varinit"] if NO_VARINIT else []),
                        "-DD16_X14_MILLARD", "-fsyntax-only"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    exe = out / "fiber_check"
    cmd = [CXX, *_cache.HOST_FLAGS, "-std=c++17", "-O3", "-pthread", *([] if NO_VARINIT else [VARINIT]), "-DD16_X14_MILLARD",
           f'-DD16_BODY_HEADER="soft/gpu/generated/body_{tag}.cuh"']
    for d in (core / "cpu_engine" / "fiber", core / "cpu_engine", out, core, core / "include", core / "soft" / "gpu"):
        cmd += ["-I", str(d)]
    r = subprocess.run(cmd + [str(pathlib.Path(__file__).with_name("data") / "fiber_check.cpp"), "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return exe


def test_shim_against_the_device(check):
    r = subprocess.run([str(check)], capture_output=True, text=True)
    print("\n" + r.stdout.strip())
    assert r.returncode == 0 and "0 failed" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("what, message", [("lane", "a lane returned while others wait"), ("collective", "a lane returned while others wait"),
                                           ("block", "a warp returned while others wait")])
def test_divergence_stops(check, what, message):
    r = subprocess.run([str(check), what], capture_output=True, text=True)
    assert r.returncode != 0 and message in r.stderr, (r.returncode, r.stderr)


def states(E, n):
    """n worlds at the standing keyframe, each joint and speed a little off, their muscles in equilibrium"""
    r = np.random.default_rng(5)
    m = dn.Model.load(BODY)
    q = np.tile(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), (n, 1))
    q[:, 7:] += r.normal(0.0, 0.03, q[:, 7:].shape)
    a = r.uniform(0.01, 0.3, (n, E.nm))
    lce = E.equil(q, np.tile(np.asarray(E.keep[1], np.float64), (n, 1)), a, dt=0.1)
    return q, r.normal(0.0, 0.2, (n, E.nv)), np.zeros((n, E.nv)), lce, a, r.uniform(0.0, 0.5, (n, E.nm))


@pytest.mark.parametrize("prec", [0, 1], ids=["float32", "float64"])
def test_worlds_and_threads_change_nothing(prec):
    m = dn.Model.load(BODY)
    lib = cpu_lib.build(m.build, flags=["-DD16_X14_MILLARD"], no_varinit=NO_VARINIT)
    n, steps = 5, 6

    def engine(threads):
        return x14cpu.X14Cpu(lib, str(m.case_dir), prec, threads=threads)

    def bits(x):
        return np.ascontiguousarray(x).tobytes()
    E = engine(1)
    s = states(E, n)
    outs, st, _, fl = E.run_flags(*s, steps=steps)
    one, rec = E.step_rec(*s)
    assert st[..., 1].max() > 0 and not np.array_equal(outs[0][0], outs[0][1]), "the worlds touch the floor and differ"
    for threads in (3, 8):
        T = engine(threads)
        o, s1, _, f1 = T.run_flags(*s, steps=steps)
        assert [bits(x) for x in (*o, s1, f1)] == [bits(x) for x in (*outs, st, fl)], f"{threads} threads"
        o, r1 = T.step_rec(*s)
        assert [bits(x) for x in (*o, r1)] == [bits(x) for x in (*one, rec)], f"{threads} threads, the recorded step"
    for w in range(n):
        alone = [x[w:w + 1] for x in s]
        o, s1, _, f1 = E.run_flags(*alone, steps=steps)
        assert [bits(x) for x in (*o, s1, f1)] == [bits(x[w:w + 1]) for x in (*outs, st, fl)], f"world {w} alone"
        o, r1 = E.step_rec(*alone)
        assert [bits(x) for x in (*o, r1)] == [*[bits(x[w:w + 1]) for x in one], bits(rec[:, w:w + 1])], f"world {w} alone, the recorded step"


def test_threads_option():
    m = dn.Model.load(BODY)
    lib = cpu_lib.build(m.build, flags=["-DD16_X14_MILLARD"], no_varinit=NO_VARINIT)
    assert x14cpu.X14Cpu(lib, str(m.case_dir), 0).threads == int(dn.options.value("DN_CPU_THREADS"))
    with pytest.raises(AssertionError, match="at least 1"):
        x14cpu.X14Cpu(lib, str(m.case_dir), 0, threads=0)
