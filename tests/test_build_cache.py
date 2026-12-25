"""The build cache of the CPU libraries (diffneusim/_cache.py) when several processes build the same library for the first time: the first finished
build keeps its name, because the others may have it loaded already (on a network file system a replaced library ends them with a bus error).

    python -m pytest tests/test_build_cache.py -q
"""
import ctypes
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from diffneusim import _cache

ROOT = pathlib.Path(__file__).resolve().parents[1]
CXX = os.environ.get("CXX", "c++")

RUN = """
import ctypes, os, pathlib, sys, time
from diffneusim import _cache
src, cxx, me, n = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
here = src.parent
link = _cache.publish
def publish(tmp, lib):   # every process has built before the first one names its library
    (here / f"built.{me}").touch()
    while len(list(here.glob("built.*"))) < n:
        time.sleep(0.01)
    link(tmp, lib)
_cache.publish = publish
lib = _cache.build_lib("test", "libone.so", [src], [cxx, "-shared", "-fPIC", str(src)])
i = os.stat(lib).st_ino
assert ctypes.CDLL(str(lib)).one() == 1
print(i)
"""


def test_publish_keeps_the_first(tmp_path):
    lib, a, b = tmp_path / "lib.so", tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"first")
    _cache.publish(a, lib)
    first = os.stat(lib).st_ino
    b.write_bytes(b"second")
    _cache.publish(b, lib)
    assert lib.read_bytes() == b"first" and os.stat(lib).st_ino == first
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lib.so"]


@pytest.mark.skipif(shutil.which(CXX) is None or sys.platform == "win32", reason="a C++ compiler that builds shared libraries")
def test_parallel_first_builds_load_one_file(tmp_path):
    src = tmp_path / "one.cpp"
    src.write_text('extern "C" int one() { return 1; }\n')
    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path / "cache"), PYTHONPATH=str(ROOT))
    ps = [subprocess.Popen([sys.executable, "-c", RUN, str(src), CXX, str(k), "4"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True) for k in range(4)]
    out = [p.communicate(timeout=120) for p in ps]
    assert [p.returncode for p in ps] == [0] * 4, out
    lib, = (tmp_path / "cache").rglob("libone.so")
    assert {int(o) for o, _ in out} == {os.stat(lib).st_ino}   # what each process loaded is the file that is there now
    assert [p.name for p in lib.parent.iterdir()] == ["libone.so"]


CPUINFO = pathlib.Path("/proc/cpuinfo")


@pytest.mark.skipif(shutil.which(CXX) is None or not CPUINFO.exists() or " fma " not in CPUINFO.read_text(), reason="a C++ compiler and an x86 processor with FMA")
def test_host_libraries_do_not_fuse(tmp_path, monkeypatch):
    """for a target with fused multiply-add (some compilers' default) a library still rounds the product and the sum one by one, so the CPU's
    numbers do not depend on the compiler's default target; a flag of the call's own overrides it"""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    src = tmp_path / "mad.cpp"
    src.write_text('extern "C" double mad(double a, double b, double c) { return a * b + c; }\n')
    a, c = 1.0 + 2.0**-30, -(1.0 + 2.0**-29)   # a * a = 1 + 2^-29 + 2^-60: the last term is lost when the product is rounded
    got = {}
    for name, extra in (("default", []), ("fused", ["-ffp-contract=fast"])):
        lib = ctypes.CDLL(str(_cache.build_lib("test", f"lib{name}.so", [src], [CXX, "-O2", "-mfma", *extra, "-shared", "-fPIC", str(src)])))
        lib.mad.argtypes, lib.mad.restype = [ctypes.c_double] * 3, ctypes.c_double
        got[name] = lib.mad(a, a, c)
    assert got == {"default": 0.0, "fused": 2.0**-60}
