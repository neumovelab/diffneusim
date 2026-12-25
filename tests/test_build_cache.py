"""The build cache of the CPU libraries (diffneusim/_cache.py) when several processes build the same library for the first time: the first finished
build keeps its name, because the others may have it loaded already (on a network file system a replaced library ends them with a bus error).

    python -m pytest tests/test_build_cache.py -q
"""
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
