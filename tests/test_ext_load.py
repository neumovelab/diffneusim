"""The extension loader's handling of torch's build lock (diffneusim/engine/ext_load.py), on a small C++ extension built on the CPU.

  - an orphan lock (no live holder, not renewed for the orphan age) in the build directory: the load removes it with a warning and returns;
  - a live builder (another process building it, past the bound on a short test clock): the load waits, names the holder, and
    loads its build;
  - a live builder on another machine that shares the directory (its process cannot be seen, its lock older than the orphan age): the
    load leaves the lock alone, waits and loads its build;
  - no identifiable holder (no /proc) and the lock unchanged for the bound: a failure naming the lock, instead of waiting forever;
  - a load with no lock builds and loads as torch's own load does.
Linux (the holder is found through /proc); needs a C++ compiler and ninja.
    python -m pytest tests/test_ext_load.py      (or python tests/test_ext_load.py -> TEST_EXT_LOAD_PASSED); skipped where there
    is no /proc, compiler or ninja
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from diffneusim.engine import ext_load  # noqa: E402

SRC = '#include <torch/extension.h>\nint one() { return 1; }\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("one", &one); }\n'
CLOCKS = ("DIFFNEUSIM_EXT_LOCK_ORPHAN_S", "DIFFNEUSIM_EXT_LOCK_WAIT_S", "DIFFNEUSIM_EXT_LOCK_LOG_S")
fails = []


def want(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


def run():
    fails.clear()
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        src = td / "b.cpp"
        src.write_text(SRC)
        bd = td / "build"
        bd.mkdir()
        m = ext_load.load("ext_load_test", [str(src)], build_directory=str(bd))
        want("must pass: a load with no lock builds and loads", m.one() == 1)
        lock = bd / "lock"
        # an orphan: the source made newer so torch must take the lock to rebuild, the dead build's lock in the way
        lock.touch()
        old = time.time() - 20 * 60
        os.utime(lock, (old, old))
        src.write_text(SRC + "// changed\n")
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = ext_load.load("ext_load_test", [str(src)], build_directory=str(bd))
        msgs = [str(x.message) for x in w]
        want("must pass: an orphan lock (20 min, no holder) removed with a warning naming it, the load returned",
             m.one() == 1 and any("removed an orphan extension build lock" in s and str(lock) in s for s in msgs),
             f"{time.time() - t0:.1f} s, warnings {msgs[:1]}")
        # a live builder: another process rebuilds (tens of seconds); this load waits past the bound (3 s on the test clock) because the
        # builder lives, names it in a warning, and loads its build when it ends
        # (a name this process has not loaded: torch numbers a name's rebuilds per process, so the builder's first build and this
        # process's first load of it agree, as two fresh processes do)
        bd2 = td / "build_live"
        bd2.mkdir()
        lock2 = bd2 / "lock"
        os.environ.update(DIFFNEUSIM_EXT_LOCK_WAIT_S="3", DIFFNEUSIM_EXT_LOCK_LOG_S="2")
        root = str(pathlib.Path(__file__).resolve().parents[1])
        b = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {root!r}); from diffneusim.engine import ext_load; "
                              f"ext_load.load('ext_load_live', [{str(src)!r}], build_directory={str(bd2)!r}); print('built', flush=True)"],
                             stdout=subprocess.PIPE, text=True)
        t0 = time.time()
        while not lock2.exists() and time.time() - t0 < 60:
            time.sleep(0.05)
        assert lock2.exists(), "the builder never took the lock"
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = ext_load.load("ext_load_live", [str(src)], build_directory=str(bd2))
        dt = time.time() - t0
        named = [str(x.message) for x in w if f"pid {b.pid}" in str(x.message)]
        want("must pass: a live builder past the bound (3 s): waited on, named, its build loaded",
             m.one() == 1 and dt > 3 and bool(named) and b.wait(timeout=120) == 0, f"{dt:.1f} s, {named[:1]}")
        # a live builder on another machine, played by a holder scan that finds nobody: its lock was made longer ago than the orphan age
        # (2 s on the test clock) but is being renewed, so it is waited on and not removed
        bd3 = td / "build_far"
        bd3.mkdir()
        lock3 = bd3 / "lock"
        os.environ.update(DIFFNEUSIM_EXT_LOCK_ORPHAN_S="2", DIFFNEUSIM_EXT_LOCK_WAIT_S="60")
        b = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {root!r}); from diffneusim.engine import ext_load; "
                              f"ext_load.load('ext_load_far', [{str(src)!r}], build_directory={str(bd3)!r}); print('built', flush=True)"],
                             stdout=subprocess.PIPE, text=True)
        t0 = time.time()
        while not lock3.exists() and time.time() - t0 < 60:
            time.sleep(0.05)
        assert lock3.exists(), "the builder never took the lock"
        time.sleep(4)
        still = lock3.exists()
        real, ext_load.holders = ext_load.holders, lambda d: []
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = ext_load.load("ext_load_far", [str(src)], build_directory=str(bd3))
        ext_load.holders = real
        took = [str(x.message) for x in w if "removed an orphan" in str(x.message)]
        want("must pass: a live builder that cannot be seen, its lock 4 s old at an orphan age of 2 s: waited on, not removed",
             still and not took and m.one() == 1 and b.wait(timeout=120) == 0, f"building after 4 s: {still}, warnings {took[:1]}")
        os.environ.update(DIFFNEUSIM_EXT_LOCK_WAIT_S="3")
        del os.environ["DIFFNEUSIM_EXT_LOCK_ORPHAN_S"]
        # no holder identifiable (processes cannot be listed) and the lock unchanged for the bound: a named failure
        lock.touch()
        real = ext_load.holders
        ext_load.holders = lambda d: None
        t0 = time.time()
        try:
            ext_load.wait_for(str(lock))
            want("must refuse: an unchanged lock with no identifiable holder", False, "the wait returned")
        except RuntimeError as e:
            want("must refuse: no identifiable holder and the lock unchanged for the bound (3 s): fails naming the lock",
                 str(lock) in str(e) and "has not changed" in str(e) and 3 <= time.time() - t0 < 30, f"{time.time() - t0:.1f} s: {str(e)[:140]}")
        finally:
            ext_load.holders = real
            lock.unlink()
            for k in ("DIFFNEUSIM_EXT_LOCK_WAIT_S", "DIFFNEUSIM_EXT_LOCK_LOG_S"):
                del os.environ[k]
        import torch.utils.cpp_extension as ce
        from torch.utils.file_baton import FileBaton
        want("must pass: torch's own FileBaton is back in place after the loads", ce.FileBaton is FileBaton)

    return fails


def _toolchain():
    """why this machine cannot run the test, or None"""
    if not pathlib.Path("/proc").is_dir():
        return "no /proc (the holder is found through it)"
    if not (shutil.which("c++") or shutil.which("g++")):
        return "no C++ compiler"
    from torch.utils.cpp_extension import is_ninja_available
    if not is_ninja_available():
        return "no ninja"
    return None


def test_ext_load(monkeypatch):
    why = _toolchain()
    if why:
        pytest.skip(why)
    for k in CLOCKS:   # the caller's own bounds would move the ages and waits the checks go by
        monkeypatch.delenv(k, raising=False)
    assert run() == []


if __name__ == "__main__":
    why = _toolchain()
    assert why is None, why
    for k in CLOCKS:
        os.environ.pop(k, None)
    f = run()
    print("TEST_EXT_LOAD_PASSED" if not f else f"TEST_EXT_LOAD_FAILED {f}")
    sys.exit(1 if f else 0)
