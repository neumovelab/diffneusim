"""The impact phase's touches in reverse (core/soft/x14adj/touch14_adj.h): each touch's derivative by the implicit function theorem on its distance,
d(s) = 0, with the composed path's exact slope d'(s), against central differences of the touch search itself (core/soft/x14/touch14.h)
in double (tests/touch_adj_check.cpp): a 0.11 m ball's body contacts with a sphere, a capsule and an ellipsoid of a body's sizes on a
body moving and turning (a first round's crossing searched back over a substep, a later round's forward), the floor's and an object
pair's closed forms; and the control, the search's -v_n as the slope (it drops the path's Rot(w s)), which must miss.
    python -m pytest tests/test_touch_adj.py -q -s      (a C++17 compiler)
"""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_touch_reverse_against_central_differences(tmp_path):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    core = ROOT / "diffneusim" / "core"
    exe = tmp_path / "touch_adj_check"
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", f"-I{core}", f"-I{core / 'include'}", "-o", str(exe),
                    str(ROOT / "tests" / "touch_adj_check.cpp")], check=True)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=600)
    print("\n" + r.stdout)
    assert r.returncode == 0 and "TOUCH_ADJ_OK" in r.stdout, r.stdout + r.stderr
