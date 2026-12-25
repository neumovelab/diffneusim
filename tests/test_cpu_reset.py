"""The CPU engine's fibre reset is the GPU engine's (cpu14.reset_launches, cpu14.reset_lce), on shipped bodies at their keyframes:
  - the live viewer's start (engine/live14.py LiveSim14): every fibre of M356C-SRC within 1e-2 l_opt of the equilibrium (256 rounds at
    0.2 s, float64), where one launch of the kernel at the Geyer law's 8 rounds of 2 ms leaves most of them unconverged; and equal, to
    float32's rounding, to the GPU engine's launches in float64
  - X14Cpu.equil refuses that launch as a default on a Millard library, naming cpu14.reset_lce; on a Geyer library it stays the default,
    bit for bit
  - reset_launches follows engine14.equil_lce branch for branch and refuses what it refuses
Measured on M356C-SRC at its keyframe, activation 0.05: the launch X14Cpu.equil must refuse leaves 216 of 356 fibres more
than 1e-2 l_opt from the equilibrium, the worst by 0.530 l_opt; the viewer's start is within 0.0047 l_opt of it, and within 5.4e-8 l_opt
of the GPU engine's launches. Each body in a fresh process.

    python -m pytest tests/test_cpu_reset.py -q      (a C++ compiler; no GPU)
"""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUN = r'''
import sys, json; sys.path.insert(0, {root!r})
import numpy as np
from diffneusim import options
options.set(DN_CPU_NO_VARINIT="1")
import diffneusim as dn
from diffneusim.model import body_info, read_model
from diffneusim.engine import cpu14, cpu_lib, x14cpu
from diffneusim.engine.live14 import LiveSim14
m = dn.Model.load({body!r})
info = body_info(m.body)
lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit=True)
E = x14cpu.X14Cpu(lib, info["case"], 1)
q = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))[None]
a = np.full((1, m.nmus), LiveSim14.A0)
seed = np.asarray(E.keep[1], np.float64)[None].copy()   # l_opt
out = dict(law=m.law)
try:
    d = E.equil(q, seed, a)
    out["default"], out["default_is_2ms"] = "ran", bool(np.array_equal(d, E.equil(q, seed, a, dt=0.002)))
except AssertionError as e:
    out["default"] = str(e)
if m.law == "millard":
    off = lambda l: np.abs(np.asarray(l, np.float64) - root)[0] / seed[0]
    root = E.equil(q, seed, a, 256, dt=0.2)
    sim = LiveSim14(str(m.model_path), read_model(m.model_path), q[0])
    launches, _ = cpu14.reset_launches(True, True, True)
    gpu = cpu14.reset_lce(E, q, seed, a, launches, False)
    out.update(viewer=float(off(sim.lce).max()), one_launch=float(off(E.equil(q, seed, a, dt=0.002)).max()),
               one_launch_unconverged=int((off(E.equil(q, seed, a, dt=0.002)) > 1e-2).sum()), nm=m.nmus,
               viewer_to_gpu=float((np.abs(sim.lce - gpu) / seed).max()))
print("RESULT " + json.dumps(out))
'''


def _run(body):
    r = subprocess.run([sys.executable, "-c", RUN.format(root=str(ROOT), body=body)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])


def test_the_viewer_starts_at_the_equilibrium():
    x = _run("M356C-SRC")   # must refuse: X14Cpu.equil without dt on a Millard library
    print(x)
    assert x["law"] == "millard" and "cpu14.reset_lce" in x["default"], x
    assert x["viewer"] < 1e-2 and x["viewer_to_gpu"] < 1e-5, x
    assert x["one_launch"] > 0.1 and x["one_launch_unconverged"] > x["nm"] // 2, x   # what the check must see


def test_a_geyer_library_keeps_its_default():
    x = _run("G356-SRC")   # must pass: the same call on a Geyer library
    assert x["law"] != "millard" and x["default"] == "ran" and x["default_is_2ms"], x


def test_launches_follow_the_gpu_reset():
    from diffneusim.engine.cpu14 import reset_launches as L
    assert L(True, True, True) == ([(8, 0.1), (4, 2.0)], True)
    assert L(True, True, False) == ([(8, 0.1), (4, 2.0)], False)     # a float64 engine rounds in its own precision
    assert L(True, False, True) == ([(8, 0.1), (4, 2.0)], False)     # rigid tendons only: nothing to round
    assert L(False, True, True, rounds=12) == ([(12, 0.002)], False)
    assert L(True, True, True, schedule=[[32, 0.03]]) == ([(32, 0.03)], True)
    assert L(True, True, True, schedule=[[32, 0.03]], reset_f32=True) == ([(32, 0.03)], False)   # must pass: a Millard law's option
    for bad in (dict(rounds=0), dict(reset_f32=True), dict(schedule=[]), dict(schedule=[[8, 0.001]]), dict(schedule=[[8, float("inf")]]),
                dict(schedule=[[32, 0.03]], rounds=12)):
        with pytest.raises(AssertionError):
            L(True, True, True, **bad)
    with pytest.raises(AssertionError, match="reset_f32 is the Millard reset's option"):   # must refuse: the same option on a Geyer law
        L(False, True, True, reset_f32=True, schedule=[[8, 0.01]])
