"""The per-muscle read on the CPU engine (X14Cpu.run_read: k_mus.cuh's read in a library built with -DD16_X14_MUSCLE_READ) and the model
option muscle_read.
  - the option: true or false only; a Geyer body refuses it
  - the library's build option read from the loaded binary: a library without the macro refuses run_read
  - the read (each case in a fresh process, float64 and float32): one control step from the keyframe at activation 0.3 with the
    fibres at equilibrium (the reset's kernel, 256 rounds at 0.2 s) and a velocity; the read's build steps bit for bit as the build without it; the read's fibre length
    is the step's output fibre length and its fibre velocity is (l_ce - l_ce_prev) / dt with l_ce_prev the last substep's input (the
    same step stopped one substep short), bit for bit; the tendon and fibre forces are in equilibrium through the pennation
    (|F_T - cos(phi) F_fibre| / F_max, from the case's tables: the fibre solve's residual), and a rigid tendon's force is its fibre's
  - the planted fault (MUSREAD_PLANT=1: the forward read's fibre force without its passive term) fails the equilibrium

    python -m pytest tests/test_muscle_read.py -q      (a C++ compiler)
"""
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run(code):
    """code in a fresh process (a process loads one body): its stdout's RESULT line"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])


def test_option_is_a_boolean_and_millard_only(tmp_path):
    from diffneusim.model import model_option, write_model
    p = write_model(tmp_path / "r.dnmodel", "M356C-SRC", {"muscle_read": True})
    assert model_option(p)["muscle_read"] is True
    bad = write_model(tmp_path / "b.dnmodel", "M356C-SRC", {"muscle_read": 1})
    with pytest.raises(AssertionError, match="muscle_read is true or false"):
        model_option(bad)
    g = write_model(tmp_path / "g.dnmodel", "G356-SRC", {"muscle_read": True})
    x = _run(GEYER.format(root=str(ROOT), path=str(g)))
    assert "muscle_read is the Millard law's" in x["refused"], x


GEYER = r'''
import sys, json; sys.path.insert(0, {root!r})
import pytest
import diffneusim as dn
with pytest.raises(AssertionError) as e:
    dn.Model.load({path!r})
print("RESULT " + json.dumps(dict(refused=str(e.value))))
'''


CPU = r'''
import sys, json, ctypes; sys.path.insert(0, {root!r})
import numpy as np
import diffneusim as dn
from diffneusim.model import body_info
from diffneusim.engine import cpu_lib, x14cpu
m = dn.Model.load("M356C-SRC")
info = body_info(m.body)
plant = {plant}
lib_r = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_MUSCLE_READ"] + ([f"-DMUSREAD_PLANT={{plant}}"] if plant else []),
                      no_varinit=True)
lib_0 = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True)
C = m.case
fmax, pen_h, lce_min = (np.asarray(C[k], np.float64) for k in ("fmax", "pen_h", "lce_min"))
sinmax = np.asarray(C["mc_sinmax"], np.float64)[np.asarray(C["mset"], np.int64)]
rigid = np.asarray(C["rigid"]) != 0
q = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))[None].repeat(2, 0)
a = np.full((2, m.nmus), 0.3)
rng = np.random.default_rng(1213)
v = 0.5 * (rng.random((2, m.nv)) - 0.5)
u = 0.05 + 0.4 * rng.random((2, m.nmus))
out = {{}}
for name, prec in (("f64", 1), ("f32", 0)):
    Er, E0 = x14cpu.X14Cpu(lib_r, info["case"], prec), x14cpu.X14Cpu(lib_0, info["case"], prec)
    E64 = x14cpu.X14Cpu(lib_r, info["case"], 1)
    seed = np.asarray(E64.keep[1], np.float64)[None].repeat(2, 0)
    lce = E64.equil(q, seed, a, 256, dt=0.2).astype(Er.ft)   # the fibres at equilibrium (256 rounds at 0.2 s, float64)
    w = np.zeros_like(v)
    outs_r, rd, _, _ = Er.run_read(q, v, w, lce, a, u)
    outs_0, _, _ = E0.run(q, v, w, lce, a, u)
    short, _, _ = Er.run(q, v, w, lce, a, u, nsub=Er.nsub() - 1)
    Er.L.x14cpu_timestep.restype = ctypes.c_double
    dt = np.asarray(Er.L.x14cpu_timestep(), rd.dtype)
    v_ref = (rd[..., 2] - short[3]) / dt
    r64, l64 = rd.astype(np.float64), rd[..., 2].astype(np.float64)
    sp = np.minimum(np.where(pen_h > 0, pen_h / l64, 0.0), sinmax)
    c = np.sqrt(1.0 - sp * sp)
    off = (~rigid)[None, :] & (l64 > lce_min)
    eq = float(np.where(off, np.abs(r64[..., 0] - c * r64[..., 1]) / fmax, 0.0).max())
    eqr = float(np.where(rigid[None, :] & (l64 > lce_min), np.abs(r64[..., 0] - np.maximum(c * r64[..., 1], 0.0)) / fmax, 0.0).max())
    out[name + "_read"] = rd.tolist()
    out[name] = dict(same_state=bool(all(np.array_equal(x, y) for x, y in zip(outs_r, outs_0))),
                     lce_same=bool(np.array_equal(rd[..., 2], outs_r[3])), v_same=bool(np.array_equal(rd[..., 3], v_ref)),
                     eq=eq, eq_rigid=eqr, nrigid=int(rigid.sum()), finite=bool(np.isfinite(rd).all()), export=int(Er.L.x14cpu_muscle_read()))
if "f32" in out:
    import numpy as np
    r32, r64 = np.asarray(out["f32_read"]), np.asarray(out["f64_read"])
    out["spread"] = float(np.max(np.abs(r32 - r64) / (1.0 + np.abs(r64))))
del out["f64_read"], out["f32_read"]
print("RESULT " + json.dumps(out))
'''


def _cpu(plant):
    return _run(CPU.format(root=str(ROOT), plant=plant))


def test_cpu_read():
    x = _cpu(0)
    print(f"\n[read] {x}")
    for name in ("f64", "f32"):
        r = x[name]
        assert r["export"] == 4 and r["finite"] and r["same_state"] and r["lce_same"] and r["v_same"], (name, r)
    assert x["f64"]["eq"] < 1e-8 and x["f64"]["eq_rigid"] < 1e-12, x["f64"]
    # float32: the equilibrium within twice the CPU's own float32 against float64 spread of the read
    assert x["f32"]["eq"] <= 2 * x["spread"] and x["f32"]["eq_rigid"] <= 2 * x["spread"], (x["f32"], x["spread"])


def test_cpu_read_plant_fails_the_equilibrium():
    x = _cpu(1)
    print(f"\n[read, plant 1] {x}")
    assert x["f64"]["eq"] > 1e-3, x["f64"]


REFUSE = r'''
import sys, json; sys.path.insert(0, {root!r})
import numpy as np
import pytest
import diffneusim as dn
from diffneusim.engine import cpu_lib, x14cpu
from diffneusim.model import body_info
m = dn.Model.load("M356C-SRC")
info = body_info(m.body)
E0 = x14cpu.X14Cpu(cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True), info["case"], 1)
z = lambda *s: np.zeros(s)  # noqa: E731
with pytest.raises(AssertionError) as e:
    E0.run_read(z(1, m.nq), z(1, m.nv), z(1, m.nv), z(1, m.nmus), z(1, m.nmus), z(1, m.nmus))
Er = x14cpu.X14Cpu(cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_MUSCLE_READ"], no_varinit=True), info["case"], 1)
bad = []
for args, kw in (((z(m.nq), z(m.nv), z(m.nv), z(m.nmus), z(m.nmus), z(m.nmus)), dict()),
                 ((z(1, m.nq), z(2, m.nv), z(1, m.nv), z(1, m.nmus), z(1, m.nmus), z(1, m.nmus)), dict()),
                 ((z(1, m.nq), z(1, m.nv), z(1, m.nv), z(1, m.nmus), z(1, m.nmus), z(1, m.nmus)), dict(steps=0)),
                 ((z(1, m.nq), z(1, m.nv), z(1, m.nv), z(1, m.nmus), z(1, m.nmus), z(1, m.nmus)), dict(nsub=0))):
    with pytest.raises(AssertionError):
        Er.run_read(*args, **kw)
    bad.append(True)
print("RESULT " + json.dumps(dict(refused=str(e.value), export=hasattr(E0.L, "x14cpu_muscle_read"), bad=len(bad))))
'''


def test_library_without_the_option_refuses_the_read():
    # must-fire: the read on a library built without the option, and run_read's four malformed calls below.
    # must-not-fire: the same read build on well-formed states, test_cpu_read on M356C-SRC (a CPU run: 4 passed,
    # the read equal bit for bit to the engine's own solve).
    x = _run(REFUSE.format(root=str(ROOT)))
    assert "without -DD16_X14_MUSCLE_READ" in x["refused"] and x["export"] is False, x
    assert x["bad"] == 4, x   # run_read refuses a 1-D state, mismatched batches, 0 steps and 0 substeps
