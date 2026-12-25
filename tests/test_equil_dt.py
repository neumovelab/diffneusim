"""X14Cpu.equil's default dt (the Geyer law's reset, 8 rounds at 2 ms) is refused on a Millard library, since it leaves a Millard body's
activated fibres unconverged; the model's reset is cpu14.reset_lce with cpu14.reset_launches' launches. On M356C-SRC at its keyframe,
a = 1, float64 (CPU engine):
  - must-fire: equil without dt raises, naming cpu14.reset_lce
  - must-not-fire: equil with dt = 2 ms runs the same 8 rounds as the old default (a muscle that the old default left short of its balance, slack at the l_opt seed,
    ends near 0.89 l_opt), and cpu14.reset_lce with the reset's launches reaches the 256-round root (taut) instead
  - a Geyer library (G356-SRC) keeps its default: equil without dt is equil at 2 ms, bit for bit
Each body in a fresh process (one body per process).

    python -m pytest tests/test_equil_dt.py -q      (a C++ compiler; no GPU)
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

RUN = r'''
import sys, json; sys.path.insert(0, {root!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import body_info
from diffneusim.engine import cpu14, cpu_lib, x14cpu
m = dn.Model.load({body!r})
info = body_info(m.body)
lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit=True)
E = x14cpu.X14Cpu(lib, info["case"], 1)
q = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))[None]
a = np.ones((1, m.nmus))
seed = np.asarray(E.keep[1], np.float64)[None].copy()
out = dict(law=m.law)
try:
    E.equil(q, seed.copy(), a)
    out["default"] = "ran"
except AssertionError as e:
    out["default"] = str(e)
l2 = E.equil(q, seed.copy(), a, dt=0.002)
if m.law == "millard":
    c = m.case
    lo, ls, ph = (np.asarray(c[k], np.float64) for k in ("lopt", "lslack", "pen_h"))
    L = dn.actuator_length(m, torch.tensor(q))[0].numpy().astype(np.float64)
    lt = lambda l: L - np.sqrt(np.maximum(l * l - ph * ph, 0.0))
    launches, _ = cpu14.reset_launches(True, True, False)
    lr = cpu14.reset_lce(E, q, seed, a, launches, False)
    C = cpu14.reset_lce(E, q, seed, a, [(256, 0.2)], False)
    i = 222
    out.update(slack_at_seed=bool(lt(lo)[i] < ls[i]), two_ms=float(l2[0, i] / lo[i]), reset=float(lr[0, i] / lo[i]),
               root=float(C[0, i] / lo[i]), reset_taut=bool(lt(lr[0])[i] > ls[i]))
else:
    out["default_equals_2ms"] = bool(np.array_equal(E.equil(q, seed.copy(), a), l2))
print("RESULT " + json.dumps(out))
'''


def _run(body):
    r = subprocess.run([sys.executable, "-c", RUN.format(root=str(ROOT), body=body)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])


def test_a_millard_library_refuses_the_default_dt():
    x = _run("M356C-SRC")
    assert x["law"] == "millard" and "cpu14.reset_lce" in x["default"], x
    assert x["slack_at_seed"] and abs(x["two_ms"] - 0.8896) < 1e-3, x
    assert abs(x["reset"] - x["root"]) < 1e-6 and x["reset_taut"] and x["root"] < 0.6, x


def test_a_geyer_library_keeps_its_default():
    x = _run("G356-SRC")
    assert x["law"] != "millard" and x["default"] == "ran" and x["default_equals_2ms"], x
