"""Regression test of the tape's contact and row capacity (the model option nconmax / njmax, engine option X14_CAPACITY): a hard fall of M356C needs more constraint rows
in one substep than the default record holds (255), and the default engine then holds the world's state and refuses the window.

The state, tests/data/hard_fall_M356C.npz, is synthetic: the body file's qk pose tilted, lifted clear of the floor, dropped and spun,
stepped with random excitations until a world's substep 0 overflowed (seed 0; nothing from a reference clip or a trained policy). It holds that world's step input (q, v, lce, a, u) and the CPU law's counts at q
(s14_rows): more than 255 rows, within 128 contacts and 511 rows.

    python -m pytest tests/test_tape_capacity.py -q      (skips without CUDA; builds both engines on first use)

1. Default capacity (64 / 255): the step from the state overflows its substep 0 record (kTapeOverflow), the forward holds the state,
   the adjoint flags the world and Window14.check refuses the window at the tape's reset. The check is the engine's own, unchanged.
2. X14_CAPACITY=128/511: the same step does not overflow; the record's counts (wide: hdr low bits, reserved high bits) equal the CPU
   law's contacts and rows at q; the window's backward leaves no flag and finite gradients, and the tape resets without error.
Each case runs in its own process: the capacity is read when the engine is imported.
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "tests" / "data" / "hard_fall_M356C.npz"
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

CHILD = r"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import diffneusim as dn
model = "M356C-SRC"
if sys.argv[3]:   # the capacity "C/R" in a copy of the model file (the option block), its only way in
    import tempfile
    from diffneusim.model import write_model
    c, r = (int(x) for x in sys.argv[3].split("/"))
    model = write_model(tempfile.mkdtemp() + "/M356C-SRC_cap.dnmodel", model, {"nconmax": c, "njmax": r})
m = dn.Model.load(str(model))
from diffneusim.engine import engine14
from diffneusim.engine.soft14 import Soft14
L = engine14.tape_layout()
z = np.load(sys.argv[2])
d = dn.Data(m, n=1)
tape = dn.Tape(m, d, horizon=32)
x = {k: torch.tensor(z[k], device="cuda")[None] for k in ("q", "v", "lce", "a", "u")}
u = x["u"].clone().requires_grad_(True)
tape.reset()
q1, v1, l1, a1, w1 = dn.diff.step(m, tape, x["q"], x["v"], x["lce"], x["a"], u, torch.zeros(1, m.nv, device="cuda"))
rec = tape.window.rec[0, 0, 0]
word = lambda i: int(rec[i:i + 1].contiguous().view(torch.int32)[0])
assert (L["hdr"], L["flags"], L["min_nu"]) == (0, 1, 2)
hdr, res, fl = word(L["hdr"]), word(L["min_nu"] + 1), word(L["flags"])   # tape.h: hdr, flags, min_nu, reserved
rr = Soft14().rows(z["q"].astype(np.float64), z["v"].astype(np.float64), cap=2048)
(q1.sum() + v1.sum()).backward()
out = dict(capacity=list(engine14.CAPACITY), words=L["words"], overflow=bool(fl & 1), contacts=(hdr & 255) | (res & 255) << 8,
           rows=((hdr >> 8) & 255) | ((res >> 8) & 255) << 8, cpu_contacts=len(rr["con"]["pair"]), cpu_rows=len(rr["type"]),
           held=bool(torch.equal(q1.detach(), x["q"])), adj_flag=int(tape.window.flags[0]), grad_finite=bool(torch.isfinite(u.grad).all()),
           grad_norm=float(u.grad.norm()))
print("RESULT " + json.dumps(out), flush=True)
tape.reset()   # Window14.check: raises on a flagged world
print("RESET_OK", flush=True)
"""


def _run(capacity):
    p = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(STATE), capacity], capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no result (exit {p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][7:]), p


def test_state_is_past_the_default_capacity():
    import numpy as np
    z = np.load(STATE)
    assert int(z["cpu_rows"]) > 255 or int(z["cpu_contacts"]) > 64
    assert int(z["cpu_rows"]) <= 511 and int(z["cpu_contacts"]) <= 128


@gpu
def test_default_capacity_overflows_and_the_check_refuses():
    r, p = _run("")
    assert r["capacity"] == [64, 255] and r["overflow"] and r["held"], r
    assert r["adj_flag"] != 0, r
    assert p.returncode != 0 and "RESET_OK" not in p.stdout, "Window14.check let a flagged window through"
    assert "Window14" in p.stderr or "flag" in p.stderr, p.stderr[-2000:]


@gpu
def test_larger_capacity_fits_the_fall():
    r, p = _run("128/511")
    assert r["capacity"] == [128, 511] and not r["overflow"] and not r["held"], r
    assert (r["contacts"], r["rows"]) == (r["cpu_contacts"], r["cpu_rows"]), r
    assert r["rows"] > 255 and r["adj_flag"] == 0 and r["grad_finite"] and r["grad_norm"] > 0, r
    assert p.returncode == 0 and "RESET_OK" in p.stdout, p.stderr[-2000:]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
