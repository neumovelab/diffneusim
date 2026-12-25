"""The model's fibre option on the GPU engine (tests/test_fibre_option.py for the option block): Data for a copy of M356C's model with
"option": {"fibre_tolerance": tol, "fibre_iterations": N} runs the extension built with those flags, whose readback is (tol, N); a step
from the keyframe runs. A tolerance no float32 residual reaches (1e-30) with a cap of 8 leaves the compliant fibres at the cap, and every
world's flag word has engine14.FLAG_FIBRE_CAP; a tolerance every fibre meets within the fixed count's 6 iterations (10) flags none, and its
step is the shipped model's bit for bit (the option's first iterations are the fixed count's, and none goes on). The shipped model reads back (0.0, 0) and
sets no such bit. A flag counts and never stops a run: dn.step appends each step's flagged worlds to d.fibre_capped, and a
taped window records them per step in tape.fibre_capped while its backward and its reset run as usual. Each in a fresh process (the options
are per process).

    python -m pytest tests/test_fibre_option_gpu.py -q      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"


def _run(model, out):
    code = f"""import sys; sys.path.insert(0, {str(ROOT)!r})
import numpy as np, torch
import diffneusim as dn
m = dn.Model.load({str(model)!r})
from diffneusim.engine import engine14 as E   # after Model.load (the engine reads its options at import)
d = dn.Data(m, n=4)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")   # the keyframe
dn.reset(m, d, q0.expand(4, -1).contiguous())
_, fl = dn.step(m, d, torch.full((4, m.nmus), 0.1, device="cuda"))
assert bool(torch.isfinite(d.q).all())
torch.save(dict(q=d.q.cpu(), v=d.v.cpu(), lce=d.lce.cpu()), {str(out)!r})   # the first step's state
flagged = int(((fl & E.FLAG_FIBRE_CAP) != 0).sum())
flags = [f for fl in dn.compiled_options().values() for f in fl if "FIBRE" in f]
# a taped window of two steps: its backward and its reset run whatever the flags (a flag counts, never stops)
tape = dn.Tape(m, d, horizon=2)
u = torch.full((4, m.nmus), 0.1, device="cuda", requires_grad=True)
x = (d.q.clone().requires_grad_(True), d.v.clone(), d.lce.clone(), d.act.clone())
q, v, l, a, w = x[0], x[1], x[2], x[3], d.warm.clone()
for _ in range(2):
    q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, u, w)
(q.sum() + v.sum()).backward()
assert bool(torch.isfinite(u.grad).all()) and bool(torch.isfinite(x[0].grad).all())
tape.reset()
print("RESULT", m.fibre, (float(d.engine.ext.fibre_tolerance()), int(d.engine.ext.fibre_iterations())), flags, flagged, d.fibre_capped,
      [(e["step"], e["n"]) for e in tape.fibre_capped])
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def _copy(tmp_path, tol, n):
    d = read_model(body_path(BODY))
    d["option"] = {"fibre_tolerance": tol, "fibre_iterations": n}
    p = tmp_path / f"m356c_fibre_{n}.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    return p


def test_gpu_fibre_option_flags(tmp_path):
    r = _run(_copy(tmp_path, 1e-30, 8), tmp_path / "a.pt")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT (1e-30, 8) (1e-30, 8) ['-DD16_X14_FIBRE_TOL=1e-30', '-DD16_X14_FIBRE_ITERS=8'] 4 [4] [(0, 4), (1, 4)]" in r.stdout, r.stdout
    r = _run(_copy(tmp_path, 10.0, 7), tmp_path / "b.pt")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT (10.0, 7) (10.0, 7) ['-DD16_X14_FIBRE_TOL=10.0', '-DD16_X14_FIBRE_ITERS=7'] 0 [0] []" in r.stdout, r.stdout
    r = _run(BODY, tmp_path / "s.pt")
    assert r.returncode == 0, r.stderr[-3000:]
    b, s = torch.load(tmp_path / "b.pt"), torch.load(tmp_path / "s.pt")
    for k in ("q", "v", "lce"):   # the shipped model's step, bit for bit
        assert torch.equal(b[k], s[k]), k


def test_gpu_shipped_model_has_no_fibre_option(tmp_path):
    r = _run(BODY, tmp_path / "s.pt")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT (0.0, 0) (0.0, 0) [] 0 [] []" in r.stdout, r.stdout
