"""The settings in the model file on the GPU engine (tests/test_settings_in_model.py and tests/test_option_integrity.py for the CPU side),
and the tape budget, which stays an engine option because it changes no result. Each case in a fresh process (the options are per
process); M356C-SRC, 256 worlds from its keyframe, one taped window of 8 control steps with random excitations (one seed), the end state
and the gradients of every start state and excitation:
  - a copy of the model with "fibre_newton_iters": 8, "reset_schedule": [[8, 0.002]] and "reset_f32": true: Data's readback of the
    engine's fibre count and reset (E.KFIB_RUN, the engine's reset count, schedule and precision) is the model's, d.dtype and
    dn.settings(m, d) report float32, and its results differ from the shipped model's (the options reach the kernels)
  - the shipped model in float64: settings(m, d) reports it
  - the tape budget: the window under the default budget (16 GB) and under X14_TAPE_BUDGET_GB="70" gives bit for bit the same end state
    and gradients (the budget only decides whether a window is admitted: both plans are full records of the same size)

    python -m pytest tests/test_settings_in_model_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

CHILD = r"""
import json, sys
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import diffneusim as dn
import diffneusim.options as O
from diffneusim.model import write_model
opt, budget, out, dt = json.loads(sys.argv[2]), sys.argv[3], sys.argv[4], getattr(torch, sys.argv[5])
if budget:
    O.set(X14_TAPE_BUDGET_GB=budget)
model = str(write_model(out + ".dnmodel", "M356C-SRC", opt)) if opt else "M356C-SRC"
m = dn.Model.load(model)
n, H = 256, 8
d = dn.Data(m, n=n, dtype=dt)   # reads the engine's fibre count and reset back against the model's
from diffneusim.engine import engine14 as E
qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
dn.reset(m, d, torch.tensor(qk, dtype=dt, device="cuda")[None].repeat(n, 1))
g = torch.Generator(device="cuda").manual_seed(1208)
U = (0.3 * torch.rand(H, n, m.nmus, generator=g, device="cuda", dtype=torch.float64)).to(dt)
tape = dn.Tape(m, d, horizon=H)
tape.reset()
ins = [x.clone().requires_grad_(True) for x in (d.q, d.v, d.lce, d.act)]
us = [U[t].clone().requires_grad_(True) for t in range(H)]
q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], d.warm.clone()
for t in range(H):
    q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
gr = torch.autograd.grad(q.sum() + v.sum() + l.sum() + a.sum(), ins + us)
plan = dict(budget=tape.window.plan["budget_bytes"], source=tape.window.plan["budget_source"], bytes=tape.window.plan["bytes"])
tape.reset()
arr = dict(q=q, v=v, l=l, a=a, l0=ins[2], **{f"g{k}": x for k, x in enumerate(gr)})
np.savez(out, **{k: x.detach().cpu().numpy() for k, x in arr.items()})
print("RESULT " + json.dumps(dict(settings=dn.settings(m, d), dtype=str(d.dtype), kfib=[E.KFIB_RUN, d.engine.equil_kfib],
                                  schedule=d.engine.millard_schedule, reset_f32=d.engine.millard_reset_f32, plan=plan)), flush=True)
"""


def _run(tmp_path, name, option=None, budget="", dtype="float32"):
    out = str(tmp_path / name)
    r = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), json.dumps(option or {}), budget, out, dtype], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.split("RESULT ", 1)[1]), np.load(out + ".npz")


def test_the_engine_runs_the_model_files_settings(tmp_path):
    opt = {"fibre_newton_iters": 8, "reset_schedule": [[8, 0.002]], "reset_f32": True}
    r, z = _run(tmp_path, "opt", opt)
    assert r["kfib"] == [8, 8] and r["schedule"] == [[8, 0.002]] and r["reset_f32"] is True, r
    assert r["dtype"] == "torch.float32" and r["settings"]["precision"] == "float32", r
    s = r["settings"]["option"]
    assert (s["fibre_newton_iters"], s["reset_schedule"], s["reset_f32"], s["reset_rounds"]) == (8, [[8, 0.002]], True, None), s
    r0, z0 = _run(tmp_path, "shipped")
    assert r0["kfib"] == [6, 6] and r0["schedule"] is None and r0["reset_f32"] is False, r0
    assert not np.array_equal(z["l0"], z0["l0"]) and not np.array_equal(z["q"], z0["q"]), "the model's settings changed nothing"


def test_settings_report_float64(tmp_path):
    r, _ = _run(tmp_path, "f64", dtype="float64")
    assert r["dtype"] == "torch.float64" and r["settings"]["precision"] == "float64", r


def test_the_tape_budget_changes_no_result(tmp_path):
    r16, z16 = _run(tmp_path, "b16")
    r70, z70 = _run(tmp_path, "b70", budget="70")
    assert (r16["plan"]["budget"], r16["plan"]["source"]) == (16e9, "default"), r16["plan"]
    assert (r70["plan"]["budget"], r70["plan"]["source"]) == (70e9, "X14_TAPE_BUDGET_GB"), r70["plan"]
    assert r16["plan"]["bytes"] == r70["plan"]["bytes"]
    assert sorted(z16.files) == sorted(z70.files)
    diff = [k for k in z16.files if z16[k].tobytes() != z70[k].tobytes()]
    assert not diff, f"the budget changed {diff}"
    print(f"\n[budget] 16 and 70 GB: {len(z16.files)} arrays (end state, every start state's and excitation's gradient) bit for bit")
