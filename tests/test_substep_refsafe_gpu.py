"""The substep option's limit and contact terms on the GPU engine (the binding's build<T> runs body14.cuh x14_substep_sol on the value
array, as the CPU engine's loader does; tests/test_substep_refsafe.py checks the CPU engine's array against MuJoCo's sol_param). An
outside copy of M356C-SRC (tests/data/refsafe_body.py) whose every limit and contact pair time constant is 3 ms, between 2 x 1 ms and
2 x the law's 2 ms, with "option": {"timestep": 0.001, "nsub": 10}:
  - engine14's import takes the substep's refsafe: it accepts the 3 ms law at 1 ms and runs DT = 0.001, NSUB = 10
  - float64 control steps on the GPU from the keyframe, with random velocities, activations and excitations, against the CPU engine's
    float64 control step (x14_cpu.cpp, the same device code) from the GPU's own state before each step: the worst relative difference
    of (q, v, lce, a) is under 1e-6, with an active limit and an active contact in some (world, substep) cell of every control step.
    A GPU build that keeps the header's terms (refsafe at the law's 2 ms, the 3 ms rows raised to 4 ms) fails this bound.

    python -m pytest tests/test_substep_refsafe_gpu.py -q -s      (a CUDA GPU and a C++ compiler; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "data"))
from refsafe_body import stage_body  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"

RUN = r'''
import sys, json; sys.path.insert(0, {root!r})
import numpy as np, torch
import diffneusim as dn
m = dn.Model.load({body!r})
from diffneusim.engine import engine14 as E, gen_body, cpu_lib, x14cpu
from diffneusim.model import read_body_dir
n, dt = 4, torch.float64
d = dn.Data(m, n=n, dtype=dt)
qk = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dt, device="cuda")
g = torch.Generator(device="cuda").manual_seed(13)
dn.reset(m, d, qk.expand(n, -1).contiguous(), act=(0.05 + 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=dt)))
d.v.copy_(0.2 * torch.randn(n, m.nv, generator=g, device="cuda", dtype=dt))
info = read_body_dir({body!r})
hdr = gen_body.ensure_headers(str(info["law"]), str(info["case"]), str(info["model"]))
flags = ["-DD16_X14_MILLARD", f"-DD16_X14_TIMESTEP={{E.DT!r}}", f"-DD16_X14_NSUB={{E.NSUB}}"]
lib = cpu_lib.build(hdr["tag"], flags=flags, no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])
C = x14cpu.X14Cpu(lib, str(info["case"]), 1)
assert C.nsub() == E.NSUB == m.nsub, (C.nsub(), E.NSUB, m.nsub)
errs, nlim, ncon = [], [], []
for step in range(3):
    u = 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=dt)
    ins = [x.cpu().numpy() for x in (d.q, d.v, d.warm, d.lce, d.act, u)]
    o = d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, u)
    outs, st, _ = C.run(*ins, steps=1, nsub=m.nsub)
    gpu = [o[k].cpu().numpy() for k in ("qpos", "qvel", "lce", "a")]
    errs.append([x14cpu.rel(x, y) for x, y in zip(gpu, (outs[0], outs[1], outs[3], outs[4]))])
    nlim.append(int((st[..., 4] > 0).sum()))   # (world, substep) cells with an active limit, of n x nsub
    ncon.append(int((st[..., 0] > 0).sum()))
    for k_ in ("qpos", "qvel", "warm", "lce", "a"):
        getattr(d, {{"qpos": "q", "qvel": "v", "warm": "warm", "lce": "lce", "a": "act"}}[k_]).copy_(o[k_])
print("RESULT " + json.dumps(dict(dt=E.DT, nsub=E.NSUB, dt_law=E.DT_LAW, errs=errs, nlim=nlim, ncon=ncon)))
'''


def test_the_gpu_step_takes_refsafe_at_the_substep(tmp_path):
    body = stage_body(tmp_path / "body", BODY, 0.001, 10, 0.003)
    r = subprocess.run([sys.executable, "-c", RUN.format(root=str(ROOT), body=str(body))], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    x = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])
    assert (x["dt"], x["nsub"], x["dt_law"]) == (0.001, 10, 0.002), x
    worst = max(max(e) for e in x["errs"])
    print(f"\nthe GPU float64 control step against the CPU engine's, 3 ms rows at 1 ms, worst relative (q, v, lce, a) per step: "
          + ", ".join(f"{max(e):.2e}" for e in x["errs"]) + f"; (world, substep) cells of 40 with a limit {x['nlim']}, with a contact {x['ncon']}")
    assert min(x["nlim"]) > 0 and min(x["ncon"]) > 0, x
    assert worst < 1e-6, x
