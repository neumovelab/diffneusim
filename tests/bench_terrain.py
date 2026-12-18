"""Engine throughput with and without terrain boxes (diffneusim.model.terrain): control steps per second for n worlds, float32,
untaped (rollout) and taped forward + backward over an H-step window (the SAPO training pattern), the worlds standing on the floor
(on a terrain build, 1 m before its first box: its box pairs present, none touching) or on the first box's top.

    python tests/bench_terrain.py BODY[:FLOOR] [n] [placement: floor|tread] [H]
    python tests/bench_terrain.py M356C-SRC 1024 floor 32           # the base body (its kernels without the box code)
    python tests/bench_terrain.py M356C-SRC:stairs 1024 tread 32    # the example staircase, on its first step
One build per process (the engine extension holds one body); run each case twice, the run-to-run spread is about 2%.
"""
import json
import sys
import time

import numpy as np
import torch

import pathlib  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # this checkout's package, not an installed one
import diffneusim as dn  # noqa: E402

body = sys.argv[1] if len(sys.argv) > 1 else "M356C-SRC"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
placement = sys.argv[3] if len(sys.argv) > 3 else "floor"
H = int(sys.argv[4]) if len(sys.argv) > 4 else 32
base, _, floor = body.partition(":")
if floor:   # a terrain floor is a model option: a copy of the body's model file with option floor
    import tempfile
    from diffneusim.model import write_model
    m = dn.Model.load(write_model(pathlib.Path(tempfile.mkdtemp()) / f"{base}_{floor}.dnmodel", base, {"floor": floor}))
else:
    m = dn.Model.load(base)
from diffneusim.engine import d16_body as B  # noqa: E402

law = json.load(open(B.LAW))
qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
Q = np.tile(qk, (n, 1))
if placement == "tread":
    b0 = law["terrain"]["boxes"][0]
    Q[:, 0] += b0["center"][0]
    Q[:, 2] += b0["center"][2] + b0["half_size"][2]
elif "terrain" in law:   # on the floor 1 m before the staircase's first box (clear of it: the boxes' pairs present, none touching)
    x0 = min(b["center"][0] - b["half_size"][0] for b in law["terrain"]["boxes"])
    Q[:, 0] += x0 - 1.0 - Q[:, 0]
f32 = torch.float32
d = dn.Data(m, n=n, dtype=f32)
dn.reset(m, d, torch.tensor(Q, dtype=f32, device="cuda"))
u = torch.full((n, m.nmus), 0.15, dtype=f32, device="cuda")
for _ in range(5):
    dn.step(m, d, u)
S0 = [x.clone() for x in (d.q, d.v, d.warm, d.lce, d.act)]


def rollout(k):
    q, v, w, l, a = (x.clone() for x in S0)
    for _ in range(k):
        o = d.engine.control_step(q, v, w, l, a, u)
        q, v, w, l, a = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
    return q


def taped():
    tape = dn.Tape(m, d, horizon=H)
    uu = u.clone().requires_grad_()
    q, v, w, l, a = (x.clone() for x in S0)
    for _ in range(H):
        q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, uu, w)
    q[:, 2].sum().backward()


rollout(10); torch.cuda.synchronize()
reps = 3
t0 = time.time()
for _ in range(reps):
    rollout(H)
torch.cuda.synchronize()
fwd = reps * H * n / (time.time() - t0)
taped(); torch.cuda.synchronize()
t0 = time.time()
for _ in range(reps):
    taped()
torch.cuda.synchronize()
bwd = reps * H * n / (time.time() - t0)
print(json.dumps(dict(body=body, build=m.build, pairs=len(law["pairs"]), n=n, placement=placement, H=H,
                      rollout_ctrl_steps_per_s=round(fwd), taped_fwd_bwd_ctrl_steps_per_s=round(bwd),
                      gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))))
