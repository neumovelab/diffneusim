"""GPU checks of slide joints on the bodies of tests/test_slide_joints.py (S1, S2, S3), each in a fresh subprocess (one body build per
process): the device forward (dn.step, float64 and float32, three control steps with muscles, at states with velocities, contacts and
limits) against the CPU engine (the same kernels through the fiber shim), dn.transmission on the device against the CPU, and the device
backward (dn.diff.step: the adjoint's slide channel and the tangent chart's slide) in float64 against central differences per input,
and the sensors (bindings/sensor14_ext.cu: a slide's coordinate pulled back additively) on the slide bodies and the bodies below
them: the float64 kernels' VJP against central differences of their forward. The sensors run on S1 and S3 only: their tables read the
world's floor plane (diffneusim/sensors.py, floor_plane), and S2 has no floor. Each section prints its numbers as it finishes (a
PART line), so a later failure leaves the earlier numbers in the output. The tolerances are tests/test_ball_tables_gpu.py's and
tests/test_sensors_gpu.py's. The forward and the backward run once with the default muscle stage and once with the model option
lane_world (the sensors, which no muscle stage touches, with the default only).

    python -m pytest tests/test_slide_joints_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

PROBE = """
import json, pathlib, numpy as np, torch, diffneusim as dn

bdir = pathlib.Path({bdir!r})
m = dn.Model.load(pathlib.Path({model!r}))   # first: it names the body build (D16_BODY) that the imports below read
import test_slide_joints as T
from diffneusim.engine import cpu14, cpu_lib, d16_body as B, engine14 as E
assert E.LANE_WORLD == m.lane_world == {lane_world!r}
L = json.loads(m.law_path.read_text())
qs, vs = np.array({qs!r}), np.array({vs!r})
N = len(qs)
lib = cpu_lib.build(B.TAG, flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=B.HEADER_ROOT, headers=B.HEADERS)
res = {{}}
for name, dt in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dt)
    dn.reset(m, d, torch.tensor(qs, dtype=dt, device="cuda"))
    d.v.copy_(torch.tensor(vs, dtype=dt, device="cuda"))
    u = torch.full((N, m.nmus), 0.2, dtype=dt, device="cuda")
    c = cpu14.CpuEngine14(N, dt, str(bdir / "case"), lib)
    cq, cv, cw, cl, ca = (x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act))
    with torch.no_grad():
        for _ in range(3):
            dn.step(m, d, u)
            o = c.control_step(cq, cv, cw, cl, ca, u.cpu())
            cq, cv, cw, cl, ca = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
    Lg, Rg = dn.transmission(m, d.q)
    Lc, Rc = dn.transmission(m, d.q.cpu())
    res[name] = dict(dq=float((d.q.cpu() - cq).abs().max()), dv=float((d.v.cpu() - cv).abs().max()), dlce=float((d.lce.cpu() - cl).abs().max()),
                     tx_dl=float((Lg.cpu() - Lc).abs().max()), tx_dr=float((Rg.cpu() - Rc).abs().max()))
print("PART forward " + json.dumps(res), flush=True)
# the backward in float64 against central differences (q in the tangent chart, v, u)
d = dn.Data(m, n=1, dtype=torch.float64)
q0 = torch.tensor(qs[:1], dtype=torch.float64, device="cuda")
dn.reset(m, d, q0)
v0 = torch.tensor(vs[:1], dtype=torch.float64, device="cuda")
l0, a0 = d.lce.clone(), d.act.clone()
w0 = torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
u0 = torch.full((1, m.nmus), 0.25, dtype=torch.float64, device="cuda")
rng = np.random.default_rng(778)
wq, wv, wl = (torch.tensor(rng.normal(size=(1, k)), dtype=torch.float64, device="cuda") for k in (m.nq, m.nv, m.nmus))
tape = dn.Tape(m, d, horizon=1)
tape.reset()
qg, vg, lg, ag, ug = (x.clone().requires_grad_(True) for x in (q0, v0, l0, a0, u0))
qo, vo, lo, ao, _ = dn.diff.step(m, tape, qg, vg, lg, ag, ug, w0)
((qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum()).backward()
gq, gv, gu = qg.grad[0].cpu().numpy(), vg.grad[0].cpu().numpy(), ug.grad[0].cpu().numpy()

def loss(qq, vv, uu):
    with torch.no_grad():
        tape.reset()
        q1, v1, l1, _, _ = dn.diff.step(m, tape, qq, vv, l0, a0, uu, w0)
        return float((q1 * wq).sum() + (v1 * wv).sum() + (l1 * wl).sum())

eps = 1e-6
fq, tq, fv, fu = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nmus)
for j in range(m.nv):
    dd = np.zeros(m.nv); dd[j] = eps
    qp, qm = T._perturb_q(L, qs[0], dd), T._perturb_q(L, qs[0], -dd)
    fq[j] = (loss(torch.tensor(qp[None], dtype=torch.float64, device="cuda"), v0, u0)
             - loss(torch.tensor(qm[None], dtype=torch.float64, device="cuda"), v0, u0)) / (2 * eps)
    tq[j] = float(np.dot(gq, (qp - qm) / (2 * eps)))
    dv = torch.zeros_like(v0); dv[0, j] = eps
    fv[j] = (loss(q0, v0 + dv, u0) - loss(q0, v0 - dv, u0)) / (2 * eps)
for j in range(m.nmus):
    du = torch.zeros_like(u0); du[0, j] = eps
    fu[j] = (loss(q0, v0, u0 + du) - loss(q0, v0, u0 - du)) / (2 * eps)
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
res.update(adj_eq=rel(tq, fq), adj_ev=rel(gv, fv), adj_eu=rel(gu, fu))
print("PART adjoint " + json.dumps(dict(adj_eq=res["adj_eq"], adj_ev=res["adj_ev"], adj_eu=res["adj_eu"])), flush=True)
"""

SENSE = """
# the sensors in float64: the VJP against central differences of the forward (tests/data/sensors.py's fd), along random directions
# (quaternions moved along their sphere's tangent) and along each slide's own coordinate
from diffneusim.engine.step14 import Chart14
from diffneusim.sensors import Sensors
ms = dn.Model.load(pathlib.Path({smodel!r}))
S = Sensors(ms, torch.float64, "cuda")
Q, Vv = torch.tensor(qs, dtype=torch.float64, device="cuda"), torch.tensor(vs, dtype=torch.float64, device="cuda")
fwd = lambda q, v: S.forward(q.contiguous(), v.contiguous(), torch.empty(q.shape[0], ms.nsensordata, dtype=torch.float64, device="cuda"))
g = torch.tensor(rng.normal(size=(N, ms.nsensordata)), dtype=torch.float64, device="cuda")
gk_q, gk_v = S.backward(Q, Vv, g, torch.zeros_like(Q), torch.zeros_like(Vv))
C = Chart14(L)
sq = [b["qadr"] for b in L["bodies"] if b["jtype"] == "slide"]
fd, fd_slide = [], []
for w in range(N):
    dirs = []
    for _ in range(4):
        dq = torch.tensor(rng.normal(size=(1, ms.nq)), dtype=torch.float64, device="cuda")
        for qa_, _ in C.quats:
            qq = Q[w:w + 1, qa_:qa_ + 4]
            dq[:, qa_:qa_ + 4] -= (dq[:, qa_:qa_ + 4] * qq).sum(1, keepdim=True) * qq
        dirs.append((dq, torch.tensor(rng.normal(size=(1, ms.nv)), dtype=torch.float64, device="cuda"), fd))
    for a in sq:
        dq = torch.zeros(1, ms.nq, dtype=torch.float64, device="cuda")
        dq[0, a] = 1.0
        dirs.append((dq, torch.zeros(1, ms.nv, dtype=torch.float64, device="cuda"), fd_slide))
    for dq, dv, out in dirs:
        fp = fwd(Q[w:w + 1] + eps * dq, Vv[w:w + 1] + eps * dv)
        fm = fwd(Q[w:w + 1] - eps * dq, Vv[w:w + 1] - eps * dv)
        num = float(((fp - fm) / (2 * eps) * g[w:w + 1]).sum())
        ana = float((gk_q[w:w + 1] * dq).sum() + (gk_v[w:w + 1] * dv).sum())
        out.append(abs(num - ana) / max(abs(ana), 1e-12))
res.update(sens_fd=max(fd), sens_fd_slide=max(fd_slide), sens_dirs=len(fd), sens_slide_dirs=len(fd_slide),
           sens_slide_grad=float(gk_q[:, sq].abs().min()))
print("PART sensors " + json.dumps({{k: v for k, v in res.items() if k.startswith("sens_")}}), flush=True)
"""

# the sensed bodies (the slide bodies and the bodies below them) of the bodies with a floor: S2 has none, and the sensors' tables read it
SENSED = {"S1": ("slider", "tip"), "S3": ("piston",)}


@pytest.mark.parametrize("lane_world", (False, True))
@pytest.mark.parametrize("name", ["S1", "S2", "S3"])
def test_gpu_slides(tmp_path, name, lane_world):
    pytest.importorskip("mujoco")
    import test_slide_joints as T
    B = T.build_body(tmp_path / name, name)
    st = T._states(B, 2, 41, low=True) + T._states(B, 2, 42)
    from diffneusim.model import read_model
    from diffneusim.objects import write_model
    model = pathlib.Path(B["c"]["model"])
    if lane_world:
        model.write_text(json.dumps(dict(read_model(model), option={"lane_world": True})))
    sensed = name in SENSED and not lane_world
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    code = PROBE.format(bdir=str(B["c"]["body_dir"]), model=str(model), lane_world=lane_world, qs=[q.tolist() for q, _ in st],
                        vs=[v.tolist() for _, v in st])
    if sensed:
        sensor = [dict(type=t, objtype="xbody", objname=b) for b in SENSED[name] for t in ("framepos", "framelinvel")]
        smodel = write_model(model.with_name(model.stem + "_sensors.dnmodel"), str(model), sensor=sensor)
        code += SENSE.format(smodel=str(smodel))
    code += 'print("RESULT " + json.dumps(res))\n'
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] {name} lane_world {lane_world} {line[5:]}")
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.loads(r.stdout.split("RESULT ", 1)[1])
    print(f"[gpu] {name} lane_world {lane_world}: {res}")
    assert res["f64"]["dq"] < 1e-12 and res["f64"]["dv"] < 1e-11 and res["f64"]["dlce"] < 1e-12, res
    assert res["f32"]["dq"] < 1e-5 and res["f32"]["dv"] < 1e-4 and res["f32"]["dlce"] < 1e-5, res
    assert res["f64"]["tx_dl"] < 1e-13 and res["f64"]["tx_dr"] < 1e-13, res
    assert res["f32"]["tx_dl"] < 1e-5 and res["f32"]["tx_dr"] < 1e-5, res
    assert res["adj_eq"] < 1e-5 and res["adj_ev"] < 1e-5 and res["adj_eu"] < 1e-5, res
    if not sensed:
        return
    assert res["sens_dirs"] >= 8 and res["sens_fd"] < 1e-6, res
    assert res["sens_slide_dirs"] >= 4 and res["sens_fd_slide"] < 1e-6 and res["sens_slide_grad"] > 0, res
