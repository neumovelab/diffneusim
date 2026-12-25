"""An imported OpenSim model on the GPU (diffneusim.model.osim; the CPU's checks are tests/test_osim.py's): the small models step as on
the CPU engine, the arm with its motors, the elbow with Thelen's muscles, and the gradient through several control steps matches central differences.

    python -m pytest tests/test_osim_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

CODE = r"""
import json
import numpy as np
import torch
import mujoco
import diffneusim as dn
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")

m = dn.Model.load(BDIR_)
from diffneusim.engine import cpu14, cpu_lib, d16_body as B   # (after the load, which names the engine build)
X = mujoco.MjModel.from_xml_path(XML_)
box = BOX_                                       # {coordinate: (lo, hi)} to draw poses from, the others near their default
follow = {X.joint(X.eq_obj1id[i]).name for i in range(X.neq)}
own = [i for i in range(X.njnt) if X.joint(i).name not in follow]
names = [X.joint(i).name for i in own]
assert m.nq == m.nv == len(own) and m.nmot == MOTORS_
rng = np.random.default_rng(5)

def poses(n, low):
    q = np.array([[rng.uniform(*box[c]) if c in box else X.key_qpos[0][i] + rng.uniform(-0.1, 0.1) for c, i in zip(names, own)] for _ in range(n)])
    if low is not None:
        q[:, names.index("pelvis_ty")] = low
    return q, rng.uniform(-1, 1, (n, m.nv))

def cuda(x, dt):
    return torch.tensor(x, dtype=dt, device="cuda")

res = {}
lib = cpu_lib.build(B.TAG, flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=B.HEADER_ROOT, headers=B.HEADERS)
N = 4
q0, v0 = poses(N, LOW_)
for prec, dt in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dt)
    dn.reset(m, d, cuda(q0, dt))
    d.v.copy_(cuda(v0, dt))
    u = torch.full((N, m.nu), 0.3, dtype=dt, device="cuda")
    c = cpu14.CpuEngine14(N, dt, CASE_, lib)
    s = [x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act)]
    motor = torch.zeros(c.E.nsub(), N, m.nv, dtype=dt)
    for name, gear in GEARS_.items():
        motor[..., names.index(name)] = 0.3 * gear
    contacts = 0
    with torch.no_grad():
        for _ in range(10):
            dn.step(m, d, u)
            o = c.control_step(*s, u[:, :m.nmus].cpu(), qfrc=motor if GEARS_ else None)
            s = [o[k] for k in ("qpos", "qvel", "warm", "lce", "a")]
            contacts = max(contacts, int(o["stats"][..., 0].max()))
    res[prec] = dict(q=float((d.q.cpu() - s[0]).abs().max()), v=float((d.v.cpu() - s[1]).abs().max() / (1 + s[1].abs().max())),
                     lce=float((d.lce.cpu() - s[3]).abs().max()), contacts=contacts)

# the gradient of a random functional of the state after H control steps in q, v, lce, act and u; the activation starts inside (0, 1):
# at 0 the engine clips it, and a central difference would see one side only
dt, H, EPS = torch.float64, 5, 1e-6
q, v = poses(1, None)
d = dn.Data(m, n=1, dtype=dt)
dn.reset(m, d, cuda(q, dt))
x0 = dict(q=cuda(q, dt), v=cuda(v, dt), lce=d.lce.clone(), act=torch.full_like(d.act, 0.2), u=torch.full((1, m.nu), 0.3, dtype=dt, device="cuda"))
w = [cuda(rng.normal(size=(1, n)) * k, dt) for n, k in ((m.nq, 1.0), (m.nv, 0.1), (m.nmus, 10.0))]

def roll(x, tape, n):
    q, v, lce, act, warm = x["q"], x["v"], x["lce"], x["act"], torch.zeros(n, m.nv, dtype=dt, device="cuda")
    mact = torch.zeros(n, m.nmot, dtype=dt, device="cuda") if m.nmot else None   # (a motor without a filter: its activation stays 0)
    for _ in range(H):
        q, v, lce, act, warm = dn.diff.step(m, tape, q, v, lce, act, x["u"], warm, mact)[:5]
    return (q * w[0]).sum(1) + (v * w[1]).sum(1) + (lce * w[2]).sum(1)

tape = dn.Tape(m, d, horizon=H)
tape.reset()
g = {k: x.clone().requires_grad_(True) for k, x in x0.items()}
roll(g, tape, 1).sum().backward()
grad = {}
for k, x in x0.items():
    n = x.shape[1]
    E = torch.eye(n, dtype=dt, device="cuda") * EPS
    xs = {a: b.repeat(4 * n, 1) for a, b in x0.items()}
    xs[k] = xs[k] + torch.cat([2 * E, E, -E, -2 * E])
    dd = dn.Data(m, n=4 * n, dtype=dt)
    tt = dn.Tape(m, dd, horizon=H)
    tt.reset()
    with torch.no_grad():
        f = roll(xs, tt, 4 * n).reshape(4, n)
    fd = (-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * EPS)
    grad[k] = float((g[k].grad[0] - fd).abs().max() / fd.abs().max())
print("RESULT " + json.dumps(dict(res, grad=grad)))
"""


@pytest.mark.parametrize("key", ["arm", "leg", "elbow"])
def test_steps_as_the_cpu_and_gradient(tmp_path, key):
    import test_osim as T
    from diffneusim.model import osim
    out = osim.compile(T.FILES[key], tmp_path / key, **T.ARGS[key])
    coordinates = out["report"]["coordinates"]
    code = CODE
    for k, v in dict(BDIR_=str(out["body_dir"]), XML_=str(out["mjcf"]), CASE_=str(out["case"]), BOX_={c: x["range"] for c, x in coordinates.items() if x["range"]},
                     GEARS_={x["joint"]: x["gear"] for x in out["law_dict"].get("motors", [])}, MOTORS_=len(out["report"]["motors"]),
                     LOW_=0.9 if key == "leg" else None).items():
        code = code.replace(k, repr(v))
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, f"{p.stdout[-2000:]}\n{p.stderr[-4000:]}"
    r = json.loads(p.stdout.split("RESULT ", 1)[1])
    print(f"{key}: {r}")
    for prec, tol in (("f64", 1e-9), ("f32", 2e-3)):
        assert r[prec]["q"] < tol and r[prec]["v"] < tol and r[prec]["lce"] < tol, (prec, r)
        assert (r[prec]["contacts"] > 0) == (key == "leg"), r
    assert max(r["grad"].values()) < 1e-5, r["grad"]
