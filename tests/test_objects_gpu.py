"""Free objects on the GPU path (docs/free-objects.md): the objects' kernels (bindings/objects14_ext.cu, core/soft/x14/obj14.h)
through the API, a sphere with its floor pair bouncing and a box with none flying, beside M356C.
  - the body's state and gradients bit for bit those of the same body without objects
  - the objects against the CPU reference (law14.h objects_substep, tests/test_objects_floor.py's MuJoCo-checked law): float64 to
    rounding, float32 within 1e-4 (relative)
  - the objects' gradients through diff.step (float64) against central differences of the CPU reference
  - the per-world mask

    python -m pytest tests/test_objects_gpu.py -q -s      (skips without CUDA)
"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

N, STEPS = 4, 30
INIT = {"sphere0": dict(pos=[0.5, 0.0, 0.3], linvel=[3.0, 0.5, -2.0], angvel=[2.0, 25.0, -1.0]),
        "box": dict(pos=[-1.0, 0.5, 2.0], quat=[0.9238795325112867, 0.0, 0.3826834323650898, 0.0], linvel=[0.0, 0.0, 4.0],
                    angvel=[0.05, 8.0, 0.05])}


def setup(dtype):
    import tempfile
    import diffneusim as dn
    from diffneusim.objects import Object, write_model
    objs = [Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell"), Object.box("box", half=(0.2, 0.15, 0.1), mass=4.0)]
    m0 = dn.Model.load("M356C-SRC")
    # the object on its floor pair (MuJoCo's pair defaults); the box has no pair and flies
    path = write_model(pathlib.Path(tempfile.mkdtemp()) / "sphere_box.dnmodel", "M356C-SRC", objs, [dict(object="sphere0", with_="floor", law="soft")])
    m1 = dn.Model.load(path)
    q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda")
    q0 = q0.expand(N, -1).contiguous()
    a0 = torch.full((N, m0.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    d0, d1 = dn.Data(m0, n=N, dtype=dtype), dn.Data(m1, n=N, dtype=dtype)
    dn.reset(m0, d0, q0, act=a0)
    dn.reset(m1, d1, q0, act=a0, objects=INIT)
    return dn, m0, m1, d0, d1


def reference(m1, q, v, w, nsub, active=None):
    """the CPU reference's objects from (q, v, warm) [n, nq / nv] over nsub substeps, per world (float64)"""
    from diffneusim.engine.soft14 import Soft14
    s = Soft14()
    s.set_objects(m1.objects)
    out = []
    for i in range(q.shape[0]):
        qi, vi, wi = (x[i].double().cpu().numpy() for x in (q, v, w))
        for _ in range(nsub):
            qi, vi, wi, _ = s.substep(qi, vi, wi, active=None if active is None else active[i].cpu().numpy().astype(np.uint8))
        out.append((qi[m1.nq_body:], vi[m1.nv_body:]))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_step_body_bits_and_objects(dtype):
    dn, m0, m1, d0, d1 = setup(dtype)
    qs, vs, ws = d1.q.clone(), d1.v.clone(), d1.warm.clone()
    u = torch.full((N, m0.nmus), 0.1, dtype=dtype, device="cuda")
    for _ in range(STEPS):
        dn.step(m0, d0, u)
        dn.step(m1, d1, u)
    for a, b in ((d0.q, d1.q[:, :m0.nq]), (d0.v, d1.v[:, :m0.nv]), (d0.warm, d1.warm[:, :m0.nv]), (d0.lce, d1.lce), (d0.act, d1.act)):
        assert torch.equal(a, b), "the body's state differs with objects beside it"
    # the objects against the CPU reference over the same substeps (the body's part of the reference is not compared: it runs in
    # double on the CPU while the GPU body ran in this dtype)
    qr, vr = reference(m1, qs, vs, ws, STEPS * m1.nsub)
    q1, v1 = d1.q[:, m1.nq_body:].double().cpu().numpy(), d1.v[:, m1.nv_body:].double().cpu().numpy()
    eq = np.abs(q1 - qr).max() / max(1.0, np.abs(qr).max())
    ev = np.abs(v1 - vr).max() / max(1.0, np.abs(vr).max())
    z_min = float(q1[:, 2].min())
    print(f"{dtype}: objects on the GPU against the CPU reference, {STEPS} control steps: q {eq:.2e}, v {ev:.2e}; object z {z_min:.4f} m")
    assert (eq < 1e-12 and ev < 1e-12) if dtype == torch.float64 else (eq < 1e-4 and ev < 1e-4), (eq, ev)
    assert int(d1.object_nonconv.sum()) == 0, "an object's Newton solve ended without a stopping test"


def test_mask_freezes_an_object():
    dn, m0, m1, d0, d1 = setup(torch.float32)
    act = torch.ones(N, 2, dtype=torch.bool, device="cuda")
    act[1, 0] = False
    dn.reset(m1, d1, d1.q[:, :m1.nq_body], act=d1.act, lce=d1.lce, objects=INIT, object_active=act)
    o = m1.object("sphere0")
    before = d1.q[1, o["qadr"]:o["qadr"] + 7].clone(), d1.v[1, o["dadr"]:o["dadr"] + 6].clone()
    dn.step(m1, d1, torch.full((N, m1.nmus), 0.1, device="cuda"))
    assert torch.equal(d1.q[1, o["qadr"]:o["qadr"] + 7], before[0]) and torch.equal(d1.v[1, o["dadr"]:o["dadr"] + 6], before[1])
    assert not torch.equal(d1.q[0, o["qadr"]:o["qadr"] + 7], before[0])


def test_diff_step_gradients():
    """float64: the body's gradients bit for bit those without objects; the objects' (pose and velocity, the object in contact over the
    window) against central differences of the CPU reference"""
    dn, m0, m1, d0, d1 = setup(torch.float64)
    u0 = torch.full((N, m0.nmus), 0.1, dtype=torch.float64, device="cuda")
    for _ in range(8):   # bring the object to the floor (it touches it from about 0.08 s)
        dn.step(m0, d0, u0)
        dn.step(m1, d1, u0)
    t0, t1 = dn.Tape(m0, d0, horizon=4), dn.Tape(m1, d1, horizon=4)
    rng = np.random.default_rng(0)
    cb = torch.tensor(rng.standard_normal((N, m0.nq)), dtype=torch.float64, device="cuda")
    cq = torch.tensor(rng.standard_normal((N, 14)), dtype=torch.float64, device="cuda")
    cv = torch.tensor(rng.standard_normal((N, 12)), dtype=torch.float64, device="cuda")
    grads = []
    for m, d, t in ((m0, d0, t0), (m1, d1, t1)):
        t.reset()
        u = u0.clone().requires_grad_(True)
        q = d.q.clone().requires_grad_(True)
        v = d.v.clone().requires_grad_(True)
        x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
        for _ in range(3):
            x = dn.diff.step(m, t, x[0], x[1], x[2], x[3], u, x[4])
        loss = (x[0][:, :m0.nq] * cb).sum()
        if m.objects:
            loss = loss + (x[0][:, m0.nq:] * cq).sum() + (x[1][:, m0.nv:] * cv).sum()
        grads.append(torch.autograd.grad(loss, (u, q, v)))
        t.reset()
    assert torch.equal(grads[0][0], grads[1][0]), "the excitation's gradient differs with objects beside the body"
    assert torch.equal(grads[0][1], grads[1][1][:, :m0.nq]), "the body pose's gradient differs with objects beside the body"
    # the objects' gradient against central differences of the CPU reference (3 control steps = 15 substeps), world 0
    from diffneusim.engine.soft14 import Soft14
    s = Soft14()
    s.set_objects(m1.objects)
    q0, v0, w0 = (x[0].double().cpu().numpy() for x in (d1.q, d1.v, d1.warm))

    def f(qq, vv):
        qi, vi, wi = qq.copy(), vv.copy(), w0.copy()
        for _ in range(15):
            qi, vi, wi, _ = s.substep(qi, vi, wi)
        return float(qi[m1.nq_body:] @ cq[0].cpu().numpy() + vi[m1.nv_body:] @ cv[0].cpu().numpy())
    gq_gpu = grads[1][1][0, m1.nq_body:].cpu().numpy()
    gv_gpu = grads[1][2][0, m1.nv_body:].cpu().numpy()
    eps = 1e-6
    fd_q, fd_v = np.zeros(14), np.zeros(12)
    for j in range(14):
        e = np.zeros(m1.nq)
        e[m1.nq_body + j] = eps
        fd_q[j] = (f(q0 + e, v0) - f(q0 - e, v0)) / (2 * eps)
    for j in range(12):
        e = np.zeros(m1.nv)
        e[m1.nv_body + j] = eps
        fd_v[j] = (f(q0, v0 + e) - f(q0, v0 - e)) / (2 * eps)
    eq = np.abs(gq_gpu - fd_q).max() / max(1.0, np.abs(fd_q).max())
    ev = np.abs(gv_gpu - fd_v).max() / max(1.0, np.abs(fd_v).max())
    print(f"objects' gradient through diff.step (float64) against central differences of the CPU reference: q {eq:.2e}, v {ev:.2e}; "
          f"object z {q0[m1.nq_body + 2]:.4f} m")
    assert eq < 1e-6 and ev < 1e-6, (eq, ev)
