"""The impact law and the elliptic cone on the GPU for objects solved on their own (bindings/objects14_ext.cu, core/soft/x14/obj14.h), through the API and a model file: a sphere with an impact-law floor pair (round values in
MuJoCo's direct form, round impact values) dropped and thrown so that it bounces, and a sphere with a soft elliptic floor pair rolling.
  - the body's state bit for bit that of the same body without objects
  - the spheres against the CPU reference (core/soft/x14/law14.h: impact_phase, newton.h's cone): float64 to rounding, float32 within 1e-4
  - the spheres' gradients through diff.step (float64, 3 chained control steps across impacts and rolling contact) against central
    differences of the CPU reference

    python -m pytest tests/test_objects_impact_gpu.py -q -s      (skips without CUDA)
"""
import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

N = 4
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))
ELL = dict(law="soft", cone="elliptic", friction=0.7, solref=[0.02, 1.0], solreffriction=[0.004, 1.0])
# per world: the impact-law sphere (dropped from 0.21 m, thrown down at 4 m/s from 0.85 m, thrown fast and flat from 0.47 m, at rest) and the
# elliptic sphere rolling in; the heights put the first three's first impact inside the gradient test's window (control steps 14-16)
INIT_F3 = [dict(pos=[0.5, 0.0, 0.21]), dict(pos=[0.5, 0.0, 0.85], linvel=[2.0, 0.5, -4.0], angvel=[0.0, 20.0, 0.0]),
           dict(pos=[0.5, 0.0, 0.47], linvel=[8.0, 0.0, -1.5], angvel=[0.0, -10.0, 0.0]), dict(pos=[0.5, 0.0, 0.1])]
INIT_ELL = dict(pos=[-1.0, 0.5, 0.1], linvel=[3.0, 1.0, 0.0], angvel=[0.0, 5.0, 0.0])


def model_file():
    from diffneusim.objects import Object, write_model
    s0, roll = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell"), Object.sphere("roll", radius=0.1, mass=1.0, inertia="shell")
    path = pathlib.Path(tempfile.mkdtemp()) / "impact.dnmodel"
    return write_model(path, "M356C-SRC", [s0, roll], [dict(object="sphere0", with_="floor", **IMPACT), dict(object="roll", with_="floor", **ELL)])


def setup(dtype):
    import diffneusim as dn
    m0, m1 = dn.Model.load("M356C-SRC"), dn.Model.load(model_file())
    q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m0.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    d0, d1 = dn.Data(m0, n=N, dtype=dtype), dn.Data(m1, n=N, dtype=dtype)
    dn.reset(m0, d0, q0, act=a0)
    init = {"sphere0": {k: torch.tensor([w.get(k, z) for w in INIT_F3], dtype=dtype, device="cuda")
                     for k, z in (("pos", [0.0] * 3), ("linvel", [0.0] * 3), ("angvel", [0.0] * 3))},
            "roll": INIT_ELL}
    dn.reset(m1, d1, q0, act=a0, objects=init)
    return dn, m0, m1, d0, d1


def reference(m1, q, v, w, nsub):
    """the CPU reference's objects from (q, v, warm) [n, nq / nv] over nsub substeps, per world (float64)"""
    from diffneusim.engine.soft14 import Soft14
    s = Soft14()
    s.set_objects(m1.objects)
    out = []
    for i in range(q.shape[0]):
        qi, vi, wi = (x[i].double().cpu().numpy() for x in (q, v, w))
        for _ in range(nsub):
            qi, vi, wi, _ = s.substep(qi, vi, wi)
        out.append((qi[m1.nq_body:], vi[m1.nv_body:]))
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_step_body_bits_and_spheres(dtype):
    dn, m0, m1, d0, d1 = setup(dtype)
    qs, vs, ws = d1.q.clone(), d1.v.clone(), d1.warm.clone()
    u = torch.full((N, m0.nmus), 0.1, dtype=dtype, device="cuda")
    steps = 40
    for _ in range(steps):
        dn.step(m0, d0, u)
        dn.step(m1, d1, u)
    for a, b in ((d0.q, d1.q[:, :m0.nq]), (d0.v, d1.v[:, :m0.nv]), (d0.warm, d1.warm[:, :m0.nv]), (d0.lce, d1.lce), (d0.act, d1.act)):
        assert torch.equal(a, b), "the body's state differs with spheres beside it"
    qr, vr = reference(m1, qs, vs, ws, steps * m1.nsub)
    q1, v1 = d1.q[:, m1.nq_body:].double().cpu().numpy(), d1.v[:, m1.nv_body:].double().cpu().numpy()
    eq = np.abs(q1 - qr).max() / max(1.0, np.abs(qr).max())
    ev = np.abs(v1 - vr).max() / max(1.0, np.abs(vr).max())
    print(f"{dtype}: the spheres on the GPU against the CPU reference, {steps} control steps: q {eq:.2e}, v {ev:.2e}")
    assert (eq < 1e-12 and ev < 1e-12) if dtype == torch.float64 else (eq < 1e-4 and ev < 1e-4), (eq, ev)
    assert int(d1.object_nonconv.sum()) == 0, "a sphere's solve or impulse ended without a stopping test"


def test_diff_step_gradients_across_impacts():
    """float64: the spheres' gradients (pose and velocity) over 3 chained control steps, the impact-law sphere impacting in some worlds and the
    elliptic sphere rolling, against central differences of the CPU reference; the body's gradients bit for bit those without spheres"""
    dn, m0, m1, d0, d1 = setup(torch.float64)
    u0 = torch.full((N, m0.nmus), 0.1, dtype=torch.float64, device="cuda")
    for _ in range(14):   # the window: substeps 70-84, where the CPU reference fires worlds 0-2's first impacts (substeps 75, 79, 81)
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
        got = torch.autograd.grad(loss, (u, q, v))
        grads.append(tuple(g.clone() for g in got))   # every returned tensor copied at once
        t.reset()
    ptr = [g.untyped_storage().data_ptr() for gs in grads for g in gs]
    assert len(set(ptr)) == len(ptr), "two arms' gradients share storage"
    assert torch.equal(grads[0][0], grads[1][0]), "the excitation's gradient differs with spheres beside the body"
    assert torch.equal(grads[0][1], grads[1][1][:, :m0.nq]), "the body pose's gradient differs with spheres beside the body"
    from diffneusim.engine.soft14 import Soft14
    s = Soft14()
    s.set_objects(m1.objects)
    qa, va, wa = (x.double().cpu().numpy() for x in (d1.q, d1.v, d1.warm))
    assert m1.object("sphere0")["qadr"] == m1.nq_body and m1.object("roll")["dadr"] == m1.nv_body + 6   # the slices below
    worst, fires = 0.0, []
    for wi in range(N):
        fired = sum(s.impact(*_ref_state(s, m1, qa[wi], va[wi], wa[wi], k))[1] for k in range(15))

        def f(qq, vv, wi=wi):
            qi, vi, ww = qq.copy(), vv.copy(), wa[wi].copy()
            for _ in range(15):
                qi, vi, ww, _ = s.substep(qi, vi, ww)
            return float(qi[m1.nq_body:] @ cq[wi].cpu().numpy() + vi[m1.nv_body:] @ cv[wi].cpu().numpy())
        gq, gv = grads[1][1][wi, m1.nq_body:].cpu().numpy(), grads[1][2][wi, m1.nv_body:].cpu().numpy()
        # central differences Richardson-extrapolated over the steps 2 eps and eps: the resting sphere's impedance curves sharply at its
        # 0.08 mm overlap, where a plain central difference at 1e-6 carries a 6e-6 truncation error in the height (falling as eps^2)
        eps = 1e-6

        def cd(dq, dv):
            d = [(f(qa[wi] + h * dq, va[wi] + h * dv) - f(qa[wi] - h * dq, va[wi] - h * dv)) / (2 * h) for h in (2 * eps, eps)]
            return (4.0 * d[1] - d[0]) / 3.0
        fd_q, fd_v = np.zeros(14), np.zeros(12)
        for j in range(14):
            e = np.zeros(m1.nq)
            e[m1.nq_body + j] = 1.0
            fd_q[j] = cd(e, np.zeros(m1.nv))
        for j in range(12):
            e = np.zeros(m1.nv)
            e[m1.nv_body + j] = 1.0
            fd_v[j] = cd(np.zeros(m1.nq), e)
        # the quaternion entries: the GPU's cotangent is tangent to the unit sphere (objects14_gpu's chart in); compare in it
        for b0 in (3, 10):
            qn = qa[wi][m1.nq_body + b0:m1.nq_body + b0 + 4]
            for arr in (fd_q,):
                arr[b0:b0 + 4] -= qn * (qn @ arr[b0:b0 + 4])
        rel = lambda g, fd: np.abs(g - fd).max() / max(1.0, np.abs(fd).max())  # noqa: E731
        e3, el = (max(rel(gq[i:i + 7], fd_q[i:i + 7]), rel(gv[j:j + 6], fd_v[j:j + 6])) for i, j in ((0, 0), (7, 6)))   # impact / elliptic
        err = max(e3, el)
        print(f"world {wi}: {fired} impacts in the window; gradients against central differences: the impact-law sphere {e3:.2e}, "
              f"the elliptic sphere {el:.2e}")
        worst = max(worst, err)
        fires.append(fired)
    # a window without impacts compares only free flight and resting contact (this test's window once held none)
    assert all(f >= 1 for f in fires[:3]) and fires[3] == 0, f"impacts per world in the window: {fires}"
    assert worst < 1e-7, worst


def _ref_state(s, m1, q, v, w, k):
    """the CPU reference's state after k substeps from (q, v, w) (for counting the impacts)"""
    for _ in range(k):
        q, v, w, _ = s.substep(q, v, w)
    return q, v
