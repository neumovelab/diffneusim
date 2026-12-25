"""The elliptic cone in the coupled solve on the GPU (core/soft/gpu/objx14.cuh's cones in
l3.cuh's solve, their final zones in the record, and the adjoint's elliptic rows, x14adj/rows14_adj.h r14_obj_contact and obj14_adj.h
obj_adj_own), through the API and a model file: M356C with a sphere whose floor pair and body pairs are soft and elliptic (the impact law's soft
law at round values: MuJoCo's direct solref and solreffriction).
  - one control step from tests/test_objects_body.py's 40 coupled placements against the CPU reference (law14.h build_island with
    newton.h's cone): float64 where every solve stopped on a test, float32 within 1e-3
  - diff.step's gradient (float64) along random directions in the body's and the sphere's velocities and the sphere's position,
    against central differences of the engine's own forward, over one control step and over three chained ones, on the worlds whose
    Newton solves stopped on a test in every substep (a capped solve's a* is off the optimum; reported, not asserted)

    python -m pytest tests/test_objects_ell_gpu.py -q -s      (needs a CUDA GPU and mujoco 3.16.0 for the placements)
"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
pytest.importorskip("mujoco")

ELL = dict(law="soft", cone="elliptic", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0], margin=0.002)


@pytest.fixture(scope="module")
def placements():
    import test_objects_body as TB
    from test_objects_coupled_gpu import within_capacity   # (the engine's hand support capacity: an arm contact is held, reported)
    s, L, lay, m, G = TB.build()
    return TB, s, L, within_capacity(model(), list(TB.placements(s, L, m, G)))


def model():
    """M356C with the sphere, its floor pair and its pairs with every body geom, all soft and elliptic (ELL), as a model file"""
    import tempfile
    import diffneusim as dn
    import test_objects_body as TB
    from diffneusim.objects import write_model
    path = pathlib.Path(tempfile.mkdtemp()) / "sphere_ell.dnmodel"
    return dn.Model.load(write_model(path, "M356C-SRC", [TB.SPHERE], [dict(object="sphere0", with_="floor", **ELL),
                                                                     dict(object="sphere0", with_="body", **ELL)]))


def reference(TB, s, L):
    """the CPU reference with the model's objects and pairs"""
    from diffneusim.objects import from_model, layout_model
    o, _, pp = from_model({"objects": [TB.SPHERE.declaration()],
                           "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **ELL),
                                            dict(object="sphere0", **{"with": "body"}, **ELL)]}, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    return s


def obj_of(d, qq, vv, n, nqb, nvb, warm):
    return dict(q=qq[:, nqb:].reshape(n, 1, 7).contiguous(), v=vv[:, nvb:].reshape(n, 1, 6).contiguous(),
                warm=warm[:, nvb:].reshape(n, 1, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
                geoms=d.object_geoms)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coupled_elliptic_steps_against_reference(placements, dtype):
    import diffneusim as dn
    TB, s, L, P = placements
    s = reference(TB, s, L)
    m = model()
    n = len(P)
    d = dn.Data(m, n=n, dtype=dtype)
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=dtype, device="cuda")
    w = torch.zeros_like(v)
    obj = obj_of(d, q, v, n, nqb, nvb, w)
    u = torch.zeros(n, m.nmus, dtype=dtype, device="cuda")
    o = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(), d.lce, d.act, u, parts=14, obj=obj)
    torch.cuda.synchronize()
    qe = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1).double().cpu().numpy()
    ve = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).double().cpu().numpy()
    cpl = o["coupled"].cpu().numpy()
    capped_e = (o["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    worst, nconv = 0.0, 0
    for i, (qi, vi, gt) in enumerate(P):
        a, capped = (qi, vi, np.zeros_like(vi)), False
        for _ in range(m.nsub):
            *a, st = s.substep(*a)
            capped = capped or int(st[5]) != 0
        if capped or capped_e[i]:
            continue
        nconv += 1
        worst = max(worst, np.abs(qe[i] - a[0]).max(), np.abs(ve[i] - a[1]).max() / max(1.0, np.abs(a[1]).max()))
    print(f"\n{dtype}: coupled elliptic substeps {int((cpl != 0).sum())} of {cpl.size}; GPU vs the CPU reference after {m.nsub} substeps "
          f"where every solve stopped on a test ({nconv} of {n}): {worst:.2e}")
    assert int((cpl[0] != 0).sum()) == n, "every placement couples at its first substep"
    assert nconv >= 8
    assert worst < (1e-8 if dtype == torch.float64 else 1e-3), worst


def coupled_data(dn, m, P, dtype):
    n = len(P)
    d = dn.Data(m, n=n, dtype=dtype)
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=dtype, device="cuda")
    nqb, nvb = m.nq_body, m.nv_body
    a0 = torch.full((n, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    dn.reset(m, d, q[:, :nqb], act=a0, objects={"sphere0": dict(pos=q[:, nqb:nqb + 3], quat=q[:, nqb + 3:nqb + 7], linvel=v[:, nvb:nvb + 3],
                                                             angvel=v[:, nvb + 3:nvb + 6])})
    d.v[:, :nvb] = v[:, :nvb]
    return d


@pytest.mark.parametrize("steps", [1, 3])
def test_diff_step_gradients_coupled_elliptic(placements, steps):
    """float64: the adjoint's directional derivative over `steps` chained control steps against central differences of the engine's
    own forward, on the worlds whose Newton solves stopped on a test in every substep"""
    import diffneusim as dn
    TB, s, L, P = placements
    m = model()
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(5)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    tape = dn.Tape(m, d, horizon=steps)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
    for _ in range(steps):
        x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
    loss = (x[0] * cq).sum() + (x[1] * cv).sum()
    gq, gv = torch.autograd.grad(loss, (q, v))
    tape.reset()   # (refuses a window the adjoint flagged)

    def f(qq, vv):   # the loss per world after `steps` control steps of the engine's forward, and whether a solve was capped
        lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
        capped = torch.zeros(n, dtype=torch.bool, device="cuda")
        for _ in range(steps):
            obj = obj_of(d, qq, vv, n, nqb, nvb, warm)
            o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(), lce, act, u, obj=obj)
            # (every output copied at once: the engine reuses its output buffers in the next call)
            qq = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1)
            vv = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1)
            warm = torch.cat([o["warm"], obj["warm"].reshape(n, 6)], 1)
            lce, act = o["lce"].clone(), o["a"].clone()
            capped |= (o["stats"][:, :, 5] > 0).any(1)
            assert all(x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr()
                       for x, y in ((lce, o["lce"]), (act, o["a"]), (qq, o["qpos"]), (vv, o["qvel"]), (warm, o["warm"])))
        return (qq * cq).sum(1) + (vv * cv).sum(1), capped
    dv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    dq = torch.zeros(n, m.nq, dtype=dt, device="cuda")
    dq[:, nqb:nqb + 3] = torch.tensor(rng.standard_normal((n, 3)), dtype=dt, device="cuda") * 0.01
    eps = 1e-6
    with torch.no_grad():
        fp, cp = f(d.q + eps * dq, d.v + eps * dv)
        fm, cm = f(d.q - eps * dq, d.v - eps * dv)
        _, c0 = f(d.q, d.v)
        fd = (fp - fm) / (2 * eps)
    capped = (c0 | cp | cm).cpu().numpy()
    ad = (gq * dq).sum(1) + (gv * dv).sum(1)
    rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).cpu().numpy()
    ok = ~capped
    print(f"\ncoupled elliptic gradients over {steps} control step(s): {n} worlds, {int(ok.sum())} converged in every substep; adjoint vs "
          f"central differences (relative) on those: median {np.median(rel[ok]):.2e}, p90 {np.percentile(rel[ok], 90):.2e}, max "
          f"{rel[ok].max():.2e}; the {int(capped.sum())} capped (not asserted): median "
          f"{np.median(rel[capped]) if capped.any() else 0:.2e}")
    assert ok.sum() >= 8, f"only {int(ok.sum())} of {n} worlds converged in every substep"
    assert np.median(rel[ok]) < 1e-5 and np.percentile(rel[ok], 90) < 1e-4, rel[ok]
