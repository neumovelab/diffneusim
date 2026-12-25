"""The impact law in the coupled solve on the GPU (core/soft/gpu/objx14.cuh obj_impact, the impulse over
the fired body and floor contacts, and its reverse, x14adj/impact14_adj.h), through the API and a model file: M356C with a sphere whose
floor pair and body pairs have the impact law at round values (MuJoCo's direct solref and solreffriction, restitution 0.6, impact friction 0.7,
Isaac Lab's 0.5 m/s threshold).
  - one control step from tests/test_objects_body.py's 40 placements with the sphere driven into its body geom (6 m/s along the
    contact's normal), and from 12 states with the sphere on the floor driven into a foot (its floor and foot contacts fire together),
    against the CPU reference (law14.h impact_phase, then the island): float64 where every solve stopped on a test, float32 within 1e-3
  - diff.step's gradient (float64) along random directions in the body's and the sphere's velocities and the sphere's position, over
    one control step and over three chained ones, against central differences of the engine's own forward, on the worlds whose Newton
    solves stopped on a test in every substep

    python -m pytest tests/test_objects_impact_coupled_gpu.py -q -s      (needs a CUDA GPU and mujoco 3.16.0 for the placements)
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

IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)


@pytest.fixture(scope="module")
def states():
    """(q, v) per world: the 40 placements with the sphere driven into its geom, then 12 with it on the floor driven into a foot"""
    import test_objects_body as TB
    import test_objects_engine_ell as TE
    import test_objects_ell_gpu as TEG
    from test_objects_coupled_gpu import within_capacity
    s, L, lay, m, G = TB.build()
    s = reference(TB, s, L)
    out = []
    # (the engine's hand support capacity, judged on the soft elliptic law so that no impulse is involved: an arm contact is held)
    for q, v, gt in within_capacity(TEG.model(), list(TB.placements(s, L, m, G))):
        isl = s.island(q, v)
        vv = v.copy()
        vv[s.nv:s.nv + 3] = 6.0 * isl["con"]["frame"][0, 0] + np.array([0.5, -0.3, 0.2])
        out.append((q, vv))
    out += TE.floor_and_foot(TB, L, m)
    return TB, s, L, out


def model():
    import tempfile
    import diffneusim as dn
    import test_objects_body as TB
    from diffneusim.objects import write_model
    path = pathlib.Path(tempfile.mkdtemp()) / "sphere_f3.dnmodel"
    return dn.Model.load(write_model(path, "M356C-SRC", [TB.SPHERE], [dict(object="sphere0", with_="floor", **IMPACT),
                                                                     dict(object="sphere0", with_="body", **IMPACT)]))


def reference(TB, s, L):
    from diffneusim.objects import from_model, layout_model
    o, _, pp = from_model({"objects": [TB.SPHERE.declaration()],
                           "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **IMPACT),
                                            dict(object="sphere0", **{"with": "body"}, **IMPACT)]}, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    return s


def obj_of(d, qq, vv, n, nqb, nvb, warm):
    return dict(q=qq[:, nqb:].reshape(n, 1, 7).contiguous(), v=vv[:, nvb:].reshape(n, 1, 6).contiguous(),
                warm=warm[:, nvb:].reshape(n, 1, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
                geoms=d.object_geoms)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coupled_f3_steps_against_reference(states, dtype):
    import diffneusim as dn
    TB, s, L, P = states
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
    capped_e = (o["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    assert not (o["flags"].cpu().numpy() & ~np.uint32(4)).any(), "no world held"
    worst, nconv, nfired = 0.0, 0, 0
    for i, (qi, vi) in enumerate(P):
        nfired += s.impact(qi, vi)[1]
        a, capped = (qi, vi, np.zeros_like(vi)), False
        for _ in range(m.nsub):
            *a, st = s.substep(*a)
            capped = capped or int(st[5]) != 0
        if capped or capped_e[i]:
            continue
        nconv += 1
        e = max(np.abs(qe[i] - a[0]).max(), np.abs(ve[i] - a[1]).max() / max(1.0, np.abs(a[1]).max()))
        assert np.isfinite(e), i
        worst = max(worst, e)
    print(f"\n{dtype}: coupled impacts, {nfired} contacts fired at the first substep; GPU vs the CPU reference after {m.nsub} substeps where "
          f"every solve stopped on a test ({nconv} of {n}): {worst:.2e}")
    assert nfired >= 40 and nconv >= 10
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
def test_diff_step_gradients_coupled_f3(states, steps):
    """float64: the adjoint's directional derivative over `steps` chained control steps against central differences of the engine's
    own forward, on the worlds whose Newton solves stopped on a test in every substep"""
    import diffneusim as dn
    TB, s, L, P = states
    m = model()
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(7)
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
    assert torch.isfinite(ad).all() and torch.isfinite(fd).all()
    rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).cpu().numpy()
    ok = ~capped
    print(f"\ncoupled impact-law gradients over {steps} control step(s): {n} worlds, {int(ok.sum())} converged in every substep; adjoint vs central "
          f"differences (relative) on those: median {np.median(rel[ok]):.2e}, p90 {np.percentile(rel[ok], 90):.2e}, max {rel[ok].max():.2e}; "
          f"the {int(capped.sum())} capped (not asserted): median {np.median(rel[capped]) if capped.any() else 0:.2e}")
    assert ok.sum() >= 10, f"only {int(ok.sum())} of {n} worlds converged in every substep"
    assert np.median(rel[ok]) < 1e-5 and np.percentile(rel[ok], 90) < 1e-4, rel[ok]


def test_gradients_float32_against_float64(states):
    """the adjoint in float32 against float64 over three chained control steps from the same state (the impulses firing at the first),
    on the worlds whose Newton solves stopped on a test in every substep of both: their gradients' relative difference"""
    import diffneusim as dn
    TB, s, L, P = states
    m = model()
    steps = 3
    grads, capped = {}, None
    rng = np.random.default_rng(11)
    n = len(P)
    cq = rng.standard_normal((n, m.nq))
    cv = rng.standard_normal((n, m.nv))
    for dt in (torch.float64, torch.float32):
        d = coupled_data(dn, m, P, dt)
        u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
        tape = dn.Tape(m, d, horizon=steps)
        tape.reset()
        q = d.q.clone().requires_grad_(True)
        v = d.v.clone().requires_grad_(True)
        x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
        for _ in range(steps):
            x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
        loss = (x[0] * torch.tensor(cq, dtype=dt, device="cuda")).sum() + (x[1] * torch.tensor(cv, dtype=dt, device="cuda")).sum()
        gq, gv = torch.autograd.grad(loss, (q, v))
        grads[dt] = (gq.double().cpu().numpy().copy(), gv.double().cpu().numpy().copy())
        tape.reset()   # (the window's capped worlds are recorded at its reset)
        cw = {x for e in tape.capped for x in e["worlds"]}   # (worlds with a capped solve; their gradient dropped by default)
        c = np.asarray([w in cw for w in range(n)])
        capped = c if capped is None else (capped | c)
    ok = ~capped
    a = np.concatenate([grads[torch.float32][0], grads[torch.float32][1]], 1)
    b = np.concatenate([grads[torch.float64][0], grads[torch.float64][1]], 1)
    rel = np.abs(a - b).max(1) / np.maximum(1.0, np.abs(b).max(1))
    print(f"\ncoupled impact-law gradients, float32 against float64 over {steps} control steps: {int(ok.sum())} of {n} worlds without a capped solve; "
          f"relative max per world: median {np.median(rel[ok]):.2e}, p90 {np.percentile(rel[ok], 90):.2e}, max {rel[ok].max():.2e}")
    assert ok.sum() >= 10 and np.isfinite(rel[ok]).all()
    assert np.median(rel[ok]) < 1e-3 and np.percentile(rel[ok], 90) < 1e-2, rel[ok]
