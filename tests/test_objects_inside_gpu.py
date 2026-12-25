"""A sphere whose centre lies inside a body ellipsoid, on the GPU (the objects build): collide14.h's sphere_ellipsoid refuses that state
(on the host by its assert, tests/test_sphere_ellipsoid.py's test_centre_inside_is_refused), and on the device the objects' COLLIDE
(core/soft/gpu/objx14.cuh l2obj_world) turns the refusal into the world's overflow:
  - the world is held for the whole control step, its body and its object keeping their state, and flagged as a world past the
    contact capacity is (the solve's overflow bit 1 and the hand's capacity bit 256)
  - every other world of the batch steps bit for bit as it does in a batch without that world: in the untaped control step, in a
    taped window (dn.Tape, dn.diff.step), which refuses the held world by default and with on_adjoint_flag="drop_world" drops it
    (its gradient zero), and in the contact output (Data(..., object_contact=True)), where the held world's is zero
  - with two spheres, the world's other objects do not take an impact from an earlier substep: one sphere falls onto the floor (its
    impact fired in the substep before) while the other is moved inside a body ellipsoid, and the falling sphere steps bit for
    bit as in a twin world whose other sphere stays out of reach
M356C with a sphere paired with the floor and every body geom (tests/test_objects_coupled_gpu.py's model), from
tests/test_objects_body.py's placements: two of them, and one whose sphere centre is moved to the centre of the body ellipsoid nearest
to it; for the two spheres, M356C with two spheres paired with the floor and every body geom by the impact law
(tests/test_objects_capacity_gpu.py's pairs).

    python -m pytest tests/test_objects_inside_gpu.py -q -s      (skips without CUDA; mujoco 3.16.0 for the placements)
"""
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
FLAG_OVERFLOW, FLAG_HAND_OVERFLOW = 1, 1 << 8   # l3.cuh kFlagOverflow, engine_launch.cuh kFlagHandOverflow
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))   # tests/test_objects_capacity_gpu.py's impact-law pairs
IMP2 = 8 + 24 * 24 + 4 * 2 * 10   # two objects: the object block's impact record (objx14.cuh kOhImp = kOhCon + NCO kOhConW + NFR kOhFrW)


@pytest.fixture(scope="module")
def cases():
    """(A, the inside case, B): states (q [nq + 7], v [nv + 6]); A and B two placements as drawn, the inside case an ellipsoid
    placement with its sphere's centre at the centre of the body ellipsoid nearest to it"""
    mujoco = pytest.importorskip("mujoco")
    import test_objects_body as TB
    s, L, lay, m, G = TB.build()
    P = list(TB.placements(s, L, m, G))
    k = next(i for i, p in enumerate(P) if p[2] == 4)
    q, v, _ = P[k]
    d = mujoco.MjData(m)
    d.qpos[:] = TB.to_full(L, m, q)
    mujoco.mj_kinematics(m, d)
    ells = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g["name"]) for g in L["geoms"] if g["body"] > 0 and g["type"] == 4]
    c = q[L["nq"]:L["nq"] + 3]
    gm = min(ells, key=lambda g: float(np.linalg.norm(d.geom_xpos[g] - c)))
    qi = q.copy()
    qi[L["nq"]:L["nq"] + 3] = d.geom_xpos[gm]
    a, b = [p[:2] for i, p in enumerate(P) if i != k][:2]
    print(f"\nthe inside case: placement {k}'s sphere moved {np.linalg.norm(d.geom_xpos[gm] - c):.3f} m to the centre of geom "
          f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gm)}")
    return a, (qi, v), b


def control_step(m, states, dtype):
    """one control step of the worlds `states` (muscles off) -> (q, v at the start, the engine's outputs, the object's state after)"""
    import diffneusim as dn
    n = len(states)
    d = dn.Data(m, n=n, dtype=dtype)
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([x[0] for x in states]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([x[1] for x in states]), dtype=dtype, device="cuda")
    w = torch.zeros_like(v)
    obj = dict(q=q[:, nqb:].reshape(n, 1, 7).contiguous(), v=v[:, nvb:].reshape(n, 1, 6).contiguous(),
               warm=w[:, nvb:].reshape(n, 1, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
               geoms=d.object_geoms)
    u = torch.zeros(n, m.nmus, dtype=dtype, device="cuda")
    o = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(), d.lce, d.act, u, obj=obj)
    torch.cuda.synchronize()
    return q, v, o, obj


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_centre_inside_is_held_and_flagged(cases, dtype):
    import test_objects_coupled_gpu as TC
    m = TC.model(True)
    nqb, nvb = m.nq_body, m.nv_body
    a, i, b = cases
    q3, v3, o3, ob3 = control_step(m, [a, i, b], dtype)
    _, _, o2, ob2 = control_step(m, [a, b], dtype)
    f3, f2 = o3["flags"].cpu().numpy(), o2["flags"].cpu().numpy()
    print(f"{dtype}: flags with the inside world {f3.tolist()}, without it {f2.tolist()}")
    assert f3[1] & FLAG_OVERFLOW and f3[1] & FLAG_HAND_OVERFLOW, f"the inside world is not flagged as an overflow: {f3[1]}"
    assert torch.equal(o3["qpos"][1], q3[1, :nqb]) and torch.equal(o3["qvel"][1], v3[1, :nvb]), "the inside world's body moved"
    assert torch.equal(ob3["q"][1].reshape(7), q3[1, nqb:]) and torch.equal(ob3["v"][1].reshape(6), v3[1, nvb:]), \
        "the inside world's object moved"
    for j3, j2 in ((0, 0), (2, 1)):
        assert f3[j3] == f2[j2], (j3, f3[j3], f2[j2])
        for k in ("qpos", "qvel", "warm", "lce", "a"):
            assert torch.equal(o3[k][j3], o2[k][j2]), f"world {j3}'s {k} differs with the inside world in its batch"
        for k in ("q", "v", "warm"):
            assert torch.equal(ob3[k][j3], ob2[k][j2]), f"world {j3}'s object {k} differs with the inside world in its batch"


def api_data(m, states, dtype, **kw):
    """Data with one world per state (q [nq], v [nv]) through dn.reset, the body's velocity then set (tests/test_objects_coupled_gpu.py
    coupled_data's way)"""
    import diffneusim as dn
    n = len(states)
    d = dn.Data(m, n=n, dtype=dtype, **kw)
    q = torch.tensor(np.stack([x[0] for x in states]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([x[1] for x in states]), dtype=dtype, device="cuda")
    nqb, nvb = m.nq_body, m.nv_body
    dn.reset(m, d, q[:, :nqb], objects={"sphere0": dict(pos=q[:, nqb:nqb + 3], quat=q[:, nqb + 3:nqb + 7], linvel=v[:, nvb:nvb + 3],
                                                         angvel=v[:, nvb + 3:nvb + 6])})
    d.v[:, :nvb] = v[:, :nvb]
    return d


def window(m, states, dtype, cot, **kw):
    """one taped control step of the worlds `states` (dn.Tape of horizon 1, dn.diff.step, controls 0.1) and the gradient of
    sum(cot[0] * q1) + sum(cot[1] * v1) to q, v and u -> (the outputs, the gradients, the tape before its check)"""
    import diffneusim as dn
    d = api_data(m, states, dtype)
    tape = dn.Tape(m, d, horizon=1, **kw)
    tape.reset()
    ins = [d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True),
           torch.full((len(states), m.nmus), 0.1, dtype=dtype, device="cuda", requires_grad=True)]
    q1, v1, l1, a1, w1 = dn.diff.step(m, tape, ins[0], ins[1], d.lce, d.act, ins[2], d.warm)
    gr = torch.autograd.grad((cot[0] * q1).sum() + (cot[1] * v1).sum(), ins)
    return [x.detach().clone() for x in (q1, v1, l1, a1, w1)], [x.clone() for x in gr], tape


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_taped_window_with_the_inside_world(cases, dtype):
    import test_objects_coupled_gpu as TC
    m = TC.model(True)
    a, i, b = cases
    g = torch.Generator(device="cuda").manual_seed(1210)
    cot3 = [torch.randn(3, k, generator=g, device="cuda", dtype=torch.float64).to(dtype) for k in (m.nq, m.nv)]
    cot2 = [c[[0, 2]] for c in cot3]
    _, _, t = window(m, [a, i, b], dtype, cot3)
    with pytest.raises(AssertionError, match="the adjoint flagged 1 worlds"):
        t.reset()   # the window's check refuses the held world by default
    o3, g3, t3 = window(m, [a, i, b], dtype, cot3, on_adjoint_flag="drop_world", max_dropped=1)
    t3.reset()
    o2, g2, t2 = window(m, [a, b], dtype, cot2)
    t2.reset()
    print(f"{dtype}: dropped {t3.dropped}")
    assert [x["world"] for x in t3.dropped] == [1], t3.dropped
    assert all(not bool(x[1].ne(0).any()) for x in g3), "the held world's gradient is not zero"
    assert all(bool(x.ne(0).any()) for x in g2), "a gradient of the batch without the held world is zero"
    for j3, j2 in ((0, 0), (2, 1)):
        for x3, x2 in zip(o3 + g3, o2 + g2):
            assert torch.equal(x3[j3], x2[j2]), f"world {j3}'s taped output or gradient differs with the held world in its batch"


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_contact_output_with_the_inside_world(cases, dtype):
    import diffneusim as dn
    import test_objects_coupled_gpu as TC
    m = TC.model(True)
    a, i, b = cases
    d3 = api_data(m, [a, i, b], dtype, object_contact=True)
    d2 = api_data(m, [a, b], dtype, object_contact=True)
    dn.step(m, d3, torch.full((3, m.nmus), 0.1, dtype=dtype, device="cuda"))
    dn.step(m, d2, torch.full((2, m.nmus), 0.1, dtype=dtype, device="cuda"))
    c3, c2 = d3.object_contact, d2.object_contact
    print(f"{dtype}: contact output's non-zero words per world {[int(c3[j].ne(0).sum()) for j in range(3)]}")
    assert bool(c2.ne(0).any()), "the batch without the held world has no contact output"
    assert not bool(c3[1].ne(0).any()), "the held world's contact output is not zero"
    assert torch.equal(c3[0], c2[0]) and torch.equal(c3[2], c2[1]), "a world's contact output differs with the held world in its batch"
    for k in ("q", "v", "warm", "lce", "act"):
        x3, x2 = getattr(d3, k), getattr(d2, k)
        assert torch.equal(x3[0], x2[0]) and torch.equal(x3[2], x2[1]), f"a world's {k} differs with the held world in its batch"


def two_spheres():
    """M356C with two spheres (radius 0.1, mass 1), each paired with the floor and every body geom by the impact law"""
    import tempfile
    import diffneusim as dn
    from diffneusim.objects import Object, write_model
    objs = [Object.sphere(f"sphere{k}", radius=0.1, mass=1.0, inertia="shell") for k in range(2)]
    pairs = [dict(object=f"sphere{k}", with_=w, **IMPACT) for k in range(2) for w in ("floor", "body")]
    return dn.Model.load(write_model(pathlib.Path(tempfile.mkdtemp()) / "two_spheres_f3.dnmodel", "M356C-SRC", objs, pairs))


def impact_fired(oh):
    """per world, whether the object block's impact record (two objects) holds a fired impact: its word 0, the fired contacts' count
    (a u32: float32's word, float64's low 32 bits)"""
    x = oh[:, IMP2].contiguous()
    return (x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int64) & 0xFFFFFFFF) != 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_inside_after_an_impact(cases, dtype):
    """twin worlds, two spheres: sphere1, out of the body's reach, falls onto the floor at 3 m/s from heights that spread its impact
    over the first control step's substeps (some worlds in its last); sphere0 waits high above the floor, out of reach. Before the
    second step sphere0 is moved inside a body ellipsoid in one twin of each pair; that world is held from the second step's first
    substep, where its impact phase does not run. sphere1 has bounced in every world and touches nothing else, so it must step bit
    for bit as in the other twin (an impact record left by the first step's last substep, applied again, would move it)"""
    import diffneusim as dn
    m = two_spheres()
    nqb, nvb, nsub, h = m.nq_body, m.nv_body, m.nsub, m.timestep
    assert m.nq == nqb + 14 and m.nv == nvb + 12, (m.nq, m.nv)
    _, (qi, _), _ = cases
    root, c0 = qi[:3], qi[nqb:nqb + 3]   # the body's root, a body ellipsoid's centre (the inside case's sphere centre)
    N = 8 * nsub
    rise = 1e-4 + 3.0 * (nsub - 1.5) * h * np.arange(N) / N   # sphere1's height above the floor contact
    n = 2 * N
    q = np.zeros((n, m.nq))
    v = np.zeros((n, m.nv))
    q[:, :nqb] = qi[:nqb]
    q[:, nqb:nqb + 7] = [root[0] + 2.5, root[1], 1.5, 1.0, 0.0, 0.0, 0.0]
    q[:, nqb + 7:nqb + 14] = [root[0] - 2.5, root[1], 0.0, 1.0, 0.0, 0.0, 0.0]
    q[:, nqb + 9] = 0.1 + np.concatenate([rise, rise])
    v[:, nvb + 8] = -3.0
    d = dn.Data(m, n=n, dtype=dtype)
    Q, V = (torch.tensor(x, dtype=dtype, device="cuda") for x in (q, v))
    W = torch.zeros_like(V)
    obj = dict(q=Q[:, nqb:].reshape(n, 2, 7).contiguous(), v=V[:, nvb:].reshape(n, 2, 6).contiguous(),
               warm=W[:, nvb:].reshape(n, 2, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
               geoms=d.object_geoms)
    u = torch.zeros(n, m.nmus, dtype=dtype, device="cuda")
    o = d.engine.control_step(Q[:, :nqb].contiguous(), V[:, :nvb].contiguous(), W[:, :nvb].contiguous(), d.lce.clone(), d.act.clone(),
                              u, obj=obj)
    body = [o[k].clone() for k in ("qpos", "qvel", "warm", "lce", "a")]
    torch.cuda.synchronize()
    last = impact_fired(d.engine.obj["oh"]).cpu()
    up = obj["v"][:, 1, 2].cpu()
    print(f"\n{dtype}: impact fired in the first step's last substep in {int(last[:N].sum())} of {N} worlds; sphere1's vz after "
          f"the first step {float(up.min()):.3f} to {float(up.max()):.3f} m/s")
    assert bool((up > 0).all()), "sphere1 has not bounced in every world in the first step"
    assert int(last[:N].sum()) > 0 and torch.equal(last[:N], last[N:]), "no world's impact fired in the first step's last substep"
    obj["q"][N:, 0] = torch.tensor([*c0, 1.0, 0.0, 0.0, 0.0], dtype=dtype, device="cuda")
    obj["v"][N:, 0] = 0.0
    obj["warm"][N:, 0] = 0.0
    o = d.engine.control_step(*body[:3], body[3], body[4], u, obj=obj)
    torch.cuda.synchronize()
    f = o["flags"].cpu().numpy()
    assert all(x & FLAG_OVERFLOW and x & FLAG_HAND_OVERFLOW for x in f[N:]), f"a world with sphere0 inside is not held: {f[N:]}"
    for k in ("q", "v", "warm"):
        assert torch.equal(obj[k][:N, 1], obj[k][N:, 1]), f"sphere1's {k} differs between the twins"
