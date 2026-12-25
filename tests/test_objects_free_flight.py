"""Free objects, docs/free-objects.md (no contact): the object spec's inertias against MuJoCo 3.16.0's compiler, the CPU
reference's free flight (core/soft/x14/law14.h objects_substep, through soft14_capi) against MuJoCo 3.16.0, the body's state bit for
bit unchanged by objects beside it, and the per-world mask (the GPU path's object substep, obj14.h, is tests/test_obj14.py's and
tests/test_objects_gpu.py's). CPU only.

    python -m pytest tests/test_objects_free_flight.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)

Cases: a sphere (R 0.1 m, 1.0 kg, thin shell) thrown at 12 m/s with 30 rad/s of spin; a box (0.2 x 0.15 x 0.1 m half-sizes, 4 kg)
spun mostly about its intermediate axis with a small perturbation (the tumbling case: the gyroscopic term carries all of it); an
asymmetric box with an arbitrary angular velocity. 1 s at the engine's 2 ms (500 substeps), Euler with explicit damping, gravity
(0, 0, -9.81), the same options as the body's law.
"""
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.objects import Object, layout  # noqa: E402

mujoco = pytest.importorskip("mujoco")
H, NSTEP = 0.002, 500
SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
BOX = Object.box("box", half=(0.2, 0.15, 0.1), mass=4.0)
ODD = Object.box("odd", half=(0.05, 0.3, 0.12), mass=1.5, inertia=(0.02, 0.011, 0.025))
OBJS = [SPHERE, BOX, ODD]
FREE = {o.name: None for o in OBJS}   # no floor pairs: free flight (the floor contact is tests/test_objects_floor.py's)
# initial state per object: position, quaternion wxyz, linear velocity (world), angular velocity (own frame)
INIT = [((0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (12.0, 1.0, 4.0), (5.0, 30.0, -2.0)),
        ((1.0, 2.0, 3.0), (0.9238795325112867, 0.0, 0.3826834323650898, 0.0), (0.0, 0.0, 6.0), (0.05, 8.0, 0.05)),
        ((-1.0, 0.5, 2.0), (0.5, 0.5, -0.5, 0.5), (1.0, -2.0, 3.0), (3.0, -4.0, 7.0))]

XML = """<mujoco>
  <option timestep="{h}" integrator="Euler" gravity="0 0 -9.81"><flag eulerdamp="disable" contact="disable"/></option>
  <worldbody>{bodies}</worldbody>
</mujoco>"""


def mj_model(objs):
    b = "".join(f'<body name="{o.name}"><freejoint/><inertial pos="0 0 0" mass="{o.mass!r}" diaginertia="{o.inertia[0]!r} '
                f'{o.inertia[1]!r} {o.inertia[2]!r}"/></body>' for o in objs)
    return mujoco.MjModel.from_xml_string(XML.format(h=H, bodies=b))


@pytest.fixture(scope="module")
def soft():
    s = Soft14()
    return s


def body_state(s):
    m = body_info("M356C-SRC")
    q = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(m["model"]).stem + "_qk.txt"))
    assert q.shape == (s.nq,)
    rng = np.random.default_rng(0)
    return q, 0.1 * rng.standard_normal(s.nv), np.zeros(s.nv)


def obj_state(objs):
    q = np.concatenate([np.r_[p, qu] for p, qu, _, _ in INIT[:len(objs)]])
    v = np.concatenate([np.r_[lv, av] for _, _, lv, av in INIT[:len(objs)]])
    return q, v


def test_inertia_against_mujoco_compiler():
    """Object.sphere / Object.box inertias equal MuJoCo 3.16.0's from the geom (mass given; shellinertia for the shell sphere)"""
    xml = """<mujoco><worldbody>
      <body name="s"><freejoint/><geom type="sphere" size="0.1" mass="1.0"/></body>
      <body name="sh"><freejoint/><geom type="sphere" size="0.1" mass="1.0" shellinertia="true"/></body>
      <body name="b"><freejoint/><geom type="box" size="0.2 0.15 0.1" mass="4"/></body>
    </worldbody></mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    for name, o in (("s", Object.sphere("s", 0.1, 1.0)), ("sh", SPHERE), ("b", BOX)):
        i = mm.body(name).id
        np.testing.assert_allclose(np.sort(mm.body_inertia[i]), np.sort(o.inertia), rtol=1e-12, atol=0)
        assert abs(mm.body_mass[i] - o.mass) < 1e-12


def test_free_flight_against_mujoco(soft):
    """the CPU reference's objects over 500 substeps against MuJoCo 3.16.0, beside the M356C body"""
    soft.set_objects(layout(OBJS, soft.nq, soft.nv, FREE))
    qb, vb, wb = body_state(soft)
    qo, vo = obj_state(OBJS)
    q, v, w = np.r_[qb, qo], np.r_[vb, vo], np.r_[wb, np.zeros(6 * len(OBJS))]
    mm = mj_model(OBJS)
    md = mujoco.MjData(mm)
    md.qpos[:], md.qvel[:] = qo, vo
    worst = 0.0
    for t in range(NSTEP):
        q, v, w, _ = soft.substep(q, v, w)
        mujoco.mj_step(mm, md)
        eq = np.abs(q[soft.nq:] - md.qpos).max() / max(1.0, np.abs(md.qpos).max())
        ev = np.abs(v[soft.nv:] - md.qvel).max() / max(1.0, np.abs(md.qvel).max())
        worst = max(worst, eq, ev)
    np.testing.assert_allclose(w[soft.nv:], md.qacc, rtol=1e-9, atol=1e-9)
    print(f"free flight, 3 objects, {NSTEP} substeps: max relative difference to MuJoCo 3.16.0 {worst:.2e}")
    assert worst < 1e-10, worst


def test_body_bits_unchanged_and_mask(soft):
    """the body's (q, v, warm) are the same bits with or without objects; an inactive object keeps its state and warm 0"""
    plain = Soft14()
    soft.set_objects(layout(OBJS, soft.nq, soft.nv, FREE))
    qb, vb, wb = body_state(soft)
    qo, vo = obj_state(OBJS)
    a = (qb, vb, wb)
    b = (np.r_[qb, qo], np.r_[vb, vo], np.r_[wb, np.zeros(6 * len(OBJS))])
    for _ in range(20):
        a = plain.substep(*a)[:3]
        b = soft.substep(*b[:3], active=np.array([1, 0, 1], np.uint8))[:3]
        assert np.array_equal(a[0], b[0][:soft.nq]) and np.array_equal(a[1], b[1][:soft.nv]) and np.array_equal(a[2], b[2][:soft.nv])
    o1 = layout(OBJS, soft.nq, soft.nv, FREE)[1]
    assert np.array_equal(b[0][o1["qadr"]:o1["qadr"] + 7], qo[7:14]) and np.array_equal(b[1][o1["dadr"]:o1["dadr"] + 6], vo[6:12])
    assert not np.any(b[2][o1["dadr"]:o1["dadr"] + 6])
