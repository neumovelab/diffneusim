"""Free objects against the floor, docs/free-objects.md: the CPU reference (core/soft/x14/law14.h object_floor_rows and
objects_substep, through soft14_capi) against MuJoCo 3.16.0, beside the M356C body. CPU only.

    python -m pytest tests/test_objects_floor.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)

MuJoCo's model for each case: the law's floor plane and the free sphere (its frame at its centre of mass), one explicit <pair> with the
object's floor-pair parameters, the law's options (timestep, Euler with explicit damping, Newton, the pyramidal cone, impratio,
iterations, line-search iterations, tolerances, gravity). An object touching only the floor is its own island, which MuJoCo 3.16.0's
solver also solves on its own, so the same problem is solved on both sides.
Cases (1 s, 500 substeps): a drop from 0.5 m (bounces, then rest); an oblique throw with backspin (sliding into rolling); a sphere
rolling in with topspin; a sphere at rest on the floor; each with MuJoCo's pair defaults and with a stiffer, bouncier pair (direct
solref, a narrower impedance); condim 1 and 3.
"""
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
from diffneusim.objects import CONTACT_DEFAULTS, Object, contact_params, layout  # noqa: E402

mujoco = pytest.importorskip("mujoco")
NSTEP = 500
SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
PAIRS = {"default": {}, "stiff": dict(solref=(-2.0e4, -20.0), solimp=(0.95, 0.99, 0.0005, 0.5, 2.0), friction=0.7),
         "frictionless": dict(condim=1)}
CASES = {"drop": ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
         "throw": ((0.0, 0.0, 0.3), (5.0, 0.0, 2.0), (0.0, -30.0, 0.0)),
         "roll_in": ((0.0, 0.0, 0.1), (4.0, 1.0, 0.0), (0.0, 50.0, 0.0)),
         "rest": ((0.0, 0.0, 0.1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))}


@pytest.fixture(scope="module")
def soft():
    return Soft14()


def floor_geom(s):
    g = next(g for g in s.L["geoms"] if g["type"] == 0)
    return g


def mj_model(s, c):
    o = s.L["opt"]
    g = floor_geom(s)
    sr, si = c["solref"], c["solimp"]
    xml = f"""<mujoco>
  <option timestep="{o['timestep']!r}" integrator="Euler" solver="Newton" cone="pyramidal" impratio="{o['impratio']!r}"
          iterations="{o['iterations']}" ls_iterations="{o['ls_iterations']}" tolerance="{o['tolerance']!r}" ls_tolerance="{o['ls_tolerance']!r}"
          gravity="{o['gravity'][0]!r} {o['gravity'][1]!r} {o['gravity'][2]!r}"><flag eulerdamp="disable"/></option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" pos="{g['pos'][0]!r} {g['pos'][1]!r} {g['pos'][2]!r}"
          quat="{g['quat'][0]!r} {g['quat'][1]!r} {g['quat'][2]!r} {g['quat'][3]!r}" contype="0" conaffinity="0"/>
    <body name="sphere0"><freejoint/>
      <inertial pos="0 0 0" mass="{SPHERE.mass!r}" diaginertia="{SPHERE.inertia[0]!r} {SPHERE.inertia[1]!r} {SPHERE.inertia[2]!r}"/>
      <geom name="sphere0" type="sphere" size="{SPHERE.size[0]!r}" contype="0" conaffinity="0" mass="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="sphere0" condim="{c['condim']}" friction="{c['friction']!r} {c['friction']!r} 0.005 0.0001 0.0001"
          solref="{sr[0]!r} {sr[1]!r}" solimp="{si[0]!r} {si[1]!r} {si[2]!r} {si[3]!r} {si[4]!r}" margin="{c['margin']!r}" gap="{c['gap']!r}"/>
  </contact>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def test_pair_defaults_are_mujocos():
    """CONTACT_DEFAULTS equal MuJoCo 3.16.0's compiled defaults for a <pair> given no parameters"""
    mm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><geom name="a" type="plane" size="0 0 1"/>
      <body><freejoint/><geom name="b" type="sphere" size="0.1"/></body></worldbody>
      <contact><pair geom1="a" geom2="b"/></contact></mujoco>""")
    c = CONTACT_DEFAULTS
    assert mm.pair_dim[0] == c["condim"] and mm.pair_friction[0][0] == c["friction"]
    assert tuple(mm.pair_solref[0]) == c["solref"] and tuple(mm.pair_solimp[0]) == c["solimp"]
    assert mm.pair_margin[0] == c["margin"] and mm.pair_gap[0] == c["gap"]


@pytest.mark.parametrize("pair", sorted(PAIRS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_object_against_mujoco(soft, pair, case):
    """the CPU reference's sphere over 500 substeps against MuJoCo 3.16.0, beside the M356C body"""
    c = contact_params("sphere0", PAIRS[pair])
    soft.set_objects(layout([SPHERE], soft.nq, soft.nv, {"sphere0": PAIRS[pair]}))
    p0, v0, w0 = CASES[case]
    qb = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))
    q = np.r_[qb, p0, 1.0, 0.0, 0.0, 0.0]
    v = np.r_[np.zeros(soft.nv), v0, w0]
    w = np.zeros(soft.nv + 6)
    mm = mj_model(soft, c)
    md = mujoco.MjData(mm)
    md.qpos[:], md.qvel[:] = q[soft.nq:], v[soft.nv:]
    worst, touched = 0.0, 0
    for _ in range(NSTEP):
        q, v, w, _ = soft.substep(q, v, w)
        mujoco.mj_step(mm, md)
        touched += md.ncon > 0
        worst = max(worst, np.abs(q[soft.nq:] - md.qpos).max() / max(1.0, np.abs(md.qpos).max()),
                    np.abs(v[soft.nv:] - md.qvel).max() / max(1.0, np.abs(md.qvel).max()))
    print(f"{pair:12s} {case:8s}: {touched} substeps in contact, max relative difference to MuJoCo 3.16.0 {worst:.2e}")
    assert touched > 0, "the case never touched the floor"
    assert worst < 1e-9, worst


def test_body_bits_unchanged_while_a_sphere_bounces(soft):
    """the body's (q, v, warm) are the same bits with a sphere bouncing on the floor beside it; a sphere with no floor pair falls through;
    a masked sphere keeps its state in contact"""
    plain = Soft14()
    soft.set_objects(layout([SPHERE], soft.nq, soft.nv))
    qb = np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))
    a = (qb, np.zeros(soft.nv), np.zeros(soft.nv))
    b = (np.r_[qb, 0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], np.zeros(soft.nv + 6), np.zeros(soft.nv + 6))
    nc = 0
    for _ in range(200):
        a = plain.substep(*a)[:3]
        b = soft.substep(*b[:3])[:3]
        nc += b[0][soft.nq + 2] < SPHERE.size[0]
        assert np.array_equal(a[0], b[0][:soft.nq]) and np.array_equal(a[1], b[1][:soft.nv]) and np.array_equal(a[2], b[2][:soft.nv])
    assert nc > 0 and b[0][soft.nq + 2] > 0.09, "the object bounced on the floor and stayed above it"
    soft.set_objects(layout([SPHERE], soft.nq, soft.nv, {"sphere0": None}))
    c = (np.r_[qb, 0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], np.zeros(soft.nv + 6), np.zeros(soft.nv + 6))
    for _ in range(200):
        c = soft.substep(*c[:3])[:3]
    assert c[0][soft.nq + 2] < -0.45, "a sphere with no floor pair falls through (0.3 m - g (0.4 s)^2 / 2 = -0.485 m)"
    soft.set_objects(layout([SPHERE], soft.nq, soft.nv))
    d0 = (np.r_[qb, 0.0, 0.0, SPHERE.size[0] - 0.005, 1.0, 0.0, 0.0, 0.0], np.r_[np.zeros(soft.nv), 1.0, 0.0, -1.0, 0.0, 0.0, 0.0], np.zeros(soft.nv + 6))
    d1 = soft.substep(*d0, active=np.array([0], np.uint8))[:3]
    assert np.array_equal(d1[0][soft.nq:], d0[0][soft.nq:]) and np.array_equal(d1[1][soft.nv:], d0[1][soft.nv:])
