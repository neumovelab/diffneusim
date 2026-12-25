"""A root other than a free joint in the 14x engine (D16_BODY_NOFREE_ROOT), CPU only, on synthetic bodies compiled from MJCF by the
compiler:

  HINGE_ROOT  a hinge root (a pendulum hung from the world) with a two-link limb, a limited knee and a foot sphere on the floor, two
              muscles;
  PLANAR_Y    the planar toy: one trunk with [slide x, slide y, hinge z] (expanded to a chain of three bodies), four hinged limbs on
              the trunk (fan 4), foot spheres on a floor whose normal is +y, gravity (0, -g, 0), no joint range (no limit row), five
              fixed-via muscles and one with a moving via point;
  PLANAR_Z    PLANAR_Y turned into the x-z plane, z up: every vector (a, b, c) of PLANAR_Y as (a, -c, b) (slide x, slide z, hinge -y,
              gravity (0, 0, -g), the floor's normal +z), so equal coordinates give equal physics;
  CARTPOLE    a cart-pole: a slide root (its axis yawed), two wheel spheres on the floor, a limited pole hinge, a muscle from cart to
              pole;
  BALL_ROOT   a ball root (a pendulum on a ball joint, nq = 7) with a limited hinge chain, a side limb and a foot sphere, one muscle.

  1. The compiler and the generator: the x14 header of every such body defines D16_BODY_NOFREE_ROOT with D16_BODY_BALLS (the ball
     tables give the ball lanes without the free root's), the generator refuses a free joint below the root (a shipped body's header
     gets no new line: tests/test_generated_headers.py regenerates every shipped header byte for byte), and both the compiler and the
     generator refuse a non-free root that is the only moving body (the adjoint's scan would have no slot); dn.diff.step's tangent
     chart (engine/step14.py Chart14) on a body with no quaternion, where the previous chart code fails.
  2. The CPU law (law14.h) against MuJoCo 3.16 at random states (frames, M, bias, passive, contacts and their limit and contact rows,
     one substep), with test_mjcf_compiler.py's tolerances; PLANAR_Y against PLANAR_Z at equal coordinates.
  3. Kernel P, L2 and k_post (the rigid substep through the fiber shim, tests/data/shell14_adj_shim.cpp) against the CPU law and against
     mj_step, with k_post's status words (flags, Newton and line-search iterations, factorizations) checked as written: the shim starts
     them at a sentinel; the CPU engine (three control steps, muscles on) in float32 against float64 (test_ball_tables.py's
     tolerances), and a longer float32 rollout of the planar toy against float64 (printed: the reference point O = xpos[1] of a
     non-free root).
  4. The adjoint (shell14_adj.h's host reverse with the generic root block) against the CPU law's VJP, a dot test against its JVP, and
     central differences per input, at states with contacts and limits (test_ball_tables.py's tolerances).
  5. The muscle path queries on PLANAR_Y and HINGE_ROOT: dn.actuator_length and dn.actuator_moment against MuJoCo (the moving via
     point's muscle excluded: MuJoCo's site does not move), and -R' F equal bit for bit to the muscle stage's torque.
  6. nvcc device compilation of the kernels for each body (skipped without nvcc).
  7. Planted faults, each failing its named check: k_post integrating a free root's 7 coordinates on a non-free root (KP14_PLANT 4),
     the ball lanes with the free root's lane layout (KP14_PLANT 98), the adjoint's non-free root block without gravity (X14ADJ_PLANT
     95), a contact's lever arm about the world origin instead of O (93), the gather reading three of the trunk's four descendants
     (94).

    python -m pytest tests/test_nonfree_root.py -s
"""
import copy
import json
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "diffneusim"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info, mjcf  # noqa: E402

if "D16_BODY" not in dno.OPTIONS:   # Soft14's import names a body build; every test here passes its own law
    dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine import cpu_lib, gen14, gen_body  # noqa: E402
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from test_mjcf_muscles import MILLARD  # noqa: E402
from test_slide_joints import (CONTACT_ROWS, CPU_ENGINE, FD_EPS, MUSCLE, TOL, TOL_ADJ_FD, TOL_ADJ_REF, TOL_F32_Q, TOL_F32_V,  # noqa: E402
                               TOL_FWD, TOL_MJ_Q, TOL_MJ_V, TOL_PATH, TOL_ROWS, TOL_STEP, _mat, _qexp, _qlog_rel, _qmul, _rel,
                               PI, _run_py, _shim, _soft_jvp, _soft_vjp)
import test_slide_joints as _SJ  # noqa: E402

HEAD = """<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14" gravity="{gravity}"><flag eulerdamp="disable"/></option>
  <default><joint armature="0.01" damping="0.2"/><geom contype="1" conaffinity="1" friction="0.9 0.01 0.001"/></default>
  <worldbody>
"""
# a muscle's Millard parameters: its optimal fiber and tendon slack lengths are fractions of its path length at qpos0 (MuJoCo's), so every
# muscle starts near its optimal fiber length
ACT = ('[actuator.{n}]\noptimal_fiber_length = {lopt:.6f}\ntendon_slack_length = {lslack:.6f}\npennation_angle_at_optimal = 0.15\n'
       'max_contraction_velocity = 10.0\nfiber_damping = 0.1\nignore_tendon_compliance = false\ncurves = "opensim_damped"\n\n')
LOPT, LSLACK = 0.6, 0.45

HINGE_ROOT = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="link0" pos="0 0 0.974">
      <joint name="root" axis="0.2 1 0.1"/>
      <inertial pos="0.02 0 -0.15" mass="2" fullinertia="0.03 0.035 0.01 0.001 -0.002 0.001"/>
      <site name="l0_a" pos="0.04 0.02 -0.05"/>
      <body name="thigh" pos="0 0 -0.3" quat="0.97 0.1 0.15 -0.1">
        <joint name="hip" axis="0 1 0" range="-1.2 1.2"/>
        <inertial pos="0 0 -0.15" mass="1.5" diaginertia="0.02 0.02 0.004"/>
        <site name="th_a" pos="0.03 0 -0.1"/>
        <site name="th_b" pos="0.03 0.01 -0.25"/>
        <body name="shin" pos="0 0 -0.35">
          <joint name="knee" axis="1 0 0.2" range="-0.3 0.3"/>
          <inertial pos="0.01 0 -0.15" mass="1" diaginertia="0.015 0.016 0.002"/>
          <site name="sh_s" pos="0.02 0 -0.1"/>
          <geom name="foot" type="sphere" pos="0 0 -0.35" size="0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_hip"><site site="l0_a"/><site site="th_a"/></spatial>
    <spatial name="t_m_knee"><site site="th_b"/><site site="sh_s"/></spatial>
  </tendon>
"""

LIMBS = (("fl", (0.2, -0.1, 0.1)), ("fr", (0.2, -0.1, -0.1)), ("hl", (-0.2, -0.1, 0.1)), ("hr", (-0.2, -0.1, -0.1)))
MOVING = [[0.04, -0.05, -0.02], [0.01, 0.005, 0.0], [0.002, 0.0, 0.001], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]   # mv's offset on h_hr


def _planar(zup):
    """the planar toy in the x-y plane (zup False) or turned into the x-z plane by (a, b, c) -> (a, -c, b), a rotation about x by
    90 degrees (zup True): positions, axes and gravity mapped, the diagonal inertia (Ixx, Iyy, Izz) as (Ixx, Izz, Iyy) since the body
    frames are not turned"""
    f = (lambda a: (a[0], -a[2], a[1])) if zup else (lambda a: tuple(a))
    v = lambda *a: " ".join(f"{x:g}" for x in f(a))  # noqa: E731
    di = (lambda a, b, c: f"{a:g} {c:g} {b:g}") if zup else (lambda a, b, c: f"{a:g} {b:g} {c:g}")
    floor = "" if zup else ' quat="0.7071067811865476 -0.7071067811865476 0 0"'
    out = [f'    <geom name="floor" type="plane" size="0 0 0.1"{floor}/>',
           f'    <body name="trunk" pos="{v(0, 0.6, 0)}">',
           f'      <joint name="px" type="slide" axis="{v(1, 0, 0)}"/>',
           f'      <joint name="py" type="slide" axis="{v(0, 1, 0)}"/>',
           f'      <joint name="pr" axis="{v(0, 0, 1)}"/>',
           f'      <inertial pos="{v(0.02, 0.01, 0)}" mass="6" diaginertia="{di(0.08, 0.1, 0.06)}"/>',
           f'      <site name="tr_x" pos="{v(-0.1, -0.05, 0.1)}"/>',
           f'      <site name="tr_mv" pos="{v(0.0, -0.06, -0.1)}"/>']
    for n, p in LIMBS:
        out.append(f'      <site name="tr_{n}" pos="{v(0.6 * p[0], -0.05, p[2])}"/>')
    for n, p in LIMBS:
        out += [f'      <body name="limb_{n}" pos="{v(*p)}">',
                f'        <joint name="h_{n}" axis="{v(0, 0, 1)}"/>',
                f'        <inertial pos="{v(0, -0.17, 0)}" mass="0.8" diaginertia="{di(0.009, 0.001, 0.009)}"/>',
                f'        <site name="{n}_s" pos="{v(0.03, -0.12, 0)}"/>']
        if n == "fl":
            out.append(f'        <site name="fl_s2" pos="{v(-0.03, -0.1, 0)}"/>')
        if n == "hr":
            out += [f'        <site name="mv" pos="{v(*MOVING[0])}"/>', f'        <site name="hr_e" pos="{v(0.02, -0.25, 0)}"/>']
        out += [f'        <geom name="foot_{n}" type="sphere" pos="{v(0, -0.35, 0)}" size="0.04"/>', '      </body>']
    out += ['    </body>', '  </worldbody>', '  <tendon>']
    out += [f'    <spatial name="t_m_{n}"><site site="tr_{n}"/><site site="{n}_s"/></spatial>' for n, _ in LIMBS]
    out += ['    <spatial name="t_m_x"><site site="tr_x"/><site site="fl_s2"/></spatial>',
            '    <spatial name="t_m_mv"><site site="tr_mv"/><site site="mv"/><site site="hr_e"/></spatial>', '  </tendon>']
    site = '[site.mv]\njoint = "h_hr"\ncoef = ' + json.dumps([list(f(c)) for c in MOVING]) + "\n\n"
    return "\n".join(out) + "\n", site


CARTPOLE = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="cart" pos="0 0 0.1" quat="0.9887710779360422 0 0 0.14943813247359922">
      <joint name="cart_x" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="3" diaginertia="0.02 0.03 0.04"/>
      <site name="c_s" pos="0.1 0 0.05"/>
      <geom name="wheel_f" type="sphere" pos="0.15 0 -0.06" size="0.05"/>
      <geom name="wheel_h" type="sphere" pos="-0.15 0 -0.06" size="0.05"/>
      <body name="pole" pos="0 0 0.05">
        <joint name="pole_h" axis="0 1 0" range="-1.5 1.5"/>
        <inertial pos="0 0 0.3" mass="0.5" diaginertia="0.015 0.015 0.0005"/>
        <site name="p_s" pos="0 0 0.2"/>
        <geom name="tip" type="sphere" pos="0 0 0.6" size="0.03"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_pole"><site site="c_s"/><site site="p_s"/></spatial>
  </tendon>
"""

BALL_ROOT = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="bob0" pos="0 0 0.957">
      <joint name="root" type="ball"/>
      <inertial pos="0.01 0 -0.1" mass="2" diaginertia="0.03 0.025 0.01"/>
      <site name="b0_s" pos="0.05 0 -0.1"/>
      <body name="b1" pos="0 0 -0.3" quat="0.98 0.1 0 0.17">
        <joint name="b_h1" axis="0 1 0" range="-1 1"/>
        <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.015 0.015 0.003"/>
        <site name="b1_s" pos="0.03 0 -0.15"/>
        <body name="b2" pos="0 0 -0.35">
          <joint name="b_h2" axis="1 0 0"/>
          <inertial pos="0 0.01 -0.15" mass="0.8" diaginertia="0.01 0.011 0.002"/>
          <geom name="bfoot" type="sphere" pos="0 0 -0.3" size="0.04"/>
        </body>
      </body>
      <body name="b3" pos="0.1 0 -0.05">
        <joint name="b_h3" axis="0.3 0 1"/>
        <inertial pos="0.08 0 0" mass="0.4" diaginertia="0.001 0.003 0.003"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_b1"><site site="b0_s"/><site site="b1_s"/></spatial>
  </tendon>
"""

G = 9.81
BODIES = {"HINGE_ROOT": (lambda: (HINGE_ROOT, ""), f"0 0 -{G}"), "PLANAR_Y": (lambda: _planar(False), f"0 -{G} 0"),
          "PLANAR_Z": (lambda: _planar(True), f"0 0 -{G}"), "CARTPOLE": (lambda: (CARTPOLE, ""), f"0 0 -{G}"),
          "BALL_ROOT": (lambda: (BALL_ROOT, ""), f"0 0 -{G}")}
# the root's joint type and the x14 header's extra markers
ROOTS = {"HINGE_ROOT": "hinge", "PLANAR_Y": "slide", "PLANAR_Z": "slide", "CARTPOLE": "slide", "BALL_ROOT": "ball"}
MARKERS = {"HINGE_ROOT": (), "PLANAR_Y": ("D16_BODY_SLIDE", "D16_BODY_FAN4", "D16_BODY_NLIM0"),
           "PLANAR_Z": ("D16_BODY_SLIDE", "D16_BODY_FAN4", "D16_BODY_NLIM0"), "CARTPOLE": ("D16_BODY_SLIDE",), "BALL_ROOT": ()}
# sampling ranges (lo, hi) per joint: LOW near the floor (contacts), WIDE away from it; a joint not listed takes its range (limited:
# with probability 0.3 near a bound instead, up to 0.05 past it) or (-1, 1) rad and (-0.3, 0.3) m; a ball's quaternion is
# (1, s, s, s)-weighted normal noise
LOW = {"HINGE_ROOT": dict(root=(-0.1, 0.1), hip=(-0.15, 0.15)),
       "PLANAR_Y": dict(px=(-0.2, 0.2), py=(-0.15, -0.08), pr=(-0.2, 0.2), **{f"h_{n}": (-0.4, 0.4) for n, _ in LIMBS}),
       "CARTPOLE": {}, "BALL_ROOT": dict(b_h1=(-0.2, 0.2), b_h2=(-0.2, 0.2))}
WIDE = {"HINGE_ROOT": {}, "PLANAR_Y": dict(px=(-0.2, 0.2), py=(0.05, 0.3)), "CARTPOLE": {}, "BALL_ROOT": {}}
LOW["PLANAR_Z"], WIDE["PLANAR_Z"] = LOW["PLANAR_Y"], WIDE["PLANAR_Y"]
BALL_S = {True: 0.05, False: 0.35}
MOVING_MUSCLE = {"PLANAR_Y": "m_mv", "PLANAR_Z": "m_mv"}


def _xml(name):
    mk, grav = BODIES[name]
    body, site = mk()
    muscles = re.findall(r'<spatial name="t_(m_\w+)"', body)
    xml = (HEAD.format(name=name.lower(), gravity=grav) + body + "  <actuator>\n" + "\n".join(MUSCLE.format(n=n) for n in muscles)
           + "\n  </actuator>\n</mujoco>\n")
    raw = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(raw)
    mujoco.mj_forward(raw, d)
    act = "".join(ACT.format(n=n, lopt=LOPT * float(d.actuator_length[raw.actuator(n).id]),
                             lslack=LSLACK * float(d.actuator_length[raw.actuator(n).id])) for n in muscles)
    return xml, act + site + MILLARD


def build_body(d, name):
    """compile body `name` into directory d: dict(name, c (mjcf.compile's output), xml, raw and m (MuJoCo's model as written and fused),
    law, hdr (gen_body.ensure_headers))"""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    xml, ext = _xml(name)
    x, e = d / f"{name}.xml", d / f"{name}.ext.toml"
    x.write_bytes(xml.encode())
    e.write_bytes(ext.encode())
    c = mjcf.compile(x, d / "out", nsub=5, name=name.lower(), extension=e)
    raw, m = mjcf.compiled(x, False), mjcf.compiled(x, True)
    L = c["law_dict"]
    hdr = gen_body.ensure_headers(c["law"], c["case"], c["model"])
    return dict(name=name, c=c, xml=x, raw=raw, m=m, law=L, hdr=hdr, dir=d)


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    return {name: build_body(tmp_path_factory.mktemp(name), name) for name in sorted(BODIES)}


# ---------------------------------------------------------------------------------------------------------------------------------
# helpers

def _perturb_q(L, q, delta):
    """q moved by a tangent delta [nv]: a free joint's translation additive and its rotation q (x) exp(delta), a ball's rotation
    q (x) exp(delta), hinges and slides additive"""
    qp = q.copy()
    for b in L["bodies"][1:]:
        qa, da, jt = b["qadr"], b["dadr"], b["jtype"]
        if jt == "free":
            qp[qa:qa + 3] += delta[da:da + 3]
            qp[qa + 3:qa + 7] = _qmul(q[qa + 3:qa + 7], _qexp(delta[da + 3:da + 6]))
            qp[qa + 3:qa + 7] /= np.linalg.norm(qp[qa + 3:qa + 7])
        elif jt == "ball":
            qp[qa:qa + 4] = _qmul(q[qa:qa + 4], _qexp(delta[da:da + 3]))
            qp[qa:qa + 4] /= np.linalg.norm(qp[qa:qa + 4])
        else:
            assert jt in ("hinge", "slide") and b.get("master_dadr", -1) < 0, jt
            qp[qa] += delta[da]
    return qp


def _diff_q(L, qm, qp):
    out = np.zeros(L["nv"])
    for b in L["bodies"][1:]:
        qa, da, jt = b["qadr"], b["dadr"], b["jtype"]
        if jt == "free":
            out[da:da + 3] = qp[qa:qa + 3] - qm[qa:qa + 3]
            out[da + 3:da + 6] = _qlog_rel(qm[qa + 3:qa + 7], qp[qa + 3:qa + 7])
        elif jt == "ball":
            out[da:da + 3] = _qlog_rel(qm[qa:qa + 4], qp[qa:qa + 4])
        else:
            out[da] = qp[qa] - qm[qa]
    return out


def _states(B, n, seed, low=False):
    """n random states (q, v): the engine's coordinates are MuJoCo's (no coupling); see LOW and WIDE"""
    rng = np.random.default_rng(seed)
    m, name = B["m"], B["name"]
    tab = (LOW if low else WIDE)[name]
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jt, jn = m.jnt_qposadr[j], mjcf.JNT[int(m.jnt_type[j])], m.joint(j).name
            assert jt != "free", name
            if jt == "ball":
                u = rng.normal(size=4) * [1, BALL_S[low], BALL_S[low], BALL_S[low]]
                q[a:a + 4] = u / np.linalg.norm(u)
                continue
            if jn in tab:
                lo, hi = tab[jn]
            elif m.jnt_limited[j]:   # near a bound with probability 0.3 (up to 0.05 past it: a limit row), else inside the range
                lo, hi = m.jnt_range[j]
                if rng.uniform() < 0.3:
                    x = rng.uniform(-0.02, 0.05)
                    q[a] = hi + x if rng.uniform() < 0.5 else lo - x
                    continue
            else:
                lo, hi = (-0.3, 0.3) if jt == "slide" else (-1.0, 1.0)
            q[a] = rng.uniform(lo, hi)
        out.append((q, rng.normal(size=m.nv)))
    return out


def _soft(B):
    return Soft14(B["c"]["law"])


KFLAG_ALL = 255   # l3.cuh's eight flag bits (kFlagOverflow .. kFlagStalled)


def _status(lib):
    """k_post's status words of the shim's last substep (flags, Newton iterations, line searches, factorizations), each checked as
    written: the shim starts them at -1 (kUnset), which no write produces, so a missing write fails here"""
    o = np.full(4, -2, np.int32)
    lib.adj_shim_status(PI(o))
    fl, niter, nls, nfact = (int(x) for x in o)
    assert 0 <= fl <= KFLAG_ALL and niter >= 0 and nls >= 0 and nfact >= 0, f"k_post's status words not written: {o.tolist()}"
    return fl, niter, nls, nfact


def _shim_step(lib, L, q, v, w, tau):
    out = _SJ._shim_step(lib, L, q, v, w, tau)
    _status(lib)
    return out


def _shim_vjp(lib, L, q, v, w, tau, bq1, bv1, ba1):
    out = _SJ._shim_vjp(lib, L, q, v, w, tau, bq1, bv1, ba1)
    _status(lib)
    return out


def _x14(B):
    return pathlib.Path(B["hdr"]["x14"]).read_text()


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler, the generator and the tangent chart

def test_header_and_root(bodies, tmp_path):
    """every body's root is body 1 with its joint type, the only body under the world, and its x14 header defines D16_BODY_NOFREE_ROOT
    and D16_BODY_BALLS (with the ball tables: BALL_ROOT's ball root is ball 0 at q[0]) and the markers its other features need; the
    generator refuses a free joint below a non-free root"""
    for name, B in bodies.items():
        L, text = B["law"], _x14(B)
        assert L["bodies"][1]["jtype"] == ROOTS[name] and [i for i, b in enumerate(L["bodies"]) if b["parent"] == 0] == [1], name
        for mk in ("D16_BODY_NOFREE_ROOT", "D16_BODY_BALLS", *MARKERS[name]):
            assert re.search(rf"^#define {mk}$", text, re.M), (name, mk)
        nball = sum(b["jtype"] == "ball" for b in L["bodies"])
        bq = [int(x) for x in re.search(r"constexpr int kBallQ\[\d+\] = \{([^}]*)\}", text).group(1).split(",")]
        assert bq[:nball] == [b["qadr"] for b in L["bodies"] if b["jtype"] == "ball"], (name, bq)
    assert re.search(r"constexpr int kBallQ\[1\] = \{0\};", _x14(bodies["BALL_ROOT"]))
    assert "D16_BODY_FAN4" not in _x14(bodies["HINGE_ROOT"]) and "D16_BODY_SLIDE" not in _x14(bodies["BALL_ROOT"])
    bad = json.loads(pathlib.Path(bodies["HINGE_ROOT"]["c"]["law"]).read_text())
    hip = next(k for k, b in enumerate(bad["bodies"]) if b.get("joint_name") == "hip")
    bad["bodies"][hip]["jtype"] = "free"
    (tmp_path / "bad.json").write_bytes(json.dumps(bad).encode())
    with pytest.raises(AssertionError, match="a free joint is the root's only"):
        gen14.x14_header(tmp_path / "bad.json", tmp_path)


ONE_LINK = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="link0" pos="0 0 0.974">
      <joint name="root" axis="0 1 0"/>
      <inertial pos="0 0 -0.15" mass="2" diaginertia="0.03 0.03 0.01"/>
      <geom name="foot" type="sphere" pos="0 0 -0.35" size="0.04"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_single_moving_body_refused(bodies, tmp_path):
    """a root other than a free joint that is the only moving body (a one-link pendulum: NB 2) is refused by the compiler and by the
    generator: the adjoint's scan holds the bodies below the root (scan14.h, NB - 2 slots), which would be zero-length arrays"""
    x = tmp_path / "one_link.xml"
    x.write_bytes((HEAD.format(name="one_link", gravity=f"0 0 -{G}") + ONE_LINK).encode())
    msg = r"a root other than a free joint needs a second moving body below it"
    with pytest.raises(AssertionError, match=msg + r" \(one engine body per joint; 1 joint\)"):
        mjcf.compile(x, tmp_path / "out", nsub=5, name="one_link")
    bad = json.loads(pathlib.Path(bodies["HINGE_ROOT"]["c"]["law"]).read_text())
    bad["bodies"] = bad["bodies"][:2]   # the world and the hinge root alone
    (tmp_path / "one.json").write_bytes(json.dumps(bad).encode())
    with pytest.raises(AssertionError, match=msg + r" \(NB 2\)"):
        gen14.x14_header(tmp_path / "one.json", tmp_path)


def _old_chart(C, q1, g, gt):
    """engine/step14.py's q_cot_to_tangent and tangent_cot_to_q before this change (the quaternion block run unconditionally on
    index tensors of shape [0]): the planted fault of a chart that assumes a quaternion"""
    import torch
    L = lambda x: torch.tensor(x, dtype=torch.long)  # noqa: E731
    lq, lt = L(C.lin_q), L(C.lin_t)
    qq, qt = L([[qa + k for k in range(4)] for qa, _ in C.quats]), L([[da + k for k in range(3)] for _, da in C.quats])
    conj = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q1.dtype)
    from diffneusim.engine.step14 import _qmul as qm
    out = torch.empty(g.shape[0], C.nv, dtype=g.dtype)
    out[:, lt] = g[:, lq]
    r = qm(q1[:, qq] * conj, g[:, qq])
    out[:, qt] = 0.5 * r[..., 1:]
    out2 = torch.empty(gt.shape[0], C.nq, dtype=gt.dtype)
    out2[:, lq] = gt[:, lt]
    Q = q1[:, qq]
    rr = torch.linalg.norm(Q, dim=-1, keepdim=True)
    out2[:, qq] = (2.0 / rr) * qm(Q / rr, torch.nn.functional.pad(gt[:, qt], (1, 0)))
    return out, out2


@pytest.mark.parametrize("name", ["HINGE_ROOT", "PLANAR_Y", "CARTPOLE", "BALL_ROOT"])
def test_chart14_without_a_root_quaternion(bodies, name):
    """Chart14 maps every coordinate once (a hinge or slide root additive, a ball root as a quaternion); with no quaternion at all the
    two conversions are the identity on the coordinates, where the previous chart code raises (its planted fault); with BALL_ROOT's ball
    root the conversions agree with the chart's definitions (out: 1/2 Im(conj(q1) (x) g), in: 2 q (x) (0, delta-bar) at a unit q)"""
    import torch
    from diffneusim.engine.step14 import Chart14, q_cot_to_tangent, tangent_cot_to_q
    B = bodies[name]
    L = B["law"]
    C = Chart14(L)
    st = _states(B, 3, 51)
    q = torch.tensor(np.array([x for x, _ in st]), dtype=torch.float64)
    rng = np.random.default_rng(52)
    g = torch.tensor(rng.normal(size=(3, L["nq"])), dtype=torch.float64)
    gt = torch.tensor(rng.normal(size=(3, L["nv"])), dtype=torch.float64)
    t, r = q_cot_to_tangent(C, q, g), tangent_cot_to_q(C, q, gt)
    if name != "BALL_ROOT":
        assert C.quats == [] and L["nq"] == L["nv"]
        assert torch.equal(t, g) and torch.equal(r, gt), name   # every coordinate additive, at its own address
        with pytest.raises(RuntimeError):
            _old_chart(C, q, g, gt)
        return
    assert C.quats == [(0, 0)]
    qn = q.numpy()
    for w in range(3):   # the ball root's chart against the definition (q unit)
        qc = qn[w, 0:4] * [1.0, -1.0, -1.0, -1.0]
        assert np.allclose(t[w, 0:3].numpy(), 0.5 * _qmul(qc, g[w, 0:4].numpy())[1:], atol=TOL, rtol=0)
        assert np.allclose(r[w, 0:4].numpy(), 2.0 * _qmul(qn[w, 0:4], np.r_[0.0, gt[w, 0:3].numpy()]), atol=TOL, rtol=0)
        assert torch.equal(t[w, 3:], g[w, 4:]) and torch.equal(r[w, 4:], gt[w, 3:])
    old_t, old_r = _old_chart(C, q, g, gt)   # with a quaternion the previous code and this one agree
    assert torch.equal(old_t, t) and torch.equal(old_r, r)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the CPU law against MuJoCo

def _rows_against_mujoco(B, s, states):
    """the CPU law's limit and contact rows at the states against MuJoCo's efc rows on the fused model (test_slide_joints.py's
    matching); returns the worst relative errors and the numbers of rows, limit rows and contacts"""
    L, m = B["law"], B["m"]
    rows, nrow, nlim, ncon = {}, 0, 0, 0
    mm = copy.deepcopy(m)
    mm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE   # efc_J as [nefc, nv]
    gname = [g["name"] for g in L["geoms"]]
    for q, v in states:
        r = s.rows(q, v)
        d = mujoco.MjData(mm)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(mm, d)
        J = d.efc_J.reshape(d.nefc, mm.nv)
        assert len(r["type"]) == d.nefc, (len(r["type"]), d.nefc)
        lim_e = [k for k in range(len(r["type"])) if r["type"][k] == 3]
        lim_m = [k for k in range(d.nefc) if int(d.efc_type[k]) == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)]
        assert len(lim_e) == len(lim_m)
        for a, b in zip(lim_e, lim_m):
            for f, x, y in (("lim_J", r["J"][a], J[b]), ("lim_aref", r["aref"][a], d.efc_aref[b]), ("lim_R", r["R"][a], d.efc_R[b]),
                            ("lim_D", r["D"][a], d.efc_D[b]), ("lim_diagA", r["diagA"][a], d.efc_diagA[b])):
                rows[f] = max(rows.get(f, 0), _rel(x, y))
            rows["lim_pos"] = max(rows.get("lim_pos", 0), abs(r["pos"][a] - d.efc_pos[b]))
        nlim += len(lim_e)
        con, mjc, used = r["con"], d.contact[:d.ncon], set()
        assert len(con["pair"]) == d.ncon, (len(con["pair"]), d.ncon)
        for c in range(len(con["pair"])):
            p = L["pairs"][con["pair"][c]]
            names = (gname[p["g1"]], gname[p["g2"]])
            hit = [i for i in range(d.ncon) if i not in used and (mm.geom(int(mjc[i].geom[0])).name, mm.geom(int(mjc[i].geom[1])).name) == names
                   and np.allclose(mjc[i].pos, con["pos"][c], atol=1e-9)]
            assert len(hit) == 1, (names, con["pos"][c])
            used.add(hit[0])
            mr = [k for k in range(d.nefc) if d.efc_id[k] == hit[0] and int(d.efc_type[k]) in CONTACT_ROWS]
            er = [k for k in range(len(r["type"])) if r["type"][k] in (5, 6) and r["id"][k] == c]
            assert len(mr) == len(er) > 0
            for a, b in zip(er, mr):
                for f, x, y in (("J", r["J"][a], J[b]), ("aref", r["aref"][a], d.efc_aref[b]), ("R", r["R"][a], d.efc_R[b]),
                                ("D", r["D"][a], d.efc_D[b])):
                    rows[f] = max(rows.get(f, 0), _rel(x, y))
        ncon += len(con["pair"])
        nrow += len(r["type"])
    return rows, nrow, nlim, ncon


@pytest.mark.parametrize("name", sorted(BODIES))
def test_cpu_law_against_mujoco(bodies, name):
    """the CPU law at random states against MuJoCo on the file as written: every body's frame, every geom's, M, bias, passive and
    qacc_smooth; near the floor the contacts and the limit and contact rows against MuJoCo's efc rows on the fused model; one substep
    against mj_step (test_mjcf_compiler.py's checks, with its tolerances). Every body has contacts; HINGE_ROOT, CARTPOLE and BALL_ROOT
    have limit rows"""
    B = bodies[name]
    s, L, raw, m = _soft(B), B["law"], B["raw"], B["m"]
    last = mjcf.tree(m, {})[5]
    worst = {}
    for q, v in _states(B, 20, 1) + _states(B, 10, 4, low=True):
        o = s.smooth(q, v)
        d = mujoco.MjData(raw)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(raw, d)
        for b in range(1, m.nbody):
            rb, e = raw.body(m.body(b).name).id, last[b]
            worst["xpos"] = max(worst.get("xpos", 0), _rel(o["xpos"][e], d.xpos[rb]))
            worst["xmat"] = max(worst.get("xmat", 0), _rel(_mat(o["xquat"][e]), d.xmat[rb].reshape(3, 3)))
        for g in L["geoms"]:
            rg = raw.geom(g["name"]).id
            R, p = _mat(o["xquat"][g["body"]]), o["xpos"][g["body"]]
            worst["geom_xpos"] = max(worst.get("geom_xpos", 0), _rel(p + R @ g["pos"], d.geom_xpos[rg]))
        M = np.zeros((raw.nv, raw.nv))
        mujoco.mj_fullM(raw, d, M)
        for k, x, y in (("M", o["M"], M), ("bias", o["bias"], d.qfrc_bias), ("passive", o["passive"], d.qfrc_passive),
                        ("qacc_smooth", o["qacc_smooth"], d.qacc_smooth)):
            worst[k] = max(worst.get(k, 0), _rel(x, y))
    print(name, "smooth", {k: f"{x:.1e}" for k, x in worst.items()})
    assert all(x < TOL for x in worst.values()), worst
    rows, nrow, nlim, ncon = _rows_against_mujoco(B, s, _states(B, 40, 2, low=True) + _states(B, 20, 9))
    print(name, "rows", nrow, "limit rows", nlim, "contacts", ncon, {k: f"{x:.1e}" for k, x in rows.items()})
    assert all(x < TOL_ROWS for x in rows.values()), rows
    assert ncon >= 10, ncon
    if name in ("HINGE_ROOT", "CARTPOLE", "BALL_ROOT"):
        assert nlim >= 5, nlim
    w = 0.0
    for q, v in _states(B, 10, 3, low=True):
        _, v1, _, _ = s.substep(q, v, np.zeros(L["nv"]))
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_step(m, d)
        w = max(w, _rel(v1, d.qvel))
    print(name, f"substep qvel {w:.1e}")
    assert w < TOL_STEP, w


def test_planar_toy_y_up_equals_z_up(bodies):
    """PLANAR_Y and PLANAR_Z (the same toy turned by 90 degrees about x, gravity with it) at equal coordinates: equal M, bias, passive and
    qacc_smooth (test_mjcf_compiler.py's float64 tolerance), equal contact and row counts, and one substep equal within the substep's
    tolerance against MuJoCo"""
    Y, Z = bodies["PLANAR_Y"], bodies["PLANAR_Z"]
    sy, sz = _soft(Y), _soft(Z)
    assert Y["law"]["nq"] == Z["law"]["nq"] == 7
    worst, nrows = {}, 0
    for q, v in _states(Y, 10, 61) + _states(Y, 10, 62, low=True):
        oy, oz = sy.smooth(q, v), sz.smooth(q, v)
        for k in ("M", "bias", "passive", "qacc_smooth"):
            worst[k] = max(worst.get(k, 0), _rel(oz[k], oy[k]))
        ry, rz = sy.rows(q, v), sz.rows(q, v)
        assert list(ry["type"]) == list(rz["type"]), (ry["type"], rz["type"])
        nrows += len(ry["type"])
        _, vy, _, _ = sy.substep(q, v, np.zeros(7))
        _, vz, _, _ = sz.substep(q, v, np.zeros(7))
        worst["substep_v"] = max(worst.get("substep_v", 0), _rel(vz, vy))
    print("PLANAR_Y vs PLANAR_Z", {k: f"{x:.1e}" for k, x in worst.items()}, "rows", nrows)
    assert all(worst[k] < TOL for k in ("M", "bias", "passive", "qacc_smooth")), worst
    assert worst["substep_v"] < TOL_STEP and nrows > 0, worst


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. kernel P, L2 and k_post against the CPU law and MuJoCo; the CPU engine in float32 against float64

def _fwd_errors(B, lib, n=6):
    """the shim's untaped substep against the CPU law's (q in the tangent chart, v and a* relative) at states with and without
    contacts, and against mj_step at zero force"""
    s, L = _soft(B), B["law"]
    rng = np.random.default_rng(11)
    e = {"q": 0.0, "v": 0.0, "a": 0.0}
    for q, v in _states(B, n, 5, low=True) + _states(B, n, 6):
        w, tau = rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"])
        q1, v1, a1, _ = _shim_step(lib, L, q, v, w, tau)
        rq1, rv1, ra1, _ = s.substep(q, v, w, tau)
        e["q"] = max(e["q"], float(np.max(np.abs(_diff_q(L, rq1, q1)))))
        e["v"] = max(e["v"], _rel(v1, rv1))
        e["a"] = max(e["a"], _rel(a1, ra1))
    mj = {"q": 0.0, "v": 0.0}
    for q, v in _states(B, 4, 7, low=True):
        d = mujoco.MjData(B["m"])
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_step(B["m"], d)
        q1, v1, _, _ = _shim_step(lib, L, q, v, np.zeros(L["nv"]), np.zeros(L["nv"]))
        mj["q"] = max(mj["q"], float(np.max(np.abs(_diff_q(L, d.qpos, q1)))))
        mj["v"] = max(mj["v"], float(np.max(np.abs(v1 - d.qvel))))
    return e, mj


@pytest.mark.parametrize("name", sorted(BODIES))
def test_kernels_against_cpu_law_and_mujoco(bodies, name):
    """the rigid substep through kernel P (the world parent's branch), L2 and k_post (no free root block, the ball lanes without the
    root's) in float64 against the CPU law and against mj_step (test_ball_tables.py's tolerances)"""
    B = bodies[name]
    e, mj = _fwd_errors(B, _shim(B))
    print(name, "kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()}, "vs mj_step", {k: f"{x:.1e}" for k, x in mj.items()})
    assert e["q"] < TOL_FWD and e["v"] < TOL_FWD and e["a"] < TOL_FWD, e
    assert mj["q"] < TOL_MJ_Q and mj["v"] < TOL_MJ_V, mj


def _cpu_lib(B, flags=()):
    hdr = B["hdr"]
    return cpu_lib.build(hdr["tag"], flags=["-DD16_X14_MILLARD", *flags], no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])


def _cpu_engine(B, flags=(), n=4):
    st = _states(B, n, 8, low=True)
    lib = _cpu_lib(B, flags)
    r = _run_py(CPU_ENGINE.format(q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st], case=str(B["c"]["case"]), lib=str(lib)))
    return st, r


@pytest.mark.parametrize("name", sorted(BODIES))
def test_cpu_engine_float32_against_float64(bodies, name):
    """the CPU engine (the shipped launch sequence with muscles), three control steps in float32 against float64 (test_ball_tables.py's
    tolerances), printed in absolute and in the relative form diff / (1 + |float64|) of tests/test_split_gpu.py"""
    B = bodies[name]
    st, r = _cpu_engine(B)
    q64, q32 = np.array(r["torch.float64"]["q"]), np.array(r["torch.float32"]["q"])
    v64, v32 = np.array(r["torch.float64"]["v"]), np.array(r["torch.float32"]["v"])
    dq, dv = float(np.max(np.abs(q32 - q64))), float(np.max(np.abs(v32 - v64)))
    print(name, f"CPU engine f32 vs f64 dq {dq:.2e} dv {dv:.2e} relative dq {dq / (1 + np.abs(q64).max()):.2e} "
          f"dv {dv / (1 + np.abs(v64).max()):.2e}")
    assert dq < TOL_F32_Q and dv < TOL_F32_V, (dq, dv)


ROLLOUT = """
import json, torch
from diffneusim.engine import cpu14, divergence
q = torch.tensor({q!r}, dtype=torch.float64); v = torch.tensor({v!r}, dtype=torch.float64); w = torch.zeros_like(v)
out = {{}}
for dt in (torch.float64, torch.float32):
    E = cpu14.CpuEngine14(q.shape[0], dt, {case!r}, {lib!r})
    a = torch.full((q.shape[0], E.E.nm), 0.15, dtype=dt); u = torch.full((q.shape[0], E.E.nm), 0.25, dtype=dt)
    lce = E.equil_lce(q.to(dt), torch.as_tensor(E.case["lopt"], dtype=dt)[None].expand(q.shape[0], -1).clone(), a,
                      torch.ones(q.shape[0], dtype=torch.bool))
    o = dict(qpos=q.to(dt), qvel=v.to(dt), warm=w.to(dt), lce=lce, a=a)
    traj = []
    with torch.no_grad():
        for k in range({steps}):
            o = E.control_step(o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"], u)
            assert bool(divergence.ok(o["qpos"], o["qvel"], o["lce"], o["a"]).all()), (str(dt), k)
            traj.append(dict(q=o["qpos"].double().tolist(), v=o["qvel"].double().tolist()))
    out[str(dt)] = traj
print("RESULT " + json.dumps(out))
"""


def test_planar_toy_float32_rollout(bodies):
    """the planar toy's float32 rollout against float64 over 25 control steps (0.25 s, muscles on, feet on the floor) in the CPU engine,
    printed per step (absolute and relative to 1 + |float64|): the reference point O = xpos[1] of a planar root is the root chain's first
    body, which travels with the slides. Both runs stay finite and within the divergence check; no bar is set on the difference, which
    contacts make chaotic over a window"""
    for name in ("PLANAR_Y", "PLANAR_Z"):
        B = bodies[name]
        st = _states(B, 4, 8, low=True)
        lib = _cpu_lib(B)
        r = _run_py(ROLLOUT.format(q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st], case=str(B["c"]["case"]), lib=str(lib),
                                   steps=25))
        rows = []
        for k, (a, b) in enumerate(zip(r["torch.float64"], r["torch.float32"])):
            q64, q32, v64, v32 = (np.array(x) for x in (a["q"], b["q"], a["v"], b["v"]))
            rows.append((k + 1, float(np.abs(q32 - q64).max()), float(np.abs(q32 - q64).max() / (1 + np.abs(q64).max())),
                         float(np.abs(v32 - v64).max()), float(np.abs(v32 - v64).max() / (1 + np.abs(v64).max()))))
        print(name, "f32 rollout (step, dq, dq rel, dv, dv rel):", " ".join(f"[{k} {a:.1e} {b:.1e} {c:.1e} {d:.1e}]" for k, a, b, c, d in rows[::4]))


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the adjoint

def _adj_states(B):
    """two states per body: near the floor, the one of 40 with the most contact rows (then the most limit rows), and one away from
    it"""
    L = B["law"]
    rng = np.random.default_rng(13)
    s = _soft(B)

    def score(qv):
        r = s.rows(*qv)
        return (sum(1 for t in r["type"] if t in (5, 6)), sum(1 for t in r["type"] if t == 3))
    low = max(_states(B, 40, 21, low=True), key=score)
    lim = max(_states(B, 40, 23), key=lambda qv: score(qv)[1])
    out = []
    for q, v in (low, lim, _states(B, 1, 22)[0]):
        out.append((q, v, rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"])))
    return out


def _adj_errors(B, lib, fd=True):
    """the shim's VJP against the CPU law's (s14_substep_vjp), a dot test against the CPU law's JVP along random tangents, and
    central differences of the shim's step per input; the worst relative errors and the rows' counts"""
    s, L = _soft(B), B["law"]
    nv = L["nv"]
    rng = np.random.default_rng(17)
    e = {"ref": 0.0, "dot": 0.0, "fd": 0.0}
    nrows = []
    for q, v, w, tau in _adj_states(B):
        bq1, bv1, ba1 = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
        qb, vb, tb, fl = _shim_vjp(lib, L, q, v, w, tau, bq1, bv1, ba1)
        nrows.append((int(fl[2]), int(fl[3])))
        rqb, rvb, rtb, rfl = _soft_vjp(s, q, v, w, tau, bq1, bv1, ba1)
        assert rfl[0] == 0, rfl
        for x, y in ((qb, rqb), (vb, rvb), (tb, rtb)):
            e["ref"] = max(e["ref"], float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y)))))
        for _ in range(3):   # <J t, y> = <t, J' y>
            tq, tv, tt = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
            oq, ov, oa, jfl = _soft_jvp(s, q, v, w, tau, tq, tv, tt)
            assert jfl[0] == 0, jfl
            lhs = float(bq1 @ oq + bv1 @ ov + ba1 @ oa)
            rhs = float(tq @ qb + tv @ vb + tt @ tb)
            e["dot"] = max(e["dot"], abs(lhs - rhs) / max(1.0, abs(lhs)))
        if not fd:
            continue
        def step(qq, vv, tt):  # noqa: E306
            q1, v1, a1, _ = _shim_step(lib, L, qq, vv, w, tt)
            return q1, v1, a1
        fdq, fdv, fdt = np.zeros(nv), np.zeros(nv), np.zeros(nv)
        for j in range(nv):
            dd = np.zeros(nv)
            dd[j] = FD_EPS
            for out, (ap, am) in ((fdq, (step(_perturb_q(L, q, dd), v, tau), step(_perturb_q(L, q, -dd), v, tau))),
                                  (fdv, (step(q, v + dd, tau), step(q, v - dd, tau))),
                                  (fdt, (step(q, v, tau + dd), step(q, v, tau - dd)))):
                out[j] = (bq1 @ _diff_q(L, am[0], ap[0]) + bv1 @ (ap[1] - am[1]) + ba1 @ (ap[2] - am[2])) / (2 * FD_EPS)
        for x, y in ((qb, fdq), (vb, fdv), (tb, fdt)):
            e["fd"] = max(e["fd"], float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y)))))
    return e, nrows


@pytest.mark.parametrize("name", sorted(BODIES))
def test_adjoint_against_cpu_law_dot_test_and_central_differences(bodies, name):
    """the host adjoint (the taped record's reverse, shell14_adj.h) with the generic root block against the CPU law's VJP (1e-10), a dot
    test against its JVP, and central differences per input (1e-5): test_ball_tables.py's tolerances. The first state has contacts,
    the second (HINGE_ROOT, CARTPOLE, BALL_ROOT) limit rows"""
    B = bodies[name]
    e, nrows = _adj_errors(B, _shim(B))
    print(name, "adjoint", {k: f"{x:.1e}" for k, x in e.items()}, "(contacts, limits) per state", nrows)
    assert e["ref"] < TOL_ADJ_REF and e["dot"] < TOL_ADJ_REF and e["fd"] < TOL_ADJ_FD, e
    assert nrows[0][0] > 0, nrows
    if name in ("HINGE_ROOT", "CARTPOLE", "BALL_ROOT"):
        assert nrows[1][1] > 0, nrows


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. the muscle path queries against MuJoCo

@pytest.mark.parametrize("name", ["HINGE_ROOT", "PLANAR_Y"])
def test_transmission_against_mujoco_and_tau(bodies, name):
    """dn.actuator_length and dn.actuator_moment against MuJoCo's actuator_length and actuator_moment (1e-14, test_transmission.py),
    except PLANAR_Y's moving via point's muscle (MuJoCo's site is fixed; at angle 0 the paths agree); -R' F equal bit for bit to the muscle
    stage's tau (tests/data/kmus_stage_shim.cpp) in float32 and float64; the body build's quaternion addresses (d16_body.QUATS) hold no
    root quaternion"""
    from test_transmission import _build_kmus_shim_code
    B = bodies[name]
    st = _states(B, 12, 31)
    mv = B["raw"].actuator(MOVING_MUSCLE[name]).id if name in MOVING_MUSCLE else -1
    code = _build_kmus_shim_code() + f"""
import json
import mujoco, numpy as np, torch
import diffneusim as dn
m = dn.Model.load({str(B['c']['body_dir'])!r})
from diffneusim.engine import d16_body
raw = mujoco.MjModel.from_xml_path({str(B['xml'])!r})
qs = np.array({[q.tolist() for q, _ in st]!r})
q64 = torch.tensor(qs, dtype=torch.float64)
keep = [k for k in range(raw.nu) if k != {mv}]
L, R = dn.transmission(m, q64)
wl = wr = 0.0
for i, q in enumerate(qs):
    d = mujoco.MjData(raw)
    d.qpos[:] = q
    mujoco.mj_forward(raw, d)
    Rm = np.zeros((raw.nu, raw.nv))
    mujoco.mju_sparse2dense(Rm, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    wl = max(wl, float(np.max(np.abs(L[i].numpy()[keep] - d.actuator_length[keep]) / d.actuator_length[keep])))
    wr = max(wr, float(np.max(np.abs(R[i].numpy()[keep] - Rm[keep])) / np.max(np.abs(Rm[keep]))))
L_shim, sinfo = build_kmus_shim(m)
rng = np.random.default_rng(5)
n = q64.shape[0]
lce = np.repeat(m.case["lopt"][None], n, 0) * rng.uniform(0.85, 1.15, (n, m.nmus))
a, u = rng.uniform(0.05, 0.8, (n, m.nmus)), rng.uniform(0.05, 0.9, (n, m.nmus))
bits = []
for dt_np, qt in ((np.float64, q64), (np.float32, q64.float())):
    _, Rd = dn.transmission(m, qt)
    tau_k, _, _, F_k = run_kmus_shim(L_shim, m, qt.numpy(), lce.astype(dt_np), a.astype(dt_np), u.astype(dt_np), m.timestep)
    bits.append(bool(same_bits(tau_in_kmus_order(Rd.numpy(), F_k, m.case), tau_k)) and float(np.abs(tau_k).max()) > 0)
print("RESULT " + json.dumps(dict(wl=wl, wr=wr, bits=bits, quats=list(d16_body.QUATS))))
"""
    r = _run_py(code)
    print("muscle paths", name, {k: (f"{x:.1e}" if isinstance(x, float) else x) for k, x in r.items()})
    assert r["wl"] < TOL_PATH and r["wr"] < TOL_PATH, r
    assert r["bits"] == [True, True], r
    assert r["quats"] == [], r


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. nvcc device compilation

def test_nvcc_device_compile(bodies, tmp_path):
    """CUDA device compilation (nvcc -c, no GPU execution) of kernel P, L2, k_post, the muscle stage and the adjoint for every body:
    test_ball_tables.py's check"""
    from concurrent.futures import ThreadPoolExecutor
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if pathlib.Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if nvcc is None:
        pytest.skip("nvcc not available")

    def compile_one(name):
        hdr = bodies[name]["hdr"]
        cu = tmp_path / f"check_{name}.cu"
        cu.write_bytes((
            f'#include "soft/gpu/generated/{hdr["body"].name}"\n'
            '#include "soft/gpu/body14.cuh"\n'
            '#include "soft/gpu/kp14.cuh"\n'
            '#include "soft/gpu/l2x14.cuh"\n'
            '#include "soft/gpu/l3.cuh"\n'
            '#include "soft/gpu/k_mus.cuh"\n'
            '#include "soft/gpu/adj14.cuh"\n'
            'namespace {\n'
            '#include "soft/gpu/x14_engine_kernels.cuh"\n'
            '}\n'
            'void force_inst(float* pf, double* pd, l3::Args<float> af, l3::Args<double> ad, int* o, int* nb) {\n'
            '  kpre14<float, true><<<1, 32>>>(pf, pf, pf, pf, pf, o, 1, pf);\n'
            '  kpost14_f32<<<1, 32>>>(af, o, nb);\n'
            '  d16::adj14::k_adj14<float><<<1, 32>>>(pf, pf, 1, 1, 1, 1, 0.002f, pf, pf, pf, pf, pf, o, nullptr);\n'
            '  kpre14<double, true><<<1, 32>>>(pd, pd, pd, pd, pd, o, 1, pd);\n'
            '  kpost14_f64<<<1, 32>>>(ad, o, nb);\n'
            '  d16::adj14::k_adj14<double><<<1, 32>>>(pd, pd, 1, 1, 1, 1, 0.002, pd, pd, pd, pd, pd, o, nullptr);\n'
            '}\n'
        ).encode("utf-8"))
        cmd = [nvcc, "-c", "-O0", "-std=c++17", "-arch=sm_89", f'-DD16_BODY_HEADER="soft/gpu/generated/{hdr["body"].name}"',
               "-I", str(hdr["header_root"]), "-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"),
               "-I", str(PKG / "core" / "soft" / "gpu"), str(cu), "-o", str(tmp_path / f"check_{name}.o")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return name, r.returncode, r.stdout, r.stderr

    with ThreadPoolExecutor(max_workers=3) as ex:
        for name, rc, out, err in ex.map(compile_one, sorted(BODIES)):
            assert rc == 0, f"nvcc failed on {name}:\n{out}{err}"


# ---------------------------------------------------------------------------------------------------------------------------------
# 7. planted faults

@pytest.mark.parametrize("plant, name, check", [
    ("-DKP14_PLANT=4", "PLANAR_Y", "fwd"),     # k_post integrates a free root's q[0:7] on a non-free root (nq = 7)
    ("-DKP14_PLANT=4", "PLANAR_Z", "fwd"),
    ("-DKP14_PLANT=98", "BALL_ROOT", "fwd"),   # the ball lanes with the free root's layout: a root lane at q[3:7], ball k on lane k + 1
    ("-DX14ADJ_PLANT=95", "HINGE_ROOT", "adj"),   # the adjoint's non-free root block without the gravity in ao
    ("-DX14ADJ_PLANT=95", "CARTPOLE", "adj"),
    ("-DX14ADJ_PLANT=93", "PLANAR_Y", "adj"),  # a contact geom's lever arm about the world origin instead of O = xpos[1]
    ("-DX14ADJ_PLANT=94", "PLANAR_Y", "adj"),  # the gather reading three of the trunk's four descendants (scan14.h)
])
def test_planted_faults(bodies, plant, name, check):
    B = bodies[name]
    lib = _shim(B, [plant])
    if check == "fwd":
        e, _ = _fwd_errors(B, lib)
        print(plant, name, "kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()})
        assert max(e.values()) > TOL_FWD, e
    else:
        e, _ = _adj_errors(B, lib, fd=False)
        print(plant, name, "adjoint", {k: f"{x:.1e}" for k, x in e.items()})
        assert e["ref"] > TOL_ADJ_REF and e["dot"] > TOL_ADJ_REF, e
