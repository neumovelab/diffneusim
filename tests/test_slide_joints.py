"""Slide joints (MuJoCo's mjtJoint 2) in the 14x engine, CPU only, on three synthetic bodies compiled from MJCF by the compiler:

  S1  a free root with two hinge links (a leg with a foot sphere) and a slider limb (a pad sphere, a hinged tip below the slide), muscles
      from the trunk to the thigh and to the slider: slide dynamics under a free root, a slide in the middle of a chain, contacts on the
      slider's chain, a muscle row on a slide;
  S2  a free root and a body with [hinge z, slide x] (the slide's axis turned by the hinge) and a hinged hand below, no gravity, spinning:
      the Coriolis term 2 w x v_rel and the rotated axis;
  S3  a slide with limits (in metres, with a margin), a spring (springref), damping and armature beside a hinged leg: the limit rows and
      the passive paths.

  1. The compiler and the generator: a slide is joint type 2 and expanded-dof kind 3, and the x14 header gets D16_BODY_SLIDE (a header
     of a body without a slide gets no new line: tests/test_generated_headers.py regenerates every shipped header byte for byte).
  2. The CPU law (law14.h) against MuJoCo 3.16.0 at random states (frames, M, bias, passive, contacts and their limit and contact rows,
     one substep), with test_mjcf_compiler.py's tolerances.
  3. Kernel P, L2 and k_post (the rigid substep through the fiber shim, tests/data/shell14_adj_shim.cpp, untaped and taped) against the
     CPU law and against MuJoCo's mj_step; the CPU engine (three control steps, muscles on) in float32 against float64. The tolerances
     are test_ball_tables.py's.
  4. The adjoint (shell14_adj.h's host reverse: tree14_adj.h with the slide's linear channel) against the CPU law's VJP (s14_substep_vjp:
     the transpose of jvp14.h's forward Dual), a dot test <J t, y> = <t, J' y> against the CPU law's JVP (s14_substep_jvp), and central
     differences per input (q's tangent, v, tau), at states with active limits and contacts and on the spinning S2. test_ball_tables.py's
     tolerances.
  5. The muscle path queries on S1: dn.actuator_length and dn.actuator_moment against MuJoCo's actuator_length and actuator_moment (test_transmission.py's
     tolerance), and -R' F equal bit for bit to the muscle stage's torque (tests/data/kmus_stage_shim.cpp).
  6. Planted faults, each failing its named check: kernel P reading a slide as a ball (KP14_PLANT 1), the slide's axis without its
     frame's rotation (KP14_PLANT 2), the slide's contact column from the world axis EK (KP14_PLANT 3), kernel P without the Coriolis term
     (KP14_PLANT 91), the adjoint without it (X14ADJ_PLANT 91), without a slide's own couple (96), without the rbar term of its pose
     cotangent (97), the CPU engine's hinge_qadr without the slides (X14CPU_PLANT 2), the moment arm's sign flipped in the case table
     (92), the generator reading a slide as a hinge.

    python -m pytest tests/test_slide_joints.py -s
"""
import copy
import ctypes
import json
import math
import os
import pathlib
import re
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
from diffneusim.model import body_info, mjcf, read_model  # noqa: E402

if "D16_BODY" not in dno.OPTIONS:   # Soft14's import names a body build; every test here passes its own law
    dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim import _cache  # noqa: E402
from diffneusim.engine import build_tag as BT  # noqa: E402
from diffneusim.engine import cpu_lib, gen14, gen_body  # noqa: E402
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from test_mjcf_muscles import MILLARD  # noqa: E402

TOL = 1e-12          # test_mjcf_compiler.py: float64 round-off, relative to each quantity's scale
TOL_ROWS = 1e-11     # test_mjcf_compiler.py test_contacts_and_rows
TOL_STEP = 1e-9      # test_mjcf_compiler.py test_substep_against_mujoco (qvel)
TOL_FWD = 1e-12      # test_ball_tables.py test_forward_physics_vs_soft14_and_mujoco: the shim's substep against Soft14
TOL_MJ_Q, TOL_MJ_V = 1e-11, 1e-9   # the same test: the shim's substep against mj_step
TOL_F32_Q, TOL_F32_V = 2e-4, 5e-3  # the same test: the CPU engine's float32 against float64 over three control steps
TOL_ADJ_REF, TOL_ADJ_FD = 1e-10, 1e-5   # test_ball_tables.py test_adjoint_vjp_vs_soft14_and_finite_diff
FD_EPS = 3e-6                            # the same test's central-difference step
TOL_PATH = 1e-14                         # test_transmission.py: lengths and moment arms against MuJoCo
KFLAG_ERR = 1 | 4 | 32 | 64              # l3.cuh: overflow, cap, rank loss, hand order (test_ball_tables.py)
CONTACT_ROWS = (int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL), int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))  # noqa: E731
PI = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))  # noqa: E731

HEAD = """<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14"{gravity}><flag eulerdamp="disable"/></option>
  <default><joint armature="0.01" damping="0.2"/><geom contype="1" conaffinity="1" friction="0.9 0.01 0.001"/></default>
  <worldbody>
"""
MUSCLE = ('    <general name="{n}" tendon="t_{n}" dyntype="muscle" gaintype="muscle" biastype="muscle" dynprm="0.01 0.04 0.1" '
          'gainprm="0.75 1.05 300 200 0.5 1.6 1.5 1.3 1.2" biasprm="0.75 1.05 300 200 0.5 1.6 1.5 1.3 1.2" actearly="true" lengthrange="0.01 2"/>')
ACT = ('[actuator.{n}]\noptimal_fiber_length = 0.14\ntendon_slack_length = 0.12\npennation_angle_at_optimal = 0.15\n'
       'max_contraction_velocity = 10.0\nfiber_damping = 0.1\nignore_tendon_compliance = false\ncurves = "opensim_damped"\n\n')

S1 = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="trunk" pos="0 0 1.0" quat="0.98 0.1 0.05 0.1">
      <freejoint name="root"/>
      <inertial pos="0.01 0.02 -0.01" mass="5" fullinertia="0.05 0.06 0.04 0.001 -0.002 0.003"/>
      <site name="tr_a" pos="0.06 -0.1 -0.02"/>
      <site name="tr_b" pos="0.05 0.12 -0.03"/>
      <body name="thigh" pos="0 -0.1 -0.05" quat="0.95 0.2 0.1 -0.2">
        <joint name="hip" axis="0 1 0" range="-1.2 1.2"/>
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.005"/>
        <site name="th_s" pos="0.03 0 -0.15"/>
        <body name="shin" pos="0 0 -0.4">
          <joint name="knee" axis="0.2 0 1" range="-0.8 0.8"/>
          <inertial pos="0.01 0 -0.2" mass="1.2" diaginertia="0.02 0.021 0.003"/>
          <geom name="foot" type="sphere" pos="0 0 -0.4" size="0.04"/>
        </body>
      </body>
      <body name="slider" pos="0.05 0.12 -0.05" quat="0.9 0.3 0.2 0.1">
        <joint name="ext" type="slide" axis="0.2 0.3 -1" range="-0.25 0.35"/>
        <inertial pos="0.02 0 -0.15" mass="1.5" diaginertia="0.02 0.021 0.003"/>
        <site name="sl_s" pos="0.02 0.01 -0.2"/>
        <geom name="pad" type="sphere" pos="0 0 -0.45" size="0.05"/>
        <body name="tip" pos="0 0 -0.5">
          <joint name="tip_h" axis="1 0 0" range="-0.6 0.6"/>
          <inertial pos="0 0 -0.05" mass="0.4" diaginertia="0.002 0.002 0.001"/>
          <geom name="tip_g" type="sphere" pos="0 0 -0.1" size="0.03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_slide"><site site="tr_b"/><site site="sl_s"/></spatial>
    <spatial name="t_m_hip"><site site="tr_a"/><site site="th_s"/></spatial>
  </tendon>
"""
S2 = """    <body name="hub" pos="0 0 1">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="3" diaginertia="0.05 0.05 0.05"/>
      <site name="hub_s" pos="0.05 0 0.05"/>
      <body name="arm" pos="0.1 0 0" quat="0.96 0.1 0.2 0.15">
        <joint name="spin" axis="0 0 1"/>
        <joint name="reach" type="slide" axis="1 0 0"/>
        <inertial pos="0.05 0.02 0.01" mass="1.2" diaginertia="0.01 0.012 0.008"/>
        <site name="arm_s" pos="0.1 0 0.02"/>
        <body name="hand" pos="0.2 0.03 0">
          <joint name="wrist" axis="0 1 0"/>
          <inertial pos="0.04 0 0" mass="0.5" diaginertia="0.002 0.003 0.002"/>
        </body>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_reach"><site site="hub_s"/><site site="arm_s"/></spatial>
  </tendon>
"""
S3 = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="base" pos="0 0 0.8">
      <freejoint name="root"/>
      <inertial pos="0 0 0.02" mass="4" diaginertia="0.06 0.05 0.04"/>
      <site name="base_s" pos="0.04 0.02 0.03"/>
      <body name="piston" pos="0 0.05 -0.1" quat="0.97 0.15 -0.1 0.1">
        <joint name="stroke" type="slide" axis="0 0.3 -1" range="-0.1 0.15" margin="0.01" stiffness="40" springref="0.05" damping="1.5"
               armature="0.2" solreflimit="0.01 0.8"/>
        <inertial pos="0 0 -0.2" mass="1.5" diaginertia="0.02 0.02 0.004"/>
        <site name="pi_s" pos="0.02 0 -0.15"/>
        <geom name="pfoot" type="sphere" pos="0 0 -0.45" size="0.05"/>
      </body>
      <body name="leg" pos="0 -0.08 -0.05">
        <joint name="leg_h" axis="1 0 0" range="-0.7 0.7"/>
        <inertial pos="0 0 -0.2" mass="1.5" diaginertia="0.02 0.02 0.004"/>
        <geom name="lfoot" type="sphere" pos="0 0 -0.55" size="0.05"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_stroke"><site site="base_s"/><site site="pi_s"/></spatial>
  </tendon>
"""
BODIES = {"S1": (S1, ""), "S2": (S2, ' gravity="0 0 0"'), "S3": (S3, "")}
SLIDES = {"S1": ["ext"], "S2": ["reach"], "S3": ["stroke"]}


def _xml(name):
    body, grav = BODIES[name]
    muscles = re.findall(r'<spatial name="t_(m_\w+)"', body)
    return (HEAD.format(name=name.lower(), gravity=grav) + body + "  <actuator>\n" + "\n".join(MUSCLE.format(n=n) for n in muscles)
            + "\n  </actuator>\n</mujoco>\n"), "".join(ACT.format(n=n) for n in muscles) + MILLARD


def build_body(d, name):
    """compile body `name` into directory d: dict(name, c (mjcf.compile's output), xml, raw and m (MuJoCo's model as written and fused),
    law, hdr (gen_body.ensure_headers), slides (the law's slide bodies))"""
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
    sl = [i for i, b in enumerate(L["bodies"]) if b["jtype"] == "slide"]
    return dict(name=name, c=c, xml=x, raw=raw, m=m, law=L, hdr=hdr, slides=sl, dir=d)


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    return {name: build_body(tmp_path_factory.mktemp(name), name) for name in sorted(BODIES)}


# ---------------------------------------------------------------------------------------------------------------------------------
# helpers

def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b), initial=0.0) / max(1.0, float(np.max(np.abs(b), initial=0.0))))


def _mat(qt):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(qt, np.float64))
    return R.reshape(3, 3)


def _qmul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3], a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1], a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def _qexp(phi):
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        q = np.array([1.0, 0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2]])
        return q / np.linalg.norm(q)
    s = math.sin(0.5 * th) / th
    return np.array([math.cos(0.5 * th), phi[0] * s, phi[1] * s, phi[2] * s])


def _qlog_rel(q0, q1):   # delta with q1 = q0 (x) exp(delta) (the body-frame chart)
    dq = _qmul(np.array([q0[0], -q0[1], -q0[2], -q0[3]]), q1)
    if dq[0] < 0.0:
        dq = -dq
    v = dq[1:4]
    n = float(np.linalg.norm(v))
    return 2.0 * v if n < 1e-12 else (2.0 * math.atan2(n, dq[0]) / n) * v


def _perturb_q(L, q, delta):
    """q moved by a tangent delta [nv]: the free root's translation additive and its rotation q (x) exp(delta), hinges and slides
    additive (no balls in these bodies)"""
    qp = q.copy()
    qp[0:3] += delta[0:3]
    qp[3:7] = _qmul(q[3:7], _qexp(delta[3:6]))
    qp[3:7] /= np.linalg.norm(qp[3:7])
    for b in L["bodies"][2:]:
        assert b["jtype"] in ("hinge", "slide") and b.get("master_dadr", -1) < 0, b["jtype"]
        qp[b["qadr"]] += delta[b["dadr"]]
    return qp


def _diff_q(L, qm, qp):
    out = np.zeros(L["nv"])
    out[0:3] = qp[0:3] - qm[0:3]
    out[3:6] = _qlog_rel(qm[3:7], qp[3:7])
    for b in L["bodies"][2:]:
        out[b["dadr"]] = qp[b["qadr"]] - qm[b["qadr"]]
    return out


def _states(B, n, seed, low=False):
    """n random states (q, v): the engine's coordinates are MuJoCo's (one free root, no coupling); limited coordinates up to 0.05 past
    a bound; low: the root low enough for contacts. S2 spins (its hinge at 6 to 10 rad/s, the slide at up to 1 m/s)"""
    rng = np.random.default_rng(seed)
    L, m = B["law"], B["m"]
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jt = m.jnt_qposadr[j], mjcf.JNT[int(m.jnt_type[j])]
            if jt == "free":
                z = {"S1": rng.uniform(0.5, 0.8), "S3": rng.uniform(0.55, 0.75)}.get(B["name"], 1.0) if low else rng.uniform(1.1, 1.3)
                q[a:a + 3] = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), z]
                u = rng.normal(size=4) * [1, 0.15, 0.15, 1]
                q[a + 3:a + 7] = u / np.linalg.norm(u)
            else:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else ((-0.3, 0.3) if jt == "slide" else (-1.0, 1.0))
                q[a] = rng.uniform(lo - 0.05, hi + 0.05)
        v = rng.normal(size=m.nv)
        if B["name"] == "S2":
            spin = m.jnt_dofadr[m.joint("spin").id]
            v[spin] = rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 10.0)
        out.append((q, v))
    return out


def _soft(B):
    return Soft14(B["c"]["law"])


def _shim(B, flags=()):
    """tests/data/shell14_adj_shim.cpp for the body's headers, with extra -D flags (the plants); the build cache keys on the flags"""
    hdr = B["hdr"]
    cxx = os.environ.get("CXX", "c++")
    hroot = pathlib.Path(hdr["header_root"]).resolve()
    fl = ["-std=c++17", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", f'-DD16_BODY_HEADER="soft/gpu/generated/{hdr["body"].name}"', *flags]
    src = ROOT / "tests" / "data" / "shell14_adj_shim.cpp"
    base = [src, PKG / "core" / "cpu_engine" / "fiber" / "cuda_runtime.h", PKG / "core" / "soft" / "gpu" / "adj14.cuh"]
    tag = BT.tag(PKG, base, fl + _cache.compiler(cxx), extra_headers=hdr["headers"], include_dirs=(hroot,))
    out = _cache.root() / "shell14_adj_shim" / tag
    so = out / f"libadj_shim_{hdr['tag']}.so"
    if not so.exists():
        out.mkdir(parents=True, exist_ok=True)
        lines = (PKG / "core" / "soft" / "gpu" / "adj14.cuh").read_text().splitlines()   # adj14.cuh's TL14 block (core/cpu_engine/build.sh)
        s = next(i for i, ln in enumerate(lines) if ln.startswith("namespace d16::adj14 {"))
        e = next(i for i in range(s + 1, len(lines)) if lines[i].startswith("#endif"))
        (out / "adj14_tl14.inc").write_bytes(("\n".join(lines[s:e + 1] + ["}  // namespace d16::adj14"]) + "\n").encode())
        cmd = [cxx] + fl + ["-I", str(PKG / "core" / "cpu_engine" / "fiber"), "-I", str(out), "-I", str(hroot), "-I", str(PKG / "core"),
                            "-I", str(PKG / "core" / "include"), "-I", str(PKG / "core" / "soft" / "gpu"), str(src)]
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
        r = subprocess.run(cmd + ["-o", str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, f"shell14_adj_shim build failed:\n{r.stdout}{r.stderr}"
        os.replace(tmp, so)
    return ctypes.CDLL(str(so))


def _shim_step(lib, L, q, v, w, tau):
    q1, v1, a1, fl = np.zeros(L["nq"]), np.zeros(L["nv"]), np.zeros(L["nv"]), np.zeros(3, np.int32)
    lib.adj_shim_step(P(q), P(v), P(w), P(tau), P(q1), P(v1), P(a1), PI(fl))
    assert (int(fl[0]) & KFLAG_ERR) == 0, fl
    return q1, v1, a1, fl


def _shim_vjp(lib, L, q, v, w, tau, bq1, bv1, ba1):
    nq, nv = L["nq"], L["nv"]
    q1, v1, a1 = np.zeros(nq), np.zeros(nv), np.zeros(nv)
    qb, vb, tb, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
    lib.adj_shim_vjp(P(q), P(v), P(w), P(tau), P(bq1), P(bv1), P(ba1), P(q1), P(v1), P(a1), P(qb), P(vb), P(tb), PI(fl))
    assert (int(fl[0]) & KFLAG_ERR) == 0 and fl[1] == 0, fl
    return qb, vb, tb, fl


def _soft_jvp(s, q, v, w, tau, tq, tv, tt):
    """the CPU law's substep and its JVP along one direction (s14_substep_jvp, jvp14.h): (tq1, tv1, ta1) and the flags"""
    nq, nv = s.nq, s.nv
    q1, v1, a1, oq, ov, oa, fl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
    arr = [np.ascontiguousarray(x, np.float64) for x in (q, v, w, tau, tq, tv, tt)]
    s.lib.s14_substep_jvp(s.h, P(arr[0]), P(arr[1]), P(arr[2]), P(arr[3]), 1, P(arr[4]), P(arr[5]), P(arr[6]), P(q1), P(v1), P(a1),
                          P(oq), P(ov), P(oa), PI(fl))
    return oq, ov, oa, fl


def _soft_vjp(s, q, v, w, tau, bq1, bv1, ba1):
    nv = s.nv
    bq, bv, bt, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
    arr = [np.ascontiguousarray(x, np.float64) for x in (q, v, w, tau, bq1, bv1, ba1)]
    s.lib.s14_substep_vjp(s.h, *[P(x) for x in arr], P(bq), P(bv), P(bt), PI(fl))
    return bq, bv, bt, fl


def _run_py(code):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return json.loads(r.stdout.split("RESULT ", 1)[1])


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

def test_compiled_slides_and_header(bodies, tmp_path):
    """a slide is the law's "slide" body (its axis kept, its limit and spring in metres, the .dnmodel's joint "slide"), joint type 2 and
    expanded-dof kind 3 in the generated header, which defines D16_BODY_SLIDE; the generator refuses a coupled slide, and a slide read
    as a hinge is caught here (kind 2)"""
    for name, B in bodies.items():
        L, m = B["law"], B["m"]
        assert [L["bodies"][i]["joint_name"] for i in B["slides"]] == SLIDES[name]
        for i in B["slides"]:
            b, j = L["bodies"][i], m.joint(L["bodies"][i]["joint_name"]).id
            assert b["axis"] == [float(x) for x in m.jnt_axis[j]] and b.get("master_dadr", -1) < 0
        text = pathlib.Path(B["hdr"]["x14"]).read_text()
        assert re.search(r"^#define D16_BODY_SLIDE$", text, re.M), name
        jt = [int(x) for x in re.search(r"constexpr int kJtype\[\d+\] = \{([^}]*)\}", text).group(1).split(",")]
        ek = [int(x) for x in re.search(r"constexpr int kEKind\[\d+\] = \{([^}]*)\}", text).group(1).split(",")]
        j0 = [int(x) for x in re.search(r"constexpr int kJ0\[\d+\] = \{([^}]*)\}", text).group(1).split(",")]
        assert [i for i, t in enumerate(jt) if t == 2] == B["slides"], (name, jt)
        assert [ek[j0[i]] for i in B["slides"]] == [3] * len(B["slides"]), (name, ek)
        assert sorted(set(ek)) == ([0, 1, 2, 3]), (name, ek)
        dm = read_model(B["c"]["model"])
        assert [dm["bodies"][i]["joint"] for i in B["slides"]] == ["slide"] * len(B["slides"])
        assert [dm["bodies"][i]["axis"] for i in B["slides"]] == [L["bodies"][i]["axis"] for i in B["slides"]]
    L = bodies["S3"]["law"]
    lim = [x for x in L["limits"] if L["bodies"][x["body"]]["jtype"] == "slide"]
    sp = [x for x in L["passive"]["coord_springs"] if x["coord"] == "stroke"]
    assert len(lim) == 1 and lim[0]["range"] == [-0.1, 0.15] and lim[0]["margin"] == 0.01, lim
    assert len(sp) == 1 and sp[0]["k"] == 40.0 and sp[0]["rest"] == 0.05, sp
    # the planted fault: the law's slide read as a hinge gives kind 2, which the check above refuses
    bad = json.loads(pathlib.Path(bodies["S1"]["c"]["law"]).read_text())
    for i in bodies["S1"]["slides"]:
        bad["bodies"][i]["jtype"] = "hinge"
    (tmp_path / "bad.json").write_bytes(json.dumps(bad).encode())
    dst, _ = gen14.x14_header(tmp_path / "bad.json", tmp_path)
    t = dst.read_text()
    ek = [int(x) for x in re.search(r"constexpr int kEKind\[\d+\] = \{([^}]*)\}", t).group(1).split(",")]
    j0 = [int(x) for x in re.search(r"constexpr int kJ0\[\d+\] = \{([^}]*)\}", t).group(1).split(",")]
    assert [ek[j0[i]] for i in bodies["S1"]["slides"]] != [3] and "D16_BODY_SLIDE" not in t
    # a coupled slide without a curve: refused by the generator (the compiler writes a line as a curve of one piece, test_curve_joints.py)
    cpl = json.loads(pathlib.Path(bodies["S1"]["c"]["law"]).read_text())
    i = bodies["S1"]["slides"][0]
    hip = next(k for k, b in enumerate(cpl["bodies"]) if b.get("joint_name") == "hip")
    cpl["bodies"][i].update(master_qadr=cpl["bodies"][hip]["qadr"], master_dadr=cpl["bodies"][hip]["dadr"], coef=0.5)
    (tmp_path / "cpl.json").write_bytes(json.dumps(cpl).encode())
    with pytest.raises(AssertionError, match="a coupled slide joint"):
        gen14.x14_header(tmp_path / "cpl.json", tmp_path)


def test_chart14_maps_slides(bodies):
    """dn.diff.step's tangent chart (engine/step14.py Chart14) maps a slide as linear: every coordinate once"""
    from diffneusim.engine.step14 import Chart14
    for B in bodies.values():
        C = Chart14(B["law"])
        for i in B["slides"]:
            b = B["law"]["bodies"][i]
            assert b["qadr"] in C.lin_q and C.lin_t[C.lin_q.index(b["qadr"])] == b["dadr"]


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the CPU law against MuJoCo

@pytest.mark.parametrize("name", sorted(BODIES))
def test_cpu_law_against_mujoco(bodies, name):
    """the CPU law at random states against MuJoCo on the file as written: every body's frame, every geom's, M, bias, passive and
    qacc_smooth; near the floor the contacts and the limit and contact rows (J, aref, R, D, and a limit's diagA and pos) against MuJoCo's
    efc rows on the fused model; one substep against mj_step (test_mjcf_compiler.py's checks, with its tolerances)"""
    B = bodies[name]
    s, L, raw, m = _soft(B), B["law"], B["raw"], B["m"]
    last = mjcf.tree(m, {})[5]
    worst = {}
    for q, v in _states(B, 20, 1):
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
    # rows near the floor (S2 has no floor: its rows are none)
    rows = {}
    nrow = nlim = ncon = 0
    mm = copy.deepcopy(m)
    mm.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE   # efc_J as [nefc, nv]
    gname = [g["name"] for g in L["geoms"]]
    for q, v in _states(B, 40, 2, low=True):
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
            nlim += L["bodies"][L["limits"][int(r["id"][a])]["body"]]["jtype"] == "slide"
        # each engine contact is MuJoCo's (geom pair and position); its rows are MuJoCo's rows of that contact, in order
        con, mjc, used = r["con"], d.contact[:d.ncon], set()
        assert len(con["pair"]) == d.ncon, (len(con["pair"]), d.ncon)
        sl_d = [L["bodies"][i]["dadr"] for i in B["slides"]]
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
                ncon += bool(np.any(r["J"][a][sl_d] != 0))
        nrow += len(r["type"])
    print(name, "rows", nrow, "slide limit rows", nlim, "contact rows on a slide", ncon, {k: f"{x:.1e}" for k, x in rows.items()})
    assert all(x < TOL_ROWS for x in rows.values()), rows
    if name != "S2":
        assert ncon >= 10, ncon
    if name == "S3":
        assert nlim >= 5, nlim
    # one substep against mj_step
    w = 0.0
    for q, v in _states(B, 10, 3, low=True):
        _, v1, _, _ = s.substep(q, v, np.zeros(L["nv"]))
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_step(m, d)
        w = max(w, _rel(v1, d.qvel))
    print(name, f"substep qvel {w:.1e}")
    assert w < TOL_STEP, w


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. kernel P, L2 and k_post against the CPU law and MuJoCo; the CPU engine in float32 against float64

def _fwd_errors(B, lib, n=6):
    """the shim's untaped substep against the CPU law's (q in the tangent chart, v and a* relative) at states with and without
    contacts, and against mj_step at zero force"""
    s, L = _soft(B), B["law"]
    rng = np.random.default_rng(11)
    e = {"q": 0.0, "v": 0.0, "a": 0.0}
    for k, (q, v) in enumerate(_states(B, n, 5, low=True) + _states(B, n, 6)):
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
        q1, v1, _, _ = _shim_step(lib, B["law"], q, v, np.zeros(L["nv"]), np.zeros(L["nv"]))
        mj["q"] = max(mj["q"], float(np.max(np.abs(_diff_q(L, d.qpos, q1)))))
        mj["v"] = max(mj["v"], float(np.max(np.abs(v1 - d.qvel))))
    return e, mj


@pytest.mark.parametrize("name", sorted(BODIES))
def test_kernels_against_cpu_law_and_mujoco(bodies, name):
    """the rigid substep through kernel P, L2 and k_post (the fiber shim, float64) against the CPU law and against mj_step
    (test_ball_tables.py's tolerances); every state's slide coordinate moves (hinge_qadr holds the slide)"""
    B = bodies[name]
    e, mj = _fwd_errors(B, _shim(B))
    print(name, "kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()}, "vs mj_step", {k: f"{x:.1e}" for k, x in mj.items()})
    assert e["q"] < TOL_FWD and e["v"] < TOL_FWD and e["a"] < TOL_FWD, e
    assert mj["q"] < TOL_MJ_Q and mj["v"] < TOL_MJ_V, mj


CPU_ENGINE = """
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
    first = None
    with torch.no_grad():
        for k in range(3):
            o = E.control_step(o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"], u)
            if k == 0:
                first = o["qpos"].double().clone()
    assert bool(divergence.ok(o["qpos"], o["qvel"], o["lce"], o["a"]).all())
    out[str(dt)] = dict(q=o["qpos"].double().tolist(), v=o["qvel"].double().tolist(), q1=first.tolist())
print("RESULT " + json.dumps(out))
"""


def _cpu_engine(B, flags=(), n=4):
    st = _states(B, n, 8, low=True)
    hdr = B["hdr"]
    lib = cpu_lib.build(hdr["tag"], flags=["-DD16_X14_MILLARD", *flags], no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])
    r = _run_py(CPU_ENGINE.format(q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st], case=str(B["c"]["case"]), lib=str(lib)))
    return st, r


@pytest.mark.parametrize("name", sorted(BODIES))
def test_cpu_engine_float32_against_float64(bodies, name):
    """the CPU engine (the shipped launch sequence with muscles), three control steps in float32 against float64 (test_ball_tables.py's
    tolerances)"""
    B = bodies[name]
    st, r = _cpu_engine(B)
    q64, q32 = np.array(r["torch.float64"]["q"]), np.array(r["torch.float32"]["q"])
    v64, v32 = np.array(r["torch.float64"]["v"]), np.array(r["torch.float32"]["v"])
    dq, dv = float(np.max(np.abs(q32 - q64))), float(np.max(np.abs(v32 - v64)))
    print(name, f"CPU engine f32 vs f64 dq {dq:.2e} dv {dv:.2e}")
    assert dq < TOL_F32_Q and dv < TOL_F32_V, (dq, dv)


EULER = """
import json, torch
import diffneusim.options as dno
dno.set(X14_TIMESTEP="0.01", X14_NSUB="1")
from diffneusim.engine import cpu14, cpu_lib
lib = cpu_lib.build({tag!r}, flags={flags!r}, no_varinit=True, header_root={hroot!r}, headers={headers!r})
q = torch.tensor({q!r}, dtype=torch.float64); v = torch.tensor({v!r}, dtype=torch.float64)
E = cpu14.CpuEngine14(q.shape[0], torch.float64, {case!r}, str(lib))
a = torch.full((q.shape[0], E.E.nm), 0.15, dtype=torch.float64); u = torch.full((q.shape[0], E.E.nm), 0.25, dtype=torch.float64)
lce = E.equil_lce(q, torch.as_tensor(E.case["lopt"], dtype=torch.float64)[None].expand(q.shape[0], -1).clone(), a,
                  torch.ones(q.shape[0], dtype=torch.bool))
with torch.no_grad():
    o = E.control_step(q, v, torch.zeros_like(v), lce, a, u)
print("RESULT " + json.dumps(dict(q1=o["qpos"].tolist(), v1=o["qvel"].tolist())))
"""


def _slides_integrate(B, flags=()):
    """the CPU engine (x14_cpu.cpp's hinge_qadr, as soft14_engine_ext.cu's) with one substep of 0.01 s per control step: every slide's
    coordinate is Euler's q + h v1 bit for bit (l3.cuh integrates the dofs hinge_qadr lists)"""
    hdr, L = B["hdr"], B["law"]
    st = _states(B, 3, 9, low=True)
    r = _run_py(EULER.format(tag=hdr["tag"], flags=["-DD16_X14_MILLARD", *flags], hroot=str(hdr["header_root"]),
                             headers=[str(h) for h in hdr["headers"]], q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st],
                             case=str(B["c"]["case"])))
    q1, v1 = np.array(r["q1"]), np.array(r["v1"])
    for k, (q, _) in enumerate(st):
        for i in B["slides"]:
            qa, da = L["bodies"][i]["qadr"], L["bodies"][i]["dadr"]
            assert q1[k][qa] == q[qa] + 0.01 * v1[k][da], (k, i, q1[k][qa], q[qa] + 0.01 * v1[k][da], "the slide's coordinate is not Euler's")


@pytest.mark.parametrize("name", ["S1", "S2"])   # (S3's limit solref 0.01 s is under twice a 0.01 s substep: the option refuses it)
def test_cpu_engine_integrates_slides(bodies, name):
    _slides_integrate(bodies[name])


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the adjoint

def _adj_states(B):
    """two states per body: near the floor, the one of 40 with the most contact rows on a slide's chain (then the most limit rows),
    and one free (S2: both spinning, no floor)"""
    L = B["law"]
    rng = np.random.default_rng(13)
    s, sl_d = _soft(B), [L["bodies"][i]["dadr"] for i in B["slides"]]

    def score(qv):
        r = s.rows(*qv)
        return (sum(1 for k in range(len(r["type"])) if r["type"][k] in (5, 6) and np.any(r["J"][k][sl_d] != 0)),
                sum(1 for t in r["type"] if t == 3))
    low = max(_states(B, 40, 21, low=True), key=score)
    out = []
    for q, v in (low, _states(B, 1, 22)[0]):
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
    """the host adjoint (the taped record's reverse, shell14_adj.h) with the slide's linear channel and its rbar term against the CPU
    law's VJP (1e-10), a dot test against its JVP, and central differences per input (1e-5): test_ball_tables.py's tolerances. The
    states near the floor have contacts and (S3) a slide's limit row"""
    B = bodies[name]
    e, nrows = _adj_errors(B, _shim(B))
    print(name, "adjoint", {k: f"{x:.1e}" for k, x in e.items()}, "(contacts, limits) per state", nrows)
    assert e["ref"] < TOL_ADJ_REF and e["dot"] < TOL_ADJ_REF and e["fd"] < TOL_ADJ_FD, e
    if name != "S2":
        assert nrows[0][0] > 0, nrows
    if name == "S3":
        assert nrows[0][1] > 0, nrows


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. the muscle path queries on a slide against MuJoCo

def test_transmission_against_mujoco_and_tau(bodies):
    """dn.actuator_length and dn.actuator_moment on S1 (a muscle over the slide, one over a hinge) against MuJoCo's actuator_length and
    actuator_moment (1e-14, test_transmission.py), the slide's column nonzero; -R' F equal bit for bit to the muscle stage's tau
    (tests/data/kmus_stage_shim.cpp) in float32 and float64. The planted fault 92 (the slide's axis negated in the case's table) fails the
    MuJoCo comparison"""
    from test_transmission import _build_kmus_shim_code
    B = bodies["S1"]
    st = _states(B, 12, 31)
    code = _build_kmus_shim_code() + f"""
import json
import mujoco, numpy as np, torch
import diffneusim as dn
m = dn.Model.load({str(B['c']['body_dir'])!r})
raw = mujoco.MjModel.from_xml_path({str(B['xml'])!r})
qs = np.array({[q.tolist() for q, _ in st]!r})
q64 = torch.tensor(qs, dtype=torch.float64)

def against_mujoco(mm):
    L, R = dn.transmission(mm, q64)
    wl = wr = 0.0
    for i, q in enumerate(qs):
        d = mujoco.MjData(raw)
        d.qpos[:] = q
        mujoco.mj_forward(raw, d)
        Rm = np.zeros((raw.nu, raw.nv))
        mujoco.mju_sparse2dense(Rm, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        wl = max(wl, float(np.max(np.abs(L[i].numpy() - d.actuator_length) / d.actuator_length)))
        wr = max(wr, float(np.max(np.abs(R[i].numpy() - Rm)) / np.max(np.abs(Rm))))
    return wl, wr, R

wl, wr, R64 = against_mujoco(m)
slide_col = {B['law']['bodies'][B['slides'][0]]['dadr']}
assert float(R64[:, :, slide_col].abs().max()) > 0.0
# -R' F == tau bit for bit against k_mus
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
# plant 92: the slide's moment arm with the wrong sign (its axis negated in the case table)
import copy
m92 = copy.copy(m)
C = dict((k, v.copy()) for k, v in m.case.items())
bj = C["body_jtype"]
C["body_jaxis"] = C["body_jaxis"].copy()
for k in range(len(bj)):
    if int(bj[k]) == 2:
        C["body_jaxis"][k] = -C["body_jaxis"][k]
m92.case = C
wl92, wr92, _ = against_mujoco(m92)
print("RESULT " + json.dumps(dict(wl=wl, wr=wr, bits=bits, wl92=wl92, wr92=wr92)))
"""
    r = _run_py(code)
    print("muscle paths S1", {k: (f"{x:.1e}" if isinstance(x, float) else x) for k, x in r.items()})
    assert r["wl"] < TOL_PATH and r["wr"] < TOL_PATH, r
    assert r["bits"] == [True, True], r
    assert r["wr92"] > TOL_PATH, r   # the plant is caught


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. planted faults in the kernels, the adjoint and the CPU engine's tables

@pytest.mark.parametrize("plant, name, check", [
    ("-DKP14_PLANT=1", "S1", "fwd"),      # kernel P reads a slide as a ball (the default branch without D16_BODY_SLIDE's)
    ("-DKP14_PLANT=2", "S2", "fwd"),      # the slide's axis in the body frame
    ("-DKP14_PLANT=3", "S1", "fwd"),      # a slide's contact column from the world axis EK
    ("-DKP14_PLANT=91", "S2", "fwd"),     # kernel P without the Coriolis term 2 w_p x sv
    ("-DX14ADJ_PLANT=91", "S2", "adj"),   # the adjoint without the Coriolis cotangent
    ("-DX14ADJ_PLANT=96", "S1", "adj"),   # the adjoint without a slide's own couple
    ("-DX14ADJ_PLANT=96", "S2", "adj"),
    ("-DX14ADJ_PLANT=97", "S2", "adj"),   # the adjoint without the rbar term of a slide's pose cotangent
])
def test_planted_faults(bodies, plant, name, check):
    B = bodies[name]
    lib = _shim(B, [plant])
    if check == "fwd":
        e, mj = _fwd_errors(B, lib)
        print(plant, name, "kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()})
        assert max(e.values()) > TOL_FWD, e
    else:
        e, _ = _adj_errors(B, lib, fd=False)
        print(plant, name, "adjoint", {k: f"{x:.1e}" for k, x in e.items()})
        assert e["ref"] > TOL_ADJ_REF and e["dot"] > TOL_ADJ_REF, e


def test_planted_hinge_qadr(bodies):
    """X14CPU_PLANT 2 leaves the slides out of the CPU engine's hinge_qadr (soft14_engine_ext.cu and x14_cpu.cpp build it): a
    slide's coordinate is no longer Euler's, which the CPU engine test's check catches"""
    with pytest.raises(AssertionError, match="is not Euler's"):
        _slides_integrate(bodies["S1"], ["-DX14CPU_PLANT=2"])
