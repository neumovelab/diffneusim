"""Joints on a curve of their master's coordinate (MuJoCo's quartic joint equality, the extension table's [joint.<name>.curve]: a
piecewise polynomial, core/soft/curve14.h) in the 14x engine, CPU only, on synthetic bodies compiled from MJCF by the compiler:

  C1  a free root and a leg whose knee has a moving axis: two slides and a hinge on cubic splines of the knee angle, then the knee, then a
      hinge coupled linearly; a kneecap on the thigh (a sibling's chain: the knee is not above it) on quartics of the knee angle; contacts
      on the foot and the kneecap; muscles over the knee (a path polynomial), to the kneecap (its sites cross quartics only), at the ankle;
  C2  a hinge root and no gravity, spinning: a quartic slide and hinge under the root, a linear slide, a hinge on a quartic of a slide;
  C3  4 limbs of 10 joints (40 bodies below the root at 26 dofs: two words of the adjoint's scan at 32 dofs or fewer, the last part-filled);
  C4  the same with 34 dofs (its class's two words are full: 64).

  1. The compiler: the law's curves, the .dnmodel's, the header's markers and tables, the refusals.
  2. The CPU law (law14.h) against MuJoCo on the expanded coordinates: every frame, M = G' M_e G and bias = G' (bias_e + M_e Gdot qd) with
     G = f'(q), Gdot qd = f''(q) qd^2; the contact Jacobians J_e G.
  3. Kernel P, L2 and k_post (tests/data/shell14_adj_shim.cpp) against the CPU law; the CPU engine in float32 against float64.
  4. The adjoint against the CPU law's VJP, a dot test against its JVP, central differences per input.
  5. The muscle paths over quartic joints against MuJoCo's lengths and moment arms times G.
  6. The monitor's kinematics of the model file against the CPU law's frames.
  7. Planted faults, each failing its named check.

    python -m pytest tests/test_curve_joints.py -s
"""
import json
import pathlib
import re

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
import test_slide_joints as TS  # noqa: E402
from diffneusim.engine import gen_body  # noqa: E402
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.model import joint_curve, mjcf, read_model  # noqa: E402

FD_EPS = 1e-6   # below TS.FD_EPS: a spline's third derivative jumps at its knots


# ---------------------------------------------------------------------------------------------------------------------------------
# the bodies

def spline_rows(x, y):
    """the natural cubic spline through (x, y), straight past its ends, as a curve's rows less its value at 0"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, h = len(x), np.diff(x)
    A, r = np.eye(n), np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m = np.linalg.solve(A, r)   # f'' at the knots
    s = [(y[i + 1] - y[i]) / h[i] - h[i] * (2 * m[i] + m[i + 1]) / 6 for i in range(n - 1)]
    end = s[-1] + h[-1] * (m[-2] + m[-1]) / 2
    rows = [[x[0], y[0], s[0], 0, 0, 0], *([x[i], y[i], s[i], m[i] / 2, (m[i + 1] - m[i]) / (6 * h[i]), 0] for i in range(n - 1)),
            [x[-1], y[-1], end, 0, 0, 0]]
    y0 = float(joint_curve.value(rows, 0.0))
    return [[float(v) for v in (r[0], r[1] - y0, *r[2:])] for r in rows]


KNOTS = np.array([-2.1, -1.6, -1.2, -0.8, -0.4, -0.1, 0.2])
SPLINES = {"kx": spline_rows(KNOTS, 0.03 * np.sin(1.7 * KNOTS) + 0.012 * KNOTS**2), "ky": spline_rows(KNOTS, 0.02 * np.cos(2.0 * KNOTS)),
           "kr": spline_rows(KNOTS, 0.15 * KNOTS - 0.08 * KNOTS**2)}
HEAD = """<mujoco model="{name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14"{gravity}><flag eulerdamp="disable"/></option>
  <default><geom contype="1" conaffinity="1" friction="0.9 0.01 0.001"/></default>
  <worldbody>
"""
OWN = 'armature="0.01" damping="0.2"'
C1 = f"""    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="pelvis" pos="0 0 1.0" quat="0.98 0.1 0.05 0.1">
      <freejoint name="root"/>
      <inertial pos="0.01 0.02 -0.01" mass="5" fullinertia="0.05 0.06 0.04 0.001 -0.002 0.003"/>
      <site name="pe_a" pos="0.05 0.1 0.03"/>
      <body name="thigh" pos="0 0.1 -0.05" quat="0.99 0.05 0.03 -0.02">
        <joint name="hip" axis="0.1 1 0" range="-1.2 1.2" {OWN}/>
        <inertial pos="0.01 0 -0.2" mass="2.5" fullinertia="0.03 0.031 0.005 0.001 0.0005 0"/>
        <site name="th_a" pos="0.05 0 -0.2"/>
        <body name="shank" pos="0 0.01 -0.4" quat="0.995 0 0.05 0.02">
          <joint name="kx" type="slide" axis="1 0.1 0"/>
          <joint name="ky" type="slide" axis="0 0.2 1"/>
          <joint name="kr" axis="1 0 0.1"/>
          <joint name="knee" axis="0 1 0.05" range="-2.4 0.6" {OWN}/>
          <joint name="kt" axis="0.1 0 1"/>
          <inertial pos="0.01 0 -0.2" mass="1.4" fullinertia="0.02 0.021 0.003 0.0005 0.0002 0.0001"/>
          <site name="sh_a" pos="-0.03 0 -0.08"/>
          <body name="foot" pos="0 0 -0.4">
            <joint name="ankle" axis="0 1 0" range="-0.7 0.7" {OWN}/>
            <inertial pos="0.05 0 -0.03" mass="0.6" diaginertia="0.001 0.002 0.002"/>
            <site name="fo_a" pos="-0.05 0 -0.02"/>
            <geom name="heel" type="sphere" pos="-0.03 0 -0.03" size="0.03"/>
            <geom name="toe" type="sphere" pos="0.12 0 -0.03" size="0.02"/>
          </body>
        </body>
        <body name="kneecap" pos="0.05 0.01 -0.38">
          <joint name="px" type="slide" axis="1 0 0.2"/>
          <joint name="pz" type="slide" axis="0 0 1"/>
          <joint name="pr" axis="0 1 0"/>
          <inertial pos="0.01 0 0" mass="0.15" diaginertia="0.0002 0.0002 0.0001"/>
          <site name="pa_a" pos="0.01 0 0.02"/>
          <geom name="cap" type="sphere" pos="0.02 0 0" size="0.03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="kx" joint2="knee" polycoef="0 {float(joint_curve.value(SPLINES['kx'], 0.0, 1))!r} 0 0 0"/>
    <joint joint1="ky" joint2="knee" polycoef="0 {float(joint_curve.value(SPLINES['ky'], 0.0, 1))!r} 0 0 0"/>
    <joint joint1="kr" joint2="knee" polycoef="0 {float(joint_curve.value(SPLINES['kr'], 0.0, 1))!r} 0 0 0"/>
    <joint joint1="kt" joint2="knee" polycoef="0 0.25 0 0 0"/>
    <joint joint1="px" joint2="knee" polycoef="0 0.02 -0.01 0.004 0.002"/>
    <joint joint1="pz" joint2="knee" polycoef="0 0.04 0.01 0 0"/>
    <joint joint1="pr" joint2="knee" polycoef="0 -0.5 0.1 0.03 -0.02"/>
  </equality>
  <tendon>
    <spatial name="t_m_knee"><site site="pe_a"/><site site="sh_a"/></spatial>
    <spatial name="t_m_cap"><site site="th_a"/><site site="pa_a"/></spatial>
    <spatial name="t_m_ankle"><site site="sh_a"/><site site="fo_a"/></spatial>
  </tendon>
"""
C2 = f"""    <body name="hub" pos="0 0 1">
      <joint name="turn" axis="0.1 0.2 1" {OWN}/>
      <inertial pos="0.02 0.01 0" mass="3" diaginertia="0.05 0.05 0.06"/>
      <site name="hub_s" pos="0.05 0 0.05"/>
      <body name="arm" pos="0.1 0 0" quat="0.96 0.1 0.2 0.15">
        <joint name="ax" type="slide" axis="1 0.2 0"/>
        <joint name="ar" axis="0.3 0 1"/>
        <joint name="elbow" axis="0 1 0" {OWN}/>
        <inertial pos="0.05 0.02 0.01" mass="1.2" diaginertia="0.01 0.012 0.008"/>
        <site name="arm_s" pos="0.1 0 0.02"/>
        <body name="hand" pos="0.2 0.03 0">
          <joint name="hs" type="slide" axis="0 0.1 1"/>
          <joint name="wrist" axis="1 0 0" {OWN}/>
          <inertial pos="0.04 0 0" mass="0.5" diaginertia="0.002 0.003 0.002"/>
        </body>
        <body name="rod" pos="0.1 -0.05 0">
          <joint name="screw" axis="1 0 0"/>
          <joint name="rail" type="slide" axis="1 0 0.1" {OWN}/>
          <inertial pos="0 0.05 0.02" mass="0.4" diaginertia="0.002 0.001 0.002"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="ax" joint2="elbow" polycoef="0 0.05 0.04 -0.02 0.01"/>
    <joint joint1="ar" joint2="elbow" polycoef="0 0.3 -0.2 0.1 0.05"/>
    <joint joint1="hs" joint2="turn" polycoef="0 0.03 0 0 0"/>
    <joint joint1="screw" joint2="rail" polycoef="0 1.5 0.4 0 -0.3"/>
  </equality>
  <tendon>
    <spatial name="t_m_arm"><site site="hub_s"/><site site="arm_s"/></spatial>
  </tendon>
"""


def _limbs(own):
    """4 limbs of 10 links under a free root: `own` of a limb's links on their own hinge, the others driven by the link above them, on
    slides and hinges by turns"""
    out, eq = [], []
    for k in range(4):
        x, y = 0.1 * (1 - 2 * (k & 1)), 0.1 * (1 - (k & 2))
        out.append(f'<body name="l{k}_0" pos="{x} {y} -0.05">')
        n = 0
        for i in range(10):
            driven = n < 10 - own and i % 2 == 1
            if i:
                out.append(f'<body name="l{k}_{i}" pos="0.01 0 -0.07" quat="0.99 {0.02 * (i - 4)} 0.05 {0.03 * (k - 1)}">')
            kind = ' type="slide"' if driven and n % 2 == 0 else ""
            out.append(f'<joint name="j{k}_{i}"{kind} axis="{i % 3} {(i + 1) % 3} {0.3 + 0.1 * k}" {"" if driven else OWN}/>')
            if driven:
                c = [0, 0.05, 0.03, -0.02, 0.01] if kind else [0, 0.4, -0.1, 0.05, 0.02]
                eq.append(f'<joint joint1="j{k}_{i}" joint2="j{k}_{i - 1}" polycoef="{" ".join(str(v * (1 + 0.1 * k)) for v in c)}"/>')
                n += 1
            out.append(f'<inertial pos="0.005 0 -0.03" mass="{0.5 - 0.03 * i}" diaginertia="0.001 0.0012 0.0008"/>')
            if i == 2:
                out.append(f'<site name="s{k}" pos="0.02 0 -0.03"/>')
        out.append(f'<geom name="tip{k}" type="sphere" size="0.03"/>' + "</body>" * 10)
        assert n == 10 - own
    return ("""    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="trunk" pos="0 0 1.0"><freejoint name="root"/><inertial pos="0 0 0.02" mass="6" diaginertia="0.08 0.07 0.05"/>
      <site name="tr" pos="0.05 0.02 0.03"/>
""" + "\n".join(out) + "\n    </body>\n  </worldbody>\n  <equality>" + "".join(eq) + "</equality>\n  <tendon>\n"
            + "".join(f'    <spatial name="t_m_{k}"><site site="tr"/><site site="s{k}"/></spatial>\n' for k in range(4)) + "  </tendon>\n")


BODIES = {"C1": (C1, "", SPLINES), "C2": (C2, ' gravity="0 0 0"', {}), "C3": (_limbs(5), "", {}), "C4": (_limbs(7), "", {})}
POLY = """[path_poly.m_knee]
chart = "zxy"
variables = [{joint = "hip"}, {joint = "knee"}]
lo = [-1.0, -2.0]
hi = [1.0, 0.4]
exponents = [[0, 0], [1, 0], [0, 1], [0, 2], [1, 1]]
coef = [0.5, 0.03, -0.035, -0.008, 0.002]

"""


def curve_toml(curves):
    return "".join(f"[joint.{n}.curve]\nrows = {rows!r}\n\n" for n, rows in curves.items())


def text(name):
    body, grav, curves = BODIES[name]
    muscles = re.findall(r'<spatial name="t_(m_\w+)"', body)
    return (HEAD.format(name=name.lower(), gravity=grav) + body + "  <actuator>\n" + "\n".join(TS.MUSCLE.format(n=n) for n in muscles)
            + "\n  </actuator>\n</mujoco>\n",
            curve_toml(curves) + (POLY if name == "C1" else "") + "".join(TS.ACT.format(n=n) for n in muscles) + TS.MILLARD)


def build_body(d, name, xml=None, ext=None):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    x0, e0 = text(name)
    x, e = d / f"{name}.xml", d / f"{name}.ext.toml"
    x.write_bytes((xml or x0).encode())
    e.write_bytes((ext or e0).encode())
    c = mjcf.compile(x, d / "out", nsub=5, name=name.lower(), extension=e)
    ctx = mjcf.build_law(x, nsub=5, name=name.lower(), extension=e)
    return dict(name=name, c=c, xml=x, m=ctx["m"], ctx=ctx, law=c["law_dict"], hdr=gen_body.ensure_headers(c["law"], c["case"], c["model"]), dir=d)


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    made = {}

    class Made(dict):
        def __missing__(self, name):   # built at its first use: a worker of a split run builds the bodies it needs
            made[name] = self[name] = build_body(tmp_path_factory.mktemp(name), name)
            return made[name]
    return Made()


# ---------------------------------------------------------------------------------------------------------------------------------
# helpers

def expand(B, q, v):
    """MuJoCo's expanded state of the engine's (q, v), with G = d qvel_e / d qvel and Gdot qvel: the couplings' f, f', f'' v^2"""
    c, m, nv = B["ctx"], B["m"], B["law"]["nv"]
    Q, G, acc = np.zeros(m.nq), np.zeros((m.nv, nv)), np.zeros(m.nv)
    for j in range(m.njnt):
        qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        if j in c["cpl"]:
            mst, k = c["cpl"][j]
            rows, d = c["crv"].get(j, [[0, 0, k, 0, 0, 0]]), c["jd"][mst]
            Q[qa], G[va, d], acc[va] = (joint_curve.value(rows, q[c["jq"][mst]], i) for i in range(3))
            acc[va] *= v[d] ** 2
        else:
            nq, nd = mjcf.JNT_DIMS[mjcf.JNT[int(m.jnt_type[j])]]
            Q[qa:qa + nq] = q[c["jq"][j]:c["jq"][j] + nq]
            G[range(va, va + nd), range(c["jd"][j], c["jd"][j] + nd)] = 1.0
    return Q, G @ v, G, acc


def own_joints(L):
    return [b for b in L["bodies"][1:] if b["qadr"] >= 0]


def states(B, n, seed, low=False):
    """n random states, the masters' angles past both ends of the splines too; low: the root low enough for contacts"""
    rng = np.random.default_rng(seed)
    L = B["law"]
    lim = {x["qadr"]: x["range"] for x in L["limits"]}
    out = []
    for _ in range(n):
        q, v = np.zeros(L["nq"]), rng.normal(size=L["nv"]) * (4.0 if B["name"] == "C2" else 1.5)
        for b in own_joints(L):
            a = b["qadr"]
            if b["jtype"] == "free":
                z = {"C1": rng.uniform(0.55, 0.9), "C3": rng.uniform(0.35, 0.7), "C4": rng.uniform(0.35, 0.7)}[B["name"]] if low else 1.3
                u = rng.normal(size=4) * [1, 0.15, 0.15, 1]
                q[a:a + 7] = [*rng.uniform(-0.2, 0.2, 2), z, *(u / np.linalg.norm(u))]
            else:
                lo, hi = lim.get(a, (-0.7, 0.7))
                q[a] = rng.uniform(lo - 0.05, hi + 0.05)
        out.append((q, v))
    return out


def move(L, q, delta):
    q = q.copy()
    for b in own_joints(L):
        a, d = b["qadr"], b["dadr"]
        if b["jtype"] == "free":
            q[a:a + 3] += delta[d:d + 3]
            q[a + 3:a + 7] = TS._qmul(q[a + 3:a + 7], TS._qexp(delta[d + 3:d + 6]))
            q[a + 3:a + 7] /= np.linalg.norm(q[a + 3:a + 7])
        else:
            q[a] += delta[d]
    return q


def diff(L, q0, q1):
    out = np.zeros(L["nv"])
    for b in own_joints(L):
        a, d = b["qadr"], b["dadr"]
        if b["jtype"] == "free":
            out[d:d + 3], out[d + 3:d + 6] = q1[a:a + 3] - q0[a:a + 3], TS._qlog_rel(q0[a + 3:a + 7], q1[a + 3:a + 7])
        else:
            out[d] = q1[a] - q0[a]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

def test_law_model_and_header(bodies):
    """the law's driven joints (a curve's rows, coef 1; a linear hinge its coefficient), the .dnmodel's (a quartic's coefficients in the
    master's coordinate, else the rows), the header's markers, tables and values"""
    B = bodies["C1"]
    L, by = B["law"], {b["joint_name"]: b for b in B["law"]["bodies"][1:]}
    for n, rows in SPLINES.items():
        assert by[n]["curve"] == rows and by[n]["coef"] == 1.0 and by[n]["qadr"] == -1 and by[n]["master_qadr"] == by["knee"]["qadr"]
    assert by["px"]["curve"] == [[0.0, 0.0, 0.02, -0.01, 0.004, 0.002]] and "curve" not in by["kt"] and by["kt"]["coef"] == 0.25
    dm = read_model(B["c"]["model"])["bodies"]
    for n in ("kx", "pr", "kt"):
        c = dm[L["bodies"].index(by[n])]["coupled"]
        want = dict(curve=SPLINES["kx"]) if n == "kx" else dict(coef=[0.0, -0.5, 0.1, 0.03, -0.02] if n == "pr" else [0.0, 0.25, 0.0, 0.0, 0.0])
        assert c == dict(master_qadr=by["knee"]["qadr"], master_vadr=by["knee"]["dadr"], **want), (n, c)
    head = {n: pathlib.Path(bodies[n]["hdr"]["x14"]).read_text() for n in BODIES}
    assert all(re.search(r"^#define D16_BODY_CURVE$", t, re.M) for t in head.values())
    assert {n: re.findall(r"^#define D16_BODY_SCAN_SLOTS (\d)$", t, re.M) for n, t in head.items()} == {"C1": [], "C2": [], "C3": ["2"], "C4": ["2"]}
    assert (bodies["C3"]["law"]["nv"], bodies["C4"]["law"]["nv"], bodies["C3"]["law"]["nb"], bodies["C4"]["law"]["nb"]) == (26, 34, 42, 42)
    ints = lambda n: [int(x) for x in re.search(rf"constexpr int k{n}\[\d+\] = \{{([^}}]*)\}}", head["C1"]).group(1).split(",")]  # noqa: E731
    assert ints("CurveN") == [len(b.get("curve", ())) for b in L["bodies"]]
    vals = [float(x) for x in re.search(r"constexpr double kValues\[\d+\] = \{([^}]*)\}", head["C1"]).group(1).split(",")]
    o = int(re.search(r"constexpr int O_CURVE = (\d+);", head["C1"]).group(1))
    i = L["bodies"].index(by["ky"])
    at = o + 6 * ints("CurveOff")[i]
    assert vals[at:at + 6 * len(SPLINES["ky"])] == [x for r in SPLINES["ky"] for x in r]


@pytest.mark.parametrize("what, change, match", [
    ("a value at 0", dict(xml=('joint1="px" joint2="knee" polycoef="0 0.02', 'joint1="px" joint2="knee" polycoef="0.1 0.02')), "c0 is not 0"),
    ("a joint that never moves", dict(xml=('joint1="kt" joint2="knee" polycoef="0 0.25 0 0 0"', 'joint1="kt" joint2="knee" polycoef="0 0 0 0 0"')), "never moves"),
    ("a limit on a curve", dict(xml=('<joint name="px" type="slide"', '<joint name="px" type="slide" range="-1 1"')), "has a limit"),
    ("damping on a curve", dict(xml=('<joint name="kr"', '<joint name="kr" damping="0.1"')), "has damping"),
    ("a curve of an uncoupled joint", dict(ext=("[joint.kx.curve]", "[joint.hip.curve]")), "no joint equality couples"),
    ("another rate than the equality's", dict(ext=("[joint.kx.curve]\nrows = [[-2.1", "[joint.kx.curve]\nrows = [[-2.05")), "jump|rate at 0"),
    ("a key of the curve", dict(ext=("[joint.kx.curve]\n", "[joint.kx.curve]\nkind = 1\n")), "exactly rows"),
])
def test_refusals(tmp_path, what, change, match):
    xml, ext = text("C1")
    new = {}
    for k, s in (("xml", xml), ("ext", ext)):
        if k in change:
            assert s.count(change[k][0]) == 1, (what, s.count(change[k][0]))
            new[k] = s.replace(*change[k])
    with pytest.raises(AssertionError, match=match):
        build_body(tmp_path, "C1", **new)


def test_root_on_a_curve_is_refused(tmp_path):
    xml = text("C2")[0].replace('<joint name="turn"', '<joint name="lift" type="slide" axis="0 0 1"/><joint name="turn"')
    xml = xml.replace("<equality>", '<equality><joint joint1="lift" joint2="turn" polycoef="0 0.1 0 0 0"/>')
    with pytest.raises(AssertionError, match="the root's first joint 'lift'"):
        build_body(tmp_path, "C2", xml=xml)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the CPU law against MuJoCo

@pytest.mark.parametrize("name", sorted(BODIES))
def test_cpu_law_against_mujoco(bodies, name):
    B = bodies[name]
    L, m, last = B["law"], B["m"], B["ctx"]["last"]
    s, d = Soft14(B["c"]["law"]), mujoco.MjData(m)
    m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    worst, ncon = {}, 0
    for q, v in states(B, 40, 1) + states(B, 40, 2, low=name != "C2"):
        Q, V, G, acc = expand(B, q, v)
        d.qpos[:], d.qvel[:] = Q, V
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        o = s.smooth(q, v)
        got = dict(M=(o["M"], G.T @ M @ G + np.diag(L["armature"]) - G.T @ np.diag(m.dof_armature) @ G), bias=(o["bias"], G.T @ (d.qfrc_bias + M @ acc)))
        for b in range(1, m.nbody):
            got[f"x{b}"] = (o["xpos"][last[b]], d.xpos[b])
            got[f"R{b}"] = (TS._mat(o["xquat"][last[b]]), d.xmat[b].reshape(3, 3))
        r = s.rows(q, v)
        con = [k for k in range(len(r["type"])) if r["type"][k] in (5, 6)]
        mcon = [k for k in range(d.nefc) if int(d.efc_type[k]) in TS.CONTACT_ROWS]
        assert len(con) == len(mcon), (len(con), len(mcon))
        J = d.efc_J.reshape(d.nefc, m.nv)[mcon] @ G
        if len(con):   # the same rows, by their nearest match: the engine's pair order is its own
            dist = np.abs(r["J"][con][:, None] - J[None]).max(2)
            assert sorted(dist.argmin(1)) == list(range(len(con)))
            got["J"] = (dist.min(1), np.zeros(len(con)))
            ncon += len(con)
        for k, (x, y) in got.items():
            k = k.rstrip("0123456789")
            worst[k] = max(worst.get(k, 0.0), TS._rel(x, y))
    print(name, {k: f"{x:.1e}" for k, x in worst.items()}, "contact rows", ncon)
    assert all(x < TS.TOL for x in worst.values()), worst
    assert (ncon > 50) == (name != "C2"), ncon


def test_a_line_as_a_curve(bodies, tmp_path):
    """a linear coupled hinge written as a curve of one row gives the coefficient's results"""
    L = json.loads(pathlib.Path(bodies["C1"]["c"]["law"]).read_text())
    i = next(i for i, b in enumerate(L["bodies"]) if b.get("joint_name") == "kt")
    L["bodies"][i].update(coef=1.0, curve=[[0.0, 0.0, 0.25, 0.0, 0.0, 0.0]])
    L["dofs"] = [[[b, 1.0 if b == i else c] for b, c in row] for row in L["dofs"]]
    (tmp_path / "line.json").write_text(json.dumps(L))
    a, b = Soft14(bodies["C1"]["c"]["law"]), Soft14(tmp_path / "line.json")
    for q, v in states(bodies["C1"], 5, 3, low=True):
        x, y = a.substep(q, v, np.zeros(L["nv"])), b.substep(q, v, np.zeros(L["nv"]))
        assert TS._rel(x[0], y[0]) < TS.TOL and TS._rel(x[1], y[1]) < TS.TOL


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. the kernels against the CPU law; the CPU engine in float32 against float64

def fwd_errors(B, lib, n=6):
    s, L = Soft14(B["c"]["law"]), B["law"]
    rng = np.random.default_rng(11)
    e = {"q": 0.0, "v": 0.0, "a": 0.0}
    for q, v in states(B, n, 5, low=B["name"] != "C2") + states(B, n, 6):
        w, tau = rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"]) * (0.05 if B["name"] in ("C3", "C4") else 1.0)
        q1, v1, a1, _ = TS._shim_step(lib, L, q, v, w, tau)
        rq1, rv1, ra1, _ = s.substep(q, v, w, tau)
        e["q"] = max(e["q"], float(np.max(np.abs(diff(L, rq1, q1)))))
        e["v"], e["a"] = max(e["v"], TS._rel(v1, rv1)), max(e["a"], TS._rel(a1, ra1))
    return e


@pytest.mark.parametrize("name", sorted(BODIES))
def test_kernels_against_cpu_law(bodies, name):
    e = fwd_errors(bodies[name], TS._shim(bodies[name]))
    print(name, "kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()})
    assert max(e.values()) < 10 * TS.TOL_FWD, e


@pytest.mark.parametrize("name", ["C1", "C3"])
def test_cpu_engine_float32_against_float64(bodies, name, monkeypatch):
    monkeypatch.setattr(TS, "_states", states)
    _, r = TS._cpu_engine(bodies[name])
    dq, dv = (float(np.max(np.abs(np.array(r["torch.float64"][k]) - np.array(r["torch.float32"][k])))) for k in ("q", "v"))
    print(name, f"CPU engine f32 vs f64 dq {dq:.2e} dv {dv:.2e}")
    assert dq < TS.TOL_F32_Q and dv < TS.TOL_F32_V * 4, (dq, dv)


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the adjoint

def adj_errors(B, lib, fd=True):
    s, L = Soft14(B["c"]["law"]), B["law"]
    nv, rng = L["nv"], np.random.default_rng(17)
    e, nrows = {"ref": 0.0, "dot": 0.0, "fd": 0.0}, []
    low = max(states(B, 30, 21, low=B["name"] != "C2"), key=lambda qv: len(s.rows(*qv)["type"]))
    for q, v in (low, states(B, 1, 22)[0]):
        w, tau = rng.uniform(-0.5, 0.5, nv), rng.uniform(-1.0, 1.0, nv) * (0.05 if B["name"] in ("C3", "C4") else 1.0)
        bar = [rng.normal(size=nv) for _ in range(3)]
        qb, vb, tb, fl = TS._shim_vjp(lib, L, q, v, w, tau, *bar)
        nrows.append((int(fl[2]), int(fl[3])))
        *ref, rfl = TS._soft_vjp(s, q, v, w, tau, *bar)
        assert rfl[0] == 0, rfl
        rel = lambda x, y: float(np.max(np.abs(x - y)) / max(1.0, np.max(np.abs(y))))  # noqa: E731
        e["ref"] = max([e["ref"]] + [rel(x, y) for x, y in zip((qb, vb, tb), ref)])
        for _ in range(3):
            t = [rng.normal(size=nv) for _ in range(3)]
            *o, jfl = TS._soft_jvp(s, q, v, w, tau, *t)
            assert jfl[0] == 0, jfl
            lhs, rhs = sum(float(a @ b) for a, b in zip(bar, o)), sum(float(a @ b) for a, b in zip(t, (qb, vb, tb)))
            e["dot"] = max(e["dot"], abs(lhs - rhs) / max(1.0, abs(lhs)))
        if not fd:
            continue
        step = lambda a, b, c: s.substep(a, b, w, c)[:3]  # noqa: E731   (the CPU law's, which the kernels match)
        for x, at in ((qb, lambda t: step(move(L, q, t), v, tau)), (vb, lambda t: step(q, v + t, tau)), (tb, lambda t: step(q, v, tau + t))):
            num = np.zeros(nv)
            for j in range(nv):
                h = np.zeros(nv)
                h[j] = FD_EPS
                p, n = at(h), at(-h)
                num[j] = (bar[0] @ diff(L, n[0], p[0]) + bar[1] @ (p[1] - n[1]) + bar[2] @ (p[2] - n[2])) / (2 * FD_EPS)
            e["fd"] = max(e["fd"], rel(x, num))
    return e, nrows


@pytest.mark.parametrize("name", sorted(BODIES))
def test_adjoint(bodies, name):
    e, nrows = adj_errors(bodies[name], TS._shim(bodies[name]))
    print(name, "adjoint", {k: f"{x:.1e}" for k, x in e.items()}, "(contacts, limits) per state", nrows)
    assert e["ref"] < TS.TOL_ADJ_REF and e["dot"] < TS.TOL_ADJ_REF and e["fd"] < TS.TOL_ADJ_FD, e
    assert (nrows[0][0] > 0) == (name != "C2"), nrows


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. the muscle paths

def test_paths_over_quartic_joints(bodies):
    """C1's muscle to the kneecap and C2's to the arm: the engine's length and moment arms are MuJoCo's on the expanded coordinates times G"""
    for name, muscle in (("C1", "m_cap"), ("C2", "m_arm")):
        B = bodies[name]
        m, d = B["m"], mujoco.MjData(B["m"])
        k = m.actuator(muscle).id
        st = states(B, 12, 31)
        r = TS._run_py(f"""
import json, torch
import diffneusim as dn
mm = dn.Model.load({str(B['c']['body_dir'])!r})
L, R = dn.transmission(mm, torch.tensor({[q.tolist() for q, _ in st]!r}, dtype=torch.float64))
print("RESULT " + json.dumps(dict(L=L[:, {k}].tolist(), R=R[:, {k}].tolist())))
""")
        for (q, v), length, arm in zip(st, r["L"], r["R"]):
            Q, _, G, _ = expand(B, q, v)
            d.qpos[:] = Q
            mujoco.mj_forward(m, d)
            full = np.zeros((m.nu, m.nv))
            mujoco.mju_sparse2dense(full, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
            assert abs(length - d.actuator_length[k]) < 1e-14 and np.abs(np.array(arm) - full[k] @ G).max() < 1e-14
            assert np.abs(arm).max() > 1e-3


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. the model file's kinematics: the monitor's (the viewers': test_viz_routes.py)

@pytest.mark.parametrize("name", ["C1", "C2"])
def test_monitor(bodies, name):
    """every body of the .dnmodel where the CPU law has it, by the monitor's two evaluations, and its velocities against differences of the
    law's frames along the motion"""
    import torch
    from diffneusim.model.monitor import DnModelMonitor
    B = bodies[name]
    s, L = Soft14(B["c"]["law"]), B["law"]
    st, h, nb = states(B, 12, 41), 1e-6, L["nb"]
    frames = lambda q: (lambda o: (np.array(o["xpos"]), np.stack([TS._mat(x) for x in o["xquat"]])))(s.smooth(q, np.zeros(L["nv"])))  # noqa: E731
    X, R = (np.stack(x) for x in zip(*(frames(q) for q, _ in st)))
    turn = lambda p: np.stack([TS._mat(x) for x in p.reshape(-1, 4)]).reshape(*p.shape[:-1], 3, 3)  # noqa: E731
    Q = np.stack([q for q, _ in st])
    e = {}
    m = DnModelMonitor(B["c"]["model"], device="cpu", fk_compile=False)
    q, qd = torch.tensor(Q.T), np.stack([v for _, v in st])
    if name == "C1":   # the monitor's free joint: the turning rate, then the velocity, both in the body's frame
        qd[:, :6] = np.concatenate([qd[:, 3:6], np.einsum("nji,nj->ni", R[:, 1], qd[:, :3])], 1)
    for k, (p, r) in dict(all=m.body_poses(q), some=m.body_poses_subset(q, bodies=range(nb))[:2]).items():
        e[k] = max(max(np.abs(p[b].numpy().T - X[:, b]).max(), np.abs(turn(r[b].numpy().T) - R[:, b]).max()) for b in range(nb))
    tw = m.body_twists_from_poses(p, r, q, torch.tensor(qd.T), range(1, nb))
    v, w = (np.stack([tw[b][i].numpy().T for b in range(1, nb)], 1) for i in (0, 1))
    (xp, rp), (xn, rn) = (tuple(np.stack(x) for x in zip(*(frames(move(L, q, sg * h * v)) for q, v in st))) for sg in (1, -1))
    S = np.einsum("nbij,nbkj->nbik", (rp - rn) / (2 * h), R)[:, 1:]   # Rdot R'
    e["v"], e["w"] = np.abs((xp - xn)[:, 1:] / (2 * h) - v).max(), np.abs(np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], -1) - w).max()
    print(name, {k: f"{x:.1e}" for k, x in e.items()})
    # the monitor keeps the bodies' offsets and axes in float32: 6e-8 of each, the velocities' times the speeds of the joints above (3)
    assert max(e["all"], e["some"]) < 1e-7 and max(e["v"], e["w"]) < 1e-6, e


# ---------------------------------------------------------------------------------------------------------------------------------
# 7. planted faults

@pytest.mark.parametrize("plant, name", [
    ("-DKP14_PLANT=4", "C2"),      # kernel P without a curve's acceleration
    ("-DKP14_PLANT=5", "C1"),      # kernel P's axes without the curve's rate
    ("-DX14ADJ_PLANT=98", "C2"),   # the adjoint without that acceleration's cotangents
    ("-DX14ADJ_PLANT=99", "C1"),   # the adjoint without the tangent's part of the rate
])
def test_planted_faults(bodies, plant, name):
    lib = TS._shim(bodies[name], [plant])
    if "KP14" in plant:
        assert max(fwd_errors(bodies[name], lib).values()) > 1e-6
    else:
        e, _ = adj_errors(bodies[name], lib, fd=False)
        assert e["ref"] > 1e-6 and e["dot"] > 1e-6, e
