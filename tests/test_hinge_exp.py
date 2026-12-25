"""A hinge's exponential spring (the law's passive.hinge_exp; the extension's [joint.<hinge>.exp_spring]) in the 14x engine, CPU only, on
one synthetic body compiled from MJCF by the compiler:

  H1  a free root with a leg (a limited, damped hip with a spring; a knee with a coordinate spring and a spring, unlimited; a foot sphere)
      and a tail (an unlimited hinge with only a spring, and a muscle over the hip): the spring beside a limit row, beside a coordinate
      spring on the same dof, alone, and on a dof under a muscle.

The spring is K1 exp(K2 (q - theta1)) + K3 exp(K4 (q - theta2)) on the hinge's angle q, each term continued linearly past its knee
u = min(12, ln(1 / (4 |K1 K2| iw h^2))) (u = K2 (q - theta1), iw the dof's invweight0, h the substep). The reference below is that formula
in numpy, written from the K form (not from the engine's (sigma, a, w, theta)).

  1. The compiler and the generator: the law's entries and terms, the header's D16_BODY_HINGE_EXP, NHX, its tables and its value block
     (the last of kValues); the refusals (a term that pushes away or is zero, a free joint, a coupled hinge, a missing or extra key, a
     value that is not a finite int or float, a K' whose 1 / |K'| overflows, an unknown joint) and the generator's (not an own hinge's,
     a term or invweight0 that is not a positive finite float, two entries on one dof); a law without springs has no hinge_exp key.
  2. The CPU law (law14.h) against MuJoCo 3.16.0 plus the reference: passive minus MuJoCo's qfrc_passive is the spring at random states
     (inside and past the knees, with both branches counted); M, bias and qacc_smooth with the spring as MuJoCo's qfrc_applied; one
     substep against mj_step with the spring as qfrc_applied (MuJoCo's Euler takes the force at the step's start, as the engine does).
  3. Kernel P, L2 and k_post (the fiber shim, tests/data/shell14_adj_shim.cpp) against the CPU law and against mj_step; the CPU engine
     (three control steps, the muscle on) in float32 against float64.
  4. The adjoint (shell14_adj.h's host reverse with hinge_exp14_vjp) against the CPU law's VJP, a dot test against its JVP, and central
     differences per input, at states with the springs past their knees, with contacts and with a limit row.
  5. Planted faults, each failing its named check: kernel P with the knee at 12 (HX_PLANT 1: the CPU law check of 3), the adjoint without
     the spring's term (X14ADJ_PLANT 43: the adjoint check of 4).

    python -m pytest tests/test_hinge_exp.py -s
"""
import copy
import json
import math
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_slide_joints as SJ  # noqa: E402  (its shim, CPU law and engine helpers; it sets the D16_BODY option Soft14 needs)
from diffneusim.engine import cpu_lib, gen14, gen_body  # noqa: E402
from diffneusim.model import mjcf  # noqa: E402
from test_mjcf_muscles import MILLARD  # noqa: E402

TOL = SJ.TOL                 # float64 round-off relative to each quantity's scale (test_mjcf_compiler.py)
TOL_STEP = SJ.TOL_STEP       # one substep's qvel against mj_step
TOL_FWD = SJ.TOL_FWD         # the shim's substep against the CPU law's
H = 0.002

H1 = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="base" pos="0 0 0.8">
      <freejoint name="root"/>
      <inertial pos="0 0 0.02" mass="4" diaginertia="0.06 0.05 0.04"/>
      <site name="base_s" pos="0.04 0.02 0.03"/>
      <body name="thigh" pos="0 -0.08 -0.05">
        <joint name="hip" axis="1 0 0" range="-0.6 0.5" damping="0.3"/>
        <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.012 0.012 0.003"/>
        <site name="th_s" pos="0.02 0 -0.12"/>
        <body name="shank" pos="0 0 -0.3">
          <joint name="knee" axis="1 0 0" stiffness="4" springref="0.3" damping="0.05"/>
          <inertial pos="0 0 -0.15" mass="0.6" diaginertia="0.005 0.005 0.001"/>
          <geom name="foot" type="sphere" pos="0 0 -0.32" size="0.04"/>
        </body>
      </body>
      <body name="tail" pos="-0.15 0 0">
        <joint name="wag" axis="0 0 1" damping="0.02"/>
        <inertial pos="-0.12 0 0" mass="0.3" diaginertia="0.0004 0.002 0.002"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_hip"><site site="base_s"/><site site="th_s"/></spatial>
  </tendon>
"""
# the springs: [K1, K2, K3, K4], [theta1, theta2]; the hip's at its limit's bounds, the knee's with unequal terms, the tail's stiff with
# its terms in the other order (the lower bound's first: K2 < 0)
SPRINGS = {"hip": ([-10.0, 20.0, 10.0, -20.0], [0.5, -0.6]),
           "knee": ([-2.44, 5.05, 1.51, -21.88], [1.2, 0.1]),
           "wag": ([10.0, -20.0, -10.0, 20.0], [-0.3, 0.3])}
# the knees' extremes on the same body: the hip's terms so soft that their knees are the cap 12, the tail's so stiff that its knees are
# negative (linear before q reaches theta); the knee's as above
EXTREME = {"hip": ([-1e-7, 20.0, 1e-7, -20.0], [0.5, -0.6]),
           "knee": SPRINGS["knee"],
           "wag": ([5000.0, -20.0, -5000.0, 20.0], [-0.3, 0.3])}


def bounds(springs, jn):
    """(upper, lower): the spring's two thetas in either order"""
    th = springs[jn][1]
    return max(th), min(th)


def _toml(springs):
    return "".join(f"[joint.{j}.exp_spring]\nk = {k!r}\ntheta = {th!r}\n\n" for j, (k, th) in springs.items())


def _xml():
    return (SJ.HEAD.format(name="h1", gravity="") + H1 + "  <actuator>\n" + SJ.MUSCLE.format(n="m_hip") + "\n  </actuator>\n</mujoco>\n")


def build_body(d, springs=SPRINGS, xml=None, flags=None):
    """compile H1 (or xml) with the springs into directory d: the fields test_slide_joints.py's helpers read"""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    x, e = d / "h1.xml", d / "h1.ext.toml"
    x.write_bytes((xml or _xml()).encode())
    e.write_bytes((_toml(springs) + SJ.ACT.format(n="m_hip") + MILLARD).encode())
    c = mjcf.compile(x, d / "out", nsub=5, name="h1", extension=e)
    raw, m = mjcf.compiled(x, False), mjcf.compiled(x, True)
    L = c["law_dict"]
    hdr = gen_body.ensure_headers(c["law"], c["case"], c["model"])
    return dict(name="H1", c=c, xml=x, raw=raw, m=m, law=L, hdr=hdr, slides=[], dir=d, springs=springs)


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    return build_body(tmp_path_factory.mktemp("H1"))


# ---------------------------------------------------------------------------------------------------------------------------------
# the reference

def _knee(k1, k2, iw):
    return min(12.0, math.log(1.0 / (4.0 * abs(k1 * k2) * iw * H * H)))


def spring_ref(B, q, count=None):
    """[nv] the springs at q, from the K form: K exp(K' (q - theta)) per term, linear in u = K' (q - theta) past its knee. count (a dict)
    tallies the terms on each branch"""
    L = B["law"]
    out = np.zeros(L["nv"])
    for x in L["passive"]["hinge_exp"]:
        k, th = B["springs"][x["joint"]]
        for t in range(2):
            u, kn = k[2 * t + 1] * (q[x["qadr"]] - th[t]), _knee(k[2 * t], k[2 * t + 1], x["iw"])
            past = u > kn
            out[x["dof"]] += k[2 * t] * (math.exp(kn) * (1.0 + (u - kn)) if past else math.exp(u))
            if count is not None:
                count["past" if past else "exp"] = count.get("past" if past else "exp", 0) + 1
    return out


def _states(B, n, seed, low=False):
    """n random states: each hinge 0.1 inside its springs' bounds or up to 0.35 past them (past most terms' knees); low: the root low
    enough for the foot's contact"""
    rng = np.random.default_rng(seed)
    m = B["m"]
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jn = m.jnt_qposadr[j], m.joint(j).name
            if jn == "root":
                q[a:a + 3] = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0.6, 0.75) if low else rng.uniform(1.1, 1.3)]
                u = rng.normal(size=4) * [1, 0.1, 0.1, 1]
                q[a + 3:a + 7] = u / np.linalg.norm(u)
            else:
                hi, lo = bounds(SPRINGS, jn)
                q[a] = rng.uniform(lo - 0.35, hi + 0.35) if rng.uniform() < 0.6 else rng.uniform(lo + 0.1, hi - 0.1)
        out.append((q, rng.normal(size=m.nv)))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

def test_compiled_springs_and_header(body, tmp_path):
    """the law's hinge_exp entries (the K form kept, the terms (sigma, a, w, theta), the dof's invweight0) and the header's marker,
    count, tables and last value block; the refusals"""
    L = body["law"]
    HX = L["passive"]["hinge_exp"]
    assert [x["joint"] for x in HX] == ["hip", "knee", "wag"]
    for x in HX:
        b = next(b for b in L["bodies"] if b.get("joint_name") == x["joint"])
        assert (x["dof"], x["qadr"]) == (b["dadr"], b["qadr"]) and x["iw"] == L["dof_invweight0"][x["dof"]] > 0
        k, th = SPRINGS[x["joint"]]
        assert x["k"] == k and x["theta"] == th
        assert x["terms"] == [[math.copysign(1.0, k[2 * t + 1]), abs(k[2 * t]), 1.0 / abs(k[2 * t + 1]), th[t]] for t in range(2)]
    xh = pathlib.Path(body["hdr"]["x14"])
    xt = xh.read_text()
    assert "#define D16_BODY_HINGE_EXP" in xt and "constexpr int NHX = 3;" in xt, xh
    assert f"constexpr int kHxDof[3] = {{{', '.join(str(x['dof']) for x in HX)}}};" in xt
    nvals = int(xt.split("NVALS = ")[1].split(";")[0])
    assert int(xt.split("constexpr int O_HEXP = ")[1].split(";")[0]) == nvals - 9 * 3, "the hinge block is the last of kValues"
    # a law without springs: no key, no marker
    B_none = build_body(tmp_path / "none", springs={})
    assert "hinge_exp" not in B_none["law"]["passive"]
    x0 = pathlib.Path(B_none["hdr"]["x14"]).read_text()
    assert "D16_BODY_HINGE_EXP" not in x0 and "NHX" not in x0 and "O_HEXP" not in x0
    # refusals
    for i, (springs, msg) in enumerate((({"hip": ([10.0, 20.0, 10.0, -20.0], [0.5, -0.6])}, "must restore"),
                                        ({"hip": ([-10.0, 20.0, -10.0, -20.0], [0.5, -0.6])}, "must restore"),   # the second term
                                        ({"hip": ([0.0, 20.0, 10.0, -20.0], [0.5, -0.6])}, "must restore"),      # a zero term
                                        ({"hip": ([-10.0, 20.0, 10.0], [0.5, -0.6])}, "k is [K1, K2, K3, K4]"),
                                        ({"hip": ([-10.0, 20.0, 10.0, -20.0], [0.5])}, "k is [K1, K2, K3, K4]"),
                                        ({"hip": ([-10.0, float("nan"), 10.0, -20.0], [0.5, -0.6])}, "k is [K1, K2, K3, K4]"),
                                        ({"hip": ([-1e300, 1e-310, 10.0, -20.0], [0.5, -0.6])}, "overflows"),
                                        ({"root": ([-10.0, 20.0, 10.0, -20.0], [0.5, -0.6])}, "is a hinge's"),
                                        ({"nope": ([-10.0, 20.0, 10.0, -20.0], [0.5, -0.6])}, "no such joint in the MJCF"))):
        with pytest.raises(AssertionError, match=re.escape(msg)):
            build_body(tmp_path / f"bad{i}", springs=springs)
    for i, (sec, msg) in enumerate((("k = [-10.0, 20.0, 10.0, -20.0]", "needs exactly"),
                                    ("k = [-10.0, 20.0, 10.0, -20.0]\ntheta = [0.5, -0.6]\nd = 0.1", "needs exactly"),
                                    ("k = [-10.0, true, true, -20.0]\ntheta = [0.5, -0.6]", "nothing is coerced"),
                                    ("k = [-10.0, 20.0, 10.0, -20.0]\ntheta = \"12\"", "nothing is coerced"),
                                    ("k = [-10.0, \"20\", 10.0, -20.0]\ntheta = [0.5, -0.6]", "nothing is coerced"))):
        bad = tmp_path / f"badtoml{i}"
        bad.mkdir()
        (bad / "h1.xml").write_bytes(_xml().encode())
        (bad / "h1.ext.toml").write_bytes((f"[joint.hip.exp_spring]\n{sec}\n\n" + SJ.ACT.format(n="m_hip") + MILLARD).encode())
        with pytest.raises(AssertionError, match=re.escape(msg)):
            mjcf.compile(bad / "h1.xml", bad / "out", nsub=5, name="h1", extension=bad / "h1.ext.toml")
    coupled = _xml().replace("  <actuator>", '  <equality><joint joint1="wag" joint2="knee" polycoef="0 0.5 0 0 0"/></equality>\n  <actuator>')
    with pytest.raises(AssertionError, match="a coupled hinge"):
        build_body(tmp_path / "coupled", springs={"wag": SPRINGS["wag"]}, xml=coupled)
    # the generator's refusals
    def gen_bad(edit, msg):
        law = copy.deepcopy(L)
        edit(law["passive"]["hinge_exp"])
        p = tmp_path / "bad_law.json"
        p.write_bytes(json.dumps(law).encode())
        with pytest.raises(AssertionError, match=re.escape(msg)):
            gen14.x14_header(p, tmp_path)
    gen_bad(lambda h: h[0].update(dof=0), "not an own hinge's")
    gen_bad(lambda h: h[0].update(iw=0.0), "not a positive finite float")
    gen_bad(lambda h: h[0].update(iw=5), "not a positive finite float")      # an int: the binding reads doubles
    gen_bad(lambda h: h[0]["terms"][1].__setitem__(2, float("inf")), "finite floats")
    gen_bad(lambda h: h[0]["terms"][0].__setitem__(1, 10), "finite floats")
    gen_bad(lambda h: h.append(copy.deepcopy(h[0])), "two hinge_exp entries on one dof")


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the CPU law against MuJoCo and the reference

def test_cpu_law_against_mujoco_and_reference(body):
    """passive minus MuJoCo's qfrc_passive is the reference spring; M, bias and qacc_smooth against MuJoCo with the spring as
    qfrc_applied; one substep against mj_step with it"""
    B = body
    s, L, raw, m = SJ._soft(B), B["law"], B["raw"], B["m"]
    worst, count = {}, {}
    for q, v in _states(B, 40, 1):
        f = spring_ref(B, q, count)
        o = s.smooth(q, v)
        d = mujoco.MjData(raw)
        d.qpos[:], d.qvel[:] = q, v
        d.qfrc_applied[:] = f
        mujoco.mj_forward(raw, d)
        M = np.zeros((raw.nv, raw.nv))
        mujoco.mj_fullM(raw, d, M)
        for k, x, y in (("spring", o["passive"] - d.qfrc_passive, f), ("M", o["M"], M), ("bias", o["bias"], d.qfrc_bias),
                        ("qacc_smooth", o["qacc_smooth"], d.qacc_smooth)):
            worst[k] = max(worst.get(k, 0), SJ._rel(x, y))
    print("smooth", {k: f"{x:.1e}" for k, x in worst.items()}, "terms", count)
    assert all(x < TOL for x in worst.values()), worst
    assert count.get("past", 0) >= 10 and count.get("exp", 0) >= 100, count
    w = 0.0
    for q, v in _states(B, 12, 3, low=True):
        _, v1, _, _ = s.substep(q, v, np.zeros(L["nv"]))
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = q, v
        d.qfrc_applied[:] = spring_ref(B, q)
        mujoco.mj_step(m, d)
        w = max(w, SJ._rel(v1, d.qvel))
    print(f"substep qvel {w:.1e}")
    assert w < TOL_STEP, w


def test_inside_the_knee_is_the_formula(body):
    """inside its knees the spring is K1 exp(K2 (q - theta1)) + K3 exp(K4 (q - theta2)) itself (the engine's -sigma a exp(sigma (q -
    theta) / w) differs from it by round-off only): each hinge between its bounds, where u <= 0, below every knee (each checked > 0)"""
    B = body
    s, L = SJ._soft(B), B["law"]
    for x in L["passive"]["hinge_exp"]:
        k = SPRINGS[x["joint"]][0]
        kn = [_knee(k[2 * t], k[2 * t + 1], x["iw"]) for t in range(2)]
        print(x["joint"], "iw", f"{x['iw']:.4g}", "knees u", [f"{u:.3f}" for u in kn], "rad past the bound",
              [f"{kn[t] / abs(k[2 * t + 1]):.4f}" for t in range(2)])
        assert min(kn) > 0, kn
    worst = 0.0
    for q, v in _states(B, 40, 4):
        for x in L["passive"]["hinge_exp"]:
            hi, lo = bounds(SPRINGS, x["joint"])
            q[x["qadr"]] = min(max(q[x["qadr"]], lo), hi)
        f = sum((np.eye(L["nv"])[x["dof"]] * sum(SPRINGS[x["joint"]][0][2 * t] * math.exp(SPRINGS[x["joint"]][0][2 * t + 1]
                * (q[x["qadr"]] - SPRINGS[x["joint"]][1][t])) for t in range(2)) for x in L["passive"]["hinge_exp"]))
        o0 = s.smooth(q, np.zeros(L["nv"]))
        d = mujoco.MjData(B["raw"])
        d.qpos[:] = q
        mujoco.mj_forward(B["raw"], d)
        worst = max(worst, SJ._rel(o0["passive"] - d.qfrc_passive, f))
    print(f"inside the knees, the formula {worst:.1e}")
    assert worst < 1e-13, worst


def _extreme_states(B):
    """per spring term, the hinge at u = knee - 1e-3, knee, knee + 1e-3, knee + 2 and at u = 0 (q = theta), the other hinges midway,
    the root free; each state's term and u"""
    L, out = B["law"], []
    base = _states(B, 1, 41)[0][0]
    for x in L["passive"]["hinge_exp"]:
        hi, lo = bounds(B["springs"], x["joint"])
        base[x["qadr"]] = 0.5 * (hi + lo)
    for x in L["passive"]["hinge_exp"]:
        k, th = B["springs"][x["joint"]]
        for t in range(2):
            kn = _knee(k[2 * t], k[2 * t + 1], x["iw"])
            for u in (kn - 1e-3, kn, kn + 1e-3, kn + 2.0, 0.0):
                q = base.copy()
                q[x["qadr"]] = th[t] + u / k[2 * t + 1]
                out.append((q, x, t, u, kn))
    return out


def test_knee_extremes_and_the_branch_boundary(tmp_path):
    """the knee's cap 12 (the hip's soft terms) and negative knees (the tail's stiff terms, linear already at q = theta): the CPU law
    against the reference at u = knee - 1e-3, knee, knee + 1e-3, knee + 2 and 0 per term; the spring's value and slope continuous at
    the knee (one-sided differences of the CPU law's spring); kernel P and the adjoint against the CPU law at those states"""
    B = build_body(tmp_path / "X", springs=EXTREME)
    s, L, raw = SJ._soft(B), B["law"], B["raw"]
    knees = {(x["joint"], t): _knee(*B["springs"][x["joint"]][0][2 * t:2 * t + 2], x["iw"]) for x in L["passive"]["hinge_exp"] for t in range(2)}
    print("knees", {f"{j}.{t}": f"{u:.3f}" for (j, t), u in knees.items()})
    assert knees[("hip", 0)] == knees[("hip", 1)] == 12.0 and knees[("wag", 0)] < 0 and knees[("wag", 1)] < 0, knees

    def spring(q):
        d = mujoco.MjData(raw)
        d.qpos[:] = q
        mujoco.mj_forward(raw, d)
        return s.smooth(q, np.zeros(L["nv"]))["passive"] - d.qfrc_passive
    worst, cont = 0.0, 0.0
    for q, x, t, u, kn in _extreme_states(B):
        worst = max(worst, SJ._rel(spring(q), spring_ref(B, q)))
        if u == kn:   # the slope on each side of the knee, from one-sided differences in q
            dq = 1e-7 / abs(B["springs"][x["joint"]][0][2 * t + 1])
            fs = [spring(np.where(np.arange(len(q)) == x["qadr"], q + c * dq, q))[x["dof"]] for c in (-2, -1, 0, 1, 2)]
            left, right = (fs[2] - fs[0]) / (2 * dq), (fs[4] - fs[2]) / (2 * dq)
            cont = max(cont, abs(right - left) / max(1.0, abs(left)))
    print(f"extremes: CPU law vs reference {worst:.1e}, slope jump at the knee {cont:.1e}")
    assert worst < TOL and cont < 1e-5, (worst, cont)
    lib = SJ._shim(B)
    rng = np.random.default_rng(43)
    e = {"q": 0.0, "v": 0.0, "a": 0.0, "adj": 0.0}
    for q, x, t, u, kn in _extreme_states(B):
        v, w, tau = rng.normal(size=L["nv"]), rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"])
        q1, v1, a1, _ = SJ._shim_step(lib, L, q, v, w, tau)
        rq1, rv1, ra1, _ = s.substep(q, v, w, tau)
        e["q"] = max(e["q"], float(np.max(np.abs(SJ._diff_q(L, rq1, q1)))))
        e["v"], e["a"] = max(e["v"], SJ._rel(v1, rv1)), max(e["a"], SJ._rel(a1, ra1))
        b = [rng.normal(size=L["nv"]) for _ in range(3)]
        qb, vb, tb, _ = SJ._shim_vjp(lib, L, q, v, w, tau, *b)
        rqb, rvb, rtb, rfl = SJ._soft_vjp(s, q, v, w, tau, *b)
        assert rfl[0] == 0, rfl
        for y, z in ((qb, rqb), (vb, rvb), (tb, rtb)):
            e["adj"] = max(e["adj"], float(np.max(np.abs(y - z) / np.maximum(1.0, np.abs(z)))))
    print("extremes: kernels and adjoint vs CPU law", {k: f"{v:.1e}" for k, v in e.items()})
    assert e["q"] < TOL_FWD and e["v"] < TOL_FWD and e["a"] < TOL_FWD and e["adj"] < SJ.TOL_ADJ_REF, e


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. kernel P against the CPU law and MuJoCo; the CPU engine in float32 against float64

def _fwd_errors(B, lib, n=8):
    s, L = SJ._soft(B), B["law"]
    rng = np.random.default_rng(11)
    e = {"q": 0.0, "v": 0.0, "a": 0.0}
    for q, v in _states(B, n, 5, low=True) + _states(B, n, 6):
        w, tau = rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"])
        q1, v1, a1, _ = SJ._shim_step(lib, L, q, v, w, tau)
        rq1, rv1, ra1, _ = s.substep(q, v, w, tau)
        e["q"] = max(e["q"], float(np.max(np.abs(SJ._diff_q(L, rq1, q1)))))
        e["v"] = max(e["v"], SJ._rel(v1, rv1))
        e["a"] = max(e["a"], SJ._rel(a1, ra1))
    mj = {"q": 0.0, "v": 0.0}
    for q, v in _states(B, 4, 7, low=True):
        d = mujoco.MjData(B["m"])
        d.qpos[:], d.qvel[:] = q, v
        d.qfrc_applied[:] = spring_ref(B, q)
        mujoco.mj_step(B["m"], d)
        q1, v1, _, _ = SJ._shim_step(lib, L, q, v, np.zeros(L["nv"]), np.zeros(L["nv"]))
        mj["q"] = max(mj["q"], float(np.max(np.abs(SJ._diff_q(L, d.qpos, q1)))))
        mj["v"] = max(mj["v"], float(np.max(np.abs(v1 - d.qvel))))
    return e, mj


def test_kernels_against_cpu_law_and_mujoco(body):
    e, mj = _fwd_errors(body, SJ._shim(body))
    print("kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()}, "vs mj_step", {k: f"{x:.1e}" for k, x in mj.items()})
    assert e["q"] < TOL_FWD and e["v"] < TOL_FWD and e["a"] < TOL_FWD, e
    assert mj["q"] < SJ.TOL_MJ_Q and mj["v"] < SJ.TOL_MJ_V, mj


def test_cpu_engine_float32_against_float64(body):
    st = _states(body, 4, 8, low=True)
    hdr = body["hdr"]
    lib = cpu_lib.build(hdr["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])
    r = SJ._run_py(SJ.CPU_ENGINE.format(q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st], case=str(body["c"]["case"]),
                                        lib=str(lib)))
    q64, q32 = np.array(r["torch.float64"]["q"]), np.array(r["torch.float32"]["q"])
    v64, v32 = np.array(r["torch.float64"]["v"]), np.array(r["torch.float32"]["v"])
    dq, dv = float(np.max(np.abs(q32 - q64))), float(np.max(np.abs(v32 - v64)))
    print(f"CPU engine f32 vs f64 dq {dq:.2e} dv {dv:.2e}")
    assert dq < SJ.TOL_F32_Q and dv < SJ.TOL_F32_V, (dq, dv)


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the adjoint

def _adj_states(B):
    """four states: near the floor with the most contact and limit rows of 40; free, every hinge 0.3 past its springs' upper bound; free,
    0.3 past the lower; free, every hinge midway"""
    L, s = B["law"], SJ._soft(B)
    rng = np.random.default_rng(13)

    def score(qv):
        r = s.rows(*qv)
        return (sum(1 for t in r["type"] if t in (5, 6)), sum(1 for t in r["type"] if t == 3))
    low = max(_states(B, 40, 21, low=True), key=score)
    past, below, inside = _states(B, 1, 22)[0], _states(B, 1, 24)[0], _states(B, 1, 23)[0]
    for x in L["passive"]["hinge_exp"]:
        hi, lo = bounds(SPRINGS, x["joint"])
        past[0][x["qadr"]] = hi + 0.3
        below[0][x["qadr"]] = lo - 0.3
        inside[0][x["qadr"]] = 0.5 * (hi + lo)
    return [(q, v, rng.uniform(-0.5, 0.5, L["nv"]), rng.uniform(-8.0, 8.0, L["nv"])) for q, v in (low, past, below, inside)]


def _adj_errors(B, lib):
    s, L = SJ._soft(B), B["law"]
    nv = L["nv"]
    rng = np.random.default_rng(17)
    e = {"ref": 0.0, "dot": 0.0, "fd": 0.0}
    nrows = []
    for q, v, w, tau in _adj_states(B):
        bq1, bv1, ba1 = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
        qb, vb, tb, fl = SJ._shim_vjp(lib, L, q, v, w, tau, bq1, bv1, ba1)
        nrows.append((int(fl[2]), int(fl[3])))
        rqb, rvb, rtb, rfl = SJ._soft_vjp(s, q, v, w, tau, bq1, bv1, ba1)
        assert rfl[0] == 0, rfl
        for x, y in ((qb, rqb), (vb, rvb), (tb, rtb)):
            e["ref"] = max(e["ref"], float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y)))))
        for _ in range(3):
            tq, tv, tt = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
            oq, ov, oa, jfl = SJ._soft_jvp(s, q, v, w, tau, tq, tv, tt)
            assert jfl[0] == 0, jfl
            lhs, rhs = float(bq1 @ oq + bv1 @ ov + ba1 @ oa), float(tq @ qb + tv @ vb + tt @ tb)
            e["dot"] = max(e["dot"], abs(lhs - rhs) / max(1.0, abs(lhs)))

        def step(qq, vv, tt):
            q1, v1, a1, _ = SJ._shim_step(lib, L, qq, vv, w, tt)
            return q1, v1, a1
        fdq, fdv, fdt = np.zeros(nv), np.zeros(nv), np.zeros(nv)
        for j in range(nv):
            dd = np.zeros(nv)
            dd[j] = SJ.FD_EPS
            for out, (ap, am) in ((fdq, (step(SJ._perturb_q(L, q, dd), v, tau), step(SJ._perturb_q(L, q, -dd), v, tau))),
                                  (fdv, (step(q, v + dd, tau), step(q, v - dd, tau))),
                                  (fdt, (step(q, v, tau + dd), step(q, v, tau - dd)))):
                out[j] = (bq1 @ SJ._diff_q(L, am[0], ap[0]) + bv1 @ (ap[1] - am[1]) + ba1 @ (ap[2] - am[2])) / (2 * SJ.FD_EPS)
        for x, y in ((qb, fdq), (vb, fdv), (tb, fdt)):
            e["fd"] = max(e["fd"], float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y)))))
    return e, nrows


def test_adjoint_against_cpu_law_dot_test_and_central_differences(body):
    e, nrows = _adj_errors(body, SJ._shim(body))
    print("adjoint", {k: f"{x:.1e}" for k, x in e.items()}, "(contacts, limits) per state", nrows)
    assert e["ref"] < SJ.TOL_ADJ_REF and e["dot"] < SJ.TOL_ADJ_REF and e["fd"] < SJ.TOL_ADJ_FD, e
    assert any(c > 0 for c, _ in nrows) and any(n > 0 for _, n in nrows), nrows   # contacts and a limit row among the states


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. planted faults

def test_planted_faults_fail_their_checks(body):
    """kernel P with the knee at 12 (HX_PLANT 1) fails the kernel check; the adjoint without the spring's term (X14ADJ_PLANT 43) fails
    the adjoint check"""
    e, _ = _fwd_errors(body, SJ._shim(body, flags=("-DHX_PLANT=1",)))
    print("HX_PLANT 1: kernels vs CPU law", {k: f"{x:.1e}" for k, x in e.items()})
    assert max(e.values()) > 1e3 * TOL_FWD, e
    ref = SJ._soft(body)
    L = body["law"]
    lib = SJ._shim(body, flags=("-DX14ADJ_PLANT=43",))
    worst = 0.0
    rng = np.random.default_rng(31)
    for q, v, w, tau in _adj_states(body):
        b = [rng.normal(size=L["nv"]) for _ in range(3)]
        qb, vb, tb, _ = SJ._shim_vjp(lib, L, q, v, w, tau, *b)
        rqb, _, _, _ = SJ._soft_vjp(ref, q, v, w, tau, *b)
        worst = max(worst, float(np.max(np.abs(qb - rqb) / np.maximum(1.0, np.abs(rqb)))))
    print(f"X14ADJ_PLANT 43: adjoint vs CPU law {worst:.1e}")
    assert worst > 1e3 * SJ.TOL_ADJ_REF, worst
