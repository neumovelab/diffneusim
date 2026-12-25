"""The MJCF compiler (diffneusim.model.mjcf) against MuJoCo on the same files, CPU only.

  1. The shipped 356-muscle body's expanded MJCF (tests/data, the file its law was exported from), with the shipped law's couplings,
     armature, damping, springs and ball range springs added, compiles to the shipped law field by field.
  2. Synthetic bodies written here (a free root with hinge chains and two balls; welded bodies; joint couplings; explicit and default
     contact pairs with mixed parameters): the default pair set is the set MuJoCo's own collision driver produces on the file as
     written; the law's invweight0 is MuJoCo's; the CPU law (engine/soft14.py, core/soft/x14/law14.h) against MuJoCo at random states:
     body frames, geom frames, centres of mass, the mass matrix, the bias and passive forces, the contacts and their mixed parameters,
     the limit (coupled ones too) and contact rows, and one substep of the constrained dynamics; the range springs' force against their
     potential; the .dnmodel's body poses in its readers (the monitor, fk_poses) against MuJoCo.
  3. Every refusal, triggered, the kernels' compile-time shapes among them.

    python -m pytest tests/test_mjcf_compiler.py -q
"""
import copy
import json
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

mujoco = pytest.importorskip("mujoco")
import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info, mjcf, read_law  # noqa: E402

if "D16_BODY" not in dno.OPTIONS:   # Soft14's import names a body build; every test here passes its own law
    dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine import d16_body  # noqa: E402

assert not d16_body.PHASE_B, "the CPU law of a body up to 64 dofs"
EXPANDED = ROOT / "tests" / "data" / "d16_expanded_a944653edd642082_mmfloor.xml"
SHIPPED = ROOT / "diffneusim" / "models" / "derived" / "d16_soft_law_a944653edd642082_mmfloor.json"
TOL = 1e-12   # float64 round-off, relative to each quantity's scale (stated per check below)


def _compile(tmp_path, xml, ext=None, name="body", nsub=5):
    tmp_path.mkdir(parents=True, exist_ok=True)
    x = tmp_path / f"{name}.xml"
    x.write_text(xml)
    e = None
    if ext is not None:
        e = tmp_path / f"{name}.ext.toml"
        e.write_text(ext)
    out = mjcf.compile(x, tmp_path / "out", nsub=nsub, name=name, extension=e)
    return out, x


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the shipped law from its expanded MJCF

def _shipped_case(tmp_path):
    """the expanded MJCF with the shipped law's couplings (joint equalities), armature and damping (on the independent joints, as the
    law holds them per dof), springs and ball range springs (the extension table), added to the file's text (MjSpec.to_xml writes
    fewer digits than the file has)"""
    L = read_law(SHIPPED)
    x = EXPANDED.read_text()
    B = L["bodies"]
    by_qadr = {b["qadr"]: i for i, b in enumerate(B) if i and b["qadr"] >= 0 and b["jtype"] == "hinge"}
    springs = {by_qadr[s["qadr"]]: s for s in L["passive"]["coord_springs"]}
    eq = []
    for i, b in enumerate(B[1:], 1):
        if b.get("master_qadr", -1) >= 0:
            eq.append(f'<joint joint1="j{i}" joint2="j{by_qadr[b["master_qadr"]]}" polycoef="0 {b["coef"]!r} 0 0 0"/>')
            continue
        n = {"free": 6, "ball": 3, "hinge": 1}[b["jtype"]]
        arm = {L["armature"][b["dadr"] + k] for k in range(n)}
        dmp = {L["passive"]["damping"][b["dadr"] + k] for k in range(n)}
        assert len(arm) == 1 and len(dmp) == 1, "one armature and one damping per MuJoCo joint"
        attrs = f'armature="{arm.pop()!r}" damping="{dmp.pop()!r}"'
        if i in springs:
            attrs += f' stiffness="{springs[i]["k"]!r}" springref="{springs[i]["rest"]!r}"'
        old = f'<freejoint name="j{i}"/>' if b["jtype"] == "free" else f'<joint name="j{i}" '
        new = f'<joint name="j{i}" type="free" {attrs}/>' if b["jtype"] == "free" else f'<joint name="j{i}" {attrs} '
        assert x.count(old) == 1, old
        x = x.replace(old, new)
    assert x.count("</mujoco>") == 1
    x = x.replace("</mujoco>", "  <equality>\n    " + "\n    ".join(eq) + "\n  </equality>\n</mujoco>")
    ext = "".join(f'[joint.j{r["body"]}.range_spring]\norder = "zxy"\nrange = {json.dumps(r["range"])}\nexp_a = {r["exp_a"]!r}\n'
                  f'exp_w = {r["exp_w"]!r}\nd_lim = {json.dumps(r["d_lim"])}\nbeta = {r["beta"]!r}\n\n' for r in L["passive"]["ball_rom"])
    out, _ = _compile(tmp_path, x, ext, name="expanded")
    return L, out["law_dict"]


def _close(a, b, rel=TOL):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b), initial=0.0)) <= rel * max(1.0, float(np.max(np.abs(b), initial=0.0)))


def test_shipped_law_field_by_field(tmp_path):
    """bit for bit wherever both sides read the same compiled number; to round-off where an inverse or MuJoCo's principal axes enter
    (measured on Windows against the shipped law: invweight0 and diagA <= 3.1e-15 relative, the inertia tensor <= 1.1e-14, the geoms'
    size and quat <= 2e-16; the principal-axis quaternions of near-degenerate inertias differ up to 2.8e-8 while their tensors agree, so
    the tensor is compared)"""
    L, C = _shipped_case(tmp_path)
    for k in ("nq", "nv", "nb", "ne", "dofs", "armature", "qmap", "pairs"):
        assert C[k] == L[k], k
    for k in ("timestep", "nsub", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "impratio", "gravity", "cone", "integrator",
              "eulerdamp"):
        assert C["opt"][k] == L["opt"][k], k
    assert len(C["bodies"]) == len(L["bodies"])
    for i, (c, s) in enumerate(zip(C["bodies"], L["bodies"])):
        for k in ("parent", "jtype", "qadr", "dadr", "pos", "quat", "mass", "master_qadr", "master_dadr", "coef"):
            assert c.get(k) == s.get(k), (i, k, c.get(k), s.get(k))
        if i == 0:
            continue
        for k in ("ipos", "limited", "range") + (("axis",) if s["jtype"] == "hinge" else ()):
            assert c[k] == s[k], (i, k, c[k], s[k])
        assert _close(c["inertia_principal"], s["inertia_principal"], 1e-14), i
        assert _close(c["inertia"], s["inertia"], 1e-13), i                 # the source's fullinertia against MuJoCo's principal axes
        assert _close(c["inertia"], mjcf._full_inertia(s["iquat"], s["inertia_principal"]), 1e-13), i
    assert [g["name"] for g in C["geoms"]] == [g["name"] for g in L["geoms"]]
    for c, s in zip(C["geoms"], L["geoms"]):
        for k in ("body", "type", "pos"):
            assert c[k] == s[k], (c["name"], k)
        assert _close(c["size"], s["size"], 1e-15) and _close(c["quat"], s["quat"], 1e-15), c["name"]
    assert len(C["limits"]) == len(L["limits"]) == 60
    for c, s in zip(C["limits"], L["limits"]):
        for k in ("body", "joint", "dof", "qadr", "coef", "coupled", "range", "solref", "solimp", "margin"):
            assert c[k] == s[k], (s["joint"], k)
        assert _close(c["diagA"], s["diagA"], 1e-14), (s["joint"], c["diagA"], s["diagA"])
    assert _close(C["body_invweight0"], L["body_invweight0"], 1e-14)
    assert _close(C["dof_invweight0"], L["dof_invweight0"], 1e-14)
    assert C["passive"]["damping"] == L["passive"]["damping"]
    assert len(C["passive"]["coord_springs"]) == len(L["passive"]["coord_springs"]) == 2
    for c, s in zip(C["passive"]["coord_springs"], L["passive"]["coord_springs"]):
        assert {k: c[k] for k in ("dof", "qadr", "k", "rest")} == {k: s[k] for k in ("dof", "qadr", "k", "rest")}
    assert len(C["passive"]["ball_rom"]) == len(L["passive"]["ball_rom"]) == 2
    for c, s in zip(C["passive"]["ball_rom"], L["passive"]["ball_rom"]):
        assert {k: c[k] for k in s} == s


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. synthetic bodies

CHAINS = """<mujoco model="chains">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14">
    <flag eulerdamp="disable"/>
  </option>
  <default>
    <joint armature="0.01" damping="0.2"/>
    <geom contype="1" conaffinity="1" friction="0.9 0.01 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" conaffinity="5"/>
    <body name="pelvis" pos="0 0 1.0" quat="0.98 0.1 0.05 0.1">
      <freejoint name="root"/>
      <inertial pos="0.01 0.02 -0.01" mass="5" fullinertia="0.05 0.06 0.04 0.001 -0.002 0.003"/>
      <geom name="pelvis_cap" type="capsule" fromto="-0.1 0 0 0.1 0 0" size="0.05" contype="2" conaffinity="2"/>
      <body name="thigh_r" pos="0 -0.1 -0.05" quat="0.95 0.2 0.1 -0.2">
        <joint name="hip_r" type="ball"/>
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.005"/>
        <body name="shin_r" pos="0 0 -0.4">
          <joint name="knee_r" axis="0 1 0" range="-2.0 0.1" stiffness="3" springref="0.2"/>
          <joint name="knee_rot_r" axis="0.2 0 1" range="-0.3 0.3"/>
          <inertial pos="0.01 0 -0.2" mass="1.2" diaginertia="0.02 0.021 0.003"/>
          <body name="foot_r" pos="0 0 -0.4">
            <joint name="ankle_r" axis="1 0 0" range="-0.7 0.7" margin="0.01"/>
            <inertial pos="0.05 0 -0.02" mass="0.5" diaginertia="0.002 0.003 0.004"/>
            <geom name="heel_r" type="sphere" pos="-0.03 0 -0.05" size="0.03"/>
            <geom name="toe_r" type="capsule" fromto="0.05 -0.03 -0.05 0.12 0.03 -0.05" size="0.02" solmix="2" solref="0.03 1.2" margin="0.004"/>
          </body>
        </body>
      </body>
      <body name="thigh_l" pos="0 0.1 -0.05">
        <joint name="hip_l" type="ball" armature="0.02" damping="0.5"/>
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.005"/>
        <body name="shin_l" pos="0 0 -0.4">
          <joint name="knee_l" axis="0 1 0" range="-2.0 0.1"/>
          <inertial pos="0 0 -0.2" mass="1.2" diaginertia="0.02 0.02 0.003"/>
          <body name="foot_l" pos="0 0 -0.4" quat="0.99 0 0 0.14">
            <joint name="ankle_l" axis="1 0 0" range="-0.7 0.7"/>
            <inertial pos="0.05 0 -0.02" mass="0.5" diaginertia="0.002 0.003 0.004"/>
            <geom name="heel_l" type="sphere" pos="-0.03 0 -0.05" size="0.03" priority="1" condim="1" margin="0.002"/>
            <geom name="toe_l" type="ellipsoid" pos="0.08 0 -0.05" size="0.04 0.02 0.015" contype="4" conaffinity="0"/>
          </body>
        </body>
      </body>
      <body name="torso" pos="0 0 0.15">
        <joint name="spine_x" axis="1 0 0" range="-0.5 0.5"/>
        <joint name="spine_y" axis="0 1 0" range="-0.6 0.4"/>
        <joint name="spine_z" axis="0 0 1" stiffness="2"/>
        <inertial pos="0 0 0.2" mass="8" diaginertia="0.2 0.18 0.06"/>
        <geom name="chest" type="sphere" pos="0 0 0.3" size="0.12" contype="2" conaffinity="2"/>
        <body name="arm_r" pos="0 -0.2 0.3">
          <joint name="shoulder_r" axis="0 1 0"/>
          <inertial pos="0 0 -0.15" mass="1" diaginertia="0.01 0.01 0.002"/>
          <geom name="hand_r" type="sphere" pos="0 0 -0.3" size="0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# welded bodies (with mass, geoms and a moving body below one), explicit pairs overriding default ones, exclude, filterparent
WELDED = """<mujoco model="welded">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14">
    <flag eulerdamp="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" friction="0.7 0.02 0.002" solref="0.015 0.9"/>
    <body name="base_platform" pos="0 0 -0.01">
      <geom name="world_sphere" type="sphere" pos="2 0 0" size="0.2"/>
    </body>
    <body name="trunk" pos="0 0 0.9">
      <freejoint/>
      <inertial pos="0 0 0" mass="6" diaginertia="0.1 0.12 0.08"/>
      <geom name="trunk_geom" type="capsule" fromto="0 -0.1 0 0 0.1 0" size="0.06" contype="2" conaffinity="2"/>
      <body name="head" pos="0.02 0.01 0.35" quat="0.9 0.3 0.2 0.1">
        <inertial pos="0.01 0 0.05" mass="1.5" fullinertia="0.01 0.012 0.008 0.0005 0.0002 -0.0003"/>
        <geom name="skull" type="sphere" pos="0 0 0.08" size="0.09"/>
        <body name="jaw" pos="0.05 0 -0.02" quat="0.8 0 0.6 0">
          <inertial pos="0 0.01 0" mass="0.3" diaginertia="0.001 0.0012 0.0008"/>
          <geom name="jaw_geom" type="sphere" pos="0.02 0 0" size="0.03"/>
          <body name="ear" pos="0 0.05 0.02">
            <joint name="ear_hinge" axis="0 0 1" range="-1 1" armature="0.003"/>
            <inertial pos="0 0.02 0" mass="0.1" diaginertia="0.0002 0.0002 0.0001"/>
            <geom name="ear_geom" type="capsule" fromto="0 0 0 0 0.05 0" size="0.01"/>
          </body>
        </body>
      </body>
      <body name="leg_r" pos="0 -0.12 -0.05">
        <joint name="hip_r" type="ball" armature="0.02" damping="0.1"/>
        <inertial pos="0 0 -0.25" mass="2.5" diaginertia="0.04 0.04 0.006"/>
        <body name="shank_r" pos="0 0 -0.45" quat="0.97 0.1 -0.2 0">
          <inertial pos="0 0 -0.2" mass="1" diaginertia="0.01 0.012 0.002"/>
          <geom name="knee_cap_r" type="sphere" pos="0.03 0 0" size="0.025"/>
          <body name="foot_r" pos="0 0 -0.4">
            <joint name="ankle_r" axis="0 1 0" range="-0.8 0.6" armature="0.005" damping="0.05" solreflimit="0.01 0.8" solimplimit="0.8 0.9 0.002 0.4 3"/>
            <inertial pos="0.04 0 -0.02" mass="0.4" diaginertia="0.001 0.002 0.002"/>
            <geom name="sole_r" type="capsule" fromto="-0.04 0 -0.04 0.1 0 -0.04" size="0.025" solimp="0.85 0.97 0.002 0.6 2.5" solmix="0.5"/>
          </body>
        </body>
      </body>
      <body name="leg_l" pos="0 0.12 -0.05">
        <joint name="hip_l" type="ball" armature="0.02" damping="0.1"/>
        <inertial pos="0 0 -0.25" mass="2.5" diaginertia="0.04 0.04 0.006"/>
        <geom name="thigh_l" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.04" contype="2" conaffinity="2"/>
        <body name="foot_l" pos="0 0 -0.85">
          <joint name="ankle_l" axis="0 1 0" range="-0.8 0.6" armature="0.005"/>
          <inertial pos="0.04 0 -0.02" mass="0.4" diaginertia="0.001 0.002 0.002"/>
          <geom name="sole_l" type="sphere" pos="0 0 -0.04" size="0.03" condim="1"/>
          <geom name="toe_l" type="sphere" pos="0.1 0 -0.04" size="0.02"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair geom1="sole_l" geom2="floor" condim="3" friction="1.1 1.1 0.01 0.001 0.001" solref="0.025 1.1" solimp="0.9 0.96 0.001 0.5 2" margin="0.003"/>
    <pair geom1="knee_cap_r" geom2="thigh_l" condim="1"/>
    <exclude body1="leg_r" body2="leg_l"/>
  </contact>
</mujoco>
"""

# joint couplings (a hinge driven by another, in another body and in the same body), with armature, damping, stiffness and limits on
# the driven joints
COUPLED = """<mujoco model="coupled">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="100" ls_iterations="50" tolerance="1e-14">
    <flag eulerdamp="disable"/>
  </option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="trunk" pos="0 0 0.9">
      <freejoint/>
      <inertial pos="0 0 0.1" mass="6" diaginertia="0.1 0.12 0.08"/>
      <body name="spine1" pos="0 0 0.2">
        <joint name="flex1" axis="0 1 0" range="-0.5 0.5" armature="0.05" damping="1"/>
        <joint name="bend1" axis="1 0 0" range="-0.3 0.4" armature="0.04" damping="0.5"/>
        <inertial pos="0 0 0.1" mass="2" diaginertia="0.02 0.02 0.01"/>
        <body name="spine2" pos="0 0 0.2">
          <joint name="flex2" axis="0 1 0" range="-0.25 0.3" armature="0.01" damping="0.3" stiffness="4" springref="0.1"/>
          <joint name="bend2" axis="1 0 0" armature="0.02"/>
          <inertial pos="0 0 0.1" mass="2" diaginertia="0.02 0.02 0.01"/>
          <geom name="head" type="sphere" pos="0 0 0.2" size="0.08"/>
        </body>
      </body>
      <body name="leg_r" pos="0 -0.12 -0.05">
        <joint name="hip_r" type="ball" armature="0.02"/>
        <inertial pos="0 0 -0.25" mass="2.5" diaginertia="0.04 0.04 0.006"/>
        <body name="foot_r" pos="0 0 -0.85">
          <joint name="ankle_r" axis="0 1 0" range="-0.8 0.6" armature="0.005"/>
          <inertial pos="0.04 0 -0.02" mass="0.4" diaginertia="0.001 0.002 0.002"/>
          <geom name="sole_r" type="sphere" pos="0 0 -0.04" size="0.03"/>
        </body>
      </body>
      <body name="leg_l" pos="0 0.12 -0.05">
        <joint name="hip_l" type="ball" armature="0.02"/>
        <inertial pos="0 0 -0.25" mass="2.5" diaginertia="0.04 0.04 0.006"/>
        <body name="foot_l" pos="0 0 -0.85">
          <joint name="ankle_l" axis="0 1 0" range="-0.8 0.6" armature="0.005"/>
          <inertial pos="0.04 0 -0.02" mass="0.4" diaginertia="0.001 0.002 0.002"/>
          <geom name="sole_l" type="sphere" pos="0 0 -0.04" size="0.03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="flex2" joint2="flex1" polycoef="0 0.6 0 0 0"/>
    <joint joint1="bend1" joint2="bend2" polycoef="0 -1.3 0 0 0"/>
  </equality>
</mujoco>
"""


def _range_springs(names=("hip_r", "hip_l")):
    return "".join(f'[joint.{n}.range_spring]\norder = "zxy"\nrange = [[-0.5, 2.0], [-0.8, 0.5], [-0.7, 0.7]]\nexp_a = 0.5\nexp_w = 0.06\n'
                   f'd_lim = [3.0, 3.0, 0.4]\nbeta = 0.005\n\n' for n in names)


BODIES = {"chains": CHAINS, "welded": WELDED, "coupled": COUPLED}


@pytest.fixture(scope="module", params=sorted(BODIES))
def body(request, tmp_path_factory):
    name = request.param
    out, xml = _compile(tmp_path_factory.mktemp(name), BODIES[name], name=name)
    raw, m = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
    L = out["law_dict"]
    cpl = mjcf.couplings(m, name)
    _, _, jq, jd, _, _ = mjcf.tree(m, cpl)
    G = mjcf.coupling_matrix(m, cpl, jd, L["nv"])
    return dict(name=name, law=L, law_path=out["law"], raw=raw, m=m, cpl=cpl, jq=jq, jd=jd, G=G)


def _states(B, n, seed, low=False):
    """n random states in MuJoCo's qpos / qvel (the coupled joints at c q_master) and the engine's (q, v)"""
    rng = np.random.default_rng(seed)
    m, cpl, jq, jd, G = B["m"], B["cpl"], B["jq"], B["jd"], B["G"]
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jt = m.jnt_qposadr[j], mjcf.JNT[int(m.jnt_type[j])]
            if jt == "free":
                q[a:a + 3] = [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0.86 if low else rng.uniform(0.9, 1.2)]
                u = rng.normal(size=4) * [1, 0.15, 0.15, 1]
                q[a + 3:a + 7] = u / np.linalg.norm(u)
            elif jt == "ball":
                u = rng.normal(size=4) * [1, 0.3, 0.3, 0.3]
                q[a:a + 4] = u / np.linalg.norm(u)
            elif j not in cpl:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0)
                q[a] = rng.uniform(lo - 0.05, hi + 0.05)   # some states past a limit
        for j, (mst, c) in cpl.items():
            q[m.jnt_qposadr[j]] = c * q[m.jnt_qposadr[mst]]
        v = G @ rng.normal(size=G.shape[1])
        qr = np.concatenate([q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + {"free": 7, "ball": 4, "hinge": 1}[mjcf.JNT[int(m.jnt_type[j])]]]
                             for j in range(m.njnt) if j not in cpl])
        vr = np.linalg.lstsq(G, v, rcond=None)[0]
        out.append((q, v, qr, vr))
    return out


def _soft14(B):
    from diffneusim.engine.soft14 import Soft14
    return Soft14(B["law_path"])


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b), initial=0.0) / max(1.0, float(np.max(np.abs(b), initial=0.0))))


def _mat(qt):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(qt, np.float64))
    return R.reshape(3, 3)


def _mujoco_pairs(model):
    """the geom pairs (by name) MuJoCo's collision driver collides with every margin 10 m, so that its distance culling passes every
    pair"""
    m2 = copy.deepcopy(model)
    m2.geom_margin[:] = 10.0
    m2.pair_margin[:] = 10.0
    m2.body_margin[:] = 10.0   # the broadphase reads each body's compiled margin
    d = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d)
    return {frozenset((m2.geom(int(c.geom[0])).name, m2.geom(int(c.geom[1])).name)) for c in d.contact[:d.ncon]}


def _law_pairs(L):
    want = {frozenset((L["geoms"][p["g1"]]["name"], L["geoms"][p["g2"]]["name"])) for p in L["pairs"]}
    assert len(L["pairs"]) == len(want), "no pair twice"
    return want


def test_default_pairs_are_mujocos(body):
    """every geom pair MuJoCo's collision driver collides on the file as written is a law pair, and the reverse"""
    got, want = _mujoco_pairs(body["raw"]), _law_pairs(body["law"])
    assert got == want, (sorted(map(sorted, got - want)), sorted(map(sorted, want - got)))


def test_exclude_with_welded_children(tmp_path):
    """<exclude body1="leg_r" body2="leg_l"/> excludes the two named bodies' own geoms (engine_collision_driver.c compares body ids, not
    weld ids): a geom on leg_r's welded child (knee_cap_r on shank_r) still collides with leg_l's, as MuJoCo collides it on the file as
    written, though fusestatic moves it onto leg_r"""
    x = WELDED.replace('<pair geom1="knee_cap_r" geom2="thigh_l" condim="1"/>', "").replace(
        'size="0.04" contype="2" conaffinity="2"/>', 'size="0.04" contype="3" conaffinity="3"/>')
    out, xml = _compile(tmp_path, x, name="exclude_welded")
    got, want = _mujoco_pairs(mjcf.compiled(xml, False)), _law_pairs(out["law_dict"])
    assert frozenset(("knee_cap_r", "thigh_l")) in got
    assert got == want, (sorted(map(sorted, got - want)), sorted(map(sorted, want - got)))


def test_invweight0_is_mujocos(body):
    """body_invweight0 (per engine body, its MuJoCo body's) and dof_invweight0 equal the fused model's (MuJoCo's fusestatic) when no
    joint is coupled; with couplings, mj_setConst's rule (engine_setconst.c: a body's the mean of J M^-1 J' over its translation and
    its rotation, a free or ball joint's the mean of M^-1's diagonal over each block of three, a hinge's its diagonal entry) on the
    reduced model M_r = G' M G, J_r = J G at qpos0, from MuJoCo's M and Jacobians. The rule is applied here as the compiler applies it;
    test 1 checks the compiler's coupled invweight0 against the shipped law's, which an earlier exporter wrote (60 limits on coupled
    and independent hinges, the bodies and the dofs to 1e-14)"""
    L, m = body["law"], body["m"]
    src = mjcf.tree(m, body["cpl"])[1]
    if not body["cpl"]:
        assert L["body_invweight0"] == [list(map(float, m.body_invweight0[b])) for b in src]
        assert L["dof_invweight0"] == list(map(float, m.dof_invweight0))
        return
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    Me = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, Me)
    G = body["G"]
    Mi = np.linalg.inv(G.T @ Me @ G)
    for i, b in enumerate(src[1:], 1):
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBodyCom(m, d, jp, jr, b)
        A = np.vstack([jp, jr]) @ G @ Mi @ (np.vstack([jp, jr]) @ G).T
        assert _rel(L["body_invweight0"][i], [np.trace(A[:3, :3]) / 3, np.trace(A[3:, 3:]) / 3]) < TOL
    want, seen = [None] * L["nv"], set()
    for j in range(m.njnt):
        if j in body["cpl"]:
            continue
        a, jt = body["jd"][j], mjcf.JNT[int(m.jnt_type[j])]
        blocks = {"free": [(a, 3), (a + 3, 3)], "ball": [(a, 3)], "hinge": [(a, 1)]}[jt]
        for s, n in blocks:
            want[s:s + n] = [np.trace(Mi[s:s + n, s:s + n]) / n] * n
            seen.add(jt)
    assert seen == {"free", "ball", "hinge"} and _rel(L["dof_invweight0"], want) < TOL
    for lim in L["limits"]:
        assert _rel(lim["diagA"], lim["coef"] ** 2 * Mi[lim["dof"], lim["dof"]]) < TOL


def test_kinematics_and_smooth_dynamics(body):
    """the CPU law at random states against MuJoCo on the file as written: every moving body's frame, every law geom's world frame
    (the welded bodies' geoms through the fusion), the fused bodies' centres of mass, M, the bias and passive forces (G' times
    MuJoCo's with couplings, G = d qvel / d v), and without couplings MuJoCo's qacc_smooth"""
    s = _soft14(body)
    L, raw, m, G = body["law"], body["raw"], body["m"], body["G"]
    last = mjcf.tree(m, body["cpl"])[5]
    worst = {}
    for q, v, qr, vr in _states(body, 20, 1):
        o = s.smooth(qr, vr)
        d = mujoco.MjData(raw)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(raw, d)
        for b in range(1, m.nbody):
            rb, e = raw.body(m.body(b).name).id, last[b]
            worst["xpos"] = max(worst.get("xpos", 0), _rel(o["xpos"][e], d.xpos[rb]))
            worst["xmat"] = max(worst.get("xmat", 0), _rel(_mat(o["xquat"][e]), d.xmat[rb].reshape(3, 3)))
            group = [k for k in range(1, raw.nbody) if raw.body_weldid[k] == rb]
            com = sum(raw.body_mass[k] * d.xipos[k] for k in group) / max(sum(raw.body_mass[k] for k in group), 1e-300)
            if m.body_mass[b] > 0:
                worst["xipos"] = max(worst.get("xipos", 0), _rel(o["xipos"][e], com))
        for g in L["geoms"]:
            rg = raw.geom(g["name"]).id
            R, p = _mat(o["xquat"][g["body"]]), o["xpos"][g["body"]]
            worst["geom_xpos"] = max(worst.get("geom_xpos", 0), _rel(p + R @ g["pos"], d.geom_xpos[rg]))
            worst["geom_xmat"] = max(worst.get("geom_xmat", 0), _rel(R @ _mat(g["quat"]), d.geom_xmat[rg].reshape(3, 3)))
        M = np.zeros((raw.nv, raw.nv))
        mujoco.mj_fullM(raw, d, M)
        worst["M"] = max(worst.get("M", 0), _rel(o["M"], G.T @ M @ G))
        worst["bias"] = max(worst.get("bias", 0), _rel(o["bias"], G.T @ d.qfrc_bias))
        worst["passive"] = max(worst.get("passive", 0), _rel(o["passive"], G.T @ d.qfrc_passive))
        if not body["cpl"]:
            worst["qacc_smooth"] = max(worst.get("qacc_smooth", 0), _rel(o["qacc_smooth"], d.qacc_smooth))
    print(body["name"], {k: f"{x:.1e}" for k, x in worst.items()})
    assert all(x < TOL for x in worst.values()), worst


CONTACT_ROWS = (int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL), int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))


def _contacts_rows(body, q, v, qr, vr, s):
    """the engine's contacts and rows, and MuJoCo's on the fused model at the same state (its diagApprox reads the fused bodies'
    invweight0, as the law does)"""
    m = copy.deepcopy(body["m"])
    m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE   # efc_J as [nefc, nv]
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = q, v
    mujoco.mj_forward(m, d)
    return s.rows(qr, vr), d, d.efc_J.reshape(d.nefc, m.nv)


def test_contacts_and_rows(body):
    """near the floor, each engine contact is MuJoCo's (geom pair, distance, position, frame) with MuJoCo's mixed parameters
    (condim, friction, solref, solimp, margin), and the limit and contact rows equal MuJoCo's efc rows on the fused model: J, aref, and
    R and D, which carry diagApprox (MuJoCo 3.16 rewrites efc_diagA from R after the impedance, engine_core_constraint.c:2052, so a
    contact's diagApprox is compared through R; a limit's efc_diagA is not rewritten and is compared too). With couplings the rows'
    Jacobians are G' times MuJoCo's (a driven joint's limit a row on its master's coordinate, with a positive and a negative
    coefficient here), and diagA, R and D are not MuJoCo's (the law's invweight0 is the reduced model's). The fused model's contacts
    are MuJoCo's on the file as written at every state here (checked)"""
    s = _soft14(body)
    L, m, G = body["law"], body["m"], body["G"]
    gname = [g["name"] for g in L["geoms"]]
    ncon = nrow = 0
    worst = {}
    nlim = {(c, sg): 0 for c in (False, True) for sg in (-1.0, 1.0)}
    for q, v, qr, vr in _states(body, 60, 2, low=True):
        r, d, J = _contacts_rows(body, q, v, qr, vr, s)
        con = r["con"]
        mjc = d.contact[:d.ncon]
        dr = mujoco.MjData(body["raw"])
        dr.qpos[:], dr.qvel[:] = q, v
        mujoco.mj_forward(body["raw"], dr)
        key = lambda mm, cs: sorted((mm.geom(int(c.geom[0])).name, mm.geom(int(c.geom[1])).name, *np.round(c.pos, 9)) for c in cs)  # noqa: E731
        assert key(m, mjc) == key(body["raw"], dr.contact[:dr.ncon])
        assert len(con["pair"]) == d.ncon, (len(con["pair"]), d.ncon)
        used = set()
        for c in range(len(con["pair"])):
            p = L["pairs"][con["pair"][c]]
            names = (gname[p["g1"]], gname[p["g2"]])
            hit = [i for i in range(d.ncon) if i not in used and (m.geom(int(mjc[i].geom[0])).name, m.geom(int(mjc[i].geom[1])).name) == names
                   and np.allclose(mjc[i].pos, con["pos"][c], atol=1e-9)]
            assert len(hit) == 1, (names, con["pos"][c])
            i = hit[0]
            used.add(i)
            mc = mjc[i]
            worst["dist"] = max(worst.get("dist", 0), abs(con["dist"][c] - mc.dist))
            worst["frame"] = max(worst.get("frame", 0), _rel(con["frame"][c].ravel(), mc.frame))
            assert int(mc.dim) == p["condim"] == int(con["condim"][c])
            assert _rel(mc.friction, p["friction"]) < TOL and _rel(mc.solref, p["solref"]) < TOL and _rel(mc.solimp, p["solimp"]) < TOL
            assert abs(mc.includemargin - (p["margin"] - p["gap"])) < 1e-15
            # its rows: MuJoCo's efc rows of contact i, the engine's rows of contact c
            mr = [k for k in range(d.nefc) if d.efc_id[k] == i and int(d.efc_type[k]) in CONTACT_ROWS]
            er = [k for k in range(len(r["type"])) if r["type"][k] in (5, 6) and r["id"][k] == c]
            assert len(mr) == len(er) > 0
            for a, b in zip(er, mr):
                worst["J"] = max(worst.get("J", 0), _rel(r["J"][a], G.T @ J[b]))
                worst["aref"] = max(worst.get("aref", 0), _rel(r["aref"][a], d.efc_aref[b]))
                if not body["cpl"]:   # R and D read diagApprox, from invweight0: with couplings the reduced model's, not MuJoCo's
                    for f, mf in (("R", "efc_R"), ("D", "efc_D")):
                        worst[f] = max(worst.get(f, 0), _rel(r[f][a], getattr(d, mf)[b]))
                nrow += 1
            ncon += 1
        lim = [k for k in range(d.nefc) if int(d.efc_type[k]) == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)]
        el = [k for k in range(len(r["type"])) if r["type"][k] == 3]
        assert len(lim) == len(el)
        for a, b in zip(el, lim):
            # with couplings a driven joint's limit is a row on its master's coordinate: G' times MuJoCo's row on the driven joint
            # (MuJoCo's equality rows hold the coupling, the engine's coordinates do); diagA, R and D read the reduced model's invweight0
            assert int(d.efc_id[b]) == L["limits"][int(r["id"][a])]["joint"]
            worst["lim_J"] = max(worst.get("lim_J", 0), _rel(r["J"][a], G.T @ J[b]))
            worst["lim_pos"] = max(worst.get("lim_pos", 0), abs(r["pos"][a] - d.efc_pos[b]))
            worst["lim_aref"] = max(worst.get("lim_aref", 0), _rel(r["aref"][a], d.efc_aref[b]))
            if not body["cpl"]:
                for f, mf in (("diagA", "efc_diagA"), ("R", "efc_R"), ("D", "efc_D")):
                    worst["lim_" + f] = max(worst.get("lim_" + f, 0), _rel(r[f][a], getattr(d, mf)[b]))
            nlim[L["limits"][int(r["id"][a])]["coupled"], np.sign(L["limits"][int(r["id"][a])]["coef"])] += 1
            nrow += 1
    print(body["name"], ncon, "contacts", nrow, "rows", {k: f"{x:.1e}" for k, x in worst.items()}, "limit rows", nlim)
    assert ncon >= 10 and nrow >= 40, (ncon, nrow)
    assert nlim[False, 1.0] >= 3 and (not body["cpl"] or (nlim[True, 1.0] >= 3 and nlim[True, -1.0] >= 3)), nlim
    assert all(x < 1e-11 for x in worst.values()), worst


def test_substep_against_mujoco(body):
    """one substep of the constrained dynamics (the Newton solve to tolerance 1e-14, then Euler with explicit damping) against MuJoCo's
    mj_step on the fused model (Euler, eulerdamp disabled) at states with contacts and limits; bodies without couplings"""
    if body["cpl"]:
        pytest.skip("MuJoCo holds a coupling by a soft equality constraint, the engine exactly: their steps differ by the constraint's softness")
    s = _soft14(body)
    m = body["m"]
    worst = 0.0
    for q, v, qr, vr in _states(body, 10, 3, low=True):
        q1, v1, _, st = s.substep(qr, vr, np.zeros_like(vr))
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_step(m, d)
        worst = max(worst, _rel(v1, d.qvel))
    print(body["name"], f"substep qvel {worst:.1e}")
    assert worst < 1e-9, worst


def test_kernel_header_and_dnmodel(body, tmp_path):
    """the generated x14 header's checks pass (the compiler ran them), the .dnmodel's sizes are the law's, and its readers place every
    body where MuJoCo does at random states: diffneusim.model.monitor.DnModelMonitor (diffneusim.kinematics) and
    diffneusim.viz.dnrec_io.fk_poses. The free root's frame is the world's (its pos and quat zero and identity, as in every shipped
    body): MuJoCo's free joint places its body at qpos[0:7], so a root frame these readers compose with it would move every body twice.
    fk_poses is float64 (1e-12 relative); the monitor keeps the body offsets in float32 (monitor.py), 1e-6 m"""
    import torch
    from diffneusim.engine import gen14
    from diffneusim.model import model_dims, read_model
    from diffneusim.model.monitor import DnModelMonitor
    from diffneusim.viz.dnrec_io import fk_poses
    dst, summary = gen14.x14_header(body["law_path"], tmp_path)
    assert dst.is_file(), summary
    path = body["law_path"].with_name(f"{body['name']}.dnmodel")
    jm = read_model(path)
    nq, nv, nm, nb, _, _ = model_dims(jm)
    L = body["law"]
    assert (nq, nv, nm, nb) == (L["nq"], L["nv"], 0, L["nb"])
    root = jm["bodies"][1]
    assert root["joint"] == "free" and root["pos"] == [0.0] * 3 and root["quat"] == [1.0, 0.0, 0.0, 0.0], root
    raw, m = body["raw"], body["m"]
    last = mjcf.tree(m, body["cpl"])[5]
    mon = DnModelMonitor(path, device="cpu", fk_compile=False, twist_compile=False)
    worst = {}
    for q, v, qr, vr in _states(body, 10, 4):
        d = mujoco.MjData(raw)
        d.qpos[:] = q
        mujoco.mj_kinematics(raw, d)
        P, Q = mon.body_poses(torch.tensor(qr, dtype=torch.float64)[:, None])
        F = fk_poses(jm, qr)
        for b in range(1, m.nbody):
            rb, e = raw.body(m.body(b).name).id, last[b]
            worst["fk_poses pos"] = max(worst.get("fk_poses pos", 0), _rel(F[e, :3], d.xpos[rb]))
            worst["fk_poses mat"] = max(worst.get("fk_poses mat", 0), _rel(_mat(F[e, 3:7]), d.xmat[rb].reshape(3, 3)))
            worst["monitor pos"] = max(worst.get("monitor pos", 0), float(np.max(np.abs(P[e][:, 0].numpy() - d.xpos[rb]))))
            worst["monitor mat"] = max(worst.get("monitor mat", 0), float(np.max(np.abs(_mat(Q[e][:, 0].numpy()) - d.xmat[rb].reshape(3, 3)))))
    print(body["name"], {k: f"{x:.1e}" for k, x in worst.items()})
    assert worst["fk_poses pos"] < TOL and worst["fk_poses mat"] < TOL, worst
    assert worst["monitor pos"] < 1e-6 and worst["monitor mat"] < 1e-6, worst


def _rom_potential(r, th):
    """the range spring's potential at Z-X'-Y'' angles th: per angle a w P(d / w) on each side, d the angle's distance past the bound
    (negative inside), P(u) = e^u, continued linearly in the force past u = 12 (law14.h limexp: the force a e^u, a e^12 (1 + u - 12))"""
    a, w, out = r["exp_a"], r["exp_w"], 0.0
    for k in range(3):
        for dd in (r["range"][k][0] - th[k], th[k] - r["range"][k][1]):
            u = dd / w
            out += a * w * (np.exp(u) if u <= 12 else np.exp(12) * (1 + (u - 12) + (u - 12) ** 2 / 2))
    return out


def test_range_springs(tmp_path):
    """the extension table's ball range springs become the law's ball_rom, and the CPU law's passive force is the engine's spring: at
    random states (the balls up to past their bounds), Soft14's passive force less MuJoCo's (the dofs' damping and the hinge springs)
    is zero off the balls, and on each ball (MuJoCo's dofs: rotations about the ball body's axes) it is the spring, minus the gradient
    of its potential in the Z-X'-Y'' angles diffneusim.rom.angles reads, plus the limit damping -J' diag(d_lim e(th)) J omega, J the
    angles' rates per unit rotation and e the engagement 0.5 (2 + d_lo / sqrt(d_lo^2 + beta^2) + d_hi / sqrt(d_hi^2 + beta^2)) (rom.py,
    law14.h ball_rom_force); the gradient and J by central differences of the angles (h 1e-6, 1e-7 relative)"""
    import torch
    from diffneusim import rom
    out, xml = _compile(tmp_path, CHAINS, _range_springs(), name="chains_rom")
    L = out["law_dict"]
    R = L["passive"]["ball_rom"]
    assert [r["joint"] for r in R] == ["hip_r", "hip_l"]
    B = L["bodies"]
    for r in R:
        b = B[r["body"]]
        assert b["jtype"] == "ball" and (b["qadr"], b["dadr"]) == (r["qadr"], r["dadr"])
        assert r["range"] == [[-0.5, 2.0], [-0.8, 0.5], [-0.7, 0.7]] and r["d_lim"] == [3.0, 3.0, 0.4]
    from diffneusim.engine.soft14 import Soft14
    s, raw = Soft14(out["law"]), mjcf.compiled(xml, False)
    ang = lambda qb: rom.angles(torch.tensor(qb, dtype=torch.float64)).numpy()  # noqa: E731

    def turned(qb, w, h):   # the ball's quaternion turned by h about w in its body's frame (MuJoCo's ball velocity)
        dq, o = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, w, h)
        mujoco.mju_mulQuat(o, qb, dq)
        return o

    rng, h, worst, past = np.random.default_rng(5), 1e-6, {"off": 0.0, "ball": 0.0}, 0
    for _ in range(20):
        q = raw.qpos0.copy()
        for r in R:
            u = rng.normal(size=4) * [1, 0.6, 0.6, 0.6]
            q[r["qadr"]:r["qadr"] + 4] = u / np.linalg.norm(u)
        q[2] = 1.5
        v = rng.normal(size=raw.nv)
        o = s.smooth(q, v)
        d = mujoco.MjData(raw)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(raw, d)
        extra = o["passive"] - d.qfrc_passive
        balls = [k for r in R for k in range(r["dadr"], r["dadr"] + 3)]
        worst["off"] = max(worst["off"], float(np.max(np.abs(np.delete(extra, balls)))))
        for r in R:
            qb, om = q[r["qadr"]:r["qadr"] + 4], v[r["dadr"]:r["dadr"] + 3]
            th = ang(qb)
            past += any(th[k] < r["range"][k][0] or th[k] > r["range"][k][1] for k in range(3))
            E = np.eye(3)
            grad = np.array([(_rom_potential(r, ang(turned(qb, E[i], h))) - _rom_potential(r, ang(turned(qb, E[i], -h)))) / (2 * h) for i in range(3)])
            Jth = np.array([(ang(turned(qb, E[i], h)) - ang(turned(qb, E[i], -h))) / (2 * h) for i in range(3)]).T   # [angle, axis]
            dlo, dhi = np.array([r["range"][k][0] for k in range(3)]) - th, th - np.array([r["range"][k][1] for k in range(3)])
            eng = 0.5 * (2 + dlo / np.sqrt(dlo ** 2 + r["beta"] ** 2) + dhi / np.sqrt(dhi ** 2 + r["beta"] ** 2))
            want = -grad - Jth.T @ (np.asarray(r["d_lim"]) * eng * (Jth @ om))
            worst["ball"] = max(worst["ball"], _rel(extra[r["dadr"]:r["dadr"] + 3], want))
    print({k: f"{x:.1e}" for k, x in worst.items()}, past, "balls past a bound")
    assert past >= 10 and worst["off"] < TOL and worst["ball"] < 1e-7, (worst, past)


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. refusals

def _base(root="", world="", option="", flags='<flag eulerdamp="disable"/>', hip_r="", hip_l="", hip_l_type="ball", tail="",
          rootjoint="<freejoint/>",
          compiler='autolimits="true"', floor='<geom name="floor" type="plane" size="0 0 0.1"/>'):
    return f"""<mujoco><compiler angle="radian" {compiler}/>
  <option {option or 'timestep="0.002"'}>{flags}</option>
  <worldbody>{floor}{world}
    <body name="root" pos="0 0 1">{rootjoint}<inertial pos="0 0 0" mass="4" diaginertia="0.1 0.1 0.1"/>
      <body name="leg_r" pos="0 -0.1 0"><joint name="hip_r" type="ball" {hip_r}/><inertial pos="0 0 -0.2" mass="1" diaginertia="0.01 0.01 0.002"/>
        <geom name="foot_r" type="sphere" pos="0 0 -0.5" size="0.05"/></body>
      <body name="leg_l" pos="0 0.1 0"><joint name="hip_l" type="{hip_l_type}" {hip_l}/><inertial pos="0 0 -0.2" mass="1" diaginertia="0.01 0.01 0.002"/>
        <geom name="foot_l" type="sphere" pos="0 0 -0.5" size="0.05"/></body>
      {root}
    </body>
  </worldbody>{tail}
</mujoco>"""


def _hinges(n, name="h"):
    """n hinges below the root, three to a body (MuJoCo takes at most 6 dofs in a body), the bodies nested (one child of the root)"""
    out = ""
    for b in reversed(range((n + 2) // 3)):
        js = "".join(f'<joint name="{name}{k}" axis="{["1 0 0", "0 1 0", "0 0 1"][k % 3]}"/>' for k in range(3 * b, min(n, 3 * b + 3)))
        out = f'<body name="{name}_body{b}" pos="0 0 0.2">{js}<inertial pos="0 0 0.1" mass="1" diaginertia="0.01 0.01 0.01"/>{out}</body>'
    return out


def _balls(n, name="b"):
    """n nested bodies below the root, one ball joint each (one child of the root)"""
    out = ""
    for k in reversed(range(n)):
        out = f'<body name="{name}_body{k}" pos="0 0 0.2"><joint name="{name}{k}" type="ball"/><inertial pos="0 0 0.1" mass="1" diaginertia="0.01 0.01 0.01"/>{out}</body>'
    return out


ARM = '<body name="arm" pos="0 0 0.3"><joint name="elbow" axis="0 1 0" {}/><inertial pos="0 0 0.1" mass="1" diaginertia="0.01 0.01 0.01"/>{}</body>'

SLIDE = ('<body name="s" pos="0 0 0.2"><joint name="sl" type="slide" axis="1 0 0" {}/><inertial pos="0 0 0" mass="1" '
         'diaginertia="0.01 0.01 0.01"/></body>')

REFUSALS = {
    "coupling offset": (dict(root=ARM.format("", "") + _hinges(1, "c"),
                             tail='<equality><joint joint1="elbow" joint2="c0" polycoef="0.1 1 0 0 0"/></equality>'), r"c0 is not 0"),
    "limit on a curve": (dict(root=ARM.format('range="0 1"', "") + _hinges(1, "c"),
                              tail='<equality><joint joint1="elbow" joint2="c0" polycoef="0 1 0.5 0 0"/></equality>'), r"follows a curve of its master and has a limit"),
    "slide ref": (dict(root=SLIDE.format('ref="0.1"')), r"slide 'sl' has ref 0.1"),
    "two roots": (dict(world='<body name="other" pos="1 0 1"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>'),
                  r"one root, the only moving body under the world \(moving bodies under the world \['other', 'root'\]\)"),
    "two hinge roots": (dict(rootjoint='<joint type="hinge" axis="0 0 1"/>',
                             world='<body name="other" pos="1 0 1"><joint type="hinge" axis="0 1 0"/><inertial pos="0 0 0" mass="1" '
                                   'diaginertia="0.01 0.01 0.01"/></body>'), r"one root, the only moving body under the world"),
    "limited ball": (dict(hip_r='range="0 1"'), r"limited ball joint .*no cone limit"),
    "over 31 balls": (dict(root=_balls(30)), r"32 ball joints.*at most 31"),
    "38 to 64 dofs": (dict(root=_hinges(28)), r"40 dofs.*38 to 64"),
    "over 64 dofs": (dict(root=_hinges(53)), r"65 dofs.*no other body is supported"),
    "root children": (dict(root=_hinges(1, "a") + _hinges(1, "b") + _hinges(1, "c")), r"5 bodies under the root.*at most 4"),
    "joint off origin": (dict(root=ARM.format('pos="0.1 0 0"', "")), r"body's origin"),
    "hinge ref": (dict(root=ARM.format('ref="0.3"', "")), r"ref 0.3"),
    "ball stiffness": (dict(hip_r='stiffness="1"'), r"stiffness on ball"),
    "polynomial spring": (dict(root=ARM.format('stiffness="1 0.5"', "")), r"polynomial spring"),
    "friction loss": (dict(root=ARM.format('frictionloss="0.1"', "")), r"friction loss"),
    "coupling chain": (dict(root=ARM.format("", "") + _hinges(2, "c"),
                            tail='<equality><joint joint1="elbow" joint2="c0"/><joint joint1="c0" joint2="c1"/></equality>'), r"drives another"),
    "weld equality": (dict(root=ARM.format("", ""), tail='<equality><weld body1="arm" body2="leg_r"/></equality>'), r"couples joints only"),
    "box collider": (dict(root=ARM.format("", '<geom type="box" size="0.05 0.05 0.05" pos="0 0 -1.5"/>')), r"no collider"),
    "condim 6": (dict(root=ARM.format("", '<geom type="sphere" size="0.05" pos="0 0 -1" condim="6"/>')), r"condim 6"),
    "gap": (dict(root=ARM.format("", '<geom type="sphere" size="0.05" pos="0 0 -1" gap="0.01"/>')), r"gap"),
    "solreffriction": (dict(tail='<contact><pair geom1="foot_r" geom2="floor" solreffriction="0.02 1"/></contact>'), r"solreffriction"),
    "elliptic cone": (dict(option='cone="elliptic"'), r"elliptic cone"),
    "rk4": (dict(option='integrator="RK4"'), r"integrator mjINT_RK4"),
    "implicit damping": (dict(flags="", hip_r='damping="1"'), r"implicit damping"),
    "pgs": (dict(option='solver="PGS"'), r"Newton"),
    "fluid": (dict(option='density="1.2"'), r"fluid"),
    "noslip": (dict(option='noslip_iterations="3"'), r"noslip"),
    "contact disabled": (dict(flags='<flag eulerdamp="disable" contact="disable"/>'), r"option flags \['mjDSBL_CONTACT'\]"),
    "override": (dict(flags='<flag eulerdamp="disable" override="enable"/>'), r"mjENBL_OVERRIDE"),
    "gravcomp": (dict(root='<body name="g" pos="0 0 0.2" gravcomp="1"><joint axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/></body>'), r"gravity compensation"),
    "sensor": (dict(tail='<sensor><framepos objtype="body" objname="root"/></sensor>'), r"nsensor 1"),
    "motor without muscles": (dict(root=ARM.format("", ""), tail='<actuator><motor joint="elbow"/></actuator>'), r"torque actuators without muscles"),
    "fixed tendon": (dict(root=ARM.format("", ""), tail='<tendon><fixed name="ft"><joint joint="elbow" coef="1"/></fixed></tendon><actuator><general '
                                                       'tendon="ft" dyntype="muscle" gaintype="muscle" biastype="muscle" actearly="true" '
                                                       'gainprm="0.75 1.05 100 200 0.5 1.6 1.5 1.3 1.2" biasprm="0.75 1.05 100 200 0.5 1.6 1.5 1.3 1.2" lengthrange="0.01 2"/></actuator>'),
                     r"tendon 'ft': wrapping geometry, a pulley or a fixed tendon"),
    "mocap": (dict(world='<body name="mc" mocap="true" pos="1 0 0"><geom type="sphere" size="0.1" contype="0" conaffinity="0"/></body>'), r"nmocap 1"),
    "kept static body": (dict(root='<body name="welded" pos="0 0 0.2"><geom type="sphere" size="0.02" contype="0" conaffinity="0"/></body>',
                              tail='<contact><exclude body1="welded" body2="leg_r"/></contact>'), r"fusestatic kept: \['welded'\]"),
    "narrow limit": (dict(root=ARM.format('range="-0.01 0.01" margin="0.02"', "")), r"twice its margin"),
    "anisotropic friction": (dict(tail='<contact><pair geom1="foot_r" geom2="floor" condim="3" friction="1.0 0.05 0.005 0.0001 0.0001"/></contact>'),
                             r"friction \[1.0, 0.05, .*one friction for both tangents"),
    "input-free actuator": (dict(root=ARM.format("", ""), tail='<actuator><dcmotor joint="elbow" motorconst="0.5" resistance="1" input="none"/></actuator>'),
                            r"nactuator 1, nu 0: an actuator without a control input"),
    "pair on one body": (dict(hip_r="", root='<geom name="g1" type="sphere" size="0.05" pos="0 0 -0.3"/><geom name="g2" type="sphere" size="0.05" pos="0 0 -0.35"/>',
                              tail='<contact><pair geom1="g1" geom2="g2"/></contact>'), r"no relative dof"),
    "pair of world geoms": (dict(world='<geom name="w1" type="sphere" size="0.05" pos="1 0 0.02" contype="0" conaffinity="0"/>',
                                 tail='<contact><pair geom1="w1" geom2="floor"/></contact>'), r"no relative dof"),
    "timestep": (dict(option='timestep="0.001"'), r"timestep 0.001.*0.002 s, 5 "),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals(case, tmp_path):
    kw, pattern = REFUSALS[case]
    with pytest.raises(AssertionError, match=pattern):
        _compile(tmp_path, _base(**kw), name="refused")


def test_slide_compiles(tmp_path):
    """a slide joint compiles: the law's body "slide" with its axis, limit and spring, the .dnmodel's joint
    "slide", the x14 header with D16_BODY_SLIDE and kind 3 (the kernels' compile-time checks ran in mjcf.compile); tests/
    test_slide_joints.py checks its dynamics, rows, kernels and adjoint"""
    from diffneusim.engine import gen14
    from diffneusim.model import read_model
    out, _ = _compile(tmp_path, _base(root=SLIDE.format('range="-0.1 0.2" stiffness="5" springref="0.05"')), name="slide")
    L = out["law_dict"]
    i = next(k for k, b in enumerate(L["bodies"]) if b.get("joint_name") == "sl")
    b = L["bodies"][i]
    assert b["jtype"] == "slide" and b["axis"] == [1.0, 0.0, 0.0] and b["range"] == [-0.1, 0.2], b
    assert [(x["body"], x["range"]) for x in L["limits"]] == [(i, [-0.1, 0.2])], L["limits"]
    assert [(x["dof"], x["k"], x["rest"]) for x in L["passive"]["coord_springs"]] == [(b["dadr"], 5.0, 0.05)]
    assert read_model(out["law"].with_name("slide.dnmodel"))["bodies"][i]["joint"] == "slide"
    dst, _ = gen14.x14_header(out["law"], tmp_path)
    t = dst.read_text()
    assert "#define D16_BODY_SLIDE" in t and f"constexpr int kJtype[{L['nb']}]" in t, t[:400]


def test_hinge_root_compiles(tmp_path):
    """a hinge root compiles: the law's body 1 a hinge at the MJCF body's pose (the world its parent), the two hip
    balls after it, and the x14 header with D16_BODY_NOFREE_ROOT and the ball tables (the kernels' compile-time checks ran in
    mjcf.compile); a planar root (slide, slide, hinge on one body) is three engine bodies, the first the root; tests/test_nonfree_root.py
    checks the dynamics, rows, kernels and adjoint"""
    from diffneusim.engine import gen14
    out, _ = _compile(tmp_path / "h", _base(rootjoint='<joint name="rh" type="hinge" axis="0 0 1"/>'), name="hroot")
    L = out["law_dict"]
    b = L["bodies"][1]
    assert (b["jtype"], b["parent"], b["qadr"], b["dadr"], b["pos"], b["quat"]) == ("hinge", 0, 0, 0, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]), b
    assert [x["jtype"] for x in L["bodies"][2:]] == ["ball", "ball"] and (L["nq"], L["nv"]) == (9, 7)
    t = gen14.x14_header(out["law"], tmp_path / "h")[0].read_text()
    assert "#define D16_BODY_NOFREE_ROOT" in t and "#define D16_BODY_BALLS" in t and "constexpr int kBallQ[2] = {1, 5};" in t, t[:600]
    planar = '<joint name="px" type="slide" axis="1 0 0"/><joint name="pz" type="slide" axis="0 0 1"/><joint name="pr" axis="0 -1 0"/>'
    out, _ = _compile(tmp_path / "p", _base(rootjoint=planar), name="planar")
    L = out["law_dict"]
    assert [(x["jtype"], x["parent"]) for x in L["bodies"][1:4]] == [("slide", 0), ("slide", 1), ("hinge", 2)], L["bodies"][1:4]
    t = gen14.x14_header(out["law"], tmp_path / "p")[0].read_text()
    assert "#define D16_BODY_NOFREE_ROOT" in t and "#define D16_BODY_SLIDE" in t


def test_refusals_of_the_extension_and_arguments(tmp_path):
    with pytest.raises(AssertionError, match=r"a ball joint's"):
        _compile(tmp_path / "a", _base(root=ARM.format("", "")), '[joint.elbow.range_spring]\norder = "zxy"\nrange = [[0, 1], [0, 1], [0, 1]]\n'
                 'exp_a = 1.0\nexp_w = 0.1\nd_lim = [1.0, 1.0, 1.0]\nbeta = 0.005\n')
    with pytest.raises(AssertionError, match=r"needs exactly"):
        _compile(tmp_path / "b", _base(), '[joint.hip_r.range_spring]\norder = "zxy"\nrange = [[0, 1], [0, 1], [0, 1]]\nexp_a = 1.0\n')
    with pytest.raises(AssertionError, match=r"no such joint"):
        _compile(tmp_path / "c", _base(), '[joint.nothere.range_spring]\norder = "zxy"\n')
    with pytest.raises(AssertionError, match=r"unknown section"):
        _compile(tmp_path / "d", _base(), "[tendon.x]\na = 1\n")
    with pytest.raises(AssertionError, match=r"nsub is the control step's substep count"):
        _compile(tmp_path / "e", _base(), nsub=0)
    with pytest.raises(AssertionError, match=r"nsub 4.*0.002 s, 5 "):
        _compile(tmp_path / "e2", _base(), nsub=4)
    # the base itself compiles: the refusals above are the snippets'
    _compile(tmp_path / "f", _base())



def test_engine_substep_is_the_engines():
    """the substep the compiler admits (mjcf.ENGINE_SUBSTEP) is the one every engine build runs: engine14's DT_LAW and NSUB_LAW (its
    load check refuses another, engine14.load_ext) and LiveSim14's fixed_dt; engine14 binds a body when imported, so it is read in a
    process of its own"""
    import subprocess
    code = (f"import json; import diffneusim.options as dno; dno.set(D16_BODY={dno.OPTIONS['D16_BODY']!r}); "
            "from diffneusim.engine import engine14 as E; from diffneusim.engine.live14 import LiveSim14; "
            "print('RESULT ' + json.dumps([E.DT_LAW, E.NSUB_LAW, LiveSim14.fixed_dt]))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=dict(__import__("os").environ, PYTHONPATH=str(ROOT)))
    assert r.returncode == 0, r.stderr[-3000:]
    dt, nsub, live = json.loads(r.stdout.split("RESULT ", 1)[1])
    assert mjcf.ENGINE_SUBSTEP == (dt, nsub) and live == dt, (mjcf.ENGINE_SUBSTEP, dt, nsub, live)


def _spheres(n, z, ct, ca, prefix):
    return "".join(f'<geom name="{prefix}{k}" type="sphere" pos="{0.01 * (k % 10)} {0.01 * (k // 10)} {z}" size="0.005" contype="{ct}" conaffinity="{ca}"/>'
                   for k in range(n))


def _many_pairs():
    """23 spheres on each leg, colliding with the other leg's (529 pairs), not with the floor"""
    x = _base()
    for leg in ("foot_r", "foot_l"):
        old = f'<geom name="{leg}" type="sphere" pos="0 0 -0.5" size="0.05"/>'
        assert x.count(old) == 1
        x = x.replace(old, old + _spheres(23, -0.5, 2, 2, leg + "_s"))
    return x


KERNEL_SHAPES = {   # bodies past the kernels' compile-time shapes, each refused with the kernel header's own assertion
    "532 contact pairs": (_many_pairs, r"532 contact pairs.*l2x14.cuh:\d+: the row cap fits the hand's and the tape's u8 row fields.*512"),
    "223 geoms": (lambda: _base(root=_spheres(220, -0.9, 1, 0, "s")), r"223 geoms.*kp14.cuh:\d+: 8 worlds per SM.*geom"),
}


def _driven(n):
    """the base with n more hinges in one chain, all but the first coupled to it"""
    return _base(root=_hinges(n, "c"), tail="<equality>" + "".join(
        f'<joint joint1="c{k}" joint2="c0" polycoef="0 0.5 0 0 0"/>' for k in range(1, n)) + "</equality>")


@pytest.mark.parametrize("case, xml, slots", [
    ("34 dofs, 26 bodies", lambda: _base(root=_hinges(22)), 1),    # its dof class holds 64 bodies in two slots: this one needs one
    ("13 dofs, 36 bodies", lambda: _driven(32), 2),                # its class holds 32 in one
    ("13 dofs, 66 bodies", lambda: _driven(62), 2)])               # the most: 64 below the root
def test_scan_slots_follow_the_body_count(case, xml, slots, tmp_path):
    """a body whose count of bodies below the root its dof class's scan does not hold gets its own slots (gen14.py D16_BODY_SCAN_SLOTS)"""
    c, _ = _compile(tmp_path, xml(), name="slots")
    L = c["law_dict"]
    assert f"{L['nv']} dofs, {L['nb']} bodies" == case
    from diffneusim.engine import gen14
    dst, _ = gen14.x14_header(c["law"], tmp_path)
    assert re.findall(r"^#define D16_BODY_SCAN_SLOTS (\d)$", dst.read_text(), re.M) == [str(slots)]


def test_more_bodies_than_the_scan_holds(tmp_path):
    with pytest.raises(AssertionError, match=r"65 bodies below the root"):
        _compile(tmp_path, _driven(63), name="slots")


@pytest.mark.parametrize("case", sorted(KERNEL_SHAPES))
def test_kernel_shapes_refused(case, tmp_path):
    """the kernels' compile-time shapes (the tree scan's slots for the body count, the hand's field widths for the contact pairs, kernel
    P's shared memory for the residency) are checked by compiling the kernels' own headers on the host against the body's generated
    header (mjcf.check_kernels): each body here passed the compiler before and stopped the engine's build"""
    xml, pattern = KERNEL_SHAPES[case]
    with pytest.raises(AssertionError, match=pattern):
        _compile(tmp_path, xml(), name="shape")
