"""Torque actuators (MJCF <motor> and <general dyntype="filter" / "filterexact"> on a hinge or a slide; the law's "motors") in the 14x
engine, CPU only, on one synthetic body compiled from MJCF by the compiler:

  T1  a free root with a leg (a limited hip under a muscle and a filter motor: a motor and a muscle on the same hinge; a knee with a
      <motor>; a foot sphere) and a probe on a slide with a filterexact motor; T0 is T1 without its three motors.

  1. The compiler and the generator: the law's motors (name, joint, dof, qadr, gear, dyn, tau), the controls after the muscles, the
     header's D16_BODY_QFRC for T1 only (T0's law has no motors key); the refusals, each by its message: a motor before a muscle, a
     bias, a gain other than 1, a force limit, an activation range, a control range other than [-1, 1] or none, a gear off its first
     axis or not positive, a free or a ball joint, a coupled hinge, an integrator, a filter without actearly, with tau 0, with tau under
     MuJoCo's mjMINVAL (which MuJoCo would run at mjMINVAL) or with dynprm past its tau, an actuator armature, damping or delay, an
     actuator group <option actuatorgroupdisable> disables, an unnamed motor, motors without muscles, the clampctrl disable flag with
     motors, and a motor named in the extension's [actuator] table.
  2. The motors' law (diffneusim.engine.motors14) against MuJoCo 3.16.0's mj_step on T1's MJCF, the muscle disabled in MuJoCo (its
     actuator group): per substep each motor's actuator_force against the activation and its qfrc_actuator against the force on its
     dof, and MuJoCo's act after the control step against mact, with controls inside and past [-1, 1] and nonzero starting activations;
     the same on T1 with a second <motor> on the knee (two motors on one dof).
  3. The CPU engine's applied force: T1's build with a zero force steps bit for bit as T0's build (two control steps, the muscle on);
     one control step with a different force per substep steps bit for bit as five control steps of one substep each, substep k given
     force k (the per-substep indexing); the force changes the state; and a run without a new set_qfrc is refused (each run consumes
     the force it was given).

The GPU forward, the substep's summed force (muscle plus motor, recorded) and the adjoint through both groups of controls are
tests/test_torque_actuators_gpu.py's.

    python -m pytest tests/test_torque_actuators.py -s
"""
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_slide_joints as SJ  # noqa: E402  (its MJCF pieces, CPU engine runner and states)
from diffneusim.engine import cpu_lib, gen_body  # noqa: E402
from diffneusim.model import mjcf  # noqa: E402
from test_mjcf_muscles import MILLARD  # noqa: E402

H, NSUB = 0.002, 5
TOL_LAW = 1e-14   # the motors' law against mj_step: float64 round-off (MuJoCo's filterexact multiplies in another order)

T1 = """    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="base" pos="0 0 0.8">
      <freejoint name="root"/>
      <inertial pos="0 0 0.02" mass="4" diaginertia="0.06 0.05 0.04"/>
      <site name="base_s" pos="0.04 0.02 0.03"/>
      <body name="thigh" pos="0 -0.08 -0.05">
        <joint name="hip" axis="1 0 0" range="-0.9 0.9"/>
        <inertial pos="0 0 -0.15" mass="1.2" diaginertia="0.012 0.012 0.003"/>
        <site name="th_s" pos="0.02 0 -0.12"/>
        <body name="shank" pos="0 0 -0.3">
          <joint name="knee" axis="1 0 0" range="-1.2 0.2"/>
          <inertial pos="0 0 -0.15" mass="0.6" diaginertia="0.005 0.005 0.001"/>
          <geom name="foot" type="sphere" pos="0 0 -0.32" size="0.04"/>
        </body>
      </body>
      <body name="probe" pos="0.1 0.05 0">
        <joint name="ext" type="slide" axis="0 0 1" range="-0.1 0.1"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.0004 0.0004 0.0004"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <spatial name="t_m_hip"><site site="base_s"/><site site="th_s"/></spatial>
  </tendon>
"""
MOTORS = ('    <general name="hip_mot" joint="hip" dyntype="filter" dynprm="0.05" gaintype="fixed" gainprm="1" biastype="none" '
          'actearly="true" gear="30" ctrlrange="-1 1"/>\n'
          '    <motor name="knee_mot" joint="knee" gear="8" ctrlrange="-1 1"/>\n'
          '    <general name="ext_mot" joint="ext" dyntype="filterexact" dynprm="0.02" actearly="true" gear="50" ctrlrange="-1 1"/>\n')
WANT = [dict(name="hip_mot", joint="hip", gear=30.0, dyn="filter", tau=0.05), dict(name="knee_mot", joint="knee", gear=8.0, dyn="none"),
        dict(name="ext_mot", joint="ext", gear=50.0, dyn="filterexact", tau=0.02)]


def _xml(motors=MOTORS, muscle=True, option="", extra="", first=""):
    head = SJ.HEAD.format(name="t1", gravity="")
    if option:
        head = head.replace('<flag eulerdamp="disable"/>', option)
    body = T1 if muscle else T1.replace('  <tendon>\n    <spatial name="t_m_hip"><site site="base_s"/><site site="th_s"/></spatial>\n  </tendon>\n', "")
    mus = (SJ.MUSCLE.format(n="m_hip") + "\n") if muscle else ""
    return head + body + extra + "  <actuator>\n" + first + mus + motors + "  </actuator>\n</mujoco>\n"


def build_body(d, xml=None, name="t1", muscle=True):
    """compile T1 (or xml) into directory d: the fields test_slide_joints.py's helpers read"""
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    x, e = d / f"{name}.xml", d / f"{name}.ext.toml"
    x.write_bytes((xml or _xml()).encode())
    e.write_bytes(((SJ.ACT.format(n="m_hip") + MILLARD) if muscle else "").encode())
    c = mjcf.compile(x, d / "out", nsub=NSUB, name=name, extension=e)
    raw, m = mjcf.compiled(x, False), mjcf.compiled(x, True)
    L = c["law_dict"]
    hdr = gen_body.ensure_headers(c["law"], c["case"], c["model"])
    return dict(name="T1", c=c, xml=x, raw=raw, m=m, law=L, hdr=hdr, slides=["ext"], dir=d)


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    return dict(T1=build_body(tmp_path_factory.mktemp("T1")), T0=build_body(tmp_path_factory.mktemp("T0"), _xml(motors="")))


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the compiler and the generator

REFUSALS = [   # (name, xml, the refusal's text)
    ("motor before muscle", _xml(motors="", first=MOTORS), "follows a torque actuator"),
    ("bias", _xml(MOTORS.replace('biastype="none"', 'biastype="affine" biasprm="0 0 -1"')), "a bias is not in the engine"),
    ("gain", _xml(MOTORS.replace('gainprm="1"', 'gainprm="2"')), "gain is fixed at 1"),
    ("force limit", _xml(MOTORS.replace('gear="8"', 'gear="8" forcerange="-5 5"')), "a force limit"),
    ("activation range", _xml(MOTORS.replace('dynprm="0.05"', 'dynprm="0.05" actrange="-1 1"')), "an activation range"),
    ("control range", _xml(MOTORS.replace('gear="8" ctrlrange="-1 1"', 'gear="8" ctrlrange="-2 2"')), "limited to [-1, 1]"),
    ("no control range", _xml(MOTORS.replace('gear="8" ctrlrange="-1 1"', 'gear="8"')), "limited to [-1, 1]"),
    ("gear off axis", _xml(MOTORS.replace('gear="8"', 'gear="8 1 0 0 0 0"')), "the rest 0"),
    ("free joint", _xml(MOTORS.replace('joint="knee"', 'joint="root"')), "drives a hinge or a slide"),
    ("integrator", _xml(MOTORS.replace('dyntype="filterexact"', 'dyntype="integrator"')), "activation is none"),
    ("no actearly", _xml(MOTORS.replace('actearly="true" gear="30"', 'gear="30"')), "actearly"),
    ("tau 0", _xml(MOTORS.replace('dynprm="0.05"', 'dynprm="0"')), "time constant is positive"),
    ("unnamed", _xml(MOTORS.replace('<motor name="knee_mot" ', "<motor ")), "is named"),
    ("no muscles", _xml(muscle=False), "without muscles"),
    ("clampctrl", _xml(option='<flag eulerdamp="disable" clampctrl="disable"/>'), "clampctrl"),
    ("coupled", _xml(extra='  <equality><joint joint1="knee" joint2="hip" polycoef="0 0.5 0 0 0"/></equality>\n'), "is coupled"),
    ("ball joint", _xml().replace('<joint name="ext" type="slide" axis="0 0 1" range="-0.1 0.1"/>', '<joint name="ext" type="ball"/>'),
     "drives a hinge or a slide"),
    ("negative gear", _xml(MOTORS.replace('gear="8"', 'gear="-8"')), "gear[0] > 0"),
    ("tau under mjMINVAL", _xml(MOTORS.replace('dynprm="0.05"', 'dynprm="1e-20"')), "at least mjMINVAL"),
    ("dynprm past tau", _xml(MOTORS.replace('dynprm="0.05"', 'dynprm="0.05 0.1"')), "reads only its time constant"),
    ("armature", _xml(MOTORS.replace('actearly="true" gear="30"', 'actearly="true" gear="30" armature="0.01"')), "actuator_armature or"),
    ("damping", _xml(MOTORS.replace('actearly="true" gear="30"', 'actearly="true" gear="30" damping="0.1"')), "actuator_armature or"),
    ("delay", _xml(MOTORS.replace('actearly="true" gear="30"', 'actearly="true" gear="30" nsample="4" delay="0.004"')), "a control delay"),
    ("group disabled", _xml(MOTORS.replace('<motor name="knee_mot" ', '<motor name="knee_mot" group="2" ')).replace(
        '<option ', '<option actuatorgroupdisable="2" ', 1), "which <option actuatorgroupdisable> disables"),
    ("motor in the extension", _xml(), "no such muscle in the MJCF", SJ.ACT.format(n="hip_mot")),
]


def test_compiled_motors_and_header(bodies, tmp_path):
    L1, L0 = bodies["T1"]["law"], bodies["T0"]["law"]
    m = bodies["T1"]["m"]
    got = [{k: v for k, v in mo.items() if k not in ("dof", "qadr")} for mo in L1["motors"]]
    assert got == WANT, got
    for mo in L1["motors"]:   # the dof and coordinate are the joint's own (one joint per body, no coupling: MuJoCo's addresses)
        j = m.joint(mo["joint"]).id
        assert (mo["dof"], mo["qadr"]) == (int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j])), mo
    assert "motors" not in L0, "a body without torque actuators has no motors key"
    assert {k: v for k, v in L1.items() if k not in ("motors", "source")} == {k: v for k, v in L0.items() if k != "source"}
    x1, x0 = (pathlib.Path(bodies[k]["hdr"]["x14"]).read_text() for k in ("T1", "T0"))
    assert "#define D16_BODY_QFRC" in x1 and "D16_BODY_QFRC" not in x0
    raw = bodies["T1"]["raw"]
    assert [mujoco.mj_id2name(raw, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(raw.nu)] == ["m_hip", "hip_mot", "knee_mot", "ext_mot"]
    for name, xml, msg, *more in REFUSALS:   # (more: extension text past the muscle's entry and its set)
        x = tmp_path / f"{name.replace(' ', '_')}.xml"
        x.write_bytes(xml.encode())
        e = tmp_path / f"{name.replace(' ', '_')}.ext.toml"
        e.write_bytes(((SJ.ACT.format(n="m_hip") + "".join(more) + MILLARD) if "m_hip" in xml else "").encode())
        with pytest.raises(AssertionError, match=msg.replace("[", r"\[").replace("]", r"\]")):
            ctx = mjcf.build_law(x, nsub=NSUB, name="r", extension=e)
            mjcf.muscles(ctx, ctx["ext"])   # (as compile does: the extension's entries are checked against the muscles)
    print(f"compiler: {len(L1['motors'])} motors, {len(REFUSALS)} refusals")


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the motors' law against mj_step

def test_motor_law_against_mujoco(bodies, tmp_path):
    worst, n = _law_vs_mujoco(bodies["T1"]["xml"], bodies["T1"]["law"], ([0.4, -0.7, 0.9], [0.1, 0.0, -0.3]),
                              ([1.7, -2.0, -1.3], [-0.6, 0.0, 0.8]), ([-1.0, 1.0, 0.0], [1.0, 0.0, -1.0]))
    print(f"motors' law vs mj_step: {n} (substep, motor) forces, worst {worst:.1e} (in units of each motor's gear)")
    assert worst < TOL_LAW, worst
    x = tmp_path / "two.xml"   # a second <motor> on the knee: two motors' forces summed on one dof (index_add)
    x.write_bytes(_xml(MOTORS + '    <motor name="knee_mot2" joint="knee" gear="5" ctrlrange="-1 1"/>\n').encode())
    e = tmp_path / "two.ext.toml"
    e.write_bytes((SJ.ACT.format(n="m_hip") + MILLARD).encode())
    L2 = mjcf.build_law(x, nsub=NSUB, name="two", extension=e)["law"]
    assert [mo["dof"] for mo in L2["motors"]].count(bodies["T1"]["law"]["motors"][1]["dof"]) == 2, L2["motors"]
    worst2, n2 = _law_vs_mujoco(x, L2, ([0.4, -0.7, 0.9, 0.6], [0.1, 0.0, -0.3, 0.0]), ([1.7, -2.0, -1.3, -0.5], [-0.6, 0.0, 0.8, 0.0]))
    print(f"two motors on one dof vs mj_step: {n2} (substep, motor) forces, worst {worst2:.1e}")
    assert worst2 < TOL_LAW, worst2


def _law_vs_mujoco(xml, L, *cases):
    """the motors' law against mj_step on xml (its muscle disabled in MuJoCo) for cases (controls, starting activations): the worst
    difference over each substep's actuator force, each dof's summed qfrc_actuator and the final activation, in units of each motor's
    gear, and the count of (substep, motor) forces"""
    import torch
    from diffneusim.engine.motors14 import Motors
    raw = mjcf.compiled(xml, False)   # (a fresh model: its actuator group is changed below)
    raw.actuator_group[0] = 3            # the muscle off in MuJoCo (mj_actuatorDisabled): only the motors' force is compared
    raw.opt.disableactuator = 1 << 3
    mots = Motors(L["motors"], L["nv"], H, torch.float64, "cpu")
    ids = [raw.actuator(mo["name"]).id for mo in L["motors"]]
    worst, n = 0.0, 0
    for us, a0 in cases:
        d = mujoco.MjData(raw)
        mujoco.mj_resetData(raw, d)
        d.qpos[:] = raw.qpos0
        d.qpos[2] = 1.5   # in the air
        for i, a in zip(ids, a0):
            if raw.actuator_actnum[i]:
                d.act[raw.actuator_actadr[i]] = a
        for i, uu in zip(ids, us):
            d.ctrl[i] = uu
        U, A0 = torch.tensor([us], dtype=torch.float64), torch.tensor([a0], dtype=torch.float64)
        f, a1 = mots.forces(U, A0, NSUB)
        acts = [mots.forces(U, A0, k + 1)[1] for k in range(NSUB)]   # each motor's activation after substep k (a <motor>'s: its control)
        for k in range(NSUB):
            mujoco.mj_step(raw, d)
            for j, (i, mo) in enumerate(zip(ids, L["motors"])):
                ak = float(acts[k][0, j])
                worst = max(worst, abs(float(d.actuator_force[i]) - ak), abs(float(d.qfrc_actuator[raw.jnt_dofadr[raw.joint(mo["joint"]).id]])
                                                                                            - float(f[k, 0, mo["dof"]])) / mo["gear"])
                n += 1
        for j, (i, mo) in enumerate(zip(ids, L["motors"])):
            if raw.actuator_actnum[i]:
                worst = max(worst, abs(float(d.act[raw.actuator_actadr[i]]) - float(a1[0, j])))
            else:   # (a <motor> has no activation in MuJoCo: mact holds its clipped control)
                worst = max(worst, abs(min(1.0, max(-1.0, us[j])) - float(a1[0, j])))
    return worst, n


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. the CPU engine's applied force

ENGINE = """
import json, numpy as np, torch
from diffneusim.engine import cpu14
q = torch.tensor({q!r}, dtype=torch.float64); v = torch.tensor({v!r}, dtype=torch.float64); w = torch.zeros_like(v)
n, nv, nsub = q.shape[0], v.shape[1], {nsub}
E0 = cpu14.CpuEngine14(n, torch.float64, {case0!r}, {lib0!r})
E1 = cpu14.CpuEngine14(n, torch.float64, {case1!r}, {lib1!r})
assert E1.E.qfrc_build and not E0.E.qfrc_build
a = torch.full((n, E0.E.nm), 0.15, dtype=torch.float64); u = torch.full((n, E0.E.nm), 0.25, dtype=torch.float64)
lce = E0.equil_lce(q, torch.as_tensor(E0.case["lopt"], dtype=torch.float64)[None].expand(n, -1).clone(), a, torch.ones(n, dtype=torch.bool))
s0 = [x.numpy() for x in (q, v, w, lce, a)]
res = {{}}
o0 = E0.E.run_flags(*s0, u.numpy(), steps=2)[0]
E1.E.set_qfrc(np.zeros((2, nsub, n, nv)), steps=2)
o1 = E1.E.run_flags(*s0, u.numpy(), steps=2)[0]
res["zero_force_vs_plain"] = max(float(np.max(np.abs(x - y))) for x, y in zip(o0, o1))
Q = np.random.default_rng(5).normal(size=(nsub, n, nv)) * 3.0
E1.E.set_qfrc(Q[None])
oa = E1.E.run_flags(*s0, u.numpy())[0]
s = s0
for k in range(nsub):
    E1.E.set_qfrc(Q[k][None, None], nsub=1)
    s = E1.E.run_flags(*s, u.numpy(), nsub=1)[0]
res["one_step_vs_substeps"] = max(float(np.max(np.abs(x - y))) for x, y in zip(oa, s))
E1.E.set_qfrc(np.zeros((1, nsub, n, nv)))
oz = E1.E.run_flags(*s0, u.numpy())[0]
res["force_effect_dv"] = float(np.max(np.abs(oa[1] - oz[1])))
import pytest
for run in (E1.E.run, E1.E.run_flags, E1.E.step_rec):   # each run consumed its force: a run without a new set_qfrc is refused
    with pytest.raises(AssertionError, match="set_qfrc"):
        run(*s0, u.numpy())
res["stale_refused"] = not E1.E.qfrc_fresh
print("RESULT " + json.dumps(res))
"""


def test_cpu_engine_applied_force(bodies):
    libs = {}
    for k in ("T0", "T1"):
        hdr = bodies[k]["hdr"]
        libs[k] = cpu_lib.build(hdr["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])
    st = SJ._states(bodies["T1"], 4, 8, low=True)
    r = SJ._run_py(ENGINE.format(q=[x.tolist() for x, _ in st], v=[x.tolist() for _, x in st], nsub=NSUB,
                                 case0=str(bodies["T0"]["c"]["case"]), lib0=str(libs["T0"]),
                                 case1=str(bodies["T1"]["c"]["case"]), lib1=str(libs["T1"])))
    print("CPU engine applied force", json.dumps(r))
    assert r["zero_force_vs_plain"] == 0.0 and r["one_step_vs_substeps"] == 0.0, r
    assert r["force_effect_dv"] > 1e-2 and r["stale_refused"], r
