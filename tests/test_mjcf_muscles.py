"""The MJCF compiler's muscles (diffneusim.model.mjcf, muscle_case, millard), CPU only.

  1. The Millard curve baker (model/millard.py, from OpenSim's curve factories) re-bakes every shipped Millard body's curve sets from
     its .dnmodel to the shipped case's tables, bit for bit.
  2. A synthetic body with muscles (two ball hips with their range springs, a hinge chain, a coupled hinge, a welded body, fixed via
     points and moving sites, one on a hinge, one on a coupled hinge, one on a welded body) compiles to a body directory. Its muscle
     lengths and moment arms, from core/soft/muscle.h's own path and row (tests/data/muscle_path_shim.cpp, host-compiled) on the case's
     tables, against MuJoCo's actuator_length and actuator_moment on the same file for the fixed-site muscles (with the coupling, G'
     times MuJoCo's moments), and against central differences of the engine's own lengths for the muscles with moving sites; at the
     poses where a moving site's driving angle is 0 its muscle's length is MuJoCo's.
  3. The body directory loads through Model.load (the CUDA extension's build stubbed, as tests/test_external_body.py does), its headers
     generated into the build cache, and runs on the CPU engine (the GPU engine's kernels compiled for the host).
  4. Every muscle refusal, triggered.

    python -m pytest tests/test_mjcf_muscles.py -q
"""
import ctypes
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

mujoco = pytest.importorskip("mujoco")
from diffneusim.model import _toml_loads, body_info, millard, mjcf, read_case, read_law, read_model  # noqa: E402
from diffneusim.model.muscle_case import case_arrays, write_case  # noqa: E402

SHIM = ROOT / "tests" / "data" / "muscle_path_shim.cpp"

MILLARD = """[millard.opensim_damped]
maximum_pennation_angle = 1.4706289056333368
knots = 513
[millard.opensim_damped.active_force_length]
min_norm_active_fiber_length = 0.4441
transition_norm_fiber_length = 0.73
plateau_norm_fiber_length = 1.0
max_norm_active_fiber_length = 1.8123
shallow_ascending_slope = 0.8616
minimum_value = 0.0
curviness = 1.0
[millard.opensim_damped.fiber_force_length]
strain_at_zero_force = 0.0
strain_at_one_norm_force = 0.7
stiffness_at_low_force = 0.2
stiffness_at_one_norm_force = 2.857142857142857
curviness = 0.75
[millard.opensim_damped.tendon_force_length]
strain_at_one_norm_force = 0.049
stiffness_at_one_norm_force = 28.06122448979592
norm_force_at_toe_end = 0.6666666666666666
curviness = 0.5
[millard.opensim_damped.force_velocity]
concentric_slope_at_vmax = 0.0
concentric_slope_near_vmax = 0.25
isometric_slope = 5.0
eccentric_slope_at_vmax = 0.0
eccentric_slope_near_vmax = 0.15
max_eccentric_velocity_force_multiplier = 1.4
concentric_curviness = 0.6
eccentric_curviness = 0.9
"""

SPRINGS = "".join(f'[joint.{n}.range_spring]\norder = "zxy"\nrange = [[-0.5, 2.0], [-0.8, 0.5], [-0.7, 0.7]]\nexp_a = 0.5\nexp_w = 0.06\n'
                  f'd_lim = [3.0, 3.0, 0.4]\nbeta = 0.005\n\n' for n in ("hip_r", "hip_l"))

# moving sites: (site, joint, its MJCF pos = coef[0], the higher coefficients)
MOVING = {"sh_r_mov": ("knee_r", [0.04, 0.0, -0.02], [[0.01, 0.0, 0.005], [-0.004, 0.001, 0.002], [0.0008, 0.0, -0.0005], [-0.0001, 0.0, 0.0]]),
          "pat_r": ("knee_rot_r", [0.01, 0.0, 0.0], [[0.02, -0.01, 0.0], [0.003, 0.0, 0.001], [0.0, 0.0, 0.0], [0.0, 0.0002, 0.0]]),
          "sh_l_mov": ("knee_l", [0.04, 0.0, -0.03], [[0.012, 0.0, 0.004], [-0.003, 0.0, 0.001], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])}

MUSCLES = {   # name: (sites, force, optimal fibre length, tendon slack length, pennation, rigid)
    "glut_r": (["pel_a", "th_r_a"], 800.0, 0.12, 0.10, 0.2, False),
    "ham_r": (["pel_b", "th_r_c", "sh_r_a"], 600.0, 0.10, 0.30, 0.15, False),
    "vast_r": (["th_r_b", "pat_r", "sh_r_a2"], 900.0, 0.09, 0.15, 0.25, False),
    "gas_r": (["th_r_d", "sh_r_mov", "heel_r"], 700.0, 0.06, 0.38, 0.3, False),
    "sol_r": (["sh_r_b", "heel_r2"], 1200.0, 0.04, 0.26, 0.4, False),
    "glut_l": (["pel_c", "th_l_a"], 800.0, 0.12, 0.10, 0.2, False),
    "gas_l": (["th_l_b", "sh_l_mov", "heel_l"], 700.0, 0.06, 0.38, 0.3, True),
    "back": (["pel_d", "trunk_a", "trunk_b"], 500.0, 0.15, 0.005, 0.0, False),   # lslack < 0.05 lopt: routed rigid
    "psoas_r": (["trunk_c", "pel_e", "th_r_e"], 400.0, 0.14, 0.12, 0.1, False),
}

BODY = """<mujoco model="muscled">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002"><flag eulerdamp="disable"/></option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1"/>
    <body name="pelvis" pos="0 0 1">
      <freejoint/>
      <inertial pos="0 0 0" mass="8" diaginertia="0.1 0.08 0.09"/>
      <site name="pel_a" pos="-0.06 -0.08 0.04"/><site name="pel_b" pos="-0.05 -0.07 -0.03"/><site name="pel_c" pos="-0.06 0.08 0.04"/>
      <site name="pel_d" pos="-0.08 0 0.06"/><site name="pel_e" pos="0.05 -0.06 -0.02"/>
      <body name="thigh_r" pos="0 -0.1 -0.05" quat="0.98 0.1 0.05 0.1">
        <joint name="hip_r" type="ball" armature="0.01"/>
        <inertial pos="0 0 -0.2" mass="3" diaginertia="0.05 0.05 0.01"/>
        <site name="th_r_a" pos="-0.02 -0.03 -0.12"/><site name="th_r_b" pos="0.03 0.01 -0.25"/><site name="th_r_c" pos="-0.04 0 -0.2"/>
        <site name="th_r_d" pos="-0.02 0.01 -0.38"/><site name="th_r_e" pos="0.01 0.0 -0.08"/>
        <body name="shank_r" pos="0 0 -0.42">
          <joint name="knee_r" axis="0 1 0" range="-2.2 0.05" armature="0.01"/>
          <joint name="knee_rot_r" axis="0 0 1" armature="0.005"/>
          <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.004"/>
          <site name="sh_r_a" pos="-0.03 0 -0.05"/><site name="sh_r_a2" pos="0.03 0.0 -0.07"/><site name="sh_r_b" pos="-0.02 0 -0.15"/>
          <site name="sh_r_mov" pos="0.04 0.0 -0.02"/>
          <body name="patella_r" pos="0.05 0 0.02" quat="0.95 0 0.3 0.1">
            <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
            <site name="pat_r" pos="0.01 0.0 0.0"/>
          </body>
          <body name="foot_r" pos="0 0 -0.4">
            <joint name="ankle_r" axis="0 1 0" range="-0.8 0.6" armature="0.005"/>
            <inertial pos="0.04 0 -0.03" mass="0.8" diaginertia="0.002 0.004 0.004"/>
            <site name="heel_r" pos="-0.05 0 -0.02"/><site name="heel_r2" pos="-0.06 0.01 -0.01"/>
            <geom name="sole_r" type="sphere" pos="0.03 0 -0.05" size="0.03"/>
          </body>
        </body>
      </body>
      <body name="thigh_l" pos="0 0.1 -0.05">
        <joint name="hip_l" type="ball" armature="0.01"/>
        <inertial pos="0 0 -0.2" mass="3" diaginertia="0.05 0.05 0.01"/>
        <site name="th_l_a" pos="-0.02 0.03 -0.12"/><site name="th_l_b" pos="-0.02 -0.01 -0.38"/>
        <body name="shank_l" pos="0 0 -0.42">
          <joint name="knee_l" axis="0 1 0" range="-2.2 0.05" armature="0.01"/>
          <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.004"/>
          <site name="sh_l_mov" pos="0.04 0.0 -0.03"/>
          <body name="foot_l" pos="0 0 -0.4">
            <joint name="ankle_l" axis="0 1 0" range="-0.8 0.6" armature="0.005"/>
            <inertial pos="0.04 0 -0.03" mass="0.8" diaginertia="0.002 0.004 0.004"/>
            <site name="heel_l" pos="-0.05 0 -0.02"/>
            <geom name="sole_l" type="sphere" pos="0.03 0 -0.05" size="0.03"/>
          </body>
        </body>
      </body>
      <body name="trunk" pos="0 0 0.1">
        <joint name="lumbar_x" axis="1 0 0" range="-0.4 0.4" armature="0.02"/>
        <joint name="lumbar_y" axis="0 1 0" range="-0.5 0.5" armature="0.02"/>
        <inertial pos="0 0 0.2" mass="10" diaginertia="0.2 0.2 0.08"/>
        <site name="trunk_a" pos="-0.07 0 0.1"/><site name="trunk_b" pos="-0.06 0 0.25"/><site name="trunk_c" pos="0.03 -0.04 0.05"/>
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="knee_rot_r" joint2="knee_r" polycoef="0 0.15 0 0 0"/></equality>
  <tendon>
{tendons}
  </tendon>
  <actuator>
{muscles}
  </actuator>
</mujoco>
"""


def body_xml(muscles=MUSCLES, extra_actuator="", sub=None, late=()):
    """the body's MJCF: each muscle MuJoCo's muscle actuator, written as <general> to state actearly (the muscles in late without it)"""
    t = "\n".join(f'    <spatial name="t_{n}">' + "".join(f'<site site="{s}"/>' for s in sites) + "</spatial>" for n, (sites, *_) in muscles.items())
    a = "\n".join(f'    <general name="{n}" tendon="t_{n}" dyntype="muscle" gaintype="muscle" biastype="muscle" dynprm="0.01 0.04 0.1" '
                  f'gainprm="0.75 1.05 {f!r} 200 0.5 1.6 1.5 1.3 1.2" biasprm="0.75 1.05 {f!r} 200 0.5 1.6 1.5 1.3 1.2"'
                  f'{"" if n in late else " actearly=" + chr(34) + "true" + chr(34)} lengthrange="0.01 2"/>'
                  for n, (_, f, *_) in muscles.items()) + extra_actuator
    x = BODY.replace("{tendons}", t).replace("{muscles}", a)
    for old, new in (sub or {}).items():
        assert x.count(old) >= 1, old
        x = x.replace(old, new)
    return x


def extension(muscles=MUSCLES, moving=MOVING, springs=SPRINGS, extra=""):
    out = springs
    for s, (j, c0, ck) in moving.items():
        out += f'[site.{s}]\njoint = "{j}"\ncoef = {json.dumps([c0] + ck)}\n\n'
    for n, (_, _, lopt, lslack, pen, rigid) in muscles.items():
        out += (f"[actuator.{n}]\noptimal_fiber_length = {lopt!r}\ntendon_slack_length = {lslack!r}\npennation_angle_at_optimal = {pen!r}\n"
                f'max_contraction_velocity = 10.0\nfiber_damping = 0.1\nignore_tendon_compliance = {str(rigid).lower()}\ncurves = "opensim_damped"\n\n')
    return out + MILLARD + extra


def compile_body(tmp_path, xml=None, ext=None, name="muscled"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    x, e = tmp_path / f"{name}.xml", tmp_path / f"{name}.ext.toml"
    x.write_text(body_xml() if xml is None else xml)
    e.write_text(extension() if ext is None else ext)
    return mjcf.compile(x, tmp_path / "out", nsub=5, name=name, extension=e), x


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the curve baker against the shipped cases

@pytest.mark.parametrize("body", ["M290C-SRC", "M356C-SRC", "M416C-SRC"])
def test_millard_rebake_shipped(body):
    """the shipped case's curve tables are its .dnmodel's curve sets (the "millard" block, then "millard_sets" by name), re-baked bit
    for bit"""
    b = body_info(body)
    jm, C = read_model(b["model"]), read_case(b["case"])
    blocks = [("millard", jm["millard"])] + sorted(jm.get("millard_sets", {}).items())
    mi, mf, mk, sm = millard.bake_sets(blocks)
    K = int(C["law"][1])
    assert K == len(blocks)
    assert np.array_equal(C["mc_i"][:4 * K], mi) and np.array_equal(C["mc_f"][:4 * K], mf) and np.array_equal(C["mc_sinmax"], sm)
    nk = int(mi[-1].sum())
    assert np.array_equal(C["mc_knot"][:nk], mk)


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. a compiled body's muscles

@pytest.fixture(scope="module")
def body(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("muscled")
    out, xml = compile_body(tmp)
    raw, m = mjcf.compiled(xml, False), mjcf.compiled(xml, True)
    cpl = mjcf.couplings(m, "muscled")
    _, _, jq, jd, _, _ = mjcf.tree(m, cpl)
    L = out["law_dict"]
    return dict(out=out, raw=raw, m=m, cpl=cpl, jq=jq, jd=jd, law=L, case=read_case(out["case"]),
                G=mjcf.coupling_matrix(m, cpl, jd, L["nv"]))


def test_body_directory(body):
    from diffneusim.model import read_body_dir
    spec = read_body_dir(body["out"]["body_dir"])
    C, L = body["case"], body["law"]
    d = [int(x) for x in C["dims"]]
    assert (d[0], d[1], d[2]) == (L["nq"], L["nv"], len(MUSCLES))
    assert d[4] == L["nb"] - 1, "a slot per law body below the world"
    assert spec["tag"] == L["source"]["fused_tag"][:12]
    assert C["rigid"].tolist() == [int(r or ls < 0.05 * lo) for _, _, lo, ls, _, r in MUSCLES.values()]
    assert C["perm"].tolist() == list(range(len(MUSCLES)))
    jm = read_model(spec["model"])
    assert [mu["name"] for mu in jm["muscles"]] == list(MUSCLES)


def _shim():
    from diffneusim import _cache
    core = ROOT / "diffneusim" / "core"
    path = _cache.build_lib("test-muscle-path", "libmusclepath.so", [SHIM],
                            ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(core), "-I", str(core / "include"), str(SHIM)])
    lib = ctypes.CDLL(str(path))
    lib.mus_eval.restype = ctypes.c_int
    return lib


INTS = ("site_off", "row_off", "row_dof", "jent_off", "jent_body", "jent_mask", "jent_slot", "site_body", "site_moving", "site_cdof_q",
        "site_slot", "body_jtype", "body_cpl_qadr", "lev_off", "slot_parent", "slot_kjt", "slot_qadr")
DBLS = ("site_off3", "site_coef", "body_jaxis", "body_cpl_coef", "slot_pos", "slot_quat")


def engine_paths(lib, C, qs):
    """muscle lengths [n, nm] and dense moment arms [n, nm, nv] from muscle.h's path and row on the case's tables"""
    keep = [np.ascontiguousarray(C[k], np.int32) for k in INTS] + [np.ascontiguousarray(C[k], np.float64) for k in DBLS]
    iv = (ctypes.POINTER(ctypes.c_int) * len(INTS))(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) for a in keep[:len(INTS)]])
    dv = (ctypes.POINTER(ctypes.c_double) * len(DBLS))(*[a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for a in keep[len(INTS):]])
    d = [int(x) for x in C["dims"]]
    nq, nv, nm = d[0], d[1], d[2]
    sz = np.array([nm, d[4], d[5]], np.int32)
    qs = np.ascontiguousarray(qs, np.float64)
    n = len(qs)
    L, r, nd = np.zeros((n, nm)), np.zeros((n, nm, 32)), np.zeros(nm, np.int32)
    rc = lib.mus_eval(iv, dv, sz.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), n, nq, qs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                      L.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                      nd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    assert rc == 0
    R = np.zeros((n, nm, nv))
    for m in range(nm):
        dofs = C["row_dof"][C["row_off"][m]:C["row_off"][m + 1]]
        assert nd[m] == len(dofs)
        R[:, m, dofs] = r[:, m, :len(dofs)]
    return L, R


def _states(B, n, seed, zero=()):
    """random states: MuJoCo's qpos (the coupled joint at c q_master) and the engine's q; the joints named in zero at angle 0"""
    rng = np.random.default_rng(seed)
    m, cpl = B["m"], B["cpl"]
    out = []
    for _ in range(n):
        q = np.zeros(m.nq)
        for j in range(m.njnt):
            a, jt = m.jnt_qposadr[j], mjcf.JNT[int(m.jnt_type[j])]
            if jt == "free":
                u = rng.normal(size=4)
                q[a:a + 7] = [*rng.normal(size=3), *(u / np.linalg.norm(u))]
            elif jt == "ball":
                u = rng.normal(size=4) * [1, 0.4, 0.4, 0.4]
                q[a:a + 4] = u / np.linalg.norm(u)
            elif j not in cpl:
                lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-0.6, 0.6)
                q[a] = 0.0 if m.joint(j).name in zero else rng.uniform(lo, hi)
        for j, (mst, c) in cpl.items():
            q[m.jnt_qposadr[j]] = c * q[m.jnt_qposadr[mst]]
        qr = np.concatenate([q[m.jnt_qposadr[j]:m.jnt_qposadr[j] + {"free": 7, "ball": 4, "hinge": 1}[mjcf.JNT[int(m.jnt_type[j])]]]
                             for j in range(m.njnt) if j not in cpl])
        out.append((q, qr))
    return out


def _mujoco_paths(raw, q):
    d = mujoco.MjData(raw)
    d.qpos[:] = q
    mujoco.mj_forward(raw, d)
    R = np.zeros((raw.nu, raw.nv))
    mujoco.mju_sparse2dense(R, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    return d.actuator_length.copy(), R


FIXED = [i for i, (sites, *_) in enumerate(MUSCLES.values()) if not set(sites) & set(MOVING)]
WITH_MOVING = [i for i in range(len(MUSCLES)) if i not in FIXED]


def test_fixed_paths_against_mujoco(body):
    """the fixed-site muscles' lengths and moment arms (dl/dv in MuJoCo's dof convention: a ball's columns its body frame's) equal
    MuJoCo's actuator_length and actuator_moment, with the coupling G' times MuJoCo's moments (measured on Linux: lengths <= 1.8e-15
    relative, moment arms <= 5.6e-15 relative to the largest moment arm)"""
    lib = _shim()
    st = _states(body, 40, 1)
    L, R = engine_paths(lib, body["case"], np.array([qr for _, qr in st]))
    wl = wr = 0.0
    for i, (q, _) in enumerate(st):
        Lm, Rm = _mujoco_paths(body["raw"], q)
        wl = max(wl, float(np.max(np.abs(L[i, FIXED] - Lm[FIXED]) / Lm[FIXED])))
        wr = max(wr, float(np.max(np.abs(R[i, FIXED] - (Rm @ body["G"])[FIXED])) / np.max(np.abs(Rm[FIXED]))))
    print(f"lengths {wl:.1e} moment arms {wr:.1e}")
    assert wl < 1e-14 and wr < 1e-14, (wl, wr)


def test_moving_sites_at_angle_zero(body):
    """at poses with the moving sites' driving angles 0 (the coupled one's master too), every muscle's length is MuJoCo's (measured on
    Linux: <= 2.1e-15 relative)"""
    lib = _shim()
    st = _states(body, 20, 2, zero=("knee_r", "knee_l"))
    L, _ = engine_paths(lib, body["case"], np.array([qr for _, qr in st]))
    w = max(float(np.max(np.abs(L[i] - _mujoco_paths(body["raw"], q)[0]) / L[i])) for i, (q, _) in enumerate(st))
    print(f"lengths at angle 0: {w:.1e}")
    assert w < 1e-14, w


def _perturb(qr, law, d, h):
    """qr moved by h along engine dof d (a hinge's coordinate; a ball's or the root's rotation about its own k-th axis, as MuJoCo
    integrates a ball's velocity; the root's translation in the world)"""
    q = qr.copy()
    for b in law["bodies"][1:]:
        if b.get("dadr", -1) < 0:
            continue
        k = d - b["dadr"]
        if b["jtype"] == "hinge" and k == 0:
            q[b["qadr"]] += h
        elif b["jtype"] == "free" and 0 <= k < 3:
            q[b["qadr"] + k] += h
        elif (b["jtype"] == "ball" and 0 <= k < 3) or (b["jtype"] == "free" and 3 <= k < 6):
            a = b["qadr"] + (3 if b["jtype"] == "free" else 0)
            w = np.zeros(3)
            w[k % 3] = h
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, w / h, h)
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, q[a:a + 4], dq)
            q[a:a + 4] = out
    return q


def test_moment_arms_against_central_differences(body):
    """every muscle's moment arms (the ones with moving sites, which MuJoCo cannot evaluate, included) equal central differences of
    its length, each muscle relative to its own largest moment arm (the fourth-order stencil, h 1e-3: truncation and round-off both
    near 1e-11; measured on Linux: <= 2.1e-11 per muscle, where the second-order stencil at h 1e-6 gave 2.8e-8 for vast_r, round-off)"""
    lib = _shim()
    L, nv = body["law"], body["law"]["nv"]
    st = _states(body, 8, 3)
    worst = np.zeros(len(MUSCLES))
    h, stencil = 1e-3, ((-1 / 12, 2), (8 / 12, 1), (-8 / 12, -1), (1 / 12, -2))
    for _, qr in st:
        _, R = engine_paths(lib, body["case"], qr[None])
        qs = [_perturb(qr, L, d, s * h) for d in range(nv) for _, s in stencil]
        Ls, _ = engine_paths(lib, body["case"], np.array(qs))
        Ls = Ls.reshape(nv, len(stencil), -1)
        fd = (sum(w * Ls[:, k, :] for k, (w, _) in enumerate(stencil)) / h).T
        worst = np.maximum(worst, np.max(np.abs(R[0] - fd), axis=1) / np.max(np.abs(R[0]), axis=1))
    print("moment arms against central differences, per muscle", {n: f"{x:.1e}" for n, x in zip(MUSCLES, worst)})
    assert np.all(worst < 1e-9), worst
    assert set(WITH_MOVING) == {2, 3, 6}


def test_model_load(body, tmp_path):
    """the body directory loads through Model.load (the extension's build stubbed: no GPU), its headers generated in the build cache
    only"""
    import test_external_body as T
    code = T.EXT_STUB + f"""
import diffneusim as dn
m = dn.Model.load({str(body['out']['body_dir'])!r})
from diffneusim.engine import d16_body as B
print("RESULT " + json.dumps(dict(dims=[m.nq, m.nv, m.nmus], law=m.law, external=B.EXTERNAL, nslot=B.V["NSLOT"], ns=B.V["NS"],
                                  mkd=B.V["MKD"], headers=[str(p) for p in B.HEADERS])))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    L, C = body["law"], body["case"]
    assert r["dims"] == [L["nq"], L["nv"], len(MUSCLES)] and r["law"] == "millard" and r["external"]
    d = [int(x) for x in C["dims"]]
    assert (r["nslot"], r["ns"], r["mkd"]) == (d[4], d[8], d[7])
    assert all(pathlib.Path(p).is_relative_to((tmp_path / "cache").resolve()) for p in r["headers"])


def test_cpu_engine_steps(body, tmp_path):
    """the body directory runs on the CPU engine (core/cpu_engine: the GPU engine's own kernels compiled for the host, LiveSim14): built
    from the body's generated headers and case, its fibres equilibrated, then 100 substeps of 2 ms at excitation 0.3, every state
    finite and the activations at the excitation (built without -ftrivial-auto-var-init, which GCC 11 lacks: DN_CPU_NO_VARINIT)"""
    cpu_engine_steps(body["out"]["body_dir"], tmp_path)


def cpu_engine_steps(body_dir, tmp_path):
    import test_external_body as T
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(body_dir)!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
sim.excitation = 0.3
fin = True
for _ in range(100):
    sim.step(0.002)
    fin = fin and sim.finite()
print("RESULT " + json.dumps(dict(finite=fin, z=float(sim.q_np()[2]), a=[float(sim.act_np().min()), float(sim.act_np().max())],
                                  steps=sim.n_steps)))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(r)
    assert r["finite"] and r["steps"] == 100 and r["z"] < 0.93, r
    assert abs(r["a"][0] - 0.3) < 1e-3 and abs(r["a"][1] - 0.3) < 1e-3, r


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. refusals

def _refused(tmp_path, pattern, xml=None, ext=None):
    with pytest.raises(AssertionError, match=pattern):
        compile_body(tmp_path, xml, ext)


GEN = '<general name="motor" joint="ankle_l" gear="1"/>'

REFUSALS = {
    "motor without a control range": (dict(extra_actuator="\n    " + GEN), None, r"control is limited to \[-1, 1\]"),
    "gear": (dict(sub={'<general name="glut_r" tendon="t_glut_r"': '<general name="glut_r" tendon="t_glut_r" gear="2"'}), None, r"gear \[2.0"),
    "actearly": (dict(late=("sol_r",)), None, r"actearly"),
    "ctrlrange": (dict(sub={'<general name="glut_r" tendon="t_glut_r"': '<general name="glut_r" tendon="t_glut_r" ctrllimited="true" ctrlrange="0 0.5"'}), None, r"ctrlrange"),
    "actrange": (dict(sub={'<general name="glut_r" tendon="t_glut_r"': '<general name="glut_r" tendon="t_glut_r" actlimited="true" actrange="0.01 1"'}), None, r"minimum_activation in the extension table's \[actuator\.glut_r\]"),
    "no force": (dict(sub={'gainprm="0.75 1.05 800.0 ': 'gainprm="0.75 1.05 -1 '}), None, r"maximum isometric force"),
    "force limit": (dict(sub={'<general name="glut_r" tendon="t_glut_r"': '<general name="glut_r" tendon="t_glut_r" forcelimited="true" forcerange="-100 0"'}), None, r"force limit"),
    "wrap geom": (dict(sub={'<spatial name="t_glut_r"><site site="pel_a"/>': '<spatial name="t_glut_r"><site site="pel_a"/><geom geom="sole_r"/>'}), None, r"wrapping geometry"),
    "tendon limit": (dict(sub={'<spatial name="t_glut_r">': '<spatial name="t_glut_r" range="0 1">'}), None, r"tendon limits"),
    "tendon spring": (dict(sub={'<spatial name="t_glut_r">': '<spatial name="t_glut_r" stiffness="10">'}), None, r"tendon springs"),
    "lone tendon": (dict(sub={"  </tendon>": '    <spatial name="lone"><site site="pel_a"/><site site="th_l_a"/></spatial>\n  </tendon>'}), None, r"'lone' is not a muscle's path"),
    "world site": (dict(sub={'<geom name="floor" type="plane" size="0 0 0.1"/>': '<geom name="floor" type="plane" size="0 0 0.1"/><site name="w" pos="0 0 0"/>',
                             '<spatial name="t_glut_r"><site site="pel_a"/>': '<spatial name="t_glut_r"><site site="w"/>'}), None, r"world body"),
    "actuator group disabled": (dict(sub={'<option timestep="0.002">': '<option timestep="0.002" actuatorgroupdisable="0">'}), None,
                                r"'glut_r' is in actuator group 0, which <option actuatorgroupdisable> disables"),
    "joint actuator force limit": (dict(sub={'<joint name="knee_r" axis="0 1 0" range="-2.2 0.05" armature="0.01"/>':
                                             '<joint name="knee_r" axis="0 1 0" range="-2.2 0.05" armature="0.01" actuatorfrclimited="true" actuatorfrcrange="-0.5 0.5"/>'}),
                                   None, r"joint 'knee_r': actuatorfrcrange"),
    "tendon actuator force limit": (dict(sub={'<spatial name="t_glut_r">': '<spatial name="t_glut_r" actuatorfrclimited="true" actuatorfrcrange="-1 1">'}),
                                    None, r"tendon 't_glut_r': actuatorfrcrange"),
    "input-free actuator": (dict(extra_actuator='\n    <dcmotor name="dc0" joint="ankle_l" motorconst="0.5" resistance="1" input="none"/>'), None,
                            r"nactuator 10, nu 9: an actuator without a control input"),
    "coincident": (dict(sub={'<site name="th_r_a" pos="-0.02 -0.03 -0.12"/>': '<site name="th_r_a" pos="-0.02 -0.03 -0.12"/><site name="th_r_a_twin" pos="-0.02 -0.03 -0.12"/>',
                             '<site site="pel_a"/><site site="th_r_a"/>': '<site site="pel_a"/><site site="th_r_a"/><site site="th_r_a_twin"/>'}), None, r"coincide"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_muscle_refusals(case, tmp_path):
    kw, ext, pattern = REFUSALS[case]
    _refused(tmp_path, pattern, body_xml(**kw), ext)


def test_extension_refusals(tmp_path):
    base = extension()
    _refused(tmp_path / "a", r"\[actuator\] entries \['nothere'\]: no such muscle", ext=base.replace("[actuator.glut_r]", "[actuator.nothere]"))
    _refused(tmp_path / "a2", r"no \[actuator.glut_r\] entry", ext=extension(muscles={k: v for k, v in MUSCLES.items() if k != "glut_r"}))
    _refused(tmp_path / "b", r"needs exactly", ext=base.replace("fiber_damping = 0.1\nignore_tendon_compliance = false\ncurves", "curves", 1))
    _refused(tmp_path / "c", r"no \[millard.other\] set", ext=base.replace('curves = "opensim_damped"', 'curves = "other"', 1))
    _refused(tmp_path / "d", r"\[millard\] sets \['unused'\]", ext=base + MILLARD.replace("opensim_damped", "unused"))
    _refused(tmp_path / "e", r"\[site\] entries \['nothere'\]", ext=base + '[site.nothere]\njoint = "knee_l"\ncoef = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]\n')
    _refused(tmp_path / "f", r"its place at angle 0", ext=base.replace("[0.04, 0.0, -0.02]", "[0.041, 0.0, -0.02]"))
    _refused(tmp_path / "g", r"follows a hinge", ext=base.replace('joint = "knee_r"', 'joint = "hip_r"'))
    out_h, _ = compile_body(tmp_path / "h", ext=extension(springs=SPRINGS.split("\n\n")[0] + "\n\n"))
    assert len(out_h["law_dict"]["passive"]["ball_rom"]) == 1
    damped = MILLARD.replace("minimum_value = 0.0", "minimum_value = 0.1")
    _refused(tmp_path / "i", r"damped or rigid-tendon", ext=extension().replace(MILLARD, damped))
    # a body without muscles still reads its extension table: an entry nothing uses is refused
    _refused(tmp_path / "j", r"\[actuator\] entries \['back', .*no such muscle", xml=body_xml(muscles={}), ext=extension())
    _refused(tmp_path / "k", r"\[millard\] sets \['opensim_damped'\]: no muscle reads them", xml=body_xml(muscles={}), ext=SPRINGS + MILLARD)
    # fiber damping as OpenSim's Millard2012EquilibriumMuscle reads it: under 0.001 is 0, and 0 with a compliant tendon is its classic
    # Hill model, which the engine does not have
    _refused(tmp_path / "l", r"glut_r.*fiber_damping 0.0005.*under 0.001", ext=base.replace("fiber_damping = 0.1", "fiber_damping = 0.0005", 1))
    _refused(tmp_path / "m", r"glut_r.*fiber_damping 0.0 with a compliant tendon.*classic Hill model",
             ext=base.replace("fiber_damping = 0.1", "fiber_damping = 0.0", 1))
    i = base.index("[actuator.gas_l]")   # gas_l's tendon is rigid (ignore_tendon_compliance): OpenSim's rigid model, undamped, is admitted
    out, _ = compile_body(tmp_path / "n", ext=base[:i] + base[i:].replace("fiber_damping = 0.1", "fiber_damping = 0.0", 1))
    assert read_case(out["case"])["beta"].tolist()[list(MUSCLES).index("gas_l")] == 0.0


def _table_ext(floor=0.0, lift_tendon=False):
    """the test body's extension with its curve set given as tables: the Millard set baked and written back (test_curve_tables)"""
    import test_curve_tables as TC
    blk = _toml_loads(MILLARD)["millard"]["opensim_damped"]
    t = TC.as_tables(blk, floor=floor)
    if lift_tendon:   # the baked tendon slope is 0 at slack: lift that one slope so the tendon curve is strictly increasing
        T = t["tables"]["tendon_force_length"]
        T["knots"][0][1] = T["anchors"][1] = 1e-3
    return extension().replace(MILLARD, TC.to_toml("opensim_damped", t)), t


def test_table_set_compiles_as_its_millard_set(body, tmp_path):
    """the body with its curve set given as tables compiles to the Millard body's case, every array bit for bit, and its .dnmodel
    holds the table set, which re-bakes to the case's curve tables"""
    ext, t = _table_ext(floor=0.1)
    out, _ = compile_body(tmp_path, ext=ext)
    C, C0 = read_case(out["case"]), body["case"]
    assert sorted(C) == sorted(C0)
    for k in C0:
        assert C[k].dtype == C0[k].dtype and np.array_equal(C[k], C0[k], equal_nan=C0[k].dtype.kind == "f"), k
    jm = read_model(out["model"])
    assert jm["millard_sets"] == {"opensim_damped": t} and "millard" not in jm   # a compiled body has its named sets only
    mi, mf, mk, sm = millard.bake_sets(sorted(jm["millard_sets"].items()))
    K = int(C["law"][1])
    assert np.array_equal(C["mc_i"][:4 * K], mi) and np.array_equal(C["mc_f"][:4 * K], mf) and np.array_equal(C["mc_sinmax"], sm)
    assert np.array_equal(C["mc_knot"][:int(mi[-1].sum())], mk)


def test_table_set_damping_rule(tmp_path):
    """a table set's muscles follow its damping floor, not the Millard family's: under the floor refused; 0 refused on a compliant
    tendon whose curve is not strictly increasing; 0 and 0.0005 (which the Millard family refuses) admitted at floor 0 on a strictly
    increasing tendon curve"""
    ext, _ = _table_ext(floor=0.05)
    _refused(tmp_path / "a", r"glut_r.*fiber_damping 0.01 under its curve set's damping_floor 0.05",
             ext=ext.replace("fiber_damping = 0.1", "fiber_damping = 0.01", 1))
    ext, _ = _table_ext(floor=0.0)
    _refused(tmp_path / "b", r"glut_r.*undamped compliant fibre.*not strictly increasing",
             ext=ext.replace("fiber_damping = 0.1", "fiber_damping = 0.0", 1))
    ext, _ = _table_ext(floor=0.0, lift_tendon=True)
    ext = ext.replace("fiber_damping = 0.1", "fiber_damping = 0.0", 1).replace("fiber_damping = 0.1", "fiber_damping = 0.0005", 1)
    out, _ = compile_body(tmp_path / "c", ext=ext)
    assert read_case(out["case"])["beta"].tolist()[:2] == [0.0, 0.0005]
    # the floor binds every muscle on the set: gas_l (a rigid tendon by its flag) and back (routed rigid by lslack < 0.05 lopt)
    ext, _ = _table_ext(floor=0.05)
    _refused(tmp_path / "d", r"gas_l.*fiber_damping 0.0 under its curve set's damping_floor 0.05", ext=_beta(ext, "gas_l", 0.0))
    _refused(tmp_path / "e", r"back.*fiber_damping 0.0 under its curve set's damping_floor 0.05", ext=_beta(ext, "back", 0.0))
    out, _ = compile_body(tmp_path / "f", ext=ext.replace("fiber_damping = 0.1", "fiber_damping = 0.05"))   # at the floor itself
    assert set(read_case(out["case"])["beta"].tolist()) == {0.05}
    # at floor 0 a rigid muscle (by flag or by lslack) is undamped on a tendon table flat at slack: no fibre solve to keep well posed
    ext, _ = _table_ext(floor=0.0)
    out, _ = compile_body(tmp_path / "g", ext=_beta(_beta(ext, "gas_l", 0.0), "back", 0.0))
    beta = read_case(out["case"])["beta"].tolist()
    assert beta[list(MUSCLES).index("gas_l")] == 0.0 and beta[list(MUSCLES).index("back")] == 0.0


def _beta(ext, name, beta):
    """the extension with muscle name's fiber_damping set to beta"""
    i = ext.index(f"[actuator.{name}]")
    return ext[:i] + ext[i:].replace("fiber_damping = 0.1", f"fiber_damping = {beta!r}", 1)


def test_mixed_curve_sets(tmp_path):
    """a body whose muscles read a table set (a_tables, which sorts first) and the Millard set: the sets in name order, each muscle's set
    index and lce_min from its own set (the table set's lower bound 0.6 l_opt against the Millard set's 0.4441, or the pennation bound),
    and the curve tables those of both sets baked in that order"""
    import test_curve_tables as TC
    blk = _toml_loads(MILLARD)["millard"]["opensim_damped"]
    t = TC.as_tables(blk, floor=0.0)
    t["min_norm_fiber_length"] = 0.6
    ext, on_table = extension(), ("glut_r", "ham_r", "back")
    for n in on_table:
        i = ext.index(f"[actuator.{n}]")
        ext = ext[:i] + ext[i:].replace('curves = "opensim_damped"', 'curves = "a_tables"', 1)
    out, _ = compile_body(tmp_path, ext=ext + TC.to_toml("a_tables", t))
    C = read_case(out["case"])
    names = ["a_tables", "opensim_damped"]
    sinmax = math.sin(blk["maximum_pennation_angle"])
    want_set, want_lmin = [], []
    for n, (_, _, lo, _, pen, _) in MUSCLES.items():
        s = "a_tables" if n in on_table else "opensim_damped"
        pen_h = lo * math.sin(pen)
        from_pen = pen_h / sinmax if pen_h > 0 else 0.0
        want_set.append(names.index(s))
        want_lmin.append(max(from_pen, (0.6 if s == "a_tables" else 0.4441) * lo))
    assert C["mset"].tolist() == want_set and C["lce_min"].tolist() == want_lmin
    assert any(0.6 * lo > lo * math.sin(pen) / sinmax for n, (_, _, lo, _, pen, _) in MUSCLES.items() if n in on_table)   # 0.6 binds
    mi, mf, mk, sm = millard.bake_sets([("a_tables", t), ("opensim_damped", blk)])
    assert np.array_equal(C["mc_i"][:8], mi) and np.array_equal(C["mc_f"][:8], mf) and np.array_equal(C["mc_sinmax"], sm)
    assert np.array_equal(C["mc_knot"][:int(mi[-1].sum())], mk)
    jm = read_model(out["model"])
    assert jm["millard_sets"] == {"a_tables": t, "opensim_damped": blk}


def test_table_set_undamped_cpu_engine_steps(tmp_path):
    """the body on a table set whose tendon is strictly increasing, every compliant muscle undamped (fiber_damping 0) and the rigid ones
    too, runs on the CPU engine as the Millard body does (test_cpu_engine_steps: 100 substeps, every state finite)"""
    ext, _ = _table_ext(floor=0.0, lift_tendon=True)
    out, _ = compile_body(tmp_path / "body", ext=ext.replace("fiber_damping = 0.1", "fiber_damping = 0.0"))
    assert set(read_case(out["case"])["beta"].tolist()) == {0.0}
    cpu_engine_steps(out["body_dir"], tmp_path)


def _sites_xml(n, last_on_pelvis):
    """glut_r with a path of n sites: pel_a, via sites on the thigh, and (last_on_pelvis) a last site back on the pelvis, so that no
    joint moves site 31"""
    k = n - 2 if last_on_pelvis else n - 1
    sites = "".join(f'<site name="v{j}" pos="0.01 {0.001 * j} -{0.01 * j + 0.01}"/>' for j in range(k))
    return body_xml(sub={'<site name="th_r_e" pos="0.01 0.0 -0.08"/>': '<site name="th_r_e" pos="0.01 0.0 -0.08"/>' + sites,
                         '<spatial name="t_glut_r"><site site="pel_a"/><site site="th_r_a"/>':
                         '<spatial name="t_glut_r"><site site="pel_a"/>' + "".join(f'<site site="v{j}"/>' for j in range(k))
                         + ('<site site="pel_d"/>' if last_on_pelvis else "")})


@pytest.mark.parametrize("last_on_pelvis", [False, True])
def test_32_sites_refused(tmp_path, last_on_pelvis):
    """a path of 32 sites is refused: the engine's site masks are signed 32-bit, and its muscle tables take at most 31 sites
    (core/soft/gpu/k_mus_host.cuh mus_site_mmask aborts past 31). Site 31 moved by a joint overflowed the case's int32 joint mask; on the
    pelvis it compiled and the engine aborted"""
    _refused(tmp_path, r"glut_r.*32 sites \(at most 31", xml=_sites_xml(32, last_on_pelvis))


def test_31_sites_run(tmp_path):
    """a path of 31 sites compiles and runs on the CPU engine (LiveSim14: its muscle tables built, 5 substeps, every state finite)"""
    import test_external_body as T
    out, _ = compile_body(tmp_path, xml=_sites_xml(31, False), name="sites31")
    C = read_case(out["case"])
    assert int(C["site_off"][1] - C["site_off"][0]) == 31 and int(C["dims"][8]) == 31
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(out['body_dir'])!r})
L = json.loads(open(spec["law"]).read())
q0 = np.zeros(L["nq"])
q0[2] = 0.93
for b in L["bodies"][1:]:
    if b["jtype"] in ("free", "ball"):
        q0[b["qadr"] + (3 if b["jtype"] == "free" else 0)] = 1.0
sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
fin = True
for _ in range(5):
    sim.step(0.002)
    fin = fin and sim.finite()
print("RESULT " + json.dumps(dict(finite=fin, steps=sim.n_steps)))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    assert r == dict(finite=True, steps=5), r
