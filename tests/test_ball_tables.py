"""CPU tests for arbitrary ball-joint counts (0..31), decoupled ball_rom (0..31, partial or zero),
and per-ROM refsafe knees (D16_BODY_BALLS + D16_ROM_KNEE_REFSAFE).

Covers:
  1. Header generation (gen14.py, gen_body.py): D16_BODY_BALLS trigger, ball_tables=True bit-for-bit
     parity on a 2-ball 2-ROM body, mjcf.check_kernels, and host/CUDA compile checks (0, 1, 2, 3, 8 balls).
  2. Forward physics (CpuEngine14 in f32/f64 and taped rigid substep in f64) vs Soft14 (law14.h) and
     MuJoCo 3.16.0 across 0, 1, 2 (0/1/2 ROM), and 3 (0/2/3 ROM) ball bodies, with strongly unequal
     ball inertias verifying per-ROM refsafe knees.
  3. Host adjoint (shell14_adj.h + passive14_adj.h via tests/data/shell14_adj_shim.cpp) vs Soft14
     s14_substep_vjp and central finite differences in tangent coordinates, under both legacy and refsafe.
  4. diffneusim.rom (empty, partial, multi-ball), api.reset, d16_body.QUATS, LiveSim14, and
     dn.transmission (actuator_length, actuator_moment dense + sparse) on 0-ball and 3-ball bodies.

    python -m pytest tests/test_ball_tables.py -s
"""
import ctypes
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "diffneusim"
sys.path.insert(0, str(ROOT))

mujoco = pytest.importorskip("mujoco")
from diffneusim import _cache, api, rom  # noqa: E402
from diffneusim.engine import build_tag as BT  # noqa: E402
from diffneusim.engine import cpu14, cpu_lib, divergence, gen14, gen_body  # noqa: E402
from diffneusim.engine.live14 import LiveSim14  # noqa: E402
from diffneusim.model import mjcf, read_model  # noqa: E402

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

# Strongly unequal ball inertias (with matching distal segments) so each ball's body_invweight0[b][1]
# and refsafe knee differ markedly (> 0.10 rad apart across the three balls).
UNEQUAL_BALLS = [
    (12.0, (0.30, 0.30, 0.25), 2.5, (0.04, 0.04, 0.01)),
    (1.8, (0.02, 0.02, 0.015), 0.4, (0.005, 0.005, 0.0015)),
    (0.20, (0.0012, 0.0012, 0.0008), 0.05, (0.0004, 0.0004, 0.0001)),
]
ROM_EXP_A = 6.0
ROM_EXP_W = 0.06
ROM_RANGE = [[-0.5, 0.6], [-0.4, 0.4], [-0.35, 0.35]]
ROM_DLIM = [2.0, 2.0, 0.4]
ROM_BETA = 0.005
KFLAG_ERR = 1 | 4 | 32 | 64   # l3.cuh: overflow, cap, rank loss, hand order (bit 2 = kFlagWarm is normal)


def _no_varinit():
    cxx = os.environ.get("CXX", "c++")
    r = subprocess.run([cxx, "-x", "c++", "-ftrivial-auto-var-init=pattern", "-fsyntax-only", "-"],
                       input="int main() { return 0; }\n", text=True, capture_output=True)
    return r.returncode != 0


NO_VARINIT = _no_varinit()


def _build_body(dst, name, nball, rom_indices=(), *, unequal=False, root_z=1.1):
    """Compile a synthetic muscled body with nball in {0, 1, 2, 3, 8} and ball_rom on rom_indices."""
    assert nball in (0, 1, 2, 3, 8), nball
    assert all(0 <= i < nball for i in rom_indices), (nball, rom_indices)
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    limbs_xml = []
    sites_root = []
    tendons = []
    actuators = []
    act_ext = []

    def add_muscle(mname, site_list, fmax=400.0, lopt=0.14, lslack=0.12):
        tendons.append(f'    <spatial name="t_{mname}">' + "".join(f'<site site="{s}"/>' for s in site_list) + "</spatial>")
        actuators.append(
            f'    <general name="{mname}" tendon="t_{mname}" dyntype="muscle" gaintype="muscle" biastype="muscle" '
            f'dynprm="0.01 0.04 0.1" gainprm="0.75 1.05 {fmax!r} 200 0.5 1.6 1.5 1.3 1.2" '
            f'biasprm="0.75 1.05 {fmax!r} 200 0.5 1.6 1.5 1.3 1.2" actearly="true" lengthrange="0.01 2"/>'
        )
        act_ext.append(
            f"[actuator.{mname}]\noptimal_fiber_length = {lopt!r}\ntendon_slack_length = {lslack!r}\n"
            f"pennation_angle_at_optimal = 0.15\nmax_contraction_velocity = 10.0\nfiber_damping = 0.1\n"
            f'ignore_tendon_compliance = false\ncurves = "opensim_damped"\n\n'
        )

    if nball == 8:
        # Four chains of 2 nested ball joints (8 balls total, 4 root children <= 4, max contact support kd <= 13 <= 16, nv = 31 <= 32).
        xy = [(-0.15, -0.15), (-0.15, 0.15), (0.15, -0.15), (0.15, 0.15)]
        for c, (x0, y0) in enumerate(xy):
            geom = f'<geom name="tip_{c}" type="sphere" pos="0 0 -0.18" size="0.04"/>'
            tip_child = (
                '<body name="tip_body0" pos="0 0 -0.18">'
                '<joint name="tip_h0" type="hinge" axis="0 1 0" range="-1.0 1.0" armature="0.01" damping="0.1"/>'
                '<inertial pos="0 0 -0.05" mass="0.5" diaginertia="0.005 0.005 0.002"/>'
                f"{geom}</body>"
            ) if c == 0 else geom
            inner = (
                f'<body name="seg_{2 * c + 1}" pos="0 0 -0.22">'
                f'<joint name="ball_{2 * c + 1}" type="ball" armature="0.01" damping="0.1"/>'
                f'<inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.01 0.01 0.005"/>'
                f"{tip_child}</body>"
            )
            outer = (
                f'<body name="seg_{2 * c}" pos="{x0} {y0} -0.05">'
                f'<joint name="ball_{2 * c}" type="ball" armature="0.01" damping="0.1"/>'
                f'<inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.01 0.01 0.005"/>'
                f'<site name="b{2 * c}_s" pos="0.02 0 -0.10"/>'
                f"{inner}</body>"
            )
            limbs_xml.append(outer)
            sites_root.append(f'<site name="r_c{c}" pos="{x0 + 0.04} {y0} 0.04"/>')
            add_muscle(f"m_c{c}", [f"r_c{c}", f"b{2 * c}_s"])
    else:
        n_limbs = max(2, nball)
        x_offsets = [0.0, 0.0, 0.12]
        y_offsets = [-0.14, 0.14, 0.0]
        for i in range(n_limbs):
            x0, y0 = x_offsets[i], y_offsets[i]
            is_ball = i < nball
            if is_ball:
                mass, diag, dmass, ddiag = UNEQUAL_BALLS[i] if unequal else (2.5, (0.04, 0.04, 0.015), 1.0, (0.012, 0.012, 0.003))
                jxml = f'<joint name="ball_{i}" type="ball" armature="0.01" damping="0.15"/>'
            else:
                mass, diag, dmass, ddiag = (2.5, (0.04, 0.04, 0.015), 1.0, (0.012, 0.012, 0.003))
                jxml = (
                    f'<joint name="prox_x_{i}" type="hinge" axis="1 0 0" range="-1.2 1.2" armature="0.01" damping="0.15"/>'
                    f'<joint name="prox_y_{i}" type="hinge" axis="0 1 0" range="-1.2 1.2" armature="0.01" damping="0.15"/>'
                )
            limbs_xml.append(
                f'      <body name="limb_{i}" pos="{x0} {y0} -0.05">\n'
                f"        {jxml}\n"
                f'        <inertial pos="0 0 -0.18" mass="{mass}" diaginertia="{diag[0]} {diag[1]} {diag[2]}"/>\n'
                f'        <site name="l{i}_p" pos="-0.03 0 -0.12"/>\n'
                f'        <site name="l{i}_d" pos="0.03 0 -0.30"/>\n'
                f'        <body name="dist_{i}" pos="0 0 -0.36">\n'
                f'          <joint name="hinge_{i}" type="hinge" axis="0 1 0" range="-1.6 0.4" armature="0.008" damping="0.1"/>\n'
                f'          <inertial pos="0 0 -0.15" mass="{dmass}" diaginertia="{ddiag[0]} {ddiag[1]} {ddiag[2]}"/>\n'
                f'          <site name="d{i}_s" pos="0.03 0 -0.12"/>\n'
                f'          <geom name="foot_{i}" type="sphere" pos="0 0 -0.28" size="0.04"/>\n'
                f"        </body>\n"
                f"      </body>"
            )
            sites_root.append(f'<site name="r_l{i}" pos="-0.05 {y0} 0.05"/>')
            add_muscle(f"m_prox_{i}", [f"r_l{i}", f"l{i}_p"])
            add_muscle(f"m_dist_{i}", [f"l{i}_d", f"d{i}_s"])

    if nball != 8:
        # Trunk hinge with coordinate spring and limit (total root children <= 4).
        sites_root.append('<site name="r_tr" pos="-0.06 0 0.06"/>')
        limbs_xml.append(
            '      <body name="trunk" pos="0 0 0.12">\n'
            '        <joint name="trunk_y" type="hinge" axis="0 1 0" range="-0.8 0.8" stiffness="3.0" armature="0.02" damping="0.2"/>\n'
            '        <inertial pos="0 0 0.18" mass="6.0" diaginertia="0.12 0.12 0.05"/>\n'
            '        <site name="tr_s" pos="-0.05 0 0.22"/>\n'
            "      </body>"
        )
        add_muscle("m_trunk", ["r_tr", "tr_s"], fmax=300.0, lopt=0.14, lslack=0.10)

    xml = (
        f'<mujoco model="{name}">\n'
        f'  <compiler angle="radian" autolimits="true"/>\n'
        f'  <option timestep="0.002"><flag eulerdamp="disable"/></option>\n'
        f"  <worldbody>\n"
        f'    <geom name="floor" type="plane" size="0 0 0.1"/>\n'
        f'    <body name="root" pos="0 0 {root_z}">\n'
        f"      <freejoint/>\n"
        f'      <inertial pos="0 0 0" mass="8.0" diaginertia="0.1 0.08 0.09"/>\n'
        f"      {''.join(sites_root)}\n"
        + "\n".join(limbs_xml)
        + "\n    </body>\n  </worldbody>\n  <tendon>\n"
        + "\n".join(tendons)
        + "\n  </tendon>\n  <actuator>\n"
        + "\n".join(actuators)
        + "\n  </actuator>\n</mujoco>\n"
    )
    xml_path = dst / f"{name}.xml"
    xml_path.write_bytes(xml.encode("utf-8"))

    springs_ext = ""
    for bi in rom_indices:
        springs_ext += (
            f"[joint.ball_{bi}.range_spring]\norder = \"zxy\"\n"
            f"range = {json.dumps(ROM_RANGE)}\nexp_a = {ROM_EXP_A!r}\nexp_w = {ROM_EXP_W!r}\n"
            f"d_lim = {json.dumps(ROM_DLIM)}\nbeta = {ROM_BETA!r}\n\n"
        )
    ext_path = dst / f"{name}.ext.toml"
    ext_path.write_bytes((springs_ext + "".join(act_ext) + MILLARD).encode("utf-8"))
    out = mjcf.compile(xml_path, dst / "compiled", nsub=5, name=name, extension=ext_path)
    out["xml"] = xml_path
    return out


class _Soft14Ref:
    """Direct ctypes wrapper around bindings/soft14_capi.cpp for any law dict (legacy or refsafe)."""
    _LIBS = {}

    @classmethod
    def _lib(cls, refsafe):
        key = bool(refsafe)
        if key not in cls._LIBS:
            src = ([PKG / "bindings" / "soft14_capi.cpp"]
                   + sorted((PKG / "core" / "soft" / "x14").glob("*.h"))
                   + sorted((PKG / "core" / "soft").glob("*.h")))
            flags = ["-DD16_ROM_KNEE_REFSAFE"] if refsafe else []
            so = _cache.build_lib(
                "build-soft-test",
                "libsoft14_refsafe.so" if refsafe else "libsoft14_legacy.so",
                src,
                ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread"]
                + flags
                + ["-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"), str(src[0])],
            )
            lib = ctypes.CDLL(str(so))
            lib.s14_new.restype = ctypes.c_void_p
            cls._LIBS[key] = lib
        return cls._LIBS[key]

    def __init__(self, law_dict, refsafe=False):
        self.lib = self._lib(refsafe)
        L = law_dict
        JT = {"world": -1, "free": 0, "ball": 1, "hinge": 3}
        D = ctypes.POINTER(ctypes.c_double)
        I = ctypes.POINTER(ctypes.c_int)
        p = lambda a: a.ctypes.data_as(D if a.dtype == np.float64 else I)
        self._p = p
        B = L["bodies"]
        self.nb, self.nq, self.nv = len(B), L["nq"], L["nv"]
        bint = np.zeros((self.nb, 6), np.int32)
        bdbl = np.zeros((self.nb, 24), np.float64)
        for i, b in enumerate(B):
            bint[i] = [b["parent"], JT[b["jtype"]], b["qadr"], b["dadr"], b.get("master_qadr", -1), b.get("master_dadr", -1)]
            if i == 0:
                bdbl[i, 7] = bdbl[i, 14] = 1.0
                continue
            bdbl[i] = [b.get("coef", 1.0), *b["axis"], *b["pos"], *b["quat"], *b["ipos"], *b["iquat"],
                       *b["inertia_principal"], b["mass"], *L["body_invweight0"][i]]
        ent = [(d, e[0], e[1]) for d, lst in enumerate(L["dofs"]) for e in lst]
        ei = np.array([[d, b] for d, b, _ in ent], np.int32)
        ec = np.array([c for _, _, c in ent], np.float64)
        arm = np.array(L["armature"], np.float64)
        damp = np.array(L["passive"]["damping"], np.float64)
        self.h = ctypes.c_void_p(self.lib.s14_new(self.nb, self.nq, self.nv, p(bint), p(bdbl), len(ent), p(ei), p(ec), p(arm), p(damp)))
        G = L["geoms"]
        gi = np.array([[g["body"], g["type"]] for g in G], np.int32).reshape(-1, 2)
        gd = np.array([[*g["size"], *g["pos"], *g["quat"]] for g in G], np.float64).reshape(-1, 10)
        P = L["pairs"]
        pi_ = np.array([[x["g1"], x["g2"], x["condim"], -1] for x in P], np.int32).reshape(-1, 4)
        pd = np.array([[*x["friction"][:3], *x["solref"], *x["solimp"], x["margin"], x["gap"]] for x in P], np.float64).reshape(-1, 12)
        Li = L["limits"]
        li = np.array([[x["dof"], x["qadr"]] for x in Li], np.int32).reshape(-1, 2)
        ld = np.array([[x["coef"], *x["range"], *x["solref"], *x["solimp"], x["margin"], x["diagA"], 0.0] for x in Li], np.float64).reshape(-1, 13)
        S = L["passive"]["coord_springs"]
        si = np.array([[x["dof"], x["qadr"]] for x in S], np.int32).reshape(-1, 2)
        sd = np.array([[x["k"], x["rest"]] for x in S], np.float64).reshape(-1, 2)
        R = L["passive"]["ball_rom"]
        ri = np.array([[x["qadr"], x["dadr"]] for x in R], np.int32).reshape(-1, 2)
        rd = np.array([[*[r[0] for r in x["range"]], *[r[1] for r in x["range"]], *x["d_lim"],
                        x["exp_a"], x["exp_w"], x["beta"]] for x in R], np.float64).reshape(-1, 12)
        o = L["opt"]
        od = np.array([*o["gravity"], o["timestep"], o["impratio"], o["tolerance"], o["ls_tolerance"]], np.float64)
        oi = np.array([o["iterations"], o["ls_iterations"], o["nsub"]], np.int32)
        self._keep = [bint, bdbl, ei, ec, arm, damp, gi, gd, pi_, pd, li, ld, si, sd, ri, rd, od, oi]
        self.lib.s14_law(self.h, len(G), p(gi), p(gd), len(P), p(pi_), p(pd), len(Li), p(li), p(ld),
                         len(S), p(si), p(sd), len(R), p(ri), p(rd), p(od), p(oi))

    def smooth(self, q, v, tau=None):
        p, nb, nv = self._p, self.nb, self.nv
        out = dict(xpos=np.zeros((nb, 3)), xquat=np.zeros((nb, 4)), xipos=np.zeros((nb, 3)), M=np.zeros((nv, nv)),
                   bias=np.zeros(nv), passive=np.zeros(nv), qfrc_smooth=np.zeros(nv), qacc_smooth=np.zeros(nv))
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        self.lib.s14_smooth(self.h, p(q), p(v), t, *[p(out[k]) for k in ("xpos", "xquat", "xipos", "M", "bias", "passive", "qfrc_smooth", "qacc_smooth")])
        return out

    def substep(self, q, v, w, tau=None):
        p = self._p
        q1, v1, w1, st = np.zeros(self.nq), np.zeros(self.nv), np.zeros(self.nv), np.zeros(9, np.int32)   # soft_substep's stats [9]
        q, v, w = (np.ascontiguousarray(x, np.float64) for x in (q, v, w))
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        self.lib.soft_substep(self.h, p(q), p(v), p(w), t, ctypes.c_double(-1.0), p(q1), p(v1), p(w1), p(st))
        return q1, v1, w1, st

    def substep_vjp(self, q, v, w, tau, bq1, bv1, ba1):
        p = self._p
        bq, bv, btau, fl = np.zeros(self.nv), np.zeros(self.nv), np.zeros(self.nv), np.zeros(6, np.int32)
        arrs = [np.ascontiguousarray(x, np.float64) for x in (q, v, w, tau, bq1, bv1, ba1)]
        self.lib.s14_substep_vjp(self.h, *[p(x) for x in arrs], p(bq), p(bv), p(btau), p(fl))
        return bq, bv, btau, fl


def _extract_adj14_tl14(out_dir):
    """Extract adj14.cuh's TL14 block verbatim, matching core/cpu_engine/build.sh."""
    lines = (PKG / "core" / "soft" / "gpu" / "adj14.cuh").read_text().splitlines()
    s = next(i for i, ln in enumerate(lines) if ln.startswith("namespace d16::adj14 {"))
    e = next(i for i in range(s + 1, len(lines)) if ln_startswith(lines[i], "#endif"))
    text = "\n".join(lines[s:e + 1] + ["}  // namespace d16::adj14"]) + "\n"
    (pathlib.Path(out_dir) / "adj14_tl14.inc").write_bytes(text.encode("utf-8"))


def ln_startswith(s, prefix):
    return s.startswith(prefix)


def _build_adj_shim(hdr, refsafe=False):
    """Compile tests/data/shell14_adj_shim.cpp for cached headers hdr (legacy or refsafe)."""
    cxx = os.environ.get("CXX", "c++")
    hroot = pathlib.Path(hdr["header_root"]).resolve()
    bname = hdr["body"].name
    flags = ["-std=c++17", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra",
             f'-DD16_BODY_HEADER="soft/gpu/generated/{bname}"']
    if refsafe:
        flags.append("-DD16_ROM_KNEE_REFSAFE")
    src = ROOT / "tests" / "data" / "shell14_adj_shim.cpp"
    base = [src, PKG / "core" / "cpu_engine" / "fiber" / "cuda_runtime.h", PKG / "core" / "soft" / "gpu" / "adj14.cuh"]
    tflags = flags + _cache.compiler(cxx)
    tag = BT.tag(PKG, base, tflags, extra_headers=hdr["headers"], include_dirs=(hroot,))
    out = _cache.root() / "shell14_adj_shim" / tag
    so = out / f"libadj_shim_{hdr['tag']}.so"
    if not so.exists():
        out.mkdir(parents=True, exist_ok=True)
        _extract_adj14_tl14(out)
        cmd = (
            [cxx] + flags
            + ["-I", str(PKG / "core" / "cpu_engine" / "fiber"), "-I", str(out), "-I", str(hroot),
               "-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"), "-I", str(PKG / "core" / "soft" / "gpu"),
               str(src)]
        )
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
        r = subprocess.run(cmd + ["-o", str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, f"shell14_adj_shim build failed:\n{r.stdout}{r.stderr}"
        os.replace(tmp, so)
    L = ctypes.CDLL(str(so))
    return L


def _qmul(a, b):
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ], dtype=np.float64)


def _qexp(phi):
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        q = np.array([1.0, 0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2]], dtype=np.float64)
        return q / np.linalg.norm(q)
    s = math.sin(0.5 * th) / th
    return np.array([math.cos(0.5 * th), phi[0] * s, phi[1] * s, phi[2] * s], dtype=np.float64)


def _qlog_rel(q0, q1):
    """Tangent vector delta in R^3 such that q1 = q0 * exp(delta) (body-frame chart)."""
    assert abs(float(np.linalg.norm(q0)) - 1.0) < 1e-7, f"non-unit q0: {q0}"
    assert abs(float(np.linalg.norm(q1)) - 1.0) < 1e-7, f"non-unit q1: {q1}"
    q0_inv = np.array([q0[0], -q0[1], -q0[2], -q0[3]], dtype=np.float64)
    dq = _qmul(q0_inv, q1)
    if dq[0] < 0.0:
        dq = -dq
    v = dq[1:4]
    nv = float(np.linalg.norm(v))
    if nv < 1e-12:
        return 2.0 * v
    return (2.0 * math.atan2(nv, dq[0]) / nv) * v


def _perturb_q(law_dict, q, delta):
    """Perturb qpos by tangent vector delta [nv] (root + every ball via body-frame exp, hinges additive)."""
    qp = q.copy()
    qp[0:3] += delta[0:3]
    qp[3:7] = _qmul(q[3:7], _qexp(delta[3:6]))
    qp[3:7] /= np.linalg.norm(qp[3:7])
    for b in law_dict["bodies"][1:]:
        jt = b["jtype"]
        if jt == "ball":
            qa, da = b["qadr"], b["dadr"]
            qp[qa:qa + 4] = _qmul(q[qa:qa + 4], _qexp(delta[da:da + 3]))
            qp[qa:qa + 4] /= np.linalg.norm(qp[qa:qa + 4])
        elif jt == "hinge" and b.get("master_dadr", -1) < 0:
            qp[b["qadr"]] += delta[b["dadr"]]
    return qp


def _diff_q_tangent(law_dict, q_minus, q_plus):
    """Tangent difference (q_plus (-) q_minus) [nv] in the body-frame chart."""
    out = np.zeros(law_dict["nv"], dtype=np.float64)
    out[0:3] = q_plus[0:3] - q_minus[0:3]
    out[3:6] = _qlog_rel(q_minus[3:7], q_plus[3:7])
    for b in law_dict["bodies"][1:]:
        jt = b["jtype"]
        if jt == "ball":
            qa, da = b["qadr"], b["dadr"]
            out[da:da + 3] = _qlog_rel(q_minus[qa:qa + 4], q_plus[qa:qa + 4])
        elif jt == "hinge" and b.get("master_dadr", -1) < 0:
            out[b["dadr"]] = q_plus[b["qadr"]] - q_minus[b["qadr"]]
    return out


def _sample_state(law_dict, seed, *, past_rom_rad=0.0, low_z=False):
    """Build a deterministic non-trivial state (q, v, warm, tau) with unit quaternions."""
    rng = np.random.default_rng(seed)
    nq, nv = law_dict["nq"], law_dict["nv"]
    q = np.zeros(nq, dtype=np.float64)
    q[0:3] = [0.05, -0.04, 0.72 if low_z else 1.25]
    q[3:7] = _qexp(rng.uniform(-0.25, 0.25, size=3))
    for b in law_dict["bodies"][1:]:
        if b["jtype"] == "ball":
            qa = b["qadr"]
            q[qa:qa + 4] = _qexp(rng.uniform(-0.3, 0.3, size=3))
        elif b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:
            lo, hi = b["range"] if b.get("limited") else (-0.4, 0.4)
            q[b["qadr"]] = rng.uniform(lo + 0.15, hi - 0.15)
    if past_rom_rad > 0.0:
        for r in law_dict["passive"]["ball_rom"]:
            qa = r["qadr"]
            th = torch.tensor([[r["range"][0][0] + 0.2, 0.1, r["range"][2][1] + past_rom_rad]], dtype=torch.float64)
            q[qa:qa + 4] = rom._quat(th)[0].numpy()
    v = rng.uniform(-1.5, 1.5, size=nv)
    warm = rng.uniform(-0.5, 0.5, size=nv)
    tau = rng.uniform(-12.0, 12.0, size=nv)
    return q, v, warm, tau


def _run_py(code, *, cache_dir=None, ok=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    if cache_dir is not None:
        env["XDG_CACHE_HOME"] = str(cache_dir)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    if not ok:
        assert r.returncode != 0, r.stdout
        return r.stderr
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    base = tmp_path_factory.mktemp("ball_bodies")
    configs = [
        ("b0_r0", 0, (), False),
        ("b1_r0", 1, (), False),
        ("b1_r1", 1, (0,), False),
        ("b2_r0", 2, (), False),
        ("b2_r1", 2, (1,), False),
        ("b2_r2", 2, (0, 1), False),
        ("b3_r0", 3, (), True),
        ("b3_r2", 3, (0, 2), True),
        ("b3_r3", 3, (0, 1, 2), True),
        ("b8_r4", 8, (0, 2, 5, 7), False),
    ]
    return {k: _build_body(base / k, k, nb, roms, unequal=uneq) for k, nb, roms, uneq in configs}


def test_header_generation_and_ball_tables_parity(bodies, tmp_path):
    """Verify D16_BODY_BALLS emission rule, 8-ball kernel checks, and bit-for-bit parity on 2-ball 2-ROM."""
    # Non-legacy bodies emit D16_BODY_BALLS and omit BQ*/BD*; legacy 2-ball 2-ROM does not.
    for key, want_macro, want_nball, want_nrom in [
        ("b0_r0", True, 0, 0),
        ("b1_r0", True, 1, 0),
        ("b1_r1", True, 1, 1),
        ("b2_r0", True, 2, 0),
        ("b2_r1", True, 2, 1),
        ("b2_r2", False, 2, 2),
        ("b3_r0", True, 3, 0),
        ("b3_r2", True, 3, 2),
        ("b3_r3", True, 3, 3),
        ("b8_r4", True, 8, 4),
    ]:
        b = bodies[key]
        hdr = gen_body.ensure_headers(b["law"], b["case"], b["model"])
        bt, xt = hdr["body"].read_text(), hdr["x14"].read_text()
        has_b = bool(re.search(r"^#define D16_BODY_BALLS\b", bt, re.M))
        has_x = bool(re.search(r"^#define D16_BODY_BALLS\b", xt, re.M))
        assert has_b == want_macro and has_x == want_macro, (key, has_b, has_x, want_macro)
        assert f"#define D16_BODY_NBALL {want_nball}" in bt, key
        assert f"NROM = {want_nrom}" in xt, key
        if want_macro:
            assert "D16_BODY_BQ0" not in bt and "D16_BODY_BD0" not in bt, key
            assert f"constexpr int NBALL = {want_nball};" in xt and "kBallQ" in xt and "kRomBody" in xt, key
        else:
            assert "D16_BODY_BQ0" in bt and "D16_BODY_BD1" in bt and "kBallQ" not in xt, key

    # Force D16_BODY_BALLS on the legacy 2-ball 2-ROM body: forward and adjoint must agree bit for bit.
    b22 = bodies["b2_r2"]
    hdr_leg = gen_body.ensure_headers(b22["law"], b22["case"], b22["model"], ball_tables=False)
    hdr_tbl = gen_body.ensure_headers(b22["law"], b22["case"], b22["model"], ball_tables=True)
    assert hdr_leg["header_root"] != hdr_tbl["header_root"]
    assert "D16_BODY_BALLS" not in hdr_leg["body"].read_text()
    assert "D16_BODY_BALLS" in hdr_tbl["body"].read_text()

    q, v, w, tau = _sample_state(b22["law_dict"], seed=101, past_rom_rad=0.25)
    rng = np.random.default_rng(102)
    bq1, bv1, ba1 = rng.normal(size=b22["law_dict"]["nv"]), rng.normal(size=b22["law_dict"]["nv"]), rng.normal(size=b22["law_dict"]["nv"])
    for refsafe in (False, True):
        flags = ["-DD16_X14_MILLARD"] + (["-DD16_ROM_KNEE_REFSAFE"] if refsafe else [])
        lib_l = cpu_lib.build(hdr_leg["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hdr_leg["header_root"], headers=hdr_leg["headers"])
        lib_t = cpu_lib.build(hdr_tbl["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hdr_tbl["header_root"], headers=hdr_tbl["headers"])
        # Run CpuEngine14 in a subprocess so each libx14cpu's 1024-fiber Block VMAs are reclaimed on exit.
        code = f"""
import numpy as np, torch
from diffneusim.engine import cpu14
q = np.array({q.tolist()!r}, dtype=np.float64)
v = np.array({v.tolist()!r}, dtype=np.float64)
w = np.array({w.tolist()!r}, dtype=np.float64)
for prec, dtype in ((0, torch.float32), (1, torch.float64)):
    el = cpu14.CpuEngine14(1, dtype, {str(b22['case'])!r}, {str(lib_l)!r})
    et = cpu14.CpuEngine14(1, dtype, {str(b22['case'])!r}, {str(lib_t)!r})
    qt = torch.as_tensor(q, dtype=dtype)[None]
    vt = torch.as_tensor(v, dtype=dtype)[None]
    wt = torch.as_tensor(w, dtype=dtype)[None]
    at = torch.full((1, el.E.nm), 0.2, dtype=dtype)
    lce = el.equil_lce(qt, torch.as_tensor(el.case["lopt"], dtype=dtype)[None].clone(), at, torch.ones(1, dtype=torch.bool))
    with torch.no_grad():
        ol = el.control_step(qt, vt, wt, lce, at, at)
        ot = et.control_step(qt, vt, wt, lce, at, at)
    for k in ("qpos", "qvel", "warm", "lce", "a"):
        assert torch.equal(ol[k], ot[k]), (prec, k)
"""
        _run_py(code)

        sl = _build_adj_shim(hdr_leg, refsafe=refsafe)
        st = _build_adj_shim(hdr_tbl, refsafe=refsafe)
        nv, nq = b22["law_dict"]["nv"], b22["law_dict"]["nq"]
        P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        PI = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        res = []
        for shim in (sl, st):
            q1, v1, a1 = np.zeros(nq), np.zeros(nv), np.zeros(nv)
            qb, vb, tb, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
            shim.adj_shim_vjp(P(q), P(v), P(w), P(tau), P(bq1), P(bv1), P(ba1), P(q1), P(v1), P(a1), P(qb), P(vb), P(tb), PI(fl))
            assert (int(fl[0]) & KFLAG_ERR) == 0 and fl[1] == 0, fl
            res.append((q1, v1, a1, qb, vb, tb))
        for a_, b_ in zip(res[0], res[1]):
            assert np.array_equal(a_, b_), f"ball_tables=True diverged from legacy on 2-ball 2-ROM (refsafe={refsafe})"


@pytest.mark.parametrize("key", ["b0_r0", "b1_r0", "b1_r1", "b2_r0", "b2_r1", "b3_r0", "b3_r2", "b3_r3", "b8_r4"])
def test_forward_physics_vs_soft14_and_mujoco(bodies, key):
    """Compare rigid substep and multi-step CpuEngine14 (f64 and f32) against Soft14 and (when NROM==0) MuJoCo 3.16.0."""
    b = bodies[key]
    L = b["law_dict"]
    hdr = gen_body.ensure_headers(b["law"], b["case"], b["model"])
    nball = sum(1 for bd in L["bodies"][1:] if bd["jtype"] == "ball")
    nrom = len(L["passive"]["ball_rom"])
    nv, nq = L["nv"], L["nq"]
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    PI = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    for refsafe in (False, True):
        if nrom == 0 and refsafe:
            # Also verify refsafe compiles and runs cleanly when NROM == 0.
            pass
        shim = _build_adj_shim(hdr, refsafe=refsafe)
        ref = _Soft14Ref(L, refsafe=refsafe)
        max_dq, max_dv, max_da = 0.0, 0.0, 0.0
        for s_idx, (past, low_z) in enumerate([(0.0, False), (0.0, True), (0.22, False), (0.45, False)]):
            q, v, w, tau = _sample_state(L, seed=200 + 17 * nball + 5 * nrom + s_idx, past_rom_rad=past, low_z=low_z)
            q1, v1, a1, fl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(3, np.int32)
            shim.adj_shim_step(P(q), P(v), P(w), P(tau), P(q1), P(v1), P(a1), PI(fl))
            assert (int(fl[0]) & KFLAG_ERR) == 0, (key, refsafe, s_idx, fl)
            rq1, rv1, ra1, _ = ref.substep(q, v, w, tau)
            max_dq = max(max_dq, float(np.max(np.abs(_diff_q_tangent(L, rq1, q1)))))
            max_dv = max(max_dv, float(np.max(np.abs(v1 - rv1)) / max(1.0, float(np.max(np.abs(rv1))))))
            max_da = max(max_da, float(np.max(np.abs(a1 - ra1)) / max(1.0, float(np.max(np.abs(ra1))))))
        print(f"[fwd-rigid] {key} (nball={nball}, nrom={nrom}, refsafe={refsafe}): max_dq={max_dq:.3e} max_rel_dv={max_dv:.3e} max_rel_da={max_da:.3e}")
        assert max_dq < 1e-12 and max_dv < 1e-12 and max_da < 1e-12, (key, refsafe, max_dq, max_dv, max_da)

        # Multi-step composed CpuEngine14 (muscles + rigid + contacts): f32 vs f64 tail error (in subprocess to reclaim fiber VMAs)
        flags = ["-DD16_X14_MILLARD"] + (["-DD16_ROM_KNEE_REFSAFE"] if refsafe else [])
        lib = cpu_lib.build(hdr["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hdr["header_root"], headers=hdr["headers"])
        qs, vs, ws = [], [], []
        for wi in range(4):
            qi, vi, wi_, _ = _sample_state(L, seed=300 + 31 * nball + wi, past_rom_rad=0.15 if wi == 3 else 0.0, low_z=(wi % 2 == 1))
            qs.append(qi.tolist()); vs.append(vi.tolist()); ws.append(wi_.tolist())
        code = f"""
import json, torch
from diffneusim.engine import cpu14, divergence
e64 = cpu14.CpuEngine14(4, torch.float64, {str(b['case'])!r}, {str(lib)!r})
e32 = cpu14.CpuEngine14(4, torch.float32, {str(b['case'])!r}, {str(lib)!r})
q64 = torch.tensor({qs!r}, dtype=torch.float64)
v64 = torch.tensor({vs!r}, dtype=torch.float64)
w64 = torch.tensor({ws!r}, dtype=torch.float64)
a64 = torch.full((4, e64.E.nm), 0.15, dtype=torch.float64)
u64 = torch.full((4, e64.E.nm), 0.25, dtype=torch.float64)
l64 = e64.equil_lce(q64, torch.as_tensor(e64.case["lopt"], dtype=torch.float64)[None].expand(4, -1).clone(), a64, torch.ones(4, dtype=torch.bool))
l32 = e32.equil_lce(q64.float(), torch.as_tensor(e32.case["lopt"], dtype=torch.float32)[None].expand(4, -1).clone(), a64.float(), torch.ones(4, dtype=torch.bool))
o64 = dict(qpos=q64, qvel=v64, warm=w64, lce=l64, a=a64)
o32 = dict(qpos=q64.float(), qvel=v64.float(), warm=w64.float(), lce=l32, a=a64.float())
with torch.no_grad():
    for _ in range(3):
        o64 = e64.control_step(o64["qpos"], o64["qvel"], o64["warm"], o64["lce"], o64["a"], u64)
        o32 = e32.control_step(o32["qpos"], o32["qvel"], o32["warm"], o32["lce"], o32["a"], u64.float())
assert bool(divergence.ok(o64["qpos"], o64["qvel"], o64["lce"], o64["a"]).all())
assert bool(divergence.ok(o32["qpos"], o32["qvel"], o32["lce"], o32["a"]).all())
print("RESULT " + json.dumps(dict(dq=float((o32["qpos"].double() - o64["qpos"]).abs().max()),
                                  dv=float((o32["qvel"].double() - o64["qvel"]).abs().max()))))
"""
        r32 = json.loads(_run_py(code).split("RESULT ", 1)[1])
        dq32, dv32 = r32["dq"], r32["dv"]
        print(f"[fwd-f32vsf64] {key} (nball={nball}, nrom={nrom}, refsafe={refsafe}): max_dq={dq32:.3e} max_dv={dv32:.3e}")
        assert dq32 < 2e-4 and dv32 < 5e-3, (key, refsafe, dq32, dv32)

    # When NROM == 0, compare rigid substep (tau=0) directly against MuJoCo 3.16.0.
    if nrom == 0:
        mjm = mujoco.MjModel.from_xml_path(str(b["xml"]))
        mjd = mujoco.MjData(mjm)
        shim = _build_adj_shim(hdr, refsafe=False)
        max_mj_q, max_mj_v = 0.0, 0.0
        for s_idx, low_z in enumerate((False, True)):
            q, v, _, _ = _sample_state(L, seed=400 + 13 * nball + s_idx, low_z=low_z)
            mjd.qpos[:] = q
            mjd.qvel[:] = v
            mjd.qacc_warmstart[:] = 0.0
            mjd.ctrl[:] = 0.0
            mjd.act[:] = 0.0
            mujoco.mj_step(mjm, mjd)
            q1, v1, a1, fl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(3, np.int32)
            shim.adj_shim_step(P(q), P(v), P(np.zeros(nv)), P(np.zeros(nv)), P(q1), P(v1), P(a1), PI(fl))
            assert (int(fl[0]) & KFLAG_ERR) == 0, fl
            max_mj_q = max(max_mj_q, float(np.max(np.abs(_diff_q_tangent(L, mjd.qpos, q1)))))
            max_mj_v = max(max_mj_v, float(np.max(np.abs(v1 - mjd.qvel))))
        print(f"[fwd-vs-mujoco] {key} (nball={nball}, nrom=0): max_dq={max_mj_q:.3e} max_dv={max_mj_v:.3e}")
        assert max_mj_q < 1e-11 and max_mj_v < 1e-9, (key, max_mj_q, max_mj_v)


def test_refsafe_per_rom_body_unequal_inertias(bodies):
    """A2: on a 3-ball 3-ROM body with strongly unequal ball inertias, verify each ball r uses RomBody[r]'s
    own rotational invweight0 for its refsafe knee in forward (kp14), adjoint (passive14_adj), and stability."""
    b = bodies["b3_r3"]
    L = b["law_dict"]
    R = rom.roms(L)
    assert len(R) == 3
    h = L["opt"]["timestep"]
    knees_u = [min(12.0, math.log(r["w"] / (4.0 * r["a"] * r["iw"] * h * h))) for r in R]
    knees_rad = [r["w"] * u for r, u in zip(R, knees_u)]
    print(f"[a2-knees] b3_r3 invweight0={[round(r['iw'], 3) for r in R]}, knees_rad={[round(x, 4) for x in knees_rad]}")
    # Confirm wide separation of knees across the three unequal-inertia balls.
    assert knees_rad[0] - knees_rad[1] > 0.10 and knees_rad[1] - knees_rad[2] > 0.05, knees_rad
    assert abs(rom.tolerance(R, h) - min(knees_rad)) < 1e-12

    hdr = gen_body.ensure_headers(b["law"], b["case"], b["model"])
    shim_ref = _build_adj_shim(hdr, refsafe=True)
    shim_leg = _build_adj_shim(hdr, refsafe=False)
    ref_soft = _Soft14Ref(L, refsafe=True)
    nv, nq = L["nv"], L["nq"]
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    # Place all 3 balls just below ball 0's knee (and far past balls 1 and 2's knees).
    x_probe = knees_rad[0] - 0.02
    assert knees_rad[1] < x_probe - 0.06 and knees_rad[2] < x_probe - 0.16, (x_probe, knees_rad)
    q, v, _, _ = _sample_state(L, seed=505, past_rom_rad=x_probe)
    v[:] = 0.0
    lam = np.ones(nv, dtype=np.float64)
    pas_ref, qb_ref, vb_ref = np.zeros(nv), np.zeros(nv), np.zeros(nv)
    pas_leg, qb_leg, vb_leg = np.zeros(nv), np.zeros(nv), np.zeros(nv)
    shim_ref.adj_shim_passive(P(q), P(v), P(lam), P(pas_ref), P(qb_ref), P(vb_ref))
    shim_leg.adj_shim_passive(P(q), P(v), P(lam), P(pas_leg), P(qb_leg), P(vb_leg))
    sm = ref_soft.smooth(q, v)
    err_pas = float(np.max(np.abs(pas_ref - sm["passive"]) / np.maximum(1.0, np.abs(sm["passive"]))))
    print(f"[a2-passive] b3_r3 at x={x_probe:.4f} rad: max_rel_err_vs_soft14={err_pas:.3e}")
    assert err_pas < 1e-12, err_pas
    # Ball 0 is below its knee: refsafe == legacy on ball 0's dofs.
    d0, d1, d2 = [r["dadr"] for r in L["passive"]["ball_rom"]]
    assert np.allclose(pas_ref[d0:d0 + 3], pas_leg[d0:d0 + 3], atol=1e-13, rtol=1e-13)
    # Balls 1 and 2 are above their knees: refsafe is strictly smaller in magnitude than legacy.
    assert np.linalg.norm(pas_ref[d1:d1 + 3]) < 0.85 * np.linalg.norm(pas_leg[d1:d1 + 3])
    assert np.linalg.norm(pas_ref[d2:d2 + 3]) < 0.35 * np.linalg.norm(pas_leg[d2:d2 + 3])

    # Stability under CpuEngine14 far past all three bounds (x = 0.48 rad): refsafe stays bounded, legacy diverges.
    q_far, _, _, _ = _sample_state(L, seed=506, past_rom_rad=0.48)
    q_far[2] = 1.6
    for mode, flags in (("legacy", ["-DD16_X14_MILLARD"]), ("refsafe", ["-DD16_X14_MILLARD", "-DD16_ROM_KNEE_REFSAFE"])):
        lib = cpu_lib.build(hdr["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hdr["header_root"], headers=hdr["headers"])
        code = f"""
import json, torch
from diffneusim.engine import cpu14, divergence
E = cpu14.CpuEngine14(1, torch.float64, {str(b['case'])!r}, {str(lib)!r})
qt = torch.tensor({q_far.tolist()!r}, dtype=torch.float64)[None]
vt, wt = torch.zeros(1, {nv}, dtype=torch.float64), torch.zeros(1, {nv}, dtype=torch.float64)
at = torch.full((1, E.E.nm), 0.05, dtype=torch.float64)
lce = E.equil_lce(qt, torch.as_tensor(E.case["lopt"], dtype=torch.float64)[None].clone(), at, torch.ones(1, dtype=torch.bool))
o = dict(qpos=qt, qvel=vt, warm=wt, lce=lce, a=at)
with torch.no_grad():
    for _ in range(10):
        o = E.control_step(o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"], at)
print("RESULT " + json.dumps(dict(ok=bool(divergence.ok(o["qpos"], o["qvel"], o["lce"], o["a"])[0]),
                                  vmax=float(o["qvel"].abs().max()))))
"""
        st = json.loads(_run_py(code).split("RESULT ", 1)[1])
        ok, vmax = st["ok"], st["vmax"]
        print(f"[a2-stability] b3_r3 x=0.48 rad {mode}: ok={ok} max_|v|={vmax:.3e}")
        if mode == "refsafe":
            assert ok and vmax < 80.0, (ok, vmax)
        else:
            assert not ok, f"expected legacy to diverge at x=0.48 rad, got max_|v|={vmax}"


@pytest.mark.parametrize("key", ["b0_r0", "b1_r0", "b1_r1", "b2_r0", "b2_r1", "b3_r0", "b3_r2", "b3_r3", "b8_r4"])
@pytest.mark.parametrize("refsafe", [False, True])
def test_adjoint_vjp_vs_soft14_and_finite_diff(bodies, key, refsafe):
    """Verify shell14_adj.h + passive14_adj.h VJP against s14_substep_vjp and central finite differences."""
    b = bodies[key]
    L = b["law_dict"]
    nball = sum(1 for bd in L["bodies"][1:] if bd["jtype"] == "ball")
    nrom = len(L["passive"]["ball_rom"])
    nv, nq = L["nv"], L["nq"]
    hdr = gen_body.ensure_headers(b["law"], b["case"], b["model"])
    shim = _build_adj_shim(hdr, refsafe=refsafe)
    ref = _Soft14Ref(L, refsafe=refsafe)
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    PI = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    # Choose a state with non-trivial ball rotations, ROM past knees (0.22 rad), and smooth contact/free-flight.
    q, v, w, tau = _sample_state(L, seed=600 + 29 * nball + 7 * nrom, past_rom_rad=0.22 if nrom else 0.0, low_z=False)
    rng = np.random.default_rng(700 + 29 * nball + 7 * nrom)
    bq1 = rng.normal(size=nv)
    bv1 = rng.normal(size=nv)
    ba1 = rng.normal(size=nv)

    q1, v1, a1 = np.zeros(nq), np.zeros(nv), np.zeros(nv)
    qb, vb, tb, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
    shim.adj_shim_vjp(P(q), P(v), P(w), P(tau), P(bq1), P(bv1), P(ba1), P(q1), P(v1), P(a1), P(qb), P(vb), P(tb), PI(fl))
    assert (int(fl[0]) & KFLAG_ERR) == 0 and fl[1] == 0, (key, refsafe, fl)

    rqb, rvb, rtb, rfl = ref.substep_vjp(q, v, w, tau, bq1, bv1, ba1)
    assert rfl[0] == 0, rfl
    eq_ref = float(np.max(np.abs(qb - rqb) / np.maximum(1.0, np.abs(rqb))))
    ev_ref = float(np.max(np.abs(vb - rvb) / np.maximum(1.0, np.abs(rvb))))
    et_ref = float(np.max(np.abs(tb - rtb) / np.maximum(1.0, np.abs(rtb))))

    # Central finite differences of adj_shim_step in tangent coordinates
    eps = 3e-6

    def step_fn(qq, vv, tt):
        oq, ov, oa, ofl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(3, np.int32)
        shim.adj_shim_step(P(qq), P(vv), P(w), P(tt), P(oq), P(ov), P(oa), PI(ofl))
        assert (int(ofl[0]) & KFLAG_ERR) == 0, ofl
        return oq, ov, oa

    fd_q, fd_v, fd_t = np.zeros(nv), np.zeros(nv), np.zeros(nv)
    for j in range(nv):
        d = np.zeros(nv); d[j] = eps
        qp, vp, ap = step_fn(_perturb_q(L, q, d), v, tau)
        qm, vm, am = step_fn(_perturb_q(L, q, -d), v, tau)
        fd_q[j] = (np.dot(bq1, _diff_q_tangent(L, qm, qp)) + np.dot(bv1, vp - vm) + np.dot(ba1, ap - am)) / (2.0 * eps)

        qp, vp, ap = step_fn(q, v + d, tau)
        qm, vm, am = step_fn(q, v - d, tau)
        fd_v[j] = (np.dot(bq1, _diff_q_tangent(L, qm, qp)) + np.dot(bv1, vp - vm) + np.dot(ba1, ap - am)) / (2.0 * eps)

        qp, vp, ap = step_fn(q, v, tau + d)
        qm, vm, am = step_fn(q, v, tau - d)
        fd_t[j] = (np.dot(bq1, _diff_q_tangent(L, qm, qp)) + np.dot(bv1, vp - vm) + np.dot(ba1, ap - am)) / (2.0 * eps)

    eq_fd = float(np.max(np.abs(qb - fd_q) / np.maximum(1.0, np.abs(fd_q))))
    ev_fd = float(np.max(np.abs(vb - fd_v) / np.maximum(1.0, np.abs(fd_v))))
    et_fd = float(np.max(np.abs(tb - fd_t) / np.maximum(1.0, np.abs(fd_t))))
    print(
        f"[adj] {key} (nball={nball}, nrom={nrom}, refsafe={refsafe}): "
        f"vs_soft14=({eq_ref:.2e}, {ev_ref:.2e}, {et_ref:.2e}) vs_fd=({eq_fd:.2e}, {ev_fd:.2e}, {et_fd:.2e})"
    )
    assert max(eq_ref, ev_ref, et_ref) < 1e-10, (key, refsafe, eq_ref, ev_ref, et_ref)
    assert max(eq_fd, ev_fd, et_fd) < 1e-5, (key, refsafe, eq_fd, ev_fd, et_fd)


def test_rom_api_d16_body_live14_and_transmission(bodies, tmp_path):
    """Test rom.py empty/partial/multi-ball, api.reset, d16_body.QUATS, LiveSim14, and dn.transmission."""
    # 1. rom.py on NROM == 0 and NROM == 3
    q0 = torch.zeros(3, bodies["b0_r0"]["law_dict"]["nq"], dtype=torch.float32)
    q0[:, 3] = 1.0
    R0 = rom.roms(bodies["b0_r0"]["law_dict"])
    assert R0 == []
    ex0 = rom.excess(R0, q0)
    assert ex0.dtype == torch.float64 and ex0.shape == (3,) and float(ex0.abs().max()) == 0.0
    pr0 = rom.project(R0, q0)
    assert pr0.data_ptr() != q0.data_ptr() and torch.equal(pr0, q0)
    assert math.isinf(rom.tolerance(R0, 0.002))

    # 2. api.reset with NROM == 0 and NROM == 3 (stubbed Model/Data, CPU)
    called_equil = []
    orig_equil = api.equilibrate
    api.equilibrate = lambda m, d, mask: called_equil.append(int(mask.sum()))
    try:
        for key in ("b0_r0", "b3_r2", "b3_r3"):
            L = bodies[key]["law_dict"]
            R = rom.roms(L)
            tol = rom.tolerance(R, L["opt"]["timestep"])
            m = types.SimpleNamespace(objects=(), roms=R, rom_tolerance=tol, nmus=4)
            d = types.SimpleNamespace(
                n=2, q=torch.zeros(2, L["nq"]), v=torch.ones(2, L["nv"]), warm=torch.ones(2, L["nv"]),
                act=torch.zeros(2, 4), lce=torch.zeros(2, 4), l_opt=torch.full((4,), 0.1), rom_excess=[],
            )
            q_ok, _, _, _ = _sample_state(L, seed=801)
            q_t = torch.tensor(np.stack([q_ok, q_ok]), dtype=torch.float32)
            api.reset(m, d, q_t)
            assert torch.equal(d.q, q_t) and float(d.v.abs().max()) == 0.0
            if R:
                q_bad, _, _, _ = _sample_state(L, seed=802, past_rom_rad=tol + 0.1)
                q_bt = torch.tensor(np.stack([q_ok, q_bad]), dtype=torch.float32)
                with pytest.raises(AssertionError, match="past its angle range"):
                    api.reset(m, d, q_bt)
                api.reset(m, d, q_bt, allow_rom_excess=True)
                assert len(d.rom_excess) == 1 and d.rom_excess[0]["worlds"] == 1
                api.reset(m, d, api.project_rom(m, q_bt))
                assert len(d.rom_excess) == 1
    finally:
        api.equilibrate = orig_equil

    # 3. d16_body.QUATS + dn.transmission (dense + sparse) vs MuJoCo 3.16.0 in fresh subprocesses
    cache = tmp_path / "sub_cache"
    for key, want_nquats in [("b0_r0", 1), ("b1_r0", 2), ("b2_r1", 3), ("b3_r2", 4), ("b3_r3", 4)]:
        b = bodies[key]
        L = b["law_dict"]
        want_quats = [3] + [bd["qadr"] for bd in L["bodies"][1:] if bd["jtype"] == "ball"]
        assert len(want_quats) == want_nquats
        code = f"""
import json, math, mujoco, numpy as np, torch, diffneusim as dn
m = dn.Model.load({str(b['body_dir'])!r})
from diffneusim.engine import d16_body as B
q_ref = np.zeros(m.nq, np.float64); q_ref[3] = 1.0
for qa in {want_quats!r}[1:]: q_ref[qa] = 1.0
rng = np.random.default_rng(909)
qs = []
for _ in range(4):
    q = q_ref.copy()
    q[0:3] = rng.uniform(-0.2, 0.2, 3)
    for qa in {want_quats!r}:
        v = rng.normal(size=4); q[qa:qa+4] = v / np.linalg.norm(v)
    for bd in json.loads(m.law_path.read_text())["bodies"][1:]:
        if bd["jtype"] == "hinge": q[bd["qadr"]] = rng.uniform(-0.3, 0.3)
    qs.append(q)
q64 = torch.tensor(np.stack(qs), dtype=torch.float64)
L64, R64 = dn.transmission(m, q64)
Ls, Rs = dn.transmission(m, q64, sparse=True)
L32, R32 = dn.transmission(m, q64.float())
mjm = mujoco.MjModel.from_xml_path({str(b['xml'])!r})
mjd = mujoco.MjData(mjm)
wl64, wr64, wl32, wr32 = 0.0, 0.0, 0.0, 0.0
for i in range(4):
    mjd.qpos[:] = qs[i]
    mujoco.mj_kinematics(mjm, mjd); mujoco.mj_comPos(mjm, mjd); mujoco.mj_tendon(mjm, mjd); mujoco.mj_transmission(mjm, mjd)
    Rm = np.zeros((m.nmus, m.nv), np.float64)
    mujoco.mju_sparse2dense(Rm, mjd.actuator_moment, mjd.moment_rownnz, mjd.moment_rowadr, mjd.moment_colind)
    wl64 = max(wl64, float(np.max(np.abs(L64[i].numpy() - mjd.actuator_length))))
    wr64 = max(wr64, float(np.max(np.abs(R64[i].numpy() - Rm))))
    wl32 = max(wl32, float(np.max(np.abs(L32[i].double().numpy() - mjd.actuator_length))))
    wr32 = max(wr32, float(np.max(np.abs(R32[i].double().numpy() - Rm))))
    Ru = np.zeros((m.nmus, m.nv), np.float64)
    mujoco.mju_sparse2dense(Ru, Rs[i].numpy(), m.moment_rownnz, m.moment_rowadr, m.moment_colind)
    assert np.array_equal(Ru, R64[i].numpy())
assert torch.equal(L64, Ls)
print("RESULT " + json.dumps(dict(quats=list(B.QUATS), nrom=len(m.roms), tol_inf=math.isinf(m.rom_tolerance),
                                 wl64=wl64, wr64=wr64, wl32=wl32, wr32=wr32)))
"""
        res = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
        print(f"[tx+body] {key}: quats={res['quats']} wl64={res['wl64']:.2e} wr64={res['wr64']:.2e} wl32={res['wl32']:.2e} wr32={res['wr32']:.2e}")
        assert res["quats"] == want_quats
        assert res["nrom"] == len(L["passive"]["ball_rom"])
        assert res["tol_inf"] == (len(L["passive"]["ball_rom"]) == 0)
        assert res["wl64"] < 1e-13 and res["wr64"] < 1e-13 and res["wl32"] < 1e-5 and res["wr32"] < 1e-5

    # 4. LiveSim14 on 0-ball and 3-ball bodies (in subprocess to isolate DN_CPU_NO_VARINIT on GCC < 12)
    for key in ("b0_r0", "b3_r3"):
        b = bodies[key]
        L = b["law_dict"]
        q_init, _, _, _ = _sample_state(L, seed=950)
        want_quats = [3] + [bd["qadr"] for bd in L["bodies"][1:] if bd["jtype"] == "ball"]
        code = f"""
import json, numpy as np
from diffneusim import options
if {NO_VARINIT!r}:
    options.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_model
assert LiveSim14.accepts({str(b['body_dir'])!r}) and LiveSim14.available({str(b['body_dir'])!r})
jm = read_model({str(b['model'])!r})
sim = LiveSim14({str(b['body_dir'])!r}, jm, np.array({q_init.tolist()!r}, dtype=np.float64))
for _ in range(5):
    sim.step(sim.fixed_dt)
print("RESULT " + json.dumps(dict(quats=list(sim._quats), finite=sim.finite())))
"""
        res = json.loads(_run_py(code, cache_dir=cache).split("RESULT ", 1)[1])
        assert res["quats"] == want_quats and res["finite"] is True, (key, res)


def test_nvcc_device_compile_0_and_3_balls(bodies, tmp_path):
    """Verify CUDA device compilation (nvcc -c, no GPU execution) for 0-ball and 3-ball headers
    including body14.cuh, kp14.cuh, l2x14.cuh, l3.cuh, adj14.cuh, and x14_engine_kernels.cuh."""
    from concurrent.futures import ThreadPoolExecutor
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if pathlib.Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if nvcc is None:
        pytest.skip("nvcc not available")
    jobs = [("b0_r0", False), ("b0_r0", True), ("b3_r2", True), ("b3_r3", False), ("b3_r3", True), ("b8_r4", False), ("b8_r4", True)]
    hdrs = {k: gen_body.ensure_headers(bodies[k]["law"], bodies[k]["case"], bodies[k]["model"]) for k, _ in jobs}

    def compile_one(item):
        key, refsafe = item
        hdr = hdrs[key]
        cu = tmp_path / f"check_{key}_{int(refsafe)}.cu"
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
        obj = tmp_path / f"check_{key}_{int(refsafe)}.o"
        cmd = [
            nvcc, "-c", "-O0", "-std=c++17", "-arch=sm_89",
            f'-DD16_BODY_HEADER="soft/gpu/generated/{hdr["body"].name}"',
            *(["-DD16_ROM_KNEE_REFSAFE"] if refsafe else []),
            "-I", str(hdr["header_root"]),
            "-I", str(PKG / "core"),
            "-I", str(PKG / "core" / "include"),
            "-I", str(PKG / "core" / "soft" / "gpu"),
            str(cu), "-o", str(obj),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return key, refsafe, r.returncode, r.stdout, r.stderr

    with ThreadPoolExecutor(max_workers=4) as ex:
        for key, refsafe, rc, out, err in ex.map(compile_one, jobs):
            assert rc == 0, f"nvcc failed on {key} (refsafe={refsafe}):\n{out}{err}"


def test_gen14_ball_table_refusals_and_multi_ball(bodies, tmp_path):
    """Exercise gen14.x14_header ball/ROM validation assertions, 19-ball Phase-A generation, and >31 refusals."""
    import copy

    def _run_hdr(law_dict, name):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(law_dict))
        dst, _ = gen14.x14_header(p, out_dir=tmp_path)
        return dst.read_text()

    # Start from the compiled 3-ball 2-ROM law and mutate copies to test each refusal.
    base = copy.deepcopy(bodies["b3_r2"]["law_dict"])

    # 1. Duplicate ball joint qadr/dadr.
    dup_ball = copy.deepcopy(base)
    ball_bodies = [b for b in dup_ball["bodies"][1:] if b["jtype"] == "ball"]
    ball_bodies[1]["qadr"] = ball_bodies[0]["qadr"]
    with pytest.raises(AssertionError, match="duplicate ball joint addresses"):
        _run_hdr(dup_ball, "dup_ball")

    # 2. ROM entry whose (qadr, dadr) matches no ball joint.
    bad_addr = copy.deepcopy(base)
    bad_addr["passive"]["ball_rom"][0]["qadr"] = 999
    with pytest.raises(AssertionError, match="does not match any ball joint"):
        _run_hdr(bad_addr, "bad_addr")

    # 3. ROM entry whose body index disagrees with the matched ball body.
    bad_body = copy.deepcopy(base)
    bad_body["passive"]["ball_rom"][0]["body"] = 1
    with pytest.raises(AssertionError, match="does not match ball body"):
        _run_hdr(bad_body, "bad_body")

    # 4. Duplicate ROM entries on the same ball joint.
    dup_rom = copy.deepcopy(base)
    dup_rom["passive"]["ball_rom"].append(copy.deepcopy(dup_rom["passive"]["ball_rom"][0]))
    with pytest.raises(AssertionError, match="duplicate ball_rom entries"):
        _run_hdr(dup_rom, "dup_rom")

    # 5. Synthetic Phase-A 19-ball law (nv = 63 <= 64) generates cleanly; 32 balls and 32 ROMs are refused.
    def _make_nball_law(nball, nrom):
        nq, nv = 7 + 4 * nball, 6 + 3 * nball
        bds = [
            {"name": "world", "parent": -1, "jtype": "world", "qadr": -1, "dadr": -1, "mass": 0.0,
             "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "ipos": [0.0, 0.0, 0.0],
             "iquat": [1.0, 0.0, 0.0, 0.0], "inertia_principal": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0]},
            {"name": "root", "parent": 0, "jtype": "free", "qadr": 0, "dadr": 0, "mass": 10.0,
             "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "ipos": [0.0, 0.0, 0.0],
             "iquat": [1.0, 0.0, 0.0, 0.0], "inertia_principal": [0.2, 0.2, 0.2], "axis": [0.0, 0.0, 1.0]},
        ]
        roms = []
        for k in range(nball):
            qa, da = 7 + 4 * k, 6 + 3 * k
            bds.append({
                "name": f"b{k}", "parent": 1 + k, "jtype": "ball", "qadr": qa, "dadr": da, "mass": 1.0,
                "pos": [0.0, 0.0, -0.1], "quat": [1.0, 0.0, 0.0, 0.0], "ipos": [0.0, 0.0, -0.05],
                "iquat": [1.0, 0.0, 0.0, 0.0], "inertia_principal": [0.01, 0.01, 0.01], "axis": [0.0, 0.0, 1.0],
            })
            if k < nrom:
                roms.append({
                    "body": 2 + k, "qadr": qa, "dadr": da, "order": "zxy",
                    "range": [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]],
                    "d_lim": [0.5, 0.5, 0.5], "exp_a": 1.0, "exp_w": 0.08, "beta": 0.01,
                })
        return {
            "source": {"fused_tag": f"synth{nball:02d}b{nrom:02d}r0000"},
            "nq": nq, "nv": nv, "ne": nv,
            "bodies": bds,
            "armature": [0.0] * nv,
            "dof_invweight0": [1.0] * nv,
            "body_invweight0": [[0.0, 0.0]] + [[0.1, 1.0]] * (1 + nball),
            "limits": [],
            "passive": {"damping": [0.0] * nv, "coord_springs": [], "ball_rom": roms},
            "opt": {"gravity": [0.0, 0.0, -9.81], "timestep": 0.002, "nsub": 5, "iterations": 6, "ls_iterations": 8,
                    "tolerance": 1e-12, "ls_tolerance": 0.01, "impratio": 1.0, "cone": "pyramidal",
                    "integrator": "euler", "eulerdamp": False},
            "geoms": [], "pairs": [],
        }

    # Check 19 balls / 19 ROMs (Phase A, nv = 63) succeeds and emits NBALL = 19, NROM = 19.
    txt19 = _run_hdr(_make_nball_law(19, 19), "b19_r19")
    assert "#define D16_BODY_BALLS" in txt19
    assert "constexpr int NBALL = 19;" in txt19
    assert "NROM = 19" in txt19

    # Check 32 balls is refused by gen14.
    with pytest.raises(AssertionError, match="at most 31"):
        _run_hdr(_make_nball_law(32, 0), "b32_r0")

    # Check 32 ROMs is refused by gen14.
    law_32r = _make_nball_law(19, 19)
    while len(law_32r["passive"]["ball_rom"]) < 32:
        law_32r["passive"]["ball_rom"].append(copy.deepcopy(law_32r["passive"]["ball_rom"][0]))
    with pytest.raises(AssertionError, match="ball_rom entries"):
        _run_hdr(law_32r, "b19_r32")
