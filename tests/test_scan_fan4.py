"""CPU tests for the tree scan's 4-wide and 8-wide gather (D16_BODY_FAN4, D16_BODY_FAN8) and the taped forward's clamp words of a body
without joint limits (D16_BODY_NLIM0).

Synthetic bodies (a free pelvis, a spine, then limbs under the spine) cover the fan-in of the gather at its legacy 2, then 3, 4 and 6, and
a body with no joint limit, with and without the wider (more than 32 dofs) record:
  f2   2 legs under the spine           (legacy gather, no marker)
  f3   2 legs and 1 arm                 (D16_BODY_FAN4)
  f4   2 legs and 2 arms                (D16_BODY_FAN4)
  f6   2 legs and 4 arms                (D16_BODY_FAN4 and D16_BODY_FAN8: descendant words of 8 bytes)
  n0   2 legs, no joint limit           (D16_BODY_NLIM0)
  n0w  2 legs and 2 arms, no joint limit, 33 dofs (both markers, the record's two clamp words both written)

Covers:
  1. The generator: each marker is written iff the body needs it (nothing for a body of fan 2 with limits), x14_header(fan4=True)
     writes the fan marker and nothing else, a fan of 9 is refused.
  2. fan4=True against the legacy gather on a body of fan 2: the CPU engine (f32 and f64) and the host adjoint agree bit for bit.
  3. Forward (the taped rigid substep) and adjoint (shell14_adj.h through tests/data/fan4_adj_shim.cpp) against Soft14 (law14.h,
     s14_substep_vjp) and central finite differences in tangent coordinates; the multi-step CPU engine in f32 against f64.
  4. The taped forward writes both clamp words of a body without limits (the record is filled with 0xDEADBEEF first).
  5. Planted-bug controls: X14ADJ_PLANT 94 (the 4-wide gather reads three slots, the 8-wide five) fails the adjoint check, 99 (a clamp word is not
     written) and a header without the NLIM0 marker fail the clamp check; the unplanted builds pass the same checks.
  6. nvcc -c device compilation (float and double) of the kernels on a fan 3, a fan 4, a fan 6 and the no-limit bodies.

    python -m pytest tests/test_scan_fan4.py -s
"""
import copy
import ctypes
import json
import math
import os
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

from diffneusim import _cache  # noqa: E402
from diffneusim.engine import build_tag as BT  # noqa: E402
from diffneusim.engine import cpu_lib, gen14, gen_body  # noqa: E402
from diffneusim.model import mjcf  # noqa: E402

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

KFLAG_ERR = 1 | 4 | 32 | 64   # l3.cuh: overflow, cap, rank loss, hand order (bit 2 = kFlagWarm is normal)
FAN4_MARK = "#ifndef D16_BODY_FAN4\n#define D16_BODY_FAN4\n#endif\n"
FAN8_MARK = "#ifndef D16_BODY_FAN8\n#define D16_BODY_FAN8\n#endif\n"
NLIM0_MARK = "#ifndef D16_BODY_NLIM0\n#define D16_BODY_NLIM0\n#endif\n"
ADJ_VS_SOFT14 = 1e-11   # the host adjoint against Soft14's reverse, relative (floored at 1)
ADJ_VS_FD = 1e-5

# the wide body: 33 dofs need 64 scan bodies (scan14.h: the 33 to 37 dof shape), 41 of them hinges coupled to a master
NSLAVE = 41
# name: (arms, limited, wide)
BODIES = {
    "f2": (0, True, False),
    "f3": (1, True, False),
    "f4": (2, True, False),
    "f6": (4, True, False),
    "n0": (0, False, False),
    "n0w": (2, False, True),
}


def _no_varinit():
    cxx = os.environ.get("CXX", "c++")
    r = subprocess.run([cxx, "-x", "c++", "-ftrivial-auto-var-init=pattern", "-fsyntax-only", "-"],
                       input="int main() { return 0; }\n", text=True, capture_output=True)
    return r.returncode != 0


NO_VARINIT = _no_varinit()


def _build_body(dst, name, arms, limited, wide):
    """Compile a synthetic muscled body: pelvis (free) -> spine -> 2 legs (ball hip, hinge knee) and `arms` arms (hinge shoulder and
    elbow), every limb a child of the spine (a gather round's fan is 2 + arms). limited: the hinges carry joint limits. wide: more than
    32 dofs (the chain of extra hinge bodies at the spine, the ankles and the wrists)."""
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    def rng(lo, hi):
        return f' range="{lo} {hi}"' if limited else ""

    def chain(prefix, n, axes, at, tail=""):   # n nested single-hinge bodies of negligible inertia, then tail
        if n == 0:
            return tail
        j = (f'<joint name="{prefix}{n}" type="hinge" axis="{axes[n % 3]}" armature="0.002" damping="0.05"/>'
             f'<inertial pos="0 0 -0.02" mass="0.1" diaginertia="0.0005 0.0005 0.0005"/>')
        return f'<body name="{prefix}b{n}" pos="{at}">{j}{chain(prefix, n - 1, axes, "0 0 -0.04", tail)}</body>'

    axes = ["1 0 0", "0 1 0", "0 0 1"]
    eqs = []

    def slaves(n, master):   # n nested hinge bodies without a dof of their own: each one a linear coupling of the master hinge
        if n == 0:
            return ""
        eqs.append(f'<joint joint1="slj{n}" joint2="{master}" polycoef="0 0.05 0 0 0"/>')
        return (f'<body name="slb{n}" pos="0 0 -0.005"><joint name="slj{n}" type="hinge" axis="0 1 0" armature="0.001"/>'
                f'<inertial pos="0 0 0" mass="0.05" diaginertia="0.001 0.001 0.001"/>{slaves(n - 1, master)}</body>')

    legs, sites, tendons, actuators, ext_mus = [], [], [], [], []
    for s, y in (("r", -0.1), ("l", 0.1)):
        legs.append(
            f'<body name="thigh_{s}" pos="0 {y} -0.15">'
            f'<joint name="hip_{s}" type="ball" armature="0.01" damping="0.15"/>'
            f'<inertial pos="0 0 -0.15" mass="3" diaginertia="0.05 0.05 0.01"/>'
            f'<site name="th_{s}_a" pos="-0.02 {0.03 * (-1 if s == "r" else 1)} -0.12"/>'
            f'<body name="shank_{s}" pos="0 0 -0.32">'
            f'<joint name="knee_{s}" type="hinge" axis="0 1 0"{rng(-2.0, 0.05)} armature="0.01" damping="0.1"/>'
            f'<inertial pos="0 0 -0.15" mass="2" diaginertia="0.03 0.03 0.004"/>'
            f'<geom name="foot_{s}" type="sphere" pos="0 0 -0.30" size="0.04"/>'
            f'{chain(f"ank_{s}", 3 if wide else 0, axes, "0 0 -0.3")}'
            f'</body></body>')
    for k, (s, y) in enumerate((("r", -0.15), ("l", 0.15), ("r2", -0.25), ("l2", 0.25))[:arms]):
        legs.append(
            f'<body name="arm_{s}" pos="0 {y} 0.1">'
            f'<joint name="shoulder_{s}" type="hinge" axis="1 0 0"{rng(-1.2, 1.2)} armature="0.005" damping="0.1"/>'
            f'<inertial pos="0 0 -0.15" mass="1.5" diaginertia="0.02 0.02 0.003"/>'
            f'<site name="arm_{s}_a" pos="0 {0.02 * (-1 if s == "r" else 1)} -0.1"/>'
            f'<body name="fore_{s}" pos="0 0 -0.3">'
            f'<joint name="elbow_{s}" type="hinge" axis="0 1 0"{rng(0.0, 2.0)} armature="0.005" damping="0.1"/>'
            f'<inertial pos="0 0 -0.15" mass="1" diaginertia="0.01 0.01 0.002"/>'
            f'<geom name="hand_{s}" type="sphere" pos="0 0 -0.3" size="0.03"/>'
            f'{chain(f"wr_{s}", 3 if wide else 0, axes, "0 0 -0.3", slaves(NSLAVE, "elbow_r") if wide and s == "r" else "")}'
            f'</body></body>')

    def add_muscle(mname, site_list, fmax, lopt, lslack):
        tendons.append(f'    <spatial name="t_{mname}">' + "".join(f'<site site="{x}"/>' for x in site_list) + "</spatial>")
        actuators.append(
            f'    <general name="{mname}" tendon="t_{mname}" dyntype="muscle" gaintype="muscle" biastype="muscle" '
            f'dynprm="0.01 0.04 0.1" gainprm="0.75 1.05 {fmax!r} 200 0.5 1.6 1.5 1.3 1.2" '
            f'biasprm="0.75 1.05 {fmax!r} 200 0.5 1.6 1.5 1.3 1.2" actearly="true" lengthrange="0.01 2"/>')
        ext_mus.append(f"[actuator.{mname}]\noptimal_fiber_length = {lopt!r}\ntendon_slack_length = {lslack!r}\n"
                       f"pennation_angle_at_optimal = 0.2\nmax_contraction_velocity = 10.0\nfiber_damping = 0.1\n"
                       f'ignore_tendon_compliance = false\ncurves = "opensim_damped"\n')

    add_muscle("m_hip_r", ["pel_a", "th_r_a"], 800.0, 0.12, 0.10)
    add_muscle("m_hip_l", ["pel_c", "th_l_a"], 800.0, 0.12, 0.10)
    if arms:
        add_muscle("m_arm_r", ["sp_a", "arm_r_a"], 400.0, 0.10, 0.09)
    xml = (
        f'<mujoco model="{name}">\n'
        f'  <compiler angle="radian" autolimits="true"/>\n'
        f'  <option timestep="0.002"><flag eulerdamp="disable"/></option>\n'
        f"  <worldbody>\n"
        f'    <geom name="floor" type="plane" size="0 0 0.1"/>\n'
        f'    <body name="pelvis" pos="0 0 1.0">\n'
        f"      <freejoint/>\n"
        f'      <inertial pos="0 0 0" mass="8" diaginertia="0.1 0.08 0.09"/>\n'
        f'      <site name="pel_a" pos="-0.06 -0.08 0.04"/><site name="pel_c" pos="-0.06 0.08 0.04"/>\n'
        + ("".join(f'<body name="sx{i}" pos="0 0 0.02"><joint name="spx{i}" type="hinge" axis="{axes[i]}" armature="0.01" damping="0.1"/>'
                   f'<inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>' for i in (0, 2)) if wide else "")
        + f'      <body name="spine" pos="0 0 0.1">\n'
        f'        <joint name="spine_y" type="hinge" axis="0 1 0"{rng(-0.6, 0.6)} armature="0.02" damping="0.2"/>\n'
        f'        <inertial pos="0 0 0.1" mass="6" diaginertia="0.1 0.1 0.04"/>\n'
        f'        <site name="sp_a" pos="-0.05 0 0.1"/>\n'
        f"        {''.join(legs)}\n"
        f"      </body>\n"
        + ("</body></body>" if wide else "")
        + "    </body>\n  </worldbody>\n" + (f"  <equality>{''.join(eqs)}</equality>\n" if eqs else "") + "  <tendon>\n" + "\n".join(tendons) + "\n  </tendon>\n  <actuator>\n"
        + "\n".join(actuators) + "\n  </actuator>\n</mujoco>\n")
    xml_path = dst / f"{name}.xml"
    xml_path.write_bytes(xml.encode("utf-8"))
    springs = "".join(
        f'[joint.{n}.range_spring]\norder = "zxy"\nrange = [[-0.5, 2.0], [-0.8, 0.5], [-0.7, 0.7]]\nexp_a = 0.5\nexp_w = 0.06\n'
        f"d_lim = [3.0, 3.0, 0.4]\nbeta = 0.005\n\n" for n in ("hip_r", "hip_l"))
    ext_path = dst / f"{name}.ext.toml"
    ext_path.write_bytes((springs + "\n".join(ext_mus) + "\n" + MILLARD).encode("utf-8"))
    out = mjcf.compile(xml_path, dst / "compiled", nsub=5, name=name, extension=ext_path)
    out["xml"] = xml_path
    return out


class _Soft14Ref:
    """Direct ctypes wrapper around bindings/soft14_capi.cpp for any law dict."""
    _LIB = None

    @classmethod
    def _lib(cls):
        if cls._LIB is None:
            src = ([PKG / "bindings" / "soft14_capi.cpp"]
                   + sorted((PKG / "core" / "soft" / "x14").glob("*.h"))
                   + sorted((PKG / "core" / "soft").glob("*.h")))
            so = _cache.build_lib(
                "build-soft-test", "libsoft14_fan4.so", src,
                ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread"]
                + ["-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"), str(src[0])])
            lib = ctypes.CDLL(str(so))
            lib.s14_new.restype = ctypes.c_void_p
            cls._LIB = lib
        return cls._LIB

    def __init__(self, law_dict):
        self.lib = self._lib()
        L = law_dict
        JT = {"world": -1, "free": 0, "ball": 1, "hinge": 3}
        D = ctypes.POINTER(ctypes.c_double)
        I = ctypes.POINTER(ctypes.c_int)
        p = lambda a: a.ctypes.data_as(D if a.dtype == np.float64 else I)  # noqa: E731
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
    """adj14.cuh's TL14 block verbatim (the record's layout), as core/cpu_engine/build.sh extracts it."""
    lines = (PKG / "core" / "soft" / "gpu" / "adj14.cuh").read_text().splitlines()
    s = next(i for i, ln in enumerate(lines) if ln.startswith("namespace d16::adj14 {"))
    e = next(i for i in range(s + 1, len(lines)) if lines[i].startswith("#endif"))
    text = "\n".join(lines[s:e + 1] + ["}  // namespace d16::adj14"]) + "\n"
    (pathlib.Path(out_dir) / "adj14_tl14.inc").write_bytes(text.encode("utf-8"))


def _build_adj_shim(hdr, extra_flags=()):
    """Compile tests/data/fan4_adj_shim.cpp for the cached headers hdr (extra_flags: the planted-bug builds' -DX14ADJ_PLANT=...)."""
    cxx = os.environ.get("CXX", "c++")
    hroot = pathlib.Path(hdr["header_root"]).resolve()
    bname = hdr["body"].name
    flags = ["-std=c++17", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", f'-DD16_BODY_HEADER="soft/gpu/generated/{bname}"', *extra_flags]
    src = ROOT / "tests" / "data" / "fan4_adj_shim.cpp"
    base = [src, PKG / "core" / "cpu_engine" / "fiber" / "cuda_runtime.h", PKG / "core" / "soft" / "gpu" / "adj14.cuh"]
    tag = BT.tag(PKG, base, flags + _cache.compiler(cxx), extra_headers=hdr["headers"], include_dirs=(hroot,))
    out = _cache.root() / "fan4_adj_shim" / tag
    so = out / f"libadj_shim_{hdr['tag']}.so"
    if not so.exists():
        out.mkdir(parents=True, exist_ok=True)
        _extract_adj14_tl14(out)
        cmd = ([cxx] + flags
               + ["-I", str(PKG / "core" / "cpu_engine" / "fiber"), "-I", str(out), "-I", str(hroot),
                  "-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"), "-I", str(PKG / "core" / "soft" / "gpu"), str(src)])
        tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
        r = subprocess.run(cmd + ["-o", str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, f"fan4_adj_shim build failed:\n{r.stdout}{r.stderr}"
        os.replace(tmp, so)
    return ctypes.CDLL(str(so))


def _P(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _PI(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _info(shim):
    o = np.zeros(8, np.int32)
    shim.adj_shim_info(_PI(o))
    return dict(nq=int(o[0]), nv=int(o[1]), nb=int(o[2]), nlim=int(o[3]), fan4=bool(o[4]), nlim0=bool(o[5]), plant=int(o[6]), fan=int(o[7]))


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
    """The tangent vector delta in R^3 with q1 = q0 * exp(delta) (the body-frame chart)."""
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
    """q moved by the tangent vector delta [nv]: the root and every ball by the body-frame exponential, hinges additively."""
    qp = q.copy()
    qp[0:3] += delta[0:3]
    qp[3:7] = _qmul(q[3:7], _qexp(delta[3:6]))
    qp[3:7] /= np.linalg.norm(qp[3:7])
    for b in law_dict["bodies"][1:]:
        if b["jtype"] == "ball":
            qa, da = b["qadr"], b["dadr"]
            qp[qa:qa + 4] = _qmul(q[qa:qa + 4], _qexp(delta[da:da + 3]))
            qp[qa:qa + 4] /= np.linalg.norm(qp[qa:qa + 4])
        elif b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:   # a coupled hinge has no coordinate of its own
            qp[b["qadr"]] += delta[b["dadr"]]
    return qp


def _diff_q_tangent(law_dict, q_minus, q_plus):
    """(q_plus - q_minus) in the body-frame chart [nv]."""
    out = np.zeros(law_dict["nv"], dtype=np.float64)
    out[0:3] = q_plus[0:3] - q_minus[0:3]
    out[3:6] = _qlog_rel(q_minus[3:7], q_plus[3:7])
    for b in law_dict["bodies"][1:]:
        if b["jtype"] == "ball":
            qa, da = b["qadr"], b["dadr"]
            out[da:da + 3] = _qlog_rel(q_minus[qa:qa + 4], q_plus[qa:qa + 4])
        elif b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:
            out[b["dadr"]] = q_plus[b["qadr"]] - q_minus[b["qadr"]]
    return out


def _sample_state(law_dict, seed, *, low_z=False, past_limit=False):
    """A deterministic non-trivial state (q, v, warm, tau) with unit quaternions; past_limit puts the first limited joint past its
    upper bound (an active limit row)."""
    rng = np.random.default_rng(seed)
    nq, nv = law_dict["nq"], law_dict["nv"]
    q = np.zeros(nq, dtype=np.float64)
    q[0:3] = [0.05, -0.04, 0.45 if low_z else 1.25]
    q[3:7] = _qexp(rng.uniform(-0.25, 0.25, size=3))
    lim = {l["qadr"]: l for l in law_dict["limits"]}
    for b in law_dict["bodies"][1:]:
        if b["jtype"] == "ball":
            qa = b["qadr"]
            q[qa:qa + 4] = _qexp(rng.uniform(-0.3, 0.3, size=3))
        elif b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:
            l = lim.get(b["qadr"])
            lo, hi = (l["range"][0] / l["coef"], l["range"][1] / l["coef"]) if l else (-0.4, 0.4)
            q[b["qadr"]] = rng.uniform(min(lo, hi) + 0.15, max(lo, hi) - 0.15)
    if past_limit:
        assert law_dict["limits"], "past_limit needs a limited body"
        l = law_dict["limits"][0]
        q[l["qadr"]] = (l["range"][1] + 0.03) / l["coef"]
    v = rng.uniform(-1.5, 1.5, size=nv)
    warm = rng.uniform(-0.5, 0.5, size=nv)
    tau = rng.uniform(-12.0, 12.0, size=nv)
    return q, v, warm, tau


def _run_py(code, *, cache_dir=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    if cache_dir is not None:
        env["XDG_CACHE_HOME"] = str(cache_dir)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def bodies(tmp_path_factory):
    pytest.importorskip("mujoco")                    # the bodies are compiled from MJCF
    base = tmp_path_factory.mktemp("fan4_bodies")
    return {k: _build_body(base / k, k, *spec) for k, spec in BODIES.items()}


def _hdr(bodies, key, **kw):
    b = bodies[key]
    return gen_body.ensure_headers(b["law"], b["case"], b["model"], **kw)


def _fan_of(law):
    """the most descendants one body has at one gather round (gen14.py's count)"""
    B = law["bodies"]
    nb = len(B)
    depth = [0] * nb
    for i in range(1, nb):
        depth[i] = depth[B[i]["parent"]] + 1
    nlev = max(depth)
    knr = next(r for r in range(16) if (1 << r) > nlev)

    def anc2(r, c):
        x = c
        for _ in range(1 << r):
            if x < 1:
                break
            x = B[x]["parent"] if x >= 2 else -1
        return x if x >= 1 else -1

    return max(sum(anc2(r, c) == b for c in range(2, nb)) for r in range(knr) for b in range(2, nb))


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the generator

def test_marker_emission_rules(bodies, tmp_path):
    """each marker is written iff the body needs it; fan4=True writes the fan marker alone; a fan of 9 is refused."""
    want = {"f2": (2, False, False), "f3": (3, True, False), "f4": (4, True, False), "f6": (6, True, False), "n0": (2, False, True), "n0w": (4, True, True)}
    for key, (fan, has_fan4, has_nlim0) in want.items():
        L = bodies[key]["law_dict"]
        assert _fan_of(L) == fan, (key, _fan_of(L))
        x14 = _hdr(bodies, key)["x14"].read_text()
        assert (FAN4_MARK in x14) == has_fan4 and x14.count("D16_BODY_FAN4") == (2 if has_fan4 else 0), key
        assert (FAN8_MARK in x14) == (fan > 4) and x14.count("D16_BODY_FAN8") == (2 if fan > 4 else 0), key
        assert (NLIM0_MARK in x14) == has_nlim0 and x14.count("D16_BODY_NLIM0") == (2 if has_nlim0 else 0), key
        assert (len(L["limits"]) == 0) == has_nlim0, key
        assert f"NLIM = {len(L['limits'])}," in x14, key
        # the markers sit after the stamp and before the namespace
        for mark in (FAN4_MARK, NLIM0_MARK):
            if mark in x14:
                assert x14.index("do not edit.") < x14.index(mark) < x14.index("namespace d16"), key
        print(f"[emit] {key}: fan {fan}, FAN4 {has_fan4}, NLIM0 {has_nlim0}")
    # fan4=True: the legacy body's header plus the fan marker, byte for byte
    leg = _hdr(bodies, "f2")["x14"].read_text()
    forced = _hdr(bodies, "f2", fan4=True)["x14"].read_text()
    assert forced.replace(FAN4_MARK, "", 1) == leg and FAN4_MARK in forced and forced != leg
    leg0 = _hdr(bodies, "n0")["x14"].read_text()
    forced0 = _hdr(bodies, "n0", fan4=True)["x14"].read_text()
    assert forced0.replace(FAN4_MARK, "", 1) == leg0 and NLIM0_MARK in forced0
    # the generator itself: x14_header(fan4=...) writes the same bytes the cache holds
    b = bodies["f2"]
    d = tmp_path / "gen"
    d.mkdir()
    dst, _ = gen14.x14_header(b["law"], d, fan4=True)
    assert dst.read_text() == forced
    # a fan of 9 is refused with its location: three more children under the spine (the knees and an elbow move up to it)
    L = copy.deepcopy(bodies["f6"]["law_dict"])
    spine = next(i for i, bd in enumerate(L["bodies"]) if bd["name"].startswith("spine"))
    for name in ("shank_r", "shank_l", "fore_r"):
        k = next(i for i, bd in enumerate(L["bodies"]) if bd["name"].startswith(name))
        assert L["bodies"][k]["parent"] != spine and k > spine
        L["bodies"][k]["parent"] = spine
    law9 = tmp_path / "fan9_law.json"
    law9.write_text(json.dumps(L))
    with pytest.raises(AssertionError, match=r"holds 8 descendants \(D16_BODY_FAN8\): round 0, body \d+ \(spine.*\) has 9"):
        gen14.x14_header(law9, d)
    with pytest.raises(AssertionError, match="holds 8 descendants"):
        gen14.x14_header(law9, d, fan4=True)
    # phase B refusals (gen14.py): D16_BODY_FAN4 and NLIM == 0 are unsupported for NV > 64
    from diffneusim.model import body_info, shipped_law
    pb_law = shipped_law(body_info("M416C-SRC")["tag"])
    L_pb = json.loads(pb_law.read_text())
    assert L_pb["nv"] > 64 and L_pb["limits"]
    with pytest.raises(AssertionError, match="D16_BODY_FAN4 is for a body below phase B"):
        gen14.x14_header(pb_law, d, fan4=True)
    L_pb0 = copy.deepcopy(L_pb)
    L_pb0["limits"] = []
    law_pb0 = tmp_path / "pb_nlim0_law.json"
    law_pb0.write_text(json.dumps(L_pb0))
    with pytest.raises(AssertionError, match=r"phase B body \(NV > 64\) with no joint limit"):
        gen14.x14_header(law_pb0, d)


def test_check_kernels_x14_header_only(bodies):
    """mjcf.check_kernels compiles the kernel headers against the x14 header alone (D16_BODY_FAN4 and D16_BODY_NLIM0 live there)."""
    for key in ("f4", "f6", "n0", "n0w"):
        mjcf.check_kernels(bodies[key]["law"])


def _expected_desc_table(L, knr, nsd, fan):
    """Expected [knr, nsd, 32] packed descendant words and [4] root children matching scan14.h t14_desc_table."""
    B = L["bodies"]
    nb = len(B)

    def anc2(r, c):
        x = c
        for _ in range(1 << r):
            if x < 1:
                break
            x = B[x]["parent"] if x >= 2 else -1
        return x if x >= 1 else -1

    word = np.int64 if fan > 4 else np.int32   # a signed byte per descendant
    bits = 8 * word().itemsize
    dtab = np.empty((knr, nsd, 32), dtype=word)
    for r in range(knr):
        for sl in range(nsd):
            for l in range(32):
                b = 2 + l + 32 * sl
                desc = [c for c in range(2, nb) if anc2(r, c) == b]
                assert len(desc) <= fan, (r, b, desc)
                pk = 2 ** bits - 1
                for j, c in enumerate(desc):
                    pk = (pk & ~(0xFF << (8 * j))) | (c << (8 * j))
                dtab[r, sl, l] = pk - (2 ** bits if pk >= 2 ** (bits - 1) else 0)
    kids = [c for c in range(2, nb) if B[c]["parent"] == 1]
    assert len(kids) <= 4, kids
    kids_arr = np.array(kids + [-1] * (4 - len(kids)), dtype=np.int32)
    return dtab, kids_arr


def _read_desc_table(shim):
    meta = np.zeros(2, np.int32)
    shim.adj_shim_desc_table(_PI(meta), None, None)
    knr, nsd = int(meta[0]), int(meta[1])
    dtab = np.zeros((knr, nsd, 32), np.int64 if _info(shim)["fan"] > 4 else np.int32)
    kids = np.zeros(4, np.int32)
    shim.adj_shim_desc_table(_PI(meta), dtab.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _PI(kids))
    return knr, nsd, dtab, kids


def test_desc_table_host_matches_tree(bodies):
    """A::t14_desc_table (built without -DNDEBUG) asserts fan bounds and packs every descendant word and root child as expected."""
    tables = {}
    for key in list(BODIES):
        L = bodies[key]["law_dict"]
        shim = _build_adj_shim(_hdr(bodies, key))
        info = _info(shim)
        knr, nsd, dtab, kids = _read_desc_table(shim)
        assert nsd == (1 if L["nv"] <= 32 else 2), (key, nsd, L["nv"])
        exp_dtab, exp_kids = _expected_desc_table(L, knr, nsd, info["fan"])
        assert np.array_equal(dtab, exp_dtab), key
        assert np.array_equal(kids, exp_kids), key
        raw_bytes = dtab.view(np.uint8).reshape(knr, nsd, 32, dtab.itemsize)
        assert dtab.itemsize == (8 if key == "f6" else 4), key
        if key == "f6":
            assert bool((raw_bytes[..., 5] != 0xFF).any()) and bool((raw_bytes[..., 6:] == 0xFF).all()), f"{key}: six packed slots"
        if key in ("f3", "f4", "n0w"):
            assert bool((raw_bytes[..., 2] != 0xFF).any()), f"{key}: third packed slot unused"
        if key in ("f4", "n0w"):
            assert bool((raw_bytes[..., 3] != 0xFF).any()), f"{key}: fourth packed slot unused"
        tables[key] = (dtab, kids)
    # fan4=True on f2 produces the exact same packed descendant table as legacy fan 2
    sf = _build_adj_shim(_hdr(bodies, "f2", fan4=True))
    _, _, dtab_f, kids_f = _read_desc_table(sf)
    assert np.array_equal(dtab_f, tables["f2"][0]) and np.array_equal(kids_f, tables["f2"][1])


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. fan4=True against the legacy gather, bit for bit

def test_fan4_forced_equals_legacy_on_fan2(bodies):
    b = bodies["f2"]
    L = b["law_dict"]
    hl, hf = _hdr(bodies, "f2"), _hdr(bodies, "f2", fan4=True)
    assert hl["header_root"] != hf["header_root"]
    sl, sf = _build_adj_shim(hl), _build_adj_shim(hf)
    il, if_ = _info(sl), _info(sf)
    assert (il["fan4"], il["fan"]) == (False, 2) and (if_["fan4"], if_["fan"]) == (True, 4), (il, if_)
    nv, nq = L["nv"], L["nq"]
    for s_idx, kw in enumerate((dict(), dict(low_z=True), dict(past_limit=True))):
        q, v, w, tau = _sample_state(L, seed=11 + s_idx, **kw)
        rng = np.random.default_rng(12 + s_idx)
        bq1, bv1, ba1 = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
        res = []
        for shim in (sl, sf):
            q1, v1, a1 = np.zeros(nq), np.zeros(nv), np.zeros(nv)
            qb, vb, tb, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
            shim.adj_shim_vjp(_P(q), _P(v), _P(w), _P(tau), _P(bq1), _P(bv1), _P(ba1), _P(q1), _P(v1), _P(a1), _P(qb), _P(vb), _P(tb), _PI(fl))
            assert (int(fl[0]) & KFLAG_ERR) == 0 and fl[1] == 0, fl
            res.append((q1, v1, a1, qb, vb, tb))
        for x, y in zip(*res):
            assert np.array_equal(x, y), "fan4=True diverged from the legacy gather on a body of fan 2"
    # the CPU engine, multi-step, f32 and f64 (a subprocess: the fiber library's stacks are reclaimed on exit)
    flags = ["-DD16_X14_MILLARD"]
    ll = cpu_lib.build(hl["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hl["header_root"], headers=hl["headers"])
    lf = cpu_lib.build(hf["tag"], flags=flags, no_varinit=NO_VARINIT, header_root=hf["header_root"], headers=hf["headers"])
    q, v, w, _ = _sample_state(L, seed=21)
    code = f"""
import numpy as np, torch
from diffneusim.engine import cpu14
q = np.array({q.tolist()!r}, dtype=np.float64)
v = np.array({v.tolist()!r}, dtype=np.float64)
w = np.array({w.tolist()!r}, dtype=np.float64)
for dtype in (torch.float32, torch.float64):
    el = cpu14.CpuEngine14(1, dtype, {str(b['case'])!r}, {str(ll)!r})
    ef = cpu14.CpuEngine14(1, dtype, {str(b['case'])!r}, {str(lf)!r})
    qt, vt, wt = (torch.as_tensor(x, dtype=dtype)[None] for x in (q, v, w))
    at = torch.full((1, el.E.nm), 0.2, dtype=dtype)
    lce = el.equil_lce(qt, torch.as_tensor(el.case["lopt"], dtype=dtype)[None].clone(), at, torch.ones(1, dtype=torch.bool))
    ol = dict(qpos=qt, qvel=vt, warm=wt, lce=lce, a=at)
    of = dict(ol)
    with torch.no_grad():
        for _ in range(3):
            ol = el.control_step(ol["qpos"], ol["qvel"], ol["warm"], ol["lce"], ol["a"], at)
            of = ef.control_step(of["qpos"], of["qvel"], of["warm"], of["lce"], of["a"], at)
    for k in ("qpos", "qvel", "warm", "lce", "a"):
        assert torch.equal(ol[k], of[k]), (dtype, k)
print("RESULT ok")
"""
    assert "RESULT ok" in _run_py(code)


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. forward and adjoint against Soft14 and finite differences

STATES = {
    "free": dict(),
    "contact": dict(low_z=True),
    "limit": dict(past_limit=True),
}


def _states_for(L):
    return [k for k in STATES if k != "limit" or L["limits"]]


def _check_forward(shim, L, ref, key, *, tol=1e-12):
    nv, nq = L["nv"], L["nq"]
    max_dq = max_dv = max_da = 0.0
    for s_idx, name in enumerate(_states_for(L)):
        q, v, w, tau = _sample_state(L, seed=200 + 17 * s_idx, **STATES[name])
        q1, v1, a1, fl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(3, np.int32)
        shim.adj_shim_step(_P(q), _P(v), _P(w), _P(tau), _P(q1), _P(v1), _P(a1), _PI(fl))
        assert (int(fl[0]) & KFLAG_ERR) == 0, (key, name, fl)
        rq1, rv1, ra1, _ = ref.substep(q, v, w, tau)
        max_dq = max(max_dq, float(np.max(np.abs(_diff_q_tangent(L, rq1, q1)))))
        max_dv = max(max_dv, float(np.max(np.abs(v1 - rv1)) / max(1.0, float(np.max(np.abs(rv1))))))
        max_da = max(max_da, float(np.max(np.abs(a1 - ra1)) / max(1.0, float(np.max(np.abs(ra1))))))
    print(f"[fwd-rigid] {key}: max_dq={max_dq:.3e} max_rel_dv={max_dv:.3e} max_rel_da={max_da:.3e}")
    assert max_dq < tol and max_dv < tol and max_da < tol, (key, max_dq, max_dv, max_da)


def _check_adjoint(shim, L, ref, key, *, fd=True, seed=600):
    """the host adjoint of the taped substep against Soft14's reverse (and central differences): asserts both."""
    nv, nq = L["nv"], L["nq"]
    for s_idx, name in enumerate(_states_for(L)):
        q, v, w, tau = _sample_state(L, seed=seed + 7 * s_idx, **STATES[name])
        rng = np.random.default_rng(seed + 100 + s_idx)
        bq1, bv1, ba1 = rng.normal(size=nv), rng.normal(size=nv), rng.normal(size=nv)
        q1, v1, a1 = np.zeros(nq), np.zeros(nv), np.zeros(nv)
        qb, vb, tb, fl = np.zeros(nv), np.zeros(nv), np.zeros(nv), np.zeros(6, np.int32)
        shim.adj_shim_vjp(_P(q), _P(v), _P(w), _P(tau), _P(bq1), _P(bv1), _P(ba1), _P(q1), _P(v1), _P(a1), _P(qb), _P(vb), _P(tb), _PI(fl))
        assert (int(fl[0]) & KFLAG_ERR) == 0 and fl[1] == 0, (key, name, fl)
        if name == "contact":
            assert fl[2] > 0, f"{key}: the contact state has no contact"
        if name == "limit":
            assert fl[3] > 0, f"{key}: the limit state has no active limit"
        rqb, rvb, rtb, rfl = ref.substep_vjp(q, v, w, tau, bq1, bv1, ba1)
        assert rfl[0] == 0, rfl
        eq_ref = float(np.max(np.abs(qb - rqb) / np.maximum(1.0, np.abs(rqb))))
        ev_ref = float(np.max(np.abs(vb - rvb) / np.maximum(1.0, np.abs(rvb))))
        et_ref = float(np.max(np.abs(tb - rtb) / np.maximum(1.0, np.abs(rtb))))
        msg = f"[adj] {key}/{name} (ncon {fl[2]}, nlim {fl[3]}): vs_soft14=({eq_ref:.2e}, {ev_ref:.2e}, {et_ref:.2e})"
        if fd:
            eps = 1e-5   # the Newton solve's tolerance is the difference's noise: a larger step than 1e-6 keeps it under ADJ_VS_FD

            def step_fn(qq, vv, tt):
                oq, ov, oa, ofl = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(3, np.int32)
                shim.adj_shim_step(_P(qq), _P(vv), _P(w), _P(tt), _P(oq), _P(ov), _P(oa), _PI(ofl))
                assert (int(ofl[0]) & KFLAG_ERR) == 0, ofl
                return oq, ov, oa

            def dd(plus, minus):
                (qp, vp, ap), (qm, vm, am) = plus, minus
                return (np.dot(bq1, _diff_q_tangent(L, qm, qp)) + np.dot(bv1, vp - vm) + np.dot(ba1, ap - am)) / (2.0 * eps)

            fd_q, fd_v, fd_t = np.zeros(nv), np.zeros(nv), np.zeros(nv)
            for j in range(nv):
                d = np.zeros(nv)
                d[j] = eps
                fd_q[j] = dd(step_fn(_perturb_q(L, q, d), v, tau), step_fn(_perturb_q(L, q, -d), v, tau))
                fd_v[j] = dd(step_fn(q, v + d, tau), step_fn(q, v - d, tau))
                fd_t[j] = dd(step_fn(q, v, tau + d), step_fn(q, v, tau - d))
            eq_fd = float(np.max(np.abs(qb - fd_q) / np.maximum(1.0, np.abs(fd_q))))
            ev_fd = float(np.max(np.abs(vb - fd_v) / np.maximum(1.0, np.abs(fd_v))))
            et_fd = float(np.max(np.abs(tb - fd_t) / np.maximum(1.0, np.abs(fd_t))))
            msg += f" vs_fd=({eq_fd:.2e}, {ev_fd:.2e}, {et_fd:.2e})"
        print(msg)
        assert max(eq_ref, ev_ref, et_ref) < ADJ_VS_SOFT14, (key, name, eq_ref, ev_ref, et_ref)
        if fd:
            assert max(eq_fd, ev_fd, et_fd) < ADJ_VS_FD, (key, name, eq_fd, ev_fd, et_fd)


@pytest.mark.parametrize("key", list(BODIES))
def test_forward_vs_soft14(bodies, key):
    L = bodies[key]["law_dict"]
    shim = _build_adj_shim(_hdr(bodies, key))
    info = _info(shim)
    assert info["fan4"] == (_fan_of(L) >= 3) and info["nlim0"] == (not L["limits"]) and info["plant"] == 0, info
    assert info["fan"] == next(k for k in (2, 4, 8) if _fan_of(L) <= k), info
    _check_forward(shim, L, _Soft14Ref(L), key)


@pytest.mark.parametrize("key", list(BODIES))
def test_adjoint_vs_soft14_and_finite_diff(bodies, key):
    L = bodies[key]["law_dict"]
    shim = _build_adj_shim(_hdr(bodies, key))
    _check_adjoint(shim, L, _Soft14Ref(L), key)


@pytest.mark.parametrize("key", ["f3", "f4", "f6", "n0", "n0w"])
def test_cpu_engine_multistep_f32_vs_f64(bodies, key):
    """the composed CPU engine (muscles, rigid substep, contacts) over 3 control steps: f32 stays near f64, both finite."""
    b = bodies[key]
    L = b["law_dict"]
    hdr = _hdr(bodies, key)
    lib = cpu_lib.build(hdr["tag"], flags=["-DD16_X14_MILLARD"], no_varinit=NO_VARINIT, header_root=hdr["header_root"], headers=hdr["headers"])
    qs, vs, ws = [], [], []
    for wi in range(4):
        qi, vi, wi_, _ = _sample_state(L, seed=300 + 31 * wi, low_z=(wi % 2 == 1))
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
    r = json.loads(_run_py(code).split("RESULT ", 1)[1])
    print(f"[fwd-f32vsf64] {key}: max_dq={r['dq']:.3e} max_dv={r['dv']:.3e}")
    assert r["dq"] < 2e-4 and r["dv"] < 5e-3, (key, r)


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. the taped forward's clamp words of a body without limits

def _check_clamp(shim, L, key):
    """the record's two clamp words after a taped forward on a record full of 0xDEADBEEF: the (empty) limit mask, zero."""
    out = np.zeros(3, np.uint32)
    for s_idx, name in enumerate(_states_for(L)):
        q, v, w, tau = _sample_state(L, seed=40 + s_idx, **STATES[name])
        out[:] = 0
        shim.adj_shim_clamp(_P(q), _P(v), _P(w), _P(tau), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        assert out[0] == 0 and out[1] == 0 and out[2] == 0, f"{key}/{name}: clamp words {out[0]:#x} {out[1]:#x}, limit count {out[2]}"


@pytest.mark.parametrize("key", ["n0", "n0w"])
def test_nlim0_clamp_words_written(bodies, key):
    L = bodies[key]["law_dict"]
    assert not L["limits"]
    shim = _build_adj_shim(_hdr(bodies, key))
    info = _info(shim)
    assert info["nlim"] == 0 and info["nlim0"] and info["plant"] == 0, info
    assert info["nv"] == L["nv"] and (info["nv"] > 32) == (key == "n0w"), info
    _check_clamp(shim, L, key)


def test_limited_body_clamp_words_written(bodies):
    """Positive control: a body with active limits writes its clamp mask words (neither left at 0xDEADBEEF, word 0 nonzero)."""
    shim4 = _build_adj_shim(_hdr(bodies, "f4"))
    out = np.zeros(3, np.uint32)
    q, v, w, tau = _sample_state(bodies["f4"]["law_dict"], seed=41, past_limit=True)
    shim4.adj_shim_clamp(_P(q), _P(v), _P(w), _P(tau), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    assert out[2] > 0 and out[0] != 0xDEADBEEF and out[1] != 0xDEADBEEF and out[0] != 0, out


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. planted-bug controls

def test_planted_fan4_gather_fault_fails_adjoint(bodies):
    """X14ADJ_PLANT 94 (the 4-wide gather and children sum read 3 of 4 slots, the 8-wide 5): the adjoint check fails on bodies of fan 4
    and 6 (bodies of fan <= 3 are untouched); the unplanted build passes the same check."""
    for key in ("f4", "f6", "n0w"):
        L = bodies[key]["law_dict"]
        hdr = _hdr(bodies, key)
        ref = _Soft14Ref(L)
        good = _build_adj_shim(hdr)
        _check_adjoint(good, L, ref, key, fd=False)
        bad = _build_adj_shim(hdr, ("-DX14ADJ_PLANT=94",))
        assert _info(bad)["plant"] == 94 and _info(good)["plant"] == 0
        with pytest.raises(AssertionError) as ei:
            _check_adjoint(bad, L, ref, key, fd=False)
        print(f"[plant94] {key}: the adjoint check fails with the planted fault ({str(ei.value).splitlines()[0][:120]}) and passes without it")
    # fan 3 has no fourth slot to drop: the planted build is still right
    L3 = bodies["f3"]["law_dict"]
    _check_adjoint(_build_adj_shim(_hdr(bodies, "f3"), ("-DX14ADJ_PLANT=94",)), L3, _Soft14Ref(L3), "f3", fd=False)


def test_planted_clamp_faults_fail_sentinel(bodies, tmp_path):
    """X14ADJ_PLANT 99 (a clamp word is not written) and a header without the NLIM0 marker (the unfixed forward) both leave the
    sentinel in the record: the clamp check fails; the unplanted build passes the same check."""
    for key in ("n0", "n0w"):
        L = bodies[key]["law_dict"]
        hdr = _hdr(bodies, key)
        _check_clamp(_build_adj_shim(hdr), L, key)
        bad = _build_adj_shim(hdr, ("-DX14ADJ_PLANT=99",))
        assert _info(bad)["plant"] == 99
        with pytest.raises(AssertionError, match="clamp words 0xdeadbeef"):
            _check_clamp(bad, L, key)
        # the same body's headers with the NLIM0 marker removed: the forward before the fix
        root = tmp_path / f"nomark_{key}"
        shutil.copytree(hdr["header_root"], root)
        gdir = root / "soft" / "gpu" / "generated"
        x14 = gdir / hdr["x14"].name
        text = x14.read_text()
        assert NLIM0_MARK in text
        x14.write_bytes(text.replace(NLIM0_MARK, "").encode("utf-8"))
        nomark = dict(hdr, header_root=root, body=gdir / hdr["body"].name, x14=x14, headers=tuple(gdir / p.name for p in hdr["headers"]))
        shim0 = _build_adj_shim(nomark)
        assert not _info(shim0)["nlim0"]
        with pytest.raises(AssertionError, match="clamp words 0xdeadbeef"):
            _check_clamp(shim0, L, key)
        print(f"[plant99] {key}: the clamp check fails with the fault and without the marker, passes with the fix")


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. device compilation

def test_nvcc_device_compile(bodies, tmp_path):
    """nvcc -c (no GPU run) of the engine's kernels in float and double on bodies of fan 3, 4 and 6 and of no limit."""
    from concurrent.futures import ThreadPoolExecutor
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if pathlib.Path("/usr/local/cuda/bin/nvcc").exists() else None)
    if nvcc is None:
        pytest.skip("nvcc not available")
    jobs = ["f3", "f4", "f6", "n0", "n0w"]
    hdrs = {k: _hdr(bodies, k) for k in jobs}

    def compile_one(key):
        hdr = hdrs[key]
        cu = tmp_path / f"check_{key}.cu"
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
            '  d16::adj14::adj14_substep<float>(1, nullptr, pf, pf, pf, nullptr, pf, pf, pf, pf, o);\n'
            '  kpre14<double, true><<<1, 32>>>(pd, pd, pd, pd, pd, o, 1, pd);\n'
            '  kpost14_f64<<<1, 32>>>(ad, o, nb);\n'
            '  d16::adj14::adj14_substep<double>(1, nullptr, pd, pd, pd, nullptr, pd, pd, pd, pd, o);\n'
            '}\n'
        ).encode("utf-8"))
        obj = tmp_path / f"check_{key}.o"
        cmd = [nvcc, "-c", "-O0", "-std=c++17", "-arch=sm_89",
               f'-DD16_BODY_HEADER="soft/gpu/generated/{hdr["body"].name}"',
               "-I", str(hdr["header_root"]), "-I", str(PKG / "core"), "-I", str(PKG / "core" / "include"),
               "-I", str(PKG / "core" / "soft" / "gpu"), str(cu), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return key, r.returncode, r.stdout, r.stderr

    with ThreadPoolExecutor(max_workers=4) as ex:
        for key, rc, out, err in ex.map(compile_one, jobs):
            assert rc == 0, f"nvcc failed on {key}:\n{out}{err}"
