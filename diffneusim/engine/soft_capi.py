"""ctypes loader of bindings/soft_capi.cpp (D16 C1 / C2's test binding over core/soft/), and the model arrays from
models/derived/unitree_g1_soft_law.json. Builds the library on first use when it is older than its sources.
"""
import ctypes
import json
import os
import pathlib

import numpy as np

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
SRC = [ROOT / "bindings" / "soft_capi.cpp"] + sorted((ROOT / "core" / "soft").glob("*.h"))
# SOFT_CAPI_EXTRA: extra compiler flags (e.g. -ffp-contract=off for a no-FMA corpus); the flags are part of the build's content tag,
# so such a build never replaces or is mistaken for the default one
EXTRA = os.environ.get("SOFT_CAPI_EXTRA", "").split()
LIB = None   # set by build(): the library in the user's build cache (diffneusim._cache), never inside the package
LAW_PROD = ROOT / "models" / "derived" / "unitree_g1_soft_law.json"
# D16_G1_LAW: another law file for the same G1 (E3's floor-only law, tools/d16_e2/floor_only_law.py); soft_engine.py asserts
# that it differs from the production law in its pairs only. Unset: the production law, as before.
LAW = pathlib.Path(os.environ["D16_G1_LAW"]) if os.environ.get("D16_G1_LAW") else LAW_PROD

D = ctypes.POINTER(ctypes.c_double)
I = ctypes.POINTER(ctypes.c_int)


def build():
    """the library, built once per content tag (sources + flags + compiler) into the build cache"""
    global LIB
    if LIB is None:
        from diffneusim import _cache
        LIB = _cache.build_lib("build-soft", "libsoftcapi.so", SRC, ["c++", "-std=c++17", "-O2", "-fPIC", "-shared"] + EXTRA
                               + ["-I", str(ROOT / "core"), "-I", str(ROOT / "core" / "include"), str(SRC[0])])
    return LIB


def ptr(a, kind):
    return a.ctypes.data_as(D if kind == "d" else I)


class Soft:
    def __init__(self, law_path=LAW, solimp0=None):
        """solimp0: override solimp[0] (d0) of every pair and joint (the 10-31 training setting d0 = 0, which MuJoCo's
        getsolparam clamps to mjMINIMP = 1e-4); None keeps the scene's."""
        build()
        self.lib = ctypes.CDLL(str(LIB))
        self.lib.soft_model_new.restype = ctypes.c_void_p
        self.L = json.loads(pathlib.Path(law_path).read_text())
        if solimp0 is not None:
            for x in self.L["pairs"] + self.L["joints"]:
                x["solimp"][0] = float(solimp0)
        B = self.L["bodies"]
        self.nb, self.nq, self.nv = len(B), self.L["nq"], self.L["nv"]
        f = lambda k, w: np.ascontiguousarray(np.array([b[k] for b in B], np.float64).reshape(len(B), w))  # noqa: E731
        i = lambda k: np.ascontiguousarray(np.array([b[k] for b in B], np.int32))  # noqa: E731
        self._keep = dict(parent=i("parent"), jt=i("jnt_type"), qadr=i("qadr"), dadr=i("dadr"), pos=f("pos", 3),
                          quat=f("quat", 4), ipos=f("ipos", 3), iquat=f("iquat", 4), mass=f("mass", 1),
                          inertia=f("inertia", 3), axis=f("axis", 3), invw=f("invweight0", 2),
                          arm=np.ascontiguousarray([d["armature"] for d in self.L["dofs"]], np.float64),
                          grav=np.ascontiguousarray(self.L["opt"]["gravity"], np.float64))
        k = self._keep
        self.h = ctypes.c_void_p(self.lib.soft_model_new(
            self.nb, self.nq, self.nv, ptr(k["parent"], "i"), ptr(k["jt"], "i"), ptr(k["qadr"], "i"), ptr(k["dadr"], "i"),
            ptr(k["pos"], "d"), ptr(k["quat"], "d"), ptr(k["ipos"], "d"), ptr(k["iquat"], "d"), ptr(k["mass"], "d"),
            ptr(k["inertia"], "d"), ptr(k["axis"], "d"), ptr(k["invw"], "d"), ptr(k["arm"], "d"), ptr(k["grav"], "d")))
        # the law and the actuators are pushed here, eagerly: a model without them steps with no actuator term (a silent
        # zero engine B hit on its first run, 2026-11-02); the C side now also refuses a step on a model missing either
        _init_law(self)
        _init_act(self)
        self.anchor = None                            # COMDR: (body, off [n, 3]) once set_anchor_ipos_offset ran

    def smooth(self, qpos, qvel, anchor_ipos_offset=None, anchor_body=None):
        """xpos, xquat, M, qfrc_bias at one state; with anchor_ipos_offset [3] (m) the body anchor_body's ipos shifted by it
        (COMDR, tools/g1_seconds/COMDR_DESIGN.md; line 23's MuJoCo parity of M and qfrc_bias)"""
        qpos = np.ascontiguousarray(qpos, np.float64)
        qvel = np.ascontiguousarray(qvel, np.float64)
        xpos, xquat = np.zeros((self.nb, 3)), np.zeros((self.nb, 4))
        M, bias = np.zeros((self.nv, self.nv)), np.zeros(self.nv)
        if anchor_ipos_offset is None:
            assert anchor_body is None, "anchor_body without anchor_ipos_offset"
            self.lib.soft_smooth(self.h, ptr(qpos, "d"), ptr(qvel, "d"), ptr(xpos, "d"), ptr(xquat, "d"), ptr(M, "d"),
                                 ptr(bias, "d"))
        else:
            off = np.ascontiguousarray(anchor_ipos_offset, np.float64)
            assert off.shape == (3,) and anchor_body is not None and 1 <= int(anchor_body) < self.nb, (off.shape, anchor_body)
            self.lib.soft_smooth_anchor(self.h, int(anchor_body), ptr(off, "d"), ptr(qpos, "d"), ptr(qvel, "d"), ptr(xpos, "d"),
                                        ptr(xquat, "d"), ptr(M, "d"), ptr(bias, "d"))
        return xpos, xquat, M, bias

    def set_anchor_ipos_offset(self, body, off):
        """COMDR: body `body`'s ipos += off[i] for world i of every later batch call (control_step_batch and its JVP); off
        [n, 3] f64 (m), or None: nominal again. The single-env entry points refuse while it is set (no world index there)."""
        if off is None:
            self.lib.soft_set_anchor_ipos_offset(self.h, 0, 0, None)
            self.anchor = None
            return
        off = np.ascontiguousarray(off, np.float64)
        assert off.ndim == 2 and off.shape[1] == 3 and off.shape[0] > 0 and np.isfinite(off).all(), off.shape
        assert 1 <= int(body) < self.nb, body
        self.lib.soft_set_anchor_ipos_offset(self.h, int(body), off.shape[0], ptr(off, "d"))
        self.anchor = (int(body), off.copy())


def _law_arrays(L):
    """The law's geom / pair / joint tables as the C API's flat arrays; pairs remapped from MuJoCo geom ids to the
    geom table's rows."""
    G = L["geoms"]
    row = {g["id"]: i for i, g in enumerate(G)}
    g_int = np.ascontiguousarray([[g["body"], g["type"]] for g in G], np.int32)
    g_dbl = np.ascontiguousarray([g["size"] + g["pos"] + g["quat"] for g in G], np.float64)
    P = L["pairs"]
    p_int = np.ascontiguousarray([[row[p["g1"]], row[p["g2"]], p["condim"], row[p["foot_geom"]] if p["foot_geom"] >= 0 else -1]
                                  for p in P], np.int32)
    p_dbl = np.ascontiguousarray([p["friction"] + p["solref"] + p["solimp"] + [p["margin"], p["gap"]] for p in P], np.float64)
    J = L["joints"]
    j_int = np.ascontiguousarray([[j["dof"], j["qadr"], int(j["limited"])] for j in J], np.int32)
    j_dbl = np.ascontiguousarray([j["range"] + j["solref"] + j["solimp"] + [j["margin"]] for j in J], np.float64)
    dinv = np.ascontiguousarray([d["invweight0"] for d in L["dofs"]], np.float64)
    return dict(g_int=g_int, g_dbl=g_dbl, p_int=p_int, p_dbl=p_dbl, j_int=j_int, j_dbl=j_dbl, dinv=dinv, row=row)


def _init_law(self):
    a = self._law = _law_arrays(self.L)
    self.lib.soft_model_law(self.h, len(a["g_int"]), ptr(a["g_int"], "i"), ptr(a["g_dbl"], "d"), len(a["p_int"]),
                            ptr(a["p_int"], "i"), ptr(a["p_dbl"], "d"), len(a["j_int"]), ptr(a["j_int"], "i"),
                            ptr(a["j_dbl"], "d"), ptr(a["dinv"], "d"), ctypes.c_double(self.L["opt"]["timestep"]),
                            ctypes.c_double(self.L["opt"]["impratio"]))
    self.pair_geoms = np.array([[p["g1"], p["g2"]] for p in self.L["pairs"]], np.int32)   # MuJoCo geom ids


def rows(self, qpos, qvel, foot_friction=-1.0, cap=512, ccap=128):
    """The rows and contacts of one state: dict(type, id, J, pos, aref, D, R) and contacts (g1, g2 MuJoCo ids, slot,
    dist, pos, frame)."""
    qpos = np.ascontiguousarray(qpos, np.float64)
    qvel = np.ascontiguousarray(qvel, np.float64)
    nv = self.nv
    t, i_ = np.zeros(cap, np.int32), np.zeros(cap, np.int32)
    J, pos, aref, D, R = np.zeros((cap, nv)), np.zeros(cap), np.zeros(cap), np.zeros(cap), np.zeros(cap)
    cp, cs, cd = np.zeros(ccap, np.int32), np.zeros(ccap, np.int32), np.zeros(ccap)
    cpos, cfr = np.zeros((ccap, 3)), np.zeros((ccap, 9))
    nc = ctypes.c_int(0)
    n = self.lib.soft_rows(self.h, ptr(qpos, "d"), ptr(qvel, "d"), ctypes.c_double(foot_friction), cap, ptr(t, "i"),
                           ptr(i_, "i"), ptr(J, "d"), ptr(pos, "d"), ptr(aref, "d"), ptr(D, "d"), ptr(R, "d"), ccap,
                           ptr(cp, "i"), ptr(cs, "i"), ptr(cd, "d"), ptr(cpos, "d"), ptr(cfr, "d"), ctypes.byref(nc))
    assert n >= 0 and nc.value <= ccap, (n, nc.value)
    k = nc.value
    con = dict(g1=self.pair_geoms[cp[:k], 0], g2=self.pair_geoms[cp[:k], 1], slot=cs[:k], dist=cd[:k], pos=cpos[:k],
               frame=cfr[:k])
    return dict(type=t[:n], id=i_[:n], J=J[:n], pos=pos[:n], aref=aref[:n], D=D[:n], R=R[:n]), con


Soft.rows = rows


def _init_act(self):
    qadr = {j["dof"]: j["qadr"] for j in self.L["joints"]}
    A = sorted(self.L["actuators"], key=lambda a: a["index"])
    assert [a["index"] for a in A] == list(range(len(A)))
    a_int = np.ascontiguousarray([[a["dof"], qadr[a["dof"]], int(a["forcelimited"])] for a in A], np.int32)
    a_dbl = np.ascontiguousarray([[a["kp"], a["kd"], a["forcerange"][0], a["forcerange"][1]] for a in A], np.float64)
    self._act = (a_int, a_dbl)
    o = self.L["opt"]
    self.lib.soft_model_act(self.h, len(A), ptr(a_int, "i"), ptr(a_dbl, "d"), o["iterations"], o["ls_iterations"],
                            ctypes.c_double(o["tolerance"]), ctypes.c_double(o["ls_tolerance"]))
    self.nu = len(A)


def control_step(self, qpos, qvel, warm, ctrl, foot_friction=-1.0, nsub=None, iterations=0, tolerance=0.0):
    """One control step (nsub substeps, ctrl held) from a state: returns (qpos, qvel, warm, stats [nsub, 4])."""
    assert self.anchor is None, "a per-world anchor offset is set (COMDR): the single-env step has no world index; use the batch"
    nsub = nsub or self.L["opt"]["decimation"]
    q, v, w = (np.array(x, np.float64) for x in (qpos, qvel, warm))
    c = np.ascontiguousarray(ctrl, np.float64)
    st = np.zeros((nsub, 6), np.int32)
    self.lib.soft_control_step(self.h, ptr(q, "d"), ptr(v, "d"), ptr(w, "d"), ptr(c, "d"), ctypes.c_double(foot_friction),
                               nsub, iterations, ctypes.c_double(tolerance), ptr(st, "i"))
    return q, v, w, st


Soft.control_step = control_step


def control_step_jvp(self, qpos, qvel, warm, ctrl, vq, vv, vu, foot_friction=-1.0, nsub=None, iterations=0, tolerance=0.0):
    """One control step and its JVP along up to 4 input directions (vq: qpos tangent [ndir, nv], vv [ndir, nv], vu
    [ndir, nu]): returns (qpos, qvel, warm, dq [ndir, nq], dv [ndir, nv], flags [nsub, 5])."""
    assert self.anchor is None, "a per-world anchor offset is set (COMDR): the single-env entry points have no world index"
    nsub = nsub or self.L["opt"]["decimation"]
    q, v, w = (np.array(x, np.float64) for x in (qpos, qvel, warm))
    c = np.ascontiguousarray(ctrl, np.float64)
    vq, vv, vu = (np.ascontiguousarray(x, np.float64) for x in (vq, vv, vu))
    ndir = vq.shape[0]
    assert ndir <= 4
    dq, dv = np.zeros((ndir, self.nq)), np.zeros((ndir, self.nv))
    fl = np.zeros((nsub, 5), np.int32)
    self.lib.soft_control_step_jvp(self.h, ptr(q, "d"), ptr(v, "d"), ptr(w, "d"), ptr(c, "d"),
                                   ctypes.c_double(foot_friction), nsub, iterations, ctypes.c_double(tolerance), ndir,
                                   ptr(vq, "d"), ptr(vv, "d"), ptr(vu, "d"), ptr(dq, "d"), ptr(dv, "d"), ptr(fl, "i"))
    return q, v, w, dq, dv, fl


Soft.control_step_jvp = control_step_jvp


def substep_tape(self, qpos, qvel, warm, ctrl, foot_friction=-1.0, iterations=0, tolerance=0.0, cap=512, ccap=128):
    """One substep with its tape record (core/soft/step.h SubstepTape): returns (qpos, qvel, warm) after it and the record."""
    assert self.anchor is None, "a per-world anchor offset is set (COMDR): the single-env entry points have no world index"
    nv = self.nv
    q, v, w = (np.array(x, np.float64) for x in (qpos, qvel, warm))
    c = np.ascontiguousarray(ctrl, np.float64)
    a_star, a_adv, LH, LQ = np.zeros(nv), np.zeros(nv), np.zeros((nv, nv)), np.zeros((nv, nv))
    zone, clamp = np.zeros(cap, np.int32), np.zeros(nv, np.int32)
    cp, cs, ints, mn = np.zeros(ccap, np.int32), np.zeros(ccap, np.int32), np.zeros(6, np.int32), np.zeros(1)
    M, fs, as_ = np.zeros((nv, nv)), np.zeros(nv), np.zeros(nv)
    self.lib.soft_substep_tape(self.h, ptr(q, "d"), ptr(v, "d"), ptr(w, "d"), ptr(c, "d"), ctypes.c_double(foot_friction),
                               iterations, ctypes.c_double(tolerance), ptr(a_star, "d"), ptr(a_adv, "d"), ptr(LH, "d"),
                               ptr(LQ, "d"), cap, ptr(zone, "i"), ptr(clamp, "i"), ccap, ptr(cp, "i"), ptr(cs, "i"),
                               ptr(ints, "i"), ptr(mn, "d"), ptr(M, "d"), ptr(fs, "d"), ptr(as_, "d"))
    assert ints[4] == 0, "tape over capacity"
    ncon, nefc = int(ints[0]), int(ints[1])
    rec = dict(a_star=a_star, a_adv=a_adv, L_H=np.tril(LH), L_Q=np.tril(LQ), zone=zone[:nefc].copy(), clamp=clamp,
               con_pair=cp[:ncon].copy(), con_slot=cs[:ncon].copy(), ncon=ncon, nefc=nefc, nlim=int(ints[2]),
               niter=int(ints[3]), min_nu=float(mn[0]), M=M, qfrc_smooth=fs, qacc_smooth=as_, flags=int(ints[5]),
               ints=ints.copy())
    return q, v, w, rec


Soft.substep_tape = substep_tape


def qpos_raw_to_tangent(self, q, dq):
    """A qpos-space derivative dq (raw, nq, at qpos q) to the tangent (nv): the root's translation as is, its rotation
    delta = 2 Im(conj(quat) * dquat) (the inverse of dquat = 0.5 quat * (0, delta), mj_integratePos's local convention),
    hinges by their dof address. dq may be [..., nq]."""
    dq = np.asarray(dq)
    out = np.zeros(dq.shape[:-1] + (self.nv,))
    for b in self.L["bodies"]:
        if b["jnt_type"] == 0:
            a, d = b["qadr"], b["dadr"]
            out[..., d:d + 3] = dq[..., a:a + 3]
            w, x, y, z = q[a + 3:a + 7]
            dw, dx, dy, dz = (dq[..., a + 3 + k] for k in range(4))
            # Im(conj(q) * dq), conj(q) = (w, -x, -y, -z)
            out[..., d + 3] = 2 * (w * dx - x * dw - y * dz + z * dy)
            out[..., d + 4] = 2 * (w * dy + x * dz - y * dw - z * dx)
            out[..., d + 5] = 2 * (w * dz - x * dy + y * dx - z * dw)
        elif b["jnt_type"] == 3:
            out[..., b["dadr"]] = dq[..., b["qadr"]]
    return out


def control_step_jvp_tan(self, qpos, qvel, warm, ctrl, vq, vv, vu, foot_friction=-1.0, nsub=None, iterations=0, tolerance=0.0):
    """control_step_jvp with the qpos output in the tangent (the agreed VJP convention, 59 11:2x): returns (qpos, qvel, warm,
    dq_tan [ndir, nv], dv [ndir, nv], flags). The tangent is taken at the OUTPUT qpos."""
    q1, v1, w1, dq, dv, fl = self.control_step_jvp(qpos, qvel, warm, ctrl, vq, vv, vu, foot_friction, nsub, iterations, tolerance)
    return q1, v1, w1, self.qpos_raw_to_tangent(q1, dq), dv, fl


Soft.qpos_raw_to_tangent = qpos_raw_to_tangent
Soft.control_step_jvp_tan = control_step_jvp_tan


def body_ids(self, names):
    """the law's body indices of the given body names (e.g. 'robot/torso_link')"""
    idx = {b["name"]: i for i, b in enumerate(self.L["bodies"])}
    missing = [n for n in names if n not in idx]
    assert not missing, f"bodies not in the law: {missing}"
    return np.ascontiguousarray([idx[n] for n in names], np.int32)


Soft.body_ids = body_ids


def _batch_inputs(self, qpos, qvel, warm, ctrl, foot_friction):
    q, v, w = (np.array(x, np.float64, order="C") for x in (qpos, qvel, warm))   # copies: the call steps them in place
    n = q.shape[0]
    assert q.shape == (n, self.nq) and v.shape == (n, self.nv) and w.shape == (n, self.nv), (q.shape, v.shape, w.shape)
    c = np.ascontiguousarray(ctrl, np.float64)
    assert c.shape == (n, self.nu), c.shape
    f = np.asarray(foot_friction, np.float64)
    if f.ndim == 0:
        fp, fs = None, float(f)
    else:
        assert f.shape == (n,), f.shape
        f = np.ascontiguousarray(f)
        fp, fs = f, -1.0
    return q, v, w, c, fp, fs


def control_step_batch(self, qpos, qvel, warm, ctrl, foot_friction, nsub=None, iterations=0, tolerance=0.0, nthreads=1,
                       bodies=None):
    """d5's API (A) +: one control step for n envs in MuJoCo's native layout. qpos [n, nq], qvel [n, nv], warm [n, nv],
    ctrl [n, nu], foot_friction scalar or [n]; bodies: body indices (Soft.body_ids) whose frames at the output state are
    returned. Returns dict(qpos, qvel, warm, stats [n, nsub, 6] (ncon, nefc, niter, warm_used, decision hash lo / hi),
    xpos [n, nbt, 3], xquat [n, nbt, 4], and the bodies' world velocities at the output state as the trainer defines them
    (diffneusim.model.monitor.body_twists_from_poses): xvel [n, nbt, 3] (the body origin's linear velocity), xangvel [n, nbt, 3]).
    The GPU path keeps this signature (device arrays)."""
    q, v, w, c, fp, fs = _batch_inputs(self, qpos, qvel, warm, ctrl, foot_friction)
    n = q.shape[0]
    nsub = nsub or self.L["opt"]["decimation"]
    st = np.zeros((n, nsub, 6), np.int32)
    b = np.zeros(0, np.int32) if bodies is None else np.ascontiguousarray(bodies, np.int32)
    xp, xq = np.zeros((n, len(b), 3)), np.zeros((n, len(b), 4))
    xv, xw = np.zeros((n, len(b), 3)), np.zeros((n, len(b), 3))
    nb = len(b)
    fn = self.lib.soft_control_step_batch
    if self.anchor is not None:                       # COMDR: world i on a model with the anchor's ipos shifted by its offset
        assert self.anchor[1].shape[0] == n, ("the anchor offset was set for another number of worlds", self.anchor[1].shape, n)
        fn = self.lib.soft_control_step_batch_anc
    fn(self.h, n, ptr(q, "d"), ptr(v, "d"), ptr(w, "d"), ptr(c, "d"),
                                     None if fp is None else ptr(fp, "d"), ctypes.c_double(fs), nsub, iterations,
                                     ctypes.c_double(tolerance), nthreads, ptr(st, "i"), nb,
                                     ptr(b, "i") if nb else None, ptr(xp, "d") if nb else None,
                                     ptr(xq, "d") if nb else None, ptr(xv, "d") if nb else None, ptr(xw, "d") if nb else None)
    return dict(qpos=q, qvel=v, warm=w, stats=st, xpos=xp, xquat=xq, xvel=xv, xangvel=xw)


Soft.control_step_batch = control_step_batch


def control_step_jvp_batch(self, qpos, qvel, warm, ctrl, vq, vv, vu, foot_friction, nsub=None, iterations=0, tolerance=0.0,
                           nthreads=1, bodies=None, pose_jvp=True):
    """the batched control step with its JVP along ndir <= 4 directions per env: vq [n, ndir, nv] (qpos tangent: root world
    translation, root body-frame rotation, hinges), vv [n, ndir, nv], vu [n, ndir, nu]. Returns control_step_batch's
    values (stats replaced by flags [n, nsub, 5]) plus dq [n, ndir, nq] (raw qpos; qpos_raw_to_tangent maps it to the
    tangent), dv [n, ndir, nv], and with bodies the tracked poses and velocities with their JVP: dxpos [n, ndir, nbt, 3],
    dxquat [n, ndir, nbt, 4] (raw quaternion), dxvel / dxangvel [n, ndir, nbt, 3]."""
    q, v, w, c, fp, fs = _batch_inputs(self, qpos, qvel, warm, ctrl, foot_friction)
    n = q.shape[0]
    vq, vv, vu = (np.ascontiguousarray(x, np.float64) for x in (vq, vv, vu))
    ndir = vq.shape[1]
    assert 1 <= ndir <= 4 and vq.shape == (n, ndir, self.nv) and vv.shape == (n, ndir, self.nv) and \
        vu.shape == (n, ndir, self.nu), (vq.shape, vv.shape, vu.shape)
    nsub = nsub or self.L["opt"]["decimation"]
    dq, dv, fl = np.zeros((n, ndir, self.nq)), np.zeros((n, ndir, self.nv)), np.zeros((n, nsub, 5), np.int32)
    b = np.zeros(0, np.int32) if bodies is None else np.ascontiguousarray(bodies, np.int32)
    nb = len(b)
    xp, xq = np.zeros((n, nb, 3)), np.zeros((n, nb, 4))
    dxp, dxq = np.zeros((n, ndir, nb, 3)), np.zeros((n, ndir, nb, 4))
    xv, xw, dxv, dxw = np.zeros((n, nb, 3)), np.zeros((n, nb, 3)), np.zeros((n, ndir, nb, 3)), np.zeros((n, ndir, nb, 3))
    want = nb and pose_jvp
    fn = self.lib.soft_control_step_jvp_batch
    if self.anchor is not None:                       # COMDR, as control_step_batch
        assert self.anchor[1].shape[0] == n, ("the anchor offset was set for another number of worlds", self.anchor[1].shape, n)
        fn = self.lib.soft_control_step_jvp_batch_anc
    fn(
        self.h, n, ptr(q, "d"), ptr(v, "d"), ptr(w, "d"), ptr(c, "d"), None if fp is None else ptr(fp, "d"),
        ctypes.c_double(fs), nsub, iterations, ctypes.c_double(tolerance), nthreads, ndir, ptr(vq, "d"), ptr(vv, "d"),
        ptr(vu, "d"), ptr(dq, "d"), ptr(dv, "d"), ptr(fl, "i"), nb, ptr(b, "i") if nb else None,
        ptr(xp, "d") if nb else None, ptr(xq, "d") if nb else None, ptr(dxp, "d") if want else None,
        ptr(dxq, "d") if want else None, ptr(xv, "d") if nb else None, ptr(xw, "d") if nb else None,
        ptr(dxv, "d") if want else None, ptr(dxw, "d") if want else None)
    out = dict(qpos=q, qvel=v, warm=w, flags=fl, dq=dq, dv=dv, xpos=xp, xquat=xq, xvel=xv, xangvel=xw)
    if want:
        out.update(dxpos=dxp, dxquat=dxq, dxvel=dxv, dxangvel=dxw)
    return out


Soft.control_step_jvp_batch = control_step_jvp_batch


def body_frames(self, qpos, qvel, bodies):
    """the bodies' frames and world velocities at given states (no step): qpos [n, nq], qvel [n, nv] -> dict(xpos, xquat,
    xvel, xangvel), the definitions of control_step_batch's outputs"""
    q, v = np.ascontiguousarray(qpos, np.float64), np.ascontiguousarray(qvel, np.float64)
    n = q.shape[0]
    b = np.ascontiguousarray(bodies, np.int32)
    nb = len(b)
    xp, xq, xv, xw = np.zeros((n, nb, 3)), np.zeros((n, nb, 4)), np.zeros((n, nb, 3)), np.zeros((n, nb, 3))
    self.lib.soft_body_frames(self.h, n, ptr(q, "d"), ptr(v, "d"), nb, ptr(b, "i"), ptr(xp, "d"), ptr(xq, "d"), ptr(xv, "d"),
                              ptr(xw, "d"))
    return dict(xpos=xp, xquat=xq, xvel=xv, xangvel=xw)


Soft.body_frames = body_frames
