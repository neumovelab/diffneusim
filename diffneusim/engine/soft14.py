"""ctypes loader of bindings/soft14_capi.cpp (the 14x soft law's CPU f64 reference, core/soft/x14/law14.h) from the law JSON.
Builds the library on first use when it is older than its sources."""
import ctypes
import json
import os
from diffneusim import options
from diffneusim.options import OPTIONS as _OPT

import numpy as np

from diffneusim._paths import ROOT as ROOT  # the package directory
SRC = [ROOT / "bindings" / "soft14_capi.cpp"] + sorted((ROOT / "core" / "soft" / "x14").glob("*.h")) + sorted((ROOT / "core" / "soft").glob("*.h"))
EXTRA = os.environ.get("SOFT14_EXTRA", "").split()   # developer flags only (a build-flag process variable); the body's own flag is below
LIB = None   # set by build(): the library in the user's build cache (diffneusim._cache), never inside the package
# the contact set: X14_VARIANT=mm (the default: MuscleMimic's floor contacts) or e0 (the 10 foot spheres)
VARIANT = _OPT.get("X14_VARIANT", "mm")
assert VARIANT in ("mm", "e0"), f"X14_VARIANT={VARIANT!r}: mm or e0"
from diffneusim.engine import d16_body as BODY  # noqa: E402
if BODY.PHASE_B and "-DD16_NV_GT64" not in EXTRA:   # a phase B body's CPU library is the D16_NV_GT64 variant, from the body build as on
    EXTRA = EXTRA + ["-DD16_NV_GT64"]                 # the GPU (d16_body.build_flags); no variable needs exporting
EXTRA = EXTRA + [f for f in options.rom_knee_flags() if f not in EXTRA]   # X14_ROM_KNEE: the same law as the GPU's
LAW = BODY.LAW if BODY.TAG else ROOT / "models" / "derived" / ("e0_14x_soft_law_f1c2243ae6be449e" + ("_mmfloor" if VARIANT == "mm" else "") + ".json")
D = ctypes.POINTER(ctypes.c_double)
I = ctypes.POINTER(ctypes.c_int)
JT = {"world": -1, "free": 0, "ball": 1, "hinge": 3}


def build():
    """the library, built once per content tag (sources + flags + compiler) into the build cache"""
    global LIB
    if LIB is None:
        from diffneusim import _cache
        LIB = _cache.build_lib("build-soft", "libsoft14.so", SRC, ["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread"] + EXTRA
                               + ["-I", str(ROOT / "core"), "-I", str(ROOT / "core" / "include"), str(SRC[0])])
        options.record_build("libsoft14", EXTRA)   # diffneusim.compiled_options()
    return LIB


def p(a):
    return a.ctypes.data_as(D if a.dtype == np.float64 else I)


class Soft14:
    def __init__(self, law_path=LAW, iterations=None):
        """iterations: override the law's Newton cap (the truth setting for the cap study); None keeps the law's (4)"""
        build()
        self.lib = ctypes.CDLL(str(LIB))
        self.lib.s14_new.restype = ctypes.c_void_p
        self.L = L = json.load(open(law_path))
        if iterations is not None:
            L["opt"]["iterations"] = int(iterations)
        if options.substeps() is not None:   # X14_TIMESTEP / X14_NSUB: the same substeps as the GPU engine's (its law is read at run time)
            L["opt"]["timestep"], L["opt"]["nsub"] = options.substeps()
        B = L["bodies"]
        self.nb, self.nq, self.nv = len(B), L["nq"], L["nv"]
        bint = np.zeros((self.nb, 6), np.int32); bdbl = np.zeros((self.nb, 24))
        for i, b in enumerate(B):
            bint[i] = [b["parent"], JT[b["jtype"]], b["qadr"], b["dadr"], b.get("master_qadr", -1), b.get("master_dadr", -1)]
            if i == 0:
                bdbl[i, 7] = bdbl[i, 14] = 1.0
                continue
            bdbl[i] = [b.get("coef", 1.0), *b["axis"], *b["pos"], *b["quat"], *b["ipos"], *b["iquat"], *b["inertia_principal"], b["mass"],
                       *L["body_invweight0"][i]]
        ent = [(d, e[0], e[1]) for d, lst in enumerate(L["dofs"]) for e in lst]
        ei = np.array([[d, b] for d, b, _ in ent], np.int32); ec = np.array([c for _, _, c in ent])
        arm = np.array(L["armature"]); damp = np.array(L["passive"]["damping"])
        self.h = ctypes.c_void_p(self.lib.s14_new(self.nb, self.nq, self.nv, p(bint), p(bdbl), len(ent), p(ei), p(ec), p(arm), p(damp)))
        G = L["geoms"]; gi = np.array([[g["body"], g["type"]] for g in G], np.int32); gd = np.array([[*g["size"], *g["pos"], *g["quat"]] for g in G])
        P = L["pairs"]; pi_ = np.array([[x["g1"], x["g2"], x["condim"], -1] for x in P], np.int32)
        pd = np.array([[*x["friction"][:3], *x["solref"], *x["solimp"], x["margin"], x["gap"]] for x in P])
        Li = L["limits"]; li = np.array([[x["dof"], x["qadr"]] for x in Li], np.int32)
        ld = np.array([[x["coef"], *x["range"], *x["solref"], *x["solimp"], x["margin"], x["diagA"], 0.0] for x in Li])
        S = L["passive"]["coord_springs"]; si = np.array([[x["dof"], x["qadr"]] for x in S], np.int32); sd = np.array([[x["k"], x["rest"]] for x in S])
        R = L["passive"]["ball_rom"]; ri = np.array([[x["qadr"], x["dadr"]] for x in R], np.int32)
        rd = np.array([[*[r[0] for r in x["range"]], *[r[1] for r in x["range"]], *x["d_lim"], x["exp_a"], x["exp_w"], x["beta"]] for x in R])
        o = L["opt"]; od = np.array([*o["gravity"], o["timestep"], o["impratio"], o["tolerance"], o["ls_tolerance"]])
        oi = np.array([o["iterations"], o["ls_iterations"], o["nsub"]], np.int32)
        self._keep = [bint, bdbl, ei, ec, arm, damp, gi, gd, pi_, pd, li, ld, si, sd, ri, rd, od, oi]
        self.lib.s14_law(self.h, len(G), p(gi), p(gd), len(P), p(pi_), p(pd), len(Li), p(li), p(ld), len(S), p(si), p(sd), len(R), p(ri), p(rd), p(od), p(oi))

    def smooth(self, q, v, tau=None):
        nb, nv = self.nb, self.nv
        out = dict(xpos=np.zeros((nb, 3)), xquat=np.zeros((nb, 4)), xipos=np.zeros((nb, 3)), M=np.zeros((nv, nv)), bias=np.zeros(nv),
                   passive=np.zeros(nv), qfrc_smooth=np.zeros(nv), qacc_smooth=np.zeros(nv))
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        self.lib.s14_smooth(self.h, p(q), p(v), t, *[p(out[k]) for k in ("xpos", "xquat", "xipos", "M", "bias", "passive", "qfrc_smooth", "qacc_smooth")])
        return out

    def rows(self, q, v, cap=512):
        nv = self.nv
        a = dict(type=np.zeros(cap, np.int32), id=np.zeros(cap, np.int32), J=np.zeros((cap, nv)), pos=np.zeros(cap), margin=np.zeros(cap),
                 diagA=np.zeros(cap), aref=np.zeros(cap), R=np.zeros(cap), D=np.zeros(cap))
        nc = np.zeros(1, np.int32); ci = np.zeros((cap, 3), np.int32); cd = np.zeros((cap, 13))
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        n = self.lib.s14_rows(self.h, p(q), p(v), ctypes.c_double(-1.0), cap, p(a["type"]), p(a["id"]), p(a["J"]), p(a["pos"]), p(a["margin"]),
                              p(a["diagA"]), p(a["aref"]), p(a["R"]), p(a["D"]), p(nc), p(ci), p(cd))
        assert n >= 0, "over cap"
        r = {k: x[:n] for k, x in a.items()}
        k = int(nc[0])
        r["con"] = dict(pair=ci[:k, 0], slot=ci[:k, 1], condim=ci[:k, 2], dist=cd[:k, 0], pos=cd[:k, 1:4], frame=cd[:k, 4:13].reshape(k, 3, 3))
        return r

    def hand_words(self, nc=64, nr=255, kdof=16):
        return int(self.lib.s14_hand_words(self.nv, nc, nr, kdof))

    def hand_batch(self, q, v, tau=None, fric=None, nc=64, nr=255, kdof=16, nthreads=8):
        """the CPU 14x hand records [n, words] (f64) of n states (law convention)"""
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        n = len(q)
        fr = np.full(n, -1.0) if fric is None else np.ascontiguousarray(fric, np.float64)
        out = np.zeros((n, self.hand_words(nc, nr, kdof)))
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        self.lib.s14_hand_batch(self.h, n, p(q), p(v), t, p(fr), nc, nr, kdof, p(out), nthreads)
        return out

    def substep(self, q, v, w, tau=None, fric=-1.0):
        q1, v1, w1, st = np.zeros(self.nq), np.zeros(self.nv), np.zeros(self.nv), np.zeros(6, np.int32)
        q, v, w = (np.ascontiguousarray(x, np.float64) for x in (q, v, w))
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        self.lib.soft_substep(self.h, p(q), p(v), p(w), t, ctypes.c_double(fric), p(q1), p(v1), p(w1), p(st))
        return q1, v1, w1, st


def from_old_engine(q, qd):
    """the previous DiffNeuSim engine's 14x state (qd[0:3] = root w, qd[3:6] = root v, both in the body frame) to the
    law's MuJoCo convention (qvel[0:3] = root v in the world frame, qvel[3:6] = root w in the body frame). q is the same layout
    (root position, quaternion wxyz, coordinates); ball qd is the child frame's w in both."""
    q = np.asarray(q, np.float64).copy(); qd = np.asarray(qd, np.float64)
    w, x, y, z = q[3:7] / np.linalg.norm(q[3:7])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    v = qd.copy()
    v[0:3] = R @ qd[3:6]
    v[3:6] = qd[0:3]
    return q, v
