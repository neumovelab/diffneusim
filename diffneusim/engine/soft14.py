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
SRC += [ROOT / "core" / "soft" / "x14adj" / "touch14_adj.h", ROOT / "core" / "diff" / "dual.h"]   # (impact_vjp14.h's)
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
JT = {"world": -1, "free": 0, "ball": 1, "slide": 2, "hinge": 3}   # MuJoCo's mjtJoint (law14.h)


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
        cv = [(i, b["curve"]) for i, b in enumerate(B) if "curve" in b]   # joints on a curve of their master's coordinate
        if cv:
            cb, cn = np.array([i for i, _ in cv], np.int32), np.array([len(r) for _, r in cv], np.int32)
            c0, cd = np.array([0, *np.cumsum(cn)[:-1]], np.int32), np.array([x for _, r in cv for x in r], np.float64)
            assert cd.shape[1] == 6, "a curve's rows are [x0, c0, c1, c2, c3, c4]"
            self.lib.s14_curves(self.h, len(cv), p(cb), p(c0), p(cn), p(cd))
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
        HX = L["passive"].get("hinge_exp", [])
        if HX:   # after s14_law: their knees take its timestep
            xi = np.array([[x["dof"], x["qadr"]] for x in HX], np.int32)
            xd = np.array([[*[u for t in x["terms"] for u in t], x["iw"]] for x in HX], np.float64)
            self._keep += [xi, xd]
            self.lib.s14_hinge_exp(self.h, len(HX), p(xi), p(xd))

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

    def set_objects(self, layout, object_object=()):
        """the free objects after the body (diffneusim.objects.layout / layout_model): their state follows the body's in q, v and w.
        Each pair's parameters (an entry's floor_pair and body_pairs, full_pair's dicts; an entry without them: its contact, a soft
        pyramidal pair, for its body pairs too) go to the library as pair sets (law14.h ObjPair14); object_object [(a, b, full pair)]"""
        from diffneusim.objects import full_pair
        assert all(o["qadr"] == self.nq + 7 * i and o["dadr"] == self.nv + 6 * i for i, o in enumerate(layout)), "objects follow the body"
        gt = np.array([o["gtype"] for o in layout], np.int32)
        d = np.array([[o["mass"], *o["inertia"], *(list(o["size"]) + [0.0, 0.0])[:3]] for o in layout], np.float64).reshape(len(layout), 7)
        sets, index = [], {}

        def sid(fp):
            key = json.dumps(fp, sort_keys=True)
            if key not in index:
                index[key] = len(sets)
                sets.append(fp)
            return index[key]
        floor, body = [], []
        for o in layout:
            fp = o["floor_pair"] if "floor_pair" in o else (full_pair(o["contact"]) if o.get("contact") else None)
            bp = o["body_pairs"] if "body_pairs" in o else [fp] * len(o.get("body_geoms", []))
            assert len(bp) == len(o.get("body_geoms", [])) and all(x is not None for x in bp), f"{o['name']}: a pair per body geom"
            floor.append(sid(fp) if fp is not None else -1)
            body.append([sid(x) for x in bp])
        oo = [(int(a), int(b), sid(fp)) for a, b, fp in object_object]
        laws, cones = {"soft": 0, "impact": 1}, {"pyramidal": 0, "elliptic": 1}
        ints = np.array([[laws[s["law"]], cones[s["cone"]], s["condim"]] for s in sets] or [[0, 0, 0]], np.int32)
        dbl = np.array([[s["friction"], *s["solref"], *s["solreffriction"], *s["solimp"], s["margin"], s["gap"], *s["impact"],
                         *((1.0, *s["rolling"]) if s.get("rolling") else (0.0, 0.0, 0.0, 0.0)), 0.0]
                        for s in sets] or [[0.0] * 20], np.float64)
        abp = np.array(oo or [(0, 0, 0)], np.int32)
        self._keep_obj = [gt, d, ints, dbl, abp]
        self.lib.s14_objects(self.h, len(layout), p(gt), p(d))
        self.lib.s14_obj_pairs(self.h, len(sets), p(ints), p(dbl))
        rho = {o["fluid"]["rho"] for o in layout if o.get("fluid")}
        assert len(rho) <= 1, f"one medium's density, got {sorted(rho)}"
        self.lib.s14_density(self.h, ctypes.c_double(rho.pop() if rho else 0.0))
        for i, o in enumerate(layout):
            self.lib.s14_object_floor(self.h, i, floor[i])
            fl = o.get("fluid") or {}
            dr, lf = fl.get("drag"), fl.get("lift")
            air = np.array([1.0 if dr else 0.0, *((dr["cd"], dr["area"], dr["min_speed"]) if dr else (0.0, 0.0, 0.0)),
                            1.0 if lf else 0.0, *((lf["area"], lf["radius"], lf["max"], lf["min_height"]) if lf else (0.0,) * 4),
                            fl.get("angular_damping", 0.0)], np.float64)
            self._keep_obj.append(air)
            self.lib.s14_object_air(self.h, i, p(air))
            bg, bpi = np.array(o.get("body_geoms", []), np.int32), np.array(body[i], np.int32)
            self._keep_obj += [bg, bpi]
            self.lib.s14_object_pairs(self.h, i, len(bg), p(bg), p(bpi))
        self.lib.s14_objobj(self.h, len(oo), p(abp))
        self.nobj = len(layout)

    def island(self, q, v, active=None, cap=1024):
        """the joint island at (q, v) (law14.h build_island): n (its dofs: the body's, then 6 per coupled object), J [nefc, n], aref, D,
        nefc_body, the coupling contacts (object, other: a body geom or -1 - b for object b, slot, dist, pos, frame), coupled [nobj]
        (each object's place in the island, -1 if not in it) and cones (the elliptic contacts: their first row, mu, friction)"""
        nobj = getattr(self, "nobj", 0)
        n_max = self.nv + 6 * nobj
        dims, J, aref, D = np.zeros(5, np.int32), np.zeros((cap, n_max)), np.zeros(cap), np.zeros(cap)
        ci, cd, cpl = np.zeros((cap, 3), np.int32), np.zeros((cap, 13)), np.zeros(max(nobj, 1), np.int32)
        cones = np.zeros((cap, 3))
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        assert q.shape == (self.nq + 7 * nobj,) and v.shape == (n_max,), (q.shape, v.shape)
        act = None if active is None else np.ascontiguousarray(active, np.uint8)
        rc = self.lib.s14_island(self.h, p(q), p(v), None if act is None else act.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), cap,
                                 p(dims), p(J), p(aref), p(D), p(ci), p(cd), p(cpl), p(cones))
        assert rc == 0, "over cap"
        n, nefc, k, nk = int(dims[0]), int(dims[1]), int(dims[3]), int(dims[4])
        return dict(n=n, J=J.ravel()[:nefc * n].reshape(nefc, n), aref=aref[:nefc], D=D[:nefc], nefc_body=int(dims[2]),
                    con=dict(obj=ci[:k, 0], other=ci[:k, 1], geom=ci[:k, 1], slot=ci[:k, 2], dist=cd[:k, 0], pos=cd[:k, 1:4],
                             frame=cd[:k, 4:13].reshape(k, 3, 3)),
                    coupled=cpl[:nobj], cones=dict(row0=cones[:nk, 0].astype(int), mu=cones[:nk, 1], fric=cones[:nk, 2]))

    def impact(self, q, v, active=None, cap=96):
        """The impact phase at (q, v) (law14.h impact_phase, its rounds): (v after it, fired contacts, PGS sweeps, converged, the
        impulses [3 nf]); self.last_impact_rows: the fired contacts' frame rows [3 nf, nv_all]; self.last_impact_A: the rounds' J M^-1 J'
        on the diagonal; self.last_impact_tau, self.last_impact_round, self.last_impact_lead: each fired contact's event's time before
        the substep's start, its round, and 1 if its touch set its round's event;
        self.last_impact_rounds, self.last_impact_capped: the rounds, and the contacts left closing at the cap"""
        nobj = getattr(self, "nobj", 0)
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        v1, out, pimp, JF, A = np.zeros_like(v), np.zeros(5, np.int32), np.zeros(cap), np.zeros((cap, len(v))), np.zeros(cap * cap)
        tau, rnd, who = np.zeros(cap // 3 + 1), np.zeros(cap // 3 + 1, np.int32), np.zeros(cap // 3 + 1, np.int32)
        lead = np.zeros(cap // 3 + 1, np.int32)
        act = None if active is None else np.ascontiguousarray(active, np.uint8)
        rc = self.lib.s14_impact(self.h, p(q), p(v), None if act is None else act.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                                 p(v1), p(out), p(pimp), cap, p(JF), p(A), p(tau), p(rnd), p(who), p(lead))
        assert rc >= 0, "over cap"
        nf = int(out[0])
        self.last_impact_rows = JF[:3 * nf]   # the fired contacts' frame rows (normal, the two tangents per contact)
        self.last_impact_A = A[:9 * nf * nf].reshape(3 * nf, 3 * nf)   # the rounds' J_F M^-1 J_F' on the diagonal
        self.last_impact_tau, self.last_impact_round, self.last_impact_who, self.last_impact_lead = tau[:nf], rnd[:nf], who[:nf], lead[:nf]
        self.last_impact_rounds, self.last_impact_capped = int(out[3]), int(out[4])
        return v1, nf, int(out[1]), bool(out[2]), pimp[:3 * nf]

    def contact_rows(self, q, obj, con, active=None):
        """object obj's body contact con (object_body_contacts' order) at its staged geometry: (its frame rows [3, nv_all] at the staged
        pos for both sides, its staged distance)"""
        q = np.ascontiguousarray(q, np.float64)
        rows, dist = np.zeros((3, getattr(self, "nv_all", self.nv + 6 * getattr(self, "nobj", 0)))), np.zeros(1)
        act = None if active is None else np.ascontiguousarray(active, np.uint8)
        rc = self.lib.s14_contact_rows(self.h, p(q), None if act is None else act.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                                       int(obj), int(con), p(rows), p(dist))
        assert rc == 0, f"no body contact {con} of object {obj}"
        return rows, float(dist[0])

    def set_reposition(self, on):
        """the impact law: move the positions onto the event-driven path after the impacts (law14.h impact_reposition; on by default)"""
        self.lib.s14_set_reposition(self.h, int(bool(on)))

    def set_touch_gap(self, dg):
        """The impact phase's first-touch group tolerance (m; touch14.h kTouchGap until set), for a sensitivity check"""
        self.lib.s14_set_touch_gap(self.h, ctypes.c_double(float(dg)))

    def set_impact_merge_tol(self, tol):
        """The impact phase drops a contact of a round whose rows the kept ones span (core/soft/x14/impact_merge14.h): the Schur
        fraction below which it is dropped, in [0, 1); 0 keeps every contact (the build's value until set)"""
        self.lib.s14_set_impact_merge_tol(self.h, ctypes.c_double(float(tol)))

    def merge_keep(self, A, depth, lead, tol, single=False):
        """impact_merge14.h's selection on a round's A [3 nf, 3 nf] alone, in double or (single) float as the device runs it: the kept
        contacts as a list of slots (depth [nf]: each contact's depth; lead: the slot of the round's leader, -1 for none)"""
        A, depth = np.ascontiguousarray(A, np.float64), np.ascontiguousarray(depth, np.float64)
        nf = len(depth)
        assert A.shape == (3 * nf, 3 * nf), A.shape
        self.lib.s14_impact_merge_keep.restype = ctypes.c_uint
        mask = self.lib.s14_impact_merge_keep(p(A), nf, p(depth), int(lead), ctypes.c_double(float(tol)), int(bool(single)))
        return [g for g in range(nf) if (mask >> g) & 1]

    def _dims_all(self):
        nobj = getattr(self, "nobj", 0)
        return nobj, self.nq + 7 * nobj, self.nv + 6 * nobj

    def displace(self, q, dq):
        """q moved by dq in its tangent coordinates (law14.h displace)"""
        _, nqa, nva = self._dims_all()
        q, dq = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(dq, np.float64)
        assert q.shape == (nqa,) and dq.shape == (nva,), (q.shape, dq.shape, nqa, nva)
        q1 = np.zeros_like(q)
        self.lib.s14_displace(self.h, p(q), p(dq), p(q1))
        return q1

    def qdiff(self, q0, q1):
        """the tangent from q0 to q1 to first order (displace's coordinates; a quaternion's 2 Im(conj(q0) q1))"""
        _, nqa, nva = self._dims_all()
        q0, q1 = np.ascontiguousarray(q0, np.float64), np.ascontiguousarray(q1, np.float64)
        assert q0.shape == (nqa,) and q1.shape == (nqa,), (q0.shape, q1.shape, nqa)
        t = np.zeros(nva)
        self.lib.s14_qdiff(self.h, p(q0), p(q1), p(t))
        return t

    def impact_state(self, q, v, active=None):
        """The impact phase as a state map (the substep's first step): (q after it: moved onto the event-driven path when an event
        before the substep's start fired, v after it, fired contacts)"""
        nobj, nqa, nva = self._dims_all()
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        assert q.shape == (nqa,) and v.shape == (nva,), (q.shape, v.shape, nqa, nva)
        q1, v1 = np.zeros_like(q), np.zeros_like(v)
        act = None if active is None else np.ascontiguousarray(active, np.uint8)
        assert act is None or act.shape == (nobj,), (act.shape, nobj)
        nf = self.lib.s14_impact_state(self.h, p(q), p(v), None if act is None else act.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                                       p(q1), p(v1))
        return q1, v1, int(nf)

    def impact_vjp(self, q, v, gq1, gv1, active=None, plant=0):
        """impact_state's reverse at (q, v), the selection held (core/soft/x14/impact_vjp14.h): gq1 the cotangent of q after it (tangent
        coordinates there), gv1 of v after it; (q's cotangent in its tangent coordinates, v's). plant: a test's control.
        self.last_vjp_kinds: the fired contacts separated, sticking and sliding at their impulses"""
        nobj, nqa, nva = self._dims_all()
        q, v = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(v, np.float64)
        gq1, gv1 = np.ascontiguousarray(gq1, np.float64), np.ascontiguousarray(gv1, np.float64)
        assert q.shape == (nqa,) and v.shape == (nva,), (q.shape, v.shape, nqa, nva)
        assert gq1.shape == (nva,) and gv1.shape == (nva,), (gq1.shape, gv1.shape, nva)
        qb, vb = np.zeros_like(gq1), np.zeros_like(v)
        act = None if active is None else np.ascontiguousarray(active, np.uint8)
        assert act is None or act.shape == (nobj,), (act.shape, nobj)
        kinds = np.zeros(3, np.int32)
        self.lib.s14_impact_vjp(self.h, p(q), p(v), None if act is None else act.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                                p(gq1), p(gv1), p(qb), p(vb), int(plant), p(kinds))
        self.last_vjp_kinds = tuple(int(x) for x in kinds)
        return qb, vb

    def coulomb(self, A, b, mu):
        """the exact Coulomb impulse alone (law14.h coulomb_impulse, the impact phase's tolerance): (p [3 nf], sweeps, converged)"""
        mu = np.ascontiguousarray(mu, np.float64)
        nf = len(mu)
        A, b = np.ascontiguousarray(A, np.float64).reshape(3 * nf, 3 * nf), np.ascontiguousarray(b, np.float64)
        pv, sw = np.zeros(3 * nf), np.zeros(1, np.int32)
        ok = self.lib.s14_coulomb(nf, p(A), p(b), p(mu), p(pv), p(sw))
        return pv, int(sw[0]), bool(ok)

    def substep(self, q, v, w, tau=None, fric=-1.0, active=None):
        """one substep of the body and, if set, the objects (active [nobj]: their per-world mask, all if None): (q, v, warm, stats [9]:
        ncon, nefc, nlim, niter, warm_used, ran_out, the impact phase's rounds, the contacts left closing at its cap, the objects solved with
        the body)"""
        nobj = getattr(self, "nobj", 0)
        nq, nv = self.nq + 7 * nobj, self.nv + 6 * nobj
        q1, v1, w1, st = np.zeros(nq), np.zeros(nv), np.zeros(nv), np.zeros(9, np.int32)
        q, v, w = (np.ascontiguousarray(x, np.float64) for x in (q, v, w))
        assert q.shape == (nq,) and v.shape == (nv,) and w.shape == (nv,), (q.shape, v.shape, w.shape, nq, nv)
        t = None if tau is None else p(np.ascontiguousarray(tau, np.float64))
        if active is None:
            self.lib.soft_substep(self.h, p(q), p(v), p(w), t, ctypes.c_double(fric), p(q1), p(v1), p(w1), p(st))
        else:
            act = np.ascontiguousarray(active, np.uint8)
            assert act.shape == (nobj,), (act.shape, nobj)
            self.lib.soft_substep_active(self.h, p(q), p(v), p(w), t, ctypes.c_double(fric), act.ctypes.data_as(ctypes.c_void_p),
                                         p(q1), p(v1), p(w1), p(st))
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
