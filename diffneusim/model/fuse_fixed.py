"""Fuse every FIXED (welded, 0-dof) body into the moving body it is rigidly attached to.

WHY. The engine's per-body sweeps (FK, ABA/CRBA/RNE, contact chains, the coupling env cache) loop over
EVERY body, and a welded body costs the same spatial transform + 6x6 inertia congruence per sweep as a
moving one. The full-body lane carries 156 bodies of which 128 are welded (27 moving + the world), and a
probe that appended leaf bodies measured ~28.7 ms of GPU time per body per training epoch, linear over
NB 156..356. MuJoCo removes such bodies at compile time
(`fusestatic`); this is the same compile step, done as a pure .dnmodel -> .dnmodel transform so the C++
engine is unchanged.

EXACT, NOT AN APPROXIMATION. A welded body moves rigidly with its target, so merging it is a change of
bookkeeping: its mass/COM/inertia join the target's by the parallel-axis theorem, every point stated in
its frame (muscle origin/insertion/via-points, moving-via polynomial coefficients, wrap geometry, contact
spheres, self-collision capsules) is re-expressed in the target's frame, and its moving children are
re-parented with the composed tree transform. DOF layout (qadr/vadr) is untouched, so q, qd and every
per-dof array mean exactly what they meant before. Results differ from the unfused model only by f64/f32
roundoff.

CONVENTIONS (core/kin/kinematic_tree.h, core/math/spatial.h): pose_i = pose_parent . T(pos_i, quat_i) .
T_joint(q); a joint axis is stated in the body's own frame; quaternions are [w,x,y,z]; inertia is mcI --
`com` in the body frame and `inertia` [Ixx,Iyy,Izz,Ixy,Ixz,Iyz] about the COM in body axes.

SCOPE, fail-fast. Only the fields the engine reads are carried; render-only fields (`visual_geoms`,
`render_couplings`, `render_path`) and `_`-prefixed metadata are dropped, because they index bodies the
fused file no longer has and the renderer reads the SOURCE .dnmodel anyway. Any key this module does not
know raises, so a new body-referencing field cannot be carried through silently un-remapped.
"""
import hashlib
import json
import math

import numpy as np

# The .dnmodel compute field that asks for the fusion (a computational option of the same physical
# model, like `precision` / `dynamics_backend`).
FIELD = "fuse_fixed_bodies"

_BODY_KEYS = {"parent", "joint", "joints", "axis", "quat", "pos", "qadr", "vadr", "mass", "com", "inertia",
              "damping", "name", "joint_name", "limited", "range", "d_lim", "stiffness", "limit", "ball_rom",
              "coupled"}
_TOP_COPY = {"precision", "contact_mode", "dynamics_backend", "fiber_precision", "muscle_coupling", "stick",
             "muscle_model", "passive", "armature", "millard", "millard_sets", "hyfydy", "gravity", "dt",
             "fiber_solve_tol", "fiber_warm_start", "muscle_imex", "coord_springs", "integrator", "name"}
_TOP_DROP = {"visual_geoms", "render_couplings", FIELD,
             "muscles_stub"}   # export metadata written by the exporter, read by nothing
# A muscle carries its source's own scalar spellings (Song gainprm, OpenSim property names, ...; see
# read_muscle_scalars in core/io/dnmodel.h), too many and too open-ended to list. So a muscle key is COPIED
# when it references no body at all (checked recursively, _mentions_body), TRANSFORMED when it is one of
# the geometric keys, and anything else that names a body fails.
_MUSCLE_GEOM = {"origin", "insertion", "path", "wrap"}
_MUSCLE_DROP = {"render_path"}
_WRAP_KEYS = {"type", "body", "radius", "center", "p1", "p2", "seg", "sidesite", "sidesite_body"}
_CONTACT_GEOM_KEYS = {"type", "body", "center", "radius", "render_group", "render_rgba"}
_SHAPE_KEYS = {"body", "radius", "center", "p0", "p1"}


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _unit(q):
    q = np.asarray(q, dtype=np.float64)
    n = math.sqrt(float(q @ q))
    assert abs(n - 1.0) < 1e-9, f"non-unit quaternion {q.tolist()} (|q|={n})"
    return q / n


def _mentions_body(v):
    if isinstance(v, dict):
        return any(k == "body" or k.endswith("_body") or _mentions_body(x) for k, x in v.items())
    if isinstance(v, list):
        return any(_mentions_body(x) for x in v)
    return False


def _is_fixed(b):
    return b.get("joint") == "fixed" and "joints" not in b and "coupled" not in b


def fuse_fixed_bodies(jm):
    """Return (fused_dnmodel_dict, body_map). body_map[i] = (new_index, pos, quat): old body i is rigidly
    attached to new body `new_index` at pose (pos, quat) in that body's frame (identity for survivors)."""
    jm = json.loads(json.dumps(jm))                      # deep copy, JSON types only
    bodies = jm["bodies"]
    n = len(bodies)
    assert int(jm.get("nbody", n)) == n
    for i, b in enumerate(bodies):
        unknown = set(b) - _BODY_KEYS
        assert not unknown, f"body {i} ({b.get('name')}): unknown keys {sorted(unknown)} -- classify them in fuse_fixed.py"
        assert b["parent"] < i, f"body {i}: parent {b['parent']} is not earlier in the list (tree order required)"

    # target[i] = the surviving (old) body i is welded to; (tp[i], tq[i]) = pose of i in target's frame.
    target = [0] * n
    tp = [None] * n
    tq = [None] * n
    for i, b in enumerate(bodies):
        p = b["parent"]
        if _is_fixed(b) and p >= 0:
            target[i] = target[p]
            tp[i] = tp[p] + _rot(tq[p]) @ np.asarray(b["pos"], dtype=np.float64)
            tq[i] = _unit(_qmul(tq[p], _unit(b["quat"])))
        else:
            target[i] = i
            tp[i] = np.zeros(3)
            tq[i] = np.array([1.0, 0.0, 0.0, 0.0])
    survivors = [i for i in range(n) if target[i] == i]
    new_of = {old: k for k, old in enumerate(survivors)}
    body_map = [(new_of[target[i]], tp[i], tq[i]) for i in range(n)]

    def point(old_body, x):
        """(new body index, point re-expressed in its frame) for point x stated in old_body's frame."""
        k, p, q = body_map[old_body]
        return k, (p + _rot(q) @ np.asarray(x, dtype=np.float64)).tolist()

    def vector(old_body, v):
        _, _, q = body_map[old_body]
        return (_rot(q) @ np.asarray(v, dtype=np.float64)).tolist()

    # --- bodies: survivors, re-parented, with the composite inertia of everything welded to them ---
    new_bodies = []
    for s in survivors:
        b = dict(bodies[s])
        p = b["parent"]
        if p >= 0:
            b["parent"] = new_of[target[p]]
            b["pos"] = (tp[p] + _rot(tq[p]) @ np.asarray(b["pos"], dtype=np.float64)).tolist()
            b["quat"] = _unit(_qmul(tq[p], _unit(b["quat"]))).tolist()
        members = [i for i in range(n) if target[i] == s]
        m_tot, first = 0.0, np.zeros(3)
        parts = []
        for i in members:
            bi = bodies[i]
            m = float(bi["mass"])
            R = _rot(tq[i])
            c = tp[i] + R @ np.asarray(bi["com"], dtype=np.float64)
            Ixx, Iyy, Izz, Ixy, Ixz, Iyz = (float(v) for v in bi["inertia"])
            Ic = R @ np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]]) @ R.T
            parts.append((m, c, Ic))
            m_tot += m
            first += m * c
        com = first / m_tot if m_tot > 0.0 else np.asarray(bodies[s]["com"], dtype=np.float64)
        I = np.zeros((3, 3))
        for m, c, Ic in parts:
            d = c - com
            I += Ic + m * (float(d @ d) * np.eye(3) - np.outer(d, d))
        b["mass"] = m_tot
        b["com"] = com.tolist()
        b["inertia"] = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
        new_bodies.append(b)

    out = {}
    for k, v in jm.items():
        if k in _TOP_DROP or k.startswith("_"):
            continue
        if k in _TOP_COPY:
            out[k] = v
        elif k in ("nbody", "bodies", "muscles", "contact", "self_collision"):
            pass                                          # rebuilt below
        else:
            raise AssertionError(f"top-level key {k!r} is not classified in fuse_fixed.py")
    out["nbody"] = len(new_bodies)
    out["bodies"] = new_bodies

    # --- muscles: every body-local point and moving-via polynomial re-expressed in the target frame ---
    if "muscles" in jm:
        muscles = []
        for mi, mu in enumerate(jm["muscles"]):
            nm = {}
            for k, v in mu.items():
                if k in _MUSCLE_GEOM or k in _MUSCLE_DROP:
                    continue
                assert not _mentions_body(v), f"muscle {mi} ({mu.get('name')}): key {k!r} names a body -- classify it"
                nm[k] = v
            for end in ("origin", "insertion"):
                if end in mu:
                    assert set(mu[end]) == {"body", "pos"}, (mi, end, sorted(mu[end]))
                    kb, x = point(mu[end]["body"], mu[end]["pos"])
                    nm[end] = {"body": kb, "pos": x}
            if "path" in mu:
                path = []
                for v in mu["path"]:
                    ob = v["body"]
                    on = {"active": v["active"]} if "active" in v else {}   # on a coordinate, frame-free
                    v = {k: x for k, x in v.items() if k != "active"}
                    if "off" in v:
                        assert set(v) == {"body", "off"}, (mi, sorted(v))
                        kb, x = point(ob, v["off"])
                        path.append({"body": kb, "off": x, **on})
                    elif "curve" in v:
                        assert set(v) == {"body", "cdof", "curve"} and all(len(r) == 6 for r in v["curve"]), (mi, sorted(v))
                        kb = point(ob, [0.0, 0.0, 0.0])[0]
                        path.append({"body": kb, "cdof": v["cdof"], "curve": [[r[0], point(ob, r[1])[1], *(vector(ob, c) for c in r[2:])]
                                                                              for r in v["curve"]], **on})
                    else:
                        assert set(v) in ({"body", "cdof", "coef"}, {"body", "cdof", "coef", "range"}), (mi, sorted(v))
                        assert len(v["coef"]) == 5
                        kb, c0 = point(ob, v["coef"][0])          # the constant term is a point
                        coef = [c0] + [vector(ob, c) for c in v["coef"][1:]]   # higher terms are vectors
                        path.append({"body": kb, "cdof": v["cdof"], "coef": coef, **({"range": v["range"]} if "range" in v else {}), **on})   # the interval is on the coordinate, frame-free
                nm["path"] = path
            if "wrap" in mu:
                wraps = []
                for w in mu["wrap"]:
                    unknown = set(w) - _WRAP_KEYS
                    assert not unknown, (mi, sorted(unknown))
                    nw = {k: w[k] for k in ("type", "radius", "seg") if k in w}
                    kb, _ = point(w["body"], [0.0, 0.0, 0.0])
                    nw["body"] = kb
                    for key in ("center", "p1", "p2"):
                        if key in w:
                            nw[key] = point(w["body"], w[key])[1]
                    if "sidesite" in w:
                        ks, x = point(w["sidesite_body"], w["sidesite"])
                        nw["sidesite_body"], nw["sidesite"] = ks, x
                    wraps.append(nw)
                nm["wrap"] = wraps
            muscles.append(nm)
        out["muscles"] = muscles

    # --- ground contact spheres ---
    if "contact" in jm:
        c = dict(jm["contact"])
        geoms = []
        for g in c.get("geoms", []):
            unknown = set(g) - _CONTACT_GEOM_KEYS
            assert not unknown, sorted(unknown)
            ng = dict(g)
            ng["body"], ng["center"] = point(g["body"], g["center"])
            geoms.append(ng)
        c["geoms"] = geoms
        out["contact"] = c

    # --- self-collision capsules. A pair whose two shapes land on the SAME fused body is dropped: both
    # shapes now belong to one rigid composite, so their penalty force is internal (equal and opposite at
    # zero relative velocity) and cancels exactly; the loader also refuses a body-against-itself pair. ---
    dropped_pairs = 0
    if "self_collision" in jm:
        sc = dict(jm["self_collision"])
        assert set(sc) <= {"pairs", "params"}, sorted(sc)
        pairs = []
        for pr in sc["pairs"]:
            assert set(pr) == {"a", "b"}, sorted(pr)
            npr = {}
            for side in ("a", "b"):
                sh = pr[side]
                unknown = set(sh) - _SHAPE_KEYS
                assert not unknown, sorted(unknown)
                ns = {"radius": sh["radius"]}
                for key in ("center", "p0", "p1"):
                    if key in sh:
                        ns["body"], ns[key] = point(sh["body"], sh[key])
                npr[side] = ns
            if npr["a"]["body"] == npr["b"]["body"]:
                dropped_pairs += 1
                continue
            pairs.append(npr)
        assert pairs, "every self-collision pair fused onto one body; drop the self_collision block instead"
        sc["pairs"] = pairs
        out["self_collision"] = sc

    out["_fused_from"] = {
        "nbody_source": n,
        "dropped_self_collision_pairs": dropped_pairs,
        "body_map": [[k, [float(x) for x in p], [float(x) for x in q]] for k, p, q in body_map],
    }
    return out, body_map


def fused_text(jm):
    """The fused .dnmodel as canonical JSON text (sorted keys; float repr round-trips f64 exactly)."""
    fused, _ = fuse_fixed_bodies(jm)
    return json.dumps(fused, sort_keys=True, separators=(",", ":"))


def content_tag(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]
