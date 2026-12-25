"""Shared .dnrec writer + engine forward-kinematics for the renderers (humanoid + full-body).

The .dnrec binary: MAGIC ``b"JPLY"``, ``uint32`` version + ``uint32`` header length, a JSON header
(scene / dt / bodies / channel layout), then the float32 frame blocks. ``fk_poses`` walks a dnmodel
body tree (free / ball / hinge / slide joints) to world poses; ``write_dnrec`` packs the per-frame
channels (pose, qvel, optional mtu_poly / activation / contact) into the binary the viewer reads.

Torch-free on purpose: a renderer can build geometry + poses without importing the GPU bridge.
"""
import json
import math
import struct

import os
from diffneusim.options import OPTIONS as _OPT
import numpy as np

from diffneusim.model import joint_curve

MAGIC = b"JPLY"



# The record format's extensions: .dnrec, and .jplay, its earlier name (the same format and magic: the paper's stored records).
# The body format likewise: .dnmodel, and .jmodel.
RECORD_SUFFIXES = (".dnrec", ".jplay")
MODEL_SUFFIXES = (".dnmodel", ".jmodel")


def is_record(path):
    return str(path).lower().endswith(RECORD_SUFFIXES)


def muscle_l_opt(mu):
    """`optimal_fiber_length` for one muscle dict, whichever spelling the .dnmodel uses.

    A muscle declares its scalars EITHER as MuJoCo's positional `gainprm`
    [F_max, l_opt, l_slack, v_max, W, C, N, K, E_REF] OR with the source's own names -- OpenSim's and
    Hyfydy's. The C++ loader handles both; python consumers that re-read the raw JSON
    did not, and every one of them reached for `mu["gainprm"][1]`. A converted Hyfydy/OpenSim model has
    no `gainprm` at all, so that read is a KeyError -- which is how the H1622 smoke test failed.

    Use this instead of indexing `gainprm`. Same value, both spellings, one place to fix.
    """
    if "gainprm" in mu:
        return float(mu["gainprm"][1])
    v = mu.get("optimal_fiber_length")
    assert v is not None, (
        f"muscle {mu.get('name', '?')!r} declares neither `gainprm` nor `optimal_fiber_length`; "
        "a .dnmodel muscle must carry one of the two forms (MuJoCo's gainprm or the source's own names)")
    return float(v)


def muscle_f_max(mu):
    """`max_isometric_force` for one muscle dict, whichever spelling the .dnmodel uses.

    Same two forms as muscle_l_opt: MuJoCo's positional `gainprm[0]` or the source's own name.
    The render path needs it for PCSA = Fmax/sigma_max, and it was the LAST
    positional read left after the l_opt sweep -- which only looked for `[1]`, so every converted model
    still died with KeyError: 'gainprm' when the viewer tried to draw its muscles.
    """
    if "gainprm" in mu:
        return float(mu["gainprm"][0])
    v = mu.get("max_isometric_force")
    assert v is not None, (
        f"muscle {mu.get('name', '?')!r} declares neither `gainprm` nor `max_isometric_force`")
    return float(v)


def muscle_f_maxes(jm):
    """`max_isometric_force` for every muscle, in file order."""
    return [muscle_f_max(mu) for mu in jm["muscles"]]


def muscle_l_opts(jm):
    """`optimal_fiber_length` for every muscle, in file order."""
    return [muscle_l_opt(mu) for mu in jm["muscles"]]


def muscle_route(mu):
    """The points one muscle is drawn through, from its origin to its insertion: [{"body", "off"} or {"body", "cdof", "coef"
    or "curve"}, ...], each with "active" where it is on the path over an interval of a coordinate only; None where its model states none, and then
    a record leaves the muscle out."""
    if mu.get("path"):
        return mu["path"]
    # RENDER-ONLY geometry that a polynomial-path model may still carry. Its length is NOT the
    # polynomial's length -- for a muscle whose stated route was stripped of its wrapping the two
    # disagree by centimetres -- so it draws the muscle and must never feed a measurement.
    if mu.get("render_path"):
        return mu["render_path"]
    if "origin" not in mu:
        # A `path_poly` muscle carries LENGTH as a polynomial in the coordinates it crosses and
        # no spatial route at all -- enough for the dynamics, but there is nothing to draw. It is
        # dropped from the render rather than faked, so a missing muscle in the picture means
        # "this model states no geometry for it", not "the renderer lost it".
        return None
    return [{"body": mu[end]["body"], "off": mu[end]["pos"]} for end in ("origin", "insertion")]


def drawn_routes(jm):
    """The routes of the muscles that a record of this model draws, in the order of its rows."""
    return [route for route in map(muscle_route, jm.get("muscles") or []) if route is not None]


def route_at_zero(route):
    """[(body, [x, y, z])] of a route with every coordinate at 0, the pose of the model's file"""
    from diffneusim.model.joint_curve import place
    return [(p["body"], p["off"] if "off" in p else place(p["curve"], 0.0) if "curve" in p else p["coef"][0]) for p in route
            if "active" not in p or p["active"]["range"][0] <= 0.0 < p["active"]["range"][1]]


def _dnmodel_module():
    """diffneusim.model.dnmodel: the one .dnmodel reader, torch-free"""
    from diffneusim.model import dnmodel
    return dnmodel


def load_dnmodel(path):
    """Parse a `.dnmodel` (JSON + comments) into a dict: diffneusim.model.read_model, the one reader."""
    return _JM.parse(path)


_JM = _dnmodel_module()


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def quat_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    assert n > 0
    axis = axis / n
    s = math.sin(0.5 * float(angle))
    return np.array([math.cos(0.5 * float(angle)), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def quat_rotate(q, v):
    w, x, y, z = q
    u = np.array([x, y, z], dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_R(q):
    """[w, x, y, z] quat -> 3x3 rotation matrix (f64; the render-side companion to quat_mul/quat_rotate).
    Exporters use a SEPARATE quat_to_R (same math, MJCF-export dialect)."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=np.float64)


def fk_closure(jm, want):
    """Ancestor closure of `want`, ascending. Pass to fk_poses(..., subset=) to skip bodies nobody reads.

    Body order is topological (a parent always has a lower index -- fk_poses already relies on it to read
    poses[parent] while filling in order), so ascending order of the closure is a valid evaluation order.
    """
    bodies = jm["bodies"]
    need = set()
    for b in want:
        i = int(b)
        while i >= 0:
            need.add(i)
            i = int(bodies[i]["parent"])
    return sorted(need)


def fk_poses(jm, q, subset=None):
    """World poses (n_body, 7) = [pos(3), quat(4)] per body.

    `subset` = an fk_closure() list: evaluate ONLY those bodies and leave the rest NaN. Same math, just
    skipping poses the caller never reads -- the full-body IK residual reads 8 bodies whose closure is 25 of
    156, and it runs ~200 FK per frame, so this is a 6x whole-retarget win. NaN (not zero) so an accidental
    read of a skipped body propagates visibly instead of looking like a body at the origin.
    """
    bodies = jm["bodies"]
    poses = (np.zeros((len(bodies), 7), dtype=np.float64) if subset is None
             else np.full((len(bodies), 7), np.nan, dtype=np.float64))
    # RENDER-ONLY kinematic couplings (physics ignores this top-level key, like `visual_geoms`): a body
    # pinned to `fixed` for the dynamics but whose VISUAL mesh should track a coupling joint (the full-body
    # patella -- pinned for stability, muscle handled by moving via-points, but the kneecap mesh must follow
    # the knee to match the muscle).
    rc = jm.get("render_couplings", {})
    v2q = {int(b["vadr"]): int(b["qadr"]) for b in bodies if b.get("vadr") is not None and b.get("qadr") is not None}
    for i in (range(len(bodies)) if subset is None else subset):
        body = bodies[i]
        parent = int(body["parent"])
        if parent >= 0:
            pp = poses[parent, :3]
            pq = poses[parent, 3:7]
        else:
            pp = np.zeros(3, dtype=np.float64)
            pq = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rcpl = rc.get(str(i))
        if rcpl is not None:                                   # draw at the coupled pose: q_coupled =
            base_p = pp + quat_rotate(pq, np.asarray(rcpl["pos"], dtype=np.float64))   # sum coef[k]*theta^k,
            base_q = normalize_quat(quat_mul(pq, normalize_quat(rcpl["quat"])))        # theta = q[qadr(cdof)]
            coef = np.asarray(rcpl["coef"], dtype=np.float64)
            theta = float(q[v2q.get(int(rcpl["cdof"]), int(rcpl["cdof"]))])
            qc = float((coef * theta ** np.arange(coef.shape[0])).sum())
            axis = np.asarray(rcpl["axis"], dtype=np.float64)
            if rcpl["joint"] in ("revolute", "hinge"):
                poses[i, :3] = base_p
                poses[i, 3:7] = normalize_quat(quat_mul(base_q, quat_axis_angle(axis, qc)))
            elif rcpl["joint"] in ("slide", "prismatic"):
                poses[i, :3] = base_p + quat_rotate(base_q, axis * qc)
                poses[i, 3:7] = base_q
            else:
                raise AssertionError(f"render_coupling joint {rcpl['joint']}")
            continue
        cp = body.get("coupled")
        if cp is not None:                                     # PHYSICS coupled ("mimic") joint: q_dep =
            local_p = np.asarray(body["pos"], dtype=np.float64)  # sum coef[k]*q_master^k, driven scalar joint
            local_q = normalize_quat(body["quat"])
            base_p = pp + quat_rotate(pq, local_p)
            base_q = normalize_quat(quat_mul(pq, local_q))
            theta = float(q[int(cp["master_qadr"])])
            if "curve" in cp:                                    # or a piecewise polynomial of it
                qc = float(joint_curve.value(cp["curve"], theta))
            else:
                coef = np.asarray(cp["coef"], dtype=np.float64)
                qc = float((coef * theta ** np.arange(coef.shape[0])).sum())
            axis = np.asarray(body["axis"], dtype=np.float64)
            if body["joint"] in ("revolute", "hinge"):
                poses[i, :3] = base_p
                poses[i, 3:7] = normalize_quat(quat_mul(base_q, quat_axis_angle(axis, qc)))
            elif body["joint"] in ("slide", "prismatic"):
                poses[i, :3] = base_p + quat_rotate(base_q, axis * qc)
                poses[i, 3:7] = base_q
            else:
                raise AssertionError(f"coupled joint {body['joint']}")
            continue
        local_p = np.asarray(body["pos"], dtype=np.float64)
        local_q = normalize_quat(body["quat"])
        base_p = pp + quat_rotate(pq, local_p)
        base_q = normalize_quat(quat_mul(pq, local_q))
        qa = int(body["qadr"])
        if "joints" in body:
            # compound joint: ordered scalar primitive stack T_J = T_0(q0)...T_{n-1},
            # primitive 0 nearest the parent, body frame AFTER the last primitive.
            # Accumulate the joint transform (R_j, p_j) in the parent-attach frame.
            assert "joint" not in body, "a body has either 'joint' or 'joints'"
            rj = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            pj = np.zeros(3, dtype=np.float64)
            off = 0
            for prim in body["joints"]:
                ptype = prim["type"]
                axis = np.asarray(prim["axis"], dtype=np.float64)
                if ptype in ("hinge", "revolute"):
                    rk = quat_axis_angle(axis, q[qa + off])
                    pk = np.zeros(3, dtype=np.float64)
                elif ptype in ("slide", "prismatic"):
                    rk = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    pk = axis * q[qa + off]
                else:
                    raise AssertionError(f"unknown compound primitive {ptype}")
                # T_J <- T_J . T_k : p_j += R_j p_k ; R_j = R_j R_k.
                pj = pj + quat_rotate(rj, pk)
                rj = quat_mul(rj, rk)
                off += 1
            out_p = base_p + quat_rotate(base_q, pj)
            out_q = normalize_quat(quat_mul(base_q, rj))
            poses[i, :3] = out_p
            poses[i, 3:7] = out_q
            continue
        joint = body["joint"]
        if joint == "fixed":
            out_p, out_q = base_p, base_q
        elif joint == "free":
            # compose the body attach frame (base_p/base_q = parent o quat_tree/pos_tree) with the free
            # joint's (pos, quat), matching the engine chain-FK. The old code used the raw free pos/quat
            # and dropped quat_tree -> a model whose root quat_tree != identity (myoLeg26's +90deg-about-x
            # y-up->z-up map) rendered LYING DOWN. base_q=identity models (ant) are unchanged.
            out_p = base_p + quat_rotate(base_q, q[qa:qa + 3].astype(np.float64))
            out_q = normalize_quat(quat_mul(base_q, q[qa + 3:qa + 7]))
        elif joint == "ball":
            out_p = base_p
            out_q = normalize_quat(quat_mul(base_q, q[qa:qa + 4]))
        elif joint in ("revolute", "hinge"):
            out_p = base_p
            out_q = normalize_quat(quat_mul(base_q, quat_axis_angle(body["axis"], q[qa])))
        elif joint in ("slide", "prismatic"):
            out_p = base_p + quat_rotate(base_q, np.asarray(body["axis"], dtype=np.float64) * q[qa])
            out_q = base_q
        else:
            raise AssertionError(f"unknown joint {joint}")
        poses[i, :3] = out_p
        poses[i, 3:7] = out_q
    return poses


def com_track(jm, pose):
    """Whole-body centre of mass per frame -> (T, 1, 3), from the render pose (T, nbody, 7) + the dnmodel
    body masses/com offsets. Pure kinematics (mass-weighted world body-COMs), for the viewer's COM-trail
    overlay -- no engine/physics needed, works for any pose trajectory."""
    pose = np.asarray(pose, np.float64)
    bodies = jm["bodies"]
    m = np.array([float(b.get("mass", 0.0)) for b in bodies])
    lc = np.array([b.get("com", [0.0, 0.0, 0.0]) for b in bodies], float)   # per-body LOCAL com offset
    M = float(m.sum())
    assert M > 0.0, "dnmodel has zero total mass; cannot compute COM"
    T = pose.shape[0]
    out = np.zeros((T, 1, 3))
    for t in range(T):
        wc = np.array([pose[t, b, :3] + quat_rotate(pose[t, b, 3:7], lc[b]) for b in range(len(bodies))])
        out[t, 0] = (m[:, None] * wc).sum(axis=0) / M
    return out.astype(np.float32)


SELFCOL_RENDER_GROUP = 7          # its own group so the collider can be toggled off in the viewer
CONTACT_RGB = (1.0, 0.58, 0.04)   # the contact balls' colour unless the model names another


def selfcol_shown():
    """Whether renders SHOW the self-collision colliders by default: off in every
    render unless explicitly asked for -- the translucent capsules overlapped the limbs oddly. They
    are still written into the .dnrec and listed in its header's geom_groups_default (the file bytes do not depend on
    this preference), and the offline renderer (renderer.make_scene: to_mp4 / snapshot / strobe) drops the group;
    DN_RENDER_SELFCOL=1, or naming the group in --geom-groups, shows them."""
    return _OPT.get("DN_RENDER_SELFCOL") == "1"


def _quat_from_z_to(v):
    """Unit quaternion taking local +z onto the unit vector v (shortest arc)."""
    c = float(v[2])
    if c > 1 - 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    if c < -1 + 1e-12:
        return [0.0, 1.0, 0.0, 0.0]                 # 180 deg about x
    ax = np.cross([0.0, 0.0, 1.0], v)
    sq = np.sqrt((1 + c) * 2)
    q = np.array([sq * 0.5, ax[0] / sq, ax[1] / sq, ax[2] / sq])
    return [float(x) for x in q / np.linalg.norm(q)]


def render_bodies_from_visual_geoms(jm):
    """Build the write_dnrec `bodies` list (one {name, geoms} per engine body) from the .dnmodel's
    top-level ``visual_geoms`` block, the SINGLE source of render geometry, carried WITH the model.

    Fail-fast on purpose (no fallback): a model with no ``visual_geoms`` or zero geoms is a
    hard error, NOT a cue to synthesize placeholder spheres. Synthesizing "dots" from mass/COM is exactly
    the recurring bug this replaces: a physics model must not render as fake geometry. Add the real
    capsules/spheres to the model instead.
    """
    assert "visual_geoms" in jm, (
        "dnmodel has no 'visual_geoms' block: the renderer needs real per-body geometry carried in the "
        "model (add the body's capsules, spheres, boxes or meshes to it). Refusing to synthesize placeholder spheres.")
    vg = jm["visual_geoms"]
    assert len(vg) == len(jm["bodies"]), (len(vg), len(jm["bodies"]))
    size_len = {"capsule": 2, "sphere": 1, "box": 3, "ellipsoid": 3, "cylinder": 2}   # type -> expected len(size)
    bodies = []
    for i, v in enumerate(vg):
        geoms = [dict(g) for g in v.get("geoms", [])]
        for g in v.get("geoms", []):
            t = g.get("type")
            if t == "mesh":
                # STL mesh: an .stl file (absolute, or relative to the package) drawn under the body frame
                # by TRS(pos, quat, scale). The renderer loads the raw mesh via meshes.load_stl.
                assert isinstance(g.get("file"), str) and g["file"], f"body {i}: mesh geom needs a 'file' path"
                assert len(g.get("scale", [])) == 3, f"body {i}: mesh geom needs scale[3]"
            else:
                assert t in size_len, f"body {i}: unsupported visual geom type {t!r} (mesh or one of {sorted(size_len)})"
                assert len(g.get("size", [])) == size_len[t], f"body {i}: {t} size must have {size_len[t]} element(s)"
            assert len(g.get("pos", [])) == 3 and len(g.get("quat", [])) == 4 and len(g.get("rgba", [])) == 4, \
                f"body {i}: each visual geom needs pos[3], quat[4], rgba[4]"
            if "group" in g:
                group = int(g["group"])
                assert group >= 0 and float(g["group"]) == float(group), f"body {i}: geom group must be a non-negative int"
        bodies.append({"name": v.get("name", f"B{i}"), "geoms": geoms})

    # Optional contact-visual overlay. Physics still consumes only contact.{body,center,radius};
    # render_group/render_rgba are renderer metadata so collision spheres can stay in a separate
    # toggleable group while being visible in ordinary renders.
    contact = jm.get("contact", {})
    for gi, g in enumerate(contact.get("geoms", []) if isinstance(contact, dict) else []):
        if "render_group" not in g:
            continue
        assert g.get("type") == "sphere", f"contact geom {gi}: renderable contact geoms must be sphere"
        body = int(g["body"])
        assert 0 <= body < len(bodies), f"contact geom {gi}: body index out of range"
        group = int(g["render_group"])
        assert group >= 0 and float(g["render_group"]) == float(group), (
            f"contact geom {gi}: render_group must be a non-negative int")
        rgba = g.get("render_rgba", [*CONTACT_RGB, 0.78])
        assert len(rgba) == 4, f"contact geom {gi}: render_rgba must be rgba[4]"
        # render_radius is a display-only size (physics still uses the true contact radius). Real
        # contact spheres are often ~1cm, which is nearly invisible and occluded by the limb geom; a
        # slightly larger render_radius lets the collider be seen as a distinct marker.
        render_radius = float(g.get("render_radius", g["radius"]))
        assert render_radius > 0.0, f"contact geom {gi}: render_radius must be > 0"
        bodies[body]["geoms"].append({
            "type": "sphere",
            "size": [render_radius],
            "pos": [float(x) for x in g["center"]],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "rgba": [float(x) for x in rgba],
            "group": group,
            "collider": "sphere",
        })
    # SELF-COLLISION overlay, same idea as the contact one above: collision-only shapes drawn into a
    # separate group so they can be toggled. Unlike the contact spheres this needs no per-geom opt-in --
    # a self_collision block exists only to constrain the body, and "how big is the collider" is a
    # question you answer by looking at it. Set DN_RENDER_SELFCOL=0 to leave them out of the file; renders hide
    # them by default either way (renderer.make_scene; see selfcol_shown).
    #
    # A shape is a segment plus a radius; the renderer's capsule is built along local +z and centred, so
    # p0 -> p1 becomes a capsule at the midpoint rotated from +z onto (p1 - p0). p0 == p1 is a sphere,
    # which is what a zero-length capsule is.
    if _OPT.get("DN_RENDER_SELFCOL", "1") != "0":
        seen = set()
        for pair in jm.get("self_collision", {}).get("pairs", []):
            for side in ("a", "b"):
                sh = pair[side]
                key = (sh["body"], tuple(sh["p0"]), tuple(sh["p1"]), sh["radius"])
                if key in seen:                      # the same shape appears in several pairs
                    continue
                seen.add(key)
                b_i = int(sh["body"])
                assert 0 <= b_i < len(bodies), f"self_collision: body index {b_i} out of range"
                p0 = np.asarray(sh["p0"], float); p1 = np.asarray(sh["p1"], float)
                seg = p1 - p0
                L = float(np.linalg.norm(seg))
                g = {"pos": [float(x) for x in (p0 + p1) * 0.5],
                     "rgba": [0.20, 0.85, 1.00, 0.12], "group": SELFCOL_RENDER_GROUP,
                     "collider": "self"}
                if L < 1e-9:
                    g.update(type="sphere", size=[float(sh["radius"])], quat=[1.0, 0.0, 0.0, 0.0])
                else:
                    g.update(type="capsule", size=[float(sh["radius"]), L * 0.5],
                             quat=_quat_from_z_to(seg / L))
                bodies[b_i]["geoms"].append(g)

    total = sum(len(b["geoms"]) for b in bodies)
    assert total > 0, "visual_geoms is present but empty (0 geoms): nothing to render"
    return bodies


def render_bodies_from_objects(jm):
    """The model's free objects (its "objects" block; diffneusim.objects: the format) as `bodies` for write_dnrec, in the block's order. Each is marked
    `free`: cameras, shadows and footprints go by the other bodies, not by a ball that flies off (DnRec.figure)."""
    from diffneusim.objects import object_of
    out = []
    for i, e in enumerate(jm.get("objects", [])):
        o = object_of(e, i)
        out.append({"name": o.name, "free": True, "geoms": [{"type": o.geom, "size": list(o.size), "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0],
                                                             **{k: e[k] for k in ("rgba", "material") if k in e}}]})
    return out


def default_geom_groups(bodies):
    # every group present, the self-collider's included: this is WRITTEN into the .dnrec header, so it must not
    # depend on a render preference (a re-eval would stop being byte-identical to the pinned
    # rollouts). The self-collider is hidden at RENDER time instead (renderer.make_scene, selfcol_shown).
    groups = sorted({int(g.get("group", 0)) for b in bodies for g in b.get("geoms", [])})
    return groups if groups else [0]


def motion_half_extent(pose, floor=2.5, margin=1.5):
    """Ground-patch half-extent that ENCLOSES the motion's x/y reach, so a translating clip keeps a
    floor under it (the writer's default patch is fixed at 2.0). `floor` = minimum half-extent,
    `margin` = padding beyond the farthest body. Pass the result as `write_dnrec(ground_half_extent=)`."""
    px, py = pose[:, :, 0], pose[:, :, 1]
    reach = max(abs(float(px.max())), abs(float(px.min())), abs(float(py.max())), abs(float(py.min())))
    return max(floor, reach + margin)


def write_dnrec(path, pose, qvel, mtu_poly, activation, contact, bodies, dt, scene="fullbody_contact",
                qpos=None, lce_source=None, ground_half_extent=None,
                caption=None, camera=None, root_index=None,
                model=None, provenance=None, z=None, tau=None, act=None, reward=None, com=None, ground_rgba=None, skybox=None,
                muscle_force=None, contact_body=None):
    """Write a .dnrec physical trace. `lce_source` records the PROVENANCE of the l_ce slot in the
    activation channel [A, radius_vol, l_mtu, l_ce]: "sim" = real simulated fiber
    length (physical MTU state); "render_default_l_opt" = a render-only default derived from the
    muscle's optimal fiber length (NOT physical -- training/analysis must not treat it as fiber state);
    None = no muscles / no l_ce written. Consumers that need physical MTU state assert
    header["lce_source"] == "sim". `ground_half_extent` overrides the default 2.0 ground patch (use
    `motion_half_extent(pose)` to enclose a translating clip) -- no post-write header re-pack needed.

    `caption` (optional list[str]) and `camera` (optional dict with yaw/pitch/dist[,z_lift]) stamp
    header["caption"] / header["camera"] so a producer can declare its own on-screen caption and camera
    framing instead of relying on the viewer's built-in per-scene tables (hud.SCENE_CAPTIONS,
    camera.SCENE_CAM) -- those tables are generic fallbacks, used only when a clip omits these
    fields. `root_index` (optional int, index into `bodies`) declares which body the viewer's live
    readouts treat as "the" root/base (e.g. forward-speed); omitted -> the viewer defaults to body 0.
    All three default to None (omitted from the header), so existing callers/clips are unaffected.

    SELF-CONTAINED RECORD (v2): `model` embeds the FULL .dnmodel dict into
    header["model"] so the clip replays AND renders standalone (no companion .dnmodel); `provenance` is a
    free-form dict (producer/git_sha/...). The extra STATE channels are the record's full sim state:
    `z` (stiction anchor, (frames, nz)), `tau` (applied generalized force, (frames, nv) -- the control
    input a torque run needs for exact replay), `act` (raw policy action, (frames, na)), `reward`
    ((frames,)), `muscle_force` ((frames, muscles), newtons). `contact_body` names the body of each contact point
    (header["contact_body"]). Each is written only when given. Presence of ANY v2 field (model/provenance/z/tau/act/
    reward/muscle_force) stamps format version 2; otherwise version stays 1 (byte-compatible with pre-v2 clips).
    All v2 params default to None, so existing callers/clips are unaffected."""
    assert lce_source in (None, "sim", "render_default_l_opt"), lce_source
    pose = np.asarray(pose, dtype="<f4")
    if qpos is None:
        qpos = np.zeros((pose.shape[0], 0), dtype="<f4")
    qpos = np.asarray(qpos, dtype="<f4")
    qvel = np.asarray(qvel, dtype="<f4")
    mtu_poly = np.asarray(mtu_poly, dtype="<f4")
    activation = np.asarray(activation, dtype="<f4")
    contact = np.asarray(contact, dtype="<f4")
    frames, nb, _ = pose.shape
    assert nb == len(bodies)
    assert qpos.shape[0] == frames
    assert qvel.shape[0] == frames
    assert mtu_poly.shape[0] == frames
    assert activation.shape[0] == frames
    assert contact.shape[0] == frames
    stride = nb * 7
    nq = qpos.shape[1]
    nv = qvel.shape[1]
    nm = mtu_poly.shape[1]
    poly_stride = mtu_poly.shape[2]
    channels = {
        "pose": {"offset": 0, "stride_floats": 7, "count": nb},
        "qpos": {"offset": stride, "stride_floats": 1, "count": nq},
    }
    blocks = [pose.reshape(frames, nb * 7), qpos.reshape(frames, nq)]
    stride += nq
    channels.update({
        "qvel": {"offset": stride, "stride_floats": 1, "count": nv},
    })
    blocks.append(qvel.reshape(frames, nv))
    stride += nv
    if z is not None:                                    # stiction anchor state (v2 replay); (frames, nz)
        z = np.asarray(z, dtype="<f4"); assert z.shape[0] == frames, (z.shape, frames)
        z = z.reshape(frames, -1); nz = z.shape[1]
        channels["z"] = {"offset": stride, "stride_floats": 1, "count": nz}
        blocks.append(z); stride += nz
    channels["mtu_poly"] = {"offset": stride, "stride_floats": poly_stride, "count": nm}
    blocks.append(mtu_poly.reshape(frames, nm * poly_stride))
    stride += nm * poly_stride
    # The activation channel carries its OWN count. It equals nm for every artifact built with the render
    # geometry, but a LIGHT one (DN_DNREC_MTU=0, rl_env_render.light_muscle_channels) has no
    # polylines and still has one activation row per muscle. The header already declares the two counts
    # separately; only this line used to tie them together.
    na = int(activation.shape[1])
    assert nm in (0, na), f"mtu_poly has {nm} muscles but activation has {na}"
    channels["activation"] = {"offset": stride, "stride_floats": 4, "count": na}
    blocks.append(activation.reshape(frames, na * 4))
    stride += na * 4
    if contact.shape[1] > 0:
        channels["contact"] = {"offset": stride, "stride_floats": 7, "count": contact.shape[1]}
        blocks.append(contact.reshape(frames, contact.shape[1] * 7))
        stride += contact.shape[1] * 7
    if com is not None:                                  # whole-body COM track (T,1,3) for the COM-trail overlay
        com = np.asarray(com, dtype="<f4").reshape(frames, 3)
        channels["com"] = {"offset": stride, "stride_floats": 3, "count": 1}
        blocks.append(com); stride += 3
    for _name, _arr in (("tau", tau), ("act", act), ("reward", reward), ("muscle_force", muscle_force)):  # v2 record channels
        if _arr is None:
            continue
        a = np.asarray(_arr, dtype="<f4"); assert a.shape[0] == frames, (_name, a.shape, frames)
        a = a.reshape(frames, -1); c = a.shape[1]
        channels[_name] = {"offset": stride, "stride_floats": 1, "count": c}
        blocks.append(a); stride += c
    header = {
        "scene": scene,
        "dt": float(dt),
        "n_frames": int(frames),
        "n_bodies": int(nb),
        "bodies": bodies,
        "geom_groups_default": default_geom_groups(bodies),
        "ground": {"z": 0.0, "half_extent": 2.0 if ground_half_extent is None else float(ground_half_extent),
                   "rgba": [0.42, 0.43, 0.48, 1.0] if ground_rgba is None else [float(x) for x in ground_rgba]},
        "frame": {"stride_floats": int(stride), "channels": channels},
    }
    if skybox is not None:                                   # (rgb1, rgb2), the backdrop's top and horizon colours (render.py)
        rgb1, rgb2 = ([float(x) for x in c] for c in skybox)
        assert len(rgb1) == 3 and len(rgb2) == 3, skybox
        header["skybox"] = {"rgb1": rgb1, "rgb2": rgb2}
    if lce_source is not None:
        header["lce_source"] = lce_source
    if contact_body is not None:
        assert len(contact_body) == contact.shape[1], (len(contact_body), contact.shape)
        header["contact_body"] = [str(k) for k in contact_body]
    if caption is not None:
        assert isinstance(caption, (list, tuple)) and all(isinstance(x, str) for x in caption), caption
        header["caption"] = list(caption)
    if camera is not None:
        assert isinstance(camera, dict) and {"yaw", "pitch", "dist"} <= set(camera), camera
        header["camera"] = {k: float(v) for k, v in camera.items()}
    if root_index is not None:
        ri = int(root_index)
        assert float(root_index) == float(ri) and 0 <= ri < len(bodies), (root_index, len(bodies))
        header["root_index"] = ri
    if model is not None:                                # embed the full .dnmodel -> self-contained (v2)
        assert isinstance(model, dict) and "bodies" in model, "model must be the parsed .dnmodel dict"
        header["model"] = model
    if provenance is not None:
        assert isinstance(provenance, dict), provenance
        header["provenance"] = provenance
    # Presence of ANY v2 field bumps the format version; else stay v1 (byte-IDENTICAL to old clips:
    # v1 keeps no header "version" key, as before; the struct prefix carries the version for both).
    version = 2 if any(x is not None for x in (model, provenance, z, tau, act, reward, muscle_force)) else 1
    if version == 2:
        header["version"] = 2
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", version, len(hb)))
        f.write(hb)
        f.write(np.concatenate(blocks, axis=1).astype("<f4").tobytes())
    return path


def load_dnrec(path):
    """Read a .dnrec back into numpy (torch-free) -- the record-consumer side of the format (analysis,
    replay). Returns dict(header, model, dt, n_frames, version, channels). `model` is the embedded
    .dnmodel dict (v2) or None (v1 -> a .dnmodel must be supplied separately). `channels[name]` is
    (frames, count) for scalar-stride channels (qpos/qvel/z/tau/act/reward) or (frames, count,
    stride_floats) for structured ones (pose=7, activation=4, contact=7, mtu_poly). Handles both v1 and
    v2 clips."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == MAGIC, (raw[:4],)
    version, hlen = struct.unpack_from("<II", raw, 4)
    assert version in (1, 2), f"unsupported .dnrec version {version}"
    header = json.loads(raw[12:12 + hlen])
    fr = header["frame"]; stride = int(fr["stride_floats"]); nfr = int(header["n_frames"])
    flat = np.frombuffer(raw[12 + hlen:], dtype="<f4").reshape(nfr, stride)
    channels = {}
    for name, spec in fr["channels"].items():
        off, sf, cnt = int(spec["offset"]), int(spec["stride_floats"]), int(spec["count"])
        block = flat[:, off:off + cnt * sf]
        channels[name] = block.reshape(nfr, cnt) if sf == 1 else block.reshape(nfr, cnt, sf)
    return dict(header=header, model=header.get("model"), dt=float(header["dt"]),
                n_frames=nfr, version=version, channels=channels)


def set_provenance(path, extra):
    """Merge `extra` (a JSON-serializable dict) into a v2 `.dnrec` header's ``provenance`` block, in
    place -- folds a record's non-state metadata (training curve / eval log / wall-time / n_env /
    stiction params) INTO the single self-contained file so no companion `.npz` is needed.
    Rewrites the file: the JSON header length changes and shifts the frame offset,
    so the float32 frame block is read then written back verbatim (byte-for-byte)."""
    path = str(path)
    assert is_record(path), path
    assert isinstance(extra, dict), extra
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == MAGIC, (raw[:4],)
    version, hlen = struct.unpack_from("<II", raw, 4)
    assert version == 2, f"provenance requires a v2 record (with model/state); got version {version}"
    header = json.loads(raw[12:12 + hlen])
    frames = raw[12 + hlen:]                               # float32 block -- preserved verbatim
    header.setdefault("provenance", {}).update(extra)
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", version, len(hb)))
        f.write(hb)
        f.write(frames)
    return path


def set_task(path, task):
    """Stamp a steering record's TASK into its `.dnrec` header (header["task"]), in place, so the renderer draws the live map and
    the task readout (hud.task_track). `task`: {"mode": "target" | "schedule" | "straight" | "random", "label": str, "targets":
    [[x, y], ...] (metres in the start pose's frame, x ahead, y left), "radius": m, "speeds": [m/s per waypoint] (optional),
    "schedule": [[t_s, deg_left], ...] or [[t_s, deg_left, v], ...] (a per-segment speed), "v_fixed": m/s, "footsteps": per
    frame [p0x, p0y, p1x, p1y, heading, provisional, left] (WORLD, TASKWALK_FOOTSTEPS; optional, required for "random": the
    plan is the only map a random command has)}. The frame block is preserved byte-for-byte (as set_provenance)."""
    path = str(path)
    assert is_record(path), path
    assert isinstance(task, dict) and task.get("mode") in ("target", "schedule", "straight", "random"), task
    if task["mode"] == "target":
        assert task.get("targets") and all(len(t) == 2 for t in task["targets"]), task
    if task["mode"] == "schedule":
        assert task.get("schedule") and all(len(t) in (2, 3) for t in task["schedule"]), task
    if task["mode"] == "random":
        assert task.get("footsteps") and all(len(r) == 7 for r in task["footsteps"]), task
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == MAGIC, (raw[:4],)
    version, hlen = struct.unpack_from("<II", raw, 4)
    header = json.loads(raw[12:12 + hlen])
    frames = raw[12 + hlen:]
    header["task"] = task
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", version, len(hb)))
        f.write(hb)
        f.write(frames)
    return path


def load_record(path):
    """Read a recorded rollout as a canonical numpy dict from EITHER a v2 `.dnrec` record OR a legacy
    `.npz` -- the migration bridge. A consumer swaps `np.load(p)` -> `load_record(p)`
    and reads the same keys regardless of format, so producer/consumer migration is order-independent and
    dropping the `.npz` later is transparent. Canonical keys (present when the record carries them):
    `q` (=qpos), `qd` (=qvel), `z`, `lce`, `activation` (the A scalar), `action`, `reward`, `tau`, `dt`, `muscle_force`,
    `contact_force` and `contact_witness` (frames, 3 per point), `contact_body` (a name per point),
    and `model` (the embedded .dnmodel, `.dnrec` v2 only). A `.npz` is returned key-for-key as written."""
    path = str(path)
    if not is_record(path):
        with np.load(path) as z:                          # legacy .npz: pass through verbatim
            return {k: z[k] for k in z.files}
    d = load_dnrec(path)
    ch = d["channels"]
    out = {"dt": d["dt"]}
    if d["model"] is not None:
        out["model"] = d["model"]
    if "qpos" in ch: out["q"] = ch["qpos"]
    if "qvel" in ch: out["qd"] = ch["qvel"]
    if "z" in ch: out["z"] = ch["z"]
    if "activation" in ch:                                # activation channel = [A, radius_vol, l_mtu, l_ce]
        out["activation"] = ch["activation"][:, :, 0]     # the A scalar (what the .npz stored)
        if d["header"].get("lce_source") == "sim":        # l_ce is a real fiber state only if sim-provenance
            out["lce"] = ch["activation"][:, :, 3]
    if "tau" in ch: out["tau"] = ch["tau"]
    if "act" in ch: out["action"] = ch["act"]
    if "reward" in ch: out["reward"] = ch["reward"].reshape(d["n_frames"])
    if "muscle_force" in ch: out["muscle_force"] = ch["muscle_force"]
    if "contact" in ch:                                   # unpack the contact channel [witness3, force3, fn]
        c = ch["contact"]                                 # (nc, 7); RAW engine force -- the swing/stance
        nf = d["n_frames"]                                # legibility floor is a RENDER-time skip, not stored
        out["contact_witness"] = c[:, :, 0:3].reshape(nf, -1)
        out["contact_force"] = c[:, :, 3:6].reshape(nf, -1)
        if "contact_body" in d["header"]: out["contact_body"] = list(d["header"]["contact_body"])
    prov = d["header"].get("provenance", {})              # layer-4 metadata
    if prov:
        out["provenance"] = prov
        # Fold the training telemetry (curve/eval_log/n_env/steps_num/train_wall/reset_height/stick_*)
        # to top-level so a metadata consumer reads the SAME keys whether the record is a `.npz` (keys
        # are top-level) or a self-contained `.dnrec` (keys live under provenance.training).
        for k, v in prov.get("training", {}).items():
            out[k] = np.asarray(v) if isinstance(v, list) else v
    return out
