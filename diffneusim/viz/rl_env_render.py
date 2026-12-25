"""Render a saved eval rollout (q-trajectory, from an .npz or an in-memory dict) to a self-contained `.dnrec`, for the shipped
full-body muscle bodies and the Unitree G1 (DNMODEL_ENVS), or from any body file (dnmodel_path; diffneusim.viz.write_record).

Physics is not re-solved: `q` (T, nq) is the engine's own trajectory; this runs forward kinematics (viz.dnrec_io.fk_poses) to
per-body world poses, attaches the body file's visual geoms (its `visual_geoms` block, through the one build_from_dnmodel builder),
and packs a `.dnrec`, which diffneusim.viz.to_mp4 or the viewer draws.

Overlays are never silently dropped: a body with muscles always gets the muscle channels (mtu_poly and activation from the
rollout's `activation`; an assert fires otherwise), and contact forces in the rollout (`contact_force` + `contact_witness`) are
always drawn as force arrows.

  python -m diffneusim.viz.rl_env_render fullbody ROLLOUT.npz OUT.dnrec
"""
import argparse
import math
import os
from diffneusim.options import OPTIONS as _OPT
import pathlib

import numpy as np

from diffneusim._paths import ROOT as ROOT  # the package directory
from diffneusim.model import joint_curve, model_dims
from diffneusim.viz.dnrec_io import (  # noqa: E402
    fk_poses, load_dnmodel, motion_half_extent, normalize_quat, quat_axis_angle, quat_rotate,
    render_bodies_from_objects, render_bodies_from_visual_geoms, write_dnrec)
from diffneusim.viz.dnrec_io import muscle_f_maxes, muscle_l_opt, muscle_route  # noqa: E402

# Muscle specific tension (peak isometric stress). Sets PCSA = Fmax/sigma_max and hence the derived belly
# VOLUME V = l_opt * PCSA when a muscle has no authored dnmodel "volume". This is the one knob that scales
# overall rendered muscle thickness; it is a visualization constant, not a sim value. 0.6 MPa fills the
# FULL-BODY (416 muscles) so the bellies read as packed muscle -- the round-balloon look that used to
# force thin muscles is gone now that the belly cross-section is FLATTENED (render.py muscle_aspect), so
# fatter muscles pack rather than bulge. Raise sigma for leaner muscles, lower it for bulkier.
MUSCLE_SIGMA_MAX = 6.0e5   # N/m^2


def _via_local(pt, qt, v2q=None, single_dof=None):
    """One path via-point's body-local position. FIXED site = {body, off}. MOVING site =
    {body, cdof, coef[K][3], optional range [lo, hi]} = polynomial in the coupling joint angle theta = q[qadr(cdof)], clamped to range. cdof is a
    VELOCITY index (vadr); with a Free base + Ball hips qadr != vadr, so we remap vadr->qadr (matches the
    engine). A multi-DOF (Ball/Free) coupling joint has NO scalar angle -> bake to the neutral offset
    coef[0] rather than read a quaternion component (matches the engine loader)."""
    if "off" in pt:
        return np.asarray(pt["off"], np.float64)
    cdof = int(pt["cdof"])
    if "curve" in pt:                                         # several polynomials [x0, c0 .. c4] of a hinge's or slide's coordinate
        return joint_curve.place(pt["curve"], float(qt[v2q.get(cdof, cdof) if v2q is not None else cdof]))
    coef = np.asarray(pt["coef"], np.float64)                 # (K, 3)
    if single_dof is not None and not single_dof.get(cdof, False):
        return coef[0]                                        # Ball/Free-coupled -> baked fixed
    qi = v2q.get(cdof, cdof) if v2q is not None else cdof     # vadr -> qadr
    theta = float(qt[qi])
    if "range" in pt:                                         # the fitted interval: held at the nearer end outside (muscle.h msite_hold)
        theta = min(max(theta, float(pt["range"][0])), float(pt["range"][1]))
    powers = theta ** np.arange(coef.shape[0])
    return (coef * powers[:, None]).sum(0)


def _via_local_rows(pt, q, v2q, single_dof):
    """`_via_local` for every frame at once: (3,) for a fixed or a baked site, (T, 3) for a moving one. The same numpy operations
    in the same order, each over T rows (theta ** arange(K), coef * powers, the sum over K), so every value is the per-frame one."""
    if "off" in pt:
        return np.asarray(pt["off"], np.float64)
    cdof = int(pt["cdof"])
    if "curve" in pt:
        return joint_curve.place(pt["curve"], q[:, v2q.get(cdof, cdof) if v2q is not None else cdof])
    coef = np.asarray(pt["coef"], np.float64)                 # (K, 3)
    if single_dof is not None and not single_dof.get(cdof, False):
        return coef[0]
    qi = v2q.get(cdof, cdof) if v2q is not None else cdof
    theta = q[:, qi]                                          # (T,) float64, the per-frame float(qt[qi])
    if "range" in pt:
        theta = np.minimum(np.maximum(theta, float(pt["range"][0])), float(pt["range"][1]))
    powers = theta[:, None] ** np.arange(coef.shape[0])       # (T, K)
    return (coef[None, :, :] * powers[:, :, None]).sum(1)


def _on_path(path, q, v2q):
    """(T, points): whether each point is on its muscle's path at each frame of q (T, nq), or None where all of them always are. A point with
    active = {cdof, range = [lo, hi]} is on it while lo <= q < hi (muscle.h section 2v)"""
    if not any("active" in pt for pt in path):
        return None
    on = np.ones((len(q), len(path)), bool)
    for s, pt in enumerate(path):
        if "active" in pt:
            d, (lo, hi) = int(pt["active"]["cdof"]), pt["active"]["range"]
            x = q[:, v2q.get(d, d) if v2q is not None else d]
            on[:, s] = (x >= lo) & (x < hi)
    return on


def _past_points_off(pts, on):
    """world points pts [n] of (3,) with those off the path (on (n,) false) put on the line between the path's own points beside them, so that a
    record's muscle keeps its number of points and is drawn, and measured, along the path that it has"""
    k = np.flatnonzero(on)
    x = np.stack(pts)
    return list(np.stack([np.interp(np.arange(len(pts)), k, x[k, a]) for a in range(3)], -1))


def _rowdot(x):
    """x . x of every row of x (T, n) through matmul's vector @ vector case, which calls the same BLAS dot (DOUBLE_dot) as the 1-D
    x.dot(x) inside np.linalg.norm, so sqrt(_rowdot(x)) is np.linalg.norm row by row, bitwise, on any BLAS. (A hand-written
    ((x0 x0 + x1 x1) + x2 x2) + x3 x3 is not: on Accelerate it differs at n = 4 in 15 % of rows.) Contiguous rows, or matmul
    takes its no-BLAS loop."""
    x = np.ascontiguousarray(x, np.float64)
    return np.matmul(x[:, None, :], x[:, :, None])[:, 0, 0]


def _qrot_rows(q, v):
    """dnrec_io.quat_rotate over rows: q (4,) or (T, 4) = [w, x, y, z], v (3,) or (T, 3). Operation for operation:
    v + (2 w) cross(u, v) + 2 cross(u, cross(u, v)), u in float64, 2 w in q's dtype (exact)."""
    w = q[..., 0]
    u = np.asarray(q[..., 1:4], np.float64)
    u, v = np.broadcast_arrays(u, np.asarray(v, np.float64))
    return v + (2.0 * w)[..., None] * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def _qmul_rows(a, b):
    """dnrec_io.quat_mul over rows: a, b (4,) or (T, 4); its four expressions, term for term."""
    aw, ax, ay, az = (a[..., k] for k in range(4))
    bw, bx, by, bz = (b[..., k] for k in range(4))
    return np.stack(np.broadcast_arrays(aw * bw - ax * bx - ay * by - az * bz,
                                        aw * bx + ax * bw + ay * bz - az * by,
                                        aw * by - ax * bz + ay * bw + az * bx,
                                        aw * bz + ax * by - ay * bx + az * bw), axis=-1).astype(np.float64)


def _qnormalize_rows(q):
    """dnrec_io.normalize_quat over rows: q / np.linalg.norm(q), the norm through _rowdot."""
    q = np.asarray(q, np.float64)
    if q.ndim == 1:
        return q / np.linalg.norm(q)
    return q / np.sqrt(_rowdot(q))[:, None]


def _qaxis_angle_rows(axis, angle):
    """dnrec_io.quat_axis_angle over rows of `angle` (T,): the axis normalised as there, sin / cos through math (as there; numpy's
    SIMD sin / cos is not libm's on every host)."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    assert n > 0
    axis = axis / n
    half = (0.5 * np.asarray(angle, np.float64)).tolist()
    s = np.array([math.sin(h) for h in half], np.float64)
    c = np.array([math.cos(h) for h in half], np.float64)
    return np.stack([c, axis[0] * s, axis[1] * s, axis[2] * s], axis=-1)


def fk_poses_rows(jm, Q):
    """dnrec_io.fk_poses (subset None) for every frame of Q (T, nq) at once: (T, n_body, 7) float64, each body's operations done over
    T rows in fk_poses' order (render couplings, physics-coupled joints, compound joints, fixed / free / ball / hinge / slide), so that
    every value is the per-frame one, bitwise (tests/test_viz_record.py)."""
    Q = np.asarray(Q, np.float64)
    T = Q.shape[0]
    bodies = jm["bodies"]
    poses = np.zeros((T, len(bodies), 7), dtype=np.float64)
    rc = jm.get("render_couplings", {})
    v2q = {int(b["vadr"]): int(b["qadr"]) for b in bodies if b.get("vadr") is not None and b.get("qadr") is not None}

    def coupled_angle(coef, theta):                    # float((coef * theta ** arange(K)).sum()) per row
        return (coef[None, :] * theta[:, None] ** np.arange(coef.shape[0])).sum(1)

    for i, body in enumerate(bodies):
        parent = int(body["parent"])
        if parent >= 0:
            pp, pq = poses[:, parent, :3], poses[:, parent, 3:7]
        else:
            pp, pq = np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        rcpl = rc.get(str(i))
        cp = body.get("coupled")
        if rcpl is not None or cp is not None:
            src = rcpl if rcpl is not None else body
            local_p = np.asarray(src["pos"], dtype=np.float64)
            base_p = pp + _qrot_rows(pq, local_p)
            base_q = _qnormalize_rows(_qmul_rows(pq, normalize_quat(src["quat"])))
            if rcpl is not None:
                coef = np.asarray(rcpl["coef"], dtype=np.float64)
                qc = coupled_angle(coef, Q[:, v2q.get(int(rcpl["cdof"]), int(rcpl["cdof"]))])
                axis, kind = np.asarray(rcpl["axis"], dtype=np.float64), rcpl["joint"]
            else:
                theta = Q[:, int(cp["master_qadr"])]
                qc = joint_curve.value(cp["curve"], theta) if "curve" in cp else coupled_angle(np.asarray(cp["coef"], dtype=np.float64), theta)
                axis, kind = np.asarray(body["axis"], dtype=np.float64), body["joint"]
            if kind in ("revolute", "hinge"):
                poses[:, i, :3] = base_p
                poses[:, i, 3:7] = _qnormalize_rows(_qmul_rows(base_q, _qaxis_angle_rows(axis, qc)))
            elif kind in ("slide", "prismatic"):
                poses[:, i, :3] = base_p + _qrot_rows(base_q, axis[None, :] * qc[:, None])
                poses[:, i, 3:7] = base_q
            else:
                raise AssertionError(f"coupled joint {kind}")
            continue
        local_p = np.asarray(body["pos"], dtype=np.float64)
        base_p = pp + _qrot_rows(pq, local_p)
        base_q = _qnormalize_rows(_qmul_rows(pq, normalize_quat(body["quat"])))
        qa = int(body["qadr"])
        if "joints" in body:
            assert "joint" not in body, "a body has either 'joint' or 'joints'"
            one = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            rj, pj = one, np.zeros(3, dtype=np.float64)
            for off, prim in enumerate(body["joints"]):
                axis, at = np.asarray(prim["axis"], dtype=np.float64), Q[:, qa + off]
                if prim["type"] in ("hinge", "revolute"):
                    rk, pk = _qaxis_angle_rows(axis, at), np.zeros(3, dtype=np.float64)
                elif prim["type"] in ("slide", "prismatic"):
                    rk, pk = one, axis[None, :] * at[:, None]
                else:
                    raise AssertionError(f"unknown compound primitive {prim['type']}")
                pj, rj = pj + _qrot_rows(rj, pk), _qmul_rows(rj, rk)
            poses[:, i, :3] = base_p + _qrot_rows(base_q, pj)
            poses[:, i, 3:7] = _qnormalize_rows(_qmul_rows(base_q, rj))
            continue
        joint = body["joint"]
        if joint == "fixed":
            out_p, out_q = base_p, base_q
        elif joint == "free":
            out_p = base_p + _qrot_rows(base_q, Q[:, qa:qa + 3])
            out_q = _qnormalize_rows(_qmul_rows(base_q, Q[:, qa + 3:qa + 7]))
        elif joint == "ball":
            out_p = base_p
            out_q = _qnormalize_rows(_qmul_rows(base_q, Q[:, qa:qa + 4]))
        elif joint in ("revolute", "hinge"):
            out_p = base_p
            out_q = _qnormalize_rows(_qmul_rows(base_q, _qaxis_angle_rows(body["axis"], Q[:, qa])))
        elif joint in ("slide", "prismatic"):
            out_p = base_p + _qrot_rows(base_q, np.asarray(body["axis"], dtype=np.float64)[None, :] * Q[:, qa][:, None])
            out_q = base_q
        else:
            raise AssertionError(f"unknown joint {joint}")
        poses[:, i, :3] = out_p
        poses[:, i, 3:7] = out_q
    return poses


def _fill_muscle_rows(mtu, activation, paths, pose, q, v2q, single_dof, act, rad_vol, lce, l_opt):
    """muscle_channels' per-frame loop, one muscle via-point at a time over all T frames. Fills `mtu` and `activation` in place with
    the values the loop writes:
    - the world point = pose[:, b, :3] + quat_rotate(pose quat, local), as the loop;
    - l_mtu = 0 + |d_0| + |d_1| + ... in segment order (Python's sum), |d| through _rowdot (np.linalg.norm's BLAS dot);
    - l_ce = the simulated one, or min(l_opt, 0.9 l_mtu); then clamped to [1e-4, l_mtu]."""
    T = pose.shape[0]
    for mi, path in enumerate(paths):
        mtu[:, mi, 0] = len(path)
        pts = []
        for s, pt in enumerate(path):
            b = int(pt["body"])
            world = pose[:, b, :3] + _qrot_rows(pose[:, b, 3:7], _via_local_rows(pt, q, v2q, single_dof))
            pts.append(world)
        on = _on_path(path, q, v2q)
        for t in () if on is None else np.flatnonzero(~on.all(1)):
            for s, x in enumerate(_past_points_off([p[t] for p in pts], on[t])):
                pts[s][t] = x
        for s, world in enumerate(pts):
            mtu[:, mi, 1 + s * 3: 4 + s * 3] = world
        l_mtu = np.zeros(T, np.float64)
        for i in range(len(pts) - 1):
            l_mtu = l_mtu + np.sqrt(_rowdot(pts[i + 1] - pts[i]))
        assert (l_mtu > 1e-6).all(), f"muscle {mi}: zero drawn MTU path length at frames {np.where(~(l_mtu > 1e-6))[0][:5]}"
        l_ce = lce[:, mi] if lce is not None else np.minimum(l_opt[mi], 0.9 * l_mtu)
        l_ce = np.minimum(np.maximum(l_ce, 1e-4), l_mtu)
        activation[:, mi, 0] = act[:, mi]
        activation[:, mi, 1] = rad_vol[mi]
        activation[:, mi, 2] = l_mtu
        activation[:, mi, 3] = l_ce


def dnrec_vec():
    """DN_DNREC_VEC: '1' (the default) builds a record's pose (fk_poses_rows) and muscle channels (_fill_muscle_rows) over all frames
    at once; '0' keeps the per-frame loops, which take over a minute for 300 frames of a 356-muscle body instead of about a second.
    Both write the same bytes (tests/test_viz_record.py)."""
    v = _OPT.get("DN_DNREC_VEC", "1")
    assert v in ("0", "1"), f"DN_DNREC_VEC={v!r} must be exactly '0' or '1'"
    return v == "1"


def light_muscle_channels(jm, data, T):
    """The activation channel WITHOUT the render geometry: `[A, 0, 0, l_ce]` and an EMPTY `mtu_poly`.

    WHY. Frame by frame, `muscle_channels` costs 44.5 s per 1000-frame start on the full body (290 muscles x 25 via-points
    x T), which is 83% of a `.dnrec`'s build time and ~67% of a sweep's non-step time
    -- and it is built for all 8 starts of every checkpoint while ONE start of ONE checkpoint is ever
    rendered. No analysis tool reads `mtu_poly`: `fb_vs_ref`, `pushoff_friction`, `brake_per_foot` and
    `leg_activation` take qpos / qvel / z / pose and `activation[..., 0]`.

    WHAT IS LOST, stated. Slots 1 and 2 of the activation channel -- `rad_vol` (the renderer's isovolumetric
    belly coefficient, a per-muscle CONSTANT recoverable from the model) and `l_mtu` (the drawn via-point
    arc length, which needs exactly the geometry this skips). `l_mtu` has one consumer,
    a manual energy analysis that is not in any sweep; it must be run against a
    FULL artifact. Slot 0 (`A`) and slot 3 (`l_ce`) come straight from the eval payload and are bit-identical
    to the full path.

    Gated by `DN_DNREC_MTU=0`; the default is 1 and every existing artifact is unchanged."""
    muscles = (jm or {}).get("muscles", [])
    M = len(muscles)
    act = np.zeros((T, M, 4), np.float32)
    if M:
        assert "activation" in data, f"a light .dnrec still needs the activation channel (has {list(data)})"
        act[..., 0] = np.asarray(data["activation"], np.float32)[:T]
        if data.get("lce") is not None:
            act[..., 3] = np.asarray(data["lce"], np.float32)[:T]
    lce_source = "sim" if data.get("lce") is not None else "render_default_l_opt"
    return np.zeros((T, 0, 7), np.float32), act, lce_source


def muscle_channels(jm, data, pose, *, kinematic_reference=False, reference_activation=0.3):
    """AUTO from the dnmodel `"muscles"`: draw each muscle as its FULL via-point polyline (the model's
    `path`: origin -> moving/fixed via-points -> insertion), NOT a straight origin->insertion line
    (which cuts through the limb). Moving via-points follow the coupling joint angle (see _via_local).
    Returns (mtu_poly[t,m]=[npts, p0(3), p1(3), ...], activation[t,m]=[A,rad_vol,l_mtu,l_ce]).
    `rad_vol` = V/pi (m^3), the isovolumetric belly coefficient: the renderer draws belly_r=sqrt(rad_vol/
    l_ce) so the belly bulges as the fiber shortens (V from an authored dnmodel "volume" or l_opt*Fmax/sigma).
    l_mtu is the actual drawn via-point arc length. l_ce is the muscle-belly (fiber) length that the
    `mtu` render mode uses to split the path into proximal tendon + belly + distal tendon. If the eval
    capture has a real simulated `lce`, use it. Otherwise (a kinematic reference has no fiber sim) fall
    back to the muscle's OPTIMAL FIBER LENGTH gainprm[1] (capped to 0.9*l_mtu). This matters: the old
    fallback set l_ce = l_mtu, which zeroed the tendons and drew every muscle as ONE uniform tube -- and
    at low activation that tube reads as a tendon. Using gainprm[1] gives a real belly/tendon split
    (thick fiber belly, thin series tendons)."""
    T = pose.shape[0]
    muscles = (jm or {}).get("muscles", [])
    if not muscles:
        return np.zeros((T, 0, 7), np.float32), np.zeros((T, 0, 4), np.float32), None
    q = np.asarray(data["q"], np.float64)                     # (T, nq) for moving via-point theta
    M = len(muscles)
    if "activation" in data:
        act = np.asarray(data["activation"], np.float64)      # (T, M)
    else:
        assert kinematic_reference, (
            "muscle model render input has no activation channel. Pass kinematic_reference=True only "
            "for non-dynamic reference clips that need visual muscle routing.")
        assert 0.0 <= reference_activation <= 1.0, reference_activation
        act = np.full((T, M), float(reference_activation), dtype=np.float64)
    assert act.shape[0] == T and act.shape[1] == M, \
        f"activation shape {act.shape} != (T={T}, M={M} muscles)"
    lce = None
    if "lce" in data:
        lce = np.asarray(data["lce"], np.float64)
        assert lce.shape == (T, M), f"lce shape {lce.shape} != (T={T}, M={M} muscles)"
    # moving-via theta = q[qadr(cdof)]; single-DOF joints only (Ball/Free -> baked fixed). Matches engine.
    v2q, single_dof = {}, {}
    for b in jm.get("bodies", []):
        va, qa, jt = b.get("vadr"), b.get("qadr"), b.get("joint")
        if va is not None and qa is not None:
            v2q[va] = qa
            single_dof[va] = jt in ("revolute", "hinge", "slide", "prismatic")

    drawable = [(m, muscle_route(m)) for m in muscles]
    skipped = [m["name"] for m, pa in drawable if pa is None]
    if skipped:
        print(f"[render] {len(skipped)} muscle(s) have a polynomial path and no geometry to draw "
              f"(e.g. {', '.join(skipped[:3])}); drawing the remaining {len(drawable) - len(skipped)}")
    muscles = [m for m, pa in drawable if pa is not None]
    paths = [pa for _, pa in drawable if pa is not None]
    if not paths:
        # Every muscle states its length as a polynomial, so the model has no muscle geometry at all.
        # Same empty-channel shape the no-muscle model returns above -- bones still draw.
        return np.zeros((T, 0, 7), np.float32), np.zeros((T, 0, 4), np.float32), None
    l_opt = [muscle_l_opt(m) for m in muscles]   # optimal fibre length (either .dnmodel spelling)
    # VOLUMETRIC belly radius (isovolumetric muscle): the belly cross-section A obeys A*l_ce = V, so the
    # drawn belly radius is sqrt(V/(pi*l_ce)) -- the belly BULGES as the fiber shortens and thins as it
    # lengthens, at constant volume V. V is a per-muscle constant: an authored dnmodel "volume" (m^3) when
    # present, else physiology V = l_opt * PCSA with PCSA = Fmax/sigma_max (peak force gainprm[0]). We pack
    # V/pi ("rad_vol", m^3) into the width slot; the renderer rebuilds belly & tendon radii from rad_vol +
    # the per-frame l_ce/l_mtu (slots 2,3). This replaces the old sqrt(Fmax) render radius: thickness is
    # now PHYSICAL (fiber-length coupled) while activation drives colour (+ a small active bulge) downstream.
    _g0 = np.array(muscle_f_maxes({"muscles": muscles}), np.float64)   # peak force Fmax (either spelling)
    _vol = np.array([float(m["volume"]) if m.get("volume") is not None
                     else lo * max(f0, 0.0) / MUSCLE_SIGMA_MAX
                     for m, lo, f0 in zip(muscles, l_opt, _g0)], np.float64)
    rad_vol = np.maximum(_vol, 1e-12) / np.pi              # V/pi (m^3); slot-1 volumetric coefficient
    # Provenance of the l_ce slot (dnrec-contract / write_dnrec): real simulated fiber length, or a
    # render-only default from optimal fiber length. Consumers assert "sim" for physical MTU state.
    lce_source = "sim" if lce is not None else "render_default_l_opt"
    maxpts = max(len(p) for p in paths)
    mtu = np.zeros((T, M, 1 + 3 * maxpts), np.float32)
    activation = np.zeros((T, M, 4), np.float32)
    if dnrec_vec():
        _fill_muscle_rows(mtu, activation, paths, pose, q, v2q, single_dof, act, rad_vol, lce, l_opt)
        return mtu, activation, lce_source
    for t in range(T):
        for mi, path in enumerate(paths):
            mtu[t, mi, 0] = len(path)
            pts = []
            for s, pt in enumerate(path):
                b = int(pt["body"])
                world = pose[t, b, :3] + quat_rotate(pose[t, b, 3:7], _via_local(pt, q[t], v2q, single_dof))
                pts.append(world)
            on = _on_path(path, q[t:t + 1], v2q)
            if on is not None and not on.all():
                pts = _past_points_off(pts, on[0])
            for s, world in enumerate(pts):
                mtu[t, mi, 1 + s * 3: 4 + s * 3] = world
            l_mtu = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
            # No simulated fiber length on a kinematic reference -> use the optimal fiber length
            # (gainprm[1]) capped below l_mtu so `mtu` mode renders a real belly/tendon split.
            l_ce = float(lce[t, mi]) if lce is not None else min(l_opt[mi], 0.9 * l_mtu)
            assert l_mtu > 1e-6, f"muscle {mi}: zero drawn MTU path length"
            # Real simulated l_ce can go slightly <0 or >l_mtu at extreme muscle states (e.g. a policy
            # that topples drives a fiber out of range); CLAMP for rendering rather than crash -- the
            # render is a visualization, not a correctness gate. (A kinematic reference's l_ce = l_opt
            # is always in-range, so this clamp is a no-op there.)
            l_ce = float(min(max(l_ce, 1e-4), l_mtu))
            activation[t, mi] = (float(act[t, mi]), float(rad_vol[mi]), l_mtu, l_ce)
    return mtu, activation, lce_source


def contact_visual_bottom_z(pose, bodies):
    """Minimum world z of renderable contact spheres per frame."""
    pose = np.asarray(pose, np.float64)
    collider_sites = []
    for bi, body in enumerate(bodies):
        for geom in body.get("geoms", []):
            if geom.get("collider") != "sphere":
                continue
            assert geom["type"] == "sphere", (bi, geom)
            assert len(geom["size"]) == 1, geom
            collider_sites.append((bi, np.asarray(geom["pos"], np.float64), float(geom["size"][0])))
    assert collider_sites, "ground-contact render requested, but the .dnrec bodies contain no collider spheres"
    out = np.empty(pose.shape[0], dtype=np.float64)
    for t in range(pose.shape[0]):
        zmin = np.inf
        for bi, local, radius in collider_sites:
            center = pose[t, bi, :3] + quat_rotate(pose[t, bi, 3:7], local)
            zmin = min(zmin, float(center[2] - radius))
        assert np.isfinite(zmin), zmin
        out[t] = zmin
    return out


def ground_pose_on_contact_spheres(pose, bodies, clearance=0.002):
    """Shift every body in z so one contact sphere reaches ground+clearance each frame.

    This is for kinematic reference playback only. It does not alter joint angles, body-relative
    geometry, or MTU routing; it just removes the global floor-offset error before writing `.dnrec`.
    """
    pose = np.asarray(pose, dtype=np.float64).copy()
    assert clearance >= 0.0, clearance
    bottom = contact_visual_bottom_z(pose, bodies)
    shift = float(clearance) - bottom
    pose[:, :, 2] += shift[:, None]
    grounded = contact_visual_bottom_z(pose, bodies)
    assert np.allclose(grounded, clearance, atol=5e-7), (grounded.min(), grounded.max(), clearance)
    return pose.astype(np.float32), shift.astype(np.float32)


# NOTE: the stance/swing legibility floor -- suppress a contact arrow where the foot is not really on
# the ground (a swing/airborne foot carries a ~0.5 N penalty residual + a shear fx, stance is 100s-1000s
# N) -- is applied at RENDER time now (viz/render.py CONTACT_NORMAL_MIN_N), NOT baked into the stored
# channel. The record keeps the RAW engine force so .dnrec contact_force round-trips bit-exact.


def contact_channels(data, T):
    """AUTO from the eval npz: contact_force + contact_witness are (T, 3*nc). Store the RAW engine
    contact per point: contact[t,ci] = [witness(3), force(3), 0]. The stance/swing legibility floor
    (skip the arrow when the normal-z force < CONTACT_NORMAL_MIN_N) is a RENDER-time decision
    (viz/render._draw_contact_arrows), NOT baked in here -- so the record keeps the full force and the
    .dnrec contact_force round-trips bit-exact."""
    if "contact_force" not in data or "contact_witness" not in data:
        return np.zeros((T, 0), np.float32)
    cf = np.asarray(data["contact_force"], np.float64)
    cw = np.asarray(data["contact_witness"], np.float64)
    nc = cf.shape[1] // 3
    if nc == 0 or cf.shape[0] != T:
        return np.zeros((T, 0), np.float32)
    contact = np.zeros((T, nc, 7), np.float32)
    contact[:, :, 0:3] = cw[:, : nc * 3].reshape(T, nc, 3)
    contact[:, :, 3:6] = cf[:, : nc * 3].reshape(T, nc, 3)
    return contact


def build_from_dnmodel(dnmodel_path, scene, q):
    """Model-agnostic builder for ANY .dnmodel-backed env: load the model, pull its VISUAL geoms
    (model-owned, see render_bodies_from_visual_geoms), and run forward-kinematics (fk_poses handles
    free/ball/hinge/slide/compound joints) over the q-trajectory `q` (T, nq). Whether the model carries
    muscles, compound joints, etc. is read straight from `jm` downstream (muscle_channels) -- this
    builder never branches on env identity, only on the dnmodel path + scene label it's given. The model's free
    objects become bodies after its own when `q` holds their coordinates after the body's, as Data.q does (7 each)."""
    jm = load_dnmodel(dnmodel_path)
    bodies = render_bodies_from_visual_geoms(jm)   # model-owned visual geometry
    q = np.asarray(q, np.float64)
    pose = (fk_poses_rows(jm, q) if dnrec_vec() else np.stack([fk_poses(jm, q[t]) for t in range(len(q))])).astype(np.float32)
    things, nq = render_bodies_from_objects(jm), model_dims(jm)[0]
    if things and q.shape[1] == nq + 7 * len(things):
        free = q[:, nq:].reshape(-1, 7).copy()
        assert free[:, 3:].any(axis=1).all(), "q: a free object's quaternion is 0"
        free[:, 3:] = _qnormalize_rows(free[:, 3:])        # as fk_poses does with the body's own
        pose = np.concatenate([pose, free.reshape(len(q), -1, 7).astype(np.float32)], axis=1)
        bodies = bodies + things
    return pose, bodies, scene, jm, q.astype(np.float32)


# .dnmodel path + scene label per model-backed env. build_from_dnmodel is the single loader for ALL of
# these (dispatch is purely this path+scene pair) -- a new model-backed env is just a new entry here,
# never a new builder function.
DNMODEL_ENVS = {
    # the Unitree G1 (mjlab's G1): rigid, its visual meshes in the dnmodel
    "unitree_g1": (ROOT / "models" / "unitree_g1.dnmodel", "unitree_g1_track"),
    # full-body: the body file is the FULLBODY_DNMODEL option (the run's body, as the trainer sets it), so the render matches the
    # model that was trained; it has no default (the build stops if it is unset)
    "fullbody": ((ROOT / "models" / _OPT["FULLBODY_DNMODEL"]) if _OPT.get("FULLBODY_DNMODEL") else None, "fullbody_rl"),
}


def _build_for_env(env_name, q):
    """Dispatch env_name -> (pose, bodies, scene, jm, qpos) from a q-trajectory (T, nq): the path+scene
    table above -- no per-model branching in the build logic itself (that lives in build_from_dnmodel, identical for every
    entry in DNMODEL_ENVS)."""
    dnmodel_path, scene = DNMODEL_ENVS[env_name]
    assert dnmodel_path is not None, (f"{env_name}: the FULLBODY_DNMODEL option is not set; it names the body file (a shipped body, "
                                      "diffneusim.model.bodies())")
    return build_from_dnmodel(dnmodel_path, scene, q)


SUPPORTED = set(DNMODEL_ENVS)  # envs this builder can turn into a self-contained .dnrec


# The reference ghost's look: a red-tinted, semi-transparent copy of the body overlaid on the policy
# in the same scene, not a separate panel, so the eye compares each limb in place. One value for every producer.
GHOST_RGBA = (0.92, 0.22, 0.20, 0.35)


def render_npz_to_dnrec(env_name, source, out_dnrec, *, kinematic_reference=False,
                        ground_contact=False, scene_name=None, ghost_ref_q=None, caption=None, ground_rgba=None,
                        dnmodel_path=None, terrain=None):
    """Build ONE self-contained v2 `.dnrec` (poses + qvel + muscle + contact + embedded MODEL + full
    state) from an eval rollout. `source` is either an eval-rollout `.npz` PATH or an in-memory DICT of
    the same arrays (q, qd, z, lce, activation, ...), so a record path can produce the `.dnrec` DIRECTLY
    with no intermediate `.npz`.

    `ghost_ref_q` (T,nq): optional phase-synced REFERENCE qpos trajectory. When given (dnmodel envs only),
    a translucent second body-set posed at the reference is appended so the render shows the policy
    (opaque) tracking the clip (ghost). Muscle/contact channels index the FIRST (policy) bodies, so they
    are unaffected by the appended ghost bodies. The ghost is drawn in GHOST_RGBA (red, alpha 0.35). `terrain`: a terrain build's
    static boxes (diffneusim.model.terrain.boxes), drawn as the world body's box geoms in the floor's colour. `caption`
    (optional list[str]) is stamped on the clip's HUD (write_dnrec). `dnmodel_path` builds from that body file instead of
    env_name's table entry (diffneusim.viz.write_record: states from any simulator); env_name then only labels the provenance."""
    if isinstance(source, (str, pathlib.Path)):
        with np.load(source) as _z:
            data = {k: _z[k] for k in _z.files}
    else:
        data = dict(source)
    dt = float(data["dt"]) if "dt" in data else 1.0 / 60.0
    if dnmodel_path is None:
        pose, bodies, scene, jm, qpos = _build_for_env(env_name, data["q"])
    else:
        pose, bodies, scene, jm, qpos = build_from_dnmodel(dnmodel_path, scene_name or "fullbody_rl", data["q"])
    T, nb, _ = pose.shape
    if ground_contact:
        assert False, "ground_contact (the y-up myoleg26 reference playback) is not part of DiffNeuSim"
        pose, ground_shift = ground_pose_on_contact_spheres(pose, bodies)
    else:
        ground_shift = np.zeros(T, dtype=np.float32)
    qd = data["qd"].astype(np.float32) if "qd" in data else np.zeros((T, 0), dtype=np.float32)
    qvel = qd if qd.shape[0] == T else np.zeros((T, 0), dtype=np.float32)
    # DN_DNREC_MTU=0 skips the render geometry (see light_muscle_channels). Default 1 = unchanged.
    _mtu_flag = _OPT.get("DN_DNREC_MTU", "1")
    assert _mtu_flag in ("0", "1"), f"DN_DNREC_MTU={_mtu_flag!r} must be exactly '0' or '1'"
    if _mtu_flag == "1":
        mtu_poly, activation, lce_source = muscle_channels(jm, data, pose, kinematic_reference=kinematic_reference)
    else:
        assert not kinematic_reference, "a kinematic reference clip is render-only; it needs the full channel"
        mtu_poly, activation, lce_source = light_muscle_channels(jm, data, T)
    contact = contact_channels(data, T)                          # auto from npz, masked to real contact
    n_model_muscles = len((jm or {}).get("muscles", []))
    if n_model_muscles > 0 and _mtu_flag == "1":                 # anti-"muscle got dropped" guard
        assert mtu_poly.shape[1] == n_model_muscles, (
            f"{scene}: model declares {n_model_muscles} muscles but built {mtu_poly.shape[1]} polylines "
            f"-- muscle overlay would be dropped. eval npz needs 'activation' (has {list(data)}).")
    px, py = pose[:, :, 0], pose[:, :, 1]
    ground_half = motion_half_extent(pose, floor=3.0, margin=2.0)
    # v2 self-contained record: embed the model (so the clip replays + renders
    # standalone) + carry the extra sim-state channels the npz held. All optional -> a rollout without these keys writes exactly as before.
    _opt = lambda k: (data[k].astype(np.float32) if k in data else None)  # noqa: E731
    prov = {"producer": f"rl_env_render:{env_name}", "scene": scene_name or scene}
    # REFERENCE GHOST overlay: append a translucent second body-set posed at the phase-synced reference
    # qpos, so the render shows the policy (opaque) vs the clip it is tracking (ghost). Policy bodies stay
    # first (indices 0..nb-1) so muscle via-point / contact indexing is unchanged.
    if ghost_ref_q is not None and jm is not None:
        import copy as _copy
        assert len(ghost_ref_q) == T, (len(ghost_ref_q), T)
        ref_pose = (fk_poses_rows(jm, np.asarray(ghost_ref_q, dtype=np.float64)) if dnrec_vec() else
                    np.stack([fk_poses(jm, np.asarray(ghost_ref_q[t], dtype=np.float64)) for t in range(T)])).astype(np.float32)
        ghost_bodies = _copy.deepcopy([b for b in bodies if not b.get("free")])
        for gb in ghost_bodies:
            gb["name"] = "ghost_" + str(gb.get("name", ""))
            for g in gb.get("geoms", []):
                g["rgba"] = list(GHOST_RGBA)                                  # red, translucent -> renderer ghosts it
        pose = np.concatenate([pose, ref_pose], axis=1)                      # (T, 2*nb, 7), and the free objects between the two
        bodies = bodies + ghost_bodies
    if terrain:   # the world body (body 0, posed at the origin) carries the terrain's boxes; after the ghost, so it is drawn once
        assert np.allclose(pose[:, 0, :3], 0.0) and np.allclose(np.abs(pose[:, 0, 3]), 1.0), "body 0 is not the static world body"
        bodies[0] = dict(bodies[0], geoms=list(bodies[0].get("geoms", [])) + [
            {"type": "box", "size": [float(x) for x in b["half_size"]], "pos": [float(x) for x in b["center"]], "quat": [1.0, 0.0, 0.0, 0.0],
             "rgba": [0.85, 0.85, 0.85, 1.0], "group": 0, "terrain": True} for b in terrain])
    write_dnrec(out_dnrec, pose, qvel, mtu_poly, activation, contact, bodies, dt,
                scene=scene_name or scene, qpos=qpos, lce_source=lce_source, ground_half_extent=ground_half,
                model=jm, provenance=prov, z=_opt("z"), tau=_opt("tau"), act=_opt("action"), reward=_opt("reward"),
                muscle_force=_opt("muscle_force"), contact_body=data.get("contact_body"), caption=caption, ground_rgba=ground_rgba)
    return dict(scene=scene, frames=T, bodies=nb, muscles=int(mtu_poly.shape[1]),
                contacts=int(contact.shape[1] if contact.ndim > 1 else 0), dt=dt,
                fps=int(round(1 / dt)), x_range=float(px.max() - px.min()), ground_half=float(ground_half),
                ground_shift_max=float(np.max(np.abs(ground_shift))), lce_source=lce_source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env", choices=sorted(SUPPORTED))
    ap.add_argument("npz")
    ap.add_argument("out_dnrec")
    ap.add_argument("--kinematic-reference", action="store_true",
                    help="render a non-dynamic reference clip with baseline visual muscle activation")
    ap.add_argument("--ground-contact", action="store_true",
                    help="for kinematic references, z-shift each frame so contact spheres sit on the ground")
    ap.add_argument("--scene", default=None, help="override the .dnrec scene label")
    args = ap.parse_args()
    info = render_npz_to_dnrec(args.env, args.npz, args.out_dnrec,
                               kinematic_reference=args.kinematic_reference,
                               ground_contact=args.ground_contact,
                               scene_name=args.scene)
    print(f"wrote {args.out_dnrec} {info}", flush=True)


if __name__ == "__main__":
    main()
