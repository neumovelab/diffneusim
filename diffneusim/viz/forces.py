"""The forces of a recorded motion, from the engine that made it: what the floor does to the body and what each muscle pulls with. write_record(...,
forces=True) stores them in the record.

The engine's own law answers, on its CPU build (a C++ compiler; built on first use, cached): each frame's state takes one substep, and the forces are those
that act in it, at that frame's pose. Nothing is filtered or fitted, so a frame in the middle of a foot strike shows the strike's peak.
"""
import json
import pathlib

import numpy as np

from diffneusim.model import body_path

FLOOR = 0   # mjtGeom's plane


def _turn(quat):
    """Rotation matrices [..., 3, 3] of unit quaternions [..., 4], w first."""
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1).reshape(*quat.shape[:-1], 3, 3)


def contact_forces(q, qacc, hand):
    """The force on the body at each contact [n, C, 3] and the point it acts at [n, C, 3], in the world's frame, from X14Cpu.step_hand's rows and the
    accelerations they ended with. MuJoCo's pyramidal rows: f = D max(aref - J qacc, 0). The root's columns of a contact's rows are its axes, so the point
    follows from their moments about the root: r = 1/2 sum_k a_k x (r x a_k). Contacts with the floor only: between two of the body's own parts the root's
    columns cancel."""
    J, dof = hand["J"], hand["dof"]
    there = hand["condim"] > 0
    acc = np.take_along_axis(np.pad(qacc, ((0, 0), (0, 256 - qacc.shape[1])))[:, None], dof, axis=2)
    a = np.einsum("ncks,ncs->nck", J, acc)                                       # the frame's acceleration: normal, tangent 1, tangent 2
    side = np.where(hand["condim"] == 3, hand["mu"], 0.0)[..., None] * np.array([1.0, -1.0, 1.0, -1.0])
    f = hand["D"] * np.maximum(hand["aref"] - a[..., :1] - side * a[..., [1, 1, 2, 2]], 0.0)
    f = np.stack([f.sum(-1), (side * f)[..., :2].sum(-1), (side * f)[..., 2:].sum(-1)], axis=-1)
    col = np.zeros((*J.shape[:3], 6))
    for k in range(6):
        col[..., k] = np.where(dof[:, :, None] == k, J, 0.0).sum(-1)
    assert (np.linalg.norm(col[there][..., :3], axis=-1) > 0.999).all(), "a contact with the floor whose body does not hang on the free root"
    axes, moment = col[..., :3], np.einsum("nij,nckj->ncki", _turn(q[:, 3:7]), col[..., 3:])      # a hinge about a body axis e_i: a . (R e_i x r)
    point = q[:, None, :3] + 0.5 * np.cross(axes, moment).sum(2)
    return np.einsum("nck,ncki->nci", f, axes) * there[..., None], point * there[..., None]


def engine_forces(body, states):
    """The forces of `states` (write_record's q, qd, lce, activation and dt, the engine's own coordinates as a Data holds them) of `body`: a dict for write_record of
        contact_witness (T, P, 3)   where the floor touches the body, metres; P points, each in contact in some frame, zero while it is not
        contact_force   (T, P, 3)   the floor's force on the body there, newtons
        contact_body    P names     the body each point is on
        muscle_force    (T, nm)     each tendon's force, newtons (a Millard body; without a tendon the fibre's along the tendon)
    The activations are held through the substep."""
    from diffneusim.engine.live14 import library
    from diffneusim.engine.x14cpu import X14Cpu
    path = body_path(body)
    L = library(path, read=True)
    assert L["root"], f"{L['name']}: a body without a free root is not supported"
    E = X14Cpu(L["lib"], L["case"], 1)
    assert not E.qfrc_build, f"{L['name']}: a body with torque actuators is not supported"
    q, v, lce, act = (np.asarray(states[k], np.float64) for k in ("q", "qd", "lce", "activation"))
    T = len(q)
    for name, x, k in (("q", q, E.nq), ("qd", v, E.nv), ("lce", lce, E.nm), ("activation", act, E.nm)):
        assert x.shape == (T, k), f"{name} {x.shape} != ({T}, {k}) of {L['name']}"
    dt = float(states["dt"])
    if T > 1:                                                                    # another order or frame of the root's speeds gives forces that look right
        path_speed, said = np.diff(q[:, :3], axis=0) / dt, (v[1:, :3] + v[:-1, :3]) / 2
        gap, speed = (float(np.median(np.linalg.norm(x, axis=1))) for x in (path_speed - said, path_speed))
        assert gap < 0.1 + 0.2 * speed, (f"qd[:, :3] is not how fast the root moves: {gap:.2f} m/s off at {speed:.2f} m/s. The forces need the engine's own order, as "
                                         "a Data's v: the root's velocity in the world, then its turning rate in its own frame, then the joints")
    q = q.copy()
    for k in L["quats"]:
        q[:, k:k + 4] /= np.linalg.norm(q[:, k:k + 4], axis=1, keepdims=True)
    warm = np.zeros_like(v)
    for _ in range(2):                                                           # the second solve starts at the first one's answer
        (_, _, warm, _, _), hand = E.step_hand(q, v, warm, lce, act, act, nsub=1)
    law = json.loads(pathlib.Path(L["law"]).read_text())
    G, B = law["geoms"], law["bodies"]
    other = [None if FLOOR not in (kinds := (G[p["g1"]]["type"], G[p["g2"]]["type"])) else p["g2"] if kinds[0] == FLOOR else p["g1"] for p in law["pairs"]]
    floor = np.array([o is not None for o in other])[hand["pair"]] & (hand["pair"] >= 0)
    force, point = contact_forces(q, warm, {**hand, "condim": np.where(floor, hand["condim"], 0)})
    used = sorted({(int(p), int(s)) for p, s in zip(hand["pair"][floor], hand["slot"][floor])})
    out = {"contact_witness": np.zeros((T, len(used), 3)), "contact_force": np.zeros((T, len(used), 3)),
           "contact_body": [B[G[other[p]]["body"]]["name"] for p, _ in used]}
    for i, (p, s) in enumerate(used):
        t, c = np.nonzero((hand["pair"] == p) & (hand["slot"] == s))
        out["contact_witness"][t, i], out["contact_force"][t, i] = point[t, c], force[t, c]
    if E.millard:
        out["muscle_force"] = E.run_read(q, v, warm, lce, act, act, nsub=1)[1][:, :, 0]
    return out
