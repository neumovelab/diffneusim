"""What the viewer computes from a model file of its own (diffneusim.viz) for joints and path points that move on curves, against the engine:
the bodies' poses (tests/test_curve_joints.py's bodies) and the paths the muscles are drawn along (tests/test_path_pieces.py's).

    python -m pytest tests/test_viz_routes.py -q      (a C++ compiler; mujoco==3.16.0, without it these tests skip)
"""
import numpy as np
import pytest

import test_curve_joints as TC
import test_mjcf_muscles as TM
import test_path_pieces as TP
import test_slide_joints as TS
from diffneusim.engine.soft14 import Soft14
from diffneusim.model import joint_curve, read_model
from diffneusim.viz import rl_env_render as V
from diffneusim.viz.dnrec_io import fk_poses, route_at_zero
from diffneusim.viz.skin import rest_pose
from test_curve_joints import bodies  # noqa: F401 -- fixtures
from test_path_pieces import body  # noqa: F401


@pytest.mark.parametrize("name", ["C1", "C2"])
def test_poses(bodies, name):  # noqa: F811
    """every body of the .dnmodel where the CPU law has it: one frame, many frames at once, and the pose at zero that a skin is fitted in"""
    B = bodies[name]
    s, L, jm = Soft14(B["c"]["law"]), B["law"], read_model(B["c"]["model"])
    frames = lambda q: (lambda o: (np.array(o["xpos"]), np.stack([TS._mat(x) for x in o["xquat"]])))(s.smooth(q, np.zeros(L["nv"])))  # noqa: E731
    Q = np.stack([q for q, _ in TC.states(B, 12, 41)])
    X, R = (np.stack(x) for x in zip(*(frames(q) for q in Q)))
    P = V.fk_poses_rows(jm, Q)
    turn = np.stack([TS._mat(x) for x in P[..., 3:].reshape(-1, 4)]).reshape(*P.shape[:-1], 3, 3)
    q0 = np.zeros(L["nq"])
    if name == "C1":   # a free root's quaternion
        q0[3] = 1.0
    T0, (x0, r0) = rest_pose(jm), frames(q0)
    e = dict(rows=max(np.abs(P[..., :3] - X).max(), np.abs(turn - R).max()), one=max(np.abs(fk_poses(jm, q) - p).max() for q, p in zip(Q, P)),
             rest=max(np.abs(T0[:, :3, 3] - x0).max(), np.abs(T0[:, :3, :3] - r0).max()))
    print(name, {k: f"{x:.1e}" for k, x in e.items()})
    assert max(e.values()) < 1e-13, e


def test_drawn_paths(body, monkeypatch):  # noqa: F811
    """the viewer's muscle channels, over all frames at once and frame by frame: a muscle's number of points does not change, and they lie on
    its path, whose length is the engine's (a point that is off it is put on the line between those beside it, at an end on the end)"""
    jm = read_model(body["out"]["model"])
    Q = np.array([qr for _, qr in TP.poses(body, 20, 9) + TP.poses(body, len(TP.AT), 10, TP.AT)])
    L, _ = TM.engine_paths(TP._shim(body["case"]), body["case"], Q)
    pose = V.fk_poses_rows(jm, Q)
    got = {}
    for vec in (True, False):
        monkeypatch.setattr(V, "dnrec_vec", lambda vec=vec: vec)
        got[vec] = V.muscle_channels(jm, dict(q=Q, activation=np.full((len(Q), len(TP.MUSCLES)), 0.3)), pose)[:2]
    assert all(np.array_equal(a, b) for a, b in zip(got[True], got[False]))
    mtu, act = got[True]
    assert (mtu[..., 0] == [len(m[0]) for m in TP.MUSCLES.values()]).all()
    w = np.abs(act[..., 2] - L).max()
    print(f"drawn lengths against the engine's: {w:.1e} m")
    assert w < 1e-6   # (the channels are float32)


def test_the_route_at_zero(body):  # noqa: F811
    """the points of a path at coordinates 0, without the ones that are off it"""
    route = read_model(body["out"]["model"])["muscles"][list(TP.MUSCLES).index("vast_r")]["path"]
    pt = route[1]
    z = route_at_zero(route)
    assert [x for x, _ in z] == [p["body"] for p in route] and np.array_equal(z[1][1], joint_curve.place(pt["curve"], 0.0))
    assert len(route_at_zero([route[0], dict(pt, active=dict(pt["active"], range=[0.1, 0.2])), route[2]])) == 2
