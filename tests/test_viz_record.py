"""A record built over all frames at once holds the same bytes as one built frame by frame (rl_env_render.dnrec_vec), and a record at other times. Needs numpy
only."""
import numpy as np
import pytest

from diffneusim.model import model_dims, read_model
from diffneusim.viz import rl_env_render as R
from diffneusim.viz import write_record
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.dnrec_io import fk_poses, write_dnrec
from diffneusim.viz.record import body_path

T = 5


def _unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def test_every_joint_moves_as_frame_by_frame():
    rng = np.random.default_rng(3)
    place = lambda: dict(pos=rng.normal(0, 0.3, 3).tolist(), quat=_unit(rng.normal(size=4)).tolist())
    axis = lambda: _unit(rng.normal(size=3)).tolist()
    stack = lambda *types: [dict(type=t, axis=axis()) for t in types]
    bodies = [dict(place(), parent=-1, joint="free", qadr=0, vadr=0), dict(place(), parent=0, joint="ball", qadr=7, vadr=6), dict(place(), parent=1, joint="hinge", axis=axis(), qadr=11, vadr=9),
              dict(place(), parent=2, joint="slide", axis=axis(), qadr=12, vadr=10), dict(place(), parent=3, joint="fixed", qadr=13, vadr=11),
              dict(place(), parent=4, joint="hinge", axis=axis(), qadr=13, vadr=11, coupled=dict(master_qadr=11, coef=[0.1, 0.7, -0.2])),
              dict(place(), parent=5, joints=stack("hinge", "slide", "hinge", "hinge"), qadr=13, vadr=11), dict(place(), parent=6, joints=stack("slide", "slide"), qadr=17, vadr=15),
              dict(place(), parent=-1, joints=stack("slide", "hinge"), qadr=19, vadr=17), dict(place(), parent=2, joint="fixed", qadr=21, vadr=19)]
    model = dict(bodies=bodies, render_couplings={"9": dict(place(), cdof=9, joint="slide", axis=axis(), coef=[0.0, 0.05, 0.01])})
    q = rng.normal(0, 0.8, (T, 21))
    q[:, 3:7], q[:, 7:11] = _unit(q[:, 3:7]), _unit(q[:, 7:11])
    q[0, 11:] = 0.0
    assert R.fk_poses_rows(model, q).tobytes() == np.stack([fk_poses(model, row) for row in q]).tobytes()
    bodies[6]["joints"][1]["type"] = "screw"
    with pytest.raises(AssertionError, match="unknown compound primitive screw"):
        R.fk_poses_rows(model, q)


@pytest.mark.parametrize("name", ("M416C-SRC", "G290", "UNITREE-G1"))
def test_a_record_holds_the_same_bytes(name, tmp_path, monkeypatch):
    model = read_model(body_path(name))
    (nq, nv, nm), rng = model_dims(model)[:3], np.random.default_rng(5)
    q = np.cumsum(rng.normal(0, 0.02, (T, nq)), axis=0)
    for b in model["bodies"]:
        if b.get("joint") in ("free", "ball") and "coupled" not in b:
            a = int(b["qadr"]) + (3 if b["joint"] == "free" else 0)
            q[:, a:a + 4] = _unit(q[:, a:a + 4] + [1.0, 0.0, 0.0, 0.0])
    state = dict(q=q, qd=np.zeros((T, nv)), dt=0.01)
    if nm:
        state.update(lce=rng.uniform(0.02, 0.2, (T, nm)), activation=rng.uniform(0.0, 1.0, (T, nm)))
    assert R.dnrec_vec()
    write_record(name, state, tmp_path / "at_once.dnrec")
    monkeypatch.setattr(R, "dnrec_vec", lambda: False)
    write_record(name, state, tmp_path / "by_frame.dnrec")
    assert (tmp_path / "at_once.dnrec").read_bytes() == (tmp_path / "by_frame.dnrec").read_bytes()


def test_a_record_at_other_times(tmp_path):
    """Two bodies that hang together and a ball, 100 frames a second: at any time between two frames bodies and muscles are on their way; a reset is no way."""
    n, t = 9, np.arange(9)
    pose = np.zeros((n, 3, 7), np.float32)
    pose[..., 0] = 0.05 * t[:, None] + [0.0, 1.0, 2.0]
    pose[..., 3], pose[..., 6] = np.cos(0.1 * t)[:, None], np.sin(0.1 * t)[:, None]          # 0.2 rad a frame about z
    pose[3::2] *= np.r_[1, 1, 1, -np.ones(4)]                                                 # the other quaternion of the same rotation
    pose[6:, :2, 0] += [3.0, 0.3]                                                             # the reset: only the first goes farther than a body can
    points = np.where(t < 2, 3, 2)[:, None]                                                   # one of the two muscles loses a point
    poly = np.zeros((n, 2, 10), np.float32)
    poly[:, 0, 0], poly[:, 1, :1], poly[..., 1:] = 2, points, (0.05 * t)[:, None, None]
    act = np.tile((0.1 * t)[:, None, None], (1, 2, 4)).astype(np.float32)
    contact = np.tile(t[:, None, None], (1, 1, 7)).astype(np.float32)
    bodies = [{"name": k, "geoms": [{"type": "sphere", "size": [0.1], "rgba": [1, 1, 1, 1]}], **({"free": True} if k == "ball" else {})} for k in ("a", "b", "ball")]
    path = str(tmp_path / "c.dnrec")
    write_dnrec(path, pose, np.zeros((n, 6), np.float32), poly, act, contact, bodies, 0.01)
    clip = DnRec(path)
    before = clip.frames.copy()
    film = clip.retimed([0.0, 0.0025, 0.0125, 0.0175, 0.03, 0.03, 0.0525, 0.0575, 0.08], 1 / 30)
    assert (film.n_frames, film.header["n_frames"], film.dt) == (9, 9, 1 / 30) and (clip.frames == before).all() and clip.dt == 0.01 and clip.n_frames == n
    k = np.array([0.0, 0.25, 1.25, 1.75, 3.0, 3.0, 5.25, 5.75, 8.0])
    held = np.array([0.0, 0.25, 1.25, 1.75, 3.0, 3.0, 5.0, 6.0, 8.0])                         # what is reset between the frames 5 and 6 stands before, or after
    p, muscles = film.pose(), film.channel("mtu_poly")
    assert np.allclose(p[:, 2, 0], 2.0 + 0.05 * k) and np.allclose(p[:, 0, 0], 0.05 * held + 3.0 * (held > 5)) and np.allclose(p[:, 1, 0], 1.0 + 0.05 * held + 0.3 * (held > 5))
    turn = 2 * np.arctan2(p[..., 6] * np.sign(p[..., 3]), np.abs(p[..., 3]))
    assert np.allclose(turn[:, 0], 0.2 * held, atol=1e-3) and np.allclose(np.linalg.norm(p[..., 3:], axis=-1), 1.0)
    assert np.allclose(film.channel("activation")[:, 1, 0], 0.1 * held) and np.allclose(muscles[:, 0, 1:], 0.05 * held[:, None], atol=1e-6)
    near = (k + 0.5).astype(int)
    assert (muscles[:, 1, 0] == points[near, 0]).all() and np.allclose(muscles[2:4, 1, 1], [0.05, 0.10]) and (film.channel("contact")[:, 0, 0] == near).all()
    clip.frames[4:, :21] = np.nan                                                             # the simulation blew up
    assert np.isfinite(clip.retimed([0.030, 0.034], 0.01).pose()).all() and np.isnan(clip.retimed([0.036], 0.01).pose()).all()
    for wrong in ([-0.01], [0.09], []):
        with pytest.raises(AssertionError):
            clip.retimed(wrong, 0.01)
