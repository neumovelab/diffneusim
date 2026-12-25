"""A model's free objects in its record (viz/record.py, dnrec_io.render_bodies_from_objects, DnRec.figure): where they are, what they look like, and that
cameras go by the body. numpy only; the pictures are in test_viz_props.py."""
import numpy as np
import pytest

from diffneusim import model, objects as O
from diffneusim.viz import write_record
from diffneusim.viz.dnrec import DnRec

BALL = dict(name="ball", geom="sphere", size=[0.11], mass=0.43, inertia="shell", material="football")
CRATE = dict(name="crate", geom="box", size=[0.2, 0.3, 0.1], mass=5.0, inertia="solid", rgba=[0.6, 0.4, 0.2, 1.0])
T = 40


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """(model file, the states of its body alone, the coordinates of the ball and the crate)"""
    path = O.write_model(tmp_path_factory.mktemp("model") / "things.dnmodel", "UNITREE-G1", objects=[BALL, CRATE])
    nq, nv, *_ = model.model_dims(model.read_model(path))
    q = np.zeros((T, nq))
    q[:, 2], q[:, 3], q[:, 0] = 0.79, 1.0, np.linspace(0.0, 1.0, T)
    ball, crate = np.zeros((T, 7)), np.tile([1.0, 2.0, 0.1, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], (T, 1))
    ball[:, 0], ball[:, 2], ball[:, 3] = 0.5 + np.clip(np.arange(T) - 10, 0, None) * 0.8, 0.11, 1.0               # it lies there, then rolls away at 40 m/s
    return path, dict(q=q, qd=np.zeros((T, nv)), dt=0.02), ball, crate


def _write(scene, tmp_path, *things):
    path, s, *_ = scene
    out = tmp_path / f"r{len(things)}.dnrec"
    write_record(path, dict(s, q=np.hstack([s["q"], *things]), qd=np.zeros((T, s["qd"].shape[1] + 6 * len(things)))), out)
    return DnRec(str(out))


def test_objects_are_bodies_of_the_record(scene, tmp_path):
    path, s, ball, crate = scene
    alone, clip = _write(scene, tmp_path), _write(scene, tmp_path, ball, crate)
    n = len(alone.bodies)
    assert [b["name"] for b in clip.bodies[n:]] == ["ball", "crate"] and clip.bodies[:n] == alone.bodies
    (b,), (c,) = (x["geoms"] for x in clip.bodies[n:])
    assert (b["type"], b["size"], b["material"]) == ("sphere", [0.11], "football") and (c["type"], c["size"], c["rgba"]) == ("box", [0.2, 0.3, 0.1], CRATE["rgba"])
    assert np.array_equal(clip.pose()[:, n], ball.astype(np.float32)) and np.array_equal(clip.pose()[:, n + 1], crate.astype(np.float32))
    assert np.array_equal(clip.pose()[:, clip.figure], alone.pose()) and alone.figure == slice(None)
    assert clip.header["model"]["objects"] == [BALL, CRATE]                              # so it opens on its own
    assert clip.channel("qpos").shape[1] == s["q"].shape[1] + 14


def test_states_that_do_not_fit_the_model_are_refused(scene, tmp_path):
    path, s, ball, _ = scene
    with pytest.raises(AssertionError, match="with its 2 free objects"):
        _write(scene, tmp_path, ball)
    with pytest.raises(AssertionError, match="qd"):
        write_record(path, dict(s, q=np.hstack([s["q"], ball, ball])), tmp_path / "no.dnrec")


def test_odd_states_and_looks_of_objects(scene, tmp_path):
    """Quaternions of any length are recorded as rotations, as the body's own are; one of length 0 is none. A material nobody knows is refused."""
    path, s, ball, crate = scene
    want = _write(scene, tmp_path, ball, crate).pose()
    got = _write(scene, tmp_path, ball * ([1.0] * 3 + [1.2] * 4), crate * ([1.0] * 3 + [0.5] * 4)).pose()
    assert np.allclose(got, want, atol=1e-6)
    with pytest.raises(AssertionError, match="quaternion"):
        _write(scene, tmp_path, ball * ([1.0] * 3 + [0.0] * 4), crate)
    with pytest.raises(AssertionError, match="'leather': one of plastic"):
        O.object_of(dict(BALL, material="leather"), 0)


def test_a_camera_goes_by_the_body(scene, tmp_path):
    """The view holds the ball while it is near, and does not grow for its flight, nor for the size of what is far away."""
    _, _, ball, crate = scene
    near, away = crate.copy(), ball.copy()
    away[:, 0] += 100.0
    alone, with_near, both = (_write(scene, tmp_path, *x).scene_bounds() for x in ((), (away, near), (ball, near)))
    assert alone[1] < with_near[1] < alone[1] + 2.5
    assert with_near[1] <= both[1] < alone[1] + 2.5 and ball[-1, 0] > 20.0
    house = _write(scene, tmp_path, away, near)
    house.bodies[-2]["geoms"][0]["size"] = [50.0]
    assert house.scene_bounds()[1] == with_near[1]


def test_a_blown_up_object_leaves_the_view(scene, tmp_path):
    clip = _write(scene, tmp_path, scene[2], scene[3])
    want = clip.scene_bounds()
    clip.frames[-5:, clip.channels["pose"].offset + 7 * (len(clip.bodies) - 2):][:, :7] = np.nan
    assert np.allclose(clip.scene_bounds()[0], want[0]) and np.isclose(clip.scene_bounds()[1], want[1])


def test_looks_are_no_part_of_the_physics():
    plain = [{k: v for k, v in e.items() if k not in ("rgba", "material")} for e in (BALL, CRATE)]
    a, b = ([O.object_of(e, i) for i, e in enumerate(es)] for es in ([BALL, CRATE], plain))
    assert a == b and O.scene(a)[1] == O.scene(b)[1]
    for bad in (dict(rgba=[1.0, 0.0, 0.0]), dict(rgba=[255, 0, 0, 1]), dict(material=3)):
        with pytest.raises(AssertionError, match=next(iter(bad))):
            O.object_of(dict(BALL, **bad), 0)
