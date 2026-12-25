"""A record's curves and a body's coordinates by name (diffneusim/viz/signals.py). Needs numpy only."""
import numpy as np
import pytest

from diffneusim import model
from diffneusim.viz import signals
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.dnrec_io import com_track, fk_poses, write_dnrec

from viz_window import DT, T, record


def test_a_turn_there_and_back():
    v = np.random.default_rng(0).normal(0, 0.9, (200, 3))
    v *= np.minimum(1.0, 3.0 / np.linalg.norm(v, axis=1))[:, None]                           # less than half a turn
    q = np.stack([signals.rotvec_to_quat(r) for r in v])
    np.testing.assert_allclose(signals.quat_to_rotvec(q), v, atol=1e-12)
    np.testing.assert_allclose(signals.quat_to_rotvec(-3.0 * q), v, atol=1e-12)            # the same rotation, not of unit length
    assert (signals.quat_to_rotvec([1.0, 0.0, 0.0, 0.0]) == 0.0).all() and (signals.rotvec_to_quat(np.zeros(3)) == [1, 0, 0, 0]).all()


@pytest.mark.parametrize("name", ("M416C-SRC", "M290C-SRC", "UNITREE-G1"))
def test_every_coordinate_of_a_body_once(name):
    """Each number of q that moves on its own has one name, a value put there is read back, and it moves the body."""
    jm = model.read_model(model.bodies()[name])
    cs, nq = signals.coordinates(jm), model.model_dims(jm)[0]
    assert len({c["name"] for c in cs}) == len(cs)
    turns = [c for c in cs if c["kind"] == "turn"]
    assert len(cs) - len(turns) + 4 * len(turns) // 3 == nq
    q = np.zeros(nq)
    for c in turns:
        q[c["q"]] = 1.0
    still = fk_poses(jm, q)
    for c in cs:
        p, want = q.copy(), 0.6 * c["hi"] + 0.4 * c["lo"]
        signals.put(c, p, want)
        assert abs(signals.get(c, p) - want) < 1e-9 and abs(np.linalg.norm(p[c["q"]:c["q"] + 4]) - 1.0) < 1e-9 or c["kind"] != "turn", c
        assert abs(want - signals.get(c, q)) < 1e-6 or np.abs(fk_poses(jm, p) - still).max() > 1e-4, c
        signals.put(c, p, c["hi"] + 5.0)
        assert abs(signals.get(c, p) - c["hi"]) < 1e-9, c                                   # held within its ends


def test_the_curves_of_a_record(tmp_path):
    clip = DnRec(str(record(tmp_path / "a.dnrec")))
    c = signals.Curves(clip)
    jm = clip.header["model"]
    knee = c.first()[0]
    assert "knee" in knee and c.first()[1] == "COM height" and c.units[knee] == "Joint angle, deg"
    t = np.linspace(0.0, 1.0, T)
    np.testing.assert_allclose(c[knee], np.degrees(np.sin(np.pi * t)), atol=1e-4)
    np.testing.assert_allclose(c[knee + " speed"][1:-1], np.gradient(c[knee], DT)[1:-1], atol=0.2)
    np.testing.assert_allclose(np.stack([c["COM x"], c["COM y"], c["COM height"]], 1), com_track(jm, clip.pose())[:, 0], atol=1e-5)
    muscle = jm["muscles"][0]["name"]
    np.testing.assert_allclose(c[f"{muscle} activation"], t, atol=1e-6)
    np.testing.assert_allclose(c[f"{muscle} fibre length"], 8.0, atol=1e-5)
    assert "GRF vertical" not in c and all(c[k].shape == (T,) and np.isfinite(c[k]).all() for k in c.units)


def test_ground_reaction_by_side(tmp_path):
    """The recorded contact forces, summed over all contact points and over those of either foot."""
    clip = DnRec(str(record(tmp_path / "a.dnrec")))
    jm = clip.header["model"]
    geoms = jm["contact"]["geoms"]
    con = np.zeros((T, len(geoms), 7), np.float32)
    right = np.array([jm["bodies"][g["body"]]["name"].endswith("_r") for g in geoms])
    assert 0 < right.sum() < len(geoms)
    con[:, right, 5], con[:, ~right, 5], con[:, :, 3] = 100.0, 30.0, 2.0
    out = tmp_path / "b.dnrec"
    write_dnrec(str(out), clip.pose(), np.zeros((T, 0), np.float32), np.zeros((T, 0, 7), np.float32), np.zeros((T, 0, 4), np.float32), con, clip.header["bodies"], DT, model=jm)
    c = signals.Curves(DnRec(str(out)))
    assert c.first()[0] == "GRF vertical"
    for name, want in (("GRF right vertical", 100.0 * right.sum()), ("GRF left vertical", 30.0 * (~right).sum()), ("GRF x", 2.0 * len(geoms))):
        np.testing.assert_allclose(c[name], want, rtol=1e-6)
    np.testing.assert_allclose(c["GRF vertical"], c["GRF right vertical"] + c["GRF left vertical"], rtol=1e-6)


def test_finding_a_name():
    names = ["knee_angle_r", "knee_angle_l", "soleus_r activation", "soleus_r fibre length", "flexor knee_r"]
    assert signals.find(names, "knee")[-1] == "flexor knee_r" and len(signals.find(names, "KNEE ")) == 3
    assert signals.find(names, "r sol act") == ["soleus_r activation"] and signals.find(names, "") == names and signals.find(names, "hip") == []
