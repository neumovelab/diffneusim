"""The forces of a recorded motion (diffneusim/viz/forces.py; write_record(..., forces=True)): from the engine's own states, held against the motion they
make. The first tests need numpy only, the others a C++ compiler (the engine's CPU build, about 10 s a body on first use)."""
import os
import shutil

import numpy as np
import pytest

from diffneusim import model
from diffneusim.viz import signals, write_record
from diffneusim.viz.dnrec import DnRec
from diffneusim.viz.dnrec_io import fk_poses, load_record

compiler = pytest.mark.skipif(shutil.which(os.environ.get("CXX", "c++")) is None, reason="needs a C++ compiler")
N, H, G = 150, 0.002, 9.81


def _stand(name):
    p = model.body_path(name)
    return np.loadtxt(p.with_name(p.stem + "_qk.txt")).reshape(-1)


def _still(name, T=4):
    jm = model.read_model(model.body_path(name))
    nq, nv, nm = model.model_dims(jm)[:3]
    return dict(q=np.tile(_stand(name), (T, 1)), qd=np.zeros((T, nv)), lce=np.full((T, nm), 0.08), activation=np.full((T, nm), 0.1), dt=0.01), jm


# --- in the record, from any simulator ------------------------------------------
def test_forces_there_and_back(tmp_path):
    state, jm = _still("M290C-SRC")
    T, nm = state["lce"].shape
    rng = np.random.default_rng(1)
    more = dict(muscle_force=rng.uniform(0, 900, (T, nm)), contact_force=rng.uniform(0, 400, (T, 3, 3)), contact_witness=rng.normal(size=(T, 3, 3)),
                contact_body=["calcn_r", "toes_l", "toes_r"])
    write_record("M290C-SRC", {**state, **more}, tmp_path / "a.dnrec")
    r = load_record(tmp_path / "a.dnrec")
    for k in ("muscle_force", "contact_force", "contact_witness"):
        np.testing.assert_array_equal(r[k].reshape(more[k].shape), more[k].astype(np.float32))
    assert r["contact_body"] == more["contact_body"]
    write_record("M290C-SRC", {k: r[k] for k in ("q", "qd", "lce", "activation", "dt", *more)}, tmp_path / "again.dnrec")      # what is read can be written
    one, two = DnRec(str(tmp_path / "a.dnrec")), DnRec(str(tmp_path / "again.dnrec"))
    assert list(one.channels) == list(two.channels)
    np.testing.assert_allclose(two.frames, one.frames, atol=1e-5)
    c, soleus = signals.Curves(DnRec(str(tmp_path / "a.dnrec"))), [m["name"] for m in jm["muscles"]].index("soleus_r")
    assert c.units["soleus_r force"] == "Muscle force, N"
    np.testing.assert_allclose(c["soleus_r force"], more["muscle_force"][:, soleus], rtol=1e-6)
    np.testing.assert_allclose(c["GRF right vertical"], more["contact_force"][:, [0, 2], 2].sum(1), rtol=1e-6)
    np.testing.assert_allclose(c["GRF left vertical"], more["contact_force"][:, 1, 2], rtol=1e-6)


def test_a_record_without_forces_says_so(tmp_path):
    state, _ = _still("M290C-SRC")
    write_record("M290C-SRC", state, tmp_path / "a.dnrec")
    clip = DnRec(str(tmp_path / "a.dnrec"))
    assert not {"contact", "muscle_force"} & set(clip.channels) and "contact_body" not in clip.header
    assert not [k for k in signals.Curves(clip).units if "force" in k or "GRF" in k]


@pytest.mark.parametrize("more, message", ((dict(muscle_force=np.zeros((4, 3))), "muscle_force"), (dict(contact_force=np.zeros((4, 2, 3))), "or neither"),
                                           (dict(contact_force=np.zeros((4, 2, 3)), contact_witness=np.zeros((4, 1, 3))), "contact_witness"),
                                           (dict(contact_body=["calcn_r"]), "contact_body names 1")))
def test_forces_of_another_shape_are_refused(more, message, tmp_path):
    with pytest.raises(AssertionError, match=message):
        write_record("M290C-SRC", {**_still("M290C-SRC")[0], **more}, tmp_path / "a.dnrec")


# --- from the engine ------------------------------------------------------------
@pytest.fixture(scope="module", params=("M290C-SRC", "G290"))
def fall(request):
    """A body that stands, is pushed forward and gives way: its state at every substep."""
    if shutil.which(os.environ.get("CXX", "c++")) is None:
        pytest.skip("needs a C++ compiler")
    from diffneusim.engine.live14 import library
    from diffneusim.engine.x14cpu import X14Cpu
    name = request.param
    L = library(model.body_path(name), read=True)
    E = X14Cpu(L["lib"], L["case"], 1)
    a = np.full((1, E.nm), 0.1)
    q, v, w = _stand(name)[None], np.zeros((1, E.nv)), np.zeros((1, E.nv))
    v[0, 0] = 0.6
    lce, rows = E.equil(q, np.asarray(E.keep[1], np.float64)[None], a, 64, dt=0.2), []
    for _ in range(N):
        rows.append([x[0] for x in (q, v, lce, a)])
        q, v, w, lce, a = E.run(q, v, w, lce, a, a, nsub=1)[0]
    q, v, lce, a = (np.stack(x) for x in zip(*rows))
    return name, E.millard, dict(q=q, qd=v, lce=lce, activation=a, dt=H)


@compiler
def test_the_floor_carries_what_the_motion_needs(fall):
    """Mass times the acceleration of the centre of mass, from the positions alone, is the floor's force and the weight, at every substep."""
    from diffneusim.viz.forces import engine_forces
    name, millard, state = fall
    jm = model.read_model(model.body_path(name))
    f = engine_forces(name, state)
    c = signals.centre_of_mass(jm, np.stack([fk_poses(jm, q) for q in state["q"]]))
    need = sum(b.get("mass", 0.0) for b in jm["bodies"]) * ((c[2:] - 2.0 * c[1:-1] + c[:-2]) / H ** 2 + [0.0, 0.0, G])
    have = f["contact_force"].sum(axis=1)[1:-1]
    gap = np.abs(have - need).max(axis=1)
    print(f"\n[{name}] vertical {have[:, 2].min():.0f} to {have[:, 2].max():.0f} N, along the push {have[:, 0].min():.0f} N; gap median {np.median(gap):.2f}, largest {gap.max():.2f} N")
    assert have[:, 2].max() > 500.0 and have[:, 0].min() < -20.0                             # it stands on the floor, which holds it back
    assert np.median(gap) < 2.0 and gap.max() < 0.01 * have[:, 2].max()
    on = np.linalg.norm(f["contact_force"], axis=2) > 1.0
    assert np.abs(f["contact_witness"][on][:, 2]).max() < 0.02 and {k[-2:] for k in f["contact_body"]} == {"_r", "_l"}
    assert ("muscle_force" in f) == millard


@compiler
def test_the_turning_moment_goes_with_the_points(fall):
    """The points are where the forces act: with them the forces turn the body about its centre of mass as its motion says (the change of its angular
    momentum about the axis across the walk)."""
    from diffneusim.viz.forces import _turn, engine_forces
    name, _, state = fall
    jm = model.read_model(model.body_path(name))
    f, P = engine_forces(name, state), np.stack([fk_poses(jm, q) for q in state["q"]])
    c = signals.centre_of_mass(jm, P)
    m = np.array([b.get("mass", 0.0) for b in jm["bodies"]])
    R = _turn(P[..., 3:7])
    x = P[..., :3] + np.einsum("tbij,bj->tbi", R, np.array([b.get("com", (0.0, 0.0, 0.0)) for b in jm["bodies"]], float))
    v, vc = np.diff(x, axis=0) / H, np.diff(c, axis=0) / H
    mid, cm = (x[1:] + x[:-1]) / 2, (c[1:] + c[:-1]) / 2
    L = np.einsum("b,tbk->tk", m, np.cross(mid - cm[:, None], v - vc[:, None]))              # of the bodies' centres; their own spin is small beside it
    need = np.diff(L, axis=0)[:, 1] / H
    have = np.cross(f["contact_witness"] - c[:, None], f["contact_force"]).sum(axis=1)[1:-1, 1]
    print(f"\n[{name}] moment about the axis across: {have.min():.0f} to {have.max():.0f} Nm, rms gap {np.sqrt(np.mean((have - need) ** 2)):.1f}, r {np.corrcoef(have, need)[0, 1]:.4f}")
    assert np.corrcoef(have, need)[0, 1] > 0.98


@compiler
def test_a_record_with_the_engines_forces(fall, tmp_path):
    from diffneusim.viz.forces import engine_forces
    name, millard, state = fall
    few = {k: (v if k == "dt" else v[::5]) for k, v in state.items()} | dict(dt=5 * H)
    write_record(name, few, tmp_path / "a.dnrec", forces=True)
    r, f = load_record(tmp_path / "a.dnrec"), engine_forces(name, few)
    np.testing.assert_array_equal(r["contact_force"].reshape(f["contact_force"].shape), f["contact_force"].astype(np.float32))
    c = signals.Curves(DnRec(str(tmp_path / "a.dnrec")))
    np.testing.assert_allclose(c["GRF vertical"], c["GRF right vertical"] + c["GRF left vertical"], rtol=1e-6)
    assert ("soleus_r force" in c) == millard and (not millard or 1.0 < c["soleus_r force"].max() < 10000.0)
    with pytest.raises(AssertionError, match="the states bring"):
        write_record(name, {**few, **f}, tmp_path / "b.dnrec", forces=True)


@compiler
def test_speeds_in_another_order_are_refused(fall):
    """The root's turning rate first, then its speed: such states step and give forces, which are wrong."""
    from diffneusim.viz.forces import engine_forces
    name, _, state = fall
    v = state["qd"]
    with pytest.raises(AssertionError, match="is not how fast the root moves"):
        engine_forces(name, {**state, "qd": np.concatenate([v[:, 3:6], v[:, :3], v[:, 6:]], axis=1)})


@compiler
def test_a_body_in_the_air_and_a_single_frame(fall, tmp_path):
    name, _, state = fall
    up = {**state, "q": state["q"] + np.where(np.arange(state["q"].shape[1]) == 2, 1.0, 0.0)}
    write_record(name, up, tmp_path / "a.dnrec", forces=True)
    c = signals.Curves(DnRec(str(tmp_path / "a.dnrec")))
    assert "GRF vertical" not in c or not c["GRF vertical"].any()
    write_record(name, {k: (v if k == "dt" else v[:1]) for k, v in state.items()}, tmp_path / "b.dnrec", forces=True)
    assert load_record(tmp_path / "b.dnrec")["contact_force"].shape[0] == 1
