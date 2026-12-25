"""Records from simulated states, and the viewer on a record: the public face of the record format (.dnrec).

    from diffneusim.viz import write_record, view
    info = write_record("M356C-SRC", {"q": q, "qd": qd, "lce": lce, "activation": a, "dt": 0.01}, "run.dnrec")
    view("run.dnrec")                          # the interactive viewer (a window)
    view("run.dnrec", shot="frame.png")        # or one frame to a PNG, headless
    view("run.dnrec", look="realistic", place="meadow", skin="human")     # another look; the options are RenderOptions'

The states may come from any simulator (a MuJoCo rollout of a policy, this package's own evaluation), in the body's own
coordinates and order:
    q           (T, nq)   generalized positions in the .dnmodel's joint order (free joints: x y z, then the quaternion w x y z)
    qd          (T, nv)   generalized velocities (free joints: the velocity in the world's frame, then the turning rate in the body's own)
    lce         (T, nm)   muscle fibre lengths, metres (bodies with muscles)
    activation  (T, nm)   muscle activations in [0, 1] (bodies with muscles)
    dt          scalar    the time between frames, seconds
Optional: action (T, n_actions), reward (T,), z, tau, and forces:
    muscle_force     (T, nm)     each muscle's force on the bones (its tendon's), newtons
    contact_force    (T, P, 3)   the floor's force on the body at each of P points, newtons, in the world's frame
    contact_witness  (T, P, 3)   where that point is, metres
    contact_body     P names     the body each point is on (the viewer then has a curve for each foot)
For states of this package's engine on a muscle body, write_record(..., forces=True) works them out (diffneusim.viz.forces). The body is
a shipped body's name (diffneusim.model.bodies()) or a .dnmodel path; the record embeds the body, so it opens on its own. A copy of a shipped body's
.dnmodel whose option floor is a terrain floor (diffneusim.model.terrain) gives a record that carries that floor's boxes, so the renderer
and the viewer draw them.

A model with free objects (its "objects" block; diffneusim.objects) shows them, too, when q and qd hold their coordinates after the
body's, as Data's do: 7 (position, quaternion w x y z) and 6 per object. Without them the record is of the body alone.
"""
import pathlib

import numpy as np

from diffneusim.model import body_path, model_dims, model_option, read_model, resolve_body

REQUIRED = ("q", "qd", "dt")
MUSCLE = ("lce", "activation")
OPTIONAL = ("action", "reward", "z", "tau")
FORCES = ("muscle_force", "contact_force", "contact_witness", "contact_body")


def write_record(body, states, out, *, caption=None, forces=False):
    """Write `states` (see the module doc) of `body` to the record `out` (.dnrec); returns the record's summary. forces: with the forces that act in
    these states, worked out by the engine (a muscle body, states in the engine's own order as a Data holds them, a C++ compiler on first use)."""
    path = body_path(body)
    if forces:
        from diffneusim.viz.forces import engine_forces
        assert not set(states) & set(FORCES), f"forces=True, but the states bring {sorted(set(states) & set(FORCES))}"
        states = {**states, **engine_forces(path, states)}
    jm = read_model(path)
    nq, nv, nm, _nb, _nc, _backend = model_dims(jm)
    things = len(jm.get("objects", []))
    extra = sorted(set(states) - set(REQUIRED) - set(MUSCLE) - set(OPTIONAL) - set(FORCES))
    assert not extra, f"unknown state arrays {extra}; known: {REQUIRED + MUSCLE + OPTIONAL + FORCES}"
    missing = [k for k in REQUIRED + (MUSCLE if nm else ()) if k not in states]
    assert not missing, f"{path.name} needs {missing}"
    data = {k: np.asarray(v, np.float64) for k, v in states.items() if k != "contact_body"}
    dt = float(data["dt"])
    assert data["dt"].ndim == 0 and np.isfinite(dt) and dt > 0, f"dt must be a positive scalar, got {states['dt']!r}"
    T = data["q"].shape[0]
    also = f", or (T, {nq + 7 * things}) with its {things} free objects" if things else ""
    if things and data["q"].shape == (T, nq + 7 * things):
        nq, nv = nq + 7 * things, nv + 6 * things
    assert T > 0 and data["q"].shape == (T, nq), f"q {data['q'].shape} != (T, nq={nq}) for {path.name}{also}"
    assert data["qd"].shape == (T, nv), f"qd {data['qd'].shape} != (T={T}, nv={nv})"
    for k in MUSCLE:
        if nm:
            assert data[k].shape == (T, nm), f"{k} {data[k].shape} != (T={T}, nm={nm})"
        else:
            assert k not in data, f"{path.name} has no muscles, but {k} was given"
    if nm:
        a = data["activation"]
        assert a.min() >= 0.0 and a.max() <= 1.0, f"activation outside [0, 1]: [{a.min()}, {a.max()}]"
        assert data["lce"].min() > 0.0, "lce must be positive (metres)"
    assert "muscle_force" not in data or (nm and data["muscle_force"].shape == (T, nm)), f"muscle_force {data['muscle_force'].shape} != (T={T}, nm={nm})"
    assert ("contact_force" in data) == ("contact_witness" in data), "contact_force and contact_witness, or neither"
    points = 0
    if "contact_force" in data:
        points = data["contact_force"].size // (3 * T)
        for k in ("contact_force", "contact_witness"):
            assert data[k].shape in ((T, points, 3), (T, 3 * points)), f"{k} {data[k].shape} != (T={T}, {points} points, 3)"
            data[k] = data[k].reshape(T, 3 * points)
    if "contact_body" in states:
        data["contact_body"] = [str(k) for k in states["contact_body"]]
        assert len(data["contact_body"]) == points, f"contact_body names {len(data['contact_body'])} bodies for {points} points"
    for k, v in data.items():
        if k == "contact_body":
            continue
        assert np.isfinite(v).all(), f"{k} has non-finite values"
        if k in ("action", "reward", "z", "tau"):
            assert v.shape[0] == T, f"{k} has {v.shape[0]} frames, q has {T}"
    out = pathlib.Path(out)
    assert out.suffix == ".dnrec", f"a record is written as .dnrec, got {out.name}"
    scene = "unitree_g1_track" if path.stem == "unitree_g1" else "fullbody_rl"
    from diffneusim.viz.rl_env_render import render_npz_to_dnrec
    terrain = None
    floor = model_option(path).get("floor")   # the model's contact floor (its option block), as Model.load runs it
    if floor is not None:
        from diffneusim.model import terrain as _terrain
        terrain = _terrain.boxes(resolve_body(path)[0], floor)
    return render_npz_to_dnrec(f"body:{path.stem}", data, out, scene_name=scene, caption=caption, dnmodel_path=path, terrain=terrain)


def view(path, *, shot=None, frame=0, width=1280, height=720, **look):
    """Open a record (.dnrec) or a body (.dnmodel or a shipped body's name) in the viewer; with `shot`, render frame `frame`
    to that PNG headless instead and return its path. `look`: look, place, skin and the like, as in renderer.RenderOptions."""
    from diffneusim.viz import viewer as V
    p = str(body_path(path)) if not str(path).endswith((".dnrec", ".jplay")) else str(path)
    assert pathlib.Path(p).is_file(), p
    if shot is not None:
        clip, _orig, _clip, _meta = V.ClipSource().resolve(p, pose_override=None)
        return V.render_shot(clip, shot, frame=frame, width=width, height=height, **look)
    V._run_window(p, None, width, height, frame, **look)
    return None
