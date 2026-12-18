"""Records from simulated states, and the viewer on a record: the public face of the record format (.dnrec).

    from diffneusim.viz import write_record, view
    info = write_record("M356C-SRC", {"q": q, "qd": qd, "lce": lce, "activation": a, "dt": 0.01}, "run.dnrec")
    view("run.dnrec")                          # the interactive viewer (a window)
    view("run.dnrec", shot="frame.png")        # or one frame to a PNG, headless

The states may come from any simulator (a MuJoCo rollout of a policy, this package's own evaluation), in the body's own
coordinates and order:
    q           (T, nq)   generalized positions in the .dnmodel's joint order (free joints: x y z, then the quaternion w x y z)
    qd          (T, nv)   generalized velocities
    lce         (T, nm)   muscle fibre lengths, metres (bodies with muscles)
    activation  (T, nm)   muscle activations in [0, 1] (bodies with muscles)
    dt          scalar    the time between frames, seconds
Optional: action (T, n_actions), reward (T,), z, tau. The body is a shipped body's name (diffneusim.model.bodies()) or a
.dnmodel path; the record embeds the body, so it opens on its own. A copy of a shipped body's .dnmodel whose option floor is a terrain
floor (diffneusim.model.terrain) gives a record that carries that floor's boxes, so the renderer and the viewer draw them.
"""
import pathlib

import numpy as np

from diffneusim.model import body_path, model_dims, model_option, read_model, resolve_body

REQUIRED = ("q", "qd", "dt")
MUSCLE = ("lce", "activation")
OPTIONAL = ("action", "reward", "z", "tau")


def write_record(body, states, out, *, caption=None):
    """Write `states` (see the module doc) of `body` to the record `out` (.dnrec); returns the record's summary."""
    path = body_path(body)
    jm = read_model(path)
    nq, nv, nm, _nb, _nc, _backend = model_dims(jm)
    extra = sorted(set(states) - set(REQUIRED) - set(MUSCLE) - set(OPTIONAL))
    assert not extra, f"unknown state arrays {extra}; known: {REQUIRED + MUSCLE + OPTIONAL}"
    missing = [k for k in REQUIRED + (MUSCLE if nm else ()) if k not in states]
    assert not missing, f"{path.name} needs {missing}"
    data = {k: np.asarray(v, np.float64) for k, v in states.items()}
    dt = float(data["dt"])
    assert data["dt"].ndim == 0 and np.isfinite(dt) and dt > 0, f"dt must be a positive scalar, got {states['dt']!r}"
    T = data["q"].shape[0]
    assert T > 0 and data["q"].shape == (T, nq), f"q {data['q'].shape} != (T, nq={nq}) for {path.name}"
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
    for k, v in data.items():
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


def view(path, *, shot=None, frame=0, width=1280, height=720):
    """Open a record (.dnrec) or a body (.dnmodel or a shipped body's name) in the viewer; with `shot`, render frame `frame`
    to that PNG headless instead and return its path."""
    from diffneusim.viz import viewer as V
    p = str(body_path(path)) if not str(path).endswith((".dnrec", ".jplay")) else str(path)
    assert pathlib.Path(p).is_file(), p
    if shot is not None:
        clip, _orig, _clip, _meta = V.ClipSource().resolve(p, pose_override=None)
        return V.render_shot(clip, shot, frame=frame, width=width, height=height)
    V._run_window(p, None, width, height, frame)
    return None
