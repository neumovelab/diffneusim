"""An engine body from an OpenSim 4.x model file (.osim), without OpenSim:

    from diffneusim.model import osim
    out = osim.compile("gait10dof18musc.osim")        # into the folder gait10dof18musc
    m = diffneusim.Model.load(out["body_dir"])
    print(osim.summary(out["report"]))                # what the import changed, measured (all of it in <name>_import.json there)

or on the command line: python -m diffneusim.model.osim model.osim [out_dir] [--range knee_angle_r=-70:0]

The file is read (reader.py), written as an MJCF file with its extension table, both plain text to look at and to edit, and compiled by
diffneusim.model.mjcf, whose refusals hold here too. MuJoCo is needed for that step only.

What is carried over:
  - bodies: masses, mass centres, inertias; the ground's y axis becomes the engine's z;
  - joints: every OpenSim joint, as hinges and slides of the same coordinates (skeleton.py), so qpos holds OpenSim's coordinate values
    under their names. A joint whose centre and secondary turns move with its angle along splines (a knee) has them as further hinges and
    slides that follow the angle exactly, with no coordinate of their own; approx_joints="fixed_hinge" puts the nearest fixed hinge there
    instead, its error in the report. Coordinate couplers; a locked coordinate holds its default value (unlock and lock change which);
  - muscles (laws.py): Millard2012EquilibriumMuscle, Thelen2003Muscle and DeGrooteFregly2016Muscle with their parameters and curves,
    elastic or rigid tendons, and their minimum activation. A path without wrap objects is carried as its points, conditional and moving
    ones too (pieces.py), so its length is OpenSim's at every pose. Any other path (wrap cylinders, spheres and ellipsoids, a point on the
    ground, a path across an approximated joint) becomes a polynomial of its coordinates fitted to the OpenSim path's length and moment
    arms (paths.py, fit.py), accepted within path_tolerance only. It is fitted over the coordinates' ranges in the file, or over the part of
    them where it can be within the tolerance (a path that changes sides on a wrap object is no polynomial), which a warning and the report
    name; over the ranges the caller gives it is within the tolerance or refused;
  - CoordinateActuators as motors; sphere against floor contacts, with the contact settings the caller gives (contact); display meshes.
What is not is refused by name, or, where it does not change the body's dynamics (markers, controllers, probes, display shapes), counted
in the report. The report also lists what OpenSim has and the engine does not: a contact's stiffness, a fitted path's moment arm past the
range it was fitted over (limits keeps a joint inside the file's range, ranges says which one the fit covers). Of the
file's initial state the pose is carried, as the keyframe "default"; speeds, activations and fibre lengths are the caller's."""
import json
import math
import pathlib
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from diffneusim.model import joint_curve
from diffneusim.model.osim import fit as _fit
from diffneusim.model.osim import laws, meshes, paths, pieces, reader, skeleton

SHORT_TENDON = 0.05   # optimal fibre lengths: the engine runs a shorter tendon as a rigid one (diffneusim.model.muscle_case)
FITS = 4         # paths fitted at a time, each on a thread (every fit draws its own poses, so its numbers do not depend on this)
STACK = 64 << 20  # bytes of stack for each of those threads: OpenBLAS's threaded LU calls itself with half a megabyte or more a level, and a thread's
                  # own stack can be 2 MB (glibc's where the stack limit is "unlimited"); past its end it writes over other memory or crashes
MIN_GAP = 1e-6   # m: path points closer than this at the reference pose are one point (the path's gradient divides by their distance)


def _n(v):
    """numbers as MJCF text, exactly"""
    return " ".join(repr(float(x) + 0.0) for x in np.ravel(v))


def _quat(R):
    """the unit quaternion (w, x, y, z) of a rotation matrix"""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    v = np.linalg.eigh(K)[1][:, -1][[3, 0, 1, 2]]
    v = np.where(np.abs(v) < 1e-16, 0.0, v)
    return v * (1 if v[0] >= 0 else -1)


def _key(k):
    return json.dumps(k)   # a TOML basic string


def _toml(v):
    if isinstance(v, bool):
        return str(v).lower()
    return json.dumps(v) if isinstance(v, (str, list)) else repr(v)


def _soft(d, what):
    assert set(d) == {"solref", "solimp"} and len(d["solref"]) == 2 and len(d["solimp"]) == 5, f"{what}: dict(solref=2 numbers, solimp=5 numbers), got {d!r}"


class _Ranges:
    """the values each coordinate is approximated over: the caller's ranges, else the file's"""

    def __init__(self, model, given):
        self.model, self.used = model, {}
        for c, r in given.items():
            assert c in model.coordinates, f"ranges: no coordinate {c!r}"
            assert c in model.free(), f"ranges: {c!r} is {'coupled' if c in model.couplers else 'locked'}: not a free coordinate"
            assert len(r) == 2 and math.isfinite(r[0]) and math.isfinite(r[1]) and r[0] < r[1], f"ranges: {c!r}: (lo, hi) with lo < hi, got {r!r}"
        self.given = {c: (float(r[0]), float(r[1])) for c, r in given.items()}

    def __call__(self, c, what):
        r = self.given.get(c, self.model.coordinates[c].range)
        assert r is not None and r[0] < r[1], f"{what} is approximated over the range of {c!r}, and the file gives none: ranges={{{c!r}: (lo, hi)}}"
        self.used[c] = r
        return r


def _muscle_paths(model, segs, ranges, tolerance):
    """each muscle's polynomial, or None for a path carried as its points, and the points of those (pieces.sites). The caller's ranges hold as they
    are, the file's may be narrowed"""
    out, exact, bad, jobs = {}, {}, [], {}
    tol = dict(tolerance or {})
    per = {k: tol.pop(k) for k in list(tol) if k not in _fit.TOLERANCE}
    unknown = sorted(set(per) - set(model.muscles)) + sorted(k for t in per.values() for k in t if k not in _fit.TOLERANCE)
    assert not unknown, f"path_tolerance: {unknown}: neither a muscle nor one of {list(_fit.TOLERANCE)}"
    base = {**_fit.TOLERANCE, **tol}
    for mu in model.muscles.values():
        vs = paths.variables(model, mu)
        bodies = {pt.body for pt in mu.points}
        fixed = any(not any(segs[j.child.body].joints for j in model.chain(b)) for b in bodies)     # a point that stays with the ground
        chains = [{j.child.body for j in model.chain(b)} for b in bodies]
        across = set.union(*chains) - set.intersection(*chains)
        pts = None if fixed or mu.wraps or any(segs[b].approximated for b in across) else pieces.sites(model, mu)
        if pts is not None:
            out[mu.name], exact[mu.name] = None, pts
            continue
        assert vs, f"muscle {mu.name!r}: its path crosses no joint"
        hinges = {j["name"] for s in segs.values() for j in s.joints if j["type"] == "hinge"}
        slides = [c for c in vs if c not in hinges]
        assert not slides, (f"muscle {mu.name!r}: " + ("a point of it stays with the ground, and " if fixed else "") + "its path needs a polynomial: the "
                            f"engine's are in hinge angles, not in {slides}")
        assert len(vs) <= _fit.VARIABLES, f"muscle {mu.name!r}: its path depends on {len(vs)} coordinates {vs} (at most {_fit.VARIABLES})"
        lo, hi = np.array([ranges(c, f"muscle {mu.name!r}") for c in vs]).T
        t = {**base, **per.get(mu.name, {})}
        at = [np.clip(model.coordinates[c].default, a, b) for c, a, b in zip(vs, lo, hi)]
        out[mu.name], jobs[mu.name] = None, (model, mu, vs, lo, hi, at, t, [c in ranges.given for c in vs])
    was = threading.stack_size(STACK)
    try:
        with ThreadPoolExecutor(FITS) as pool:
            fits = dict(zip(jobs, pool.map(lambda a: _fit.narrowed(*a), jobs.values())))
    finally:
        threading.stack_size(was)
    for m, p in fits.items():
        _, _, vs, lo, hi, _, t, _ = jobs[m]
        p["tolerance"], p["file"] = t, (lo, hi)
        out[m] = p
        if not p["passed"]:
            e = p["errors"]
            over = [f"{k} {e[k] * 1e3:.2f} mm (at most {t[k] * 1e3:g})" for k in t if e[k] > t[k]]
            at = ", ".join(f"{c} {math.degrees(v):.0f}" for c, v in p["worst"]["arm" if e["arm_max"] / t["arm_max"] > e["length_max"] / t["length_max"]
                                                                            else "length"].items())
            box = ", ".join(f"{c} {math.degrees(a):.0f} to {math.degrees(b):.0f}" for c, a, b in zip(vs, p["lo"], p["hi"]))
            bad.append(f"  {m}: {', '.join(over)}; worst at {at} degrees, within {box}")
    assert not bad, (f"{model.what}: paths no polynomial follows closely enough over their coordinates' ranges:\n" + "\n".join(bad) +
                     "\nNarrow the ranges (ranges={coordinate: (lo, hi)} in radians), or accept the errors by name "
                     "(path_tolerance={muscle: dict(length_max=, arm_rms=, arm_max=)} in metres).")
    return out, exact


def _tensor(v):
    xx, yy, zz, xy, xz, yz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _possible(I):
    """whether some mass distribution has the inertia I about its centre (no principal moment above the sum of the others)"""
    w = np.linalg.eigvalsh(I)
    return w[0] > 0 and w[0] + w[1] >= w[2] * (1 - 1e-9)


def _inertials(model, segs):
    """each segment's (mass, mass centre from its own origin, inertia about it), None without mass, and the bodies counted in their parent:
    OpenSim runs a body with an inertia no mass has, MuJoCo does not; when it is fixed to its parent, the two as one body move the same"""
    out, joined = {}, {}
    for s in reversed(segs.values()):   # children first
        B = model.bodies[s.name]
        m, c, I = B["mass"], B["com"] - s.origin, _tensor(B["inertia"])
        for k in [k for k, p in joined.items() if p == s.name]:
            mk, ck, Ik = out.pop(k)
            ck, Ik = segs[k].pos + segs[k].R @ ck, segs[k].R @ Ik @ segs[k].R.T
            t = m + mk
            new = (m * c + mk * ck) / t
            I = sum(J + n * ((x - new) @ (x - new) * np.eye(3) - np.outer(x - new, x - new)) for J, n, x in ((I, m, c), (Ik, mk, ck)))
            m, c = t, new
        assert m > 0 or not s.joints, f"{model.what}: body {s.name!r} moves and has no mass"
        out[s.name] = (m, c, I) if m > 0 else None
        if m > 0 and not _possible(I):
            assert not s.joints, (f"{model.what}: body {s.name!r}: no mass has the inertia {B['inertia'].tolist()} (a principal moment is above the sum of the "
                                  f"other two, or not positive), and MuJoCo refuses it on a moving body: correct it in the file")
            assert s.parent != "ground", f"{model.what}: body {s.name!r}: no mass has the inertia {B['inertia'].tolist()}: correct it in the file"
            joined[s.name] = s.parent
    return {n: out.get(n) for n in segs}, joined


def _attach(model, segs, exact):
    """the path points each body carries: {body: [(name, position in the segment)]}, each muscle's site names, and the extension table's entry of a
    site that moves or is on its path over an interval only: {name: dict(joint, curve, active)}, in its segment. A polynomial's sites are for
    drawing: the points active at the default pose, where they are then"""
    q0 = model.complete({})
    zero = model.complete({c: np.zeros(1) for c in model.free()})
    X = model.pose(zero)
    sites, names, moving = {b: [] for b in [*segs, "ground"]}, {}, {}
    for mu in model.muscles.values():
        if mu.name in exact:
            names[mu.name] = []
            for i, (pt, e) in enumerate(zip(mu.points, exact[mu.name])):
                if e is None:
                    continue
                n, o = f"{mu.name}-P{i + 1}", segs[pt.body].origin
                sites[pt.body].append((n, e["pos"] - o))
                names[mu.name].append(n)
                if e["curve"] is not None or e["active"] is not None:
                    moving[n] = dict(e, curve=e["curve"] and [[r[0], (np.array(r[1]) - o).tolist(), *r[2:]] for r in e["curve"]])
            continue
        act = paths.points(model, mu, X, q0)[1][0]
        got, last = [], None
        for i, pt in enumerate(mu.points):
            if not act[i]:
                continue
            x = np.reshape(pt.place(q0, model.coordinates), 3)
            R, p = X[pt.body]
            g = (p + reader.apply(R, x))[0]
            if last is not None and np.linalg.norm(g - last) < MIN_GAP:
                continue
            last = g
            n = f"{mu.name}-P{i + 1}"
            sites[pt.body].append((n, skeleton.UP @ x if pt.body == "ground" else x - segs[pt.body].origin))
            got.append(n)
        names[mu.name] = got
    return sites, names, moving


def _mjcf_curve(h):
    """what MuJoCo's joint equality can hold of a curve: its five coefficients exactly when it is one polynomial, else the quartic nearest
    it over its breaks, with its value and rate at 0. Returns (coefficients, the greatest difference there)"""
    if h["curve"] is None:
        return [0.0, h["rate"], 0.0, 0.0, 0.0], 0.0
    if len(h["curve"]) == 1:
        return joint_curve.powers(h["curve"]), 0.0
    q = np.linspace(h["curve"][1][0], h["curve"][-1][0], 401)
    y = joint_curve.value(h["curve"], q)
    s = np.abs(q).max()
    c = np.linalg.lstsq(np.stack([(q / s) ** k for k in (2, 3, 4)], 1), y - h["rate"] * q, rcond=None)[0] / s ** np.arange(2, 5)
    c = [0.0, h["rate"], *map(float, c)]
    return c, float(np.abs(np.polyval(c[::-1], q) - y).max())


def _narrowed(polys):
    """{muscle: {coordinate: ((lo, hi) of its fit, (lo, hi) of the file)}} of the paths fitted over part of the file's ranges"""
    out = {}
    for m, p in polys.items():
        if p is not None:
            cut = {c: ((a, b), (float(x), float(y))) for c, a, b, x, y in zip(p["variables"], p["lo"], p["hi"], *p["file"]) if abs(a - x) + abs(b - y) > 1e-9}
            out.update({m: cut} if cut else {})
    return out


def _common(fitted):
    """{coordinate: (lo, hi)} where every one of the fitted paths over it has its moment arm"""
    out = {}
    for p in fitted:
        for c, a, b in zip(p["variables"], p["lo"], p["hi"]):
            lo, hi = out.get(c, (-math.inf, math.inf))
            out[c] = (max(lo, float(a)), min(hi, float(b)))
    return dict(sorted(out.items()))


def _cuts(narrowed):
    return "; ".join(f"{m}: " + ", ".join(f"{c} {math.degrees(a):.0f} to {math.degrees(b):.0f} of {math.degrees(x):.0f} to {math.degrees(y):.0f}"
                                          for c, ((a, b), (x, y)) in cut.items()) for m, cut in narrowed.items())


def convert(osim, out_dir=None, *, name=None, approx_joints="exact", ranges=None, unlock=(), lock=(), leave_out=(), limits=None, contact=None,
            path_tolerance=None, geometry=()):
    """write the model as <name>.xml (MJCF) and <name>.ext.toml (diffneusim.model.mjcf's extension table) with its meshes into out_dir.
    Returns dict(mjcf, extension, name, report, option), option the .dnmodel's option block. The arguments are compile's"""
    model = reader.read(osim, unlock=unlock, lock=lock, leave_out=leave_out)
    name = name or model.file.stem
    out = pathlib.Path(name if out_dir is None else out_dir)
    g = -model.gravity[1]
    assert model.gravity[0] == model.gravity[2] == 0 and g >= 0, f"{model.what}: gravity {model.gravity.tolist()}: it points down OpenSim's y axis"
    assert model.muscles, f"{model.what}: no muscles: the engine steps a body with muscles"
    rng = _Ranges(model, ranges or {})
    segs = skeleton.build(model, rng, approx_joints)
    joints = [h for s in segs.values() for h in s.joints]
    polys, exact = _muscle_paths(model, segs, rng, path_tolerance)
    cut = _narrowed(polys)
    if cut:
        box = {c: x for c, x in _common(polys[m] for m in cut).items() if any(c in v for v in cut.values())}
        jump = [m for m in cut if polys[m]["before_jump"]]
        warnings.warn(f"{model.what}: {len(cut)} muscle paths ({', '.join(cut)}) follow OpenSim's over part of the file's ranges only, all of them within "
                      + ", ".join(f"{c} {math.degrees(a):.0f} to {math.degrees(b):.0f}" for c, (a, b) in box.items()) + " degrees" + (f" (OpenSim's own path of {', '.join(jump)} jumps there)" if jump else "") + ": past its own part (in the "
                      "report) a muscle has no moment arm about that coordinate. Give the ranges your motions need, ranges={coordinate: (lo, hi)} in radians, "
                      "and a path is within path_tolerance over them or refused by name.", stacklevel=2)
    idle = sorted(set(rng.given) - set(rng.used))
    assert not idle, f"ranges: {idle}: no joint or path is approximated over them, so they would change nothing"
    sites, site_names, moving = _attach(model, segs, exact)
    inertials, joined = _inertials(model, segs)
    laws_ = {m: laws.law(mu) for m, mu in model.muscles.items()}
    out.mkdir(parents=True, exist_ok=True)

    # contacts
    if model.contacts:
        assert contact is not None, (
            f"{model.what}: {len(model.contacts)} contacts ({sorted({c['force'] for c in model.contacts})}): the engine's contact is MuJoCo's, whose "
            f"softness is not OpenSim's stiffness: give it, contact=dict(solref=(timeconst, dampratio), solimp=(dmin, dmax, width, midpoint, "
            f"power)), or import without contacts (leave_out={sorted({c['force'] for c in model.contacts})})")
        _soft(contact, "contact")
        assert len({c["height"] for c in model.contacts}) == 1, f"{model.what}: contacts with floors at different heights"
    else:
        assert contact is None, f"{model.what}: contact settings, and the model has no contacts"
    balls = {}
    for c in model.contacts:
        balls.setdefault((c["body"], tuple(c["pos"]), c["radius"]), []).append(c)
    assert all(len(v) == 1 for v in balls.values()), f"{model.what}: a contact sphere used by two contacts"

    # meshes
    draw, assets, missing = {b: [] for b in [*segs, "ground"]}, {}, []
    if geometry is not False:
        folders = [model.file.parent, model.file.parent / "Geometry", *map(pathlib.Path, geometry)]
        missing = sorted({m["file"] for m in model.meshes if meshes.find(m["file"], folders) is None})
        if missing:
            text = (f"{model.what}: {len(missing)} mesh files not found: {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''} (looked in "
                    f"{', '.join(str(d) for d in folders)})")
            assert not geometry, f"{text}: name their folder too, or import without meshes (geometry=False)"
            warnings.warn(f"{text}: the body is drawn without them. Name their folder, geometry=[folder] (OpenSim's Geometry), or say geometry=False.", stacklevel=2)
        for m in (m for m in model.meshes if m["file"] not in missing):
            key = (m["file"], tuple(m["scale"]))
            if key not in assets:
                stem = pathlib.Path(m["file"].replace("\\", "/")).stem
                assets[key] = dict(name=stem if stem not in {a["name"] for a in assets.values()} else f"{stem}_{len(assets)}",
                                   file=meshes.convert(meshes.find(m["file"], folders), out))
            draw[m["body"]].append((assets[key]["name"], m))

    # the MJCF
    kids = {b: [s for s in segs.values() if s.parent == b] for b in [*segs, "ground"]}
    if limits is not None:
        _soft(limits, "limits (the stops' settings, MuJoCo's solreflimit and solimplimit)")
    lim = "" if limits is None else f' solreflimit="{_n(limits["solref"])}" solimplimit="{_n(limits["solimp"])}"'
    X = [f'<mujoco model={_xml(name)}>', '  <compiler angle="radian" autolimits="false" inertiafromgeom="false"/>',
         f'  <option timestep="0.002" gravity="0 0 {_n(-g)}"><flag eulerdamp="disable"/></option>']
    if assets:
        X += ["  <asset>"] + [f'    <mesh name={_xml(a["name"])} file={_xml(a["file"])} scale="{_n(k[1])}" inertia="shell"/>' for k, a in assets.items()] + ["  </asset>"]
    X.append("  <worldbody>")
    pairs = []

    def geoms(b, origin, turn, pad):
        for i, (mesh, m) in enumerate(draw[b]):
            X.append(f'{pad}<geom name={_xml(f"{b}-{mesh}-{i + 1}")} type="mesh" mesh={_xml(mesh)} pos="{_n(turn @ (m["p"] - origin))}" '
                     f'quat="{_n(_quat(turn @ m["R"]))}" rgba="{_n(m["rgba"])}" group="1" contype="0" conaffinity="0"/>')

    def body(s, pad):
        X.append(f'{pad}<body name={_xml(s.name)} pos="{_n(s.pos)}" quat="{_n(_quat(s.R))}">')
        p2 = pad + "  "
        if inertials[s.name] is not None:
            mass, com, I = inertials[s.name]
            X.append(f'{p2}<inertial pos="{_n(com)}" mass="{_n(mass)}" fullinertia="{_n([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])}"/>')
        for h in s.joints:
            own = h["name"] == h["coordinate"]
            r = model.coordinates[h["coordinate"]].range if own else None
            X.append(f'{p2}<joint name={_xml(h["name"])} type="{h["type"]}" axis="{_n(h["axis"])}"' +
                     ("" if r is None else f' range="{_n(r)}" limited="{"true" if limits is not None else "false"}"{lim}') + "/>")
        for n, x in sites[s.name]:
            X.append(f'{p2}<site name={_xml(n)} pos="{_n(x)}"/>')
        for c in model.contacts:
            if c["body"] == s.name:
                gn = f"contact-{c['name']}"
                X.append(f'{p2}<geom name={_xml(gn)} type="sphere" size="{_n(c["radius"])}" pos="{_n(c["pos"] - s.origin)}" group="3" contype="0" conaffinity="0"/>')
                pairs.append((gn, c))
        geoms(s.name, s.origin, np.eye(3), p2)
        for k in kids[s.name]:
            body(k, p2)
        X.append(f"{pad}</body>")
    geoms("ground", np.zeros(3), skeleton.UP, "    ")
    X += [f'    <site name={_xml(n)} pos="{_n(x)}"/>' for n, x in sites["ground"]]
    if model.contacts:
        X.append(f'    <geom name="floor" type="plane" size="0 0 1" pos="0 0 {_n(model.contacts[0]["height"])}" contype="0" conaffinity="0"/>')
    for s in kids["ground"]:
        body(s, "    ")
    X.append("  </worldbody>")
    if pairs:
        X.append("  <contact>")
        for gn, c in pairs:
            mu = c["friction"]["dynamic_friction"]
            X.append(f'    <pair geom1="floor" geom2={_xml(gn)} condim="3" friction="{_n([mu, mu, 0.005, 0.0001, 0.0001])}" '
                     f'solref="{_n(contact["solref"])}" solimp="{_n(contact["solimp"])}"/>')
        X.append("  </contact>")
    coupled = [h for h in joints if h["name"] != h["coordinate"]]
    if coupled:
        X += ["  <equality>"] + [f'    <joint joint1={_xml(h["name"])} joint2={_xml(h["coordinate"])} polycoef="{_n(_mjcf_curve(h)[0])}"/>'
                                 for h in coupled] + ["  </equality>"]
    X.append("  <tendon>")
    for m, ns in site_names.items():
        X.append(f"    <spatial name={_xml(m)}>" + "".join(f"<site site={_xml(n)}/>" for n in ns) + "</spatial>")
    X += ["  </tendon>", "  <actuator>"]
    for m, w in laws_.items():
        X.append(f'    <general name={_xml(m)} tendon={_xml(m)} dyntype="muscle" gaintype="muscle" biastype="muscle" actearly="true" '
                 f'ctrllimited="true" ctrlrange="0 1" dynprm="{_n([w["tau_act"], w["tau_deact"], 0.0])}" gainprm="0.75 1.05 {_n(w["force"])} 200 0.5 1.6 1.5 1.3 1.2" '
                 f'biasprm="0.75 1.05 {_n(w["force"])} 200 0.5 1.6 1.5 1.3 1.2" lengthrange="0.01 2"/>')
    motors, dropped = [], []
    held = {h["name"] for h in joints if h["name"] == h["coordinate"]}
    for a in model.actuators:
        if a["coordinate"] not in held:
            assert a["coordinate"] not in model.couplers, f"{model.what}: actuator {a['name']!r} drives the coupled coordinate {a['coordinate']!r}: not in the engine"
            dropped.append(a["name"])
            continue
        lo, hi = a["lo"], a["hi"]
        assert lo == -hi and hi > 0 and a["optimal_force"] > 0, (
            f"{model.what}: actuator {a['name']!r}: controls from {lo:g} to {hi:g}, optimal force {a['optimal_force']:g}: the engine's motors push "
            f"both ways alike")
        peak = a["optimal_force"] * (hi if math.isfinite(hi) else 1.0)
        motors.append(dict(name=a["name"], coordinate=a["coordinate"], peak=peak, unlimited=not math.isfinite(hi)))
        X.append(f'    <motor name={_xml(a["name"])} joint={_xml(a["coordinate"])} gear="{_n(peak)}" ctrllimited="true" ctrlrange="-1 1"/>')
    X.append("  </actuator>")
    default = [float(skeleton.position(h, model.coordinates[h["coordinate"]].default)) for h in joints]   # (free coordinates; MuJoCo's qpos in body order)
    order = _depth_first(kids)
    at = {id(h): v for h, v in zip(joints, default)}
    qpos = [at[id(h)] for s in order for h in s.joints]
    X += [f'  <keyframe><key name="default" qpos="{_n(qpos)}"/></keyframe>', "</mujoco>", ""]
    xml = out / f"{name}.xml"
    xml.write_bytes("\n".join(X).encode())

    # the extension table
    sets, T = {}, []
    for m, w in laws_.items():
        k = json.dumps(w["set"], sort_keys=True)
        cn = sets.setdefault(k, f"curves_{len(sets) + 1}")
        T.append(f"[actuator.{_key(m)}]\n" + "".join(f"{a} = {_toml(v)}\n" for a, v in w["actuator"].items()) + f"curves = {_key(cn)}\n")
        p = polys[m]
        if p is not None:
            T.append(f'[path_poly.{_key(m)}]\nchart = "zxy"\nvariables = [' + ", ".join(f"{{joint = {_key(c)}}}" for c in p["variables"]) + "]\n" +
                     "".join(f"{a} = {_toml(p[a])}\n" for a in ("lo", "hi", "exponents", "coef")))
    for k, cn in sets.items():
        T += _tables(f"millard.{cn}", json.loads(k))
    curved = [h for h in joints if h["curve"] is not None and len(h["curve"]) > 1]
    if curved:
        T.append("# joints that follow another one's coordinate q along a spline: rows [x0, c0, c1, c2, c3, c4], the sum of c_k (q - x0)^k; a row\n"
                 "# holds from its x0 on, the first below the second's. The polycoef of their joint equalities is the nearest quartic, for MuJoCo")
        T += [f"[joint.{_key(h['name'])}.curve]\nrows = [\n" + "".join(f"    {_toml(r)},\n" for r in h["curve"]) + "]\n" for h in curved]
    if moving:
        T.append("# path points that are on their muscle's path over a part of a coordinate only (active: while lo <= q < hi), or that move with one\n"
                 "# (curve: rows [x0, c0, .. c4] as above, each c an [x, y, z] in the body)")
        T += [f"[site.{_key(n)}]\n" + ("" if e["curve"] is None else f"joint = {_key(e['joint'])}\ncurve = [\n" + "".join(f"    {_toml(r)},\n" for r in e["curve"]) + "]\n")
              + ("" if e["active"] is None else f"active = {{joint = {_key(e['active'][0])}, range = {_toml(list(e['active'][1:]))}}}\n") for n, e in moving.items()]
    ext = out / f"{name}.ext.toml"
    ext.write_bytes("\n".join(T).encode())

    smooth = {w["smoothing"] for w in laws_.values()}
    assert len(smooth) == 1, (f"{model.what}: muscles with different activation laws (steepness {sorted(map(str, smooth))}): the engine runs one for the "
                              f"whole body")
    b = smooth.pop()
    report = _report(model, name, segs, joints, polys, exact, rng, laws_, motors, dropped, contact, limits, assets, joined)
    report.update(narrowed_paths={m: {c: dict(fitted=a, file=b, before_jump=c in polys[m]["before_jump"]) for c, (a, b) in v.items()} for m, v in cut.items()}, meshes_not_found=missing)
    return dict(mjcf=xml, extension=ext, name=name, report=report, option={} if b is None else {"activation_smoothing": b}, model=model, segments=segs,
                sites=site_names, moving=moving)


def _xml(s):
    from xml.sax.saxutils import quoteattr
    return quoteattr(s)


def _depth_first(kids):
    out = []

    def go(s):
        out.append(s)
        for k in kids[s.name]:
            go(k)
    for s in kids["ground"]:
        go(s)
    return out


def _tables(path, d):
    """a nested table as TOML sections"""
    own = [f"{k} = {_toml(v)}\n" for k, v in d.items() if not isinstance(v, dict)]
    out = [f"[{path}]\n" + "".join(own)] if own else []
    for k, v in d.items():
        if isinstance(v, dict):
            out += _tables(f"{path}.{k}", v)
    return out


def _report(model, name, segs, joints, polys, exact, rng, laws_, motors, dropped, contact, limits, assets, joined):
    fitted = {m: p for m, p in polys.items() if p is not None}
    r = dict(model=name, file=model.what, bodies=len(segs), mass=sum(b["mass"] for b in model.bodies.values()),
             coordinates={c: dict(default=k.default, range=k.range) for c, k in model.coordinates.items() if c in model.free()},
             locked={c: k.default for c, k in model.coordinates.items() if k.locked and c not in model.couplers},
             coupled={c: v[0] for c, v in model.couplers.items()}, stops=limits is not None, approximated_over=dict(rng.used),
             approximated_joints=[{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.approximated.items() if k != "R0"}
                                  for s in segs.values() if s.approximated],
             curved_joints={h["name"]: dict(body=s.name, type=h["type"], coordinate=h["coordinate"], pieces=len(h["curve"]), mjcf_error=_mjcf_curve(h)[1])
                            for s in segs.values() for h in s.joints if h["curve"] is not None},
             muscles=len(polys), paths_as_points=sorted(exact),
             paths_in_pieces={m: dict(paths=math.prod(len(v) + 1 for v in at.values()), at=at) for m, at in ((m, pieces.switches(e)) for m, e in exact.items()) if at},
             fitted_paths={m: dict(variables=p["variables"], range=list(map(list, zip(p["lo"], p["hi"]))), degree=p["degree"], terms=len(p["coef"]),
                                   **p["errors"], tolerance=p["tolerance"], worst=p["worst"], poses=p["poses"], jumps=p["jumps"]) for m, p in fitted.items()},
             motors=motors, meshes=len(assets), inertia_in_parent=joined, left_out=dict(model.left_out), not_carried=[])
    N = r["not_carried"]
    if dropped:
        N.append(f"actuators on locked coordinates: {', '.join(dropped)}")
    un = [m["name"] for m in motors if m["unlimited"]]
    if un:
        N.append(f"no control limit in OpenSim, [-1, 1] times the optimal force here: {', '.join(un)}")
    short = [m for m, w in laws_.items() if not w["actuator"]["ignore_tendon_compliance"]
             and w["actuator"]["tendon_slack_length"] < SHORT_TENDON * w["actuator"]["optimal_fiber_length"]]
    if short:
        N.append(f"the elastic tendon of {', '.join(short)}: one shorter than {SHORT_TENDON} optimal fibre lengths is rigid here")
    box = _common(fitted.values())
    past = [c for c, (lo, hi) in box.items() if limits is None or model.coordinates[c].range is None or lo > model.coordinates[c].range[0]
            or hi < model.coordinates[c].range[1]]
    if past:
        N.append("fitted paths past the ranges they are fitted over: a length holds there, so the muscle has no moment arm about that coordinate; "
                 "no stop keeps the body inside for " + ", ".join(f"{c} ({math.degrees(box[c][0]):.0f} to {math.degrees(box[c][1]):.0f} degrees)" for c in past))
    jumps = {m: p["jumps"] for m, p in fitted.items() if p["jumps"] > 0}
    if jumps:
        N.append("jumps of an OpenSim path's length, where a point or a wrap comes in: moment arms are not compared across them (" +
                 ", ".join(f"{m} at {100 * x:.2g} % of the poses" for m, x in jumps.items()) + ")")
    if model.contacts:
        f = {k: ", ".join(f"{x:g}" for x in sorted({c["friction"][f"{k}_friction"] for c in model.contacts})) for k in ("dynamic", "static", "viscous")}
        N.append(f"the contacts' stiffness, dissipation, viscous friction and transition velocity; friction is the dynamic coefficient {f['dynamic']} "
                 f"(static {f['static']}, viscous {f['viscous']} in OpenSim); solref {list(contact['solref'])}, solimp {list(contact['solimp'])}")
    if any(c["together"] for c in model.contacts):
        N.append("contact between the spheres of one HuntCrossleyForce: they meet the floor only")
    turned = [j.name for j in model.joints if j.cls in ("BallJoint", "FreeJoint") and any(c in model.free() for c in j.coordinates)]
    if turned:
        N.append(f"the speeds of {', '.join(turned)}: OpenSim's are the angular velocity, here they are the rates of the three angles")
    if limits is None:
        N.append("the coordinates' ranges as stops: a joint turns past them freely, as in OpenSim (limits=dict(solref=, solimp=) makes them stops)")
    return r


def check(conv, poses=200, seed=0):
    """the written MJCF against the OpenSim model at random poses (inside the ranges joints and paths were approximated over), in MuJoCo:
    how far a body's mass centre is from its place in OpenSim at most (m), over the bodies whose joints are all exact and over the others,
    and the greatest length error (m) of a path carried as points, its moving and conditional ones placed as the extension table says. The exact ones
    must agree to a micrometre. Also the greatest jump (m) of OpenSim's length, and so of the engine's, where a conditional point comes in"""
    import mujoco
    model, segs = conv["model"], conv["segments"]
    m = mujoco.MjModel.from_xml_path(str(conv["mjcf"]))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    q = model.complete({c: rng.uniform(*(conv["report"]["approximated_over"].get(c) or model.coordinates[c].range or (-1.0, 1.0)), poses) for c in model.free()})
    X = model.pose(q)
    joints = [h for s in segs.values() for h in s.joints]
    adr = {h["name"]: int(m.joint(h["name"]).qposadr[0]) for h in joints}
    pts = [mu for mu in model.muscles.values() if conv["report"]["fitted_paths"].get(mu.name) is None]
    want = {mu.name: paths.path(model, mu, X, q)["length"] for mu in pts}
    for mu in pts:
        P, on = paths.points(model, mu, X, q)
        for i in range(poses):
            assert np.linalg.norm(np.diff(P[i, on[i]], axis=0), axis=1).min() > MIN_GAP, (
                f"muscle {mu.name!r}: two points of its path coincide at " + ", ".join(f"{c} = {q[c][i]:.4g}" for c in paths.variables(model, mu)))
    site = {n: (int(m.site(n).bodyid[0]), m.site(n).pos.copy(), conv["moving"].get(n)) for ns in conv["sites"].values() for n in ns}

    def length_of(name, i):
        x = []
        for b, at, e in (site[n] for n in conv["sites"][name]):
            if e is None or e["active"] is None or e["active"][1] <= q[e["active"][0]][i] < e["active"][2]:
                at = at if e is None or e["curve"] is None else joint_curve.place(e["curve"], q[e["joint"]][i])
                x.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ at)
        return float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())
    near = {b: any(segs[j.child.body].approximated for j in model.chain(b)) for b in segs}
    err, far, length = 0.0, 0.0, 0.0
    com = {b: (X[b][1] + reader.apply(X[b][0], model.bodies[b]["com"])) @ skeleton.UP.T for b in segs}
    for i in range(poses):
        for h in joints:
            d.qpos[adr[h["name"]]] = skeleton.position(h, q[h["coordinate"]][i])
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        for b in segs:
            k = m.body(b).id
            c = np.broadcast_to(com[b], (poses, 3))[i]
            e = float(np.linalg.norm(d.xpos[k] + d.xmat[k].reshape(3, 3) @ (model.bodies[b]["com"] - segs[b].origin) - c))
            if near[b]:
                far = max(far, e)
            else:
                err = max(err, e)
        length = max([length] + [abs(length_of(mu.name, i) - want[mu.name][i]) for mu in pts])
    assert err < 1e-6 and length < 1e-6, f"{conv['name']}: the written MJCF is off by {err:.2e} m (bodies), {length:.2e} m (paths)"
    jump = {}
    for name, p in conv["report"]["paths_in_pieces"].items():
        mu, e = model.muscles[name], [e["active"] for n, e in conv["moving"].items() if n in conv["sites"][name] and e["active"] is not None]
        for c, x in sorted({(c, x) for c, lo, hi in e for x in (lo, hi)}):
            others = {f: np.append(q[f], model.coordinates[f].default) for f in model.free()}
            a, b = (paths.path(model, mu, model.pose(k), k)["length"] for k in (model.complete({**others, c: np.full(poses + 1, x + s)}) for s in (-1e-9, 1e-9)))
            jump.setdefault(name, []).append((float(np.abs(a - b)[-1]), float(np.abs(a - b).max())))   # (the last pose is the default one)
    return dict(poses=poses, exact_bodies_m=err, bodies_past_approximated_joints_m=far, point_paths_m=length,
                point_path_jumps_m={m: dict(default_pose=max(x for x, _ in v), any_pose=max(x for _, x in v)) for m, v in jump.items()})


def compile(osim, out_dir=None, *, name=None, nsub=5, approx_joints="exact", ranges=None, unlock=(), lock=(), leave_out=(), limits=None, contact=None,
            path_tolerance=None, geometry=()):
    """compile the OpenSim model at osim into the body directory out_dir (default: a folder with the model's name in the working directory),
    which diffneusim.Model.load reads. Everything else is for models or motions that need it:
      approx_joints    what becomes of a joint whose centre or secondary turns move with its angle: "exact" (default), "fixed_hinge" (the
                       nearest hinge, a smaller tree) or "refuse"
      ranges           {coordinate: (lo, hi)} in radians: what joints and paths are approximated over, in place of the file's ranges. A path is
                       within path_tolerance over them or refused; over the file's it is fitted to the part where it can be, with a warning
      unlock, lock     coordinates to free although the file locks them, or to hold at their default
      leave_out        names or classes of forces and constraints to import the model without
      limits           dict(solref=, solimp=): make the file's coordinate ranges stops with MuJoCo's limit settings (default: no stops)
      contact          dict(solref=, solimp=): the contacts' settings (MuJoCo's); needed when the model has contacts
      path_tolerance   dict(length_max=, arm_rms=, arm_max=) in metres (metres per radian), for all paths or by muscle {muscle: dict}: what a
                       fitted path may be off (default 0.5 mm, 1 mm, 3 mm)
      geometry         folders to look for mesh files in, beside the model's own and its Geometry/; False: no meshes
    Returns diffneusim.model.mjcf.compile's dict with mjcf, extension (the written files) and report"""
    from diffneusim.model import mjcf
    conv = convert(osim, out_dir, name=name, approx_joints=approx_joints, ranges=ranges, unlock=unlock, lock=lock, leave_out=leave_out, limits=limits,
                   contact=contact, path_tolerance=path_tolerance, geometry=geometry)
    conv["report"]["check"] = check(conv)
    out_dir = conv["mjcf"].parent
    res = mjcf.compile(conv["mjcf"], out_dir, nsub=nsub, name=conv["name"], extension=conv["extension"])
    if conv["option"]:
        head, text = res["model"].read_text().split("\n", 1)
        res["model"].write_bytes((head + "\n" + json.dumps(dict(json.loads(text), option=conv["option"]), indent=1) + "\n").encode())
    (pathlib.Path(out_dir) / f"{conv['name']}_import.json").write_bytes((json.dumps(conv["report"], indent=1) + "\n").encode())
    return dict(res, mjcf=conv["mjcf"], extension=conv["extension"], report=conv["report"])


def summary(report):
    """the report as a few lines of text"""
    r = report
    k = r["check"]
    out = [f"{r['file']}: {r['bodies']} bodies, {r['mass']:.2f} kg, {len(r['coordinates'])} coordinates, {r['muscles']} muscles, {len(r['motors'])} motors",
           f"  bodies agree with OpenSim's joints to {k['exact_bodies_m'] * 1e3:.1e} mm, {len(r['paths_as_points'])} paths carried as points to {k['point_paths_m'] * 1e3:.1e} mm"]
    J = r["paths_in_pieces"]
    if J:
        jump = k["point_path_jumps_m"]
        a, b = (max(jump, key=lambda m: jump[m][p], default=None) for p in ("default_pose", "any_pose"))
        out.append(f"  {len(J)} of those with conditional or moving points" + ("" if a is None else f"; where a conditional one comes in the length jumps, as OpenSim's, "
                   f"by up to {jump[a]['default_pose'] * 1e3:.2f} mm ({a}) with the other joints at their default, {jump[b]['any_pose'] * 1e3:.1f} mm ({b}) at any pose"))
    if r["locked"]:
        out.append("  locked at their default: " + ", ".join(r["locked"]))
    if r["curved_joints"]:
        by = {}
        for n, h in r["curved_joints"].items():
            by.setdefault((h["body"], h["coordinate"]), []).append(n)
        out.append("  exact, on curves: " + "; ".join(f"{b} ({len(v)} with {c})" for (b, c), v in by.items()))
    for a in r["approximated_joints"]:
        out.append(f"  {a['joint']}: a fixed hinge over {math.degrees(a['range'][0]):.0f} to {math.degrees(a['range'][1]):.0f} degrees, off by up to "
                   f"{a['error_mm']:.2f} mm (rms {a['rms_mm']:.2f}) and {a['error_deg']:.2f} degrees (rms {a['rms_deg']:.2f})")
    for b, p in r["inertia_in_parent"].items():
        out.append(f"  {b}: no mass has its inertia; fixed to {p}, it is counted there (the same motion)")
    if r["approximated_joints"]:
        out.append(f"  mass centres past those joints: up to {k['bodies_past_approximated_joints_m'] * 1e3:.1f} mm from OpenSim's")
    F = r["fitted_paths"]
    if F:
        m = max(F, key=lambda x: F[x]["length_max"])
        a = max(F, key=lambda x: F[x]["arm_max"])
        out.append(f"  {len(F)} fitted path{'s' * (len(F) > 1)}: length off by up to {F[m]['length_max'] * 1e3:.2f} mm ({m}), moment arm by up to "
                   f"{F[a]['arm_max'] * 1e3:.2f} mm ({a})")
    if r["narrowed_paths"]:
        out.append(f"  over part of the file's ranges only (degrees; past them no moment arm about that coordinate): "
                   + _cuts({m: {c: (x["fitted"], x["file"]) for c, x in v.items()} for m, v in r["narrowed_paths"].items()}))
    if r["meshes_not_found"]:
        out.append(f"  drawn without {len(r['meshes_not_found'])} mesh files that were not found: {', '.join(r['meshes_not_found'][:8])}"
                   + (" ..." if len(r["meshes_not_found"]) > 8 else ""))
    out += [f"  not carried: {x}" for x in r["not_carried"]]
    if r["left_out"]:
        out.append("  left out: " + ", ".join(f"{x} ({n})" for x, n in r["left_out"].items()))
    return "\n".join(out)
