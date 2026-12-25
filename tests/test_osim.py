"""The OpenSim model importer (diffneusim.model.osim), CPU only; OpenSim is not needed: its numbers are in data/osim_reference.json
(data/osim_reference.py writes them with OpenSim 4.6).

Four small models written for these tests: osim_leg.osim (Millard muscles over a sphere and a cylinder, moving and conditional path
points, a knee whose centre and secondary turn move with its angle, a patella coupled to it, a locked back, toes with an inertia no mass
has, contacts), osim_arm.osim (DeGrooteFregly muscles, a planar root, a slider, motors), osim_elbow.osim (Thelen muscles, with their own
strains, shape factors and smallest activations) and osim_joints.osim (every joint class, nested offset frames).

  1. The reader: bodies' places and muscle lengths at OpenSim's random poses.
  2. The written MJCF and the fits: the joints, on curves too, and point paths, their conditional and moving points too, against the reader in
     MuJoCo, the fixed hinge's error against its report, the polynomials against the path rule on poses the fit has not seen.
  3. The compiled bodies: the accelerations without muscles against OpenSim's (to its round-off); tendon forces, fibre velocities and
     joint accelerations of the CPU engine against OpenSim's at the same states; the step; the muscles' adjoint against central
     differences. (The GPU: tests/test_osim_gpu.py.)
  4. Everything refused, by name; the command line; the meshes.

    python -m pytest tests/test_osim.py -s
"""
import itertools
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info, joint_curve, osim  # noqa: E402
from diffneusim.model.osim import fit, laws, meshes, paths, pieces, reader, skeleton  # noqa: E402
from diffneusim.model.osim.__main__ import main, parser  # noqa: E402

if "D16_BODY" not in dno.OPTIONS:   # Soft14's import names a body build; every test here passes its own law
    dno.set(D16_BODY=body_info("M356C-SRC")["tag"])

DATA = ROOT / "tests" / "data"
REF = json.loads((DATA / "osim_reference.json").read_text())
FILES = {k: DATA / f"osim_{k}.osim" for k in ("leg", "arm", "joints", "elbow")}
SOFT = dict(solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0))
ARGS = dict(leg=dict(name="leg", contact=SOFT), hinge=dict(name="hinge", approx_joints="fixed_hinge", contact=SOFT), arm=dict(name="arm"), elbow=dict(name="elbow"))
FILES["hinge"], REF["hinge"] = FILES["leg"], REF["leg"]   # the leg with the nearest fixed hinges in place of the knee's moving joints
TOL_WRAP = dict(WrapCylinder=6e-4, WrapEllipsoid=2e-5)   # m: OpenSim turns their tangent points in steps until these are close enough (a cylinder's 0.1 degrees)


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the reader

@pytest.mark.parametrize("key", ["leg", "arm", "joints", "elbow"])
def test_reader_against_opensim(key):
    m, ref = reader.read(FILES[key]), REF[key]
    assert m.free() == ref["coordinates"] and list(m.muscles) == ref["muscles"]
    P = ref["poses"]
    Q = np.array(P["q"])
    q = m.complete({c: Q[:, i] for i, c in enumerate(m.free())})
    X = m.pose(q)
    assert set(P["bodies"]) == set(m.bodies)
    off = max(max(np.abs(X[b][0].reshape(-1, 9) - np.array(v)[:, :9]).max(), np.abs(X[b][1] - np.array(v)[:, 9:]).max())
              for b, v in P["bodies"].items())
    print(f"{key}: bodies {off:.1e}")
    tol = 1e-8 if m.couplers else 1e-12   # (OpenSim solves a coupled coordinate to its assembly accuracy)
    assert off < tol
    for n, want in P["length"].items():
        r = paths.path(m, m.muscles[n], X, q)
        e = float(np.abs(r["length"] - want).max())
        print(f"  {n}: {e:.1e} m, wraps in use at {r['wrapped'].sum(0).tolist()} of {len(Q)} poses")
        assert e < max([tol] + [TOL_WRAP.get(w.cls, tol) for w, _, _ in m.muscles[n].wraps]), n
        if m.muscles[n].wraps:
            assert 0 < r["wrapped"].sum() < len(Q), f"{n}: both the free and the wrapped path are to be seen"


def test_ellipsoid_against_opensim():
    """the path between random points over an ellipsoid, for every method and three quadrants. OpenSim turns the tangent points by Newton's steps,
    which with a quadrant now and then stop elsewhere or not at all (its length is no number there), so nine in ten of those are to agree"""
    text, used, agree = (DATA / "osim_ellipsoid.osim").read_text(), 0, {}
    for r in REF["ellipsoid"]:
        f = _write("ellipsoid", text.replace("<quadrant>all<", f"<quadrant>{r['quadrant']}<").replace("<method>hybrid<", f"<method>{r['method']}<"))
        m, P, want = reader.read(f), np.array(r["ends"]), np.array(r["length"], dtype=np.float64)
        q = m.complete({f"{b}_{k}": P[:, 3 * i + j] for i, b in enumerate("ab") for j, k in enumerate("xyz")})
        got = paths.path(m, m.muscles["string"], m.pose(q), q)
        e = np.where(np.isfinite(want), np.abs(got["length"] - want), np.inf)
        w = got["wrapped"][:, 0]
        print(f"{r['method']} {r['quadrant']}: {w.sum()} of {len(P)} on the ellipsoid, lengths within {np.median(e):.1e} m for half of them, {e.max():.1e} m for all")
        assert np.isfinite(got["length"]).all() and (got["length"] >= np.linalg.norm(P[:, :3] - P[:, 3:], axis=1) - 1e-12).all()
        agree.setdefault((r["method"], r["quadrant"] == "all"), []).extend(e < TOL_WRAP["WrapEllipsoid"])
        used += w.sum()
    print({k: f"{sum(v)} of {len(v)}" for k, v in agree.items()})
    assert used > 150 and len(agree) == 6 and all(np.mean(v) >= (1.0 if free else 0.9) for (_, free), v in agree.items()), agree


def test_defaults_and_functions():
    """a property the file leaves out: the file's <defaults> object of the class, then the class's value; a table on a line is a line"""
    text = FILES["arm"].read_text()
    d = "<defaults><DeGrooteFregly2016Muscle name=\"default\"><fiber_damping>0.02</fiber_damping></DeGrooteFregly2016Muscle></defaults>"
    m = reader.read(_write("arm_defaults", text.replace("<gravity>", d + "<gravity>")))
    assert m.muscles["deltoid"].p.number("fiber_damping", 0.0) == 0.02 and m.muscles["brachialis"].p.number("fiber_damping", 0.0) == 0.01
    f = lambda s: reader.function(reader.ET.fromstring(s), {}, "f")   # noqa: E731
    line = f("<SimmSpline><x>0 1 3</x><y>1 3 7</y></SimmSpline>")
    assert isinstance(line, reader.Linear) and (line.slope, line.offset) == (2.0, 1.0)
    twice = f("<MultiplierFunction><function><PolynomialFunction><coefficients>3 1</coefficients></PolynomialFunction></function><scale>2</scale>"
              "</MultiplierFunction>")
    assert isinstance(twice, reader.Linear) and (twice.slope, twice.offset) == (6.0, 2.0)
    one = f("<PolynomialFunction/>")   # (PolynomialFunction.h: coefficients {1})
    assert isinstance(one, reader.Linear) and (one.slope, one.offset) == (0.0, 1.0)
    x, y = np.array([0.0, 0.4, 1.0, 1.7]), np.array([0.0, 0.3, -0.2, 0.1])
    s = reader.SimmSpline(x, y)
    assert np.allclose(s(x), y, atol=1e-14) and np.isclose(s(np.array(2.7)) - s(np.array(1.7)), s.b[-1])   # through its points, a line outside
    assert f("<PiecewiseLinearFunction><x>0 1 2</x><y>0 1 0</y></PiecewiseLinearFunction>")(np.array([-1.0, 0.5, 1.5, 3.0])).tolist() == [-1, 0.5, 0.5, -1]


def test_frames_by_their_path():
    """two frames of one name are told apart by their paths, as OpenSim does; a path that leads nowhere is refused, whatever its last name"""
    text = FILES["joints"].read_text()
    a = reader.read(FILES["joints"])
    where = "<socket_parent_frame>c_offset</socket_parent_frame>"   # the universal joint's own; the gimbal has a c_offset too
    q = a.complete({c: np.array([0.3]) for c in a.free()})
    for path, same in (("/jointset/universal/c_offset", True), ("../universal/c_offset", True), ("/jointset/gimbal/c_offset", False)):
        X = reader.read(_write("paths", text.replace(where, where.replace("c_offset<", path + "<")))).pose(q)["d"]
        assert np.array_equal(X[1], a.pose(q)["d"][1]) is same, path
    for path in ("/jointset/c_offset", "/c_offset", "/bodyset/c/c_offset"):
        with pytest.raises(AssertionError, match=f"joint 'universal': socket_parent_frame: frame '{path}' is not in the file"):
            reader.read(_write("paths", text.replace(where, where.replace("c_offset<", path + "<"))))
    more = reader.read(_write("paths", text.replace("<components>", "<components><Station name=\"s\"/>").replace("<JointSet>", "<components><Marker name=\"m\"/></components><JointSet>")))
    assert more.left_out == dict(markers=1, stations=1)
    with pytest.raises(AssertionError, match="sit on each other"):
        reader.read(_write("paths", text.replace("<socket_parent>..</socket_parent>", "<socket_parent>../twice</socket_parent>")))


HUNT = """<HuntCrossleyForce name="sole"><HuntCrossleyForce::ContactParametersSet name="contact_parameters"><objects>
  <HuntCrossleyForce::ContactParameters><geometry>floor heel ball</geometry><stiffness>1e7</stiffness><dissipation>0.5</dissipation>
  <static_friction>0.9</static_friction><dynamic_friction>0.7</dynamic_friction><viscous_friction>0.6</viscous_friction>
  </HuntCrossleyForce::ContactParameters></objects></HuntCrossleyForce::ContactParametersSet></HuntCrossleyForce>"""


def _hunt(text):
    """the leg with one HuntCrossleyForce, as OpenSim writes it, in place of its two smooth contacts"""
    a, b = text.index("<SmoothSphereHalfSpaceForce"), text.rindex("</SmoothSphereHalfSpaceForce>") + len("</SmoothSphereHalfSpaceForce>")
    return (text[:a] + HUNT + text[b:]).replace("-1.5707963267948966</orientation>", "-1.57079633</orientation>")


def test_hunt_crossley(tmp_path):
    """OpenSim's own element names have double colons, which are no XML namespaces; its floor's quarter turn has nine digits in many files"""
    m = reader.read(_write("hunt", _hunt(FILES["leg"].read_text())))
    a = reader.read(FILES["leg"])
    assert [c["name"] for c in m.contacts] == ["sole_heel", "sole_ball"] and [c["body"] for c in m.contacts] == [c["body"] for c in a.contacts]
    assert all(np.array_equal(c["pos"], k["pos"]) and c["friction"] == dict(static_friction=0.9, dynamic_friction=0.7, viscous_friction=0.6)
               for c, k in zip(m.contacts, a.contacts))
    r = osim.convert(m.file, tmp_path, **ARGS["leg"])["report"]
    assert any("friction is the dynamic coefficient 0.7 " in x for x in r["not_carried"]) and any("they meet the floor only" in x for x in r["not_carried"])


def test_moving_point_stops_at_its_range():
    """past its coordinate's range a moving point stays where it is at the end (MovingPathPoint.cpp getLocation)"""
    m = reader.read(FILES["leg"])
    pt, mu = next((p, mu) for mu in m.muscles.values() for p in mu.points if p.moving)
    c = next(c for c, _ in pt.moving if c)
    lo, hi = m.coordinates[c].range
    x = pt.place(m.complete({c: np.array([lo - 0.3, lo, hi, hi + 0.3])}), m.coordinates)
    assert np.array_equal(x[0], x[1]) and np.array_equal(x[2], x[3]) and np.linalg.norm(x[1] - x[2]) > 1e-3, mu.name


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the written MJCF and the fits

TMP = None


@pytest.fixture(autouse=True, scope="module")
def _tmp(tmp_path_factory):
    global TMP
    TMP = tmp_path_factory.mktemp("osim")


def _write(name, text):
    p = TMP / f"{name}.osim"
    p.write_text(text)
    return p


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("osim_built")
    return {k: osim.compile(FILES[k], d / k, **a) for k, a in ARGS.items()}


def test_arm_is_exact(built):
    r = built["arm"]["report"]
    assert r["approximated_joints"] == [] and r["check"]["exact_bodies_m"] < 1e-12 and r["check"]["point_paths_m"] < 1e-12
    assert r["paths_as_points"] == ["brachialis", "deltoid", "extensor"] and list(r["fitted_paths"]) == ["triceps"]
    L = built["arm"]["law_dict"]
    assert L["nq"] == L["nv"] == 7 and L["limits"] == []
    assert [(m["name"], m["gear"]) for m in L["motors"]] == [("elbow_flexion_motor", 20.0), ("reach_motor", 30.0)]   # optimal force x control limit


def test_moving_joints_are_exact(built):
    """the knee's moving centre and secondary turn and the kneecap's path, SimmSplines of the knee angle, as joints that follow it: no
    coordinate more than OpenSim's, every body in its place, the splines' own values and slopes, the MJCF's quartics near them"""
    b, model = built["leg"], reader.read(FILES["leg"])
    r, L = b["report"], b["law_dict"]
    print(osim.summary(r))
    assert r["approximated_joints"] == [] and r["check"]["exact_bodies_m"] < 1e-12
    assert L["nq"] == L["nv"] == len(REF["leg"]["coordinates"])
    J = r["curved_joints"]
    assert {(h["body"], h["type"]) for h in J.values()} == {("tibia_r", "hinge"), ("tibia_r", "slide"), ("patella_r", "slide")} and len(J) == 5
    assert all(h["coordinate"] == "knee_angle_r" and h["mjcf_error"] < 0.02 for h in J.values())
    law = {x["joint_name"]: x for x in L["bodies"][1:]}
    q = np.linspace(-2.6, 0.5, 400)
    for name, h in J.items():
        rows = law[name]["curve"]
        assert law[name]["qadr"] == -1 and law[name]["master_qadr"] == law["knee_angle_r"]["qadr"] and len(rows) == h["pieces"]
        x = np.array([r[0] for r in rows[1:]])
        assert (np.diff(x) > 0).all()
    j = next(j for j in model.joints if j.name == "patellofemoral_r")   # (its splines are of its own coordinate, a line of the knee's)
    f, beta = j.translations[0][2], model.complete({"knee_angle_r": q})["knee_beta_r"]
    follows = [n for n, h in J.items() if h["body"] == "patella_r"]
    want = f(beta) - f(model.complete({"knee_angle_r": np.zeros(1)})["knee_beta_r"])
    assert min(np.abs(joint_curve.value(law[n]["curve"], q) - want).max() for n in follows) < 1e-15


def test_conditional_and_moving_points_are_exact(built):
    """the leg's paths without a wrap are carried as their points: hamstrings_r's moving one on its splines of the knee angle, held past the
    coordinate's range, tibialis_r's conditional one over its interval, 1e-5 wider at both ends (ConditionalPathPoint.cpp), vasti_r over the knee's
    curved joints. The length jumps where the conditional point comes in, by as much as OpenSim's"""
    b, model = built["leg"], reader.read(FILES["leg"])
    r = b["report"]
    assert r["paths_as_points"] == ["gluteus_r", "hamstrings_r", "soleus_r", "tibialis_r", "vasti_r"] and list(r["fitted_paths"]) == ["iliopsoas_r", "gastrocnemius_r"]
    assert r["check"]["point_paths_m"] < 1e-12
    e = _toml(b["extension"])["site"]
    lo, hi = model.coordinates["knee_angle_r"].range
    assert list(e) == ["hamstrings_r-P2", "tibialis_r-P2"] and e["tibialis_r-P2"] == dict(active=dict(joint="ankle_angle_r", range=[-1 - 1e-5, 0.1 + 1e-5]))
    ham = e["hamstrings_r-P2"]
    assert ham["joint"] == "knee_angle_r" and [x[0] for x in ham["curve"]] == [lo, lo, -0.8, hi] and not any(map(any, ham["curve"][0][2:] + ham["curve"][-1][2:]))
    q = model.complete({c: np.zeros(4) + (c == "ankle_angle_r") * np.array([x + s for x in (-1 - 1e-5, 0.1 + 1e-5) for s in (-1e-9, 1e-9)]) for c in model.free()})
    L = paths.path(model, model.muscles["tibialis_r"], model.pose(q), q)["length"]
    jump = r["check"]["point_path_jumps_m"]
    print(osim.summary(r), "\n", jump, L)
    assert list(jump) == ["tibialis_r"] and abs(jump["tibialis_r"]["default_pose"] - max(abs(L[1] - L[0]), abs(L[3] - L[2]))) < 1e-8 and abs(L[1] - L[0]) > 1e-3
    assert "of those with conditional or moving points" in osim.summary(r)


def _points(text, muscle, **sub):
    """the leg's text with muscle's point P2 changed: {old: new} inside it"""
    a = text.index(f'name="{muscle}-P2"')
    b = text.index("PathPoint>", a)
    pt = text[a:b]
    for old, new in sub.items():
        old = old.replace("__", "/")
        assert old in pt, old
        pt = pt.replace(old, new)
    return text[:a] + pt + text[b:]


def test_points_of_a_coupled_or_locked_coordinate(tmp_path):
    """a point that follows a coordinate on a line of a free one follows the free one; on a locked one it stays, on the path or off it; one whose
    axes follow two coordinates is no curve of one, and its path is fitted"""
    text, beta, back = FILES["leg"].read_text(), "/jointset/patellofemoral_r/knee_beta_r", "/jointset/back/lumbar_extension"
    knee, ankle = "/jointset/knee_r/knee_angle_r", "/jointset/ankle_r/ankle_angle_r"
    both = _points(_points(text, "hamstrings_r", **{knee: beta}), "tibialis_r", **{ankle: beta, "<range>-1 0.1<": "<range>-0.9 -0.2<"})
    out = osim.convert(_write("coupled", both), tmp_path / "coupled", **ARGS["leg"])
    r, m = out["report"], out["model"]
    line, lo = m.source("knee_beta_r")[1], m.coordinates["knee_beta_r"].bounds[0]
    want = sorted((x - line.offset) / line.slope for x in (-0.9 - 1e-5, -0.2 + 1e-5))
    assert {"hamstrings_r", "tibialis_r"} <= set(r["paths_as_points"]) and np.allclose(r["paths_in_pieces"]["tibialis_r"]["at"]["knee_angle_r"], want, atol=1e-15)
    assert osim.check(out)["point_paths_m"] < 1e-12, lo
    for k, n in (("<range>-1 0.1<", 3), ("<range>-1 -0.2<", 2)):   # lumbar_extension is locked at -0.1
        out = osim.convert(_write("locked", _points(text, "tibialis_r", **{ankle: back, "<range>-1 0.1<": k})), tmp_path / f"locked{n}", **ARGS["leg"])
        assert len(out["sites"]["tibialis_r"]) == n and "tibialis_r" not in out["report"]["paths_in_pieces"] and osim.check(out)["point_paths_m"] < 1e-12
    m = reader.read(_write("two", _points(text, "hamstrings_r", **{f"<socket_y_coordinate>{knee}": f"<socket_y_coordinate>{ankle}"})))
    assert pieces.sites(m, m.muscles["hamstrings_r"]) is None and pieces.sites(m, m.muscles["tibialis_r"]) is not None


def test_curve_of_a_function():
    """each function the reader has as an engine curve: its values and rates, those of a line of the coordinate with either sign too"""
    q = np.linspace(-3, 3, 1201)
    s = reader.SimmSpline(np.array([-1.5, -0.7, 0.1, 0.8, 1.4]), np.array([0.1, -0.2, 0.05, 0.3, 0.2]))
    for f in (reader.Linear(0.7, -0.2), reader.Polynomial(np.array([0.1, -0.2, 0.3, 0.4, 0.5])), reader.Polynomial(np.array([2.0, 0.0, 1.0])), s,
              reader.SimmSpline(np.array([-1.0, 0.2, 1.0]), np.array([0.3, 0.0, 0.4])), reader.compose(reader.Linear(-2.0, 0.3), s),
              reader.compose(s, reader.Linear(0.8, 0.1)), reader.compose(reader.Linear(1.5, 0.1), reader.compose(s, reader.Linear(-1.3, 0.2)))):
        rows = skeleton.curve(f)
        joint_curve.check(rows, "curve")
        assert np.abs(joint_curve.value(rows, q) - f(q)).max() < 2e-14, type(f).__name__
        assert np.abs((f(q + 1e-6) - f(q - 1e-6)) / 2e-6 - joint_curve.value(rows, q, 1)).max() < 1e-5
    for f in (reader.Polynomial(np.ones(6)), reader.PiecewiseLinear(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0])), reader.compose(s, s)):
        assert skeleton.curve(f) is None


@pytest.mark.parametrize("key", ["leg", "arm", "elbow"])
def test_motion_against_opensim(built, key):
    """without muscles and contacts, the coordinates' accelerations at random poses and speeds: the engine's M^-1 (-bias), OpenSim's to its
    own round-off, moving knee and kneecap included"""
    from diffneusim.engine.soft14 import Soft14
    b, P = built[key], REF[key]["passive"]
    law = Soft14(b["law"])
    order = [REF[key]["coordinates"].index(x["joint_name"]) for x in sorted((x for x in b["law_dict"]["bodies"][1:] if x["qadr"] >= 0), key=lambda x: x["dadr"])]
    Q, V, A = (np.array(P[k])[:, order] for k in ("q", "u", "udot"))
    got = np.stack([-np.linalg.solve(o["M"], o["bias"]) for o in (law.smooth(q, v) for q, v in zip(Q, V))])
    e = np.abs(got - A).max() / np.abs(A).max()
    print(f"{key}: accelerations without muscles off by {e:.1e} of the greatest")
    assert e < 1e-9


def test_hinge_report(built):
    r = built["hinge"]["report"]
    J = {a["joint"]: a for a in r["approximated_joints"]}
    print(osim.summary(r))
    assert set(J) == {"knee_r", "patellofemoral_r"} and J["knee_r"]["rate"] == 1 and J["knee_r"]["range"] == [-1.2, 0.0]
    assert 0.85 < J["patellofemoral_r"]["rate"] < 0.95 * 1.02   # its turn's rate is the coupler's slope times the joint's; its centre's path wants less
    assert 0.5 < J["knee_r"]["error_mm"] < 1.5 and J["knee_r"]["error_deg"] < 1
    assert r["locked"] == {"lumbar_extension": -0.1} and r["inertia_in_parent"] == {"toes_r": "foot_r"} and r["left_out"] == {"markers": 1}
    assert r["paths_as_points"] == ["gluteus_r", "soleus_r", "tibialis_r"]
    assert any("lumbar_motor" in x for x in r["not_carried"])
    assert abs(r["mass"] - 56.0) < 1e-12
    m = mujoco.MjModel.from_xml_path(str(built["hinge"]["mjcf"]))
    assert abs(m.body_mass.sum() - 56.0) < 1e-12 and m.npair == 2


def test_fixed_hinge_error_is_what_it_reports(built):
    """the hinge's body against the exact joint over the range: the greatest error is the report's, at the points it was fitted in"""
    model = reader.read(FILES["leg"])
    j = next(j for j in model.joints if j.name == "knee_r")
    a = skeleton.fixed_hinge(model, j, "knee_angle_r", -1.2, 0.0)
    q = np.linspace(-1.2, 0.0, 121)
    R, p = skeleton.motion(model, j, "knee_angle_r", q)
    H = a["R0"] @ reader.rot(a["axis"], q)
    x = np.stack([j.child.p, model.bodies["tibia_r"]["com"], next(k.parent.p for k in model.joints if k.name == "ankle_r")])
    exact = np.einsum("nij,kj->nki", R, x) + p[:, None]
    e = np.linalg.norm(a["parent_point"] + np.einsum("nij,kj->nki", H, x - a["child_point"]) - exact, axis=2)
    turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", H, R) - 1) / 2, -1, 1)))
    assert abs(e.max() * 1e3 - a["error_mm"]) < 1e-9 and abs(turn.max() - a["error_deg"]) < 1e-6
    for k in range(3):   # no nearby hinge place does better
        d = np.eye(3)[k] * 1e-4
        for s in (d, -d):
            e2 = np.linalg.norm(a["parent_point"] + s + np.einsum("nij,kj->nki", H, x - a["child_point"]) - exact, axis=2)
            assert (e2**2).sum() > (e**2).sum()


def test_exact_hinge_from_a_fit():
    """a joint that is a hinge written as curves is found again exactly: a knee that turns about a point 2 cm from its centre"""
    c, s = np.linspace(-1.2, 0.0, 25), 0.02
    text = FILES["leg"].read_text()
    a, b = text.index('<TransformAxis name="rotation2"><coordinates>knee_angle_r'), text.index('</CustomJoint>', text.index('name="knee_r"'))
    num = lambda v: " ".join(repr(float(x)) for x in v)   # noqa: E731
    poly = lambda n, k, axis, y: (f'<TransformAxis name="{n}"><coordinates>{k}</coordinates><axis>{axis}</axis>' + (   # noqa: E731
        f"<PiecewiseLinearFunction><x>{num(c)}</x><y>{num(y)}</y></PiecewiseLinearFunction>" if k else "<Constant><value>0</value></Constant>") + "</TransformAxis>")
    new = "".join([poly("rotation2", "", "1 0 0", None), poly("rotation3", "", "0 1 0", None), poly("translation1", "knee_angle_r", "1 0 0", s * (1 - np.cos(c))),
                   poly("translation2", "knee_angle_r", "0 1 0", -s * np.sin(c)), poly("translation3", "", "0 0 1", None)])
    model = reader.read(_write("hinge", text[:a] + new + "</SpatialTransform>" + text[b:]))
    j = next(j for j in model.joints if j.name == "knee_r")
    f = skeleton.fixed_hinge(model, j, "knee_angle_r", -1.2, 0.0, n=25)   # (the table's own points: exact there)
    print(f["error_mm"], f["error_deg"], f["parent_point"])
    assert f["error_mm"] < 1e-6 and f["error_deg"] < 1e-6
    assert np.allclose(f["child_point"][:2] - j.child.p[:2], [s, 0] if f["child_point"][0] > 0 else [-s, 0], atol=1e-6)


def test_joint_with_a_slower_first_axis(tmp_path):
    """a coordinate whose first axis turns at half its rate and whose second turns with it: the second is its hinge, the first follows"""
    text = FILES["arm"].read_text()
    a, b = text.index("<UniversalJoint name=\"shoulder\">"), text.index("</UniversalJoint>")
    axis = lambda n, c, v, k: (f'<TransformAxis name="{n}"><coordinates>{c}</coordinates><axis>{v}</axis>' +   # noqa: E731
                               (f"<LinearFunction><coefficients>{k} 0</coefficients></LinearFunction>" if c else "<Constant><value>0</value></Constant>") + "</TransformAxis>")
    j = text[a:b].replace("UniversalJoint", "CustomJoint") + "<SpatialTransform>" + "".join(
        [axis("rotation1", "shoulder_abduction", "1 0 0", 0.5), axis("rotation2", "shoulder_abduction", "0 1 0", 1), axis("rotation3", "shoulder_rotation", "0 0 1", -1)] +
        [axis(f"translation{i}", "", "1 0 0", 0) for i in (1, 2, 3)]) + "</SpatialTransform></CustomJoint>"
    out = osim.convert(_write("slow", text[:a] + j + text[b + len("</UniversalJoint>"):]), tmp_path)
    m = mujoco.MjModel.from_xml_path(str(out["mjcf"]))
    assert m.neq == 1 and m.joint(m.eq_obj2id[0]).name == "shoulder_abduction" and m.eq_data[0][:5].tolist() == [0, 0.5, 0, 0, 0]
    assert osim.check(out)["exact_bodies_m"] < 1e-12


def test_what_the_report_says_is_not_carried(tmp_path):
    """a fitted path past its range, which stops at the file's range prevent; a tendon the engine runs as rigid"""
    r = lambda k, **a: osim.convert(FILES["arm"], tmp_path / k, **a)["report"]["not_carried"]   # noqa: E731
    past = "no stop keeps the body inside for elbow_flexion"
    assert any(past in x for x in r("free")) and not any(past in x for x in r("stops", limits=SOFT))
    assert any(past in x for x in r("narrow", limits=SOFT, ranges=dict(elbow_flexion=(0.1, 1.5))))
    f = _write("short", FILES["arm"].read_text().replace("<tendon_slack_length>0.063<", "<tendon_slack_length>0.002<"))
    assert any("the elastic tendon of brachialis: " in x and "is rigid here" in x for x in osim.convert(f, tmp_path / "short")["report"]["not_carried"])


def test_polynomials_on_new_poses(built):
    """the written polynomials against the path rule: length and moment arm on poses the fit has not seen, inside the box and on its faces
    and corners, within the tolerance they were accepted at"""
    for key, n in (("leg", 2), ("hinge", 4), ("arm", 1), ("elbow", 4)):
        model = reader.read(FILES[key])
        ext = _toml(built[key]["extension"])["path_poly"]
        assert len(ext) == n
        for mus, p in ext.items():
            V = [v["joint"] for v in p["variables"]]
            lo, hi = np.array(p["lo"]), np.array(p["hi"])
            U = fit.cube(np.random.default_rng(99), 4000, len(V)) * (1 - 4 * fit.STEP / (hi - lo))
            Q = (lo + hi) / 2 + U * (hi - lo) / 2
            L, arm, ok = fit.sample(model, model.muscles[mus], V, Q)
            B, dB = fit.basis((2 * Q - lo - hi) / (hi - lo), np.array(p["exponents"]), (hi - lo) / 2)
            c = np.array(p["coef"])
            eL, eA = np.abs(B @ c - L).max(), np.where(ok, np.abs(np.einsum("ant,t->na", dB, c) - arm), 0).max()
            print(f"{key} {mus}: length {eL * 1e3:.3f} mm, arm {eA * 1e3:.3f} mm over {V}")
            assert eL < fit.TOLERANCE["length_max"] and eA < fit.TOLERANCE["arm_max"], mus


def _toml(path):
    from diffneusim.model import _toml_loads
    return _toml_loads(pathlib.Path(path).read_text())


def test_limits_become_stops(tmp_path):
    out = osim.convert(FILES["arm"], tmp_path, limits=SOFT)
    m = mujoco.MjModel.from_xml_path(str(out["mjcf"]))
    j = m.joint("elbow_flexion")
    assert out["report"]["stops"] and m.jnt_limited.sum() == 4 and j.range.tolist() == [0.0, 1.8]
    assert m.jnt_solref[j.id].tolist() == list(SOFT["solref"]) and m.jnt_solimp[j.id].tolist() == list(SOFT["solimp"])


def test_unlock_and_leave_out(tmp_path):
    """the back freed: one more coordinate and its motor; without the contacts and a muscle"""
    out = osim.convert(FILES["leg"], tmp_path, unlock=["lumbar_extension"], leave_out=["SmoothSphereHalfSpaceForce", "tibialis_r"],
                       **{k: v for k, v in ARGS["leg"].items() if k != "contact"})
    r = out["report"]
    assert "lumbar_extension" in r["coordinates"] and [m["name"] for m in r["motors"]] == ["lumbar_motor"] and r["muscles"] == 6
    assert r["left_out"] == {"markers": 1, "SmoothSphereHalfSpaceForce": 2, "Millard2012EquilibriumMuscle": 1}
    assert osim.check(out)["exact_bodies_m"] < 1e-12


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. the compiled bodies

PHYSICS = """
import json
import numpy as np
from diffneusim import options
from diffneusim.engine import cpu_lib, gen_body, x14cpu
from diffneusim.model import find_body_spec, model_option, read_case, read_model
H = 1e-7
R, up = json.loads(open(REF_).read())[KEY_]["states"], UP_
C = json.loads(open(REF_).read())[KEY_]
spec, mf = find_body_spec(BDIR_)
tag, opt = spec["tag"], model_option(mf)
if "activation_smoothing" in opt:
    options.set(X14_ACT_SMOOTHING=str(opt["activation_smoothing"]))
h = gen_body.ensure_headers(spec["laws"][tag], spec["case"], spec["model"], build=spec["build"])
lib = cpu_lib.build(tag, ["-DD16_X14_MILLARD", "-DD16_X14_MUSCLE_READ"] + options.substep_flags((H, 1)), no_varinit=True,
                    header_root=h["header_root"], headers=h["headers"])
E = x14cpu.X14Cpu(lib, spec["case"], 1)
L = json.loads(open(spec["laws"][tag]).read())
order = [C["coordinates"].index(NAMES_[i]) for i in range(E.nq)]
Q, V, A = (np.array(R[k])[:, order] for k in ("q", "u", "udot"))
if up:
    Q[:, NAMES_.index("pelvis_ty")] += up                       # clear of the floor (the reference has its contacts off)
P = [C["muscles"].index(m["name"]) for m in read_model(mf)["muscles"]]
a, lce, vce, ft = (np.array(R[k])[:, P] for k in ("activation", "fiber_length", "fiber_velocity", "tendon_force"))
case = read_case(spec["case"])
fmax, lopt = np.array(case["fmax"]), np.array(case["lopt"])
W = np.zeros_like(V)
def run(q, v, l):
    if E.qfrc_build:
        E.set_qfrc(np.zeros((1, 1, len(q), E.nv)), nsub=1)
    return E.run_read(q, v, W, l, a, a, nsub=1)
rigid = np.array(RIGID_)[P]
if rigid.any():   # a rigid tendon's fibre velocity is (its length now - the last substep's) / H: the last substep's pose is q - H u
    lce = np.where(rigid, run(Q - H * V, 0 * V, lce)[1][..., 2], lce)
(q1, v1, _, l1, a1), rd, st, _ = run(Q, V, lce)
acc = (v1 - V) / H
print("RESULT " + json.dumps(dict(
    muscles=[C["muscles"][i] for i in P], contacts=int(st[..., 0].max()), force=(np.abs(rd[..., 0] - ft) / fmax).max(0).tolist(), force_off=((rd[..., 0] - ft) / fmax).reshape(-1, len(P)).tolist(), velocity=(np.abs(rd[..., 3] - vce) / lopt).max(0).tolist(),
    acc=float(np.sqrt(((acc - A) ** 2).mean() / (A ** 2).mean())), per=(np.abs(acc - A).max(0) / np.sqrt((A ** 2).mean(0))).tolist(),
    q=Q.tolist(), off=(acc - A).tolist(), acc_opensim=A.tolist(), tendon=ft.tolist())))
"""
# the greatest error of a tendon force over the maximum isometric force (an elastic tendon's follows its fitted path's length), and the
# accelerations' rms error over their rms
TOL_PHYSICS = dict(arm=(2e-3, 3e-2), leg=(2e-2, 3e-2), hinge=(2e-2, 3e-2), elbow=(2e-1, 5e-2))
TOL_POINTS = 2e-4   # the tendon force's where the path is carried as its points: the curves' tables and the substep


@pytest.mark.parametrize("key", ["arm", "leg", "hinge", "elbow"])
def test_physics_against_opensim(built, tmp_path, key):
    """one substep of 1e-7 s of the CPU engine (float64) from OpenSim's states: the arm and the leg, whose joints are exact, and the leg
    with fixed hinges in place of the knee's moving ones (its error is that approximation's too)"""
    import test_external_body as T
    b = built[key]
    m = mujoco.MjModel.from_xml_path(str(b["mjcf"]))
    follow = {m.joint(m.eq_obj1id[i]).name for i in range(m.neq)}
    names = [m.joint(i).name for i in range(m.njnt) if m.joint(i).name not in follow]
    model = reader.read(FILES[key])
    rigid = [model.muscles[n].p.flag("ignore_tendon_compliance", False) for n in REF[key]["muscles"]]
    code = PHYSICS
    for k, v in dict(REF_=str(DATA / "osim_reference.json"), KEY_="leg" if key == "hinge" else key, BDIR_=str(b["body_dir"]), NAMES_=names, RIGID_=rigid, UP_=0.0 if key in ("arm", "elbow") else 1.0).items():
        code = code.replace(k, repr(v))
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(f"{key}: tendon forces {max(r['force']):.1e} of the maximum, fibre velocities {max(r['velocity']):.1e} lopt/s, accelerations {r['acc']:.1e}\n"
          "  worst by coordinate: " + ", ".join(f"{n} {x:.1e}" for n, x in zip(names, r["per"])) +
          "\n  tendon force by muscle: " + ", ".join(f"{n} {x:.1e}" for n, x in zip(r["muscles"], r["force"])))
    assert r["contacts"] == 0 and max(r["force"]) < TOL_PHYSICS[key][0] and r["acc"] < TOL_PHYSICS[key][1], r["acc"]
    exact = b["report"]["paths_as_points"]
    assert exact and max(x for n, x in zip(r["muscles"], r["force"]) if n in exact) < TOL_POINTS
    if key == "elbow":   # short, stiff tendons: each force's error is its fitted length's times the tendon curve's slope, at most Thelen's 1.712 / FmaxTendonStrain
        for n, p in _toml(b["extension"])["path_poly"].items():
            at = [names.index(v["joint"]) for v in p["variables"]]
            lo, hi, q = np.array(p["lo"]), np.array(p["hi"]), np.array(r["q"])[:, at]
            L = fit.basis((2 * q - lo - hi) / (hi - lo), np.array(p["exponents"]), (hi - lo) / 2)[0] @ np.array(p["coef"])
            dL = L - np.array(REF[key]["states"]["length"])[:, REF[key]["muscles"].index(n)]
            slope = 1.712 / model.muscles[n].p.number("FmaxTendonStrain", 0.04) / laws.law(model.muscles[n])["actuator"]["tendon_slack_length"]
            dF = np.array(r["force_off"])[:, r["muscles"].index(n)]
            print(f"  {n}: length off by {np.abs(dL).max() * 1e3:.3f} mm, force over slope x length error", np.array2string(dF / (slope * dL), precision=3))
            assert (dF * dL >= -1e-9).all() and (np.abs(dF) <= 1.001 * slope * np.abs(dL) + TOL_POINTS).all(), n
    if key == "arm":   # the forces behind the error: at the elbow no more than the fitted path's moment arm error explains, elsewhere next to none
        d, M = mujoco.MjData(m), np.zeros((m.nv, m.nv))
        bound = b["report"]["fitted_paths"]["triceps"]["arm_max"] * np.array(r["tendon"])[:, REF[key]["muscles"].index("triceps")]
        for q, off, A, most in zip(r["q"], r["off"], r["acc_opensim"], bound):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            mujoco.mj_fullM(m, d, M)
            tau = np.abs(M @ off)
            print("  joint forces off by", np.array2string(tau, precision=1), f"(the triceps' path explains {most:.1e} N m at the elbow) of", np.array2string(np.abs(M @ A), precision=1))
            assert tau[names.index("elbow_flexion")] < 1.05 * most + 0.05 and np.delete(tau, names.index("elbow_flexion")).max() < 1e-4


def test_leg_steps_onto_the_floor(built, tmp_path):
    """the leg from its default pose, feet at the floor, 100 substeps of 2 ms on the CPU engine: finite, and held up by its contacts"""
    import test_external_body as T
    m = mujoco.MjModel.from_xml_path(str(built["leg"]["mjcf"]))
    follow = {m.joint(m.eq_obj1id[i]).name for i in range(m.neq)}
    names = [m.joint(i).name for i in range(m.njnt)]
    q0 = [float(m.key_qpos[0][i]) for i, n in enumerate(names) if n not in follow]
    z = [n for n in names if n not in follow].index("pelvis_ty")
    code = f"""
import json
import numpy as np
import diffneusim.options as dno
dno.set(DN_CPU_NO_VARINIT="1")
from diffneusim.engine.live14 import LiveSim14
from diffneusim.model import read_body_dir, read_model
spec = read_body_dir({str(built['leg']['body_dir'])!r})
out = []
for up in (0.0, 1.0):
    q0 = np.array({q0!r}); q0[{z}] += up
    sim = LiveSim14(spec["model"], read_model(spec["model"]), q0)
    sim.excitation = 0.3
    for _ in range(100):
        sim.step(0.002)
        assert sim.finite()
    out.append(float(sim.q_np()[{z}] - q0[{z}]))
print("RESULT " + json.dumps(dict(drop=out, a=[float(sim.act_np().min()), float(sim.act_np().max())])))
"""
    r = json.loads(T._run_py(code, cache_dir=tmp_path / "cache").split("RESULT ", 1)[1])
    print(r)
    assert abs(r["drop"][1] + 0.5 * 9.80665 * 0.2**2) < 0.05 and r["drop"][0] > 0.5 * r["drop"][1], r   # (the leg moves in the air: about free fall)
    assert abs(r["a"][0] - 0.3) < 5e-3 and abs(r["a"][1] - 0.3) < 5e-3, r


@pytest.mark.parametrize("key", ["leg", "elbow"])
def test_muscle_adjoint(built, tmp_path, key):
    """the muscles' reverse pass on the leg (fitted and point paths, elastic and rigid tendons) and the elbow (a contraction speed that goes
    with the activation, paths from the ground) against central differences, some activations and excitations below the muscle's smallest:
    held there, with no derivative"""
    import test_msite_range as TR
    b = built[key]
    model = reader.read(FILES[key])
    m = mujoco.MjModel.from_xml_path(str(b["mjcf"]))
    follow = {m.joint(m.eq_obj1id[i]).name for i in range(m.neq)}
    names = [m.joint(i).name for i in range(m.njnt) if m.joint(i).name not in follow]
    rng = np.random.default_rng(3)
    box = [model.coordinates[c].range or (-0.3, 0.3) for c in names]
    qs = np.array([[rng.uniform(lo + 0.02, hi - 0.02) for lo, hi in box] for _ in range(6)])
    code = ("from types import SimpleNamespace\ndef _move(q, law, d, h):\n    q = q.copy(); q[d] += h\n    return q\n"
            "TM = SimpleNamespace(_perturb=_move)   # every coordinate is a hinge's or a slide's\n" +
            TR.ADJOINT.replace("QS_", json.dumps(qs.tolist())).replace("EPS_", repr(TR.FD_EPS)).replace("NITER_", str(TR.NITER)).replace("ROWCF_", "0"))
    for old, new in (("u = rng.uniform(0.05, 0.9, (n, nm))\n", "a[::3] = np.minimum(a[::3], C['act_min'] / 2)\nu[::2] = np.minimum(u[::2], C['act_min'] / 2)\n"),
                     ("qb, lpb, apb, ub = adj(QS, lce, a, u, lnew, tb, lb, ab)\n",
                      "low, off = C['act_min'][None], (a < C['act_min'], u < C['act_min'])\n"
                      "assert (low > 0).any() and (anew >= low).all() and off[0].any() and off[1].any()\n"
                      "assert not apb[off[0]].any() and not ub[off[1]].any() and apb[~off[0]].all() and ub[~off[1]].any()\n")):
        assert code.count(old) == 1
        code = code.replace(old, old + new)
    r = TR._run(dict(out=b), code, tmp_path)
    print({k: r[k] for k in ("fd_q", "fd_x", "dot", "tau_max")})
    assert r["fd_q"] < TR.TOL_ADJ_FD and r["fd_x"] < TR.TOL_ADJ_FD and r["dot"] < TR.TOL_ADJ_FD, r


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. refusals, the command line, the meshes

def _sub(a, b, n=1):
    def go(text):
        assert text.count(a) >= 1, a
        return text.replace(a, b, n)
    return go


_LEG = dict(ARGS["leg"])
REFUSALS = {   # {name: (model, edit of its text, arguments, message)}
    "version": ("arm", _sub('Version="40600"', 'Version="30000"'), {}, "document version 30000: the importer reads OpenSim 4.x files"),
    "joint_class": ("arm", _sub("SliderJoint", "EllipsoidJoint", 2), {}, r"joint class EllipsoidJoint \(\['wrist'\]\)"),
    "function_class": ("leg", _sub("<LinearFunction><coefficients>0.95 0.02</coefficients></LinearFunction>", "<Sine/>"), _LEG, "function Sine"),
    "muscle_class": ("arm", _sub("DeGrooteFregly2016Muscle", "RigidTendonMuscle", 2), {}, r"RigidTendonMuscle 'deltoid': not in the engine or not read yet \(leave_out="),
    "loop": ("arm", _sub("<socket_parent>/bodyset/tool</socket_parent>", "<socket_parent>/bodyset/forearm</socket_parent>"), {}, "a closed loop is not in the engine"),
    "prescribed": ("arm", _sub('<Coordinate name="reach">', '<Coordinate name="reach"><prescribed>true</prescribed>'), {}, "coordinate 'reach' is prescribed"),
    "nested": ("leg", _sub("</Body>", "<components><ContactSphere name=\"heel\"/></components></Body>"), _LEG, r"ContactSphere 'heel' inside /bodyset/\w+: not read there"),
    "joint_frame_class": ("arm", _sub("PhysicalOffsetFrame", "StationDefinedFrame", 2), {}, r"StationDefinedFrame '\w+' inside /jointset/ground_trunk: not read there"),
    "unnamed": ("arm", _sub('<PinJoint name="elbow">', "<PinJoint>"), {}, "a PinJoint without a name"),
    "locked_and_coupled": ("leg", None, dict(_LEG, lock=["knee_beta_r"]), r"coordinates \['knee_beta_r'\] are locked and coupled to \['knee_angle_r'\]"),
    "contact_off": ("leg", _sub("<SmoothSphereHalfSpaceForce name=\"heel_contact\">", "<SmoothSphereHalfSpaceForce name=\"heel_contact\"><appliesForce>false</appliesForce>"), _LEG,
                    "contact 'heel_contact' is switched off"),
    "no_radius": ("leg", _sub("<radius>0.03</radius>", ""), _LEG, "the sphere 'heel' has no radius"),
    "gravity": ("arm", _sub("<gravity>0 -9.80665 0", "<gravity>0 0 -9.80665"), {}, "it points down OpenSim's y axis"),
    "wrap_class": ("leg", _sub("WrapSphere", "WrapTorus", 2), _LEG, "a WrapTorus: the importer wraps over cylinders, spheres and ellipsoids"),
    "muscle_on_ground": ("leg", _sub('<PathPoint name="gluteus_r-P1"><socket_parent_frame>/bodyset/pelvis', '<PathPoint name="gluteus_r-P1"><socket_parent_frame>/ground'), _LEG,
                         r"muscle 'gluteus_r': a point of it stays with the ground, .* polynomial: .* not in \['pelvis_tx'"),
    "moving_joint": ("leg", None, dict(contact=SOFT, approx_joints="refuse"), r"knee_r: its turn follows a curve of 'knee_angle_r'; a fixed hinge would be off by up to 1.\d+ mm"),
    "joint_on_a_broken_line": ("leg", lambda t: t.replace("SimmSpline", "PiecewiseLinearFunction"), _LEG,
                               r"no exact joint for:\n  knee_r: its centre follows a PiecewiseLinearFunction, whose rate jumps, of a line of 'knee_angle_r'"),
    "approx_joints": ("arm", None, dict(approx_joints="hinge"), "approx_joints is one of"),
    "path_gate": ("leg", None, dict(_LEG, ranges=dict(hip_flexion_r=(-0.4, 1.0), hip_adduction_r=(-0.3, 0.3), hip_rotation_r=(-0.3, 0.3))), r"iliopsoas_r: .*arm_max \d.\d+ mm \(at most 3\); worst at"),
    "path_tolerance_name": ("leg", None, dict(_LEG, path_tolerance=dict(hamstring=dict(length_max=1e-4))), "neither a muscle nor one of"),
    "no_range": ("leg", _sub("<range>-0.6 0.5</range>", ""), _LEG, "is approximated over the range of 'ankle_angle_r', and the file gives none"),
    "idle_range": ("arm", None, dict(ranges={"reach": (0, 0.05)}), r"\['reach'\]: no joint or path is approximated over them"),
    "range_of_a_locked_coordinate": ("leg", None, dict(_LEG, ranges=dict(lumbar_extension=(-1, 1))), "'lumbar_extension' is locked: not a free coordinate"),
    "inertia": ("leg", _sub("<inertia>0.05 0.005 0.05 0 0 0</inertia>", "<inertia>0.05 0.005 0.5 0 0 0</inertia>"), _LEG, "body 'tibia_r': no mass has the inertia"),
    "massless": ("arm", _sub("<mass>0.6</mass>", "<mass>0</mass>"), {}, "body 'tool' moves and has no mass"),
    "contact_settings": ("leg", None, {k: v for k, v in _LEG.items() if k != "contact"}, "whose softness is not OpenSim's stiffness: give it, contact=dict"),
    "contact_keys": ("leg", None, dict(_LEG, contact=dict(solref=(0.02, 1))), r"contact: dict\(solref=2 numbers, solimp=5 numbers\)"),
    "contact_without_contacts": ("arm", None, dict(contact=SOFT), "contact settings, and the model has no contacts"),
    "tilted_floor": ("leg", _sub("<orientation>0 0 -1.5707963267948966</orientation>", "<orientation>0 0 -1.5</orientation>"), _LEG, "not a level floor on the ground"),
    "motor_one_way": ("arm", _sub("<min_control>-1</min_control>", "<min_control>0</min_control>"), {}, "the engine's motors push both ways alike"),
    "rigid_thelen": ("elbow", _sub("<Thelen2003Muscle name=\"brachialis\">", "<Thelen2003Muscle name=\"brachialis\"><ignore_tendon_compliance>true</ignore_tendon_compliance>"), {},
                     "muscle 'brachialis': ignore_tendon_compliance: OpenSim's Thelen2003Muscle has no rigid tendon"),
    "undamped": ("leg", _sub("<fiber_damping>0.05</fiber_damping>", "<fiber_damping>0</fiber_damping>"), _LEG, "OpenSim's undamped muscle"),
    "no_activation": ("arm", _sub("<fiber_damping>0.01</fiber_damping>", "<ignore_activation_dynamics>true</ignore_activation_dynamics>"), {}, "ignore_activation_dynamics"),
    "mixed_activation": ("arm", _sub("<fiber_damping>0.01</fiber_damping>", "<activation_dynamics_smoothing>10</activation_dynamics_smoothing>"), {}, "muscles with different activation laws"),
    "leave_out_name": ("arm", None, dict(leave_out=["biceps"]), r"nothing in the model is named \['biceps'\]"),
    "unlock_free": ("arm", None, dict(unlock=["reach"]), "coordinate 'reach' is already free"),
    "mesh": ("arm", _sub("</mass_center>", "</mass_center><attached_geometry><Mesh name=\"m\"><mesh_file>bone.vtp</mesh_file></Mesh></attached_geometry>"),
             dict(geometry=["elsewhere"]), r"1 mesh files not found: bone.vtp \(looked in .*elsewhere\): name their folder too"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_refusals(case, tmp_path):
    key, edit, args, message = REFUSALS[case]
    f = FILES[key] if edit is None else _write(case, edit(FILES[key].read_text()))
    with pytest.raises(AssertionError, match=message):
        osim.convert(f, tmp_path / "out", **args)


def test_path_tolerance_by_muscle(tmp_path):
    """the path the gate refuses above, accepted by name: its error and the tolerance it was accepted at are in the report"""
    r = osim.convert(FILES["leg"], tmp_path, path_tolerance=dict(iliopsoas_r=dict(arm_rms=0.002, arm_max=0.02)),
                     **dict(_LEG, ranges=dict(hip_flexion_r=(-0.4, 1.0))))["report"]["fitted_paths"]
    p = r["iliopsoas_r"]
    assert 0.003 < p["arm_max"] < 0.02 and p["tolerance"] == dict(length_max=0.0005, arm_rms=0.002, arm_max=0.02)
    assert r["gastrocnemius_r"]["tolerance"] == fit.TOLERANCE


def test_paths_over_part_of_the_range(tmp_path, monkeypatch):
    """the same range as the file's own: the box is narrowed to where the path can be followed, and the import says so; with no other
    argument the files go into a folder of the model's name"""
    text = FILES["leg"].read_text()
    assert text.count("<range>-0.3 0.8</range>") == 1
    f = _write("wide", text.replace("<range>-0.3 0.8</range>", "<range>-0.4 1</range>"))
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match=r"1 muscle paths \(iliopsoas_r\) follow OpenSim's over part .* within .*hip_flexion_r -?\d+ to \d+") as w:
        out = osim.convert(f, contact=SOFT)
    assert len(w) == 1 and out["mjcf"] == pathlib.Path("wide/wide.xml") and out["mjcf"].is_file()
    r = out["report"]
    cut, p = r["narrowed_paths"], r["fitted_paths"]["iliopsoas_r"]
    print(cut, {k: p[k] for k in fit.TOLERANCE})
    assert list(cut) == ["iliopsoas_r"] and all(p[k] <= t for k, t in fit.TOLERANCE.items())
    for c, x in cut["iliopsoas_r"].items():
        (a, b), (lo, hi) = x["fitted"], x["file"]
        assert lo <= a <= fit.KEPT * lo and fit.KEPT * hi <= b <= hi and b - a < hi - lo and p["range"][p["variables"].index(c)] == [a, b]
        assert any(f"{c} ({math.degrees(a):.0f} to {math.degrees(b):.0f} degrees)" in x for x in r["not_carried"])   # (no stop keeps the hip inside)
    r["check"] = osim.check(out)
    assert "over part of the file's ranges only" in osim.summary(r)


def test_fits_have_room_on_their_stack(tmp_path):
    """the fits' threads get a stack of their own size, whatever the process's: with 256 kB for a new thread, less than one level of OpenBLAS's
    threaded LU, the import still ends, and leaves that setting as it was"""
    code = f"""
import sys, threading
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / "tests")!r}]
import test_osim as T
from diffneusim.model import osim
threading.stack_size(256 << 10)
real, seen = osim._fit.narrowed, set()
def narrowed(*a):
    seen.add(threading.stack_size(osim.STACK))   # (it answers with the value before; without a value it would set 0)
    return real(*a)
osim._fit.narrowed = narrowed
osim.compile(T.FILES["leg"], {str(tmp_path / "leg")!r}, **T.ARGS["leg"])
left = threading.stack_size(0)
assert seen == {{osim.STACK}} and left == 256 << 10, (seen, left)
print("STACK_OK")
"""
    p = subprocess.run([sys.executable, "-c", code], env={**os.environ, "OPENBLAS_NUM_THREADS": "2"}, capture_output=True, text=True)
    assert p.returncode == 0 and "STACK_OK" in p.stdout, (p.returncode, p.stderr[-2000:])


def test_largest_box_without_a_jump():
    """the box around the pose that a polynomial's range is cut to, against every box whose faces stop before a jump (the largest of them is one),
    with the pose inside its ranges and at the end of one; and a slanting line of jumps, which two faces leave out at less cost than one"""
    rng = np.random.default_rng(5)
    for v, m, ends in ((1, 6, 0), (2, 7, 0), (2, 9, 1), (3, 5, 0), (3, 6, 1)) * 4:
        way = np.array([-rng.uniform(0.5, 2, v), rng.uniform(0.5, 2, v)])
        way[0, :ends] = 0.0                                                # the pose at the low end of the first coordinates
        j = rng.uniform(way[0], way[1], (m, v))
        t = np.where(way != 0, j[:, None] / np.where(way != 0, way, 1.0), 0.0)
        kept = fit._clear_box(t)
        able = t[(t - fit.CLEAR >= fit.KEPT_JUMP).any((1, 2))]            # past the ones too near for any face
        faces = [[1.0, *(x - fit.CLEAR for x in able[:, s, a] if x - fit.CLEAR >= fit.KEPT_JUMP)] for s in range(2) for a in range(v)]
        boxes = np.array(list(itertools.product(*faces))).reshape(-1, 2, v)
        clear = ~(able[None] < boxes[:, None]).all((2, 3)).any(1)
        assert not (able < kept).all((1, 2)).any() and abs(boxes[clear].prod((1, 2)).max() - kept.prod()) < 1e-12, (v, m, kept)
    x = np.linspace(0.2, 1, 81)
    j = np.stack([x, 1.2 - x], 1)
    kept = fit._clear_box(np.stack([0 * j, j], 1))
    assert (kept[0] == 1).all() and 0.58 < kept[1].min() <= kept[1].max() < 0.62, kept


def test_path_that_jumps(tmp_path):
    """the elbow with its shoulder extended, where the long biceps passes behind the humeral head: further up it comes round to the front, which
    lengthens OpenSim's path by 3 cm at once. Its polynomial's range ends just before that and no other path's is cut, and the import says why. A
    range the caller gives is refused, not narrowed"""
    text, a = FILES["elbow"].read_text(), "<default_value>0.3</default_value><range>-0.2 1.6</range>"
    assert text.count(a) == 1
    f = _write("behind", text.replace(a, "<default_value>-1.5</default_value><range>-1.8 0</range>"))
    with pytest.warns(UserWarning, match=r"1 muscle paths \(biceps_long\) .* \(OpenSim's own path of biceps_long jumps there\)"):
        r = osim.convert(f, tmp_path / "out")["report"]
    cut = r["narrowed_paths"]["biceps_long"]
    (lo, hi), file = cut["shoulder_elevation"]["fitted"], cut["shoulder_elevation"]["file"]
    m = reader.read(f)
    q = m.complete(dict(shoulder_elevation=np.array([hi - 0.01, hi, hi + 0.01]), elbow_flexion=np.full(3, 1.0)))
    L = paths.path(m, m.muscles["biceps_long"], m.pose(q), q)["length"]
    print(f"fitted over {lo:.4f} to {hi:.4f} of {file}, lengths {L} 0.01 rad before its end, there and 0.01 rad past it")
    assert list(cut) == ["shoulder_elevation"] and cut["shoulder_elevation"]["before_jump"] and lo == file[0] == -1.8
    assert L[2] - L[1] > 0.03 > 50 * abs(L[1] - L[0])
    with pytest.raises(AssertionError, match="biceps_long: length_max .* within shoulder_elevation -103 to 0"):
        osim.convert(f, tmp_path / "given", ranges=dict(shoulder_elevation=(-1.8, 0.0)))


def test_command_line(tmp_path, capsys):
    a = parser().parse_args(["m.osim", "out", "--approx-joints", "fixed_hinge", "--range", "knee_angle_r=-70:0", "--path-tolerance", "arm_max=4",
                             "--path-tolerance", "vasti_r:length_max=1,arm_rms=2"])
    assert a.range == [("knee_angle_r", (math.radians(-70), 0.0))] and a.path_tolerance == [("", dict(arm_max=0.004)), ("vasti_r", dict(length_max=0.001, arm_rms=0.002))]
    assert parser().parse_args(["m.osim"]).out_dir is None
    for bad in (["--range", "knee=-70"], ["--path-tolerance", "vasti_r:length=1"], ["--approx-joints", "knee"]):
        with pytest.raises(SystemExit):
            parser().parse_args(["m.osim", "out", *bad])
    capsys.readouterr()
    main([str(FILES["arm"]), str(tmp_path / "arm"), "--name", "arm_cli", "--range", "elbow_flexion=5:95", "--path-tolerance", "arm_max=4",
          "--path-tolerance", "triceps:length_max=1", "--path-tolerance", "triceps:arm_rms=2"])
    out = capsys.readouterr().out
    assert "4 bodies, 23.90 kg, 7 coordinates, 4 muscles, 2 motors" in out and (tmp_path / "arm" / "body.toml").is_file()
    p = json.loads((tmp_path / "arm" / "arm_cli_import.json").read_text())["fitted_paths"]["triceps"]
    assert p["range"] == [[math.radians(5), math.radians(95)]] and p["tolerance"] == dict(length_max=0.001, arm_rms=0.002, arm_max=0.004)   # (merged)


def test_meshes(tmp_path):
    """a .vtp tetrahedron and a square become STL triangles, drawn where OpenSim draws them"""
    vtp = """<?xml version="1.0"?><VTKFile type="PolyData" version="0.1"><PolyData><Piece NumberOfPoints="5" NumberOfPolys="5"><Points>
      <DataArray type="Float32" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 1 1 0 0 1 0 0.5 0.5 1</DataArray></Points><Polys>
      <DataArray Name="connectivity" format="ascii">0 3 2 1 0 1 4 1 2 4 2 3 4 3 0 4</DataArray><DataArray Name="offsets" format="ascii">4 7 10 13 16</DataArray>
      </Polys></Piece></PolyData></VTKFile>"""
    (tmp_path / "Geometry").mkdir()
    (tmp_path / "Geometry" / "bone.vtp").write_text(vtp)
    x, t = meshes.read_vtp(tmp_path / "Geometry" / "bone.vtp")
    assert x.shape == (5, 3) and len(t) == 6 and abs(np.einsum("ij,ij->i", x[t[:, 0]], np.cross(x[t[:, 1]], x[t[:, 2]])).sum() / 6 - 1 / 3) < 1e-12
    text = FILES["arm"].read_text().replace("</mass_center>", "</mass_center><attached_geometry><Mesh name=\"m\"><mesh_file>bone.vtp</mesh_file>"
                                            "<scale_factors>0.1 0.1 0.1</scale_factors></Mesh></attached_geometry>", 2)
    f = tmp_path / "arm.osim"
    f.write_text(text)
    out = osim.convert(f, tmp_path / "out")
    m = mujoco.MjModel.from_xml_path(str(out["mjcf"]))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    model = out["model"]
    q = model.complete({c: np.zeros(1) for c in model.free()})
    X = model.pose(q)
    assert out["report"]["meshes"] == 1 and (tmp_path / "out" / "bone.stl").is_file()
    for b in ("trunk", "upper_arm"):
        g = next(i for i in range(m.ngeom) if m.geom(i).name.startswith(f"{b}-"))
        k = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        want = (0.1 * x @ X[b][0][0].T + X[b][1][0]) @ skeleton.UP.T
        assert np.abs(np.sort(V, 0) - np.sort(want, 0)).max() < 1e-6, b
    assert osim.convert(f, tmp_path / "bare", geometry=False)["report"]["meshes"] == 0
    (tmp_path / "Geometry" / "bone.vtp").rename(tmp_path / "bone_elsewhere.vtp")
    with pytest.warns(UserWarning, match=r"1 mesh files not found: bone.vtp .*drawn without them"):
        r = osim.convert(f, tmp_path / "missing")["report"]
    assert r["meshes"] == 0 and r["meshes_not_found"] == ["bone.vtp"]
