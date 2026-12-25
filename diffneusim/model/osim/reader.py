"""An OpenSim 4.x model file read with the standard library: its bodies, joints, coordinates, couplers, muscles' paths and wrap objects, and
where they are at any pose. OpenSim itself is not needed.

    model = reader.read("model.osim")
    q = model.complete({"knee_angle_r": np.array([0.0, 0.5])})     # every coordinate over the poses, the coupled ones from their couplers
    R, p = model.pose(q)["tibia_r"]                                 # the body's rotation [n, 3, 3] and origin [n, 3] in OpenSim's ground

A property the file leaves out has the value OpenSim gives it: the file's own <defaults> object of that class, then the class's default
(named at each read). What the importer does not know is refused by name; nothing is skipped in silence (Model.left_out lists what has
no effect on the dynamics and is not carried: markers, controllers, probes).

The rules follow OpenSim 4.6 (https://github.com/opensim-org/opensim-core, Apache License 2.0; no code is copied except SimmSpline's
end rule, translated from SimmSpline.cpp): a joint places its child frame M in its parent frame F by
    X_FM = [R1(axis1, f1) R2(axis2, f2) R3(axis3, f3) | f4 axis4 + f5 axis5 + f6 axis6]   (CustomJoint's SpatialTransform),
its offset frames are fixed to the bodies with body-fixed X-Y-Z angles, a coupled coordinate is a function of another, and a locked
coordinate stays at its default value."""
import copy
import math
import pathlib
import posixpath
import xml.etree.ElementTree as ET
from xml.parsers import expat

import numpy as np

EX, EY, EZ = np.eye(3)
JOINTS = ("CustomJoint", "PinJoint", "WeldJoint", "UniversalJoint", "GimbalJoint", "BallJoint", "FreeJoint", "PlanarJoint", "SliderJoint")
MUSCLES = ("Millard2012EquilibriumMuscle", "DeGrooteFregly2016Muscle", "Thelen2003Muscle")
METHODS = ("hybrid", "midpoint", "axial")   # PathWrap: how a path chooses its plane over an ellipsoid
WRAPS = ("WrapCylinder", "WrapSphere", "WrapEllipsoid", "WrapTorus")
QUADRANTS = {"all": None, "unassigned": None} | {s + a: (i, -1 if s == "-" else 1) for i, a in enumerate("xyz") for s in ("", "+", "-")}
POINTS = ("PathPoint", "ConditionalPathPoint", "MovingPathPoint")
CONDITIONAL_TOL = 1e-5   # ConditionalPathPoint.cpp isActive: the range is widened by this much at both ends
UNLIMITED = 1e4          # a coordinate's range beyond this (OpenSim writes 99999.9) is no range


# ---------------------------------------------------------------------------------------------------------------------------------
# properties

def numbers(text, what):
    try:
        return np.array([float(x) for x in text.split()])
    except ValueError as e:
        raise AssertionError(f"{what}: numbers expected, got {text!r}") from e


class Properties:
    """an XML object's properties, OpenSim's way: the object's own element, else the file's <defaults> object of its class, else the
    class default the caller names"""

    def __init__(self, element, defaults):
        self.e, self.cls, self.name = element, element.tag, element.get("name") or element.tag
        self.d = defaults.get(element.tag) if defaults.get(element.tag) is not element else None
        self.defaults = defaults

    def child(self, tag):
        for src in (self.e, self.d):
            c = None if src is None else src.find(tag)
            if c is not None:
                return c
        return None

    def text(self, tag, default):
        c = self.child(tag)
        return default if c is None or c.text is None or not c.text.strip() else c.text.strip()

    def number(self, tag, default):
        t = self.text(tag, None)
        if t is None:
            return default
        v = numbers(t, f"{self.cls} {self.name!r}: {tag}")
        assert len(v) == 1, f"{self.cls} {self.name!r}: {tag} is one number, got {t!r}"
        return float(v[0])

    def vector(self, tag, n, default):
        t = self.text(tag, None)
        if t is None:
            return np.asarray(default, dtype=np.float64)
        v = numbers(t, f"{self.cls} {self.name!r}: {tag}")
        assert len(v) == n and np.all(np.isfinite(v)), f"{self.cls} {self.name!r}: {tag} is {n} finite numbers, got {t!r}"
        return v

    def flag(self, tag, default):
        t = self.text(tag, None)
        if t is None:
            return default
        assert t.lower() in ("true", "false"), f"{self.cls} {self.name!r}: {tag} is true or false, got {t!r}"
        return t.lower() == "true"

    def object(self, tag):
        """a nested object of class tag, with its own defaults"""
        c = self.child(tag)
        return None if c is None else Properties(c, self.defaults)


def _leaf(path):
    return path.split("/")[-1]


# ---------------------------------------------------------------------------------------------------------------------------------
# functions of one coordinate

class Linear:
    def __init__(self, slope, offset):
        self.slope, self.offset = float(slope), float(offset)

    def __call__(self, q):
        return self.slope * q + self.offset


class Polynomial:
    def __init__(self, coefficients):
        self.c = coefficients   # highest power first (PolynomialFunction.h)

    def __call__(self, q):
        return np.polyval(self.c, q)


class PiecewiseLinear:
    """PiecewiseLinearFunction: straight between the points, the end segments' lines outside"""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __call__(self, q):
        k = np.clip(np.searchsorted(self.x, q, side="right") - 1, 0, len(self.x) - 2)
        s = (self.y[k + 1] - self.y[k]) / (self.x[k + 1] - self.x[k])
        return self.y[k] + s * (q - self.x[k])


class SimmSpline:
    """SimmSpline.cpp calcCoefficients and calcValue: a cubic spline with SIMM's end rule (the third derivative at each end from the
    cubic through the four points there), continued as a straight line with the end's slope outside its points"""

    def __init__(self, x, y):
        n = len(x)
        self.x, self.y = x, y
        b, c, d = np.zeros(n), np.zeros(n), np.zeros(n)
        if n == 2:
            b[:] = (y[1] - y[0]) / (x[1] - x[0])
        else:
            m = n - 1
            d[0] = x[1] - x[0]
            c[1] = (y[1] - y[0]) / d[0]
            for i in range(1, m):
                d[i] = x[i + 1] - x[i]
                b[i] = 2 * (d[i - 1] + d[i])
                c[i + 1] = (y[i + 1] - y[i]) / d[i]
                c[i] = c[i + 1] - c[i]
            b[0], b[m] = -d[0], -d[m - 1]
            c[0] = c[m] = 0.0
            if n > 3:
                c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
                c[m] = c[m - 1] / (x[m] - x[n - 3]) - c[n - 3] / (x[m - 1] - x[n - 4])
                c[0] = c[0] * d[0] ** 2 / (x[3] - x[0])
                c[m] = -c[m] * d[m - 1] ** 2 / (x[m] - x[n - 4])
            for i in range(1, n):
                t = d[i - 1] / b[i - 1]
                b[i] -= t * d[i - 1]
                c[i] -= t * c[i - 1]
            c[m] /= b[m]
            for i in range(m - 1, -1, -1):
                c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
            b[m] = (y[m] - y[m - 1]) / d[m - 1] + d[m - 1] * (c[m - 1] + 2 * c[m])
            for i in range(m):
                b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2 * c[i])
                d[i] = (c[i + 1] - c[i]) / d[i]
                c[i] *= 3
            c[m] *= 3
            d[m] = d[m - 1]
        self.b, self.c, self.d = b, c, d

    def __call__(self, q):
        x, y = self.x, self.y
        k = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
        h = q - x[k]
        v = y[k] + h * (self.b[k] + h * (self.c[k] + h * self.d[k]))
        return np.where(q < x[0], y[0] + (q - x[0]) * self.b[0], np.where(q > x[-1], y[-1] + (q - x[-1]) * self.b[-1], v))


class Composed:
    """outer(inner(q)): a joint's function of a coordinate that is itself a function of another"""

    def __init__(self, outer, inner):
        self.outer, self.inner = outer, inner

    def __call__(self, q):
        return self.outer(self.inner(q))


def compose(outer, inner):
    if isinstance(outer, Linear) and isinstance(inner, Linear):
        return Linear(outer.slope * inner.slope, outer.slope * inner.offset + outer.offset)
    if isinstance(outer, Linear) and outer.slope == 0:
        return outer
    return Composed(outer, inner)


def function(e, defaults, what):
    """an OpenSim Function element; a table or polynomial that is a straight line is returned as one"""
    p = Properties(e, defaults)
    if e.tag == "Constant":
        return Linear(0.0, p.number("value", 0.0))
    if e.tag == "LinearFunction":
        return Linear(*p.vector("coefficients", 2, [1.0, 0.0]))
    if e.tag == "PolynomialFunction":
        c = np.trim_zeros(numbers(p.text("coefficients", "1"), what), "f")
        return Linear(*np.concatenate([np.zeros(2 - len(c)), c])) if len(c) <= 2 else Polynomial(c)
    if e.tag == "MultiplierFunction":
        inner = p.child("function")
        assert inner is not None and len(inner) == 1, f"{what}: a MultiplierFunction holds one function"
        f, s = function(inner[0], defaults, what), p.number("scale", 1.0)
        return compose(Linear(s, 0.0), f)
    if e.tag in ("SimmSpline", "PiecewiseLinearFunction"):
        x, y = (numbers(p.text(k, ""), what) for k in ("x", "y"))
        assert len(x) == len(y) >= 2 and np.all(np.diff(x) > 0), f"{what}: a {e.tag} needs at least two points with rising x"
        s = (y[-1] - y[0]) / (x[-1] - x[0])
        if np.max(np.abs(y[0] + s * (x - x[0]) - y)) <= 1e-14 * max(1.0, float(np.max(np.abs(y)))):
            return Linear(s, y[0] - s * x[0])
        return SimmSpline(x, y) if e.tag == "SimmSpline" else PiecewiseLinear(x, y)
    raise AssertionError(f"{what}: function {e.tag}: the importer reads Constant, LinearFunction, PolynomialFunction, MultiplierFunction, "
                         f"SimmSpline and PiecewiseLinearFunction")


# ---------------------------------------------------------------------------------------------------------------------------------
# rotations over many poses

def rot(axis, angle):
    """the rotation about the unit vector axis by angle [...]: [..., 3, 3]"""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.asarray(angle, dtype=np.float64)[..., None, None]
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def rot_xyz(o):
    """body-fixed X-Y-Z angles, OpenSim's orientation property"""
    return rot(EX, o[0]) @ rot(EY, o[1]) @ rot(EZ, o[2])


def apply(R, v):
    return np.einsum("...ij,...j->...i", R, v)


# ---------------------------------------------------------------------------------------------------------------------------------
# the model

class Frame:
    """a frame fixed to a body: x_body = R x + p"""

    def __init__(self, body, R=np.eye(3), p=np.zeros(3)):
        self.body, self.R, self.p = body, R, p

    def then(self, R, p):
        return Frame(self.body, self.R @ R, self.R @ p + self.p)


class Coordinate:
    def __init__(self, p, joint):
        self.name, self.joint = p.name, joint
        self.default = p.number("default_value", 0.0)
        r = self.bounds = p.vector("range", 2, [-10.0, 10.0])   # (Coordinate.cpp constructProperties; what a moving path point stops at)
        self.range = None if p.text("range", None) is None or np.max(np.abs(r)) >= UNLIMITED else (float(r[0]), float(r[1]))
        self.locked, self.clamped = p.flag("locked", False), p.flag("clamped", False)
        assert not p.flag("prescribed", False), f"coordinate {self.name!r} is prescribed: a prescribed motion is not a free coordinate"


class Joint:
    """a joint's X_FM: rotations [(axis, coordinate or None, function)] in order, then translations in F, likewise"""

    def __init__(self, name, cls, parent, child, coordinates, rotations, translations):
        self.name, self.cls, self.parent, self.child, self.coordinates = name, cls, parent, child, coordinates
        self.rotations, self.translations = rotations, translations


class PathPoint:
    def __init__(self, name, kind, frame, loc):
        self.name, self.kind, self.body = name, kind, frame.body
        self.R, self.p = frame.R, frame.p             # the frame its location is given in, on that body
        self.loc = loc                                # fixed and conditional points: the location in the body
        self.range = self.coordinate = None           # a conditional point's active range and coordinate
        self.moving = None                            # a moving point: [(coordinate, function)] x 3, its location in its frame

    def place(self, q, coordinates):
        """the location in its body, [3] or [n, 3] over the poses of q (Model.complete's). A moving point stays where it is at the end of
        its coordinate's range (MovingPathPoint.cpp getLocation)"""
        if self.moving is None:
            return self.loc
        x = [f(np.clip(q[c], *coordinates[c].bounds) if c is not None else np.zeros(1)) for c, f in self.moving]
        return self.p + np.stack(np.broadcast_arrays(*x), -1) @ self.R.T


class Wrap:
    def __init__(self, p, frame):
        self.name, self.cls, self.body = p.name, p.cls, frame.body
        f = frame.then(rot_xyz(p.vector("xyz_body_rotation", 3, np.zeros(3))), p.vector("translation", 3, np.zeros(3)))
        self.R, self.p, self.active = f.R, f.p, p.flag("active", True)
        q = p.text("quadrant", "all").lower()
        assert q in QUADRANTS, f"wrap object {self.name!r}: quadrant {q!r}"
        self.quadrant = QUADRANTS[q]                                      # None (all), or (axis, sign)
        self.radius = p.number("radius", dict(WrapCylinder=1.0, WrapSphere=0.05).get(p.cls))    # (WrapCylinder.cpp, WrapSphere.cpp)
        self.length = p.number("length", 1.0) if p.cls == "WrapCylinder" else None
        self.radii = p.vector("dimensions", 3, np.full(3, 0.05)) if p.cls == "WrapEllipsoid" else None                          # (WrapEllipsoid.cpp)
        assert self.radii is None or (self.radii > 0).all(), f"wrap object {self.name!r}: radii {self.radii.tolist()}"
        self.method = None                                                # an ellipsoid's, which each path over it chooses (PathWrap)


class Muscle:
    def __init__(self, p, points, wraps):
        self.p, self.name, self.cls, self.points, self.wraps = p, p.name, p.cls, points, wraps   # wraps: [(Wrap, first, last point or None)]


class Model:
    def __init__(self):
        self.bodies, self.joints, self.coordinates, self.couplers = {}, [], {}, {}
        self.muscles, self.actuators, self.contacts, self.meshes = {}, [], [], []
        self.left_out = {}

    # coordinates -------------------------------------------------------------------------------------------------------------------
    def source(self, name):
        """(the free coordinate name follows, its function of it): itself, or through its couplers; (None, constant) for a locked one"""
        f, seen = Linear(1.0, 0.0), []
        while True:
            assert name not in seen, f"coordinates {seen} are coupled in a circle"
            seen.append(name)
            if name in self.couplers:
                name, g = self.couplers[name]
                f = compose(f, g)
            elif self.coordinates[name].locked:
                return None, Linear(0.0, float(np.asarray(f(np.array(self.coordinates[name].default)))))
            else:
                return name, f

    def free(self):
        """the independent coordinates, in the file's joint order"""
        return [k for k, c in self.coordinates.items() if k not in self.couplers and not c.locked]

    def complete(self, q):
        """every coordinate over the poses of q {free coordinate: [n]}; one left out is at its default value"""
        unknown = sorted(set(q) - set(self.free()))
        assert not unknown, f"{unknown} are not free coordinates of the model"
        n = max([len(v) for v in q.values()], default=1)
        q = {k: np.asarray(q[k], dtype=np.float64) if k in q else np.full(n, self.coordinates[k].default) for k in self.free()}
        out = {}
        for k in self.coordinates:
            s, f = self.source(k)
            out[k] = np.broadcast_to(f(q[s] if s else np.zeros(n)), n)
        return out

    # kinematics --------------------------------------------------------------------------------------------------------------------
    def chain(self, body):
        """the joints from body to the ground"""
        out = []
        while body != "ground":
            out.append(self.joint_of[body])
            body = out[-1].parent.body
        return out

    def joint_motion(self, j, q):
        """X_FM over the poses: (R [n, 3, 3] or [1, 3, 3], d)"""
        def val(c, f):
            return f(q[c] if c is not None else np.zeros(1))
        R, d = np.eye(3)[None], np.zeros((1, 3))
        for a, c, f in j.rotations:
            R = R @ rot(a, val(c, f))
        for a, c, f in j.translations:
            d = d + val(c, f)[..., None] * a
        return R, d

    def pose(self, q, bodies=None):
        """{body: (R, p)} in the ground over the poses of q (complete()'s), for the named bodies and their ancestors (all by default)"""
        need = self.joints if bodies is None else [j for j in self.joints if any(j in self.chain(b) for b in bodies)]
        X = {"ground": (np.eye(3)[None], np.zeros((1, 3)))}
        for j in need:   # parents first (read orders them)
            Rp, pp = X[j.parent.body]
            R, d = self.joint_motion(j, q)
            Rf, pf = Rp @ j.parent.R, pp + apply(Rp, j.parent.p)
            Rb = Rf @ R @ j.child.R.T
            X[j.child.body] = (Rb, pf + apply(Rf, d) - apply(Rb, j.child.p))
        return X


CONTACT_FORCES = ("SmoothSphereHalfSpaceForce", "HuntCrossleyForce")
IGNORED = {   # no effect on the body's dynamics: counted in Model.left_out
    "MarkerSet": "markers", "ControllerSet": "controllers", "ProbeSet": "probes", "Marker": "markers", "Station": "stations"}
DESCRIPTIVE = ("credits", "publications", "length_units", "force_units", "assembly_accuracy", "gravity", "defaults", "Ground",
               "ModelVisualPreferences", "model_visual_preferences")
SETS = dict(BodySet="/bodyset", JointSet="/jointset", ConstraintSet="/constraintset", ForceSet="/forceset", ContactGeometrySet="/contactgeometryset",
            ComponentSet="/componentset", components="")   # where a set's members are in the model's paths


def parse(path):
    """the file's root element. OpenSim has element names with a double colon (HuntCrossleyForce::ContactParameters), which
    xml.etree's own parser, reading a colon as a namespace's, refuses"""
    b, p = ET.TreeBuilder(), expat.ParserCreate()
    p.StartElementHandler, p.EndElementHandler, p.CharacterDataHandler = b.start, b.end, b.data
    p.Parse(path.read_bytes(), True)
    return b.close()


def read(path, unlock=(), lock=(), leave_out=()):
    """the model at path. unlock / lock: coordinates to free although the file locks them, and to hold at their default although it does
    not; leave_out: names or classes of forces and constraints to leave out (Model.left_out lists them)"""
    path = pathlib.Path(path)
    what = path.name
    root = parse(path)
    assert root.tag == "OpenSimDocument", f"{what}: not an OpenSim file (root element {root.tag})"
    ver = int(root.get("Version", "0"))
    assert ver >= 40000, f"{what}: document version {ver}: the importer reads OpenSim 4.x files (40000 on); open the file in OpenSim 4 and save it"
    m = root.find("Model")
    assert m is not None, f"{what}: no Model in the file"
    M = Model()
    M.name, M.file, M.what = m.get("name") or path.stem, path, what
    dfl = m.find("defaults") if m.find("defaults") is not None else root.find("defaults")
    D = M.defaults = {} if dfl is None else {e.tag: e for e in dfl}
    M.gravity = Properties(m, {}).vector("gravity", 3, [0.0, -9.80665, 0.0])   # Model.cpp constructProperties

    leave, used = set(leave_out), set()

    def count(k):
        M.left_out[k] = M.left_out.get(k, 0) + 1

    def left_out(e):
        k = {e.tag, e.get("name")} & leave
        if k:
            used.update(k)
            count(e.tag)
        return bool(k)

    # the model's components with their paths, and the offset frames, which may sit inside any of them
    listed, offsets = [], {}

    def enter(e, path):
        if e.tag == "PhysicalOffsetFrame":
            offsets[path] = e
        for x in e.findall("components/*") + e.findall("frames/*"):
            if x.tag in IGNORED:
                count(IGNORED[x.tag])
            elif not left_out(x):
                k = f"{path}/{x.get('name')}"
                assert x.tag == "PhysicalOffsetFrame" and x.get("name") and k not in offsets, (
                    f"{what}: {x.tag} {x.get('name')!r} inside {path}: {'given twice' if k in offsets else 'not read there'}")
                enter(x, k)

    for e in m:
        if e.tag in IGNORED:
            for _ in e.findall("objects/*"):
                count(IGNORED[e.tag])
        elif e.tag in SETS:
            for x in e.findall("*" if e.tag == "components" else "objects/*"):
                if x.tag in IGNORED:
                    count(IGNORED[x.tag])
                    continue
                k = f"{SETS[e.tag]}/{x.get('name')}"
                assert x.get("name"), f"{what}: a {x.tag} without a name"
                assert k not in {p for _, p in listed}, f"{what}: two components at {k}"
                listed.append((x, k))
                enter(x, k)
        else:
            assert e.tag in DESCRIPTIVE, f"{what}: <{e.tag}> in the model: not read"
    parts = {}
    for e, k in listed:
        parts.setdefault(e.tag, []).append((e, k))

    # frames by path: the ground, the bodies, the offset frames
    frames, holders = {"/ground": Frame("ground")}, []
    for e in m.findall("Ground"):
        enter(e, "/ground")
        holders.append(("/ground", e))
    for e, k in parts.pop("Body", []):
        n, p = e.get("name"), Properties(e, D)
        assert n not in M.bodies and n != "ground", f"{what}: body {n!r} given twice"
        mass, I = p.number("mass", None), p.vector("inertia", 6, np.zeros(6))
        assert mass is not None and math.isfinite(mass) and mass >= 0, f"{what}: body {n!r}: mass {mass!r}"
        M.bodies[n] = dict(mass=mass, com=p.vector("mass_center", 3, np.zeros(3)), inertia=I)
        frames[k] = Frame(n)
        holders.append((k, e))
    parts.pop("PhysicalOffsetFrame", None)

    def frame(text, owner, ctx, seen=()):
        """the frame a socket of the component at path owner names: by its path in the model, or from the owner on"""
        assert text, f"{what}: {ctx}: no frame"
        k = posixpath.normpath(posixpath.join(owner, text))
        if k not in frames:
            assert k in offsets, f"{what}: {ctx}: frame {text!r} is not in the file"
            assert k not in seen, f"{what}: the offset frames {list(seen)} sit on each other"
            p = Properties(offsets[k], D)
            b = frame(p.text("socket_parent", ""), k, f"frame {k}", (*seen, k))
            frames[k] = b.then(rot_xyz(p.vector("orientation", 3, np.zeros(3))), p.vector("translation", 3, np.zeros(3)))
        return frames[k]
    for k, e in offsets.items():
        frame(k, "/", "the model")
        holders.append((k, e))

    # joints
    for cls in [k for k in parts if k.endswith("Joint")]:
        assert cls in JOINTS, f"{what}: joint class {cls} ({[e.get('name') for e, _ in parts[cls]]}): the importer reads {list(JOINTS)}"
        del parts[cls]
    for e, k in listed:
        if e.tag in JOINTS:
            M.joints.append(_joint(e, k, D, what, M, frame))
    by_child = {}
    for j in M.joints:
        assert j.child.body != "ground", f"{what}: joint {j.name!r} has the ground as its child: reverse it"
        assert j.child.body not in by_child, (f"{what}: body {j.child.body!r} is the child of joints {by_child[j.child.body].name!r} and "
                                              f"{j.name!r}: a closed loop is not in the engine")
        by_child[j.child.body] = j
    assert set(by_child) == set(M.bodies), f"{what}: bodies without a joint: {sorted(set(M.bodies) - set(by_child))}"
    M.joint_of = by_child
    done, rest = {"ground"}, M.joints
    M.joints = []
    while rest:
        nxt = next((j for j in rest if j.parent.body in done), None)
        assert nxt, f"{what}: joints {[j.name for j in rest]} do not reach the ground"
        M.joints.append(nxt)
        done.add(nxt.child.body)
        rest.remove(nxt)

    # locks and couplers
    for names, val, k in ((unlock, False, "unlock"), (lock, True, "lock")):
        for n in names:
            assert n in M.coordinates, f"{what}: {k}: no coordinate {n!r}"
            assert M.coordinates[n].locked != val, f"{what}: {k}: coordinate {n!r} is already {'locked' if val else 'free'}"
            M.coordinates[n].locked = val
    for e, _ in parts.pop("CoordinateCouplerConstraint", []):
        p = Properties(e, D)
        if left_out(e) or not p.flag("isEnforced", True):
            continue
        f = p.child("coupled_coordinates_function")
        ind = p.text("independent_coordinate_names", "").split()
        dep = p.text("dependent_coordinate_name", "")
        assert len(ind) == 1, f"{what}: coupler {p.name!r}: {len(ind)} independent coordinates (one is read)"
        assert dep in M.coordinates and ind[0] in M.coordinates and dep not in M.couplers, f"{what}: coupler {p.name!r}: {dep!r} from {ind}"
        assert f is not None and len(f) == 1, f"{what}: coupler {p.name!r}: no function"
        # CoordinateCouplerConstraint.cpp: the constraint is scale_factor * f(independent) - dependent = 0
        M.couplers[dep] = (ind[0], compose(Linear(p.number("scale_factor", 1.0), 0.0), function(f[0], D, f"{what}: coupler {p.name!r}")))
    for c in M.coordinates:
        M.source(c)   # a circle is refused here
    both = sorted(c for c in M.couplers if M.coordinates[c].locked)
    assert not both, f"{what}: coordinates {both} are locked and coupled to {sorted({M.couplers[c][0] for c in both})}, which holds those too: lock them instead"

    # wrap objects and display geometry, on the bodies
    wraps = {}
    for k, e in holders:
        for w in e.findall("WrapObjectSet/objects/*"):
            assert w.tag in WRAPS, f"{what}: wrap object class {w.tag} on {k}: the importer reads {list(WRAPS)}"
            assert w.get("name") not in wraps, f"{what}: two wrap objects named {w.get('name')!r}"
            wraps[w.get("name")] = Wrap(Properties(w, D), frames[k])
        _geometry(e, frames[k], D, M, count)
    M.wraps = wraps

    # forces
    for cls in list(parts):
        for e, path in parts[cls]:
            if cls in ("ContactSphere", "ContactHalfSpace", "ContactMesh") or cls in CONTACT_FORCES:
                continue
            if left_out(e):
                continue
            p = Properties(e, D)
            if cls in MUSCLES:
                assert p.flag("appliesForce", True), f"{what}: muscle {p.name!r} is switched off (appliesForce false): leave it out by name"
                assert p.name not in M.muscles, f"{what}: two muscles named {p.name!r}"
                M.muscles[p.name] = Muscle(p, *_path(p, path, D, what, M, frame, wraps))
            elif cls == "CoordinateActuator":
                c = p.text("coordinate", "") or _leaf(p.text("socket_coordinate", ""))
                assert _leaf(c) in M.coordinates, f"{what}: actuator {p.name!r}: no coordinate {c!r}"
                assert p.flag("appliesForce", True), f"{what}: actuator {p.name!r} is switched off (appliesForce false): leave it out by name"
                M.actuators.append(dict(name=p.name, coordinate=_leaf(c), optimal_force=p.number("optimal_force", 1.0),
                                        lo=p.number("min_control", -math.inf), hi=p.number("max_control", math.inf)))
            else:
                raise AssertionError(f"{what}: {cls} {p.name!r}: not in the engine or not read yet (leave_out=[{cls!r}] imports the model "
                                     f"without it)")
    _contacts(parts, D, what, M, frame, left_out)
    assert used == leave, f"{what}: leave_out: nothing in the model is named {sorted(leave - used)}"
    return M


def _joint(e, path, D, what, M, frame):
    p = Properties(e, D)
    name, ctx = p.name, f"joint {p.name!r}"
    parent, child = (frame(p.text(k, ""), path, f"{ctx}: {k}") for k in ("socket_parent_frame", "socket_child_frame"))
    ce = e.find("coordinates")
    cs = []
    for c in ce if ce is not None else []:
        co = Coordinate(Properties(c, D), name)
        assert co.name not in M.coordinates, f"{what}: two coordinates named {co.name!r}"
        M.coordinates[co.name] = co
        cs.append(co.name)
    one = Linear(1.0, 0.0)
    want = {"WeldJoint": 0, "PinJoint": 1, "SliderJoint": 1, "UniversalJoint": 2, "PlanarJoint": 3, "GimbalJoint": 3, "BallJoint": 3,
            "FreeJoint": 6}
    if e.tag == "CustomJoint":
        rot_, tr = _spatial_transform(e, D, what, name, cs)
    else:
        assert len(cs) == want[e.tag], f"{what}: {ctx}: a {e.tag} has {want[e.tag]} coordinates, got {cs}"
        if e.tag == "PlanarJoint":      # MobilizedBody::Planar: the angle about z, then x and y
            rot_, tr = [(EZ, cs[0], one)], [(EX, cs[1], one), (EY, cs[2], one)]
        elif e.tag == "PinJoint":
            rot_, tr = [(EZ, cs[0], one)], []
        elif e.tag == "SliderJoint":
            rot_, tr = [], [(EX, cs[0], one)]
        else:                           # body-fixed X-Y-Z angles, and for a FreeJoint the translations after them
            rot_ = [(a, c, one) for a, c in zip((EX, EY, EZ), cs[:3])]
            tr = [(a, c, one) for a, c in zip((EX, EY, EZ), cs[3:])]
    return Joint(name, e.tag, parent, child, cs, rot_, tr)


def _spatial_transform(e, D, what, name, cs):
    st = e.find("SpatialTransform")
    ax = [a for a in (st if st is not None else []) if a.tag == "TransformAxis"]
    names = [a.get("name") for a in ax]
    assert names == [f"{k}{i}" for k in ("rotation", "translation") for i in (1, 2, 3)], f"{what}: joint {name!r}: transform axes {names}"
    out = []
    for a in ax:
        p = Properties(a, D)
        c = p.text("coordinates", "").split()
        ctx = f"{what}: joint {name!r}: {a.get('name')}"
        assert len(c) <= 1, f"{ctx}: a function of {len(c)} coordinates {c} (one is read)"
        assert not c or c[0] in cs, f"{ctx}: coordinate {c[0] if c else ''!r} is not the joint's"
        fe = [x for x in a if x.tag not in ("coordinates", "axis")]
        fe = [y for x in fe for y in (list(x) if x.tag == "function" else [x])]
        assert len(fe) <= 1, f"{ctx}: {len(fe)} functions"
        f = function(fe[0], D, ctx) if fe else Linear(0.0, 0.0)
        assert c or (isinstance(f, Linear) and f.slope == 0), f"{ctx}: a function without its coordinate"
        v = p.vector("axis", 3, [1.0, 0.0, 0.0])
        assert np.linalg.norm(v) > 0, f"{ctx}: a zero axis"
        out.append((v / np.linalg.norm(v), c[0] if c and not (isinstance(f, Linear) and f.slope == 0) else None, f))
    return out[:3], out[3:]


def _path(p, path, D, what, M, frame, wraps):
    """a muscle's GeometryPath: its points, and the wrap objects it runs over with the points they lie between"""
    ctx = f"{what}: muscle {p.name!r}"
    g = p.child("GeometryPath")
    if g is None and p.child("path") is not None:
        g = p.child("path").find("GeometryPath") if p.child("path").find("GeometryPath") is not None else p.child("path")
        assert g.tag != "path" or g.find("PathPointSet") is not None, f"{ctx}: a path of class {[c.tag for c in g]} (GeometryPath is read)"
    assert g is not None, f"{ctx}: no GeometryPath"
    o = g.find("PathPointSet/objects")
    pts = []
    for e in o if o is not None else []:
        q = Properties(e, D)
        assert e.tag in POINTS, f"{ctx}: path point class {e.tag} (the importer reads {list(POINTS)})"
        f = frame(q.text("socket_parent_frame", ""), f"{path}/geometrypath/pathpointset/{q.name}", f"muscle {p.name!r}, point {q.name!r}")
        pt = PathPoint(q.name, e.tag, f, None)
        if e.tag == "MovingPathPoint":
            pt.moving = []
            for a in "xyz":
                fe = q.child(f"{a}_location")
                assert fe is not None, f"{ctx}: moving point {q.name!r}: no {a}_location"
                fe = fe[0] if len(fe) == 1 and fe.find("x") is None and fe.find("coefficients") is None and fe.find("value") is None else fe
                fn = function(fe, D, f"{ctx}: moving point {q.name!r}: {a}_location")
                c = _leaf(q.text(f"socket_{a}_coordinate", ""))
                const = isinstance(fn, Linear) and fn.slope == 0
                assert const or c in M.coordinates, f"{ctx}: moving point {q.name!r}: no coordinate {c!r}"
                pt.moving.append((None if const else c, fn))
            if all(c is None for c, _ in pt.moving):
                pt.kind, pt.loc, pt.moving = "PathPoint", f.R @ np.array([fn.offset for _, fn in pt.moving]) + f.p, None
        else:
            pt.loc = f.R @ q.vector("location", 3, np.zeros(3)) + f.p
        if e.tag == "ConditionalPathPoint":
            pt.range, pt.coordinate = q.vector("range", 2, [0.0, 0.0]), _leaf(q.text("socket_coordinate", ""))
            assert pt.coordinate in M.coordinates, f"{ctx}: conditional point {q.name!r}: no coordinate {pt.coordinate!r}"
        pts.append(pt)
    assert len(pts) >= 2, f"{ctx}: {len(pts)} path points"
    ws = []
    o = g.find("PathWrapSet/objects")
    for e in o if o is not None else []:
        q = Properties(e, D)
        n = q.text("wrap_object", "")
        assert n in wraps, f"{ctx}: no wrap object {n!r}"
        w = wraps[n]
        if not w.active:
            continue
        assert w.cls != "WrapTorus", f"{ctx}: wraps over {n!r}, a WrapTorus: the importer wraps over cylinders, spheres and ellipsoids"
        if w.cls == "WrapEllipsoid":
            w = copy.copy(w)
            w.method = q.text("method", "hybrid").lower().replace("unassigned", "hybrid")
            assert w.method in METHODS, f"{ctx}: wrap {n!r}: method {w.method!r}"
        r = q.vector("range", 2, [-1, -1]).astype(int)   # PathWrap: point numbers from 1; -1: from the first, to the last
        a, b = (0 if r[0] < 1 else int(r[0]) - 1), (len(pts) - 1 if r[1] < 1 else int(r[1]) - 1)
        assert 0 <= a <= b < len(pts), f"{ctx}: wrap {n!r}: range {r.tolist()} of {len(pts)} points"
        ws.append((w, a, b))
    return pts, ws


def _geometry(holder, frame, D, M, count):
    """the display geometry attached to a frame: meshes, and the count of the shapes that are not carried"""
    g = holder.find("attached_geometry")
    for e in g if g is not None else []:
        p = Properties(e, D)
        if e.tag == "Mesh":
            a = p.object("Appearance")
            if a is not None and not a.flag("visible", True):
                continue
            M.meshes.append(dict(name=p.name, file=p.text("mesh_file", ""), body=frame.body, R=frame.R, p=frame.p,
                                 scale=p.vector("scale_factors", 3, np.ones(3)), rgba=[*(a.vector("color", 3, np.ones(3)) if a else np.ones(3)),
                                                                                       a.number("opacity", 1.0) if a else 1.0]))
        elif e.tag != "FrameGeometry":
            count("display shapes")


def _contacts(parts, D, what, M, frame, left_out):
    """the sphere against half-space contacts: [dict(name, body, pos, radius, plane (a horizontal floor's height), friction)]"""
    geo = {}
    for cls in ("ContactSphere", "ContactHalfSpace", "ContactMesh"):
        for e, path in parts.get(cls, []):
            p = Properties(e, D)
            assert p.name not in geo, f"{what}: two contact geometries named {p.name!r}"
            f = frame(p.text("socket_frame", ""), path, f"contact geometry {p.name!r}")
            geo[p.name] = (p, f.then(rot_xyz(p.vector("orientation", 3, np.zeros(3))), p.vector("location", 3, np.zeros(3))))
    for cls in CONTACT_FORCES:
        for e, _ in parts.get(cls, []):
            if left_out(e):
                continue
            p = Properties(e, D)
            ctx = f"{what}: contact {p.name!r}"
            assert p.flag("appliesForce", True), f"{ctx} is switched off (appliesForce false): leave it out by name"
            if cls == "SmoothSphereHalfSpaceForce":
                names = [_leaf(p.text("socket_sphere", "")), _leaf(p.text("socket_half_space", ""))]
                src = p
            else:
                ps = p.child("HuntCrossleyForce::ContactParametersSet")
                ps = p.child("contact_parameters") if ps is None else ps
                o = [] if ps is None else list(ps.iter("HuntCrossleyForce::ContactParameters"))
                assert len(o) >= 1, f"{ctx}: no contact parameters"
                names = [n for x in o for n in Properties(x, D).text("geometry", "").split()]
                src = Properties(o[0], D)
                mu = [[Properties(x, D).number(k, 0.0) for k in ("static_friction", "dynamic_friction", "viscous_friction")] for x in o]
                assert all(x == mu[0] for x in mu), f"{ctx}: its geometries have different friction coefficients: not read"
            assert all(_leaf(n) in geo for n in names), f"{ctx}: contact geometry {[n for n in names if _leaf(n) not in geo]} is not in the file"
            g = [geo[_leaf(n)] for n in names]
            planes, spheres = [x for x in g if x[0].cls == "ContactHalfSpace"], [x for x in g if x[0].cls == "ContactSphere"]
            assert len(planes) == 1 and len(planes) + len(spheres) == len(g) and spheres, (
                f"{ctx}: {[x[0].cls for x in g]}: the importer reads spheres against one half-space")
            pl = planes[0][1]
            up = -pl.R[:, 0]   # a ContactHalfSpace fills x > 0 of its frame (SimTK::ContactGeometry::HalfSpace)
            # (files give the quarter turn with six digits or more)
            assert pl.body == "ground" and np.linalg.norm(up - EY) < 1e-5, f"{ctx}: a half-space that is not a level floor on the ground"
            for sp, f in spheres:
                assert sp.number("radius", 0.0) > 0, f"{ctx}: the sphere {sp.name!r} has no radius"
                M.contacts.append(dict(name=p.name if len(spheres) == 1 else f"{p.name}_{sp.name}", body=f.body, pos=f.p,
                                       radius=sp.number("radius", 0.0), height=float(pl.p[1]), force=cls,
                                       together=len(spheres) > 1,   # (OpenSim's spheres of one HuntCrossleyForce push on each other too)
                                       friction={k: src.number(k, 0.0) for k in ("static_friction", "dynamic_friction", "viscous_friction")}))
