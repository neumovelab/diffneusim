"""Free rigid objects (docs/free-objects.md): an object is a free body beside the muscle body, with one geom, its frame at its centre
of mass on its principal axes (so its mass matrix is diag(m, m, m, I1, I2, I3)). Its state follows the body's in q and v: position
and quaternion wxyz (7), the linear velocity of its origin in the world frame and the angular velocity in its own frame (6), MuJoCo's
free joint.

Objects are declared in the model file, as MuJoCo declares free bodies and contact pairs in its XML: a copy of a shipped body's
.dnmodel with an "objects" block and an "object_pairs" block (diffneusim.model.resolve_body accepts such a copy for its body). Every
value that changes results is read from that file; none is a Python argument, a global flag or an environment variable.

    "objects": [
      {"name": "sphere0", "geom": "sphere", "size": [0.1], "mass": 1.0, "inertia": "shell"}
    ],
    "object_pairs": [
      {"object": "sphere0", "with": "floor", "law": "soft", "condim": 3, "friction": 0.7, "solref": [0.02, 1.0], "margin": 0.002},
      {"object": "sphere0", "with": "body", "law": "soft", "condim": 3, "friction": 0.7, "solref": [0.02, 1.0], "margin": 0.002}
    ]

  an object   name; geom "sphere" (size [radius]) or "box" (size [three half-sizes], MuJoCo's); mass; inertia: "solid" (the geom
              filled), "shell" (a sphere's thin shell, MuJoCo's shellinertia) or three principal moments about the centre of mass;
              fluid (optional): its air forces (below); rgba and material (optional): what it looks like in a record's pictures, as a MuJoCo
              geom's (four numbers in [0, 1]; a name of MATERIALS, such as "football"), not part of the scene record
  a pair      object; with: "floor" (the law's floor plane), "body" (every body geom), a list of body or geom names (a body name
              stands for all its geoms), or another object's name; law: "impact" (the default for an object's pairs) or "soft"; and the
              law's parameters, MuJoCo's pair fields where MuJoCo has them:
                soft  MuJoCo 3.16.0's soft contact: condim (1 or 3; default 3), friction (one coefficient for both tangents; default 1),
                      solref (2; default [0.02, 1]), solimp (5; default [0.9, 0.95, 0.001, 0.5, 2]), margin, gap (default 0), cone
                      ("pyramidal", the default, or "elliptic"), solreffriction (2, the elliptic cone's friction rows; default [0, 0]:
                      solref's, as MuJoCo)
                impact  an impact phase, then the soft law on the elliptic cone (docs/free-objects.md section 3.4): a contact whose normal
                      approach speed exceeds impact.speed gets one exact Coulomb impulse first (restitution impact.restitution, friction
                      impact.friction) and leaves that substep's soft solve; the soft fields as above with cone "elliptic" (condim 3).
                      impact has no default: its three values are the model's
              rolling (optional, a sphere's floor pair only): rolling resistance on the floor, {"deceleration": d, "height": h,
              "eps": e}: while the centre is at most h above the floor plane, the linear acceleration -d v_h / sqrt(|v_h|^2 + e^2)
              (v_h: the velocity along the floor) and the matching angular acceleration n x a / r
  fluid       an object's air forces, evaluated every substep (the medium's density in the model's option block, "density"):
                drag             {"cd": c, "area": A, "min_speed": s}: -1/2 rho c A |v| v while |v| > s
                lift             {"area": A, "radius": r, "max": c_max, "min_height": h}: the spin's lift 1/2 rho A c |v|^2 (w x v) / |w x v|
                                 with c = min(r |w| / |v|, c_max), while the centre is more than h above the floor plane
                                 and |w x v| > 1e-9 (w the world angular velocity)
                angular_damping  k: the angular acceleration -k w
Values a model leaves out take MuJoCo's pair defaults (cited above); the rest has none and is required.

    from diffneusim.objects import Object, write_model
    write_model(path, "M356C-SRC", objects=[Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")],
                pairs=[dict(object="sphere0", with_="floor", law="soft", friction=0.7)])      # (with_: Python's keyword)
    m = diffneusim.Model.load(path)

What the engine runs today: a sphere's floor pair and its body pairs, impact or soft (pyramidal or elliptic), the floor pair's
parameters and the body pairs' apart (an object's body pairs share one set), an object's air forces (fluid) and its floor pair's
rolling resistance every substep, the object on its own or coupled to the body, forward and reverse. Model.load refuses the rest of
the format by name: object-object pairs (the CPU reference runs those of two spheres) and a box's contacts (nothing runs them yet).
A box without pairs flies free.

The scene (the objects, in order, with their pairs) is recorded in m.scene with its sha256 in m.scene_hash; Data reads the engine's
tables back and refuses a mismatch with the model file. The object count is the scene's compiled part (the engine's objects build);
masses, inertias, sizes and pair parameters are values.
"""
import dataclasses
import hashlib
import json
import math

GEOM_TYPES = {"sphere": 2, "box": 6}   # mjGEOM_SPHERE, mjGEOM_BOX (core/soft/x14/law14.h kObjSphere, kObjBox)
SCENE_FORMAT = "diffneusim-scene/1"
MODEL_BLOCKS = ("objects", "object_pairs")   # the model file's blocks that declare objects (diffneusim.model.resolve_body)
OBJECT_KEYS = ("name", "geom", "size", "mass", "inertia", "fluid", "rgba", "material")
PAIR_KEYS = ("object", "with", "law", "cone", "condim", "friction", "solref", "solreffriction", "solimp", "margin", "gap", "impact",
             "rolling")
LAWS = ("impact", "soft")
DEFAULT_LAW = "impact"   # an object pair's law unless the model names another
# what an object is made of, for the renderer alone (a record holds the name; a renderer without materials ignores it)
MATERIALS = ("plastic", "bone", "matte", "football", "basketball", "metal", "wood", "rubber", "glass")


@dataclasses.dataclass(frozen=True)
class Object:
    name: str
    geom: str                 # "sphere" or "box"
    size: tuple               # sphere: (radius,); box: half-sizes (x, y, z)
    mass: float
    inertia: tuple            # principal moments about the centre of mass, in the object's frame

    def __post_init__(self):
        assert isinstance(self.name, str) and self.name, f"an object needs a name, got {self.name!r}"
        assert self.geom in GEOM_TYPES, f"{self.name}: geom {self.geom!r}: one of {sorted(GEOM_TYPES)}"
        assert len(self.size) == (1 if self.geom == "sphere" else 3) and all(s > 0 for s in self.size), \
            f"{self.name}: a {self.geom}'s size is {'(radius,)' if self.geom == 'sphere' else 'three half-sizes'}, all positive: {self.size}"
        assert math.isfinite(self.mass) and self.mass > 0, f"{self.name}: mass {self.mass} must be finite and positive"
        assert len(self.inertia) == 3 and all(math.isfinite(i) and i > 0 for i in self.inertia), \
            f"{self.name}: three finite positive principal moments, got {self.inertia}"
        a, b, c = sorted(self.inertia)
        assert c <= (a + b) * (1 + 1e-12), f"{self.name}: principal moments {self.inertia} break the triangle inequality"

    @staticmethod
    def sphere(name, radius, mass, inertia="solid"):
        """inertia: "solid" (2/5 m r^2), "shell" (2/3 m r^2, MuJoCo's shellinertia) or three principal moments"""
        if inertia == "solid":
            i = 0.4 * mass * radius * radius
            inertia = (i, i, i)
        elif inertia == "shell":
            i = 2.0 / 3.0 * mass * radius * radius
            inertia = (i, i, i)
        return Object(name, "sphere", (float(radius),), float(mass), tuple(float(x) for x in inertia))

    @staticmethod
    def box(name, half, mass, inertia="solid"):
        """half: the half-sizes (x, y, z); inertia: "solid" (m / 3 (b^2 + c^2) and its permutations) or three principal moments"""
        a, b, c = (float(x) for x in half)
        if inertia == "solid":
            inertia = (mass / 3.0 * (b * b + c * c), mass / 3.0 * (a * a + c * c), mass / 3.0 * (a * a + b * b))
        return Object(name, "box", (a, b, c), float(mass), tuple(float(x) for x in inertia))

    def record(self):
        return dict(name=self.name, geom=self.geom, size=list(self.size), mass=self.mass, inertia=list(self.inertia))

    def declaration(self):
        """the object as a model file's "objects" entry (its inertia as the three moments)"""
        return self.record()


def scene(objects, contact=None, pairs=None, full=None):
    """the scene record of a list of objects (names unique), their floor pairs ({name: parameters or None}) and their object-body pairs
    ({name: the law's geom indices}; recorded only when an object has some, so a scene without them keeps its earlier hash), every
    pair's full parameters when any pair is not a soft pyramidal pair alike for an object's floor and body (full_record), its sha256
    and its compiled part"""
    objects = list(objects)
    assert all(isinstance(o, Object) for o in objects), "objects: diffneusim.Object instances (Object.sphere, Object.box)"
    names = [o.name for o in objects]
    assert len(set(names)) == len(names), f"object names must be unique: {names}"
    rec = dict(format=SCENE_FORMAT, objects=[o.record() for o in objects], contact=dict(contact or {}))
    pairs = {k: list(v) for k, v in (pairs or {}).items() if v}
    if pairs:
        rec["pairs"] = pairs
    if full:
        rec["full"] = full
    text = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    key = "obj" + "".join({"sphere": "s", "box": "b"}[o.geom] for o in objects)
    return rec, hashlib.sha256(text.encode()).hexdigest(), key


# MuJoCo's defaults for a contact pair (mjCPair / mjsPair: condim 3, friction 1, solref (0.02, 1), solimp (0.9, 0.95, 0.001, 0.5, 2),
# margin 0, gap 0): an object's floor pair takes them unless Model.load's contact= sets its own
CONTACT_DEFAULTS = dict(condim=3, friction=1.0, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.0, gap=0.0)


def contact_params(name, given):
    """an object's floor-pair parameters: MuJoCo's pair defaults, replaced by the given ones (refused if unknown or malformed). None:
    the object has no floor pair and touches nothing (free flight)"""
    if given is None:
        return None
    c = dict(CONTACT_DEFAULTS)
    unknown = set(given or {}) - set(c)
    assert not unknown, f"{name}: contact parameters are {sorted(c)}, got {sorted(unknown)}"
    c.update(given or {})
    assert c["condim"] in (1, 3), f"{name}: condim 1 or 3 (the elliptic cone and condim 4 / 6 are not supported yet)"
    assert len(c["solref"]) == 2 and len(c["solimp"]) == 5 and c["friction"] >= 0 and c["margin"] >= 0, f"{name}: {c}"
    c["solref"], c["solimp"] = tuple(float(x) for x in c["solref"]), tuple(float(x) for x in c["solimp"])
    return c


def body_pairs(name, given, law):
    """an object's object-body pairs: the law's geom indices for "all" (every body geom), or a list of geom or body names
    (a body name stands for all its geoms); None or [] for none"""
    if not given:
        return []
    geoms, bodies = law["geoms"], law["bodies"]
    body_geoms = [i for i, g in enumerate(geoms) if g["body"] > 0]
    if given == "all":
        return body_geoms
    out = []
    for n in given:
        hit = [i for i in body_geoms if geoms[i].get("name") == n or bodies[geoms[i]["body"]]["name"] == n]
        assert hit, f"{name}: pairs names {n!r}, neither a body geom nor a body with geoms in this model"
        out += [i for i in hit if i not in out]
    return out


def layout(objects, nq_body, nv_body, contact=None, pairs=None, law=None):
    """[dict(name, qadr, dadr, gtype, ..., contact, body_geoms)] per object, the body's coordinates first. contact: {name: floor-pair
    parameters, or None for no floor pair}; an object not named gets MuJoCo's pair defaults. pairs: {name: "all" or [geom or body
    names]}, the object's pairs with the body's geoms, which take the same parameters as its floor pair; none by default"""
    contact = dict(contact or {})
    names = {o.name for o in objects}
    assert set(contact) <= names, f"contact= names objects {sorted(set(contact) - names)} that the model does not have"
    pairs = dict(pairs or {})
    assert set(pairs) <= names, f"pairs= names objects {sorted(set(pairs) - names)} that the model does not have"
    assert not pairs or law is not None, "pairs= needs the law (Model.load passes it)"
    out = []
    for i, o in enumerate(objects):
        c = contact_params(o.name, contact.get(o.name, {}))
        bp = body_pairs(o.name, pairs.get(o.name), law) if pairs else []
        assert not bp or (c is not None and o.geom == "sphere"), f"{o.name}: object-body pairs need a sphere with a contact pair"
        fp = full_pair(c) if c is not None else None   # a soft pyramidal floor pair, its body pairs the same
        out.append(dict(name=o.name, geom=o.geom, gtype=GEOM_TYPES[o.geom], qadr=nq_body + 7 * i, dadr=nv_body + 6 * i, mass=o.mass,
                        inertia=tuple(o.inertia), size=tuple(o.size), contact=c, body_geoms=bp, floor_pair=fp, body_pairs=[fp] * len(bp)))
    return out


def full_pair(p):
    """a pair's parameters as the engine takes them (core/soft/x14/law14.h ObjPair14): law ("soft" or "impact"), cone, condim, friction,
    solref, solreffriction ((0, 0): solref's), solimp, margin, gap, impact (speed, restitution, friction; zeros but for the impact law). p: pair_of's
    dict, or contact_params' (a soft pyramidal pair)"""
    imp, roll = p.get("impact"), p.get("rolling")
    return dict(law=p.get("law", "soft"), cone=p.get("cone", "pyramidal"), condim=int(p["condim"]), friction=float(p["friction"]),
                solref=tuple(float(x) for x in p["solref"]), solreffriction=tuple(float(x) for x in (p.get("solreffriction") or (0.0, 0.0))),
                solimp=tuple(float(x) for x in p["solimp"]), margin=float(p["margin"]), gap=float(p["gap"]),
                impact=(float(imp["speed"]), float(imp["restitution"]), float(imp["friction"])) if imp else (0.0, 0.0, 0.0),
                rolling=(float(roll["deceleration"]), float(roll["height"]), float(roll["eps"])) if roll else None)


def full_record(entries, object_object):
    """every pair's full parameters for the scene record ({"objects": {name: {"floor": ..., "body": [...]}}, "object_object": [...]}),
    or None when each object's pairs are the legacy record's (a soft pyramidal floor pair, its body pairs alike), whose hash stays"""
    legacy = not object_object and all(
        o.get("floor_pair") is None or (o["floor_pair"] == full_pair(o["contact"]) if o.get("contact") else False) for o in entries) and all(
        all(bp == o["floor_pair"] for bp in o.get("body_pairs", [])) for o in entries) and all(o.get("fluid") is None for o in entries)
    if legacy:
        return None
    rec = lambda o: dict(floor=o["floor_pair"], body=o["body_pairs"], **({"fluid": o["fluid"]} if o.get("fluid") else {}))  # noqa: E731
    return dict(objects={o["name"]: rec(o) for o in entries}, object_object=[[a, b, fp] for a, b, fp in object_object])


def layout_model(objs, pairs, nq_body, nv_body, law, fluid=None, density=None):
    """the objects of a model file (from_model's objects and pairs) laid out after the body, with every pair's full parameters:
    (entries as layout()'s, each with floor_pair and body_pairs [one per body geom]; object_object [(a, b, full pair)], a < b, the
    contact's normal from a to b). contact (the legacy floor-pair dict the GPU's pack reads) is set for a soft pyramidal floor pair.
    fluid (from_model's {name: fluid block}) with density (the model's option, the medium's, kg / m^3): each entry's fluid, its block
    with rho, or None"""
    fluid = fluid or {}
    assert not fluid or density is not None, (f"objects {sorted(fluid)}: air forces (fluid) need the medium's density, the model's "
                                              f"\"option\": {{\"density\": rho}}")
    keys = ("condim", "friction", "solref", "solimp", "margin", "gap")
    index = {o.name: i for i, o in enumerate(objs)}
    out = []
    for i, o in enumerate(objs):
        floor = next((p for p in pairs if p["object"] == o.name and p["kind"] == "floor"), None)
        bg, bp = [], []
        for p in pairs:
            if p["object"] == o.name and p["kind"] == "geoms":
                bg += p["geoms"]
                bp += [full_pair(p)] * len(p["geoms"])
        legacy = floor is not None and floor["law"] == "soft" and floor["cone"] == "pyramidal"
        fl = dict(fluid[o.name], rho=float(density)) if o.name in fluid else None
        out.append(dict(name=o.name, geom=o.geom, gtype=GEOM_TYPES[o.geom], qadr=nq_body + 7 * i, dadr=nv_body + 6 * i, mass=o.mass,
                        inertia=tuple(o.inertia), size=tuple(o.size), contact={k: floor[k] for k in keys} if legacy else None,
                        body_geoms=bg, floor_pair=full_pair(floor) if floor is not None else None, body_pairs=bp, fluid=fl))
    oo = []
    for p in pairs:
        if p["kind"] == "object":
            a, b = index[p["object"]], index[p["target"]]
            oo.append((min(a, b), max(a, b), full_pair(p)))
    return out, oo


# ---------------------------------------------------------------------------------------------------------------------------------
# the model file's declarations (the module docstring's format)

FLUID_KEYS = ("drag", "lift", "angular_damping")


def _num(x, what, lo=None, strict=False):
    """a finite JSON number (not a bool), at least lo (above lo if strict)"""
    assert isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x), f"{what}: a finite number, got {x!r}"
    assert lo is None or (x > lo if strict else x >= lo), f"{what}: {'above' if strict else 'at least'} {lo}, got {x!r}"
    return float(x)


def _nums(x, n, what):
    assert isinstance(x, (list, tuple)) and len(x) == n, f"{what}: {n} numbers, got {x!r}"
    return tuple(_num(v, what) for v in x)


def _fields(d, allowed, what, required=()):
    assert isinstance(d, dict), f"{what}: a JSON object {{...}}, got {d!r}"
    unknown = sorted(set(d) - set(allowed))
    assert not unknown, f"{what}: unknown field(s) {unknown} (it takes {list(allowed)})"
    missing = [k for k in required if k not in d]
    assert not missing, f"{what}: {missing} missing (no default)"


def object_of(e, i):
    """an "objects" entry -> Object (its fluid block is fluid_of's)"""
    what = f"objects[{i}]"
    _fields(e, OBJECT_KEYS, what, required=("name", "geom", "size", "mass", "inertia"))
    name = e["name"]
    assert isinstance(name, str) and name, f"{what}: a name (a non-empty string), got {name!r}"
    what = f"object {name!r}"
    assert e["geom"] in GEOM_TYPES, f"{what}: geom {e['geom']!r}: one of {sorted(GEOM_TYPES)}"
    size = _nums(e["size"], 1 if e["geom"] == "sphere" else 3, f"{what}: size ({'[radius]' if e['geom'] == 'sphere' else 'three half-sizes'})")
    mass = _num(e["mass"], f"{what}: mass")
    inertia = e["inertia"]
    if isinstance(inertia, (list, tuple)):
        inertia = _nums(inertia, 3, f"{what}: inertia")
    elif e["geom"] == "sphere":
        assert inertia in ("solid", "shell"), f"{what}: inertia \"solid\", \"shell\" or three principal moments, got {inertia!r}"
    else:
        assert inertia == "solid", f"{what}: a box's inertia is \"solid\" or three principal moments, got {inertia!r}"
    if "rgba" in e:
        assert all(0.0 <= c <= 1.0 for c in _nums(e["rgba"], 4, f"{what}: rgba")), f"{what}: rgba: four numbers in [0, 1], got {e['rgba']!r}"
    if "material" in e:
        assert e["material"] in MATERIALS, f"{what}: material {e['material']!r}: one of {', '.join(MATERIALS)}"
    if e["geom"] == "sphere":
        return Object.sphere(name, size[0], mass, inertia)
    return Object.box(name, size, mass, inertia)


def fluid_of(f, what):
    """an object's "fluid" block, checked: {drag: dict(cd, area, min_speed), lift: dict(area, radius, max, min_height),
    angular_damping: k}, the terms it has"""
    what = f"{what}: fluid"
    _fields(f, FLUID_KEYS, what)
    assert f, f"{what}: empty (give drag, lift or angular_damping)"
    out = {}
    if "drag" in f:
        d = f["drag"]
        _fields(d, ("cd", "area", "min_speed"), f"{what}.drag", required=("cd", "area", "min_speed"))
        out["drag"] = dict(cd=_num(d["cd"], f"{what}.drag.cd", 0.0), area=_num(d["area"], f"{what}.drag.area", 0.0, True),
                           min_speed=_num(d["min_speed"], f"{what}.drag.min_speed", 0.0))
    if "lift" in f:
        d = f["lift"]
        _fields(d, ("area", "radius", "max", "min_height"), f"{what}.lift", required=("area", "radius", "max", "min_height"))
        out["lift"] = dict(area=_num(d["area"], f"{what}.lift.area", 0.0, True), radius=_num(d["radius"], f"{what}.lift.radius", 0.0, True),
                           max=_num(d["max"], f"{what}.lift.max", 0.0), min_height=_num(d["min_height"], f"{what}.lift.min_height"))
    if "angular_damping" in f:
        out["angular_damping"] = _num(f["angular_damping"], f"{what}.angular_damping", 0.0)
    return out


def pair_of(e, i, names):
    """an "object_pairs" entry, checked, with MuJoCo's pair defaults filled in where MuJoCo has them: dict(object, kind ("floor",
    "geoms" or "object"), target (None, "all" or [names], or the other object), law, cone, condim, friction, solref, solreffriction,
    solimp, margin, gap, impact, rolling)"""
    what = f"object_pairs[{i}]"
    _fields(e, PAIR_KEYS, what, required=("object", "with"))
    obj, w = e["object"], e["with"]
    assert obj in names, f"{what}: object {obj!r} is not one of the model's objects {names}"
    what = f"object_pairs[{i}] ({obj!r} with {w!r})"
    if isinstance(w, list):
        assert w and all(isinstance(x, str) and x for x in w), f"{what}: with: a list of body or geom names"
        kind, target = "geoms", list(w)
    else:
        assert isinstance(w, str), f"{what}: with: \"floor\", \"body\", a list of body or geom names, or another object's name"
        if w == "floor":
            kind, target = "floor", None
        elif w == "body":
            kind, target = "geoms", "all"
        else:
            assert w in names and w != obj, f"{what}: with: \"floor\", \"body\", a list of body or geom names, or another object's name"
            kind, target = "object", w
    law = e.get("law", DEFAULT_LAW)
    assert law in LAWS, f"{what}: law {law!r}: one of {LAWS}"
    cone = e.get("cone", "elliptic" if law == "impact" else "pyramidal")
    assert cone in ("pyramidal", "elliptic"), f"{what}: cone {cone!r}: \"pyramidal\" or \"elliptic\""
    assert law != "impact" or cone == "elliptic", f"{what}: the impact law's soft law is on the elliptic cone"
    p = dict(object=obj, kind=kind, target=target, law=law, cone=cone)
    p["condim"] = e.get("condim", CONTACT_DEFAULTS["condim"])
    assert isinstance(p["condim"], int) and not isinstance(p["condim"], bool) and p["condim"] in (1, 3), \
        f"{what}: condim 1 or 3, got {p['condim']!r}"
    assert law != "impact" or p["condim"] == 3, f"{what}: the impact law is condim 3 (its impulse and its soft rows have friction)"
    p["friction"] = _num(e.get("friction", CONTACT_DEFAULTS["friction"]), f"{what}: friction", 0.0)
    p["solref"] = _nums(e.get("solref", CONTACT_DEFAULTS["solref"]), 2, f"{what}: solref")
    p["solimp"] = _nums(e.get("solimp", CONTACT_DEFAULTS["solimp"]), 5, f"{what}: solimp")
    p["margin"] = _num(e.get("margin", CONTACT_DEFAULTS["margin"]), f"{what}: margin", 0.0)
    p["gap"] = _num(e.get("gap", CONTACT_DEFAULTS["gap"]), f"{what}: gap", 0.0)
    assert "solreffriction" not in e or cone == "elliptic", f"{what}: solreffriction is the elliptic cone's (MuJoCo ignores it otherwise)"
    p["solreffriction"] = _nums(e.get("solreffriction", (0.0, 0.0)), 2, f"{what}: solreffriction") if cone == "elliptic" else None
    for k in ("solref", "solreffriction"):   # MuJoCo replaces a mixed format with its default (with a warning): refused here
        r = p[k]
        assert r is None or (r[0] > 0) == (r[1] > 0), (f"{what}: {k} {list(r)} mixes the standard (timeconst, dampratio > 0) and the "
                                                      f"direct (-stiffness, -damping <= 0) format")
    if law == "impact":
        assert "impact" in e, f"{what}: the impact law's impact {{\"speed\", \"restitution\", \"friction\"}} (no default)"
        d = e["impact"]
        _fields(d, ("speed", "restitution", "friction"), f"{what}: impact", required=("speed", "restitution", "friction"))
        r = _num(d["restitution"], f"{what}: impact.restitution", 0.0)
        assert r <= 1.0, f"{what}: impact.restitution at most 1, got {r}"
        p["impact"] = dict(speed=_num(d["speed"], f"{what}: impact.speed", 0.0, True), restitution=r,
                           friction=_num(d["friction"], f"{what}: impact.friction", 0.0))
    else:
        assert "impact" not in e, f"{what}: impact is the impact law's (law \"impact\")"
        p["impact"] = None
    if "rolling" in e:
        assert kind == "floor", f"{what}: rolling is a floor pair's"
        d = e["rolling"]
        _fields(d, ("deceleration", "height", "eps"), f"{what}: rolling", required=("deceleration", "height", "eps"))
        p["rolling"] = dict(deceleration=_num(d["deceleration"], f"{what}: rolling.deceleration", 0.0),
                            height=_num(d["height"], f"{what}: rolling.height"), eps=_num(d["eps"], f"{what}: rolling.eps", 0.0, True))
    else:
        p["rolling"] = None
    return p


def from_model(jm, law):
    """a model file's declarations (its "objects" and "object_pairs" blocks; jm as diffneusim.model.read_model reads it) -> (objects
    [Object], fluid {name: fluid_of's block}, pairs [pair_of's dicts], each "geoms" pair with "geoms" [the law's geom indices]). Every
    field is checked; a pair is declared once (one floor pair per object, each body geom once per object, each pair of objects once)."""
    od, pd = jm.get("objects", []), jm.get("object_pairs", [])
    assert isinstance(od, list) and isinstance(pd, list), "\"objects\" and \"object_pairs\" are lists"
    assert od or not pd, "\"object_pairs\" without \"objects\""
    objs = [object_of(e, i) for i, e in enumerate(od)]
    names = [o.name for o in objs]
    assert len(set(names)) == len(names), f"object names must be unique: {names}"
    fluid = {o.name: fluid_of(e["fluid"], f"object {o.name!r}") for o, e in zip(objs, od) if "fluid" in e}
    pairs = [pair_of(e, i, names) for i, e in enumerate(pd)]
    geom = {o.name: o.geom for o in objs}
    floors, seen_geoms, seen_objs = set(), {n: set() for n in names}, set()
    for p in pairs:
        o = p["object"]
        if p["kind"] == "floor":
            assert o not in floors, f"object {o!r}: two floor pairs"
            floors.add(o)
        elif p["kind"] == "object":
            key = frozenset((o, p["target"]))
            assert key not in seen_objs, f"objects {sorted(key)}: two pairs"
            seen_objs.add(key)
        else:
            names_or_all = [p["target"]] if p["target"] == "all" else p["target"]
            p["geoms"] = []
            for n in names_or_all:
                gs = body_pairs(o, "all" if n == "all" else [n], law)
                again = sorted(set(gs) & (seen_geoms[o] | set(p["geoms"])))
                assert not again, f"object {o!r}: body geoms {again} paired twice (through {n!r})"
                p["geoms"] += gs
            seen_geoms[o] |= set(p["geoms"])
        assert p["rolling"] is None or geom[o] == "sphere", f"object {o!r}: rolling is a sphere's (its spin follows from its radius)"
    return objs, fluid, pairs


def check_supported(objs, fluid, pairs):
    """refuse, by name, what the model format declares and the engine's GPU path does not run yet. The engine runs a sphere's floor pair and its body pairs, soft (pyramidal or elliptic) or impact,
    alone (core/soft/x14/obj14.h) or coupled to the body (core/soft/gpu/objx14.cuh); an object's body pairs take one parameter
    set, which may differ from its floor pair's"""
    geom = {o.name: o.geom for o in objs}
    body = {}
    for p in pairs:
        what = f"object {p['object']!r}'s pair with {p['target'] or 'the floor'!r}"
        assert p["kind"] != "object", f"{what}: object-object pairs run in the CPU reference only, not on the GPU yet (docs/free-objects.md)"
        assert geom[p["object"]] == "sphere", f"{what}: the contacts of a box are not implemented yet; a box without pairs flies free (docs/free-objects.md)"
        if p["kind"] == "geoms":   # the engine holds one body-pair parameter set per object (objects14_gpu.pack's [40, 58))
            keys = ("law", "cone", "condim", "friction", "solref", "solreffriction", "solimp", "margin", "gap", "impact")
            first = body.setdefault(p["object"], p)
            assert all(first[k] == p[k] for k in keys), (
                f"{what}: an object's body pairs take one parameter set (its floor pair's may differ): declare its pairs with the body "
                f"with the same law, cone, condim, friction, solref, solreffriction, solimp, margin, gap and impact")


def layout_args(objs, pairs):
    """(contact, body) for layout(): contact {name: its floor pair's parameters, or None}, body {name: "all" or [names]}"""
    keys = ("condim", "friction", "solref", "solimp", "margin", "gap")
    contact = {o.name: None for o in objs}
    body = {}
    for p in pairs:
        if p["kind"] == "floor":
            contact[p["object"]] = {k: p[k] for k in keys}
        elif p["kind"] == "geoms":
            t = p["target"]
            prev = body.get(p["object"], [])
            assert not (t == "all" and prev) and prev != "all", f"object {p['object']!r}: \"body\" and named body pairs (checked above)"
            body[p["object"]] = "all" if t == "all" else prev + list(t)
    return contact, body


def write_model(path, body, objects=(), pairs=(), option=None, sensor=()):
    """write a copy of a shipped body's .dnmodel (plain JSON) with an "objects" block (Object instances or entry dicts), an
    "object_pairs" block (entry dicts; "with" may be spelt "with_", Python's keyword), an option block and a "sensor" block (entry
    dicts, diffneusim.sensors); returns the path, which a run loads (diffneusim.Model.load(path)). Nothing is checked here: Model.load
    reads the file and checks it."""
    import pathlib
    from diffneusim.model import body_path, read_model
    jm = read_model(body_path(body))
    have = [k for k in MODEL_BLOCKS + ("option", "sensor") if k in jm]
    assert not have, f"{body}: already has {have} (write_model starts from a shipped body)"
    if objects:
        jm["objects"] = [o.declaration() if isinstance(o, Object) else dict(o) for o in objects]
    if pairs:
        jm["object_pairs"] = [{("with" if k == "with_" else k): v for k, v in dict(p).items()} for p in pairs]
    if option:
        jm["option"] = dict(option)
    if sensor:
        jm["sensor"] = [dict(s) for s in sensor]
    p = pathlib.Path(path)
    p.write_bytes(json.dumps(jm).encode())
    return p
