"""Objects declared in the model file (diffneusim.objects: the format; docs/free-objects.md,
section 1): a copy of a shipped body's .dnmodel with "objects" and "object_pairs" blocks.
  - no shipped model declares objects; a copy with them resolves to its body, a copy that differs elsewhere is refused
  - Model.load of such a copy lays the objects out exactly as the earlier in-Python declaration did (the same layout, the same engine
    constants bit for bit, the same scene hash), and a copy without objects loads as the shipped body
  - every field is checked: unknown fields, missing values without a default, malformed values, duplicate names and pairs
  - the whole format parses (impact-law pairs, the elliptic cone, object-object pairs, rolling, fluid, the option density), and Model.load
    refuses each part the engine does not run yet by name
  - Model.load refuses objects passed as arguments
  - (GPU) Data reads the engine's object tables back against the model file and refuses a mismatch: the file changed after the load,
    a table changed on the device, a Data used with another model

    python -m pytest tests/test_objects_model.py -q
"""
import json
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import objects as O  # noqa: E402
from diffneusim.model import bodies, body_path, read_model, resolve_body  # noqa: E402

BODY = "M356C-SRC"
SPHERE = O.Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
BOX = O.Object.box("box", half=(0.2, 0.15, 0.1), mass=4.0)
PAIR = dict(condim=3, friction=0.7, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.002, gap=0.0)
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))   # the shape of an impact-law pair (round values)


def law():
    return json.loads((ROOT / "diffneusim" / "models" / "derived" / "d16_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12.json").read_text())


def parse(tmp_path, name, objects, pairs, option=None, raw=None):
    """write a copy of BODY with these blocks (raw: change the parsed dict instead) and read its declarations back"""
    p = O.write_model(tmp_path / name, BODY, objects, pairs, option)
    if raw is not None:
        d = json.loads(p.read_text())
        raw(d)
        p.write_bytes(json.dumps(d).encode())
    return p, O.from_model(read_model(p), law())


def test_shipped_models_declare_no_objects():
    for name, p in bodies().items():
        if p.suffix == ".dnmodel":
            d = read_model(p)
            assert not any(k in d for k in O.MODEL_BLOCKS), name


def test_copy_with_objects_resolves_to_its_body(tmp_path):
    p, _ = parse(tmp_path, "sphere.dnmodel", [SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR)])
    assert resolve_body(p) == (BODY, p)
    d = json.loads(p.read_text())
    d["bodies"][1]["mass"] = 1.0
    other = tmp_path / "other.dnmodel"
    other.write_bytes(json.dumps(d).encode())
    with pytest.raises(AssertionError, match="differs only in its"):
        resolve_body(other)


def test_layout_equals_the_earlier_declaration(tmp_path):
    """the model file's objects against the in-Python declaration they replace (layout() with contact= and pairs=): the same layout,
    the same engine constants bit for bit, the same scene"""
    from diffneusim.engine import objects14_gpu
    L = law()
    nq, nv = 44, 37
    cases = [([SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR)], {"sphere0": PAIR}, None),
             ([SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR), dict(object="sphere0", with_="body", law="soft", **PAIR)],
              {"sphere0": PAIR}, {"sphere0": "all"}),
             ([SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR), dict(object="sphere0", with_=["calcn_r", "toes_r"], law="soft", **PAIR)],
              {"sphere0": PAIR}, {"sphere0": ["calcn_r", "toes_r"]}),
             ([SPHERE, BOX], [dict(object="sphere0", with_="floor", law="soft")], {"sphere0": {}, "box": None}, None),
             ([SPHERE, BOX], [], {"sphere0": None, "box": None}, None)]
    for i, (objs, pairs, contact, body) in enumerate(cases):
        _, (o2, fluid, p2) = parse(tmp_path, f"c{i}.dnmodel", objs, pairs)
        O.check_supported(o2, fluid, p2)
        c2, b2 = O.layout_args(o2, p2)
        new = O.layout(o2, nq, nv, c2, b2, L)
        old = O.layout(objs, nq, nv, contact, body, L)
        assert new == old, i
        a, b = objects14_gpu.pack(new, L), objects14_gpu.pack(old, L)
        assert a.tobytes() == b.tobytes(), i
        assert O.scene(o2, {o["name"]: o["contact"] for o in new}, {o["name"]: o["body_geoms"] for o in new})[1] == \
            O.scene(objs, {o["name"]: o["contact"] for o in old}, {o["name"]: o["body_geoms"] for o in old})[1], i


def test_inertia_forms(tmp_path):
    raw = [dict(name="s", geom="sphere", size=[0.1], mass=1.0, inertia="solid"),
           dict(name="sh", geom="sphere", size=[0.1], mass=1.0, inertia="shell"),
           dict(name="b", geom="box", size=[0.2, 0.15, 0.1], mass=4.0, inertia="solid"),
           dict(name="odd", geom="box", size=[0.05, 0.3, 0.12], mass=1.5, inertia=[0.02, 0.011, 0.025])]
    _, (objs, _, _) = parse(tmp_path, "inertia.dnmodel", raw, [])
    want = [O.Object.sphere("s", 0.1, 1.0), O.Object.sphere("sh", 0.1, 1.0, "shell"), O.Object.box("b", (0.2, 0.15, 0.1), 4.0),
            O.Object.box("odd", (0.05, 0.3, 0.12), 1.5, (0.02, 0.011, 0.025))]
    assert objs == want


def test_format_refusals(tmp_path):
    ok_sphere = SPHERE.declaration()
    floor = dict(object="sphere0", with_="floor", law="soft")
    cases = [
        ("unknown field", [dict(ok_sphere, colour="red")], []),
        (r"\['inertia'\] missing", [{k: v for k, v in ok_sphere.items() if k != "inertia"}], []),
        ("geom 'capsule'", [dict(ok_sphere, geom="capsule")], []),
        ("size", [dict(ok_sphere, size=[0.1, 0.2])], []),
        ("rgba: four numbers in", [dict(ok_sphere, rgba=[230, 25, 25, 1])], []),
        ("material 3: one of plastic", [dict(ok_sphere, material=3)], []),
        ("material 'leather': one of plastic", [dict(ok_sphere, material="leather")], []),
        ("finite number", [dict(ok_sphere, mass="heavy")], []),
        ("mass .* must be finite and positive", [dict(ok_sphere, mass=-1.0)], []),
        ("a box's inertia", [dict(BOX.declaration(), inertia="shell")], []),
        ("unique", [ok_sphere, ok_sphere], []),
        ("not one of the model's objects", [ok_sphere], [dict(floor, object="cube")]),
        ("unknown field", [ok_sphere], [dict(floor, colour="red")]),
        (r"\['with'\] missing", [ok_sphere], [dict(object="sphere0", law="soft")]),
        ("another object's name", [ok_sphere], [dict(floor, with_="sphere0")]),
        ("another object's name", [ok_sphere], [dict(floor, with_="wall")]),
        ("law 'hard'", [ok_sphere], [dict(floor, law="hard")]),
        ("condim 1 or 3", [ok_sphere], [dict(floor, condim=6)]),
        ("solref: 2 numbers", [ok_sphere], [dict(floor, solref=[0.02])]),
        ("solimp: 5 numbers", [ok_sphere], [dict(floor, solimp=[0.9, 0.95])]),
        ("margin: at least 0.0", [ok_sphere], [dict(floor, margin=-0.001)]),
        ("solreffriction is the elliptic cone's", [ok_sphere], [dict(floor, solreffriction=[-1, -100])]),
        ("solref .* mixes the standard", [ok_sphere], [dict(floor, solref=[0.02, -1.0])]),
        ("solreffriction .* mixes the standard", [ok_sphere], [dict(floor, **dict(IMPACT, solreffriction=[-1.0, 0.004]))]),
        ("impact is the impact law's", [ok_sphere], [dict(floor, impact=IMPACT["impact"])]),
        ("the impact law's impact", [ok_sphere], [{k: v for k, v in dict(floor, **IMPACT).items() if k != "impact"}]),
        ("the impact law's soft law is on the elliptic cone", [ok_sphere], [dict(floor, **IMPACT, cone="pyramidal")]),
        ("the impact law is condim 3", [ok_sphere], [dict(floor, **IMPACT, condim=1)]),
        (r"impact: \['friction'\] missing", [ok_sphere], [dict(floor, **dict(IMPACT, impact=dict(speed=0.5, restitution=0.6)))]),
        ("restitution at most 1", [ok_sphere], [dict(floor, **dict(IMPACT, impact=dict(speed=0.5, restitution=1.5, friction=0.7)))]),
        ("impact.speed: above 0.0", [ok_sphere], [dict(floor, **dict(IMPACT, impact=dict(speed=0.0, restitution=0.6, friction=0.7)))]),
        ("two floor pairs", [ok_sphere], [floor, floor]),
        ("paired twice", [ok_sphere], [dict(floor, with_="body"), dict(floor, with_=["toes_r"])]),
        ("paired twice", [ok_sphere], [dict(floor, with_=["toes_r", "toes_r"])]),
        ("two pairs", [ok_sphere, BOX.declaration()], [dict(floor, with_="box"), dict(floor, object="box", with_="sphere0")]),
        ("rolling is a floor pair's", [ok_sphere], [dict(floor, with_="body", rolling=dict(deceleration=1.5, height=0.12, eps=0.01))]),
        ("rolling is a sphere's", [ok_sphere, BOX.declaration()], [dict(floor, object="box", rolling=dict(deceleration=1.5, height=0.12, eps=0.01))]),
        (r"rolling: \['eps'\] missing", [ok_sphere], [dict(floor, rolling=dict(deceleration=1.5, height=0.12))]),
        ("fluid: unknown", [dict(ok_sphere, fluid=dict(wind=1.0))], []),
        ("fluid: empty", [dict(ok_sphere, fluid={})], []),
        (r"drag: \['min_speed'\] missing", [dict(ok_sphere, fluid=dict(drag=dict(cd=0.25, area=0.0314)))], []),
        ("drag.area: above 0.0", [dict(ok_sphere, fluid=dict(drag=dict(cd=0.25, area=0.0, min_speed=1.0)))], []),
        (r"lift: \['min_height'\] missing", [dict(ok_sphere, fluid=dict(lift=dict(area=0.0314, radius=0.1, max=0.35)))], []),
        ("angular_damping: at least 0.0", [dict(ok_sphere, fluid=dict(angular_damping=-0.05))], []),
    ]
    for i, (msg, objs, pairs) in enumerate(cases):
        with pytest.raises(AssertionError, match=msg):
            parse(tmp_path, f"bad{i}.dnmodel", objs, pairs)
    with pytest.raises(AssertionError, match="without"):
        parse(tmp_path, "pairs_only.dnmodel", [], [], raw=lambda d: d.update(object_pairs=[floor]))


def test_whole_format_parses_and_unsupported_parts_are_refused_by_stage(tmp_path):
    """everything the format declares parses; check_supported refuses what the engine does not run yet, naming its stage"""
    fluid = dict(drag=dict(cd=0.25, area=0.031416, min_speed=1.0), lift=dict(area=0.031416, radius=0.1, max=0.35, min_height=0.12),
                 angular_damping=0.05)
    rolling = dict(deceleration=1.5, height=0.12, eps=0.01)
    objs = [dict(SPHERE.declaration(), fluid=fluid), BOX.declaration()]
    pairs = [dict(object="sphere0", with_="floor", rolling=rolling, **IMPACT), dict(object="sphere0", with_="body", **IMPACT),
             dict(object="sphere0", with_="box", law="soft", cone="elliptic", solreffriction=[-1.0, -400.0]), dict(object="box", with_="floor", law="soft")]
    _, (o, fl, p) = parse(tmp_path, "full.dnmodel", objs, pairs, option={"density": 1.2})
    assert fl == {"sphere0": fluid}
    assert [x["law"] for x in p] == ["impact", "impact", "soft", "soft"] and [x["cone"] for x in p] == ["elliptic", "elliptic", "elliptic", "pyramidal"]
    assert p[0]["impact"] == IMPACT["impact"] and p[0]["rolling"] == rolling and p[2]["solreffriction"] == (-1.0, -400.0)
    assert p[1]["geoms"] and p[2]["kind"] == "object" and p[3]["solreffriction"] is None
    soft = dict(object="sphere0", with_="floor", law="soft")
    body = dict(object="sphere0", with_="body", law="soft")
    for msg, oo, pp in (
                        ("take one parameter set", [SPHERE],
                         [dict(object="sphere0", with_=["calcn_r"], **IMPACT),
                          dict(object="sphere0", with_=["toes_r"], **dict(IMPACT, impact=dict(speed=0.5, restitution=0.5, friction=0.7)))]),
                        ("take one parameter set", [SPHERE], [dict(body, with_=["calcn_r"], cone="elliptic"), dict(body, with_=["toes_r"])]),
                        ("object-object pairs run in the CPU reference only", [SPHERE, BOX], [dict(soft, with_="box")]),
                        ("the contacts of a box are not implemented yet", [BOX], [dict(soft, object="box")])):
        _, decl = parse(tmp_path, "part.dnmodel", oo, pp)
        with pytest.raises(AssertionError, match=msg):
            O.check_supported(*decl)
    # soft elliptic and impact-law pairs with the body run in the coupled solve
    O.check_supported(*parse(tmp_path, "ell.dnmodel", [SPHERE], [dict(soft, cone="elliptic"), dict(body, cone="elliptic")])[1])
    O.check_supported(*parse(tmp_path, "impact.dnmodel", [SPHERE], [dict(object="sphere0", with_="floor", **IMPACT),
                                                               dict(object="sphere0", with_="body", **IMPACT)])[1])
    # per pair: the body pairs' set may differ from the floor pair's (an elliptic soft floor, impact with the body)
    O.check_supported(*parse(tmp_path, "pp.dnmodel", [SPHERE], [dict(soft, cone="elliptic"), dict(object="sphere0", with_="body", **IMPACT)])[1])
    for ok in ([dict(object="sphere0", with_="floor", **IMPACT)], [dict(soft, cone="elliptic")]):   # an object on its own: obj14 runs them
        _, decl = parse(tmp_path, "ok.dnmodel", [SPHERE], ok)
        O.check_supported(*decl)


def test_model_load_reads_the_file(tmp_path):
    """Model.load: the objects from the file (none from arguments); a copy without objects loads as the shipped body; the option
    density with an object's air forces; air forces without the density are refused"""
    import diffneusim as dn
    p = O.write_model(tmp_path / "sphere.dnmodel", BODY, [SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR)])
    m = dn.Model.load(p)
    assert [o["name"] for o in m.objects] == ["sphere0"] and m.nq == m.nq_body + 7 and m.object("sphere0")["contact"]["friction"] == 0.7
    with pytest.raises(AssertionError, match="declared in the model file"):
        dn.Model.load(BODY, objects=[SPHERE])
    with pytest.raises(AssertionError, match="declared in the model file"):
        dn.Model.load(p, pairs={"sphere0": "all"})
    m0, m1 = dn.Model.load(BODY), dn.Model.load(O.write_model(tmp_path / "plain.dnmodel", BODY))
    for k in ("body", "build", "nq", "nv", "nmus", "nq_body", "nv_body", "iterations", "objects", "scene", "scene_hash", "timestep", "nsub"):
        assert getattr(m0, k) == getattr(m1, k), k
    fluid = dict(drag=dict(cd=0.25, area=0.031416, min_speed=1.0), angular_damping=0.05)
    mf = dn.Model.load(O.write_model(tmp_path / "rho.dnmodel", BODY, [dict(SPHERE.declaration(), fluid=fluid)],
                                     [dict(object="sphere0", with_="floor", law="soft",
                                           rolling=dict(deceleration=1.5, height=0.12, eps=0.01), **PAIR)], option={"density": 1.2}))
    assert mf.object("sphere0")["fluid"] == dict(fluid, rho=1.2) and mf.object("sphere0")["floor_pair"]["rolling"] == (1.5, 0.12, 0.01)
    with pytest.raises(AssertionError, match="need the medium's density"):
        dn.Model.load(O.write_model(tmp_path / "norho.dnmodel", BODY, [dict(SPHERE.declaration(), fluid=fluid)], []))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_engine_tables_read_back(tmp_path):
    """Data reads the engine's object tables back against the model file: equal passes; the file changed after the load, a constant
    changed on the device and a Data used with another model are refused"""
    import diffneusim as dn
    p = O.write_model(tmp_path / "sphere.dnmodel", BODY, [SPHERE], [dict(object="sphere0", with_="floor", law="soft", **PAIR)])
    m = dn.Model.load(p)
    d = dn.Data(m, n=2)
    dn.api._check_object_tables(m, d)
    d.object_pk[0, 6] += 1e-12   # the object's friction on the device
    with pytest.raises(AssertionError, match="read back from the device"):
        dn.api._check_object_tables(m, d)
    q = json.loads(p.read_text())
    q["object_pairs"][0]["friction"] = 0.5
    p.write_bytes(json.dumps(q).encode())
    with pytest.raises(AssertionError, match="file changed after Model.load"):
        dn.Data(m, n=2)
    m2 = dn.Model.load(O.write_model(tmp_path / "sphere2.dnmodel", BODY, [SPHERE], [dict(object="sphere0", with_="floor", law="soft")]))
    d2 = dn.Data(m2, n=2)
    with pytest.raises(AssertionError, match="another model's objects"):
        dn.step(m, d2, torch.zeros(2, m.nmus, device="cuda"))
    with pytest.raises(AssertionError, match="another model's objects"):
        dn.Tape(m, d2, horizon=2)
