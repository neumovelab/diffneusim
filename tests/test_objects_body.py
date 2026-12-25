"""A sphere against the body, docs/free-objects.md: the CPU reference (core/soft/x14/law14.h object_body_contacts,
build_island and substep_with_objects, through soft14_capi) against MuJoCo 3.16.0 on the expanded M356C model with the object added.
CPU only.

    python -m pytest tests/test_objects_body.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)

MuJoCo's model: tests/data/d16_expanded_a944653edd642082_mmfloor.xml (the law's source, its 155 body-floor pairs) with the object
appended (a free body, its frame at its centre of mass), its floor pair and one pair per body geom (the object geom 1), all with the
object's pair parameters. The law's q maps to the expanded qpos (a coupled hinge = coef q[master]), the expanded qvel is
G v, and MuJoCo's body and limit invweights are overwritten with the law's before mj_forward, so the rows' inputs
agree; the object's own invweight0 is MuJoCo's (checked to be 1 / m).
Placements: the standing pose with the hinges perturbed, random velocities, the object put along a random direction from a body geom's
centre at a signed distance from it (MuJoCo's mj_geomDistance, bisection) from 4 mm of penetration to 1.5 mm of clearance (the
pair's margin is 2 mm), half against capsules and half against ellipsoids.
Checked: the object-body contacts (dist, pos, frame: capsules to rounding, ellipsoids to MuJoCo's convex path's tolerance), the
island's rows (J through G, aref, D), the joint solve's optimality, that pairs out of reach leave the stage-2 path bit for bit, and
Model.load's pairs=.
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.objects import Object, layout  # noqa: E402

mujoco = pytest.importorskip("mujoco")
XML = ROOT / "tests" / "data" / "d16_expanded_a944653edd642082_mmfloor.xml"
SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
PAIR = dict(condim=3, friction=0.7, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.002, gap=0.0)
NPLACE = 40


@pytest.fixture(scope="module")
def setup():
    return build()


def build():
    s = Soft14()
    L = s.L
    assert L["source"]["expanded_xml"] == XML.name, "the test's expanded model is the law's source"
    lay = layout([SPHERE], s.nq, s.nv, {"sphere0": PAIR}, {"sphere0": "all"}, L)
    s.set_objects(lay)
    m = mujoco.MjModel.from_xml_string(mj_xml(L, lay[0]["body_geoms"]))
    for i in range(1, s.nb):   # the rows' inputs: the law's invweights (the object's own stays MuJoCo's)
        m.body_invweight0[i] = L["body_invweight0"][i]
    for lim in L["limits"]:
        m.dof_invweight0[m.jnt_dofadr[lim["joint"]]] = lim["diagA"]
    return s, L, lay, m, G_of(L, m)


def pair_fields(condim, friction, solref, solimp, margin, gap):
    return (f'condim="{condim}" friction="{" ".join(repr(float(v)) for v in friction)}" solref="{solref[0]!r} {solref[1]!r}" '
            f'solimp="{" ".join(repr(float(v)) for v in solimp)}" margin="{margin!r}" gap="{gap!r}"')


def mj_xml(L, body_geoms):
    """the expanded model with the law's pairs (its contact variant's parameters), the object, its floor pair and its object-body pairs,
    and the law's options"""
    x = XML.read_text()
    o = L["opt"]
    c = PAIR
    fields = pair_fields(c["condim"], (c["friction"], c["friction"], 0.005, 0.0001, 0.0001), c["solref"], c["solimp"], c["margin"], c["gap"])
    a, b = x.index("<contact>") + len("<contact>"), x.index("</contact>")
    assert x[a:b].count("<pair") == len(L["pairs"])
    gn = [g["name"] for g in L["geoms"]]
    x = x[:a] + "\n" + "".join(f'<pair geom1="{gn[p["g1"]]}" geom2="{gn[p["g2"]]}" '
                               f'{pair_fields(p["condim"], p["friction"], p["solref"], p["solimp"], p["margin"], p["gap"])}/>\n'
                               for p in L["pairs"]) + x[b:]
    obj_xml = (f'<body name="sphere0"><freejoint name="sphere0"/><inertial pos="0 0 0" mass="{SPHERE.mass!r}" '
            f'diaginertia="{SPHERE.inertia[0]!r} {SPHERE.inertia[1]!r} {SPHERE.inertia[2]!r}"/>'
            f'<geom name="sphere0" type="sphere" size="{SPHERE.size[0]!r}" contype="0" conaffinity="0"/></body>\n')
    floor = next(g["name"] for g in L["geoms"] if g["type"] == 0)
    pairs = f'<pair geom1="{floor}" geom2="sphere0" {fields}/>\n' + "".join(
        f'<pair geom1="sphere0" geom2="{L["geoms"][g]["name"]}" {fields}/>\n' for g in body_geoms)
    assert x.count("</worldbody>") == 1 and x.count("</contact>") == 1
    x = x.replace("</worldbody>", obj_xml + "</worldbody>").replace("</contact>", pairs + "</contact>")
    head = x.index("<option")
    end = x.index(">", head)
    x = x[:head] + (f'<option timestep="{o["timestep"]!r}" iterations="{o["iterations"]}" ls_iterations="{o["ls_iterations"]}" '
                    f'tolerance="{o["tolerance"]!r}" ls_tolerance="{o["ls_tolerance"]!r}" impratio="{o["impratio"]!r}" cone="pyramidal" '
                    f'solver="Newton" integrator="Euler" jacobian="dense" '
                    f'gravity="{o["gravity"][0]!r} {o["gravity"][1]!r} {o["gravity"][2]!r}"') + x[end:]
    return x


def G_of(L, m):
    """the expanded qvel from the law's (G [nv_full, nv] for the body, the object's 6 dofs by identity)"""
    B = L["bodies"]
    dadr = {b["qadr"]: b["dadr"] for b in B[1:]}
    G = np.zeros((m.nv, L["nv"] + 6))
    for j, qm in enumerate(L["qmap"]):
        a = m.jnt_dofadr[j]
        assert m.jnt_qposadr[j] == qm["qadr_full"], "the qmap lists the expanded model's joints in order"
        if qm["jtype"] == "free":
            G[a:a + 6, dadr.get(qm["qadr"], 0):dadr.get(qm["qadr"], 0) + 6] = np.eye(6)
        elif qm["jtype"] == "ball":
            G[a:a + 3, dadr[qm["qadr"]]:dadr[qm["qadr"]] + 3] = np.eye(3)
        elif qm["master_qadr"] >= 0:
            G[a, dadr[qm["master_qadr"]]] = qm["coef"]
        else:
            G[a, dadr[qm["qadr"]]] = 1.0
    jb = m.njnt - 1   # the object's free joint, last
    G[m.jnt_dofadr[jb]:m.jnt_dofadr[jb] + 6, L["nv"]:] = np.eye(6)
    return G


def to_full(L, m, q):
    qf = np.zeros(m.nq)
    for qm in L["qmap"]:
        a = qm["qadr_full"]
        if qm["jtype"] == "free":
            qf[a:a + 7] = q[qm["qadr"]:qm["qadr"] + 7]
        elif qm["jtype"] == "ball":
            qf[a:a + 4] = q[qm["qadr"]:qm["qadr"] + 4]
        elif qm["master_qadr"] >= 0:
            qf[a] = qm["coef"] * q[qm["master_qadr"]]
        else:
            qf[a] = q[qm["qadr"]]
    qf[m.nq - 7:] = q[L["nq"]:]
    return qf


def standing(L):
    from diffneusim.model import body_path   # the body file's keyframe, without loading a model (a caller may hold one with options)
    p = body_path("M356C-SRC")
    q = np.loadtxt(p.with_name(p.stem + "_qk.txt"))
    assert q.shape == (L["nq"],)
    return q


def placements(s, L, m, G):
    """NPLACE states (q, v) [nq + 7], [nv + 6] with the object near a body geom, and the geom's type"""
    rng = np.random.default_rng(20261204)
    d = mujoco.MjData(m)
    q0 = standing(L)
    gid_obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sphere0")
    body = [i for i, g in enumerate(L["geoms"]) if g["body"] > 0]
    caps = [i for i in body if L["geoms"][i]["type"] == 3]
    ells = [i for i in body if L["geoms"][i]["type"] == 4]
    body_mj = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, L["geoms"][i]["name"]) for i in body]
    out = []
    while len(out) < NPLACE:
        k = len(out)
        q = np.r_[q0, np.zeros(7)]
        for b in L["bodies"][1:]:
            if b["jtype"] == "hinge" and b.get("master_dadr", -1) < 0:
                q[b["qadr"]] += rng.normal(0.0, 0.15)
        a = rng.standard_normal(4)
        q[L["nq"] + 3:] = a / np.linalg.norm(a)
        v = np.r_[rng.normal(0.0, 0.5, L["nv"]), rng.normal(0.0, 2.0, 3), rng.normal(0.0, 10.0, 3)]
        gi = int(rng.choice(caps if k % 2 == 0 else ells))
        gm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, L["geoms"][gi]["name"])
        u = rng.standard_normal(3)
        u /= np.linalg.norm(u)
        target = rng.uniform(-0.004, 0.0015)
        d.qpos[:] = to_full(L, m, q)
        mujoco.mj_kinematics(m, d)
        c = d.geom_xpos[gm].copy()

        def dist(t):
            d.qpos[m.nq - 7:m.nq - 4] = c + t * u
            mujoco.mj_kinematics(m, d)
            return mujoco.mj_geomDistance(m, d, gid_obj, gm, 1.0, None)
        lo, hi = 0.0, 0.6
        assert dist(hi) > target
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dist(mid) < target else (lo, mid)
        dist(hi)
        if min(mujoco.mj_geomDistance(m, d, gid_obj, g, 1.0, None) for g in body_mj) < -0.005:
            continue   # deeper into another geom than the range drawn (sphere_ellipsoid refuses a centre inside an ellipsoid)
        q[L["nq"]:L["nq"] + 3] = c + hi * u
        out.append((q, v, int(L["geoms"][gi]["type"])))
    return out


def mj_rows(m, L, G, q, v):
    d = mujoco.MjData(m)
    d.qpos[:] = to_full(L, m, q)
    d.qvel[:] = G @ v
    mujoco.mj_forward(m, d)
    return d


def test_object_invweight_is_inverse_mass(setup):
    s, L, lay, m, G = setup
    b = m.nbody - 1
    assert abs(m.body_invweight0[b, 0] * SPHERE.mass - 1.0) < 1e-12, m.body_invweight0[b]


def island_order(d, L, law_of, gid_obj, body_geoms):
    """MuJoCo's rows in the island's order. MuJoCo's compiler sorts the pairs by their bodies, so the object's fall among the body's;
    the island keeps the body's rows (its limits, then its contacts in the law's pair order), then the object's floor rows, then its
    object-body rows in the order of its pairs"""
    pid = {(int(p["g1"]), int(p["g2"])): k for k, p in enumerate(L["pairs"])}
    gpos = {g: i for i, g in enumerate(body_geoms)}

    def ckey(k):
        g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
        if g1 == gid_obj:
            return (2, gpos[law_of[g2]], k)
        if g2 == gid_obj:
            return (1, 0, k)
        return (0, pid[(law_of[g1], law_of[g2])], k)
    rank = {k: r for r, k in enumerate(sorted(range(d.ncon), key=ckey))}
    contact = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL) | (d.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    assert not ((d.efc_type != mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT) & ~contact).any(), "limit and contact rows only"
    perm = sorted(range(d.nefc), key=lambda r: (1, rank[int(d.efc_id[r])], r) if contact[r] else (0, 0, r))
    return perm, sorted(range(d.ncon), key=ckey)


def test_contacts_and_rows_against_mujoco(setup):
    s, L, lay, m, G = setup
    gid_obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sphere0")
    law_of = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g["name"]): i for i, g in enumerate(L["geoms"])}
    bg = lay[0]["body_geoms"]
    worst = {3: np.zeros(3), 4: np.zeros(3)}
    rows_err, rows_ell = np.zeros(3), np.zeros(3)
    ncon = {3: 0, 4: 0}
    for q, v, gt in placements(s, L, m, G):
        isl = s.island(q, v)
        d = mj_rows(m, L, G, q, v)
        perm, corder = island_order(d, L, law_of, gid_obj, bg)
        mjc = [k for k in corder if d.contact[k].geom1 == gid_obj]   # the object's floor pair has the floor as geom 1
        c = isl["con"]
        assert [law_of[int(d.contact[k].geom2)] for k in mjc] == list(c["geom"]), \
            ("the object-body contacts differ", [law_of[int(d.contact[k].geom2)] for k in mjc], list(c["geom"]))
        assert len(mjc) > 0 or isl["n"] == s.nv
        for i, k in enumerate(mjc):
            ct = d.contact[k]
            t = L["geoms"][int(c["geom"][i])]["type"]
            ncon[t] += 1
            e = np.array([abs(c["dist"][i] - ct.dist), np.abs(c["pos"][i] - ct.pos).max(), np.abs(c["frame"][i].ravel() - ct.frame).max()])
            worst[t] = np.maximum(worst[t], e)
        assert d.nefc == len(isl["aref"]), ("nefc", d.nefc, len(isl["aref"]))
        if not mjc:
            continue
        Jm = (d.efc_J.reshape(d.nefc, m.nv) @ G)[perm]
        assert isl["n"] == s.nv + 6
        rel = lambda a, b: float(np.abs(a - b).max() / max(1.0, np.abs(b).max()))  # noqa: E731
        e = np.array([rel(isl["J"], Jm), rel(isl["aref"], d.efc_aref[perm]), rel(isl["D"], d.efc_D[perm])])
        if all(L["geoms"][int(g)]["type"] == 3 for g in c["geom"]):
            rows_err = np.maximum(rows_err, e)
        else:
            rows_ell = np.maximum(rows_ell, e)
    print(f"\nobject-body contacts: {ncon[3]} on capsules, {ncon[4]} on ellipsoids; worst (dist, pos, frame) capsules {worst[3]}, "
          f"ellipsoids {worst[4]}; the islands' rows (J, aref, D) capsules only {rows_err}, with an ellipsoid {rows_ell}")
    assert ncon[3] >= 10 and ncon[4] >= 10, ncon
    assert (worst[3] < 1e-12).all(), worst[3]
    tol = m.opt.ccd_tolerance
    assert worst[4][0] < 10 * tol and worst[4][1] < SPHERE.size[0] * 1e-4 + 10 * tol and worst[4][2] < 1e-4, worst[4]
    assert (rows_err < 1e-10).all(), rows_err
    assert (rows_ell < 1e-3).all(), rows_ell   # through the ellipsoid contacts' pos and frame (MuJoCo's convex path)


def test_joint_solve(setup):
    """the coupled substep's qacc is the joint problem's optimum: M (a - a_smooth) = J' f with f = -D (J a - aref) on the active rows
    (pyramidal and limit rows: J a < aref), and the warm start it leaves is that qacc. The law's Newton cap (6) may end a coupled
    solve before its stopping test, as it may the body's; this check solves to convergence (a cap of 100)"""
    s0, L, lay, m, G = setup
    s = Soft14(iterations=100)
    s.set_objects(lay)
    h = L["opt"]["timestep"]
    worst, ncoupled = 0.0, 0
    for q, v, gt in placements(s, L, m, G):
        isl = s.island(q, v)
        if isl["n"] == s.nv:
            continue
        ncoupled += 1
        w = np.zeros_like(v)
        q1, v1, w1, st = s.substep(q, v, w)
        assert st[5] == 0, "the Newton solve ran out of iterations"
        a = (v1 - v) / h
        assert np.abs(w1 - a).max() < 1e-9 * max(1.0, np.abs(a).max())
        sm = s.smooth(q[:L["nq"]], v[:L["nv"]])
        n = isl["n"]
        M = np.zeros((n, n))
        M[:s.nv, :s.nv] = sm["M"]
        M[s.nv:s.nv + 3, s.nv:s.nv + 3] = np.eye(3) * SPHERE.mass
        M[s.nv + 3:, s.nv + 3:] = np.diag(SPHERE.inertia)
        om = v[s.nv + 3:]
        Iw = np.array(SPHERE.inertia) * om
        a_s = np.r_[sm["qacc_smooth"], [0.0, 0.0, -9.81], -np.cross(om, Iw) / np.array(SPHERE.inertia)]
        jar = isl["J"] @ a - isl["aref"]
        f = np.where(jar < 0, -isl["D"] * jar, 0.0)
        r = M @ (a - a_s) - isl["J"].T @ f
        scale = max(1.0, np.abs(M @ a_s).max(), np.abs(isl["J"].T @ f).max())
        worst = max(worst, float(np.abs(r).max() / scale))
    print(f"\njoint solves: {ncoupled} coupled substeps, worst optimality residual {worst:.2e} (relative)")
    assert ncoupled >= 20
    assert worst < 1e-8, worst


def test_out_of_reach_is_stage2_bitwise(setup):
    """with every pair listed but the object out of reach, the substep is the stage-2 one (body, then the object on its own) bit for bit"""
    s, L, lay, m, G = setup
    s2 = Soft14()
    s2.set_objects(layout([SPHERE], s.nq, s.nv, {"sphere0": PAIR}))
    q = np.r_[standing(L), [0.5, 1.5, 0.3, 1.0, 0.0, 0.0, 0.0]]
    rng = np.random.default_rng(1)
    v = np.r_[rng.normal(0.0, 0.5, L["nv"]), [1.0, 0.0, -2.0, 0.0, 5.0, 0.0]]
    w = np.zeros_like(v)
    a, b = (q, v, w), (q, v, w)
    for _ in range(50):
        a = s.substep(*a)[:3]
        b = s2.substep(*b)[:3]
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def floor_and(with_, params=None):
    """the object's floor pair and its pair with `with_` ("body" or names), both soft with PAIR's parameters (or params)"""
    c = dict(law="soft", **(params or PAIR))
    return [dict(object="sphere0", with_="floor", **c), dict(object="sphere0", with_=with_, **c)]


def test_pairs_through_model_load(tmp_path):
    """object_pairs in the model file: "body", body names (all their geoms) and geom names resolve to the law's geom indices; the
    scene records them and a scene without them keeps its hash; misuse is refused"""
    import diffneusim as dn
    from diffneusim.objects import scene, write_model
    floor = [dict(object="sphere0", with_="floor", law="soft", **PAIR)]
    m0 = dn.Model.load(write_model(tmp_path / "m0.dnmodel", "M356C-SRC", [SPHERE], floor))
    m1 = dn.Model.load(write_model(tmp_path / "m1.dnmodel", "M356C-SRC", [SPHERE], floor_and("body")))
    bg = m1.object("sphere0")["body_geoms"]
    assert len(bg) == 87 and m0.object("sphere0")["body_geoms"] == []
    assert "pairs" not in m0.scene and m1.scene["pairs"] == {"sphere0": bg} and m0.scene_hash != m1.scene_hash
    assert m0.scene_hash == scene([SPHERE], {"sphere0": m0.object("sphere0")["contact"]})[1]
    m2 = dn.Model.load(write_model(tmp_path / "m2.dnmodel", "M356C-SRC", [SPHERE], floor_and(["calcn_r", "toes_r"])))
    import json
    law = json.loads(m2.law_path.read_text())
    want = [i for i, g in enumerate(law["geoms"]) if law["bodies"][g["body"]]["name"] in ("calcn_r", "toes_r")]
    assert sorted(m2.object("sphere0")["body_geoms"]) == want and want
    g = law["geoms"][want[0]]["name"]
    assert dn.Model.load(write_model(tmp_path / "m3.dnmodel", "M356C-SRC", [SPHERE], floor_and([g]))).object("sphere0")["body_geoms"] == [want[0]]
    bad = [("neither a body geom nor a body", [SPHERE], floor_and(["no_such"])),
           ("take one parameter set", [SPHERE], floor_and(["calcn_r"]) + [dict(object="sphere0", with_=["toes_r"], law="soft",
                                                                                **{**PAIR, "friction": 0.5})]),
           ("the contacts of a box are not implemented yet", [Object.box("box", half=(0.1, 0.1, 0.1), mass=1.0)],
            [dict(object="box", with_="floor", law="soft")]),
           ("not one of the model's objects", [SPHERE], [dict(object="cube", with_="body", law="soft")]),
           ("paired twice", [SPHERE], floor_and("body") + [dict(object="sphere0", with_=["toes_r"], law="soft", **PAIR)])]
    for i, (msg, objs, pairs) in enumerate(bad):
        with pytest.raises(AssertionError, match=msg):
            dn.Model.load(write_model(tmp_path / f"bad{i}.dnmodel", "M356C-SRC", objs, pairs))
    # an object's body pairs may differ from its floor pair, and need none (its parameters per pair: the engine's body-pair block)
    m4 = dn.Model.load(write_model(tmp_path / "m4.dnmodel", "M356C-SRC", [SPHERE],
                                   floor_and("body", {**PAIR, "friction": 0.5})[:1] + floor_and("body")[1:]))
    assert m4.object("sphere0")["floor_pair"]["friction"] == 0.5 and m4.object("sphere0")["body_pairs"][0]["friction"] == PAIR["friction"]
    dn.Model.load(write_model(tmp_path / "m5.dnmodel", "M356C-SRC", [SPHERE], [dict(object="sphere0", with_="body", law="soft", **PAIR)]))
    with pytest.raises(AssertionError, match="declared in the model file"):
        dn.Model.load("M356C-SRC", objects=[SPHERE])
