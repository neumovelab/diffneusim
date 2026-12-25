"""Object pairs per pair, the elliptic cone and the impact phase in the CPU reference (docs/free-objects.md: core/soft/newton.h, core/soft/x14/law14.h). CPU only, float64.
  - the elliptic cone (MuJoCo 3.16.0's: its zones, cone Hessian, line search and R) on a sphere's floor pair against MuJoCo 3.16.0 over
    500 substeps: drops, a throw, a roll-in, rest and twelve oblique impacts, at MuJoCo's default soft parameters and at
    the impact law's soft-law parameters (direct solref and solreffriction)
  - the object's elliptic rows against the body (J, aref, D, the cone's mu) against MuJoCo 3.16.0's, on tests/test_objects_body.py's
    placements
  - two spheres touching each other but not the body are their own island (MuJoCo's), against MuJoCo 3.16.0 with both on the floor
  - the impact phase: a contact closing faster than its threshold fires; the impulse (the exact Coulomb impulse: projected
    Gauss-Seidel, the tangential impulse projected radially onto the disk |p_t| <= mu p_n) leaves the normal at exactly -e times its
    approach speed (against the floor, and against a foot that yields through the body's mass matrix), slides with |p_t| = mu p_n
    exactly when it slips, sticks (no slip after) when friction holds; slower contacts do not fire; a fired contact leaves the
    substep's soft solve, and the substep is the impulse then the substep without that contact, to rounding. Against the floor (an
    isotropic tangential inverse inertia) the sliding impulse opposes the slip exactly (Coulomb's maximal dissipation); against a
    yielding foot the radial projection's fixed point can point a few degrees off the slip (reported)

    python -m pytest tests/test_objects_impact.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)
"""
import math
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import diffneusim.options as dno  # noqa: E402
from diffneusim.model import body_info  # noqa: E402

dno.set(D16_BODY=body_info("M356C-SRC")["tag"])
from diffneusim.engine.soft14 import Soft14  # noqa: E402
from diffneusim.objects import Object, from_model, layout_model  # noqa: E402

mujoco = pytest.importorskip("mujoco")
NSTEP = 500
SPHERE = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
# the impact law's soft law in MuJoCo's direct form at round values (kn 10000, bn 1000, bf 350; solimp MuJoCo's default) and round impact
# values (restitution 0.6, friction 0.7, threshold 0.5 m/s)
IMPACT_SOFT = dict(friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0])
IMPACT = dict(law="impact", impact=dict(speed=0.5, restitution=0.6, friction=0.7), **IMPACT_SOFT)
ELL = {"default": dict(law="soft", cone="elliptic"), "impact_soft": dict(law="soft", cone="elliptic", **IMPACT_SOFT),
       "stiff": dict(law="soft", cone="elliptic", friction=0.7, solref=[0.004, 1.0], solreffriction=[0.004, 1.0])}
CASES = {"drop": ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
         "throw": ((0.0, 0.0, 0.3), (5.0, 0.0, 2.0), (0.0, -30.0, 0.0)),
         "roll_in": ((0.0, 0.0, 0.1), (4.0, 1.0, 0.0), (0.0, 50.0, 0.0)),
         "rest": ((0.0, 0.0, 0.1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))}
for s_, ang, spin in [(s, a, w) for s in (5.0, 15.0) for a in (20, 45) for w in (-20.0, 0.0, 20.0)]:   # twelve oblique impacts
    r = math.radians(ang)
    CASES[f"oblique_{s_:.0f}_{ang}_{spin:+.0f}"] = ((0.0, 0.0, 0.111), (s_ * math.cos(r), 0.0, -s_ * math.sin(r)), (0.0, spin, 0.0))


@pytest.fixture(scope="module")
def soft():
    return Soft14()


def lay(s, objs, pairs):
    """the layout of a model file's object blocks (objects.from_model, layout_model): (layout, object_object)"""
    jm = {"objects": [o.declaration() for o in objs],
          "object_pairs": [{("with" if k == "with_" else k): v for k, v in p.items()} for p in pairs]}
    o, fluid, pp = from_model(jm, s.L)
    assert not fluid
    return layout_model(o, pp, s.nq, s.nv, s.L)


def mj_xml(s, spheres, pair_xml, cone="elliptic"):
    o = s.L["opt"]
    g = next(g for g in s.L["geoms"] if g["type"] == 0)
    bodies = "".join(
        f'<body name="{n}"><freejoint/><inertial pos="0 0 0" mass="{b.mass!r}" diaginertia="{b.inertia[0]!r} {b.inertia[1]!r} {b.inertia[2]!r}"/>'
        f'<geom name="{n}" type="sphere" size="{b.size[0]!r}" contype="0" conaffinity="0" mass="0"/></body>' for n, b in spheres)
    return f"""<mujoco>
  <option timestep="{o['timestep']!r}" integrator="Euler" solver="Newton" cone="{cone}" impratio="{o['impratio']!r}"
          iterations="{o['iterations']}" ls_iterations="{o['ls_iterations']}" tolerance="{o['tolerance']!r}" ls_tolerance="{o['ls_tolerance']!r}"
          gravity="{o['gravity'][0]!r} {o['gravity'][1]!r} {o['gravity'][2]!r}"><flag eulerdamp="disable"/></option>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" pos="{g['pos'][0]!r} {g['pos'][1]!r} {g['pos'][2]!r}"
          quat="{g['quat'][0]!r} {g['quat'][1]!r} {g['quat'][2]!r} {g['quat'][3]!r}" contype="0" conaffinity="0"/>
    {bodies}
  </worldbody>
  <contact>{pair_xml}</contact>
</mujoco>"""


def pair_xml(g1, g2, p):
    """a <pair> with an object pair's fields (from_model's defaults: MuJoCo's)"""
    sr, si = p.get("solref", [0.02, 1.0]), p.get("solimp", [0.9, 0.95, 0.001, 0.5, 2.0])
    f = p.get("friction", 1.0)
    srf = p.get("solreffriction")
    return (f'<pair geom1="{g1}" geom2="{g2}" condim="{p.get("condim", 3)}" friction="{f!r} {f!r} 0.005 0.0001 0.0001" '
            f'solref="{sr[0]!r} {sr[1]!r}" solimp="{" ".join(repr(float(x)) for x in si)}" margin="{p.get("margin", 0.0)!r}" '
            f'gap="{p.get("gap", 0.0)!r}"' + (f' solreffriction="{srf[0]!r} {srf[1]!r}"' if srf else "") + "/>")


def standing(s):
    return np.loadtxt(ROOT / "diffneusim" / "models" / (pathlib.Path(body_info("M356C-SRC")["model"]).stem + "_qk.txt"))


@pytest.mark.parametrize("pset", sorted(ELL))
@pytest.mark.parametrize("case", sorted(CASES))
def test_elliptic_floor_against_mujoco(soft, pset, case):
    """the object on an elliptic floor pair over 500 substeps against MuJoCo 3.16.0 (cone elliptic), beside the M356C body"""
    p = dict(object="sphere0", with_="floor", **ELL[pset])
    L, oo = lay(soft, [SPHERE], [p])
    soft.set_objects(L, oo)
    p0, v0, w0 = CASES[case]
    q = np.r_[standing(soft), p0, 1.0, 0.0, 0.0, 0.0]
    v = np.r_[np.zeros(soft.nv), v0, w0]
    w = np.zeros(soft.nv + 6)
    mm = mujoco.MjModel.from_xml_string(mj_xml(soft, [("sphere0", SPHERE)], pair_xml("floor", "sphere0", ELL[pset])))
    md = mujoco.MjData(mm)
    md.qpos[:], md.qvel[:] = q[soft.nq:], v[soft.nv:]
    worst, touched = 0.0, 0
    for _ in range(NSTEP):
        q, v, w, _ = soft.substep(q, v, w)
        mujoco.mj_step(mm, md)
        touched += md.ncon > 0
        worst = max(worst, np.abs(q[soft.nq:] - md.qpos).max() / max(1.0, np.abs(md.qpos).max()),
                    np.abs(v[soft.nv:] - md.qvel).max() / max(1.0, np.abs(md.qvel).max()))
    print(f"{pset:8s} {case:20s}: {touched} substeps in contact, max relative difference to MuJoCo 3.16.0 {worst:.2e}")
    assert touched > 0, "the case never touched the floor"
    assert worst < 1e-9, worst


def test_elliptic_rows_against_the_body(soft):
    """the object's rows with an elliptic pair against the body's geoms (and its elliptic floor pair) against MuJoCo 3.16.0's efc rows
    of the same contacts (J through G, aref, D, the regularized cone's mu), on tests/test_objects_body.py's placements"""
    import test_objects_body as TB
    s, L, _, m0, G = TB.build()
    pe = dict(law="soft", cone="elliptic", **{k: v for k, v in TB.PAIR.items()}, solreffriction=[-1.0, -400.0])
    lay_, oo = lay(s, [SPHERE], [dict(object="sphere0", with_="floor", **pe), dict(object="sphere0", with_="body", **pe)])
    s.set_objects(lay_, oo)
    x = TB.mj_xml(L, lay_[0]["body_geoms"]).replace('cone="pyramidal"', 'cone="elliptic"')
    x = re.sub(r'(<pair geom1="[^"]*" geom2="sphere0" [^/]*)/>', r'\1 solreffriction="-1.0 -400.0"/>', x)
    x = re.sub(r'(<pair geom1="sphere0" [^/]*)/>', r'\1 solreffriction="-1.0 -400.0"/>', x)
    m = mujoco.MjModel.from_xml_string(x)
    for i in range(1, s.nb):
        m.body_invweight0[i] = L["body_invweight0"][i]
    for lim in L["limits"]:
        m.dof_invweight0[m.jnt_dofadr[lim["joint"]]] = lim["diagA"]
    gid_obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sphere0")
    law_of = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g["name"]): i for i, g in enumerate(L["geoms"])}
    bg = lay_[0]["body_geoms"]
    worst = {"capsules": np.zeros(4), "an ellipsoid": np.zeros(4)}
    ncone = 0
    for q, v, _ in TB.placements(s, L, m, G):
        isl = s.island(q, v)
        d = TB.mj_rows(m, L, G, q, v)
        mine = [k for k in range(d.ncon) if gid_obj in (d.contact[k].geom1, d.contact[k].geom2)]
        mine.sort(key=lambda k: (0, 0) if d.contact[k].geom2 == gid_obj else (1, bg.index(law_of[int(d.contact[k].geom2)])))
        ell = mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC
        rows = [r for k in mine for r in range(d.nefc) if int(d.efc_id[r]) == k and d.efc_type[r] == ell]   # (a limit row's id is its joint's)
        nb = isl["nefc_body"]
        if not mine or isl["n"] == s.nv:
            continue
        Jm = d.efc_J.reshape(d.nefc, m.nv)[rows] @ G
        rel = lambda a, b: float(np.abs(a - b).max() / max(1.0, np.abs(b).max()))  # noqa: E731
        assert len(isl["aref"]) - nb == len(rows), (len(isl["aref"]) - nb, len(rows))
        mus = [d.contact[k].mu for k in mine]
        kind = "capsules" if all(L["geoms"][int(g)]["type"] == 3 for g in isl["con"]["geom"]) else "an ellipsoid"
        worst[kind] = np.maximum(worst[kind], [rel(isl["J"][nb:], Jm), rel(isl["aref"][nb:], d.efc_aref[rows]),
                                               rel(isl["D"][nb:], d.efc_D[rows]), rel(np.array(isl["cones"]["mu"]), np.array(mus))])
        ncone += len(mine)
    print(f"\nelliptic object contacts {ncone}: the rows' worst (J, aref, D, mu) relative to MuJoCo 3.16.0: {worst}")
    assert ncone >= 20
    assert (worst["capsules"] < 1e-10).all(), worst
    assert (worst["an ellipsoid"] < 1e-3).all(), worst   # through the ellipsoid contacts' pos and frame (MuJoCo's convex path)


TWO = {"head_on": ((1.0, 2.0, 0.111, 1.6, 2.0, 0.111), (3.0, 0.0, 0.0, 0.0, 27.0, 0.0, -1.0, 0.0, 0.0, 0.0, -9.0, 0.0)),
       "glancing": ((1.0, 2.0, 0.111, 1.6, 2.12, 0.111), (3.0, 0.0, 0.0, 0.0, 27.0, 0.0, -1.0, 0.0, 0.0, 0.0, -9.0, 0.0)),
       "touching": ((1.0, 2.0, 0.1, 1.219, 2.0, 0.1), (0.5, 0.0, 0.0, 0.0, 4.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))}


@pytest.mark.parametrize("case", sorted(TWO))
def test_two_spheres_are_their_own_island(soft, case):
    """two spheres on the floor rolling into each other (elliptic floor pairs and an elliptic sphere-sphere pair), the body out of reach:
    their own island, against MuJoCo 3.16.0 over 500 substeps; the body's bits are those without the spheres"""
    b2 = Object.sphere("sphere1", radius=0.1, mass=1.0, inertia="shell")
    pe = ELL["default"]   # (MuJoCo's default soft parameters: contacts of several substeps; the impact phase's damping ends one in about one)
    L, oo = lay(soft, [SPHERE, b2], [dict(object="sphere0", with_="floor", **pe), dict(object="sphere1", with_="floor", **pe),
                                    dict(object="sphere0", with_="sphere1", **pe)])
    assert oo and oo[0][:2] == (0, 1)
    soft.set_objects(L, oo)
    p0, v0 = TWO[case]
    q = np.r_[standing(soft), p0[:3], 1.0, 0.0, 0.0, 0.0, p0[3:], 1.0, 0.0, 0.0, 0.0]
    v = np.r_[np.zeros(soft.nv), v0]
    w = np.zeros(soft.nv + 12)
    x = mj_xml(soft, [("sphere0", SPHERE), ("sphere1", b2)], pair_xml("floor", "sphere0", pe) + pair_xml("floor", "sphere1", pe) + pair_xml("sphere0", "sphere1", pe))
    mm = mujoco.MjModel.from_xml_string(x)
    md = mujoco.MjData(mm)
    md.qpos[:], md.qvel[:] = q[soft.nq:], v[soft.nv:]
    plain = Soft14()
    qb, vb, wb = q[:soft.nq].copy(), v[:soft.nv].copy(), w[:soft.nv].copy()
    worst, touched = 0.0, 0
    for _ in range(NSTEP):
        q, v, w, _ = soft.substep(q, v, w)
        qb, vb, wb, _ = plain.substep(qb, vb, wb)
        mujoco.mj_step(mm, md)
        touched += any({md.contact[k].geom1, md.contact[k].geom2} == {1, 2} for k in range(md.ncon))
        worst = max(worst, np.abs(q[soft.nq:] - md.qpos).max() / max(1.0, np.abs(md.qpos).max()),
                    np.abs(v[soft.nv:] - md.qvel).max() / max(1.0, np.abs(md.qvel).max()))
        assert np.array_equal(q[:soft.nq], qb) and np.array_equal(v[:soft.nv], vb), "the body's bits changed"
    print(f"\ntwo spheres ({case}): {touched} substeps with the sphere-sphere contact; max relative difference to MuJoCo 3.16.0 {worst:.2e}")
    assert touched >= 3 and worst < 1e-9, (touched, worst)


def impact_sphere(soft, pair, p0, v0, w0):
    L, oo = lay(soft, [SPHERE], [dict(object="sphere0", with_="floor", **pair)])
    soft.set_objects(L, oo)
    q = np.r_[standing(soft), p0, 1.0, 0.0, 0.0, 0.0]
    v = np.r_[np.zeros(soft.nv), v0, w0]
    return q, v


def test_impact_against_the_floor(soft):
    """the impulse against the floor: restitution exactly e at 5 m/s; a slipping impact (10 m/s along, 1 m/s into the floor) keeps
    sliding with |p_t| = mu p_n; a slow oblique one (1 m/s along, 2 m/s into it) sticks: the contact point (at the touch, the ball's
    lowest point) leaves with no slip; a contact closing at 0.4 m/s (under the 0.5 m/s threshold) does not fire"""
    R, e, mu = SPHERE.size[0], IMPACT["impact"]["restitution"], IMPACT["impact"]["friction"]
    cases = [("vertical", (0.0, 0.0, -5.0), (0.0, 0.0, 0.0)), ("slipping", (10.0, 0.0, -1.0), (0.0, 0.0, 0.0)),
             ("sticking", (1.0, 0.0, -2.0), (0.0, 0.0, 0.0))]
    for name, v0, w0 in cases:
        q, v = impact_sphere(soft, IMPACT, (0.0, 0.0, R - 1e-4), v0, w0)
        v1, nf, sweeps, conv, p = soft.impact(q, v)
        assert nf == 1 and conv, (name, nf, conv)
        vb, wb = v1[soft.nv:soft.nv + 3], v1[soft.nv + 3:]
        assert abs(vb[2] / -v0[2] - e) < 1e-12, (name, vb)
        assert np.array_equal(v1[:soft.nv], v[:soft.nv]), "the body moves with the object's floor impulse"
        slip = vb[0] + np.cross(wb, [0.0, 0.0, -R])[0]   # the contact point's velocity along the floor (at the touch: the lowest point)
        pt = math.hypot(p[1], p[2])
        print(f"{name}: out v {vb}, w {wb}; |p_t| / p_n {pt / p[0]:.12f}, slip after {slip:.3e}, {sweeps} sweeps")
        if name == "slipping":
            assert abs(pt / p[0] - mu) < 1e-12 and slip > 0.1, (pt / p[0], slip)
        if name == "sticking":
            assert pt / p[0] < mu - 1e-3 and abs(slip) < 1e-10, (pt / p[0], slip)
    q, v = impact_sphere(soft, IMPACT, (0.0, 0.0, R - 1e-4), (0.0, 0.0, -0.4), (0.0, 0.0, 0.0))
    assert soft.impact(q, v)[1] == 0, "a contact under the threshold fired"


def test_fired_contact_leaves_the_soft_solve(soft):
    """a substep with a fired floor impact is the impulse and the positions moved by its displacement since the touch (tau dv), then the
    substep without the floor's rows: the object's free flight from the post-impact velocity (gravity only), to rounding; a soft pair
    (law soft) at the same state makes floor rows instead"""
    R = SPHERE.size[0]
    q, v = impact_sphere(soft, IMPACT, (0.0, 0.0, R - 1e-4), (3.0, 0.0, -5.0), (0.0, 10.0, 0.0))
    v1, nf, _, _, _ = soft.impact(q, v)
    assert nf == 1
    tau = soft.last_impact_tau[0]
    assert abs(tau - 1e-4 / 5.0) < 1e-15, tau   # the touch: 0.1 mm into the floor at 5 m/s
    q2, v2, _, _ = soft.substep(q, v, np.zeros_like(v))
    h, g = soft.L["opt"]["timestep"], np.array(soft.L["opt"]["gravity"])
    want_v = v1[soft.nv:soft.nv + 3] + h * g
    assert np.abs(v2[soft.nv:soft.nv + 3] - want_v).max() < 1e-12, (v2[soft.nv:soft.nv + 3], want_v)
    assert np.abs(v2[soft.nv + 3:] - v1[soft.nv + 3:]).max() < 1e-12
    dpos = tau * (v1[soft.nv:soft.nv + 3] - v[soft.nv:soft.nv + 3])
    assert np.abs(q2[soft.nq:soft.nq + 3] - (q[soft.nq:soft.nq + 3] + dpos + h * want_v)).max() < 1e-12
    q, v = impact_sphere(soft, dict(law="soft", cone="elliptic", **IMPACT_SOFT), (0.0, 0.0, R - 1e-4), (3.0, 0.0, -5.0), (0.0, 10.0, 0.0))
    _, v3, _, _ = soft.substep(q, v, np.zeros_like(v))
    assert np.abs(v3[soft.nv + 2] - want_v[2]) > 1.0, "the soft pair made no floor force"


def test_impact_against_a_foot(soft):
    """a sphere driven into a foot geom (the body yielding through its mass matrix) and the floor, impact-law on both pairs: every fired
    contact leaves with its normal relative speed exactly -e times its approach (Signorini with restitution), its tangential impulse
    in the disk |p_t| <= mu p_n, and J_F (v+ - v) = A p (the impulse moved the body and the object as one system), on the placements"""
    import test_objects_body as TB
    s, L, _, m, G = TB.build()
    lay_, oo = lay(s, [SPHERE], [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)])
    s.set_objects(lay_, oo)
    nfired, worst, nstick, nslide, off = 0, 0.0, 0, 0, 0.0
    for q, v, _ in TB.placements(s, L, m, G):
        isl = s.island(q, v)
        if not len(isl["con"]["obj"]):
            continue
        nrm, tan = isl["con"]["frame"][0, 0], isl["con"]["frame"][0, 1]   # the first contact's normal (object to geom) and a tangent
        for drive in (6.0 * nrm + np.array([0.5, -0.3, 0.2]), 3.0 * nrm + 6.0 * tan):   # into the geom, then also along it
            vv = v.copy()
            vv[s.nv:s.nv + 3] = drive
            v1, nf, sweeps, conv, p = s.impact(q, vv)
            assert conv, sweeps
            JF, A = s.last_impact_rows, s.last_impact_A
            nfired += nf
            # each fired contact's round: the velocity before it (the start, then each earlier round's M^-1 J' p added) and after it
            M = np.zeros((len(vv), len(vv)))
            M[:s.nv, :s.nv] = s.smooth(q[:s.nq], vv[:s.nv])["M"]
            M[s.nv:s.nv + 3, s.nv:s.nv + 3] = np.eye(3) * SPHERE.mass
            M[s.nv + 3:, s.nv + 3:] = np.diag(SPHERE.inertia)
            vb, va, vk = {}, {}, vv.copy()
            for r in range(s.last_impact_rounds):
                fr = [f for f in range(nf) if s.last_impact_round[f] == r]
                rows = np.concatenate([JF[3 * f:3 * f + 3] for f in fr])
                vnext = vk + np.linalg.solve(M, rows.T @ np.concatenate([p[3 * f:3 * f + 3] for f in fr]))
                for f in fr:
                    vb[f], va[f] = vk, vnext
                vk = vnext
            assert np.abs(vk - v1).max() < 1e-9 * max(1.0, np.abs(v1).max()), "the rounds' velocities do not end at the impact's"
            for f in range(nf):   # the impulse's conditions, per fired contact, between its round's velocities
                Jn, Jt = JF[3 * f], JF[3 * f + 1:3 * f + 3]
                pn, pt = p[3 * f], p[3 * f + 1:3 * f + 3]
                mu, e = IMPACT["impact"]["friction"], IMPACT["impact"]["restitution"]
                vs, ps = max(1.0, abs(Jn @ vb[f])), max(1.0, pn)   # the velocity and impulse scales
                gap = Jn @ va[f] + e * (Jn @ vb[f])                # the normal's speed after, above its target -e v_n
                vt, npt = Jt @ va[f], float(np.linalg.norm(pt))
                viol = [max(0.0, -pn) / ps, max(0.0, -gap) / vs, abs(pn * gap) / (ps * vs),   # Signorini: p_n >= 0, gap >= 0, p_n gap = 0
                        max(0.0, npt - mu * pn) / ps,                                         # the disk
                        max(0.0, pt @ vt) / (ps * vs)]                                         # friction dissipates
                if npt < mu * pn - 1e-9 * ps:   # inside the disk: sticks, no slip after
                    viol.append(float(np.linalg.norm(vt)) / vs)
                    nstick += pn > 0
                else:   # at the disk's edge: the projected Gauss-Seidel fixed point p_t = mu p_n u / |u|, u = p_t - A_tt^-1 v_t
                    u = pt - np.linalg.solve(A[3 * f + 1:3 * f + 3, 3 * f + 1:3 * f + 3], vt)
                    viol.append(float(np.abs(pt - mu * pn * u / np.linalg.norm(u)).max()) / ps)
                    if np.linalg.norm(vt) > 1e-6 and npt > 0:   # (reported: the friction's angle off the slip; 0 when A_tt is isotropic)
                        off = max(off, math.degrees(math.acos(min(1.0, -(pt @ vt) / (npt * np.linalg.norm(vt))))))
                    nslide += pn > 0
                worst = max(worst, max(viol))
    print(f"\nfoot impacts: {nfired} fired contacts on the placements ({nstick} sticking, {nslide} sliding with an impulse); worst "
          f"violation of the impulse's conditions {worst:.2e}; sliding friction off the slip's direction by up to {off:.2f} deg (the "
          f"radial projection onto the disk under an anisotropic A_tt)")
    assert nfired >= 10 and nstick >= 5 and nslide >= 5, (nfired, nstick, nslide)
    # projected Gauss-Seidel stops when a sweep changes p by at most 1e-13 max |p|; its error is that over (1 - its contraction), and
    # the conditions above see it through A (the foot's small effective mass makes A's entries large): a few 1e-9 at most measured
    assert worst < 1e-7, worst


def impulse_reverse_check(soft, J, A, p, M, v, mu, e_rest, rng):
    """one impulse's reverse (core/soft/x14adj/impact14_adj.h, its fixed-point part) in numpy: each contact's state from its fixed
    point (separated, sticking, sliding by the sweep's own test), C_r and C_p, K mu = J y with K = A C_r' + C_p' (Gaussian elimination
    with complete pivoting, the GPU's), w = C_r' mu; dv's cotangent g carried to v (-(S w)' J), against central differences of the
    reference's own Coulomb impulse (law14.h coulomb_impulse) in v at these rows. Returns (relative error, [separated, sticking,
    sliding], K singular)"""
    n, nf = len(v), len(p) // 3
    n3 = 3 * nf
    S = np.ones(n3)
    S[0::3] = 1.0 + e_rest
    r = A @ p + S * (J @ v)
    Cr, Cp = np.zeros((n3, n3)), np.zeros((n3, n3))
    kinds = [0, 0, 0]
    for f in range(nf):
        s3 = 3 * f
        pn, p1, p2 = p[s3:s3 + 3]
        if not pn > 0.0:
            Cp[s3:s3 + 3, s3:s3 + 3] = np.eye(3); kinds[0] += 1; continue
        a11, a12, a21, a22 = A[s3 + 1, s3 + 1], A[s3 + 1, s3 + 2], A[s3 + 2, s3 + 1], A[s3 + 2, s3 + 2]
        r1, r2 = r[s3 + 1], r[s3 + 2]
        det = a11 * a22 - a12 * a21
        u1, u2 = p1 - (a22 * r1 - a12 * r2) / det, p2 - (a11 * r2 - a21 * r1) / det
        if np.hypot(u1, u2) <= mu[f] * pn:
            Cr[s3:s3 + 3, s3:s3 + 3] = np.eye(3); kinds[1] += 1; continue
        kinds[2] += 1
        Cr[s3, s3] = 1.0
        Cp[s3 + 1, s3:s3 + 3] = [-2 * mu[f] ** 2 * pn, 2 * p1, 2 * p2]
        Cr[s3 + 2, s3 + 1:s3 + 3] = [a21 * p1 + a22 * p2, -(a11 * p1 + a12 * p2)]
        Cp[s3 + 2, s3 + 1:s3 + 3] = [r1 * a21 - r2 * a11, r1 * a22 - r2 * a12]
    K = A @ Cr.T + Cp.T
    sing = bool(np.linalg.cond(K) > 1e12)
    g = rng.standard_normal(n)
    lam = ge_complete(K, J @ np.linalg.solve(M, g))
    vbar = -(S * (Cr.T @ lam)) @ J
    Z = np.linalg.solve(M, J.T)

    def dv(vv):
        pp, _, ok = soft.coulomb(A, S * (J @ vv), mu)
        assert ok
        return Z @ pp

    eps = 1e-6
    fd = np.array([g @ (dv(v + eps * np.eye(n)[j]) - dv(v - eps * np.eye(n)[j])) / (2 * eps) for j in range(n)])
    return np.abs(vbar - fd).max() / max(1.0, np.abs(fd).max()), kinds, sing


def test_impulse_reverse_against_central_differences(soft):
    """the impulse's fixed-point reverse (impulse_reverse_check) at its rows: on the CPU reference's fired sets, from
    tests/test_objects_body.py's placements driven into the body geom (normal, and oblique) and the sphere on the floor driven into a
    foot, and on random contact sets of up to four contacts (some separating) through a random mass matrix, so each of the three
    states is met. Two placements fire two contacts of the model's duplicate geoms at one place: K is singular there and the system
    consistent; the basic solution's cotangent is the differences' too. The rows here are held: a body contact's rows also move with
    (q, v) through its touch geometry (touch14.h), which the adjoint's gradcheck covers"""
    import test_objects_body as TB
    import test_objects_engine_ell as TE
    s, L, _, m, G = TB.build()
    impact_m = dict(IMPACT, margin=0.002)   # (the placements: overlap up to 4 mm, gap up to 1.5 mm)
    L2, oo = lay(s, [SPHERE], [dict(object="sphere0", with_="floor", **impact_m), dict(object="sphere0", with_="body", **impact_m)])
    s.set_objects(L2, oo)
    e_rest, mu_imp = IMPACT["impact"]["restitution"], IMPACT["impact"]["friction"]
    nv = s.nv
    rng = np.random.default_rng(0)
    states = []
    for q, v, gt in TB.placements(s, L, m, G):
        isl = s.island(q, v)
        for drive in (6.0 * isl["con"]["frame"][0, 0] + np.array([0.5, -0.3, 0.2]), 3.0 * isl["con"]["frame"][0, 0] + 6.0 * isl["con"]["frame"][0, 1]):
            vv = v.copy()
            vv[nv:nv + 3] = drive
            states.append((q, vv))
    states += TE.floor_and_foot(TB, L, m)
    worst, kinds, nsing, nengine = 0.0, [0, 0, 0], 0, 0
    for q, v in states:
        v1, nf, sw, conv, p = s.impact(q, v)
        assert conv
        if nf == 0 or s.last_impact_rounds != 1:   # (one impulse: a later round starts from the first's v + dv, its own check)
            continue
        J, A = s.last_impact_rows.copy(), s.last_impact_A.copy()
        n = len(v)
        M = np.zeros((n, n))
        M[:nv, :nv] = s.smooth(q[:s.nq], v[:nv])["M"]
        M[nv:nv + 3, nv:nv + 3] = np.eye(3) * SPHERE.mass
        M[nv + 3:, nv + 3:] = np.diag(SPHERE.inertia)
        assert np.abs(J @ np.linalg.solve(M, J.T) - A).max() < 1e-9 * max(1.0, np.abs(A).max())
        assert np.abs(s.coulomb(A, np.tile([1.0 + e_rest, 1.0, 1.0], nf) * (J @ v), np.full(nf, mu_imp))[0] - p).max() < 1e-12 * max(1.0, np.abs(p).max())
        err, k, sing = impulse_reverse_check(s, J, A, p, M, v, np.full(nf, mu_imp), e_rest, rng)
        worst, nsing, nengine = max(worst, err), nsing + int(sing), nengine + 1
        kinds = [a + b for a, b in zip(kinds, k)]
    nrand = 0
    while nrand < 60:   # random sets: 2-4 contacts on 12 dofs, a random SPD mass matrix, some contacts separating
        n, nf = 12, int(rng.integers(2, 5))
        B = rng.standard_normal((n, n))
        M = B @ B.T + n * np.eye(n)
        J, v = rng.standard_normal((3 * nf, n)), rng.standard_normal(n)
        A = J @ np.linalg.solve(M, J.T)
        mu = rng.uniform(0.2, 1.0, nf)
        pp, _, ok = s.coulomb(A, np.tile([1.0 + e_rest, 1.0, 1.0], nf) * (J @ v), mu)
        if not ok or not (pp[0::3] > 0.0).any():
            continue
        err, k, sing = impulse_reverse_check(s, J, A, pp, M, v, mu, e_rest, rng)
        worst, nrand = max(worst, err), nrand + 1
        kinds = [a + b for a, b in zip(kinds, k)]
    print(f"\nthe impulse's reverse (v): {nengine} fired sets of the reference and {nrand} random sets, contacts separated / sticking / "
          f"sliding {kinds}, {nsing} singular (duplicate geoms); against central differences {worst:.2e}")
    assert min(kinds) >= 20 and nsing >= 1
    assert np.isfinite(worst) and worst < 1e-6, worst


def ge_complete(K, b, tol=1e-12):
    """K x = b by Gaussian elimination with complete pivoting, a pivot below tol max|K| ending it (the rest of x 0): impact14_adj.h's"""
    K, b, n = K.copy(), b.copy(), len(b)
    perm, big, rank = list(range(n)), np.abs(K).max(), n
    for c in range(n):
        sub = np.abs(K[c:, c:])
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        i, j = i + c, j + c
        if not sub.max() > tol * big:
            rank = c
            break
        K[[c, i]] = K[[i, c]]
        b[[c, i]] = b[[i, c]]
        K[:, [c, j]] = K[:, [j, c]]
        perm[c], perm[j] = perm[j], perm[c]
        for rr in range(c + 1, n):
            f = K[rr, c] / K[c, c]
            K[rr, c:] -= f * K[c, c:]
            b[rr] -= f * b[c]
    y = np.zeros(n)
    for c in range(rank - 1, -1, -1):
        y[c] = (b[c] - K[c, c + 1:rank] @ y[c + 1:rank]) / K[c, c]
    x = np.zeros(n)
    for c in range(n):
        x[perm[c]] = y[c]
    return x
