"""The impact phase with several contacts of one body, where the contact rows are dependent: three contacts give nine rows on the
six-dimensional relative motion of the two bodies, so the impulses are not unique and the reverse's K (core/soft/x14/impact_vjp14.h) can
be singular or nearly so. The CPU reference's reverse against central differences along random directions, float64:
  - one free body with three 6 mm spheres 1.5 cm apart, with two of them 0.1 mm apart, and with two of them identical
  - M356C-SRC's three lunate geoms (mm32 and mm34 are nearly the same ellipsoid), the arm held clear of the body
  - one sphere alone, as the control
  - impulses that converged within the cap: the reverse is their derivative, the slowest of the states drawn included
  - impulses the cap stopped are not a fixed point, and the reference says so (converged False); the reverse's error there is printed
    (the GPU engine does not use such impulses: it holds the world and flags it)
  - dropping dependent contacts (impact_merge_tol, core/soft/x14/impact_merge14.h): a triple of dependent contacts keeps one and converges
    within 1e-3 m/s of the full solve; the states the cap stops converge; independent contacts are bit identical to the solve without
    the option; the reverse of the kept system against central differences

    python -m pytest tests/test_impact_redundant.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)
"""
import json
import pathlib
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_impact_touch as T  # noqa: E402
from diffneusim.engine import soft14  # noqa: E402

TOL = 1e-6           # relative error of the reverse against the differences
RADIUS = 0.006       # the synthetic body's spheres
LUNATE = ("mm32", "mm33", "mm34")
BALL_PAIR = [dict(object="sphere0", with_="body", **T.IMPACT)]


def unit(x):
    return x / np.linalg.norm(x)


FLOOR_AND_BODY = [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere0", with_="body", **T.IMPACT)]


def with_ball(law, pairs=None):
    path = pathlib.Path(tempfile.mkdtemp()) / "law.json"
    path.write_text(json.dumps(law))
    s = soft14.Soft14(law_path=str(path))
    s.set_objects(*T.lay(s, [T.BALL], pairs or BALL_PAIR))
    return s


class Scene:
    """the body (s, its q), the wanted geoms' indices, the point the ball is aimed at (the geoms' mean centre) and the outward
    direction it comes from"""

    def __init__(self, s, q0, wanted, centres, out, spread, near, depth):
        self.s, self.q0, self.wanted, self.aim = s, q0, wanted, np.mean(centres, 0)
        self.out, self.spread, self.near, self.depth = out, spread, near, depth

    def state(self, centre, vel, spin):
        q = np.r_[self.q0, centre, [1.0, 0.0, 0.0, 0.0]].astype(np.float64)
        v = np.zeros(self.s.nv + 6)
        v[self.s.nv:self.s.nv + 3], v[self.s.nv + 3:] = vel, spin
        return q, v

    def draw(self, rng):
        """the ball over the geoms, every wanted one at least a random depth into it (deeper than the substep's path, so all are in
        contact at the substep's start), moving at 5 m/s, 10 to 50 degrees off the approach, with spin"""
        n = unit(self.out + self.spread * rng.standard_normal(3))
        t = unit(np.cross(n, rng.standard_normal(3)))
        th = np.radians(rng.uniform(10.0, 50.0))
        vel, spin = 5.0 * (-np.cos(th) * n + np.sin(th) * t), 20.0 * rng.standard_normal(3)
        depth = rng.uniform(*self.depth)
        lo, hi = self.near, 0.2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            con = self.s.island(*self.state(self.aim + mid * n, vel, spin))["con"]
            d = {int(g): float(x) for g, x in zip(con["geom"], con["dist"])}
            lo, hi = (mid, hi) if max(d.get(g, 1.0) for g in self.wanted) < -depth else (lo, mid)
        return self.state(self.aim + 0.5 * (lo + hi) * n, vel, spin)

    def sample(self, count, seed=5):
        """count states with every wanted geom fired in one round: (q, v, sweeps, converged)"""
        rng, out = np.random.default_rng(seed), []
        for _ in range(20 * count):
            q, v = self.draw(rng)
            _, _, sweeps, conv, _ = self.s.impact(q, v)
            if set(self.wanted) <= {int(x) for x in self.s.last_impact_who} and self.s.last_impact_rounds == 1:
                out.append((q, v, sweeps, conv))
            if len(out) == count:
                return out
        raise AssertionError(f"{len(out)} of {count} states with every wanted geom fired")


def synthetic(centres, depth=(0.0105, 0.015), pairs=None):
    """one free body of 0.5 kg carrying spheres at `centres` (body frame); geom 0 is the floor"""
    L = T.TB.build()[1]
    world = dict(name="world", parent=0, jtype="world", qadr=0, dadr=0, axis=[0, 0, 1], pos=[0, 0, 0], quat=[1, 0, 0, 0])
    body = dict(name="hand", parent=0, jtype="free", qadr=0, dadr=0, coef=1.0, axis=[0, 0, 1], pos=[0, 0, 0], quat=[1, 0, 0, 0],
                ipos=[0, 0, 0], iquat=[1, 0, 0, 0], inertia_principal=[5e-4, 6e-4, 7e-4], mass=0.5)
    geoms = [dict(name="floor", body=0, type=0, size=[0.0, 0.0, 1.0], pos=[0, 0, 0], quat=[1, 0, 0, 0])]
    geoms += [dict(name=f"g{i}", body=1, type=2, size=[RADIUS, 0.0, 0.0], pos=[float(x) for x in c], quat=[1, 0, 0, 0])
              for i, c in enumerate(centres)]
    law = dict(nq=7, nv=6, bodies=[world, body], dofs=[[[1, 1.0]] for _ in range(6)], armature=[0.0] * 6,
               passive=dict(damping=[0.0] * 6, springs=[], coord_springs=[], ball_rom=[]), geoms=geoms, pairs=[], limits=[],
               body_invweight0=[[0.0, 0.0], [2.0, 1700.0]], opt=dict(L["opt"]))
    q0 = np.array([0, 0, 1.0, 1, 0, 0, 0], np.float64)
    wanted = list(range(1, len(centres) + 1))
    return Scene(with_ball(law, pairs), q0, wanted, [np.asarray(c) + q0[:3] for c in centres], np.array([0.0, 0.0, 1.0]), 0.12, 0.08, depth)


def triangle(side=0.015):
    rho = side / np.sqrt(3.0)
    return [np.array([rho * np.cos(a), rho * np.sin(a), 0.0]) for a in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)]


def lunate(depth=(0.0102, 0.014), pairs=None):
    """M356C-SRC standing with the left elbow flexed so that the lunate is clear of the body"""
    s, L, _, m, _ = T.TB.build()
    s.set_objects(*T.lay(s, [T.BALL], pairs or BALL_PAIR))
    gid = {g["name"]: i for i, g in enumerate(L["geoms"]) if g.get("name")}
    q0 = T.TB.standing(L).copy()
    q0[next(b["qadr"] for b in L["bodies"] if b["name"] == "ulna_l")] = 1.44
    for lim in L["limits"]:   # off the limits' exact boundaries (a difference must not straddle one)
        a_, z_ = sorted(r / lim["coef"] for r in lim["range"])
        k = lim["qadr"]
        if abs(q0[k] - a_) < 1e-3:
            q0[k] = a_ + 0.05
        elif abs(q0[k] - z_) < 1e-3:
            q0[k] = z_ - 0.05
    d = mujoco.MjData(m)
    d.qpos[:] = T.TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
    mujoco.mj_kinematics(m, d)
    centre = {n: T.geom(L, m, d, n)[0] for n in (*LUNATE, "mm31", "mm30", "mm35", "mm36", "mm37", "mm41")}
    others = np.mean([centre[n] for n in ("mm31", "mm30", "mm35", "mm36", "mm37", "mm41")], 0)
    out = unit(np.mean([centre[n] for n in LUNATE], 0) - others)
    return Scene(s, q0, [gid[n] for n in LUNATE], [centre[n] for n in LUNATE], out, 0.3, 0.098, depth)


SCENES = {
    "triangle": lambda: synthetic(triangle()),
    "near": lambda: synthetic([triangle()[0], triangle()[0] + [1e-4, 5e-5, 0.0], triangle()[1]]),
    "duplicate": lambda: synthetic([triangle()[0], triangle()[0], triangle()[1]]),
    "lunate": lunate,
    "one sphere": lambda: synthetic(triangle()[:1], depth=(0.0005, 0.008)),
}


def selection(s, q, v):
    s.impact(q, v)
    return (s.last_impact_rounds, tuple(int(x) for x in s.last_impact_round), tuple(int(x) for x in s.last_impact_who),
            tuple(int(x) for x in s.last_impact_lead))


def reverse_error(s, q, v, rng, eps=1e-6):
    """the worst relative error of g . (J d) by the reverse against Richardson differences, over directions d in q and in v and
    cotangents g on the velocities after the impacts; None if a difference moves the selection"""
    n = len(v)
    q1, _, _ = s.impact_state(q, v)
    base = selection(s, q, v)

    def out(qq, vv):
        a, b, _ = s.impact_state(qq, vv)
        return np.r_[s.qdiff(q1, a), b]

    cotangents = [np.r_[np.zeros(n), rng.standard_normal(n)] for _ in range(2)]
    reverses = [np.concatenate(s.impact_vjp(q, v, g[:n], g[n:])) for g in cotangents]
    worst = 0.0
    for in_q in (True, False, True, False):
        d = rng.standard_normal(n) * (0.25 if in_q else 1.0)
        if in_q:
            d[s.nv:] *= 0.1
        full = np.r_[d, np.zeros(n)] if in_q else np.r_[np.zeros(n), d]

        def diff(h):
            args = [(s.displace(q, h * d), v), (s.displace(q, -h * d), v)] if in_q else [(q, v + h * d), (q, v - h * d)]
            if any(selection(s, *a) != base for a in args):
                return None
            return (out(*args[0]) - out(*args[1])) / (2.0 * h)

        a, b = diff(eps / 2), diff(eps)
        if a is None or b is None:
            return None
        jd = (4.0 * a - b) / 3.0
        for g, x in zip(cotangents, reverses):
            ref = float(g @ jd)
            worst = max(worst, abs(float(x @ full) - ref) / max(1.0, abs(ref)))
    return worst


@pytest.mark.parametrize("name", list(SCENES))
def test_converged_impulses(name):
    scene = SCENES[name]()
    states = [c for c in scene.sample(40) if c[3]]
    slowest = sorted(states, key=lambda c: -c[2])[:6]
    rng, errors = np.random.default_rng(11), []
    for q, v, _, _ in slowest + states[:6]:
        e = reverse_error(scene.s, q, v, rng)
        if e is not None:
            errors.append(e)
    print(f"\n{name}: {len(errors)} states, sweeps up to {slowest[0][2]}, worst error {max(errors):.1e}")
    assert len(errors) >= 8, "too few states keep their selection under the differences"
    assert max(errors) < TOL, f"{name}: the reverse misses the differences: {max(errors):.2e}"


def test_capped_impulses_are_reported():
    scene = synthetic([triangle()[0], triangle()[0] + [2e-5, 1e-5, 0.0], triangle()[1]])
    capped = [c for c in scene.sample(100) if not c[3]][:3]
    assert capped, "no state reaches the cap"
    rng = np.random.default_rng(11)
    for q, v, sweeps, _ in capped:
        _, _, sw, conv, _ = scene.s.impact(q, v)
        assert not conv and sw == sweeps == 20000
        e = reverse_error(scene.s, q, v, rng)
        print(f"\ncapped at {sw} sweeps: the reverse's relative error {'selection moved' if e is None else f'{e:.2e}'}")


# ---- dropping dependent contacts (core/soft/x14/impact_merge14.h): impact_merge_tol, the Schur fraction below which a contact of a round
# whose rows the kept ones span is not fired
MERGE = 1e-3   # the fraction these tests run at (a derived value, not a default)


class merging:
    """with merging(s, f): the scene's CPU reference drops dependent contacts below the Schur fraction f, and keeps every contact after"""

    def __init__(self, s, f):
        self.s, self.f = s, f

    def __enter__(self):
        self.s.set_impact_merge_tol(self.f)

    def __exit__(self, *exc):
        self.s.set_impact_merge_tol(0.0)


def ball_dv(s, v, v1):
    return v1[s.nv:s.nv + 3] - v[s.nv:s.nv + 3]


def identical_triple(near=0.0):
    c = triangle()[0]
    return synthetic([c, c + [near, 0.0, 0.0], c + [0.0, near, 0.0]])


@pytest.mark.parametrize("near", [0.0, 1e-5])
def test_dependent_triple_keeps_one_contact(near):
    """three spheres at one point (or within 10 um): nine rows on a six-dimensional motion, all dependent: one contact is kept, the
    impulses converge, and the ball leaves within 1e-3 m/s of the float64 solve of all three"""
    scene = identical_triple(near)
    s, checked = scene.s, 0
    for q, v, _, conv in scene.sample(30):
        v_all, nf_all, _, conv_all, _ = s.impact(q, v)
        assert nf_all == 3
        with merging(s, MERGE):
            v_one, nf, sweeps, conv_one, _ = s.impact(q, v)
        assert nf == 1, f"{nf} contacts kept of three dependent ones"
        assert conv_one and sweeps < 20000
        if conv_all:   # the full solve is the reference where it converged within its cap
            err = np.linalg.norm(ball_dv(s, v, v_one) - ball_dv(s, v, v_all))
            assert err < 1e-3, f"the ball's velocity change differs by {err:.2e} m/s from the full solve"
            checked += 1
    assert checked >= 3, f"only {checked} states have a converged full solve to compare with"


def test_capped_state_converges_when_dependent_contacts_are_dropped():
    """the states the sweep cap stops (test_capped_impulses_are_reported) converge once the contact that duplicates another is dropped"""
    scene = synthetic([triangle()[0], triangle()[0] + [2e-5, 1e-5, 0.0], triangle()[1]])
    capped = [c for c in scene.sample(100) if not c[3]][:3]
    assert capped, "no state reaches the cap"
    for q, v, _, _ in capped:
        with merging(scene.s, MERGE):
            v1, nf, sweeps, conv, _ = scene.s.impact(q, v)
        assert conv and sweeps < 20000, f"still capped: {sweeps} sweeps"
        assert 1 <= nf < 3 and np.all(np.isfinite(v1))


def test_independent_contacts_are_bit_identical_to_no_merging():
    """two contacts 4 cm apart on a free body are independent rows: the solve with the fraction set is the solve without it, bit for bit"""
    dup = identical_triple()   # the option is live: it drops dependent contacts of this scene
    q, v, _, _ = dup.sample(1)[0]
    with merging(dup.s, MERGE):
        assert dup.s.impact(q, v)[1] == 1
    c = triangle()[0]
    scene = synthetic([c, c + [0.04, 0.0, 0.0]])
    s, states = scene.s, scene.sample(12)
    for q, v, _, _ in states:
        a = s.impact(q, v), s.last_impact_who.copy(), s.last_impact_A.copy()
        with merging(s, MERGE):
            b = s.impact(q, v), s.last_impact_who.copy(), s.last_impact_A.copy()
        assert a[0][1] == 2 and b[0][1] == 2, "both contacts are fired"
        assert np.array_equal(a[0][0], b[0][0]) and np.array_equal(a[0][4], b[0][4]) and a[0][2:4] == b[0][2:4]
        assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


@pytest.mark.parametrize("near", [0.0, 1e-5])
def test_reverse_of_the_kept_system(near):
    """the reverse against central differences where contacts were dropped: the kept system is an impact with fewer contacts"""
    scene = identical_triple(near)
    s, errors = scene.s, []
    rng = np.random.default_rng(11)
    states = [c for c in scene.sample(24) if c[3]][:10]
    with merging(s, MERGE):
        for q, v, _, _ in states:
            _, nf, _, conv, _ = s.impact(q, v)
            assert nf < 3 and conv
            e = reverse_error(s, q, v, rng)
            if e is not None:
                errors.append(e)
    print(f"\nkept system (spheres {near:g} m apart): {len(errors)} states, worst error {max(errors):.1e}")
    assert len(errors) >= 5, "too few states keep their selection under the differences"
    assert max(errors) < TOL, f"the reverse misses the differences: {max(errors):.2e}"


# ---- review fixes: the selection in float and double, the soft solve after dropping, event times before the substep, a second round
def two_contacts(ratio, seed=1):
    """A of two contacts (6 x 6) whose second contact's Schur complement given the first has exactly `ratio` of its own block's trace"""
    rng = np.random.default_rng(seed)
    J0, P = rng.standard_normal((3, 12)), rng.standard_normal((3, 12))
    P = P - P @ np.linalg.pinv(J0) @ J0   # rows orthogonal to the first contact's rows
    eps = np.sqrt(ratio / (1.0 - ratio) * np.sum(J0 ** 2) / np.sum(P ** 2)) if ratio > 0.0 else 0.0
    J = np.vstack([J0, J0 + eps * P])
    return J @ J.T


@pytest.mark.parametrize("single", [False, True])
def test_selection_is_the_same_in_float_and_double(single):
    """a contact is kept when its Schur fraction is at least tol, in float as in double: an exact duplicate goes at every tol down to 1e-6
    (a ridge added to every pivot left float's fraction near 1e-5), a fraction just under tol goes and just over stays, and a contact with
    no rows (zero diagonal) divides nothing"""
    s = TB_SCENE().s
    depth = [3.0, 2.0, 1.0]
    for tol in (1e-6, 1e-5, 1e-4, 1e-3):
        assert s.merge_keep(two_contacts(0.0), depth[:2], -1, tol, single) == [0], f"an exact duplicate at tol {tol}"
    assert s.merge_keep(two_contacts(9.95e-4), depth[:2], -1, 1e-3, single) == [0]
    assert s.merge_keep(two_contacts(1.005e-3), depth[:2], -1, 1e-3, single) == [0, 1]
    A = np.zeros((9, 9))
    A[:3, :3] = two_contacts(0.0)[:3, :3]
    rng = np.random.default_rng(4)
    J2 = rng.standard_normal((3, 12))
    A[6:, 6:] = J2 @ J2.T
    assert s.merge_keep(A, depth, -1, 1e-3, single) == [0, 1, 2], "the zero contact must not poison the next contact's fraction"


_SCENE = []


def TB_SCENE():
    if not _SCENE:
        _SCENE.append(identical_triple())
    return _SCENE[0]


def whole_substeps(s, q, v, n=5):
    a = (q.copy(), v.copy(), np.zeros_like(v))
    for _ in range(n):
        *a, _st = s.substep(*a)
    return a[1][s.nv:s.nv + 3].copy()


@pytest.mark.parametrize("near", [0.0, 1e-5])
def test_dropped_contact_leaves_the_soft_solve_with_its_twin(near):
    """three contacts 1 to 1.5 cm deep: the kept one fires and separates, the dropped ones must leave the soft solve with it, or their
    soft spring pushes the ball out (0.9 m/s over a control step when they stay): the ball after five whole substeps, with the rule and
    without it, within 1e-3 m/s"""
    scene = identical_triple(near)
    s, worst, n = scene.s, 0.0, 0
    rng = np.random.default_rng(5)
    for _ in range(80):
        q, v = scene.draw(rng)
        _, nf, _, conv, _ = s.impact(q, v)
        if not conv or nf != 3:
            continue
        ref = whole_substeps(s, q, v)
        with merging(s, MERGE):
            got = whole_substeps(s, q, v)
        worst, n = max(worst, float(np.linalg.norm(got - ref))), n + 1
        if n == 12:
            break
    assert n >= 6, f"only {n} states with a converged full solve"
    print(f"\nspheres {near:g} m apart: {n} states, ball velocity after 5 substeps with the rule vs without: worst {worst:.1e} m/s")
    assert worst < 1e-3, f"the dropped contacts push the ball: {worst:.2e} m/s"


def test_dependent_contacts_with_the_event_before_the_substep():
    """shallow contacts (1 to 6 mm) touch before the substep starts: the round has a leader and a nonzero event time (the positions are
    moved onto the event path); the leader stays, its time stays, the kept system's velocity is the full solve's, and its reverse holds"""
    scene = synthetic([triangle()[0]] * 3, depth=(0.001, 0.006))
    s, rng, errors, n = scene.s, np.random.default_rng(3), [], 0
    for _ in range(80):
        q, v = scene.draw(rng)
        v_all, nf, _, conv, _ = s.impact(q, v)
        lead_all, tau_all = int(s.last_impact_lead.sum()), s.last_impact_tau.copy()
        if not conv or nf != 3 or lead_all != 1 or not np.any(tau_all != 0.0):
            continue
        with merging(s, MERGE):
            v_one, nfk, _, conv_k, _ = s.impact(q, v)
            assert nfk == 1 and conv_k
            assert int(s.last_impact_lead.sum()) == 1, "the round's leader is kept"
            assert s.last_impact_tau[0] == tau_all[0] != 0.0
            assert np.linalg.norm(ball_dv(s, v, v_one) - ball_dv(s, v, v_all)) < 1e-3
            e = reverse_error(s, q, v, rng)
        if e is not None:
            errors.append(e)
        n += 1
        if n == 8:
            break
    print(f"\nevent before the substep: {n} states, reverse error {max(errors):.1e}")
    assert n >= 5 and len(errors) >= 3, f"{n} states with a leader and a nonzero event time, {len(errors)} keep their selection"
    assert max(errors) < TOL


def floor_then_cluster(pairs=FLOOR_AND_BODY):
    """a ball pressed between the floor (below) and three identical spheres of a free body (above), falling: the floor fires first and
    the ball rebounds into the spheres, a second round with a fired contact already in the record"""
    scene = synthetic([triangle()[0]] * 3, pairs=pairs)
    return scene


def floor_cluster_states(scene, count, seed=2):
    s, rng, out = scene.s, np.random.default_rng(seed), []
    r_ball = 0.11
    for _ in range(40 * count):
        pf, pt = rng.uniform(0.0005, 0.004), rng.uniform(0.0005, 0.004)   # the ball's depth into the floor, the spheres' into the ball
        zb = (r_ball - pf) + r_ball + RADIUS - pt
        q = np.r_[[0, 0, zb, 1, 0, 0, 0], [0.0, 0.0, r_ball - pf], [1, 0, 0, 0]]
        v = np.zeros(s.nv + 6)
        v[s.nv + 2], v[s.nv:s.nv + 2] = -rng.uniform(2.0, 5.0), rng.uniform(-0.5, 0.5, 2)
        _, nf, _, conv, _ = s.impact(q, v)
        if conv and nf == 4 and s.last_impact_rounds == 2 and list(s.last_impact_round) == [0, 1, 1, 1]:
            out.append((q, v))
        if len(out) == count:
            return out
    raise AssertionError(f"{len(out)} of {count} floor-then-cluster states")


def test_second_round_with_a_fired_contact_already_recorded():
    """round 0 fires the floor, round 1 the three dependent spheres: the kept sphere's slot comes after the floor's, the record holds the
    floor and one sphere, the ball's velocity is the full solve's, the ball after whole substeps too, and the reverse holds"""
    scene = floor_then_cluster()
    s = scene.s
    states = floor_cluster_states(scene, 8)
    rng, errors = np.random.default_rng(9), []
    for q, v in states:
        v_all = s.impact(q, v)[0]
        ref = whole_substeps(s, q, v)
        with merging(s, MERGE):
            v_k, nf, _, conv, _ = s.impact(q, v)
            assert conv and nf == 2 and s.last_impact_rounds == 2 and list(s.last_impact_round) == [0, 1]
            assert int(s.last_impact_who[0]) == -1 and int(s.last_impact_who[1]) >= 0, "the floor, then one sphere"
            assert np.linalg.norm(ball_dv(s, v, v_k) - ball_dv(s, v, v_all)) < 1e-3
            assert np.linalg.norm(whole_substeps(s, q, v) - ref) < 1e-3
            e = reverse_error(s, q, v, rng)
        if e is not None:
            errors.append(e)
    print(f"\nfloor then dependent spheres: {len(errors)} states keep their selection, reverse error {max(errors):.1e}")
    assert len(errors) >= 4 and max(errors) < TOL
