"""The impact phase in reverse on the CPU reference (core/soft/x14/impact_vjp14.h, docs/impact-rounds.md's reverse): the phase as a
state map, (q, v) at the substep's start to (q after it, on the event-driven path; v after its rounds), and its vector-Jacobian
product with the selection held, against central differences of the reference itself (core/soft/x14/law14.h impact_phase, displace),
double. The whole Jacobian, both ways: every output's unit cotangent through the reverse, every input direction's difference
(Richardson's extrapolation of two central differences, eps 1e-6 and 5e-7; q in its tangent coordinates, the outputs' q in its
tangent at the base point), each difference's selection (rounds, fired contacts, leaders; selection() masks one rounding-decided
leader) asserted the base's. Errors per block (q after it and v after it, against q and v) relative to max(1, the block's largest
entry).
  - the touch tests' shots at their first impact substep: mm3's crown (one body contact: its tau inside the substep, so the position
    correction alone shows in the q block), the angled capsule end cap, the mm2 / mm3 head front, and that front on the body turning
    at 5 rad/s and moving at 1 m/s
  - a two-round crease shot (the held body moving into the ball): the second round's touch on the path through the first's segment
  - the head pair in one group (a contact penetrating over the whole substep back joins a fresh touch's round)
  - the floor drop (the floor's touch leads its round and sets the displacement); a ball rolling into a resting ball (an object pair
    first, then the resting ball's floor contact); two touching balls meeting the head (50 um into each other, clear of the staging
    boundary at eps: the pair fires at the head's event); a body contact after a floor round (a later round's contact on the path
    through the floor's segment); and the grounded kick (the toe's contact and the floor's at one event)
  - a case on each side of a round boundary (the two-round crease moved along its path until its second touch reaches the
    substep's start) and of a group boundary (the touch gap at a second crossing's lag distance, both members taking impulse), each
    10 kTouchGap from it; the gradient's jump across the round boundary is reported
    - the controls on the two-round shot, each of which must miss on its own: dq's tau r into dv dropped, dq's dv . r into tau dropped,
      the rows' geometry held (the touches' normal and point), and the leaders' s dropped (checked directly on v1/q and v1/v)
    python -m pytest tests/test_impact_adj.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_impact_timeline as TL  # noqa: E402
import test_impact_touch as T  # noqa: E402
from test_impact_touch import scene  # noqa: E402,F401  (the body with one ball)

EPS = 1e-6
TOL = 1e-6
BLOCKS = ("q1/q", "q1/v", "v1/q", "v1/v")


RETOUCH = 1e-9   # s: a later round's delay after the last event below this is a re-touch at that event (below)


def selection(s, q, v, active=None):
    """the rounds, each fired contact's round and other side, and the leaders; a later round at the last event itself (delay under
    RETOUCH) has its leader masked: a contact that fired at that event and closes again is at d = 0 there, so its search reports it in
    contact (no leader) or crossing at s = 0 (a leader) by rounding. Both give the same event, and the same derivative: the centre at
    the event is that contact's own touch point, so its distance there stays 0 and the leader's total ds is 0 either way"""
    s.impact(q, v, active=active)
    rnd, tau, lead = [int(x) for x in s.last_impact_round], np.asarray(s.last_impact_tau), [int(x) for x in s.last_impact_lead]
    ev = {r: tau[rnd.index(r)] for r in set(rnd)}
    lead = [-1 if r > 0 and abs(ev[r] - ev[r - 1]) < RETOUCH else x for r, x in zip(rnd, lead)]
    return (s.last_impact_rounds, tuple(rnd), tuple(int(x) for x in s.last_impact_who), tuple(lead))


def jacobians(s, q, v, plant=0, active=None):
    """(the reverse's Jacobian, the differences') of (q1 in its tangent at the base point, v1) by (q's tangent, v); the base's selection
    and its fired contacts' states (separated, sticking, sliding)"""
    n = len(v)
    q1, _, nf = s.impact_state(q, v, active=active)
    assert nf > 0
    base = selection(s, q, v, active=active)

    def out(qq, vv):
        a, b, _ = s.impact_state(qq, vv, active=active)
        return np.r_[s.qdiff(q1, a), b]

    def diff(j, h):
        e = np.zeros(n)
        e[j % n] = h
        args = [(s.displace(q, e), v), (s.displace(q, -e), v)] if j < n else [(q, v + e), (q, v - e)]
        for a in args:
            assert selection(s, *a, active=active) == base, f"input {j}: a difference of {h} moved the selection"
        return (out(*args[0]) - out(*args[1])) / (2.0 * h)

    Jfd = np.stack([(4.0 * diff(j, EPS / 2) - diff(j, EPS)) / 3.0 for j in range(2 * n)], axis=1)
    Jad = np.zeros((2 * n, 2 * n))
    for r in range(2 * n):
        g = np.zeros(2 * n)
        g[r] = 1.0
        qb, vb = s.impact_vjp(q, v, g[:n], g[n:], active=active, plant=plant)
        Jad[r] = np.r_[qb, vb]
    return Jad, Jfd, base, s.last_vjp_kinds


def block_errors(Jad, Jfd, tau=0.0):
    """errors per block: q1/v has units of time (dq = sum tau dv), so when tau > 0 it is scaled by max(1e-3, tau, |Jfd[q,v]|_max)
    (1e-3 s keeps O(ulp(|q|) / EPS) ~ 5e-10 difference cancellation below TOL when tau is tens of microseconds); the others by max(1, |Jfd|_max)"""
    n = Jad.shape[0] // 2
    out = []
    q, v = slice(0, n), slice(n, 2 * n)
    for bi, (rs, cs) in enumerate(((q, q), (q, v), (v, q), (v, v))):
        a, b = Jad[rs, cs], Jfd[rs, cs]
        denom = max(1e-3, float(tau), float(np.abs(b).max())) if (bi == 1 and tau > 0.0) else max(1.0, float(np.abs(b).max()))
        out.append(float(np.abs(a - b).max() / denom))
    return out


def report(label, s, q, v, base, kinds, errs):
    tau = np.round(np.asarray(s.last_impact_tau) * 1e3, 4).tolist()
    print(f"\n{label}: fired {len(base[1])} in {base[0]} rounds (who {list(base[2])}, round {list(base[1])}, lead {list(base[3])}, "
          f"tau {tau} ms), "
          f"separated / sticking / sliding {list(kinds)}; " + ", ".join(f"{b} {e:.2e}" for b, e in zip(BLOCKS, errs)))


def first_impact(s, q, v, w, tau=None, n=60):
    """the first substep of a shot whose start fires an impact: its (q, v)"""
    for _ in range(n):
        _, nf, _, _, _ = s.impact(q, v)
        if nf:
            return q, v
        q, v, w, _ = s.substep(q, v, w, tau=tau)
    raise AssertionError("no impact")


def shot_case(scene, case, vin, phase):
    s, L, m, d, q0 = scene
    cs = T.CASES[case]
    c, size = T.geom(L, m, d, cs["geom"], cs.get("lift", 0.0))
    h = s.L["opt"]["timestep"]
    gap = 0.03 + phase * vin * h
    q, v, w = T.shot(s, q0, c + np.array(cs["offset"](size, gap)), vin * np.asarray(cs["direction"]), cs.get("lift", 0.0),
                     cs.get("turn", 0.0), cs.get("drift"), rewind=(gap - 0.03) / vin)
    return s, first_impact(s, q, v, w)


def crease_two_rounds(scene):
    """the moving crease at 50 degrees, 8 m/s, phase 0.3: the impact substep that fires two rounds"""
    s, L, m, d, q0 = scene
    h = s.L["opt"]["timestep"]
    c3, s3 = T.geom(L, m, d, "mm3", T.LIFT)
    th = np.radians(50.0)
    u = np.array([-np.cos(th), 0.0, np.sin(th)])
    aim = c3 + np.array([s3[0] + T.R, 0.0, 0.0])
    gap = 0.05 + 0.3 * 8.0 * h
    q, v, w = T.shot(s, q0, aim - gap * u, 8.0 * u, T.LIFT, 0.0, T.CREASE_DRIFT, rewind=(gap - 0.05) / 8.0)
    hold = T.held(s, q0)
    for _ in range(60):
        _, nf, _, _, _ = s.impact(q, v)
        if nf and s.last_impact_rounds >= 2:
            return q, v
        q, v, w, _ = s.substep(q, v, w, tau=hold)
    raise AssertionError("no two-round impact")


def check(label, s, q, v, active=None):
    Jad, Jfd, base, kinds = jacobians(s, q, v, active=active)
    tau = float(np.max(np.abs(s.last_impact_tau))) if len(s.last_impact_tau) else 0.0
    errs = block_errors(Jad, Jfd, tau=tau)
    report(label, s, q, v, base, kinds, errs)
    assert max(errs) < TOL, f"{label}: the reverse misses the differences: {dict(zip(BLOCKS, errs))}"
    return base, kinds


SHOTS = (("crown", 10.0, 0.5), ("capsule_end_cap", 10.0, 0.4), ("two_shapes", 10.0, 0.5), ("two_shapes_turning", 10.0, 0.3))


@pytest.mark.parametrize("case,vin,phase", SHOTS)
def test_shot(scene, case, vin, phase):
    s, (q, v) = shot_case(scene, case, vin, phase)
    base, _ = check(f"{case} {vin} m/s phase {phase}", s, q, v)
    assert base[0] == 1 and len(base[1]) == 1 and s.last_impact_tau[0] > 1e-4


def test_two_round_crease(scene):
    s = scene[0]
    q, v = crease_two_rounds(scene)
    base, _ = check("the moving crease, two rounds", s, q, v)
    assert base[0] == 2


def test_head_pair_in_one_group(scene):
    s, L, m, d, q0 = scene
    c3, s3 = T.geom(L, m, d, "mm3")
    q = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.006, 0.0, 0.02]), [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 6)
    v[s.nv] = -2.0
    base, _ = check("the head pair, a penetrating contact in the first group", s, q, v)
    assert base[1][:2] == (0, 0) and {base[2][0], base[2][1]} == {T.geom_index(L, "mm2"), T.geom_index(L, "mm3")}


def test_floor_drop(scene):
    s, L, m, d, q0 = scene
    h = s.L["opt"]["timestep"]
    p, v0 = TL.back(s, np.array([2.0, 0.5, T.R]), np.array([0.0, 0.0, -6.0]), 0.004 + 0.4 * h)
    q, v, w = T.shot(s, q0, p, v0)
    q, v = first_impact(s, q, v, w)
    base, _ = check("the floor drop", s, q, v)
    assert base[2] == (-1,) and s.last_impact_tau[0] > 1e-4


def test_rolling_ball_into_resting_ball():
    from diffneusim.objects import Object
    other = Object.sphere("sphere1", radius=T.R, mass=T.MASS, inertia="shell")
    s = TL.world([T.BALL, other], [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere1", with_="floor", **T.IMPACT),
                                   dict(object="sphere0", with_="sphere1", **T.IMPACT)])
    h, z, vin = s.L["opt"]["timestep"], T.R - 3e-4, 6.0
    q0 = T.TB.standing(s.L)
    gap = 0.01 + 0.45 * vin * h
    q = np.r_[q0, [2.0 - 2 * T.R - gap, 0.5, z], [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, z], [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 12)
    v[s.nv], v[s.nv + 4] = vin, vin / T.R
    q, v = first_impact(s, q, v, np.zeros(s.nv + 12))
    base, _ = check("a ball rolling into a resting ball", s, q, v)
    assert base[2][0] == -3   # the pair first (the resting ball then pressed into the floor: its floor contact in a later round)


def test_touching_balls_meet_the_head(scene):
    _, L, m, d, q0 = scene
    s = TL.two_balls([dict(object="sphere0", with_="sphere1", **T.IMPACT)])
    h, vin = s.L["opt"]["timestep"], 6.0
    c3, s3 = T.geom(L, m, d, "mm3", T.LIFT)
    pa, va = TL.back(s, c3 + np.array([s3[0] + T.R, 0.0, 0.0]), np.array([-vin, 0.0, 0.0]), 0.006 + 0.3 * h)
    q = np.r_[q0, pa, [1.0, 0.0, 0.0, 0.0], pa + np.array([2 * T.R - 5e-5, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0]]
    q[2] += T.LIFT
    v = np.zeros(s.nv + 12)
    v[s.nv:s.nv + 3], v[s.nv + 6:s.nv + 9] = va, va
    q, v = first_impact(s, q, v, np.zeros(s.nv + 12), tau=TL.held(s, q0, T.LIFT))
    base, _ = check("two touching balls meeting the head", s, q, v)
    assert -3 in base[2] and any(g >= 0 for g in base[2])


def test_body_contact_after_a_floor_round(scene):
    s, L, m, d, q0 = scene
    q, lift, p, nrm, tau, g25 = TL.toe_above(s, L, m, d, q0, -3e-4)
    q, v, w = T.shot(s, q0, q[s.nq:s.nq + 3], 1.0 * p - np.array([0.0, 0.0, 1.0]), lift)
    base, _ = check("a body contact after a floor round", s, q, v)
    assert base[2][0] == -1 and g25 in base[2]


def test_grounded_kick(scene):
    s, L, m, d, q0 = scene
    h = s.L["opt"]["timestep"]
    c, size = T.geom(L, m, d, "sh25")
    a = d.geom_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    p = np.cross([0.0, 0.0, 1.0], a)
    p /= np.linalg.norm(p)
    p = p if p[0] > 0.0 else -p
    up = np.array([0.0, 0.0, 1.0])
    th = np.radians(TL.KICK_TILT)
    ndir = -np.cos(th) * p + np.sin(th) * up
    lift = (T.R - 3e-4) + (T.R + size[0]) * np.sin(th) - c[2]
    ball = c + lift * up - (T.R + size[0]) * ndir
    dl = np.radians(TL.KICK_DOWN)
    drift = 6.0 * (np.cos(dl) * p - np.sin(dl) * up)
    q, v, w = T.shot(s, q0, ball, np.zeros(3), lift, drift=drift, rewind=0.03 / -float(drift @ ndir) + 0.35 * h)
    q, v = first_impact(s, q, v, w, tau=TL.held(s, q0, lift))
    base, _ = check("the grounded kick", s, q, v)
    assert -1 in base[2] and any(g >= 0 for g in base[2])


CONTROLS = (
    (1, "dq's tau r into dv dropped", (0, 1)),
    (4, "dq's dv . r into tau dropped", (0, 1)),
    (2, "the rows' geometry held", (0, 1, 2, 3)),
    (3, "the leaders' s dropped", (2, 3)),
)


@pytest.mark.parametrize("plant,what,blocks", CONTROLS)
def test_controls_miss(scene, plant, what, blocks):
    s = scene[0]
    q, v = crease_two_rounds(scene)
    Jad, Jfd, base, _ = jacobians(s, q, v, plant=plant)
    tau = float(np.max(np.abs(s.last_impact_tau))) if len(s.last_impact_tau) else 0.0
    errs = block_errors(Jad, Jfd, tau=tau)
    print(f"\ncontrol, {what}: " + ", ".join(f"{b} {e:.2e}" for b, e in zip(BLOCKS, errs)))
    miss = max(errs[i] for i in blocks)
    assert miss > 1e-2, f"control {plant} ({what}) does not miss on {[BLOCKS[i] for i in blocks]}: {dict(zip(BLOCKS, errs))}"


BOUND = 10 * T.KTOUCHGAP   # m: each boundary case's distance from its boundary


def test_round_boundary(scene):
    """a round boundary: the two-round crease shot with its ball moved along its path relative to the rigidly moving body by dt (every
    touch later by -dt for dt < 0) has its second round end where dt crosses a value found by bisection; on each side of it, BOUND /
    0.5 m/s in time (10 kTouchGap at the slowest closing approach the phase admits, impact[0]), the reverse matches. The gradient's
    jump across is reported"""
    s = scene[0]
    q, v = crease_two_rounds(scene)
    vb = v[s.nv:s.nv + 3] - v[0:3]   # the ball relative to the body (its root's velocity: the body moves rigidly, without turning)

    def at(dt):
        qq = q.copy()
        qq[s.nq:s.nq + 3] += vb * dt
        return qq

    two = selection(s, q, v)
    lo, hi = 0.0, -3e-4
    other = selection(s, at(hi), v)
    assert two[0] == 2 and other != two
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if selection(s, at(mid), v) == two:
            lo = mid
        else:
            hi = mid
    dt = BOUND / T.IMPACT["impact"]["speed"]
    sides = []
    for label, x, want in (("two rounds", lo + dt, two), ("past it", hi - dt, other)):
        assert selection(s, at(x), v) == want, f"the boundary case's {label} side is not the side's selection"
        sides.append(jacobians(s, at(x), v))
        base, kinds = sides[-1][2], sides[-1][3]
        tau = float(np.max(np.abs(s.last_impact_tau))) if len(s.last_impact_tau) else 0.0
        errs = block_errors(sides[-1][0], sides[-1][1], tau=tau)
        report(f"the round boundary ({dt_b_ms(lo)}), {label}", s, at(x), v, base, kinds, errs)
        assert max(errs) < TOL, f"round boundary, {label}: the reverse misses the differences: {dict(zip(BLOCKS, errs))}"
    jump = block_errors(sides[0][0], sides[1][0])
    print("   the gradient's jump across (relative, per block): " + ", ".join(f"{b} {e:.2e}" for b, e in zip(BLOCKS, jump)))


def dt_b_ms(x):
    return f"the ball moved {x * 1e3:.4f} ms along its path"


def test_group_boundary(scene):
    """a group boundary: the ball 3 mm into the mm2 / mm3 front 10 mm up, moving into the head at 4 m/s and 15 degrees down, touches
    mm3 first and mm2 a lag behind it whose distance (|v_n| lag, about 0.3 mm) the touch gap decides; at the gap found by bisection
    plus and minus BOUND, mm3 fires alone (mm2 then separating) or the two fire in one group, both taking impulse, mm2 a crossing that
    does not lead (its rows at its own touch). The reverse matches on both sides. On a fresh world: the touch gap is the model's"""
    _, L, m, d, q0 = scene
    s = TL.world([T.BALL], [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere0", with_="body", **T.IMPACT)])
    c3, s3 = T.geom(L, m, d, "mm3")
    g2, g3 = T.geom_index(L, "mm2"), T.geom_index(L, "mm3")
    q = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.003, 0.0, 0.010]), [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 6)
    v[s.nv:s.nv + 3] = 4.0 * np.array([-np.cos(np.radians(15.0)), 0.0, -np.sin(np.radians(15.0))])

    def sel_gap(gap):
        s.set_touch_gap(gap)
        return selection(s, q, v)

    lo, hi = 1e-6, 1e-3
    alone, both = sel_gap(lo), sel_gap(hi)
    assert alone[2] == (g3,) and both[1] == (0, 0) and both[2] == (g2, g3) and both[3] == (0, 1), (alone, both)
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if sel_gap(mid) == alone:
            lo = mid
        else:
            hi = mid
    print(f"\nthe group boundary: mm2's lag distance behind mm3 {hi * 1e6:.3f} um")
    for label, gap, want in (("mm3 alone", hi - BOUND, alone), ("one group", hi + BOUND, both)):
        assert sel_gap(gap) == want
        check(f"the group boundary, touch gap {gap * 1e6:.2f} um, {label}", s, q, v)
    assert (s.impact(q, v)[4][0::3] > 0.0).all(), "a group member takes no impulse: its touch would not be tested"


def test_shape_refusal(scene):
    """impact_vjp takes gq1 in tangent coordinates [nv_all], never [nq_all]; displace, qdiff, impact_state and active check shapes too"""
    s, _, _, _, q0 = scene
    q = np.r_[q0, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 6)
    with pytest.raises(AssertionError):
        s.impact_vjp(q, v, np.zeros_like(q), v)
    with pytest.raises(AssertionError):
        s.impact_vjp(q, v, v, v, active=[1, 1])
    with pytest.raises(AssertionError):
        s.impact_state(q, v, active=[])
    with pytest.raises(AssertionError):
        s.displace(q, q)
    with pytest.raises(AssertionError):
        s.qdiff(q, v)


def test_frictionless_impact(scene):
    """frictionless impact (impact.friction = 0): the disk |p_t| <= 0 fixes p_t = 0 with normal Signorini r_n = 0; coulomb_impulse and the
    reverse agree on sticking (|u_t| == 0, vertical floor drop) vs sliding (|u_t| > 0, the two-contact group), and both match differences"""
    _, L, m, d, q0 = scene
    impact_frictionless = dict(T.IMPACT, impact=dict(T.IMPACT["impact"], friction=0.0))
    s = TL.world([T.BALL], [dict(object="sphere0", with_="floor", **impact_frictionless), dict(object="sphere0", with_="body", **impact_frictionless)])
    # 1. two-contact group with tangential slip (|u_t| > 0 -> sliding at mf = 0 on both contacts)
    c3, s3 = T.geom(L, m, d, "mm3")
    q = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.003, 0.0, 0.010]), [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 6)
    v[s.nv:s.nv + 3] = 4.0 * np.array([-np.cos(np.radians(15.0)), 0.0, -np.sin(np.radians(15.0))])
    s.set_touch_gap(322.14e-6)
    _, nf, _, _, pimp = s.impact(q, v)
    assert nf == 2 and np.all(pimp[0::3] > 0.0) and np.all(pimp[1::3] == 0.0) and np.all(pimp[2::3] == 0.0)
    _, kinds = check("frictionless two-contact group (sliding at mf = 0)", s, q, v)
    assert kinds == (0, 0, 2)
    # 2. vertical floor drop with zero tangential slip (|u_t| == 0 -> sticking at mf = 0, while p_t stays 0 under tangential perturbations)
    s_fl = TL.world([T.BALL], [dict(object="sphere0", with_="floor", **impact_frictionless), dict(object="sphere0", with_="body", **impact_frictionless)])
    h = s_fl.L["opt"]["timestep"]
    p, v0 = TL.back(s_fl, np.array([2.0, 0.5, T.R]), np.array([0.0, 0.0, -6.0]), 0.004 + 0.4 * h)
    qf, vf, wf = T.shot(s_fl, q0, p, v0)
    qf, vf = first_impact(s_fl, qf, vf, wf)
    _, kinds_fl = check("frictionless floor drop (sticking at mf = 0)", s_fl, qf, vf)
    assert kinds_fl == (0, 1, 0)


def test_capped_rounds_reverse():
    """the 20-slot cap (kImpactFire = 20, last_impact_capped >= 1): the planted wedge between two heavy spheres at restitution 0.9 spends
    all 20 slots over 20 alternating rounds with a closing contact still left at the cap, and impact_vjp matches central differences of
    the 20-round truncated state map"""
    from diffneusim.objects import Object
    wall = [Object.sphere(f"wall{k}", radius=0.5, mass=1e6, inertia="solid") for k in (0, 1)]
    bouncy = dict(T.IMPACT, impact=dict(T.IMPACT["impact"], restitution=0.9))
    s = TL.world([T.BALL] + wall, [dict(object="sphere0", with_="floor", **T.IMPACT),
                                   dict(object="sphere0", with_="wall0", **bouncy),
                                   dict(object="sphere0", with_="wall1", **bouncy)])
    off = 0.5 + T.R - 0.002
    q = np.r_[T.TB.standing(s.L), [3.0, 0.0, 1.2], [1.0, 0.0, 0.0, 0.0],
              [3.0, -off, 1.2], [1.0, 0.0, 0.0, 0.0],
              [3.0, off, 1.2], [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 18)
    v[s.nv:s.nv + 3] = [1.5, 16.0, 0.0]
    _, nf, _, conv, _ = s.impact(q, v)
    assert conv and nf == 20 and s.last_impact_rounds == 20 and s.last_impact_capped >= 1
    assert list(s.last_impact_round) == list(range(20))
    base, _ = check("planted wedge at the 20-slot cap (ncapped >= 1)", s, q, v)
    assert base[0] == 20 and len(base[1]) == 20 and s.last_impact_capped >= 1


def test_inactive_object_reverse(scene):
    """an inactive object (active[i] == 0): placed overlapping both the active ball and the body/floor with nonzero closing velocity so it
    would fire if active; with active = [1, 0] and [0, 1], impact_vjp matches central differences of impact_state(..., active=active) and
    the inactive object's tangent-position and velocity blocks are the exact identity with zero coupling to the body or active object"""
    s0 = scene[0]
    s = TL.two_balls([dict(object="sphere0", with_="sphere1", **T.IMPACT)])
    qc, vc = crease_two_rounds(scene)
    qo_act, vo_act = qc[s0.nq:], vc[s0.nv:]
    # Overlap the inactive ball with the active ball (2 cm apart < 2 R = 22 cm) and close fast toward the head and floor.
    qo_off = np.r_[qo_act[:3] + np.array([-0.02, 0.01, -0.01]), [1.0, 0.0, 0.0, 0.0]]
    vo_off = np.array([-6.0, 1.0, -5.0, 0.5, -0.3, 0.2])

    for inact, act_mask, q, v in (
        (1, [1, 0], np.r_[qc[:s0.nq], qo_act, qo_off], np.r_[vc[:s0.nv], vo_act, vo_off]),
        (0, [0, 1], np.r_[qc[:s0.nq], qo_off, qo_act], np.r_[vc[:s0.nv], vo_off, vo_act]),
    ):
        # Verify the inactive ball really would participate if active=[1, 1].
        _, nf_both, _, _, _ = s.impact(q, v, active=[1, 1])
        _, nf_one, _, _, _ = s.impact(q, v, active=act_mask)
        assert nf_one == 2 and s.last_impact_rounds == 2 and nf_both != nf_one
        Jad, Jfd, base, kinds = jacobians(s, q, v, active=act_mask)
        tau = float(np.max(np.abs(s.last_impact_tau)))
        errs = block_errors(Jad, Jfd, tau=tau)
        report(f"two-round crease with object {inact} inactive (active={act_mask})", s, q, v, base, kinds, errs)
        assert max(errs) < TOL
        n = len(v)
        iq = np.arange(s.nv + 6 * inact, s.nv + 6 * (inact + 1))
        iv = n + iq
        idx = np.r_[iq, iv]
        other = np.setdiff1d(np.arange(2 * n), idx)
        assert np.array_equal(Jad[np.ix_(idx, idx)], np.eye(12)), f"inactive object {inact} diagonal block is not I_12"
        assert np.all(Jad[np.ix_(idx, other)] == 0.0) and np.all(Jad[np.ix_(other, idx)] == 0.0), (
            f"inactive object {inact} leaks nonzero coupling into Jad")


def test_partial_group_leader_reelection_reverse():
    """Richardson central-difference gradchecks through over-capacity impact-law groups (nf > rem) when top-rem trimming drops the round's
    original crossing leader:
      - Case A1 (first == true): slow sphere1 floor leader dropped -> body crossing geom 21 re-elected with tau > 0 (plant=3 and plant=4
        must fail)
      - Case B (first == true): slow sphere1 floor leader dropped -> 20 kTouchAt contacts survive with ev = 0 and lead = -1
      - Case C1 (first == false): round 0 fires 19 body contacts on sphere0 (rem = 1) and round 1 drops slow sphere1 floor leader ->
        re-elects sphere2 floor crossing with tau > 0 (plant=3 and plant=4 must fail)"""
    s1, qn, p_n, v_n = TL._nudged_hand_world(1)
    s2, _, _, _ = TL._nudged_hand_world(2)
    s3, _, _, _ = TL._nudged_hand_world(3)
    p_deep = p_n + 0.008 * (v_n / np.linalg.norm(v_n))

    s1.impact(np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0]], np.r_[np.zeros(s1.nv), 0.63 * v_n, [0.0, 0.0, 0.0]])
    tau_body = float(s1.last_impact_tau[0])

    q_a1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 + (-0.8) * (tau_body + 1.7e-7)], [1.0, 0.0, 0.0, 0.0]]
    v_a1 = np.zeros(s2.nv + 12)
    v_a1[s2.nv:s2.nv + 3] = 0.63 * v_n
    v_a1[s2.nv + 8] = -0.8

    q_b = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 - 0.0008], [1.0, 0.0, 0.0, 0.0]]
    v_b = np.zeros(s2.nv + 12)
    v_b[s2.nv:s2.nv + 3] = 0.45 * v_n
    v_b[s2.nv + 8] = -0.8

    q_c1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 + (-0.8) * 0.00060010], [1.0, 0.0, 0.0, 0.0],
                 [3.0, 0.5, 0.12 + (-5.0) * 0.00060000], [1.0, 0.0, 0.0, 0.0]]
    v_c1 = np.zeros(s3.nv + 18)
    v_c1[s3.nv:s3.nv + 3] = v_n
    v_c1[s3.nv + 8] = -0.8
    v_c1[s3.nv + 14] = -5.0

    def check_dirs(label, s, q, v, eps, must_fail_plants):
        rng = np.random.default_rng(19)
        n = len(v)
        q1, _, nf = s.impact_state(q, v)
        base = selection(s, q, v)
        assert nf == 20 and s.last_impact_capped == 1
        gq = rng.standard_normal(n)
        gv = rng.standard_normal(n)
        qb, vb = s.impact_vjp(q, v, gq, gv)
        plants = {pl: s.impact_vjp(q, v, gq, gv, plant=pl) for pl in must_fail_plants}

        def f_loss(qq, vv):
            assert selection(s, qq, vv) == base, f"{label}: FD perturbation crossed selection boundary"
            a, b, _ = s.impact_state(qq, vv)
            return float(s.qdiff(q1, a) @ gq + b @ gv)

        rels = []
        plant_rels = {pl: [] for pl in must_fail_plants}
        for di in range(12):
            dq = rng.standard_normal(n) * 0.25
            dv = rng.standard_normal(n)
            if di == 0:
                dv[:] = 0.0
            elif di == 1:
                dq[:] = 0.0
            nrm = np.hypot(np.linalg.norm(dq), np.linalg.norm(dv))
            dq /= nrm
            dv /= nrm
            an = float(qb @ dq + vb @ dv)
            d1 = (f_loss(s.displace(q, eps * dq), v + eps * dv) - f_loss(s.displace(q, -eps * dq), v - eps * dv)) / (2.0 * eps)
            d2 = (f_loss(s.displace(q, 0.5 * eps * dq), v + 0.5 * eps * dv) - f_loss(s.displace(q, -0.5 * eps * dq), v - 0.5 * eps * dv)) / eps
            fd = (4.0 * d2 - d1) / 3.0
            denom = max(1.0, abs(fd))
            rels.append(abs(fd - an) / denom)
            for pl, (qbp, vbp) in plants.items():
                plant_rels[pl].append(abs(fd - float(qbp @ dq + vbp @ dv)) / denom)
        p_msg = ", ".join(f"plant{pl}={max(plant_rels[pl]):.2e}" for pl in must_fail_plants)
        print(f"\n{label}: rounds={base[0]}, sum_lead={sum(base[3])}, max_rel={max(rels):.2e}" + (f" ({p_msg})" if p_msg else ""))
        assert max(rels) < TOL, f"{label}: impact_vjp missed Richardson FD: {rels}"
        for pl, vals in plant_rels.items():
            assert max(vals) > 1e-3, f"{label}: control plant={pl} did not miss ({max(vals):.2e})"

    check_dirs("partial group leader re-election A1 (first=true -> body geom 21)", s2, q_a1, v_a1, eps=2e-7, must_fail_plants=(3, 4))
    check_dirs("partial group leader re-election B  (first=true -> kTouchAt only)", s2, q_b, v_b, eps=1e-6, must_fail_plants=())
    check_dirs("partial group leader re-election C1 (first=false -> sphere2 floor)", s3, q_c1, v_c1, eps=2e-7, must_fail_plants=(3, 4))
