"""The impact phase on one shared timeline (core/soft/x14/law14.h impact_phase, core/soft/x14/touch14.h). CPU only, float64.

Every staged impact-law contact has a touch on the same path: a body contact by touch_find, the floor and an object pair (spheres) in closed
form. A round's event is the earliest touch over all objects; its group is every closing contact in contact at that event (one that
penetrates over the whole search counts as in contact); later rounds search forward from it for every object; every fired contact's
displacement takes its event's time, so the floor's and a pair's impulses move the positions too.
  - a ball dropped on the floor at 8 phases: the bounce velocity is -e times the impact speed to rounding, and the bounce's apex and
    the ball's state at a fixed time are phase-independent
  - a ball rolling into a resting ball (an object pair alone): the outgoing velocities and the state at a fixed time phase-independent
  - a grounded kick: the toe strikes a ball resting on the floor and drives it down; the floor contact fires at the toe's event, so
    the ball ends no deeper than the soft solve held it, and its outgoing velocity is phase-independent
  - a contact penetrating over the whole substep back joins the first group with a fresh touch (it touched earlier, not last)
  - two balls on the head at staggered times inside a substep: the later one's touch is found after the earlier one's impulse
  - two balls touching each other while the front one meets the head: the pair contact fires at the head's event and the balls
    end no deeper in each other
  - a far endpoint with the ball's centre inside an ellipsoid counts as penetrating (no assert, no held world)
  - a later round's touch on a chord of the path through a geom, both ends outside, is found (touch_find's samples)
  - a contact reached only on the corrected path (not staged at the substep's start) is the next substep's: it fires there at its touch

    python -m pytest tests/test_impact_timeline.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)
"""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_impact_touch as T  # noqa: E402
from test_impact_touch import scene  # noqa: E402,F401  (the module's fixture: the body with one ball)
from diffneusim.objects import Object  # noqa: E402

R, MASS, IMPACT, TOL, PHASES = T.R, T.MASS, T.IMPACT, T.TOL, T.PHASES


def world(objs, pairs):
    """a fresh body with these objects and pairs"""
    s, L, _, _, _ = T.TB.build()
    L2, oo = T.lay(s, objs, pairs)
    s.set_objects(L2, oo)
    return s


def grav(s):
    return np.asarray(s.L["opt"]["gravity"], np.float64)


def back(s, p_t, v_t, t):
    """a ballistic object's state t before it is at p_t with velocity v_t"""
    g = grav(s)
    return p_t - v_t * t + 0.5 * g * t * t, v_t - g * t


def carry(s, p, v, t):
    """a ballistic object's state t later"""
    g = grav(s)
    return p + v * t + 0.5 * g * t * t, v + g * t


def held(s, q0, lift):
    """the generalized force that holds the body lifted by lift still (its smooth force cancelled at rest there)"""
    ql = q0.copy()
    ql[2] += lift
    return -s.smooth(ql, np.zeros(s.nv))["qfrc_smooth"]


def spreads(rows):
    """the largest distance from the mean of each column of rows (a list of tuples of arrays)"""
    return [float(np.linalg.norm(np.array(c) - np.mean(c, 0), axis=-1).max()) for c in zip(*rows)]


DROP_SPEEDS = (3.0, 6.0, 9.0)


def drop_sweep(s, q0, vin):
    """a ball dropped on the floor 2 m from the body at vin, touching at 8 phases of the substep (each phase the same ballistic shot
    started earlier), run for three control steps -> (the largest spread of its position at a fixed time of the shot over the drop's
    travel in ten substeps, of its velocity there over vin, of the bounce's apex over the bounce's rise (e vin)^2 / 2g, and the largest
    |v_z1 + e v_z| / |v_z| of the impact phase's bounce)"""
    h, nsub = s.L["opt"]["timestep"], s.L["opt"]["nsub"]
    e, g = IMPACT["impact"]["restitution"], -grav(s)[2]
    touch = np.array([2.0, 0.5, R])
    rows, bounce = [], 0.0
    for j in range(PHASES):
        t0 = 0.004 + j * h / PHASES
        p, v0 = back(s, touch, np.array([0.0, 0.0, -vin]), t0)
        q, v, w = T.shot(s, q0, p, v0)
        fired = False
        for _ in range(3 * nsub):
            if not fired:
                v1, nf, _, _, _ = s.impact(q, v)
                if nf:
                    fired = True
                    bounce = max(bounce, abs(v1[s.nv + 2] + e * v[s.nv + 2]) / abs(v[s.nv + 2]))
            q, v, w, st = s.substep(q, v, w)
        assert fired
        pb, vb = q[s.nq:s.nq + 3].copy(), v[s.nv:s.nv + 3].copy()
        assert vb[2] > 0.0 and pb[2] > R, "the ball is not airborne after the bounce"
        pf, vf = carry(s, pb, vb, t0 - 0.004)   # every phase at the same time after its touch
        rows.append((pf, vf, np.array([pb[2] + vb[2] ** 2 / (2.0 * g)])))
    sp = spreads(rows)
    return sp[0] / (vin * 10 * h), sp[1] / vin, sp[2] / ((e * vin) ** 2 / (2.0 * g)), bounce


def test_floor_drop_phase_sweep(scene):
    """the drop at 3, 6 and 9 m/s (drop_sweep): the impact phase's bounce velocity is -e times the speed at the substep's start to
    rounding (no spin, no slip: the tangential impulse is 0); the ball's position and velocity at a fixed time of the shot are
    phase-independent at 1 %. The apex is reported here: the path's segments have constant velocity, so the bounce takes the speed at
    the substep's start, faster than at the touch by g tau, and its velocity is off by (1 + e) g tau (at most 0.032 m/s at 2 ms), which
    the apex carries as v dv / g; first order in h, asserted in test_floor_drop_converges_in_h"""
    s, L, m, d, q0 = scene
    res = {vin: drop_sweep(s, q0, vin) for vin in DROP_SPEEDS}
    print("\nfloor drop: " + "; ".join(f"{v} m/s position {a:.5f}, velocity {b:.5f}, apex {c:.5f}, bounce {e:.1e}"
                                        for v, (a, b, c, e) in res.items()))
    assert max(x[3] for x in res.values()) <= 1e-12, "the bounce is not -e times the impact speed"
    bad = {v: x for v, x in res.items() if max(x[:2]) > TOL}
    assert not bad, f"the drop's bounce depends on the substep's phase: {bad}"


def test_floor_drop_converges_in_h():
    """the drop's apex and velocity spreads at 3 m/s (gravity over tau, test_floor_drop_phase_sweep) fall at the first-order rate in h:
    at h = 2, 1 and 0.5 ms (one process each, tests/impact_touch_h.py) the spread at 0.5 ms is at most 0.36 x the spread at 2 ms (two
    halvings at 0.6) and falls at each step, as test_impact_touch.test_spread_converges_in_h"""
    import json
    import os
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    res = []
    for h, n in (("0.002", "5"), ("0.001", "10"), ("0.0005", "20")):
        r = subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("impact_touch_h.py")), h, n, "0", "3.0", "drop"],
                           check=True, capture_output=True, text=True, env=env)
        res.append(json.loads(r.stdout.strip().splitlines()[-1]))
    print("\nfloor drop 3 m/s at h = 2 / 1 / 0.5 ms: " + "; ".join(
        f"{qn} spread {res[0][qn]:.5f} / {res[1][qn]:.5f} / {res[2][qn]:.5f}" for qn in ("velocity", "apex", "fixed_position")))
    for qn in ("velocity", "apex"):
        sv = [x[qn] for x in res]
        assert sv[2] <= 0.36 * sv[0] and sv[1] < sv[0] and sv[2] < sv[1], (qn, sv)


ROLL_SPEEDS = (4.0, 6.0, 8.0)


def test_rolling_ball_into_resting_ball():
    """an object pair alone: a ball rolling on the floor at 4, 6 and 8 m/s into an equal ball resting there (both 0.3 mm into the
    floor, 2 m from the body), touching at 8 phases of the substep: the impulse is the pair's, the floor contacts touch throughout and
    do not close. The balls' velocities at the end of the impact's substep and their positions there, carried to a fixed time of the
    shot at those velocities, are phase-independent at 1 % (positions over the roll's travel in ten substeps)"""
    other = Object.sphere("sphere1", radius=R, mass=MASS, inertia="shell")
    s = world([T.BALL, other], [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere1", with_="floor", **IMPACT),
                                dict(object="sphere0", with_="sphere1", **IMPACT)])
    h = s.L["opt"]["timestep"]
    z = R - 3e-4
    q0 = T.TB.standing(s.L)
    res = {}
    for vin in ROLL_SPEEDS:
        rows = []
        for j in range(PHASES):
            gap = 0.01 + j * vin * h / PHASES
            q = np.r_[q0, [2.0 - 2 * R - gap, 0.5, z], [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, z], [1.0, 0.0, 0.0, 0.0]]
            v = np.zeros(s.nv + 12)
            v[s.nv] = vin
            v[s.nv + 4] = vin / R   # rolling: no slip at its floor contact
            w = np.zeros(s.nv + 12)
            for k in range(20):
                q, v, w, st = s.substep(q, v, w)
                if st[6]:
                    break
            assert st[6], "no impact within 20 substeps"
            dt = 2 * h - ((k + 1) * h - gap / vin)   # every phase at the same time after its touch (2 substeps)
            pa, pb = q[s.nq:s.nq + 3] + v[s.nv:s.nv + 3] * dt, q[s.nq + 7:s.nq + 10] + v[s.nv + 6:s.nv + 9] * dt
            rows.append((pa, pb, v[s.nv:s.nv + 3].copy(), v[s.nv + 6:s.nv + 9].copy()))
        sp = spreads(rows)
        res[vin] = (max(sp[0], sp[1]) / (vin * 10 * h), max(sp[2], sp[3]) / vin)
    print("\nrolling into a resting ball: " + "; ".join(f"{v} m/s position {a:.5f}, velocity {b:.5f}" for v, (a, b) in res.items()))
    bad = {v: x for v, x in res.items() if max(x) > TOL}
    assert not bad, f"the pair's impact depends on the substep's phase: {bad}"


KICK_SPEEDS = (4.0, 6.0, 8.0)
KICK_TILT = 30.0   # degrees: the touch's normal above the ball's horizontal (the toe meets the ball's upper half)
KICK_DOWN = 10.0   # degrees: the toe's path below the horizontal


def test_grounded_kick_phase_sweep(scene):
    """a grounded kick: the held body's toe capsule (sh25) moving rigidly at 4, 6 and 8 m/s, 10 degrees down, strikes the side of a
    ball resting on the floor 30 degrees above the ball's centre, at 8 phases of the substep. The toe's impulse drives the ball down,
    so its floor contact (touching throughout) closes and fires at the toe's event: the floor's share of the displacement keeps the
    ball on the floor. The ball's lowest point after the impact is no deeper than the soft solve held it before (0.1 mm), and its
    outgoing velocity and its state at a fixed time are phase-independent at 1 %"""
    s, L, m, d, q0 = scene
    h, nsub = s.L["opt"]["timestep"], s.L["opt"]["nsub"]
    c, size = T.geom(L, m, d, "sh25")
    a = d.geom_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    p = np.cross([0.0, 0.0, 1.0], a)
    p /= np.linalg.norm(p)
    p = p if p[0] > 0.0 else -p
    up = np.array([0.0, 0.0, 1.0])
    th = np.radians(KICK_TILT)
    ndir = -np.cos(th) * p + np.sin(th) * up            # from the ball's centre to the capsule's axis
    rc, pen0 = size[0], 3e-4
    lift = (R - pen0) + (R + rc) * np.sin(th) - c[2]
    ball = c + lift * up - (R + rc) * ndir               # resting on the floor, touching the capsule's side
    tau = held(s, q0, lift)
    res = {}
    for u in KICK_SPEEDS:
        dl = np.radians(KICK_DOWN)
        drift = u * (np.cos(dl) * p - np.sin(dl) * up)
        vc = -float(drift @ ndir)
        rows, depth = [], []
        for j in range(PHASES):
            t0 = 0.03 / vc + j * h / PHASES
            q, v, w = T.shot(s, q0, ball, np.zeros(3), lift, drift=drift, rewind=t0)
            pens, k_imp = [], None
            for k in range(3 * nsub):
                q, v, w, st = s.substep(q, v, w, tau=tau)
                pens.append(R - q[s.nq + 2])
                if st[6] and k_imp is None:
                    k_imp = k
            assert k_imp is not None and k_imp > 0, "no impact, or one in the first substep"
            depth.append(max(pens[k_imp:]) - max(pens[:k_imp]))
            assert len(s.island(q, v)["con"]["obj"]) == 0, "the ball still touches the body"
            pb, vb = q[s.nq:s.nq + 3].copy(), v[s.nv:s.nv + 3].copy()
            assert pb[2] > R, "the ball is not airborne at the end"
            pf, vf = carry(s, pb, vb, j * h / PHASES)
            rows.append((vb, pf, vf))
        sp = spreads(rows)
        res[u] = (max(depth), sp[0] / u, sp[1] / (u * 10 * h), sp[2] / u)
    print("\ngrounded kick: " + "; ".join(f"{u} m/s deeper after the impact {a * 1e3:.3f} mm, outgoing velocity {b:.5f}, at the fixed time "
                                          f"position {c:.5f}, velocity {e:.5f}" for u, (a, b, c, e) in res.items()))
    assert max(x[0] for x in res.values()) <= 1e-4, "the ball went deeper into the floor after the impact"
    bad = {u: x for u, x in res.items() if max(x[1:]) > TOL}
    assert not bad, f"the kick depends on the substep's phase: {bad}"


def test_penetrating_contact_joins_the_first_group(scene):
    """a contact penetrating over the whole substep back touched before any fresh touch, so it is in contact at the first event: the
    ball at the mm2 / mm3 front, 5 mm into mm3 and 1.1 mm into mm2, moving at 2 m/s into the head (mm3 closes at about 1.95 m/s, so
    it penetrates a substep back too; mm2 touches about 0.65 ms back). Both fire in the first round"""
    s, L, m, d, q0 = scene
    c3, s3 = T.geom(L, m, d, "mm3")
    g2, g3 = T.geom_index(L, "mm2"), T.geom_index(L, "mm3")
    q = np.r_[q0, c3 + np.array([s3[0] + R - 0.006, 0.0, 0.02]), [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 6)
    v[s.nv] = -2.0
    con = s.island(q, v)["con"]
    staged = {int(g): float(x) for g, x in zip(con["geom"], con["dist"])}
    assert set(staged) == {g2, g3} and staged[g3] < -0.004 and -0.002 < staged[g2] < 0.0, staged
    v1, nf, _, conv, _ = s.impact(q, v)
    who, rnd = [int(x) for x in s.last_impact_who], [int(x) for x in s.last_impact_round]
    print(f"\npenetrating plus fresh: who {who}, rounds {rnd}, tau {np.round(np.asarray(s.last_impact_tau) * 1e3, 4).tolist()} ms")
    assert conv and nf >= 2
    first = {g for g, r in zip(who, rnd) if r == 0}
    assert first == {g2, g3}, f"the first round fired {first}, not both mm2 and mm3"


HAND_PRESS = (0.008, 0.012)   # m: the ball into the back of the hand at its middle


def test_hand_on_ball_fires_one_group(scene):
    """a hand on a ball: the held body's fused hand (one body, 25 geoms: the fingers' segments and the thumb) pressed 8 and 12 mm onto
    a ball at the back of its fingers and pushing into it at 1 m/s. The contacts deeper than the substep's travel are in contact over the
    whole search, so they fire in one group with the latest crossing: 9 or more contacts in one round, no cap (kImpactFire = 20; at 8,
    the group would not fit and the world would be held), the impulse converged, and the substep reports no contact left closing"""
    s, L, m, d, q0 = scene
    lift = T.LIFT
    tau = held(s, q0, lift)
    fired = {}
    for pen in HAND_PRESS:
        ball = np.array([-0.075, 0.222 + R - pen, 0.75 + lift])   # the fingers' lateral side is at y = 0.222 near x = -0.075
        q, v, w = T.shot(s, q0, ball, np.zeros(3), lift, drift=np.array([0.0, 1.0, 0.0]))
        staged = len(s.island(q, v)["con"]["obj"])
        v1, nf, _, conv, _ = s.impact(q, v)
        rnd = [int(x) for x in s.last_impact_round]
        _, _, _, st = s.substep(q, v, w, tau=tau)
        fired[pen] = (staged, nf, s.last_impact_rounds, rnd.count(0))
        assert conv and s.last_impact_capped == 0 and int(st[7]) == 0, (pen, nf, s.last_impact_capped, st)
        assert 9 <= nf <= 20 and rnd.count(0) >= 9, (pen, nf, rnd)
    print("\nhand on ball: " + "; ".join(f"{pen * 1e3:.0f} mm: {a} staged, {b} fired over {c} rounds ({e} in the first)"
                                         for pen, (a, b, c, e) in fired.items()))


def two_balls(extra_pairs=()):
    other = Object.sphere("sphere1", radius=R, mass=MASS, inertia="shell")
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere1", with_="floor", **IMPACT),
             dict(object="sphere0", with_="body", **IMPACT), dict(object="sphere1", with_="body", **IMPACT)] + list(extra_pairs)
    return world([T.BALL, other], pairs)


STAGGER_SPEEDS = (8.0, 12.0)


def test_staggered_objects_on_the_head(scene):
    """two balls on the held body's head inside one substep: one onto mm3's crown, the other into mm3's front half a substep later,
    both at 8 and 12 m/s, at 8 phases (the same two ballistic shots started earlier). At some phases both touches fall in one
    substep, at others in two; one timeline finds the later touch after the earlier impulse either way, so both balls' outgoing
    velocities and their states at a fixed time are phase-independent at 1 %"""
    _, L, m, d, q0 = scene
    s = two_balls()
    h, nsub = s.L["opt"]["timestep"], s.L["opt"]["nsub"]
    c3, s3 = T.geom(L, m, d, "mm3", T.LIFT)
    tau = held(s, q0, T.LIFT)
    res = {}
    for vin in STAGGER_SPEEDS:
        rows, most = [], 0
        for j in range(PHASES):
            t0 = 0.006 + j * h / PHASES
            pa, va = back(s, c3 + np.array([0.0, 0.0, s3[2] + R]), np.array([0.0, 0.0, -vin]), t0)
            pb, vb = back(s, c3 + np.array([s3[0] + R, 0.0, 0.0]), np.array([-vin, 0.0, 0.0]), t0 + 0.5 * h)
            q = np.r_[q0, pa, [1.0, 0.0, 0.0, 0.0], pb, [1.0, 0.0, 0.0, 0.0]]
            q[2] += T.LIFT
            v = np.zeros(s.nv + 12)
            v[s.nv:s.nv + 3], v[s.nv + 6:s.nv + 9] = va, vb
            w = np.zeros(s.nv + 12)
            for _ in range(3 * nsub):
                q, v, w, st = s.substep(q, v, w, tau=tau)
                most = max(most, int(st[6]))
            assert len(s.island(q, v)["con"]["obj"]) == 0, "a ball still touches the body"
            fa, ga = carry(s, q[s.nq:s.nq + 3], v[s.nv:s.nv + 3], j * h / PHASES)
            fb, gb = carry(s, q[s.nq + 7:s.nq + 10], v[s.nv + 6:s.nv + 9], j * h / PHASES)
            rows.append((v[s.nv:s.nv + 3].copy(), v[s.nv + 6:s.nv + 9].copy(), fa, fb, ga, gb))
        sp = spreads(rows)
        res[vin] = (max(sp[0], sp[1]) / vin, max(sp[2], sp[3]) / (vin * 10 * h), max(sp[4], sp[5]) / vin)
        print(f"\nstaggered on the head {vin} m/s: outgoing velocity {res[vin][0]:.5f}, at the fixed time position {res[vin][1]:.5f}, "
              f"velocity {res[vin][2]:.5f}; most rounds in a substep {most}")
    bad = {v: x for v, x in res.items() if max(x) > TOL}
    assert not bad, f"two objects' impacts depend on the substep's phase: {bad}"


PAIR_HEAD_SPEEDS = (6.0, 10.0)


def test_touching_balls_meet_the_head(scene):
    """two balls touching each other (1 um into each other, one behind the other) move together at 6 and 10 m/s into the held head's
    front, at 8 phases: the front ball's head contact fires, the ball bounces back into the other, and the pair contact (touching
    throughout) fires at the same event. The balls end no deeper in each other than they started (0.1 mm), and their outgoing
    velocities are phase-independent at 1 %. (Started 0.3 mm into each other, the overlap the soft law holds outlasts the impact's
    substep where the pair separates slowly, and its spring then pushes them apart by an amount that depends on how far the
    event-driven path has separated them by the substep's start: 4 % at 6 m/s. That is the soft law releasing a stored overlap, not
    the impact)"""
    _, L, m, d, q0 = scene
    s = two_balls([dict(object="sphere0", with_="sphere1", **IMPACT)])
    h, nsub = s.L["opt"]["timestep"], s.L["opt"]["nsub"]
    c3, s3 = T.geom(L, m, d, "mm3", T.LIFT)
    tau = held(s, q0, T.LIFT)
    res = {}
    for vin in PAIR_HEAD_SPEEDS:
        rows, depth, most = [], [], 0
        for j in range(PHASES):
            t0 = 0.006 + j * h / PHASES
            u = np.array([-vin, 0.0, 0.0])
            pa, va = back(s, c3 + np.array([s3[0] + R, 0.0, 0.0]), u, t0)
            pb = pa + np.array([2 * R - 1e-6, 0.0, 0.0])
            q = np.r_[q0, pa, [1.0, 0.0, 0.0, 0.0], pb, [1.0, 0.0, 0.0, 0.0]]
            q[2] += T.LIFT
            v = np.zeros(s.nv + 12)
            v[s.nv:s.nv + 3], v[s.nv + 6:s.nv + 9] = va, va
            w = np.zeros(s.nv + 12)
            pen = []
            for _ in range(3 * nsub):
                q, v, w, st = s.substep(q, v, w, tau=tau)
                most = max(most, int(st[6]))
                pen.append(2 * R - np.linalg.norm(q[s.nq + 7:s.nq + 10] - q[s.nq:s.nq + 3]))
            depth.append(max(pen) - 1e-6)
            rows.append((v[s.nv:s.nv + 3].copy(), v[s.nv + 6:s.nv + 9].copy()))
        sp = spreads(rows)
        res[vin] = (max(depth), max(sp) / vin)
        print(f"\ntouching balls into the head {vin} m/s: deeper in each other {res[vin][0] * 1e3:.3f} mm, outgoing velocity {res[vin][1]:.5f}; "
              f"most rounds in a substep {most}")
    assert max(x[0] for x in res.values()) <= 1e-4, "the balls went deeper into each other after the impact"
    bad = {v: x for v, x in res.items() if x[1] > TOL}
    assert not bad, f"the impact depends on the substep's phase: {bad}"


REFUSAL = r"""
import sys, pathlib
import numpy as np
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "tests"))
import test_impact_touch as T
from diffneusim.objects import Object
small = Object.sphere("sphere0", radius=0.03, mass=0.06, inertia="shell")
s, L, _, m, _ = T.TB.build()
L2, oo = T.lay(s, [small], [dict(object="sphere0", with_="body", **T.IMPACT)])
s.set_objects(L2, oo)
q0 = T.TB.standing(L)
import mujoco
d = mujoco.MjData(m)
d.qpos[:] = T.TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
mujoco.mj_kinematics(m, d)
c3, s3 = T.geom(L, m, d, "mm3")
q = np.r_[q0, c3 + np.array([0.0, 0.0, s3[2] + 0.03 - 0.001]), [1.0, 0.0, 0.0, 0.0]]
v = np.zeros(s.nv + 6)
v[s.nv + 2] = 50.0   # leaving the crown fast: a substep back the centre is 7 cm inside mm3
con = s.island(q, v)["con"]
assert len(con["obj"]) == 1 and con["dist"][0] < 0.0
v1, nf, _, conv, _ = s.impact(q, v)
print("separating ball:", nf, "fired")
assert nf == 0 and conv
"""


def test_refused_far_point_is_penetration():
    """the touch search's far point with the ball's centre inside an ellipsoid (a 3 cm ball 1 mm into mm3's crown, leaving it at
    50 m/s: a substep back its centre is 7 cm inside mm3) counts as penetrating (exact: a centre inside the ellipsoid is a penetration
    deeper than the radius): the impact phase runs (no assert), the contact separates and does not fire. In a subprocess, because the
    reference asserted on it before"""
    r = subprocess.run([sys.executable, "-c", REFUSAL, str(ROOT)], capture_output=True, text=True)
    print("\n" + (r.stdout + r.stderr).strip().splitlines()[-1])
    assert r.returncode == 0, r.stderr[-2000:]


def test_later_round_chord_is_found():
    """a later round's touch inside the search with both ends outside (tests/touch_chord.cpp: a ball's path at 20 m/s over 2 ms beside
    a head-sized ellipsoid, 0.5 mm into it in the middle): the samples bracket the entry, and the touch is found there (the endpoints
    alone saw none)"""
    import shutil
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    core = ROOT / "diffneusim" / "core"
    exe = pathlib.Path(__file__).with_name("touch_chord.bin")
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", f"-I{core}", f"-I{core / 'include'}", "-o", str(exe),
                    str(pathlib.Path(__file__).with_name("touch_chord.cpp"))], check=True)
    try:
        r = subprocess.run([str(exe)], capture_output=True, text=True)
    finally:
        exe.unlink()
    print("\n" + r.stdout.strip())
    assert r.returncode == 0, r.stdout


def toe_above(s, L, m, d, q0, gap):
    """the held toe capsule (sh25) above and ahead of a ball 1 mm into the floor in front of the toes: the touch's normal from the
    ball's centre to the capsule's axis 60 degrees up, the ball gap from the capsule (negative: into it) -> (q, the ball's horizontal
    direction toward the capsule, the normal, the hold, the capsule's geom index)"""
    c, size = T.geom(L, m, d, "sh25")
    a = d.geom_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    p = np.cross([0.0, 0.0, 1.0], a)
    p /= np.linalg.norm(p)
    p = p if p[0] < 0.0 else -p                              # the ball ahead of the toes, the capsule behind it
    up = np.array([0.0, 0.0, 1.0])
    nrm = 0.5 * p + np.sqrt(0.75) * up
    ball = np.array([0.0, 0.0, R - 0.001])
    axis = ball + (R + size[0] + gap) * nrm
    lift = axis[2] - c[2]
    ball[:2] = c[:2] - (axis - ball)[:2]
    q, _, _ = T.shot(s, q0, ball, np.zeros(3), lift)
    return q, lift, p, nrm, held(s, q0, lift), T.geom_index(L, "sh25")


def test_corrected_path_contact_is_the_next_substeps(scene):
    """a contact reached only on the corrected path: a ball moving at 4 m/s toward the held toe capsule's side and down at 1 m/s,
    1 mm into the floor at the substep's start, 0.3 mm from the capsule there (above and behind it, the touch's normal 60 degrees up).
    Back along the original path the ball moves away from the capsule, so its contact is not staged; the floor's impulse sends the ball
    up, and on the corrected path it reaches the capsule before the substep's start. That substep fires the floor alone and its soft
    solve meets the capsule's penetration (staged again at the corrected positions); the contact is the next substep's, fired there at
    its touch while it still closes faster than the impact speed"""
    s, L, m, d, q0 = scene
    q, lift, p, nrm, tau, g25 = toe_above(s, L, m, d, q0, 3e-4)
    q, v, w = T.shot(s, q0, q[s.nq:s.nq + 3], 4.0 * p - np.array([0.0, 0.0, 1.0]), lift)
    con = s.island(q, v)["con"]
    assert [int(x) for x in con["geom"]] == [], f"staged at the start: {[int(x) for x in con['geom']]}"
    _, nf, _, _, _ = s.impact(q, v)
    first = [int(x) for x in s.last_impact_who]
    q, v, w, st = s.substep(q, v, w, tau=tau)
    coupled = int(st[8])
    _, nf2, _, _, _ = s.impact(q, v)
    second, tau2 = [int(x) for x in s.last_impact_who], list(s.last_impact_tau)
    print(f"\ncorrected-path contact: the first substep fired {first} and solved {coupled} object with the body; the next substep fired "
          f"{second}, tau {np.round(np.asarray(tau2) * 1e3, 4).tolist()} ms")
    assert first == [-1], first
    assert coupled == 1, "the capsule's contact, staged again at the corrected positions, was not in the substep's soft solve"
    if g25 in second:
        assert tau2[second.index(g25)] > 0.0


def test_body_contact_after_a_floor_round_takes_its_event(scene):
    """a body contact that closes only after a floor impulse fires at the floor's event, not at a touch searched back along the
    post-impulse velocity: a ball 1 mm into the floor and 0.3 mm into the held toe capsule above and behind it, moving at 1 m/s
    toward the capsule's side and 1 m/s down (separating from the capsule: it does not close at the start). The floor touches 1 ms
    back and its impulse sends the ball up into the capsule; the capsule's contact, touching throughout back to that event, fires
    with the floor's touch time"""
    s, L, m, d, q0 = scene
    q, lift, p, nrm, tau, g25 = toe_above(s, L, m, d, q0, -3e-4)
    q, v, w = T.shot(s, q0, q[s.nq:s.nq + 3], 1.0 * p - np.array([0.0, 0.0, 1.0]), lift)
    con = s.island(q, v)["con"]
    assert [int(x) for x in con["geom"]] == [g25], f"staged at the start: {[int(x) for x in con['geom']]}"
    _, nf, _, conv, _ = s.impact(q, v)
    who, rnd, tau_c = [int(x) for x in s.last_impact_who], [int(x) for x in s.last_impact_round], list(s.last_impact_tau)
    print(f"\na body contact after a floor round: who {who}, rounds {rnd}, tau {np.round(np.asarray(tau_c) * 1e3, 4).tolist()} ms")
    assert conv and who[0] == -1 and rnd[0] == 0 and g25 in who, (who, rnd)
    tf = 1e-3   # the floor's touch: 1 mm at 1 m/s
    assert abs(tau_c[0] - tf) < 1e-6, tau_c
    assert abs(tau_c[who.index(g25)] - tf) < 1e-6, f"the capsule fired at tau {tau_c[who.index(g25)]}, not at the floor's event {tf}"


@pytest.mark.parametrize("kind", ("floor", "pair", "body"))
def test_zero_gap_later_round_at_tlast_zero(scene, kind):
    """a later round's contact at dist exactly 0 when the first round fired at tau == 0 (tlast == 0, far == 0 in touch14.h):
    all three touch paths (touch_floor, touch_pair, touch_find) must treat dist == 0 as in contact at the last event (kTouchAt),
    not drop the contact as kTouchNone when far == 0"""
    _, L0, m0, _, _ = scene
    impact_m = dict(IMPACT, margin=0.001)

    if kind in ("floor", "pair"):
        r = 0.125
        b0 = Object.sphere("sphere0", radius=r, mass=MASS, inertia="shell")
        b1 = Object.sphere("sphere1", radius=r, mass=MASS, inertia="shell")
        b2 = Object.sphere("sphere2", radius=r, mass=MASS, inertia="shell")
        s = world([b0, b1, b2], [
            dict(object="sphere0", with_="floor", **impact_m),
            dict(object="sphere1", with_="floor", **impact_m),
            dict(object="sphere2", with_="floor", **impact_m),
            dict(object="sphere0", with_="sphere1", **impact_m),
            dict(object="sphere1", with_="sphere2", **impact_m),
        ])
        q0 = T.TB.standing(s.L)
        if kind == "floor":
            q = np.r_[q0, [2.0, 0.5, 3.0 * r], [1.0, 0.0, 0.0, 0.0],
                      [2.0, 0.5, r], [1.0, 0.0, 0.0, 0.0],
                      [5.0, 0.5, 2.0], [1.0, 0.0, 0.0, 0.0]]
            v = np.zeros(s.nv + 18)
            v[s.nv + 2] = -5.0
            v1, nf, _, conv, _ = s.impact(q, v)
            who_f, rnd_f = [int(x) for x in s.last_impact_who], [int(x) for x in s.last_impact_round]
            print(f"\nzero-gap floor: nf {nf}, who {who_f}, rounds {rnd_f}, tau {list(s.last_impact_tau)}, v1_b1_z {v1[s.nv + 8]:.4f}")
            assert conv and nf >= 2 and -1 in who_f and 1 in rnd_f and v1[s.nv + 8] >= -impact_m["impact"]["speed"], (who_f, rnd_f, v1[s.nv + 8])
        else:
            q = np.r_[q0, [2.0, 0.5, 2.0], [1.0, 0.0, 0.0, 0.0],
                      [2.25, 0.5, 2.0], [1.0, 0.0, 0.0, 0.0],
                      [2.5, 0.5, 2.0], [1.0, 0.0, 0.0, 0.0]]
            v = np.zeros(s.nv + 18)
            v[s.nv] = 5.0
            v1, nf, _, conv, _ = s.impact(q, v)
            who_p, rnd_p = [int(x) for x in s.last_impact_who], [int(x) for x in s.last_impact_round]
            print(f"\nzero-gap pair: nf {nf}, who {who_p}, rounds {rnd_p}, tau {list(s.last_impact_tau)}, v1_b2_x {v1[s.nv + 12]:.4f}")
            assert conv and nf >= 2 and 1 in rnd_p and v1[s.nv + 12] > 0.0, (who_p, rnd_p, v1[s.nv + 12])
        return

    g25 = T.geom_index(L0, "sh25")
    rb = 0.125 - L0["geoms"][g25]["size"][0]
    sb = world([Object.sphere("sphere0", radius=rb, mass=MASS, inertia="shell"),
                Object.sphere("sphere1", radius=rb, mass=MASS, inertia="shell")], [
        dict(object="sphere0", with_="sphere1", **impact_m),
        dict(object="sphere1", with_="body", **impact_m),
    ])
    qb0 = T.TB.standing(sb.L)
    sm0 = sb.smooth(qb0, np.zeros(sb.nv))
    qb0[:3] -= sm0["xpos"][L0["geoms"][g25]["body"]]
    d = mujoco.MjData(m0)
    d.qpos[:] = T.TB.to_full(L0, m0, np.r_[qb0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
    mujoco.mj_kinematics(m0, d)
    c, _ = T.geom(L0, m0, d, "sh25")
    a = d.geom_xmat[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    p = np.cross([0.0, 0.0, 1.0], a)
    p /= np.linalg.norm(p)
    if p[0] < 0.0:
        p = -p
    p1_base = c + 0.125 * p
    p1 = None
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            cand = p1_base.copy()
            for _ in range(abs(dx)):
                cand[0] = np.nextafter(cand[0], cand[0] + (1.0 if dx > 0 else -1.0))
            for _ in range(abs(dy)):
                cand[1] = np.nextafter(cand[1], cand[1] + (1.0 if dy > 0 else -1.0))
            qt = np.r_[qb0, cand + (2.0 * rb + 1e-15) * p, [1.0, 0.0, 0.0, 0.0], cand, [1.0, 0.0, 0.0, 0.0]]
            con = sb.island(qt, np.zeros(sb.nv + 12))["con"]
            ms = [float(x) for g, x in zip(con["geom"], con["dist"]) if int(g) == g25]
            if ms and ms[0] == 0.0:
                p1 = cand
                break
        if p1 is not None:
            break
    assert p1 is not None, "could not place sphere1 at exact dist == 0 on sh25"
    q = np.r_[qb0, p1 + (2.0 * rb + 1e-15) * p, [1.0, 0.0, 0.0, 0.0], p1, [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(sb.nv + 12)
    v[sb.nv:sb.nv + 3] = -5.0 * p
    v1, nf, _, conv, _ = sb.impact(q, v)
    who_b, rnd_b = [int(x) for x in sb.last_impact_who], [int(x) for x in sb.last_impact_round]
    print(f"\nzero-gap body: nf {nf}, who {who_b}, rounds {rnd_b}, tau {list(sb.last_impact_tau)}, v1_b1.p {float(v1[sb.nv + 6:sb.nv + 9] @ p):.4f}")
    assert conv and nf >= 2 and g25 in who_b and 1 in rnd_b and float(v1[sb.nv + 6:sb.nv + 9] @ p) > 0.0, (who_b, rnd_b)


def test_partial_group_fires_top_rem_and_counts_ncapped():
    """a simultaneous group larger than the free impact slots (23 hand contacts vs kImpactFire = 20) fires the top rem = 20 fastest-
    closing contacts (ties by staged index) instead of breaking with 0 fired, and ncapped still counts any contact that keeps closing
    after the partial fire"""
    import json
    from diffneusim.engine.soft14 import Soft14
    from diffneusim.model import body_info
    from diffneusim.objects import from_model, layout_model

    impact_hand = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
                   impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)
    law_path = ROOT / "diffneusim" / "models" / "derived" / "d16_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12.json"
    L = json.loads(law_path.read_text())
    bi = body_info("M356C-SRC")
    mp = pathlib.Path(bi["model"])
    qk = np.loadtxt(mp.with_name(mp.stem + "_qk.txt"))
    qk[2] += 0.05

    # (a) 23 simultaneous hand contacts on lunate_r with 20 slots: fires top 20 by closing speed, leftover 3 stop closing (ncapped == 0)
    sp0 = Object.sphere("sphere0", radius=0.12, mass=0.6, inertia="shell")
    s1 = Soft14(str(law_path))
    o1, _, pp1 = from_model({"objects": [sp0.declaration()],
                             "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **impact_hand),
                                              dict(object="sphere0", **{"with": "body"}, **impact_hand)]}, L)
    s1.set_objects(*layout_model(o1, pp1, s1.nq, s1.nv, L))
    q1 = np.r_[qk, [-0.1667, -0.2231, 0.7814 + 0.05], [1.0, 0.0, 0.0, 0.0]]
    v1 = np.zeros(s1.nv + 6)
    v1[s1.nv:s1.nv + 3] = [4.804, 1.251, -0.593]
    con1 = s1.island(q1, v1)["con"]
    assert len(con1["obj"]) == 23, len(con1["obj"])
    vn_staged = np.array([float(con1["frame"][k, 0] @ (-v1[s1.nv:s1.nv + 3])) for k in range(23)])
    expected_top20_idx = sorted(sorted(range(23), key=lambda k: (vn_staged[k], k))[:20])
    expected_top20_who = [int(con1["geom"][k]) for k in expected_top20_idx]

    v1_out, nf1, _, conv1, _ = s1.impact(q1, v1)
    who1 = [int(x) for x in s1.last_impact_who]
    print(f"\npartial group 23/20: nf={nf1}, rounds={s1.last_impact_rounds}, capped={s1.last_impact_capped}, dv_obj={np.linalg.norm(v1_out[s1.nv:s1.nv+3] - v1[s1.nv:s1.nv+3]):.3f}")
    assert conv1 and nf1 == 20 and s1.last_impact_rounds == 1 and s1.last_impact_capped == 0, (nf1, s1.last_impact_capped)
    assert who1 == expected_top20_who, (who1, expected_top20_who)

    # (c) ncapped still counts what keeps closing: add a second sphere 2 mm into the floor falling at -1.0 m/s (slower than the hand's
    #     top 20, so it is dropped from round 0 and keeps closing in round 1 with rem == 0 -> ncapped == 1)
    sp1 = Object.sphere("sphere1", radius=0.12, mass=0.6, inertia="shell")
    s2 = Soft14(str(law_path))
    o2, _, pp2 = from_model({"objects": [sp0.declaration(), sp1.declaration()],
                             "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **impact_hand),
                                              dict(object="sphere0", **{"with": "body"}, **impact_hand),
                                              dict(object="sphere1", **{"with": "floor"}, **impact_hand)]}, L)
    s2.set_objects(*layout_model(o2, pp2, s2.nq, s2.nv, L))
    q2 = np.r_[qk, [-0.1667, -0.2231, 0.7814 + 0.05], [1.0, 0.0, 0.0, 0.0],
               [2.0, 0.5, 0.12 - 0.002], [1.0, 0.0, 0.0, 0.0]]
    v2 = np.zeros(s2.nv + 12)
    v2[s2.nv:s2.nv + 3] = [4.804, 1.251, -0.593]
    v2[s2.nv + 8] = -1.0
    v2_out, nf2, _, conv2, _ = s2.impact(q2, v2)
    print(f"partial group + slow floor (24/20): nf={nf2}, rounds={s2.last_impact_rounds}, capped={s2.last_impact_capped}")
    assert conv2 and nf2 == 20 and s2.last_impact_rounds == 1 and s2.last_impact_capped == 1, (nf2, s2.last_impact_capped)
    _, _, _, st2 = s2.substep(q2, v2, np.zeros(s2.nv + 12))
    assert int(st2[6]) == 1 and int(st2[7]) == 1, st2


def _nudged_hand_world(nobj):
    import json
    from diffneusim.engine.soft14 import Soft14
    from diffneusim.model import body_info
    from diffneusim.objects import from_model, layout_model

    impact_hand = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
                   impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)
    law_path = ROOT / "diffneusim" / "models" / "derived" / "d16_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12.json"
    L = json.loads(law_path.read_text())
    bi = body_info("M356C-SRC")
    mp = pathlib.Path(bi["model"])
    q = np.loadtxt(mp.with_name(mp.stem + "_qk.txt"))
    q[2] += 0.05
    for qa in range(7, L["nq"]):
        lims = [lim for lim in L["limits"] if lim["qadr"] == qa]
        if not lims:
            continue
        lo_all, hi_all = -1e9, 1e9
        for lim in lims:
            c = lim["coef"]
            r0, r1 = lim["range"]
            a, b = (r0 / c, r1 / c) if c > 0 else (r1 / c, r0 / c)
            lo_all, hi_all = max(lo_all, a), min(hi_all, b)
        if abs(q[qa] - lo_all) < 1e-3:
            q[qa] = lo_all + 0.05
        elif abs(q[qa] - hi_all) < 1e-3:
            q[qa] = hi_all - 0.05
    objs = [Object.sphere(f"sphere{i}", radius=0.12, mass=0.6, inertia="shell").declaration() for i in range(nobj)]
    pairs = [dict(object="sphere0", **{"with": "floor"}, **impact_hand), dict(object="sphere0", **{"with": "body"}, **impact_hand)]
    for i in range(1, nobj):
        pairs.append(dict(object=f"sphere{i}", **{"with": "floor"}, **impact_hand))
    s = Soft14(str(law_path))
    o, _, pp = from_model({"objects": objs, "object_pairs": pairs}, L)
    s.set_objects(*layout_model(o, pp, s.nq, s.nv, L))
    p_n = np.array([-0.146479, -0.349072, 0.853976])
    v_n = np.array([4.830092, 1.170975, -0.542308])
    return s, q, p_n, v_n


def test_partial_group_leader_reelection_first_and_later_rounds():
    """leader re-election when top-rem trimming drops a round's original crossing leader:
      - Case A1 (first == true): slow floor crossing on sphere1 leads the 21-contact group (sref > 0) and is dropped by top-20 ->
        surviving body crossing geom 21 (sref > 0) becomes round 0's leader with tau == tau_body > 0
      - Case B (first == true): slow floor crossing on sphere1 leads the 22-contact group (sref = 1 ms) and is dropped while only
        kTouchAt contacts survive -> ev resets to 0.0 and lead resets to -1 (no leader)
      - Case C1 (first == false): round 0 fires 19 body contacts on sphere0 (rem = 1), and round 1 has 2 simultaneous floor crossings
        (slow sphere1 leading fast sphere2) -> top-1 drops sphere1 and re-elects sphere2 as round 1's leader"""
    s1, qn, p_n, v_n = _nudged_hand_world(1)
    s2, _, _, _ = _nudged_hand_world(2)
    s3, _, _, _ = _nudged_hand_world(3)
    p_deep = p_n + 0.008 * (v_n / np.linalg.norm(v_n))

    # Case A1 (first == true, another kTouchFound contact with sref > 0 survives in grp)
    s1.impact(np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0]], np.r_[np.zeros(s1.nv), 0.63 * v_n, [0.0, 0.0, 0.0]])
    tau_body = float(s1.last_impact_tau[0])
    lead_body = [int(w) for w, l in zip(s1.last_impact_who, s1.last_impact_lead) if l]
    assert tau_body > 1.8e-3 and lead_body == [21], (tau_body, lead_body)

    sref_fl1 = tau_body + 1.7e-7
    q_a1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 + (-0.8) * sref_fl1], [1.0, 0.0, 0.0, 0.0]]
    v_fl1_only = np.zeros(s2.nv + 12)
    v_fl1_only[s2.nv + 8] = -0.8
    s2.impact(q_a1, v_fl1_only)
    assert list(s2.last_impact_who) == [-1] and list(s2.last_impact_lead) == [1] and float(s2.last_impact_tau[0]) > tau_body

    v_a1 = v_fl1_only.copy()
    v_a1[s2.nv:s2.nv + 3] = 0.63 * v_n
    _, nf_a1, _, conv_a1, _ = s2.impact(q_a1, v_a1)
    lead_a1 = [int(w) for w, l in zip(s2.last_impact_who, s2.last_impact_lead) if l]
    print(f"\npartial leader re-election A1 (first=true -> body): nf={nf_a1}, capped={s2.last_impact_capped}, lead={lead_a1}, tau={float(s2.last_impact_tau[0]):.7f}")
    assert conv_a1 and nf_a1 == 20 and s2.last_impact_rounds == 1 and s2.last_impact_capped == 1
    assert -1 not in [int(x) for x in s2.last_impact_who] and lead_a1 == [21]
    assert np.all(np.asarray(s2.last_impact_tau) == tau_body)

    # Case B (first == true, no kTouchFound contact survives in grp -> ev = 0, lead = -1)
    q_b = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 - 0.0008], [1.0, 0.0, 0.0, 0.0]]
    v_b_only1 = np.zeros(s2.nv + 12)
    v_b_only1[s2.nv + 8] = -0.8
    s2.impact(q_b, v_b_only1)
    assert list(s2.last_impact_lead) == [1] and abs(float(s2.last_impact_tau[0]) - 1e-3) < 1e-12

    v_b = v_b_only1.copy()
    v_b[s2.nv:s2.nv + 3] = 0.45 * v_n
    _, nf_b, _, conv_b, _ = s2.impact(q_b, v_b)
    print(f"partial leader re-election B  (first=true -> none): nf={nf_b}, capped={s2.last_impact_capped}, sum_lead={sum(s2.last_impact_lead)}, tau={float(s2.last_impact_tau[0]):.7f}")
    assert conv_b and nf_b == 20 and s2.last_impact_rounds == 1 and s2.last_impact_capped == 1
    assert sum(int(x) for x in s2.last_impact_lead) == 0 and np.all(np.asarray(s2.last_impact_tau) == 0.0)

    # Case C1 (first == false: round 0 fires 19 on sphere0 leaving rem = 1; round 1 drops slow sphere1 floor leader and re-elects sphere2)
    sref_c1, sref_c2 = 0.00060010, 0.00060000
    q_c1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 + (-0.8) * sref_c1], [1.0, 0.0, 0.0, 0.0],
                 [3.0, 0.5, 0.12 + (-5.0) * sref_c2], [1.0, 0.0, 0.0, 0.0]]
    v_c1_no2 = np.zeros(s3.nv + 18)
    v_c1_no2[s3.nv:s3.nv + 3] = v_n
    v_c1_no2[s3.nv + 8] = -0.8
    s3.impact(q_c1, v_c1_no2)
    assert s3.last_impact_rounds == 2 and len(s3.last_impact_who) == 20 and int(s3.last_impact_lead[19]) == 1
    assert abs(float(s3.last_impact_tau[19]) - sref_c1) < 1e-12

    v_c1 = v_c1_no2.copy()
    v_c1[s3.nv + 14] = -5.0
    v_c1_out, nf_c1, _, conv_c1, _ = s3.impact(q_c1, v_c1)
    print(f"partial leader re-election C1 (first=false -> sphere2): nf={nf_c1}, rounds={s3.last_impact_rounds}, capped={s3.last_impact_capped}, tau_r1={float(s3.last_impact_tau[19]):.8f}")
    assert conv_c1 and nf_c1 == 20 and s3.last_impact_rounds == 2 and s3.last_impact_capped == 1
    assert list(s3.last_impact_round).count(0) == 19 and list(s3.last_impact_round).count(1) == 1
    assert int(s3.last_impact_who[19]) == -1 and int(s3.last_impact_lead[19]) == 1
    assert abs(float(s3.last_impact_tau[19]) - sref_c2) < 1e-12
    assert v_c1_out[s3.nv + 8] == -0.8 and v_c1_out[s3.nv + 14] > 0.0


def test_partial_group_equal_vt_tiebreak_by_staged_order():
    """when two contacts in an over-capacity simultaneous group have equal closing speed vt, top-rem breaks ties by staged index (object
    order, floor before body contacts) in both round 0 (first == true) and a later round (first == false), while a 1e-4 m/s speed tilt on
    the later-staged contact flips the selection"""
    s3, qn, p_n, v_n = _nudged_hand_world(3)
    u_n = v_n / np.linalg.norm(v_n)

    # (a) first == true (round 0): 19 fast hand contacts on sphere0 + equal-vt floor contacts on sphere1 and sphere2 (nf = 21 > rem = 20)
    p_19 = p_n - 0.0008 * u_n
    q_r0 = np.r_[qn, p_19, [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 - 0.005], [1.0, 0.0, 0.0, 0.0],
                 [3.0, 0.5, 0.12 - 0.005], [1.0, 0.0, 0.0, 0.0]]
    v_r0 = np.zeros(s3.nv + 18)
    v_r0[s3.nv:s3.nv + 3] = 0.45 * v_n
    v_r0[s3.nv + 8] = -1.0
    v_r0[s3.nv + 14] = -1.0
    v_tie0, nf0, _, conv0, _ = s3.impact(q_r0, v_r0)
    assert conv0 and nf0 == 20 and s3.last_impact_rounds == 1 and s3.last_impact_capped == 1
    assert v_tie0[s3.nv + 8] > 0.0 and v_tie0[s3.nv + 14] == -1.0, (v_tie0[s3.nv + 8], v_tie0[s3.nv + 14])

    v_tilt0 = v_r0.copy()
    v_tilt0[s3.nv + 14] = -1.0001
    v_flip0, _, _, _, _ = s3.impact(q_r0, v_tilt0)
    assert v_flip0[s3.nv + 8] == -1.0 and v_flip0[s3.nv + 14] > 0.0

    # (b) first == false (round 1): round 0 fires 19 body contacts on sphere0 (rem = 1); round 1 ties sphere1 and sphere2 floor crossings
    p_deep = p_n + 0.008 * u_n
    sref_tie = 0.00060000
    q_r1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 + (-3.0) * sref_tie], [1.0, 0.0, 0.0, 0.0],
                 [3.0, 0.5, 0.12 + (-3.0) * sref_tie], [1.0, 0.0, 0.0, 0.0]]
    v_r1 = np.zeros(s3.nv + 18)
    v_r1[s3.nv:s3.nv + 3] = v_n
    v_r1[s3.nv + 8] = -3.0
    v_r1[s3.nv + 14] = -3.0
    v_tie1, nf1, _, conv1, _ = s3.impact(q_r1, v_r1)
    print(f"\nequal-vt tiebreak: r0 vz_out=({v_tie0[s3.nv+8]:+.2f}, {v_tie0[s3.nv+14]:+.2f}), r1 vz_out=({v_tie1[s3.nv+8]:+.2f}, {v_tie1[s3.nv+14]:+.2f})")
    assert conv1 and nf1 == 20 and s3.last_impact_rounds == 2 and s3.last_impact_capped == 1
    assert v_tie1[s3.nv + 8] > 0.0 and v_tie1[s3.nv + 14] == -3.0, (v_tie1[s3.nv + 8], v_tie1[s3.nv + 14])

    v_tilt1 = v_r1.copy()
    v_r1_z2 = -3.0001
    q_r1_tilt = q_r1.copy()
    q_r1_tilt[s3.nq + 14 + 2] = 0.12 + v_r1_z2 * sref_tie
    v_tilt1[s3.nv + 14] = v_r1_z2
    v_flip1, _, _, _, _ = s3.impact(q_r1_tilt, v_tilt1)
    assert v_flip1[s3.nv + 8] == -3.0 and v_flip1[s3.nv + 14] > 0.0
