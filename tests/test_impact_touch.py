"""The impact phase's touches in the CPU reference (core/soft/x14/touch14.h, core/soft/x14/law14.h impact_phase). CPU only, float64.

The impact phase runs at a substep's start on the contacts penetrated then, in rounds in the order of their touches: per object, the
group touched within kTouchGap of its first touch fires first, each at its touch geometry (the ball moved along its path to its touch
in the body's current frame and the pair recollided there); after each round's impulse, the contacts that close at their touch (found
along the path at the new velocity, before the substep's start) fire in the next round, until none closes or the record's slots
(kImpactFire = 20 fired contacts) are spent, when the contacts still closing stay in the soft solve and are counted. The positions then
move onto the event-driven path (each impulse's displacement since its touch) and the contacts are staged again there.
  - the phase sweep of tests/test_impact_phase_gpu.py on the reference: a 0.11 m ball shot at the standing body at 5, 10 and 15 m/s
    from 8 start gaps spread over one substep's travel, so the contact begins at 8 phases of the substep; the outgoing velocity and the
    impulse within 1 % of the incoming speed (and of the impulse's mean) across the phases: onto mm3's crown (one shape, the control),
    into toes_r's capsule sh25's angled end cap (the body lifted clear of the floor), into lumbar1's overlapping mm2 / mm3 front, and
    that front with the body turning at 5 rad/s and moving at 1 m/s (each phase starts the body rigidly rewound by its extra flight
    time, so every phase meets the head in the same pose and only the substep's phase differs); the cap never reached; on the front
    and the capsule, the ball's position and velocity at a fixed time of the shot within 1 % too; and the cylindrical side of the toe's
    capsule on the body turning at 5 rad/s and moving at 1 m/s
  - the crease set: 8, 12 and 16 m/s at 50, 55, 60 and 65 degrees upward into the mm2 / mm3 crease of the body held still (lifted,
    its smooth force cancelled) and of the held body moving rigidly as a head moving into the ball meets it: the outgoing velocity and the
    state at the fixed time within 1 % (and the impulse on the still body), fired contacts no deeper after the impact's substep, the
    cap never reached. (A body left to sag is not a phase test at this crease: mm2 and mm3 touch within 20 us there, the sag moves them
    past each other between phases, and the outcome jumps: the true discontinuity of sequential impacts at a simultaneous touch)
  - the fixed-time criterion fails without the repositioning (the ball then lags its true path by its impulse's dv times tau)
  - two rounds inside one substep (the held body moving fast into the ball at 16 and 20 m/s) and the moving crease's impulse: their
    spreads at 2 ms are the body's own discretization, asserted as first-order convergence in h (spread at 0.5 ms at most 0.36 x the
    spread at 2 ms, falling at each halving); known at 2 ms: the moving crease's impulse spreads about 1.3 % at 8 m/s, two-round
    crease shots at 20 m/s about 0.35 % in velocity and 0.5 % in impulse
  - a contact touching at the substep's start (dist about 0, so tau about 0) gets the impulse of its staged rows, the rule before
    first touch, to rounding
  - the group's tolerance over six decades (1e-8 to 1e-3 m): the two-shape sweep's outcome is the same from the float32 distance
    error up to the shapes' touch separation
  - a planted wedge (the ball between two heavy spheres, shot across at 16 m/s): it bounces from one to the other round after round,
    spends the twenty slots while still closing, and the substep counts the contact left closing
  - the tolerance's derivation: the staged distance's float32 error at a body's scale (tests/touch_gap_err.cpp) is under a tenth of
    kTouchGap

    python -m pytest tests/test_impact_touch.py -q -s      (builds the CPU reference once: a C++17 compiler; mujoco==3.16.0)
"""
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

mujoco = pytest.importorskip("mujoco")
import test_objects_body as TB  # noqa: E402
from test_objects_impact import lay  # noqa: E402
from diffneusim.objects import Object  # noqa: E402

R, MASS = 0.11, 0.45
BALL = Object.sphere("sphere0", radius=R, mass=MASS, inertia="shell")
IMPACT = dict(law="impact", friction=0.725, solref=[-9000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.65, friction=0.725))
SPEEDS = (5.0, 10.0, 15.0)
PHASES = 8
TOL = 0.01
KTOUCHGAP = 1.0e-6   # touch14.h kTouchGap


@pytest.fixture(scope="module")
def scene():
    s, L, _, m, _ = TB.build()
    L2, oo = lay(s, [BALL], [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)])
    s.set_objects(L2, oo)
    q0 = TB.standing(L)
    d = mujoco.MjData(m)
    d.qpos[:] = TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
    mujoco.mj_kinematics(m, d)
    return s, L, m, d, q0


def geom(L, m, d, name, lift=0.0):
    """the named body geom's world centre at the standing pose (raised by lift) and its size"""
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    g = [x for x in L["geoms"] if x.get("name") == name][0]
    return d.geom_xpos[i].copy() + np.array([0.0, 0.0, lift]), list(g["size"])


def yaw_quat(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def shot(s, q0, start, vel, lift=0.0, turn=0.0, drift=None, rewind=0.0):
    """the state (q, v, warm) of one shot: the body at q0 raised by lift; turn (rad/s, about the world's vertical through the root) and
    drift (m/s) its rigid motion, the body rewound rigidly by `rewind` seconds of it; the ball at start moving at vel"""
    q = np.r_[q0, start, [1.0, 0.0, 0.0, 0.0]].astype(np.float64)
    v = np.zeros(s.nv + 6)
    q[2] += lift
    if turn or drift is not None:
        dr = np.zeros(3) if drift is None else np.asarray(drift, np.float64)
        q[3:7] = quat_mul(yaw_quat(-turn * rewind), q[3:7])
        q[0:3] -= dr * rewind
        v[0:3] = dr                                        # the root's velocity (world frame)
        v[3:6] = quat_mat(q[3:7]).T @ np.array([0.0, 0.0, turn])   # its angular velocity (its own frame)
    v[s.nv:s.nv + 3] = vel
    return q, v, np.zeros(s.nv + 6)




def run_shot(s, q, v, w, n, tau=None):
    """n substeps of one shot: (q, v, warm, its most rounds in a substep, the contacts left closing at the cap summed, and how much
    deeper (m) a body contact that fired at the shot's first impact is one substep later, at most; 0 if none: a fired contact
    separates; a contact the true path reaches only later is the next substep's own touch)"""
    rounds, capped, deeper, before = 0, 0, 0.0, None
    for _ in range(n):
        con = s.island(q, v)["con"]
        staged = {int(g): float(x) for g, x in zip(con["geom"], con["dist"])}
        if before is not None:
            deeper = max([deeper] + [before[g] - staged[g] for g in before if g in staged])
            before = {}
        fired = None
        if before is None and len(staged):
            _, nf, _, _, _ = s.impact(q, v)
            fired = [int(g) for g in s.last_impact_who if g >= 0] if nf else None
        q, v, w, st = s.substep(q, v, w, tau=tau)
        if st[6] > 0 and before is None:
            before = {g: staged[g] for g in (fired or []) if g in staged}
        rounds, capped = max(rounds, int(st[6])), capped + int(st[7])
    return q, v, w, rounds, capped, deeper


def sweep(s, direction, start_fn, q0, lift=0.0, turn=0.0, drift=None, speeds=SPEEDS, gap0=0.03, tau=None):
    """the outgoing ball velocity, impulse, round statistics (run_shot) and the ball's state at a fixed time of the shot for speeds x
    PHASES shots (start_fn(gap): the start centre for a gap from gap0 over one substep's travel), each run for three control steps of
    substeps; the last substep contact-free. Phase j's shot is phase 0's later by dt = j h / PHASES (its start gap longer by its
    travel), so its state at the fixed time is its state after the substeps carried on by dt of free flight (ballistic)"""
    h, nsub = s.L["opt"]["timestep"], s.L["opt"]["nsub"]
    g = np.asarray(s.L["opt"]["gravity"], np.float64)
    out = []
    for vin in speeds:
        for j in range(PHASES):
            gap = gap0 + j * vin * h / PHASES
            dt = (gap - gap0) / vin
            q, v, w = shot(s, q0, start_fn(gap), vin * direction, lift, turn, drift, rewind=dt)
            n = 3 * nsub
            q, v, w, rounds, capped, deeper = run_shot(s, q, v, w, n, tau)
            assert len(s.island(q, v)["con"]["obj"]) == 0, "the ball still touches the body after three control steps"
            vout = v[s.nv:s.nv + 3].copy()
            imp = MASS * (vout - vin * direction - g * h * n)
            pfix = q[s.nq:s.nq + 3] + vout * dt + 0.5 * g * dt * dt
            out.append((vin, vout, np.linalg.norm(imp), rounds, capped, deeper, pfix, vout + g * dt))
    return out


def spread(out, speeds=SPEEDS):
    """{speed: (largest |v_out - mean| / v, largest |imp - mean| / mean)} over the phases"""
    res = {}
    for vin in speeds:
        vo = np.array([o[1] for o in out if o[0] == vin])
        im = np.array([o[2] for o in out if o[0] == vin])
        res[vin] = (float(np.linalg.norm(vo - vo.mean(0), axis=1).max()) / vin, float(np.abs(im - im.mean()).max() / im.mean()))
    return res


def spread_fixed(out, s, speeds=SPEEDS):
    """{speed: (largest |p - mean| over the ball's travel in ten substeps, largest |v - mean| / v)} of the ball's state at the fixed
    time over the phases"""
    h = s.L["opt"]["timestep"]
    res = {}
    for vin in speeds:
        pf = np.array([o[6] for o in out if o[0] == vin])
        vf = np.array([o[7] for o in out if o[0] == vin])
        res[vin] = (float(np.linalg.norm(pf - pf.mean(0), axis=1).max()) / (vin * 10 * h), float(np.linalg.norm(vf - vf.mean(0), axis=1).max()) / vin)
    return res


FIXED_TIME_CASES = ("two_shapes", "capsule_end_cap")   # the plain front and capsule shots: the fixed-time criterion asserted
CASES = {
    "crown": dict(geom="mm3", direction=(0.0, 0.0, -1.0), offset=lambda size, gap: (0.0, 0.0, size[2] + R + gap)),
    "capsule_end_cap": dict(geom="sh25", direction=(-1.0, 0.0, 0.0), offset=lambda size, gap: (size[0] + R + gap, 0.0, 0.0), lift=0.5),
    "two_shapes": dict(geom="mm3", direction=(-1.0, 0.0, 0.0), offset=lambda size, gap: (size[0] + R + gap, 0.0, 0.0)),
    "two_shapes_turning": dict(geom="mm3", direction=(-1.0, 0.0, 0.0), offset=lambda size, gap: (size[0] + R + gap, 0.0, 0.0),
                               turn=5.0, drift=(1.0, 0.0, 0.0)),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_phase_sweep(scene, case):
    s, L, m, d, q0 = scene
    cs = CASES[case]
    c, size = geom(L, m, d, cs["geom"], cs.get("lift", 0.0))
    out = sweep(s, np.asarray(cs["direction"]), lambda gap: c + np.asarray(cs["offset"](size, gap)), q0, cs.get("lift", 0.0),
                cs.get("turn", 0.0), cs.get("drift"))
    sp = spread(out)
    print(f"\n{case}: " + "; ".join(f"{v} m/s outgoing velocity spread {a:.5f}, impulse spread {b:.5f}" for v, (a, b) in sp.items())
          + f"; most rounds in a substep {max(o[3] for o in out)}")
    assert sum(o[4] for o in out) == 0, f"{case}: the impact cap was reached"
    bad = {v: x for v, x in sp.items() if x[0] > TOL or x[1] > TOL}
    assert not bad, f"{case}: the outcome depends on the substep's phase: {bad}"
    sf = spread_fixed(out, s)
    print(f"{case} at the fixed time: " + "; ".join(f"{v} m/s position spread {a:.5f}, velocity spread {b:.5f}" for v, (a, b) in sf.items()))
    bad = {v: x for v, x in sf.items() if x[0] > TOL or x[1] > TOL}
    if case in FIXED_TIME_CASES:   # (the crown and the turning head, on the sagging body, are reported)
        assert not bad, f"{case}: the ball's state at a fixed time depends on the substep's phase: {bad}"


def test_capsule_side_turning_phase_sweep(scene):
    """a sphere on a moving, rotating capsule's side: the ball shot horizontally into the cylindrical side of toes_r's capsule sh25
    (across its axis, at its middle) on the lifted body turning at 5 rad/s about the vertical through its root and moving at 1 m/s, at
    5, 10 and 15 m/s and 8 phases (each phase starts the body rigidly rewound by its extra flight time): the outgoing velocity and the
    impulse within 1 % across the phases (the state at the fixed time reported: the body sags between phases, as the turning head's)"""
    s, L, m, d, q0 = scene
    c, size = geom(L, m, d, "sh25", 0.5)
    a = d.geom_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    perp = np.cross([0.0, 0.0, 1.0], a)
    perp /= np.linalg.norm(perp)
    perp = perp if perp[0] > 0.0 else -perp            # the capsule's outer side, ahead of the foot
    out = sweep(s, -perp, lambda gap: c + (size[0] + R + gap) * perp, q0, 0.5, 5.0, (1.0, 0.0, 0.0))
    sp, sf = spread(out), spread_fixed(out, s)
    print(f"\ncapsule side turning: " + "; ".join(f"{v} m/s outgoing velocity spread {x:.5f}, impulse spread {y:.5f}" for v, (x, y) in sp.items())
          + f"; at the fixed time " + "; ".join(f"{v} m/s position {x:.5f}, velocity {y:.5f}" for v, (x, y) in sf.items())
          + f"; most rounds in a substep {max(o[3] for o in out)}")
    assert sum(o[4] for o in out) == 0, "the impact cap was reached"
    bad = {v: x for v, x in sp.items() if x[0] > TOL or x[1] > TOL}
    assert not bad, f"the capsule side's outcome depends on the substep's phase: {bad}"


CREASE_SPEEDS = (8.0, 12.0, 16.0)
LIFT = 0.5
CREASE_DRIFT = (0.5, 0.0, -2.0)   # the held body's rigid velocity in the crease set (m/s): forward and down into the ball


def held(s, q0):
    """the body lifted LIFT clear of the floor and held still: the generalized force that cancels its smooth force at rest there
    (bias and passive; no contact reaches a lifted body), so every phase meets the head in the same pose. A body left to sag moves
    by up to a substep's sag between phases, which is a different shot, not a different phase, wherever two touches are closer than
    that moves them (the crease: mm2 and mm3 within 20 us)"""
    ql = q0.copy()
    ql[2] += LIFT
    return -s.smooth(ql, np.zeros(s.nv))["qfrc_smooth"]


def crease_shots(s, L, m, d, q0, deg, tau, motion):
    """the crease set's shots at deg into the held body, still or moving rigidly at CREASE_DRIFT as a head moving into the ball meets it
    (each phase starts it rewound by its extra flight time, so every phase meets the head in the same pose); the ball aimed at mm3's
    front centre height. (A body left to sag is not a phase test here: each phase meets the head up to a substep later, and where two
    touches are within that sag's effect, as mm2 and mm3 are at this crease, their order swaps between phases and the outcome jumps:
    the true discontinuity of sequential impacts at a simultaneous touch)"""
    c, size = geom(L, m, d, "mm3", LIFT)
    th = np.radians(deg)
    u = np.array([-np.cos(th), 0.0, np.sin(th)])
    aim = c + np.array([size[0] + R, 0.0, 0.0])
    return sweep(s, u, lambda gap: aim - gap * u, q0, lift=LIFT, drift=CREASE_DRIFT if motion == "moving" else None,
                 speeds=CREASE_SPEEDS, gap0=0.05, tau=tau)


def test_held_body_stays(scene):
    """the hold: the lifted body, the ball out of reach, moves by under 0.01 mm over three control steps"""
    s, L, m, d, q0 = scene
    tau = held(s, q0)
    q, v, w = shot(s, q0, np.array([3.0, 0.0, 1.0]), np.zeros(3), LIFT)
    qa = q.copy()
    for _ in range(3 * s.L["opt"]["nsub"]):
        q, v, w, _ = s.substep(q, v, w, tau=tau)
    s1, s0 = s.smooth(q[:s.nq], v[:s.nv]), s.smooth(qa[:s.nq], np.zeros(s.nv))
    moved = float(np.abs(s1["xpos"] - s0["xpos"]).max())
    print(f"\nthe held body moved {moved:.2e} m over three control steps")
    assert moved < 1e-5, moved


@pytest.mark.parametrize("motion", ("still", "moving"))
@pytest.mark.parametrize("deg", (50, 55, 60, 65))
def test_crease_phase_sweep(scene, deg, motion):
    """the ball at deg upward into the mm2 / mm3 crease of the held body (crease_shots), where a contact can still close after another's
    impulse: the outgoing velocity and the ball's state at the fixed time independent of the substep's phase at 1 %, the fired
    contacts no deeper one substep after the impact, the cap never reached; the impulse at 1 % on the still body. On the moving body
    the impulse's spread is reported here and tested as the body's own discretization in test_spread_converges_in_h (the
    body's response to the first impulse is integrated on the substep grid, so it starts at a substep boundary, not at the touch)"""
    s, L, m, d, q0 = scene
    out = crease_shots(s, L, m, d, q0, deg, held(s, q0), motion)
    sp, sf = spread(out, CREASE_SPEEDS), spread_fixed(out, s, CREASE_SPEEDS)
    multi = sum(o[3] >= 2 for o in out)
    print(f"\ncrease {deg} deg {motion}: " + "; ".join(f"{v} m/s outgoing velocity spread {a:.5f}, impulse spread {b:.5f}" for v, (a, b) in sp.items())
          + f"; shots with two rounds or more {multi} of {len(out)}; deepest growth after the impact {max(o[5] for o in out):.2e} m")
    print(f"crease {deg} deg {motion} at the fixed time: " + "; ".join(f"{v} m/s position spread {a:.5f}, velocity spread {b:.5f}" for v, (a, b) in sf.items()))
    assert sum(o[4] for o in out) == 0, "the impact cap was reached"
    assert max(o[5] for o in out) <= 1e-6, "a fired contact went deeper after the impact's substep"
    bad = {v: x for v, x in sp.items() if x[0] > TOL or (motion == "still" and x[1] > TOL)}
    assert not bad, f"crease {deg} deg {motion}: the outcome depends on the substep's phase: {bad}"
    bad = {v: x for v, x in sf.items() if x[0] > TOL or x[1] > TOL}
    assert not bad, f"crease {deg} deg {motion}: the ball's state at a fixed time depends on the substep's phase: {bad}"


# shots whose spread at the law's substep (2 ms) passes 1 % in some quantity, tested as the body's own discretization (first order in
# h): (deg, speed, motion, the quantities asserted to converge). The moving crease's impulse; the fast two-round crease's velocity and
# impulse (two rounds inside one substep, with no soft dynamics between them)
CONVERGE = ((50, 8.0, "moving", ("impulse",)), (60, 8.0, "moving", ("impulse",)), (65, 16.0, "moving", ("impulse",)),
            (55, 16.0, "fast", ("velocity", "impulse")), (55, 20.0, "fast", ("velocity", "impulse")))


@pytest.mark.parametrize("deg,speed,motion,quantities", CONVERGE)
def test_spread_converges_in_h(deg, speed, motion, quantities):
    """a spread over the phases that is the body's own discretization, not the impact model's: the body's response to an impulse is
    integrated on the substep grid, so it starts at a substep boundary rather than at the touch (the moving crease), and inside one
    substep no soft dynamics act between two rounds (the fast two-round crease): errors of first order in h. Tested as that property:
    at h = 2, 1 and 0.5 ms (one process each, tests/impact_touch_h.py) the spread falls at the first-order rate over the run, spread at
    0.5 ms at most 0.36 x the spread at 2 ms (two halvings at 0.6), and falls at each step; the rate is measured over the whole run
    because a spread here is the maximum over 8 phases, too noisy for a bar on one halving. The 2 ms value is reported. Known at 2 ms:
    the moving crease's impulse spreads about 1.3 % at 8 m/s; two-round crease shots at 20 m/s about 0.35 % in velocity and 0.5 % in
    impulse. The rest is asserted at 1 % in test_crease_phase_sweep and test_two_round_sweep"""
    import json
    import os
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    res = []
    for h, n in (("0.002", "5"), ("0.001", "10"), ("0.0005", "20")):
        r = subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("impact_touch_h.py")), h, n, str(deg), str(speed), motion],
                           check=True, capture_output=True, text=True, env=env)
        res.append(json.loads(r.stdout.strip().splitlines()[-1]))
    print(f"\ncrease {deg} deg {motion} {speed} m/s at h = 2 / 1 / 0.5 ms: " + "; ".join(
        f"{qn} spread {res[0][qn]:.5f} / {res[1][qn]:.5f} / {res[2][qn]:.5f}" for qn in ("velocity", "impulse"))
          + f"; two-round substeps {[sum(r >= 2 for r in x['rounds']) for x in res]} of {len(res[0]['rounds'])}")
    assert all(x["capped"] == 0 for x in res)
    for qn in quantities:
        sv = [x[qn] for x in res]
        assert sv[2] <= 0.36 * sv[0] and sv[1] < sv[0] and sv[2] < sv[1], (qn, sv)


def test_fixed_time_fails_without_reposition(scene):
    """the criterion's own check: with the positions left on the pre-impulse path (law14.h impact_reposition off), the ball's position
    at the fixed time spreads past the tolerance over the phases (it lags its true path by its impulse's dv times tau), on the plain
    two-shape front and on a still crease shot"""
    s, L, m, d, q0 = scene
    c, size = geom(L, m, d, "mm3")
    try:
        s.set_reposition(False)
        front = spread_fixed(sweep(s, np.array([-1.0, 0.0, 0.0]), lambda gap: c + np.array([size[0] + R + gap, 0.0, 0.0]), q0), s)
        crease = spread_fixed(crease_shots(s, L, m, d, q0, 55, held(s, q0), "still"), s, CREASE_SPEEDS)
    finally:
        s.set_reposition(True)
    print("\nwithout the repositioning, position spread at the fixed time: front " + ", ".join(f"{v} m/s {a:.4f}" for v, (a, _) in front.items())
          + "; crease 55 deg still " + ", ".join(f"{v} m/s {a:.4f}" for v, (a, _) in crease.items()))
    assert max(a for a, _ in front.values()) > TOL and max(a for a, _ in crease.values()) > TOL


TWO_ROUND_DRIFT = (1.0, 0.0, -4.0)   # a head moving down fast into the ball: both touches within the substep before its start


def test_two_round_sweep(scene):
    """sequential rounds inside one substep: the held body moving at TWO_ROUND_DRIFT, the ball at 55 degrees upward into the mm2 / mm3
    crease at 16 and 20 m/s, where both touches can fall in the substep before the impact phase: some shots fire two rounds in one
    substep, the fired contacts end no deeper, the cap is never reached; the phase spreads are reported here and tested as the body's
    discretization in test_spread_converges_in_h (inside one substep no soft dynamics act between two rounds)"""
    s, L, m, d, q0 = scene
    c, size = geom(L, m, d, "mm3", LIFT)
    th = np.radians(55.0)
    u = np.array([-np.cos(th), 0.0, np.sin(th)])
    aim = c + np.array([size[0] + R, 0.0, 0.0])
    speeds = (16.0, 20.0)
    out = sweep(s, u, lambda gap: aim - gap * u, q0, lift=LIFT, drift=TWO_ROUND_DRIFT, speeds=speeds, gap0=0.06, tau=held(s, q0))
    sp, sf = spread(out, speeds), spread_fixed(out, s, speeds)
    multi = sum(o[3] >= 2 for o in out)
    print(f"\ntwo-round sweep: {multi} of {len(out)} shots fired two rounds in one substep; " + "; ".join(
        f"{v} m/s outgoing velocity spread {a:.5f}, impulse spread {b:.5f}, at the fixed time position {sf[v][0]:.5f}, velocity "
        f"{sf[v][1]:.5f}" for v, (a, b) in sp.items()))
    assert multi > 0, "no shot fired two rounds in one substep"
    assert sum(o[4] for o in out) == 0 and max(o[5] for o in out) <= 1e-6


def geom_index(L, name):
    return [i for i, g in enumerate(L["geoms"]) if g.get("name") == name][0]


def test_touch_at_the_start_is_the_staged_impulse(scene):
    """the ball above mm3's crown, lowered until mm3's staged distance is about -1e-12 (bisection; mm3 its only contact), approaching
    at 5 m/s: tau about 0, and the impulse equals the one of its staged rows (the rule before first touch: A = J M^-1 J', b = S J v,
    the reference's Coulomb impulse) to rounding"""
    s, L, m, d, q0 = scene
    c, size = geom(L, m, d, "mm3")
    nv, g3 = s.nv, geom_index(L, "mm3")

    def state(z):
        return np.r_[q0, c + np.array([0.0, 0.0, z]), [1.0, 0.0, 0.0, 0.0]]

    def mm3_dist(z):
        con = s.island(state(z), np.zeros(nv + 6))["con"]
        k = [i for i, g in enumerate(con["geom"]) if int(g) == g3]
        return con["dist"][k[0]] if k else 1.0

    lo, hi = size[2] + R - 0.05, size[2] + R + 0.10   # mm3 penetrated at lo, apart at hi
    assert mm3_dist(lo) < 0.0 < mm3_dist(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if mm3_dist(mid) < -1e-12 else (lo, mid)
    q = state(lo)
    con = s.island(q, np.zeros(nv + 6))["con"]
    assert [int(g) for g in con["geom"]] == [g3], "mm3 is not the ball's only contact at its crown"
    v = np.zeros(nv + 6)
    v[nv:nv + 3] = [0.0, 0.0, -5.0]
    rows, dist = s.contact_rows(q, 0, 0)
    assert -1e-9 < dist < 0.0, dist
    v1, nf, _, conv, p = s.impact(q, v)
    assert conv and nf == 1 and s.last_impact_rounds == 1 and s.last_impact_capped == 0
    assert 0.0 <= s.last_impact_tau[0] < 1e-9, s.last_impact_tau
    M = np.zeros((nv + 6, nv + 6))
    M[:nv, :nv] = s.smooth(q[:s.nq], v[:nv])["M"]
    M[nv:nv + 3, nv:nv + 3] = np.eye(3) * MASS
    M[nv + 3:, nv + 3:] = np.diag(BALL.inertia)
    A0 = rows @ np.linalg.solve(M, rows.T)
    e = IMPACT["impact"]["restitution"]
    p0, _, ok = s.coulomb(A0, np.array([1.0 + e, 1.0, 1.0]) * (rows @ v), [IMPACT["impact"]["friction"]])
    assert ok
    err = np.abs(p - p0).max() / np.abs(p0).max()
    print(f"\ntau {s.last_impact_tau[0]:.2e} s; the impulse against the staged rows' {err:.2e} (relative)")
    assert err < 1e-8, (p, p0)


def test_group_tolerance_sensitivity(scene):
    """the two-shape sweep's outcomes at the group tolerance 1e-8 ... 1e-3 m: the same (to 1e-6 of the incoming speed) from the
    float32 distance error (about 1e-7) up to 1e-4 m, below the shapes' touch separation (mm2 ahead of mm3 by a few millimetres)"""
    s, L, m, d, q0 = scene
    c, size = geom(L, m, d, "mm3")
    direction = np.array([-1.0, 0.0, 0.0])
    res = {}
    try:
        for dg in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            s.set_touch_gap(dg)
            res[dg] = sweep(s, direction, lambda gap: c + np.array([size[0] + R + gap, 0.0, 0.0]), q0)
    finally:
        s.set_touch_gap(KTOUCHGAP)
    ref = np.array([o[1] for o in res[KTOUCHGAP]])
    dev = {dg: float(np.abs(np.array([o[1] for o in out]) - ref).max() / SPEEDS[0]) for dg, out in res.items()}
    print("\nthe group tolerance (m) against the outgoing velocities at kTouchGap: "
          + ", ".join(f"{dg:.0e}: {x:.2e}" for dg, x in dev.items()) + "; the sweep's spread per tolerance: "
          + ", ".join(f"{dg:.0e}: {max(a for a, _ in spread(out).values()):.4f}" for dg, out in res.items()))
    assert all(dev[dg] < 1e-6 for dg in (1e-7, 1e-6, 1e-5, 1e-4)), dev


def test_planted_wedge_reaches_the_cap():
    """a planted wedge: the ball between two heavy spheres (0.5 m, 1e6 kg, 2 mm into each, far from the body), shot across at 16 m/s.
    Each round fires the one it now closes on, at the same event (the other is in contact there); at e = 0.9 it still closes at
    16 x 0.9^20 = 1.9 m/s after twenty, so the twenty slots are spent with a contact still closing: the cap, counted by the impact
    phase and by the substep, the contact left in the soft solve"""
    s, L, _, _, _ = TB.build()
    wall = [Object.sphere(f"wall{k}", radius=0.5, mass=1e6, inertia="solid") for k in (0, 1)]
    bouncy = dict(IMPACT, impact=dict(IMPACT["impact"], restitution=0.9))
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="wall0", **bouncy),
             dict(object="sphere0", with_="wall1", **bouncy)]
    L2, oo = lay(s, [BALL] + wall, pairs)
    s.set_objects(L2, oo)
    off = 0.5 + R - 0.002
    q = np.r_[TB.standing(L), [3.0, 0.0, 1.2], [1.0, 0.0, 0.0, 0.0], [3.0, -off, 1.2], [1.0, 0.0, 0.0, 0.0],
              [3.0, off, 1.2], [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 18)
    v[s.nv:s.nv + 3] = [0.0, 16.0, 0.0]
    v1, nf, _, conv, p = s.impact(q, v)
    print(f"\nthe wedge: {nf} fired over {s.last_impact_rounds} rounds (rounds {list(s.last_impact_round)}), {s.last_impact_capped} left "
          f"closing; the ball leaves at {v1[s.nv:s.nv + 3]}")
    assert conv and nf == 20 and s.last_impact_rounds == 20 and s.last_impact_capped >= 1
    assert list(s.last_impact_round) == list(range(20))
    _, _, _, st = s.substep(q, v, np.zeros(s.nv + 18))
    assert st[6] == 20 and st[7] >= 1, st


def test_stacked_objects_take_rounds():
    """two objects alone take later rounds: two balls stacked 2 m from the body (the lower one 0.3 mm into the floor at rest, the upper
    one 0.3 mm into it falling at 5 m/s), every pair on the impact law at restitution 0.3. The first round fires the object pair alone (the lower
    ball's floor contact is not closing yet); the pair's impulse drives the lower ball down, so its floor contact closes and fires in
    the next round, and the rounds go on until nothing closes (the base commit fired the pair once and left the floor contact to the
    soft solve: a multi-object impact is not the base's). At the end every fired contact separates or closes slower than the impact
    speed, the cap not reached, and the substep reports the same rounds"""
    s, L, _, _, _ = TB.build()
    r2 = 0.09
    low = Object.sphere("sphere1", radius=r2, mass=0.3, inertia="shell")
    soft = dict(IMPACT, impact=dict(IMPACT["impact"], restitution=0.3))
    pairs = [dict(object="sphere0", with_="floor", **soft), dict(object="sphere1", with_="floor", **soft),
             dict(object="sphere0", with_="sphere1", **soft)]
    L2, oo = lay(s, [BALL, low], pairs)
    s.set_objects(L2, oo)
    zl = r2 - 3e-4
    q = np.r_[TB.standing(L), [2.0, 0.5, zl + r2 + R - 3e-4], [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, zl], [1.0, 0.0, 0.0, 0.0]]
    v = np.zeros(s.nv + 12)
    v[s.nv + 2] = -5.0
    v1, nf, _, conv, p = s.impact(q, v)
    who, rnd = [int(x) for x in s.last_impact_who], [int(x) for x in s.last_impact_round]
    vn = [float(s.last_impact_rows[3 * f] @ v1) for f in range(nf)]
    print(f"\nthe stack: {nf} fired over {s.last_impact_rounds} rounds, who {who}, rounds {rnd}; the fired contacts' final normal "
          f"speeds {np.round(vn, 4).tolist()}; the balls leave at {v1[s.nv + 2]:.4f} and {v1[s.nv + 8]:.4f} m/s")
    assert conv and s.last_impact_capped == 0 and s.last_impact_rounds >= 2
    assert who[0] == -3 and rnd[0] == 0 and rnd.count(0) == 1, (who, rnd)   # round 1: the pair (object 0's, against object 1)
    assert who[1] == -1 and rnd[1] == 1, (who, rnd)                          # round 2: the lower ball's floor contact
    assert min(vn) >= -soft["impact"]["speed"], vn
    _, _, _, st = s.substep(q, v, np.zeros(s.nv + 12))
    assert st[6] == s.last_impact_rounds and st[7] == 0, st


def test_touch_gap_is_ten_float_errors():
    """kTouchGap against the staged distance's float32 error at a body's scale (tests/touch_gap_err.cpp: 200,000 placements of a
    0.11 m ball 0-25 mm into a head-sized ellipsoid 1.6 m up and into a toe-sized capsule, every input rounded to float32)"""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    core = ROOT / "diffneusim" / "core"
    exe = pathlib.Path(__file__).with_name("touch_gap_err.bin")
    subprocess.run([cxx, "-std=c++17", "-O2", "-ffp-contract=off", f"-I{core}", f"-I{core / 'include'}", "-o", str(exe),
                    str(pathlib.Path(__file__).with_name("touch_gap_err.cpp"))], check=True)
    try:
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    finally:
        exe.unlink()
    worst = max(float(ln.split("max |dist_f32 - dist_f64| ")[1].split(" m")[0]) for ln in out.splitlines() if "max |dist_f32" in ln)
    print("\n" + out.strip())
    assert worst * 10.0 <= KTOUCHGAP * 1.0001, (worst, KTOUCHGAP)
