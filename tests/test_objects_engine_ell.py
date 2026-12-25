"""The elliptic cone in the coupled solve (core/soft/gpu/objx14.cuh's cones in l3.cuh's solve)
on the CPU engine's objects build (core/cpu_engine/x14_cpu.cpp: the GPU code on the host) against the CPU reference (law14.h
build_island with newton.h's cone), M356C with a sphere whose floor pair and body pairs are soft and elliptic (the impact law's soft-law parameters at
round values in MuJoCo's direct form, solref and solreffriction).
  - one coupled substep from each of tests/test_objects_body.py's 40 placements, muscles off: float64 to the solve's tolerance where
    both solves stopped on a test, the engine's coupling and rows the reference's
  - float32 against the float64 reference within 1e-4, where both solves stopped on a test

    python -m pytest tests/test_objects_engine_ell.py -q -s      (needs a C++ compiler; mujoco 3.16.0 for the placements)
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytest.importorskip("mujoco")

import test_objects_body as TB  # noqa: E402
import test_objects_engine_cpu as TE  # noqa: E402
from diffneusim.engine import cpu_lib, objects14_gpu, x14cpu  # noqa: E402
from diffneusim.model import body_info  # noqa: E402
from diffneusim.objects import from_model, layout_model  # noqa: E402

def fmax(*xs):
    """max, refusing a non-finite value (a NaN compares false and would leave the max unchanged)"""
    assert all(np.isfinite(x) for x in xs), xs
    return max(xs)


ELL = dict(law="soft", cone="elliptic", friction=0.7, solref=[-10000.0, -1000.0],
           solreffriction=[-1.0, -350.0], margin=0.002)


@pytest.fixture(scope="module")
def eng():
    s, L, _, m, G = TB.build()
    jm = {"objects": [TB.SPHERE.declaration()],
          "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **ELL), dict(object="sphere0", **{"with": "body"}, **ELL)]}
    o, _, pp = from_model(jm, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    info = body_info("M356C-SRC")
    libo = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"], no_varinit=TE.NO_VARINIT)
    tabs = (np.asarray(objects14_gpu.pack(lay, L), np.float64), np.array([0, len(lay[0]["body_geoms"])], np.int32),
            np.asarray(lay[0]["body_geoms"], np.int32))
    return dict(s=s, L=L, lay=lay, P=list(TB.placements(s, L, m, G)), libo=libo, case=str(info["case"]), tabs=tabs)


def test_coupled_elliptic_substep_against_reference(eng):
    E = x14cpu.X14Cpu(eng["libo"], eng["case"], 1)
    s = eng["s"]
    worst, ncpl, nconv, ncone = 0.0, 0, 0, 0
    for q, v, gt in eng["P"]:
        w = np.zeros_like(v)
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, eng, q, v, w)
        q1, v1, w1, stc = s.substep(q, v, w)
        isl = s.island(q, v)
        assert (cpl[0, 0, 0] != 0) == (isl["n"] > s.nv), "the engine's coupling is the reference's"
        assert int(st[0, 0, 0, 1]) == isl["aref"].size, ("the engine's rows are the island's", int(st[0, 0, 0, 1]), isl["aref"].size)
        ncpl += int(cpl[0, 0, 0] != 0)
        ncone += len(isl["cones"]["row0"])
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:   # both solves stopped on a test
            nconv += 1
            sc = max(1.0, np.abs(w1).max())
            worst = fmax(worst, np.abs(w1e - w1).max() / sc, np.abs(v1e - v1).max(), np.abs(q1e - q1).max())
    print(f"\ncoupled elliptic substeps: {ncpl} of {len(eng['P'])} ({ncone} elliptic contacts); engine vs reference where both "
          f"converged ({nconv}) {worst:.2e}")
    assert ncpl == len(eng["P"]) and nconv >= 20 and ncone >= 40
    assert worst < 1e-8, worst


def test_coupled_elliptic_warm_start_free(eng):
    """the coupled elliptic solve's result is its warm start's no more than the stopping tests allow, where every solve stopped on a
    test: a regression test of l3's zone-stable stop (kFlagLanded), which fired after a Newton step had taken a contact from the cone
    zone to the top zone (a move no row bit records) and returned that iterate, 0.5 m/s off the optimum. The CPU engine at the cap 50
    (no solve stops at it), the 40 placements with the muscles on as a reset leaves them (the fibres at equilibrium from l_opt,
    activation 0.5 (tanh(-1.5) + 1), excitation 0.1) chained over 15 substeps, one per call (only there is a substep's warm start its
    own input), each substep again from its start with the object's warm start zeroed and with every warm start zeroed.
    Measured: with the landed stop as it was, 2.7e-2; fixed, 3.2e-8 at the model's tolerance 1e-12 (a cone-zone solve ends on
    MuJoCo's tolerance tests; 5.2e-9 at 1e-14), where soft pyramidal pairs (no cone zone: every stop exact) give 1e-15. Bound 1e-6"""
    info = body_info("M356C-SRC")
    lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1", "-DD16_X14_ITERATIONS=50"], no_varinit=TE.NO_VARINIT)
    E = x14cpu.X14Cpu(lib, eng["case"], 1)
    nq, nv = eng["s"].nq, eng["s"].nv
    lopt = np.asarray(x14cpu.KG.load_case(eng["case"])["lopt"], np.float64)[None, :]
    a0 = np.full((1, E.nm), 0.5 * (np.tanh(-1.5) + 1.0))
    u = np.full((1, E.nm), 0.1)
    worst, ncmp, ncap, diffs = 0.0, 0, 0, []
    for q, v, gt in eng["P"]:
        w = np.zeros_like(v)
        lce, a = E.equil(q[None, :nq], lopt.copy(), a0, dt=0.002), a0.copy()   # a start state (8 rounds at 2 ms), not the model's reset
        for _ in range(15):
            (q1, v1, w1), outs, _, cpl, st, fl = TE.run(E, eng, q, v, w, steps=1, nsub=1, parts=15, lce=lce, a=a, u=u)
            wo = w.copy()
            wo[nv:] = 0.0
            for w2 in (wo, np.zeros_like(w)):
                (q2, v2, _), _, _, _, st2, _ = TE.run(E, eng, q, v, w2, steps=1, nsub=1, parts=15, lce=lce, a=a, u=u)
                if st[..., 5].any() or st2[..., 5].any():
                    ncap += 1
                    continue
                ncmp += 1
                d = fmax(np.abs(q2 - q1).max(), np.abs(v2 - v1).max() / max(1.0, np.abs(v1).max()))
                diffs.append((d, gt, int(cpl.max()), int(st[..., 2].max()), int(st2[..., 2].max())))
                worst = max(worst, d)
            q, v, w, lce, a = q1, v1, w1, outs[3].copy(), outs[4].copy()
    dd = np.array([x[0] for x in diffs])
    top = sorted(diffs, reverse=True)[:5]
    print(f"\ncoupled elliptic substeps from two warm starts each: {ncmp} compared (both solves stopped on a test; {ncap} with a capped "
          f"solve), difference median {np.median(dd):.2e}, p99 {np.percentile(dd, 99):.2e}, max {worst:.2e}; the largest (difference, "
          f"geom type, coupled, iterations each): {[(f'{x[0]:.1e}', *x[1:]) for x in top]}")
    assert ncmp >= 1000 and worst < 1e-6, (ncmp, worst)


def test_coupled_elliptic_float32(eng):
    E = x14cpu.X14Cpu(eng["libo"], eng["case"], 0)
    s = eng["s"]
    worst, nconv = 0.0, 0
    for q, v, gt in eng["P"]:
        w = np.zeros_like(v)
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, eng, q, v, w)
        q1, v1, w1, stc = s.substep(q, v, w)
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:   # both stopped on a test (a capped solve stops off the optimum)
            nconv += 1
            worst = fmax(worst, np.abs(w1e - w1).max() / max(1.0, np.abs(w1).max()), np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()))
    print(f"\nfloat32 coupled elliptic substeps against the float64 reference where both converged ({nconv}): {worst:.2e} (relative)")
    assert nconv >= 10   # (float32 Newton reaches the model's cap of 6 iterations more often than float64)
    assert worst < 1e-4, worst


IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)


@pytest.fixture(scope="module")
def eng_f3():
    s, L, _, m, G = TB.build()
    jm = {"objects": [TB.SPHERE.declaration()],
          "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **IMPACT), dict(object="sphere0", **{"with": "body"}, **IMPACT)]}
    o, _, pp = from_model(jm, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    info = body_info("M356C-SRC")
    libo = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"], no_varinit=TE.NO_VARINIT)
    tabs = (np.asarray(objects14_gpu.pack(lay, L), np.float64), np.array([0, len(lay[0]["body_geoms"])], np.int32),
            np.asarray(lay[0]["body_geoms"], np.int32))
    return dict(s=s, L=L, lay=lay, P=list(TB.placements(s, L, m, G)), libo=libo, case=str(info["case"]), tabs=tabs)


def test_coupled_f3_substep_against_reference(eng_f3):
    """The impact law's impact on the coupled path (objx14.cuh obj_impact: the object driven into the body geom at 6 m/s, then also along it, and a
    hand pressed 8 and 12 mm onto the ball pushing into it at 1 m/s): one substep from each state against the CPU reference
    (law14.h impact_phase, then the island), where both solves stopped on a test. Regression: the engine's projected Gauss-Seidel
    stopped at 200 sweeps (the CPU reference's cap is 20,000), so an impulse needing more took an unconverged impulse (8e-2 off the
    reference); the hand's group (8 to 13 contacts in one round) needs over 400 sweeps"""
    e = eng_f3
    E = x14cpu.X14Cpu(e["libo"], e["case"], 1)
    s = e["s"]
    states = []
    for q, v, gt in e["P"]:
        isl = s.island(q, v)
        nrm, tan = isl["con"]["frame"][0, 0], isl["con"]["frame"][0, 1]
        for drive in (6.0 * nrm + np.array([0.5, -0.3, 0.2]), 3.0 * nrm + 6.0 * tan):
            vv = v.copy()
            vv[s.nv:s.nv + 3] = drive
            states.append((q, vv, False))
    R = TB.SPHERE.size[0]
    for pen in (0.008, 0.012):   # the fused hand's finger segments on the ball (the back of the hand at y 0.222 near x -0.075)
        q = np.r_[TB.standing(e["L"]), [-0.075, 0.222 + R - pen, 0.75], [1.0, 0.0, 0.0, 0.0]]
        vv = np.zeros(s.nv + 6)
        vv[1] = 1.0   # the body moving rigidly into the ball (the root's world velocity)
        states.append((q, vv, True))
    worst, nfired, nconv, n, sweeps = 0.0, 0, 0, 0, 0
    for q, vv, hand in states:
        w = np.zeros_like(vv)
        _, nf, sw, conv, _ = s.impact(q, vv)
        assert conv
        nfired += nf
        if hand:
            sweeps = max(sweeps, sw)
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, e, q, vv, w)
        assert not (fl & ~np.uint32(4)).any(), ("no world held (only the Newton cap's flag 4: compared where both stopped)", fl)
        q1, v1, w1, stc = s.substep(q, vv, w)
        n += 1
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:
            nconv += 1
            sc = max(1.0, np.abs(w1).max())
            worst = fmax(worst, np.abs(w1e - w1).max() / sc, np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()), np.abs(q1e - q1).max())
    print(f"\ncoupled impact-law substeps: {n} ({nfired} fired contacts, the hand's impulses up to {sweeps} sweeps); engine vs reference where "
          f"both converged ({nconv}) {worst:.2e}")
    assert nfired >= 40 and nconv >= 40
    assert sweeps > 400, sweeps   # the regression's impulses: well past the old cap
    assert worst < 1e-8, worst


def floor_and_foot(TB, L, m, n=12):
    """n states with the sphere 1.5 mm into the floor, sinking at 0.6 m/s (closing faster than the impact speed, in contact over the
    whole substep back), and 0.3 mm into a foot geom of the standing pose, moving into it at 3 m/s (a fresh touch 0.1 ms back): the
    foot's touch is the event and the floor, in contact there, fires with it, one group of a floor and a body contact"""
    import mujoco
    rng = np.random.default_rng(7)
    d = mujoco.MjData(m)
    q0 = TB.standing(L)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "sphere0")
    R = TB.SPHERE.size[0]
    d.qpos[:] = TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
    mujoco.mj_kinematics(m, d)
    body = [i for i, g in enumerate(L["geoms"]) if g["body"] > 0]
    gm_of = {i: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, L["geoms"][i]["name"]) for i in body}
    feet = [i for i in body if d.geom_xpos[gm_of[i]][2] < 0.06]
    assert feet, "the standing pose's foot geoms"
    out = []
    while len(out) < n:
        gi = int(rng.choice(feet))
        c = d.geom_xpos[gm_of[gi]].copy()
        a = rng.uniform(0.0, 2 * np.pi)
        u = np.array([np.cos(a), np.sin(a), 0.0])

        def dist(t):
            d.qpos[m.nq - 7:m.nq - 4] = [c[0] + t * u[0], c[1] + t * u[1], R - 1.5e-3]
            mujoco.mj_kinematics(m, d)
            return mujoco.mj_geomDistance(m, d, gid, gm_of[gi], 1.0, None)
        lo, hi = 0.0, 0.6
        if dist(lo) > -3e-4:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dist(mid) < -3e-4 else (lo, mid)
        dist(hi)
        if min(mujoco.mj_geomDistance(m, d, gid, gm_of[g], 1.0, None) for g in body) < -0.005:
            continue
        q = np.r_[q0, c[0] + hi * u[0], c[1] + hi * u[1], R - 1.5e-3, 1.0, 0.0, 0.0, 0.0]
        v = np.r_[np.zeros(L["nv"]), -3.0 * u[0], -3.0 * u[1], -0.6, 0.0, 0.0, 0.0]
        out.append((q, v))
    return out


def test_coupled_f3_floor_and_body_together(eng_f3):
    """regression: the sphere's floor contact and its body contact fire in the same impulse (floor_and_foot: one group). The
    engine's impulse once put each fired contact at its place in the impulse's order by one index per lane while a lane held both its
    staged body contact and its object's floor contact, so the second overwrote the first and both took one place"""
    import test_objects_body as TB
    e = eng_f3
    E = x14cpu.X14Cpu(e["libo"], e["case"], 1)
    s, L = e["s"], e["L"]
    _, _, _, m, _ = TB.build()
    worst, nboth, nconv = 0.0, 0, 0
    for q, v in floor_and_foot(TB, L, m):
        w = np.zeros_like(v)
        _, nf, _, conv, _ = s.impact(q, v)
        assert conv
        rows = s.last_impact_rows
        floor_rows = int(sum(np.abs(rows[3 * f, :s.nv]).max() == 0.0 for f in range(nf)))
        nboth += int(nf >= 2 and floor_rows >= 1 and nf - floor_rows >= 1)
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, e, q, v, w)
        assert not (fl & ~np.uint32(4)).any(), fl
        q1, v1, w1, stc = s.substep(q, v, w)
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:
            nconv += 1
            worst = fmax(worst, np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()), np.abs(q1e - q1).max())
    print(f"\nfloor and body contacts firing together: {nboth} of 12 states; engine vs reference where both converged ({nconv}) {worst:.2e}")
    assert nboth >= 6 and nconv >= 4
    assert worst < 1e-8, worst


def test_coupled_f3_float32(eng_f3):
    e = eng_f3
    E = x14cpu.X14Cpu(e["libo"], e["case"], 0)
    s = e["s"]
    worst, nconv = 0.0, 0
    for q, v, gt in e["P"]:
        isl = s.island(q, v)
        vv = v.copy()
        vv[s.nv:s.nv + 3] = 6.0 * isl["con"]["frame"][0, 0]
        w = np.zeros_like(vv)
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, e, q, vv, w)
        q1, v1, w1, stc = s.substep(q, vv, w)
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:   # both stopped on a test
            nconv += 1
            worst = fmax(worst, np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()))
    print(f"\nfloat32 coupled impact-law substeps against the float64 reference where both converged ({nconv}): {worst:.2e} (relative)")
    assert nconv >= 10   # (float32 Newton reaches the model's cap of 6 iterations more often than float64)
    assert worst < 1e-4, worst


@pytest.fixture(scope="module")
def eng_pp():
    """per pair: the sphere's floor pair soft and elliptic (ELL), its body pairs on the impact law (the engine's body-pair block)"""
    s, L, _, m, G = TB.build()
    jm = {"objects": [TB.SPHERE.declaration()],
          "object_pairs": [dict(object="sphere0", **{"with": "floor"}, **ELL), dict(object="sphere0", **{"with": "body"}, **IMPACT)]}
    o, _, pp = from_model(jm, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    info = body_info("M356C-SRC")
    libo = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD", "-DD16_X14_OBJ=1"], no_varinit=TE.NO_VARINIT)
    tabs = (np.asarray(objects14_gpu.pack(lay, L), np.float64), np.array([0, len(lay[0]["body_geoms"])], np.int32),
            np.asarray(lay[0]["body_geoms"], np.int32))
    return dict(s=s, L=L, lay=lay, P=list(TB.placements(s, L, m, G)), libo=libo, case=str(info["case"]), tabs=tabs)


def test_coupled_per_pair_against_reference(eng_pp):
    """the floor pair's and the body pairs' parameters apart: the sphere's body contacts on the impact law (driven in at 6 m/s: they fire), its floor
    contact soft elliptic (on the floor beside a foot: its rows only), one substep against the CPU reference where both solves stopped"""
    e = eng_pp
    E = x14cpu.X14Cpu(e["libo"], e["case"], 1)
    s, L = e["s"], e["L"]
    _, _, _, m, _ = TB.build()
    states = []
    for q, v, gt in e["P"]:
        isl = s.island(q, v)
        vv = v.copy()
        vv[s.nv:s.nv + 3] = 6.0 * isl["con"]["frame"][0, 0] + np.array([0.5, -0.3, 0.2])
        states.append((q, vv))
    states += floor_and_foot(TB, L, m)
    worst, nconv, nfired, nfloor = 0.0, 0, 0, 0
    for q, v in states:
        w = np.zeros_like(v)
        _, nf, _, conv, _ = s.impact(q, v)
        assert conv
        nfired += nf
        rows = s.last_impact_rows
        nfloor += int(sum(np.abs(rows[3 * f, :s.nv]).max() == 0.0 for f in range(nf)))
        (q1e, v1e, w1e), _, _, cpl, st, fl = TE.run(E, e, q, v, w)
        assert not (fl & ~np.uint32(4)).any(), fl
        q1, v1, w1, stc = s.substep(q, v, w)
        if int(st[0, 0, 0, 5]) == 0 and int(stc[5]) == 0:
            nconv += 1
            worst = fmax(worst, np.abs(w1e - w1).max() / max(1.0, np.abs(w1).max()), np.abs(v1e - v1).max() / max(1.0, np.abs(v1).max()),
                         np.abs(q1e - q1).max())
    print(f"\nper pair (floor soft elliptic, body by the impact law): {len(states)} substeps, {nfired} fired contacts ({nfloor} on the floor); engine vs "
          f"reference where both converged ({nconv}) {worst:.2e}")
    assert nfired >= 40 and nfloor == 0 and nconv >= 20
    assert worst < 1e-8, worst
