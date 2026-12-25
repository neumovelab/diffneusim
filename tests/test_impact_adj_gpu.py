"""The impact phase in reverse on the GPU (core/soft/x14adj/impact14_adj.h, core/soft/gpu/adj14.cuh, core/soft/gpu/adj14_mus.cuh):
  - multi-round, multi-contact, frictionless (impact.friction = 0) and two-object shared-timeline impact states on M356C-SRC,
    testing both the forward step against the CPU reference (law14.h substep_with_objects) and diff.step's float64 full input
    cotangent (gq, gv) against Richardson central differences of the engine's forward:
      * the single-sphere shots (mm3's crown, angled capsule end cap, mm2 / mm3 head front, turning/drifting body)
      * the two-round moving crease, both sides of its round boundary, the head pair with a penetrating contact in round 0,
        a two-crossing head group at the model's touch gap, the floor drop, a body contact after a floor round, and the grounded kick
      * frictionless impact (impact.friction = 0): vertical floor drop (sticking at mf = 0) and an angled head group (sliding at mf = 0)
      * two active spheres sharing one timeline (objects = 2): one ball hitting the head while the second drops onto the floor at an
        earlier or later event in the same substep

    python -m pytest tests/test_impact_adj_gpu.py -q -s      (needs a CUDA GPU and mujoco==3.16.0)
"""
import math
import pathlib
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
mujoco = pytest.importorskip("mujoco")

import test_impact_adj as TA  # noqa: E402
import test_impact_timeline as TL  # noqa: E402
import test_impact_touch as T  # noqa: E402
from diffneusim.objects import Object, from_model, layout_model, write_model  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    """Standing scene with the 6 boundary hinge coordinates nudged 0.05 rad inside their feasible range so finite-difference steps over
    a 5-substep coupled control step do not straddle M356C-SRC's exact-zero joint-limit boundaries."""
    s, L, _, m, _ = T.TB.build()
    L2, oo = T.lay(s, [T.BALL], [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere0", with_="body", **T.IMPACT)])
    s.set_objects(L2, oo)
    q0 = T.TB.standing(L).copy()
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
        if abs(q0[qa] - lo_all) < 1e-3:
            q0[qa] = lo_all + 0.05
        elif abs(q0[qa] - hi_all) < 1e-3:
            q0[qa] = hi_all - 0.05
    d = mujoco.MjData(m)
    d.qpos[:] = T.TB.to_full(L, m, np.r_[q0, [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
    mujoco.mj_kinematics(m, d)
    return s, L, m, d, q0


def _make_dn_model(objs, pairs):
    import diffneusim as dn
    path = pathlib.Path(tempfile.mkdtemp()) / "impact_adj_gpu.dnmodel"
    return dn.Model.load(write_model(path, "M356C-SRC", objs, pairs))


def _make_cpu_ref(objs, pairs):
    s, L, _, _, _ = T.TB.build()
    decls = [o.declaration() for o in objs]
    p_json = [dict(
        {k: v for k, v in p.items() if k != "with_"},
        **{"with": p["with_"]},
    ) for p in pairs]
    o, _, pp = from_model({"objects": decls, "object_pairs": p_json}, L)
    lay, oo = layout_model(o, pp, s.nq, s.nv, L)
    s.set_objects(lay, oo)
    return s, L


def _obj_dict(d, qq, vv, ww, n, nqb, nvb, ko):
    return dict(
        q=qq[:, nqb:].reshape(n, ko, 7).clone(),
        v=vv[:, nvb:].reshape(n, ko, 6).clone(),
        warm=ww[:, nvb:].reshape(n, ko, 6).clone(),
        active=d.object_active,
        pk=d.object_pk,
        goff=d.object_goff,
        geoms=d.object_geoms,
    )


def _reset_states(dn, m, states, obj_names):
    dt = torch.float64
    n = len(states)
    d = dn.Data(m, n=n, dtype=dt)
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([p[0] for p in states]), dtype=dt, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in states]), dtype=dt, device="cuda")
    a0 = torch.full((n, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
    objs = {}
    for k, name in enumerate(obj_names):
        qo = q[:, nqb + 7 * k:nqb + 7 * (k + 1)]
        vo = v[:, nvb + 6 * k:nvb + 6 * (k + 1)]
        objs[name] = dict(pos=qo[:, :3], quat=qo[:, 3:7], linvel=vo[:, :3], angvel=vo[:, 3:6])
    dn.reset(m, d, q[:, :nqb], act=a0, objects=objs)
    d.v[:, :nvb] = v[:, :nvb]
    return d


def _check_batch(label, m, s_ref, states, obj_names, dirs_per_world=6, seed=17, eps=1e-6):
    import diffneusim as dn
    dt = torch.float64
    ko = len(obj_names)
    d = _reset_states(dn, m, states, obj_names)
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")

    # 1. Verify each state fires an impact at substep 0 and matches the CPU reference when unconverged solves are absent.
    for idx, (qi, vi) in enumerate(states):
        _, nf, _, _, _ = s_ref.impact(qi, vi)
        assert nf > 0, f"{label}[{idx}]: expected an impact at substep 0"

    rng = np.random.default_rng(seed)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")

    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    q1, v1, _, _, _ = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    loss = (q1 * cq).sum() + (v1 * cv).sum()
    gq, gv = torch.autograd.grad(loss, (q, v))
    tape.reset()
    capped_tape = {w for e in tape.capped for w in e["worlds"]}

    def f_step(qq, vv):
        lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
        obj = _obj_dict(d, qq, vv, warm, n, nqb, nvb, ko)
        o = d.engine.control_step(
            qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(),
            lce, act, u, obj=obj,
        )
        qq_out = torch.cat([o["qpos"], obj["q"].reshape(n, 7 * ko)], 1)
        vv_out = torch.cat([o["qvel"], obj["v"].reshape(n, 6 * ko)], 1)
        cap = (o["stats"][:, :, 5] > 0).any(1)
        fl = o["flags"]
        assert not (fl.cpu().numpy() & ~np.uint32(4)).any(), f"{label}: unexpected engine flags {fl.cpu().numpy()}"
        return (qq_out * cq).sum(1) + (vv_out * cv).sum(1), cap, qq_out, vv_out

    # Compare the GPU forward step directly against the CPU reference (law14.h substep_with_objects, muscles off: parts=14, tau=0)
    # on worlds without a capped solve. Zero engine's tau scratch first since dn.diff.step above filled d.engine.s["tau"]!
    with torch.no_grad():
        d.engine.s["tau"].zero_()
        obj_nm = _obj_dict(d, d.q, d.v, d.warm, n, nqb, nvb, ko)
        o_nm = d.engine.control_step(
            d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(),
            d.lce.clone(), d.act.clone(), torch.zeros_like(u), parts=14, obj=obj_nm,
        )
        qe_nm = torch.cat([o_nm["qpos"], obj_nm["q"].reshape(n, 7 * ko)], 1).cpu().numpy()
        ve_nm = torch.cat([o_nm["qvel"], obj_nm["v"].reshape(n, 6 * ko)], 1).cpu().numpy()
        c_nm = (o_nm["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    for idx, (qi, vi) in enumerate(states):
        a, cap_cpu = (qi.copy(), vi.copy(), np.zeros_like(vi)), False
        for _ in range(m.nsub):
            *a, st = s_ref.substep(*a)
            cap_cpu = cap_cpu or int(st[5]) != 0
        if not cap_cpu and not c_nm[idx]:
            err_fwd = max(np.abs(qe_nm[idx] - a[0]).max(), np.abs(ve_nm[idx] - a[1]).max() / max(1.0, np.abs(a[1]).max()))
            assert err_fwd < 1e-8, f"{label}[{idx}]: GPU forward (parts=14) vs CPU reference mismatch {err_fwd:.2e}"

    with torch.no_grad():
        _, c0, _, _ = f_step(d.q, d.v)
    c0_np = c0.cpu().numpy()

    worst_abs = np.zeros(n)
    fd_scale = np.ones(n)
    any_cap = c0_np.copy() | np.array([w in capped_tape for w in range(n)], dtype=bool)

    for di in range(dirs_per_world):
        dq_np = rng.standard_normal((n, m.nq)) * 0.25
        dv_np = rng.standard_normal((n, m.nv))
        if di == 0:   # pure q perturbation (body + objects)
            dv_np[:] = 0.0
        elif di == 1:   # pure v perturbation (body + objects)
            dq_np[:] = 0.0
        dq = torch.tensor(dq_np, dtype=dt, device="cuda")
        dv = torch.tensor(dv_np, dtype=dt, device="cuda")
        with torch.no_grad():
            fp1, cp1, _, _ = f_step(d.q + eps * dq, d.v + eps * dv)
            fm1, cm1, _, _ = f_step(d.q - eps * dq, d.v - eps * dv)
            fp2, cp2, _, _ = f_step(d.q + 0.5 * eps * dq, d.v + 0.5 * eps * dv)
            fm2, cm2, _, _ = f_step(d.q - 0.5 * eps * dq, d.v - 0.5 * eps * dv)
            d1 = (fp1 - fm1) / (2.0 * eps)
            d2 = (fp2 - fm2) / eps
            fd = (4.0 * d2 - d1) / 3.0
        cap_d = (cp1 | cm1 | cp2 | cm2).cpu().numpy()
        any_cap |= cap_d
        ad = (gq * dq).sum(1) + (gv * dv).sum(1)
        assert torch.isfinite(ad).all() and torch.isfinite(fd).all()
        err = (ad - fd).abs().cpu().numpy()
        fmag = fd.abs().cpu().numpy()
        worst_abs = np.maximum(worst_abs, np.where(cap_d, 0.0, err))
        fd_scale = np.maximum(fd_scale, np.where(cap_d, 1.0, fmag))

    worst_rel = worst_abs / fd_scale

    ok = ~any_cap
    print(f"\n{label}: {int(ok.sum())}/{n} worlds converged in all 5 substeps; max relative error across {dirs_per_world} directions: "
          + ", ".join(f"w{i}={worst_rel[i]:.2e}" + ("(cap)" if any_cap[i] else "") for i in range(n)))
    assert ok.all(), f"{label}: capped Newton solve in worlds {np.where(any_cap)[0].tolist()}"
    assert worst_rel[ok].max() < 5e-6, f"{label}: GPU adjoint misses Richardson FD: {worst_rel}"


def _two_crossing_group_default_gap(scene):
    """A single-round two-contact group on mm2 / mm3 where BOTH contacts cross within the model's default kTouchGap = 1e-6 m and both
    take positive impulse, placed midway between the equal-touch seam and the 1 um group boundary so eps = 2e-7 m stays inside one
    leader's half-band."""
    s, L, m, d, q0 = scene
    c3, s3 = T.geom(L, m, d, "mm3")
    g2, g3 = T.geom_index(L, "mm2"), T.geom_index(L, "mm3")
    v = np.zeros(s.nv + 6)
    v[s.nv:s.nv + 3] = 4.0 * np.array([-np.cos(np.radians(15.0)), 0.0, -np.sin(np.radians(15.0))])
    lo, hi = 0.008, 0.011
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        qm = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.003, 0.0, mid]), [1.0, 0.0, 0.0, 0.0]]
        s.impact(qm, v)
        lead_who = int(s.last_impact_who[list(s.last_impact_lead).index(1)])
        if lead_who == g2:
            lo = mid
        else:
            hi = mid
    # Offset -1.4 um from the equal-time seam: mm2 leads, mm3 lags by ~0.5 um < kTouchGap = 1 um, and both take ~1.7 N s impulse.
    q_grp = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.003, 0.0, mid - 1.4e-6]), [1.0, 0.0, 0.0, 0.0]]
    _, nf, _, _, pimp = s.impact(q_grp, v)
    assert nf == 2 and s.last_impact_rounds == 1 and list(s.last_impact_who) == [g2, g3] and list(s.last_impact_lead) == [1, 0]
    assert (pimp[0::3] > 0.0).all()
    return q_grp, v


def test_gpu_impact_reverse_single_object(scene):
    """All single-sphere impact-law cases from test_impact_adj on the GPU (1-round shots, 2-round moving crease, both sides of the round
    boundary, penetrating + crossing group, two-crossing seam group at default kTouchGap, floor drop, body contact after a floor round,
    and grounded kick)."""
    s, L, m_mj, d_mj, q0 = scene
    states = []
    names = []

    for case, vin, phase in TA.SHOTS:
        if case == "two_shapes_turning":
            cs = T.CASES[case]
            c, size = T.geom(L, m_mj, d_mj, cs["geom"], cs.get("lift", 0.0))
            h = s.L["opt"]["timestep"]
            gap = 0.03 + phase * vin * h
            q, v, w = T.shot(s, q0, c + np.array(cs["offset"](size, gap)), vin * np.asarray(cs["direction"]), cs.get("lift", 0.0),
                             2.5, cs.get("drift"), rewind=(gap - 0.03) / vin)
            q, v = TA.first_impact(s, q, v, w)
        else:
            _, (q, v) = TA.shot_case(scene, case, vin, phase)
        states.append((q.copy(), v.copy()))
        names.append(f"shot_{case}")

    qc, vc = TA.crease_two_rounds(scene)
    states.append((qc.copy(), vc.copy()))
    names.append("two_round_crease")

    # Both sides of the round boundary on the moving crease
    vb = vc[s.nv:s.nv + 3] - vc[0:3]
    two = TA.selection(s, qc, vc)
    lo, hi = 0.0, -3e-4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        qm = qc.copy()
        qm[s.nq:s.nq + 3] += vb * mid
        if TA.selection(s, qm, vc) == two:
            lo = mid
        else:
            hi = mid
    dt_b = TA.BOUND / T.IMPACT["impact"]["speed"]
    for side, dt_s in (("round_bound_2rnd", lo + dt_b), ("round_bound_1rnd", hi - dt_b)):
        qs = qc.copy()
        qs[s.nq:s.nq + 3] += vb * dt_s
        states.append((qs, vc.copy()))
        names.append(side)

    # Penetrating + crossing group on mm2 / mm3
    c3, s3 = T.geom(L, m_mj, d_mj, "mm3")
    qh = np.r_[q0, c3 + np.array([s3[0] + T.R - 0.006, 0.0, 0.02]), [1.0, 0.0, 0.0, 0.0]]
    vh = np.zeros(s.nv + 6)
    vh[s.nv] = -2.0
    states.append((qh, vh))
    names.append("head_pair_penetrating")

    # Floor drop
    h = s.L["opt"]["timestep"]
    p, v0 = TL.back(s, np.array([2.0, 0.5, T.R]), np.array([0.0, 0.0, -6.0]), 0.004 + 0.4 * h)
    qf, vf, wf = T.shot(s, q0, p, v0)
    qf, vf = TA.first_impact(s, qf, vf, wf)
    states.append((qf.copy(), vf.copy()))
    names.append("floor_drop")

    # Body contact after a floor round
    qt, lift, p_toe, _, _, _ = TL.toe_above(s, L, m_mj, d_mj, q0, -3e-4)
    qt, vt, _ = T.shot(s, q0, qt[s.nq:s.nq + 3], 1.0 * p_toe - np.array([0.0, 0.0, 1.0]), lift)
    states.append((qt.copy(), vt.copy()))
    names.append("body_after_floor")

    # Grounded kick
    c_sh, size_sh = T.geom(L, m_mj, d_mj, "sh25")
    ax = d_mj.geom_xmat[mujoco.mj_name2id(m_mj, mujoco.mjtObj.mjOBJ_GEOM, "sh25")].reshape(3, 3)[:, 2]
    pk = np.cross([0.0, 0.0, 1.0], ax)
    pk /= np.linalg.norm(pk)
    pk = pk if pk[0] > 0.0 else -pk
    up = np.array([0.0, 0.0, 1.0])
    th = np.radians(TL.KICK_TILT)
    ndir = -np.cos(th) * pk + np.sin(th) * up
    klift = (T.R - 3e-4) + (T.R + size_sh[0]) * np.sin(th) - c_sh[2]
    ball = c_sh + klift * up - (T.R + size_sh[0]) * ndir
    dl = np.radians(TL.KICK_DOWN)
    drift = 6.0 * (np.cos(dl) * pk - np.sin(dl) * up)
    qk, vk, wk = T.shot(s, q0, ball, np.zeros(3), klift, drift=drift, rewind=0.03 / -float(drift @ ndir) + 0.35 * h)
    qk, vk = TA.first_impact(s, qk, vk, wk, tau=TL.held(s, q0, klift))
    states.append((qk.copy(), vk.copy()))
    names.append("grounded_kick")

    pairs = [dict(object="sphere0", with_="floor", **T.IMPACT), dict(object="sphere0", with_="body", **T.IMPACT)]
    m_dn = _make_dn_model([T.BALL], pairs)
    s_ref, _ = _make_cpu_ref([T.BALL], pairs)
    _check_batch("single-object impact-law reverse (" + ", ".join(names) + ")", m_dn, s_ref, states, ["sphere0"])
    qg, vg = _two_crossing_group_default_gap(scene)
    _check_batch("two-crossing head seam group (default kTouchGap)", m_dn, s_ref, [(qg, vg)], ["sphere0"], eps=2e-7)


def test_gpu_impact_reverse_frictionless(scene):
    """Frictionless impact (impact.friction = 0) on the GPU: normal Signorini with p_t = 0 in both sticking (|u_t| == 0, vertical floor
    drop) and sliding (|u_t| > 0, angled two-contact seam group on mm2 / mm3)."""
    _, L, m_mj, d_mj, q0 = scene
    impact_frictionless = dict(T.IMPACT, impact=dict(T.IMPACT["impact"], friction=0.0))
    pairs = [dict(object="sphere0", with_="floor", **impact_frictionless), dict(object="sphere0", with_="body", **impact_frictionless)]
    s_ref, _ = _make_cpu_ref([T.BALL], pairs)

    # 1. Two-contact seam group with tangential slip (sliding at mf = 0 on both contacts)
    qg, _ = _two_crossing_group_default_gap(scene)
    vg = np.zeros(s_ref.nv + 6)
    vg[s_ref.nv:s_ref.nv + 3] = 4.0 * np.array([-np.cos(np.radians(15.0)), 0.0, -np.sin(np.radians(15.0))])
    _, nf, _, _, pimp = s_ref.impact(qg, vg)
    assert nf == 2 and np.all(pimp[0::3] > 0.0) and np.all(pimp[1::3] == 0.0) and np.all(pimp[2::3] == 0.0)

    # 2. Vertical floor drop (sticking at mf = 0)
    h = s_ref.L["opt"]["timestep"]
    p, v0 = TL.back(s_ref, np.array([2.0, 0.5, T.R]), np.array([0.0, 0.0, -6.0]), 0.004 + 0.4 * h)
    qf, vf, wf = T.shot(s_ref, q0, p, v0)
    qf, vf = TA.first_impact(s_ref, qf, vf, wf)

    m_dn = _make_dn_model([T.BALL], pairs)
    _check_batch("frictionless impact-law reverse (seam sliding + floor sticking)", m_dn, s_ref, [(qg, vg), (qf, vf)], ["sphere0"], eps=2e-7)


def test_gpu_impact_reverse_two_objects_shared_timeline(scene):
    """Two active spheres (objects = 2) sharing one 3-round impact timeline on the GPU: one sphere executes the two-round moving crease
    on mm2 / mm3 while the other sphere drops onto the floor at an intermediate event (tau = 0.8 ms) between the two body rounds, and a
    second world swaps sphere0 and sphere1 so object 1's body contacts carry both bit 28 (object index) and bit 30 (round leader)."""
    s = scene[0]
    ball1 = Object.sphere("sphere1", radius=T.R, mass=T.MASS, inertia="shell")
    objs = [T.BALL, ball1]
    pairs = [
        dict(object="sphere0", with_="floor", **T.IMPACT),
        dict(object="sphere0", with_="body", **T.IMPACT),
        dict(object="sphere1", with_="floor", **T.IMPACT),
        dict(object="sphere1", with_="body", **T.IMPACT),
    ]
    s_ref, _ = _make_cpu_ref(objs, pairs)
    qc, vc = TA.crease_two_rounds(scene)

    # World 0: sphere0 runs the 2-round crease on mm2 / mm3; sphere1 hits the floor at tau = 0.8 ms between the two body rounds (3 rounds)
    q_a = np.r_[qc, np.array([2.0, 0.5, T.R - 0.0048]), [1.0, 0.0, 0.0, 0.0]]
    v_a = np.r_[vc, [0.0, 0.0, -6.0, 0.0, 0.0, 0.0]]
    _, nf_a, _, _, _ = s_ref.impact(q_a, v_a)
    assert nf_a == 3 and s_ref.last_impact_rounds == 3

    # World 1: sphere0 and sphere1 swapped (sphere1 runs the 2-round crease on mm2 / mm3, sphere0 hits the floor at tau = 0.8 ms)
    q_b = np.r_[qc[:s.nq], np.array([2.0, 0.5, T.R - 0.0048]), [1.0, 0.0, 0.0, 0.0], qc[s.nq:]]
    v_b = np.r_[vc[:s.nv], [0.0, 0.0, -6.0, 0.0, 0.0, 0.0], vc[s.nv:]]
    _, nf_b, _, _, _ = s_ref.impact(q_b, v_b)
    assert nf_b == 3 and s_ref.last_impact_rounds == 3

    m_dn = _make_dn_model(objs, pairs)
    _check_batch("two-object 3-round shared-timeline impact-law reverse", m_dn, s_ref, [(q_a, v_a), (q_b, v_b)], ["sphere0", "sphere1"])
