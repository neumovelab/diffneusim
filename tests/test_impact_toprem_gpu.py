"""Partial group firing when a simultaneous impact-law group exceeds kImpactFire (NFIRE = 20) on the GPU (objx14.cuh obj_impact).

When a simultaneous group has more closing contacts than the free impact slots rem = NFIRE - nfired, the engine fires the rem
contacts with the largest closing speed (-vt), breaking ties by staged index, bit-for-bit alike on CPU (law14.h) and GPU (objx14.cuh):
  - 23 simultaneous hand contacts on the right hand with 20 slots: the old all-or-nothing rule fired 0 and left all 23 elliptic
    contacts in the soft solve (69 > NC = 64 hand slots -> hand overflow flag 257); the new rule fires the top 20 with no overflow
    flag, matching the CPU reference bit-for-bit in fired contact IDs and in state (f64 < 1e-9, f32 < 1e-3)
  - ncapped still counts contacts that keep closing after the partial fire (23 fast hand contacts on sphere0 + 1 slow floor contact on
    sphere1 -> 20 fire on sphere0, kOhRounds bits 20..27 record ncapped == 1)
  - reverse finite-difference gradient check (f64) through one partial group on diff.step (21 simultaneous hand contacts, top 20 fired)
  - leader re-election forward parity (kImpId bit 30, object bits, round-start bits, ncapped, 5-substep state) and f64 reverse
    finite-difference gradient checks across Case A1 (first == true, dropped floor leader -> body contact re-elected with tau > 0),
    Case B (first == true, dropped floor leader -> only kTouchAt survive with ev = 0 and no leader), and Case C1 (first == false,
    later-round partial group dropping round 1's leader and re-electing a faster crossing)

    python -m pytest tests/test_impact_toprem_gpu.py -q -s      (needs a CUDA GPU)
"""
import json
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

IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)
POS23 = [-0.1667, -0.2231, 0.7814]
VEL23 = [4.804, 1.251, -0.593]
POS23_NUDGED = [-0.146479, -0.349072, 0.853976]
VEL23_NUDGED = [4.830092, 1.170975, -0.542308]
NCO = 24
NFIRE = 20


def _sphere(name="sphere0"):
    from diffneusim.objects import Object
    return Object.sphere(name, radius=0.12, mass=0.6, inertia="shell")


def _model(nobj=1):
    import diffneusim as dn
    from diffneusim.objects import write_model
    objs = [_sphere(f"sphere{i}") for i in range(nobj)]
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)]
    for i in range(1, nobj):
        pairs.append(dict(object=f"sphere{i}", with_="floor", **IMPACT))
    path = pathlib.Path(tempfile.mkdtemp()) / f"toprem_{nobj}.dnmodel"
    return dn.Model.load(write_model(path, "M356C-SRC", objs, pairs))


def _reference(nobj=1):
    from diffneusim.engine.soft14 import Soft14
    from diffneusim.objects import from_model, layout_model
    law_path = ROOT / "diffneusim" / "models" / "derived" / "d16_soft_law_a944653edd642082_mmfloor_rampsb3l_n6t12.json"
    L = json.loads(law_path.read_text())
    s = Soft14(str(law_path))
    objs = [_sphere(f"sphere{i}").declaration() for i in range(nobj)]
    pairs = [dict(object="sphere0", **{"with": "floor"}, **IMPACT), dict(object="sphere0", **{"with": "body"}, **IMPACT)]
    for i in range(1, nobj):
        pairs.append(dict(object=f"sphere{i}", with_="floor", **IMPACT))
    p_json = [dict({k: v for k, v in p.items() if k != "with_"}, **{"with": p["with_"]}) if "with_" in p else p for p in pairs]
    o, _, pp = from_model({"objects": objs, "object_pairs": p_json}, L)
    s.set_objects(*layout_model(o, pp, s.nq, s.nv, L))
    return s, L


def _obj_of(d, qq, vv, n, nobj, nqb, nvb, warm):
    return dict(q=qq[:, nqb:].reshape(n, nobj, 7).contiguous(), v=vv[:, nvb:].reshape(n, nobj, 6).contiguous(),
                warm=warm[:, nvb:].reshape(n, nobj, 6).contiguous(), active=d.object_active, pk=d.object_pk,
                goff=d.object_goff, geoms=d.object_geoms)


def _decode_oh_imp(oh_row, ko, nv):
    """Read (nf, who_list, rounds_word, ncapped) from world 0's oh block (matches objx14.cuh layout)."""
    k_oh_imp = 8 + NCO * 24 + 4 * ko * 10
    k_imp_id = 2 + 7 * ko + nv + 3 * NFIRE
    k_oh_rounds = k_oh_imp + k_imp_id + NFIRE
    raw = oh_row.detach().cpu().numpy()
    u32 = raw.view(np.uint32)
    stride = 2 if raw.dtype == np.float64 else 1
    nf = int(u32[(k_oh_imp + 0) * stride])
    who = []
    for f in range(nf):
        ident = int(u32[(k_oh_imp + k_imp_id + f) * stride])
        who.append(-1 if (ident >> 31) else (ident & 0xFFFF))
    rword = int(u32[k_oh_rounds * stride])
    ncapped = (rword >> 20) & 0xFF
    return nf, who, rword, ncapped


def _decode_oh_imp_details(oh_row, ko, nv):
    """Read (nf, who, lead, obj_idx, rnd, ncapped) from world 0's oh block (matches objx14.cuh kImpId and kOhRounds layout)."""
    k_oh_imp = 8 + NCO * 24 + 4 * ko * 10
    k_imp_id = 2 + 7 * ko + nv + 3 * NFIRE
    k_oh_rounds = k_oh_imp + k_imp_id + NFIRE
    raw = oh_row.detach().cpu().numpy()
    u32 = raw.view(np.uint32)
    stride = 2 if raw.dtype == np.float64 else 1
    nf = int(u32[(k_oh_imp + 0) * stride])
    rword = int(u32[k_oh_rounds * stride])
    who, lead, obj_idx, rnd = [], [], [], []
    cur_rnd = -1
    for f in range(nf):
        if f == 0 or ((rword >> f) & 1):
            cur_rnd += 1
        ident = int(u32[(k_oh_imp + k_imp_id + f) * stride])
        is_floor = (ident >> 31) != 0
        who.append(-1 if is_floor else (ident & 0xFFFF))
        lead.append((ident >> 30) & 1)
        obj_idx.append((ident & 0xFF) if is_floor else ((ident >> 28) & 3))
        rnd.append(cur_rnd)
    ncapped = (rword >> 20) & 0xFF
    return nf, who, lead, obj_idx, rnd, ncapped


def _tape_sub0_oh(tape, ko):
    body_words = tape.window.plan["layout"]["words"]
    k_rec_oh = ((ko * 19 + 3) // 4) * 4
    return tape.window.rec[0, 0, 0, body_words + k_rec_oh:]


def _nudge_limits(q0, L):
    q = q0.copy()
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
    return q


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_23_simultaneous_hand_contacts_fires_20_no_overflow(dtype):
    """23 simultaneous hand contacts with 20 slots: fires the top 20 with no overflow flag, matching CPU bit-for-bit in selection."""
    import diffneusim as dn
    m = _model(1)
    s, _ = _reference(1)
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    qk[2] += 0.05
    q_np = np.r_[qk, [POS23[0], POS23[1], POS23[2] + 0.05], [1.0, 0.0, 0.0, 0.0]]
    v_np = np.zeros(m.nv, dtype=np.float64)
    v_np[m.nv_body:m.nv_body + 3] = VEL23

    _, nf_cpu, _, conv_cpu, _ = s.impact(q_np, v_np)
    who_cpu = [int(x) for x in s.last_impact_who]
    assert conv_cpu and nf_cpu == 20 and s.last_impact_capped == 0, (nf_cpu, s.last_impact_capped)

    nqb, nvb = m.nq_body, m.nv_body
    d = dn.Data(m, n=1, dtype=dtype)
    tape = dn.Tape(m, d, horizon=1)
    q = torch.tensor(q_np[None], dtype=dtype, device="cuda")
    v = torch.tensor(v_np[None], dtype=dtype, device="cuda")
    w = torch.zeros_like(v)
    obj = _obj_of(d, q, v, 1, 1, nqb, nvb, w)
    u = torch.zeros(1, m.nmus, dtype=dtype, device="cuda")
    o5 = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(),
                               d.lce, d.act, u, parts=14, tape=tape.window.rec[0], obj=obj)
    torch.cuda.synchronize()
    fl5 = int(o5["flags"][0].item())
    assert (fl5 & ~4) == 0, f"5-substep overflow/hold flag: {fl5:#x}"
    nf_gpu, who_gpu, _, nc_gpu = _decode_oh_imp(_tape_sub0_oh(tape, 1), 1, nvb)
    assert nf_gpu == 20 and nc_gpu == 0, (nf_gpu, nc_gpu)
    assert who_gpu == who_cpu, f"GPU selection {who_gpu} != CPU {who_cpu}"

    qe = torch.cat([o5["qpos"], obj["q"].reshape(1, 7)], 1)[0].double().cpu().numpy()
    ve = torch.cat([o5["qvel"], obj["v"].reshape(1, 6)], 1)[0].double().cpu().numpy()
    a = (q_np, v_np, np.zeros_like(v_np))
    for _ in range(m.nsub):
        *a, _ = s.substep(*a)
    eq = float(np.abs(qe - a[0]).max())
    ev = float(np.abs(ve - a[1]).max() / max(1.0, np.abs(a[1]).max()))
    print(f"\n{dtype}: 23/20 hand burst -> fired={nf_gpu} (exact CPU match), flag={fl5}, 5-substep err q={eq:.2e} v={ev:.2e}")
    assert max(eq, ev) < (1e-9 if dtype == torch.float64 else 1e-3), (eq, ev)


def test_partial_group_ncapped_counts_remaining_closing_gpu():
    """23 fast hand contacts on sphere0 + 1 slow floor contact on sphere1: fires 20 on sphere0, records ncapped == 1."""
    import diffneusim as dn
    m = _model(2)
    s, _ = _reference(2)
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    qk[2] += 0.05
    q_np = np.r_[qk, [POS23[0], POS23[1], POS23[2] + 0.05], [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 - 0.002], [1.0, 0.0, 0.0, 0.0]]
    v_np = np.zeros(m.nv, dtype=np.float64)
    v_np[m.nv_body:m.nv_body + 3] = VEL23
    v_np[m.nv_body + 8] = -1.0

    _, nf_cpu, _, conv_cpu, _ = s.impact(q_np, v_np)
    who_cpu = [int(x) for x in s.last_impact_who]
    assert conv_cpu and nf_cpu == 20 and s.last_impact_capped == 1, (nf_cpu, s.last_impact_capped)

    nqb, nvb = m.nq_body, m.nv_body
    d = dn.Data(m, n=1, dtype=torch.float64)
    tape = dn.Tape(m, d, horizon=1)
    q = torch.tensor(q_np[None], dtype=torch.float64, device="cuda")
    v = torch.tensor(v_np[None], dtype=torch.float64, device="cuda")
    w = torch.zeros_like(v)
    obj = _obj_of(d, q, v, 1, 2, nqb, nvb, w)
    u = torch.zeros(1, m.nmus, dtype=torch.float64, device="cuda")
    o5 = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(),
                               d.lce, d.act, u, parts=14, tape=tape.window.rec[0], obj=obj)
    torch.cuda.synchronize()
    fl5 = int(o5["flags"][0].item())
    assert (fl5 & ~4) == 0, f"unexpected flag: {fl5:#x}"
    nf_gpu, who_gpu, _, nc_gpu = _decode_oh_imp(_tape_sub0_oh(tape, 2), 2, nvb)
    print(f"\nGPU 24/20 + slow floor: fired={nf_gpu}, ncapped={nc_gpu}, flag={fl5}")
    assert nf_gpu == 20 and nc_gpu == 1, (nf_gpu, nc_gpu)
    assert who_gpu == who_cpu


def test_partial_group_reverse_gradcheck_f64():
    """Finite-difference gradient check (f64) through one partial group (21 simultaneous hand contacts -> 20 fired) on GPU diff.step."""
    import diffneusim as dn
    m = _model(1)
    s, L = _reference(1)
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    qk[2] += 0.05
    qn = _nudge_limits(qk, L)
    q_np = np.r_[qn, POS23_NUDGED, [1.0, 0.0, 0.0, 0.0]]
    v_np = np.zeros(m.nv, dtype=np.float64)
    v_np[m.nv_body:m.nv_body + 3] = VEL23_NUDGED

    _, nf_cpu, _, conv_cpu, _ = s.impact(q_np, v_np)
    assert conv_cpu and nf_cpu == 20 and s.last_impact_rounds == 1 and s.last_impact_capped == 0

    dt = torch.float64
    d = dn.Data(m, n=1, dtype=dt)
    nqb, nvb = m.nq_body, m.nv_body
    a0 = torch.full((1, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
    q_t = torch.tensor(q_np[None], dtype=dt, device="cuda")
    v_t = torch.tensor(v_np[None], dtype=dt, device="cuda")
    dn.reset(m, d, q_t[:, :nqb], act=a0, objects=dict(
        sphere0=dict(pos=q_t[:, nqb:nqb + 3], quat=q_t[:, nqb + 3:nqb + 7],
                     linvel=v_t[:, nvb:nvb + 3], angvel=v_t[:, nvb + 3:nvb + 6])))
    d.v[:, :nvb] = v_t[:, :nvb]
    u = torch.full((1, m.nmus), 0.1, dtype=dt, device="cuda")

    rng = np.random.default_rng(23)
    cq = torch.tensor(rng.standard_normal((1, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((1, m.nv)), dtype=dt, device="cuda")

    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    q1, v1, _, _, _ = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    loss = (q1 * cq).sum() + (v1 * cv).sum()
    gq, gv = torch.autograd.grad(loss, (q, v))
    nf_gpu, who_gpu, _, nc_gpu = _decode_oh_imp(_tape_sub0_oh(tape, 1), 1, nvb)
    assert nf_gpu == 20 and nc_gpu == 0, (nf_gpu, nc_gpu)
    assert who_gpu == [int(x) for x in s.last_impact_who]

    def f_loss(qq, vv):
        lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
        obj = _obj_of(d, qq, vv, 1, 1, nqb, nvb, warm)
        o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(),
                                  lce, act, u, obj=obj)
        fl = int(o["flags"][0].item())
        assert (fl & ~4) == 0, f"unexpected flag {fl:#x}"
        qq_out = torch.cat([o["qpos"], obj["q"].reshape(1, 7)], 1)
        vv_out = torch.cat([o["qvel"], obj["v"].reshape(1, 6)], 1)
        return float(((qq_out * cq).sum() + (vv_out * cv).sum()).item())

    # Richardson central differences along 6 random (q, v) directions (unit-norm, tangent-projected on quaternions)
    quats = [3, 24, 32, nqb + 3]
    eps = 1e-6
    rels = []
    for _ in range(6):
        dq = torch.tensor(rng.standard_normal((1, m.nq)), dtype=dt, device="cuda")
        dv = torch.tensor(rng.standard_normal((1, m.nv)), dtype=dt, device="cuda")
        for qa in quats:
            q0u = d.q[0, qa:qa + 4]
            dq[0, qa:qa + 4] -= (dq[0, qa:qa + 4] * q0u).sum() * q0u
        nrm = math.sqrt(float((dq * dq).sum().item() + (dv * dv).sum().item()))
        dq /= nrm
        dv /= nrm
        an = float(((gq * dq).sum() + (gv * dv).sum()).item())

        def eval_at(h):
            qp = d.q + h * dq
            for qa in quats:
                qp[:, qa:qa + 4] = qp[:, qa:qa + 4] / qp[:, qa:qa + 4].norm(dim=1, keepdim=True)
            return f_loss(qp, d.v + h * dv)

        d1 = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps)
        d2 = (eval_at(0.5 * eps) - eval_at(-0.5 * eps)) / eps
        fd = (4.0 * d2 - d1) / 3.0
        rel = abs(fd - an) / max(1.0, abs(an))
        rels.append(rel)
    max_rel = max(rels)
    print(f"\nGPU f64 reverse FD gradcheck (21/20 partial group, 6 dirs): max_rel={max_rel:.2e} ({[round(x, 9) for x in rels]})")
    assert max_rel < 1e-5, f"partial group FD gradcheck failed: {rels}"


def _verify_gpu_reelection_case(label, nobj, q_np, v_np, eps, expected_rounds, expected_lead_sum):
    import diffneusim as dn
    m = _model(nobj)
    s, _ = _reference(nobj)
    _, nf_cpu, _, conv_cpu, _ = s.impact(q_np, v_np)
    who_cpu = [int(x) for x in s.last_impact_who]
    lead_cpu = [int(x) for x in s.last_impact_lead]
    rnd_cpu = [int(x) for x in s.last_impact_round]
    assert conv_cpu and nf_cpu == 20 and s.last_impact_capped == 1
    assert s.last_impact_rounds == expected_rounds and sum(lead_cpu) == expected_lead_sum

    dt = torch.float64
    d = dn.Data(m, n=1, dtype=dt)
    nqb, nvb = m.nq_body, m.nv_body

    # 1. Forward 5-substep parity (parts=14, zero muscle drive) and substep-0 kImpId / kOhRounds bit-for-bit record match vs CPU
    tape_fwd = dn.Tape(m, d, horizon=1)
    qf = torch.tensor(q_np[None], dtype=dt, device="cuda")
    vf = torch.tensor(v_np[None], dtype=dt, device="cuda")
    wf = torch.zeros_like(vf)
    obj_f = _obj_of(d, qf, vf, 1, nobj, nqb, nvb, wf)
    u0 = torch.zeros(1, m.nmus, dtype=dt, device="cuda")
    o_fwd = d.engine.control_step(qf[:, :nqb].contiguous(), vf[:, :nvb].contiguous(), wf[:, :nvb].contiguous(),
                                  d.lce.clone(), d.act.clone(), u0, parts=14, tape=tape_fwd.window.rec[0], obj=obj_f)
    torch.cuda.synchronize()
    fl_fwd = int(o_fwd["flags"][0].item())
    assert (fl_fwd & ~4) == 0, f"{label}: forward flag {fl_fwd:#x}"
    nf_g, who_g, lead_g, obj_g, rnd_g, nc_g = _decode_oh_imp_details(_tape_sub0_oh(tape_fwd, nobj), nobj, nvb)
    assert nf_g == 20 and nc_g == 1, (nf_g, nc_g)
    assert who_g == who_cpu and lead_g == lead_cpu and rnd_g == rnd_cpu, (who_g, who_cpu, lead_g, lead_cpu, rnd_g, rnd_cpu)

    qe = torch.cat([o_fwd["qpos"], obj_f["q"].reshape(1, 7 * nobj)], 1)[0].cpu().numpy()
    ve = torch.cat([o_fwd["qvel"], obj_f["v"].reshape(1, 6 * nobj)], 1)[0].cpu().numpy()
    a = (q_np.copy(), v_np.copy(), np.zeros_like(v_np))
    for _ in range(m.nsub):
        *a, st_i = s.substep(*a)
        assert int(st_i[5]) == 0
    eq = float(np.abs(qe - a[0]).max())
    ev = float(np.abs(ve - a[1]).max() / max(1.0, np.abs(a[1]).max()))
    assert max(eq, ev) < 1e-9, f"{label}: 5-substep forward err q={eq:.2e} v={ev:.2e}"

    # 2. Reverse f64 Richardson FD gradcheck through diff.step
    a0 = torch.full((1, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
    q_t = torch.tensor(q_np[None], dtype=dt, device="cuda")
    v_t = torch.tensor(v_np[None], dtype=dt, device="cuda")
    objs_reset = {}
    for k in range(nobj):
        qo = q_t[:, nqb + 7 * k:nqb + 7 * (k + 1)]
        vo = v_t[:, nvb + 6 * k:nvb + 6 * (k + 1)]
        objs_reset[f"sphere{k}"] = dict(pos=qo[:, :3], quat=qo[:, 3:7], linvel=vo[:, :3], angvel=vo[:, 3:6])
    dn.reset(m, d, q_t[:, :nqb], act=a0, objects=objs_reset)
    d.v[:, :nvb] = v_t[:, :nvb]
    u = torch.full((1, m.nmus), 0.1, dtype=dt, device="cuda")

    rng = np.random.default_rng(29)
    cq = torch.tensor(rng.standard_normal((1, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((1, m.nv)), dtype=dt, device="cuda")

    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    q1, v1, _, _, _ = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    loss = (q1 * cq).sum() + (v1 * cv).sum()
    gq, gv = torch.autograd.grad(loss, (q, v))
    nf_t, who_t, lead_t, _, rnd_t, nc_t = _decode_oh_imp_details(_tape_sub0_oh(tape, nobj), nobj, nvb)
    assert nf_t == 20 and nc_t == 1 and who_t == who_cpu and lead_t == lead_cpu and rnd_t == rnd_cpu

    def f_loss(qq, vv):
        lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
        obj = _obj_of(d, qq, vv, 1, nobj, nqb, nvb, warm)
        o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(),
                                  lce, act, u, obj=obj)
        fl = int(o["flags"][0].item())
        assert (fl & ~4) == 0, f"{label}: unexpected FD flag {fl:#x}"
        qq_out = torch.cat([o["qpos"], obj["q"].reshape(1, 7 * nobj)], 1)
        vv_out = torch.cat([o["qvel"], obj["v"].reshape(1, 6 * nobj)], 1)
        return float(((qq_out * cq).sum() + (vv_out * cv).sum()).item())

    quats = [3, 24, 32] + [nqb + 7 * k + 3 for k in range(nobj)]
    rels = []
    for _ in range(6):
        dq = torch.tensor(rng.standard_normal((1, m.nq)), dtype=dt, device="cuda")
        dv = torch.tensor(rng.standard_normal((1, m.nv)), dtype=dt, device="cuda")
        for qa in quats:
            q0u = d.q[0, qa:qa + 4]
            dq[0, qa:qa + 4] -= (dq[0, qa:qa + 4] * q0u).sum() * q0u
        nrm = math.sqrt(float((dq * dq).sum().item() + (dv * dv).sum().item()))
        dq /= nrm
        dv /= nrm
        an = float(((gq * dq).sum() + (gv * dv).sum()).item())

        def eval_at(h):
            qp = d.q + h * dq
            for qa in quats:
                qp[:, qa:qa + 4] = qp[:, qa:qa + 4] / qp[:, qa:qa + 4].norm(dim=1, keepdim=True)
            return f_loss(qp, d.v + h * dv)

        d1 = (eval_at(eps) - eval_at(-eps)) / (2.0 * eps)
        d2 = (eval_at(0.5 * eps) - eval_at(-0.5 * eps)) / eps
        fd = (4.0 * d2 - d1) / 3.0
        rels.append(abs(fd - an) / max(1.0, abs(an)))
    max_rel = max(rels)
    print(f"\nGPU {label}: obj={obj_g[-1]}, fwd_err=({eq:.2e}, {ev:.2e}), FD max_rel={max_rel:.2e} ({[round(x, 9) for x in rels]})")
    assert max_rel < 1e-5, f"{label}: GPU FD gradcheck failed: {rels}"
    return obj_g


def test_partial_group_leader_reelection_forward_and_reverse_gpu():
    """GPU forward parity (kImpId bit 30 leader, object index bits, round-start bits, ncapped, 5-substep state) and f64 diff.step
    Richardson FD gradchecks for partial-group leader re-election across Case A1 (first == true, body contact re-elected with tau > 0),
    Case B (first == true, kTouchAt only -> ev = 0, no leader), and Case C1 (first == false, later-round floor crossing re-elected)."""
    s1, L = _reference(1)
    m1 = _model(1)
    qk = np.loadtxt(m1.model_path.with_name(m1.model_path.stem + "_qk.txt"))
    qk[2] += 0.05
    qn = _nudge_limits(qk, L)
    p_n = np.array(POS23_NUDGED, dtype=np.float64)
    v_n = np.array(VEL23_NUDGED, dtype=np.float64)
    p_deep = p_n + 0.008 * (v_n / np.linalg.norm(v_n))

    s1.impact(np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0]], np.r_[np.zeros(s1.nv), 0.63 * v_n, [0.0, 0.0, 0.0]])
    tau_body = float(s1.last_impact_tau[0])

    # Case A1: first == true, slow sphere1 floor leader dropped -> body contact geom 21 on sphere0 re-elected (tau > 0)
    q_a1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 + (-0.8) * (tau_body + 1.7e-7)], [1.0, 0.0, 0.0, 0.0]]
    v_a1 = np.zeros(s1.nv + 12, dtype=np.float64)
    v_a1[s1.nv:s1.nv + 3] = 0.63 * v_n
    v_a1[s1.nv + 8] = -0.8
    _verify_gpu_reelection_case("Case A1 (first=true -> body geom 21 leader)", 2, q_a1, v_a1, eps=2e-7,
                                expected_rounds=1, expected_lead_sum=1)

    # Case B: first == true, slow sphere1 floor leader dropped -> 20 kTouchAt contacts survive (ev = 0, no leader)
    q_b = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.12 - 0.0008], [1.0, 0.0, 0.0, 0.0]]
    v_b = np.zeros(s1.nv + 12, dtype=np.float64)
    v_b[s1.nv:s1.nv + 3] = 0.45 * v_n
    v_b[s1.nv + 8] = -0.8
    _verify_gpu_reelection_case("Case B  (first=true -> kTouchAt only, no leader)", 2, q_b, v_b, eps=1e-6,
                                expected_rounds=1, expected_lead_sum=0)

    # Case C1: first == false, round 0 fires 19 body contacts on sphere0 (rem = 1); round 1 drops sphere1 and re-elects sphere2 (obj=2)
    q_c1 = np.r_[qn, p_deep, [1.0, 0.0, 0.0, 0.0],
                 [2.0, 0.5, 0.12 + (-0.8) * 0.00060010], [1.0, 0.0, 0.0, 0.0],
                 [3.0, 0.5, 0.12 + (-5.0) * 0.00060000], [1.0, 0.0, 0.0, 0.0]]
    v_c1 = np.zeros(s1.nv + 18, dtype=np.float64)
    v_c1[s1.nv:s1.nv + 3] = v_n
    v_c1[s1.nv + 8] = -0.8
    v_c1[s1.nv + 14] = -5.0
    obj_g = _verify_gpu_reelection_case("Case C1 (first=false -> sphere2 floor leader)", 3, q_c1, v_c1, eps=2e-7,
                                        expected_rounds=2, expected_lead_sum=2)
    assert obj_g[19] == 2, obj_g
