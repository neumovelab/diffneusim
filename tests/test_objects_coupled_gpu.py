"""Objects coupled to the body on the GPU (docs/free-objects.md): the engine's objects build (core/soft/gpu/objx14.cuh)
through the API, M356C with a sphere paired with every body geom.
  - coupled control steps (5 substeps, muscles off: tau 0) from tests/test_objects_body.py's 40 placements, one world each, against the
    3a CPU reference (law14.h substep_with_objects): float64 to 1e-8, float32 within 1e-3 (relative)
  - the object out of reach, muscles on: the body and the object bit for bit the stage-2 path's (the default build and objects14_ext)
  - diff.step's gradients (float64) against central differences of the engine's forward at the coupled placements whose Newton
    solves converged in every substep (the capped ones reported), and with the object out of reach bit for bit the stage-2 path's

    python -m pytest tests/test_objects_coupled_gpu.py -q -s      (skips without CUDA; mujoco 3.16.0 for the placements)
"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(scope="module")
def placements():
    import test_objects_body as TB
    s, L, lay, m, G = TB.build()
    return TB, s, L, within_capacity(model(True), list(TB.placements(s, L, m, G)))


def within_capacity(m, P):
    """the placements without those the engine holds and flags at their first control step for its capacity (kFlagHandOverflow: an
    object contact whose support on the body's chain needs more than the hand's KD = 16 dof slots, e.g. on an arm geom), which the
    CPU reference, with no such limit, steps on; their count is reported (at most 2 of the 40)"""
    import diffneusim as dn
    n = len(P)
    d = dn.Data(m, n=n, dtype=torch.float64)
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=torch.float64, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=torch.float64, device="cuda")
    w = torch.zeros_like(v)
    obj = dict(q=q[:, nqb:].reshape(n, 1, 7).contiguous(), v=v[:, nvb:].reshape(n, 1, 6).contiguous(), warm=w[:, nvb:].reshape(n, 1, 6).contiguous(),
               active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms)
    o = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(), d.lce, d.act,
                              torch.zeros(n, m.nmus, dtype=torch.float64, device="cuda"), obj=obj)
    held = (o["flags"].cpu().numpy() & (1 << 8)) != 0
    print(f"\nplacements held for the hand's support capacity (an object contact past KD slots): {int(held.sum())} of {n}")
    assert held.sum() <= 2
    return [p for p, h in zip(P, held) if not h]


def model(pairs):
    """M356C with the object: its floor pair (TB.PAIR), and with pairs its pairs with every body geom (the same parameters), as a model
    file"""
    import tempfile
    import diffneusim as dn
    import test_objects_body as TB
    from diffneusim.objects import write_model
    path = pathlib.Path(tempfile.mkdtemp()) / f"sphere_{'body' if pairs else 'floor'}.dnmodel"
    p = TB.floor_and("body") if pairs else TB.floor_and("body")[:1]
    return dn.Model.load(write_model(path, "M356C-SRC", [TB.SPHERE], p))


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coupled_steps_against_reference(placements, dtype):
    import diffneusim as dn
    TB, s, L, P = placements
    m = model(True)
    n = len(P)
    d = dn.Data(m, n=n, dtype=dtype)
    nqb, nvb = m.nq_body, m.nv_body
    assert (nqb, nvb) == (s.nq, s.nv)
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=dtype, device="cuda")
    w = torch.zeros_like(v)
    obj = dict(q=q[:, nqb:].reshape(n, 1, 7).contiguous(), v=v[:, nvb:].reshape(n, 1, 6).contiguous(), warm=w[:, nvb:].reshape(n, 1, 6).contiguous(),
               active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms)
    u = torch.zeros(n, m.nmus, dtype=dtype, device="cuda")
    o = d.engine.control_step(q[:, :nqb].contiguous(), v[:, :nvb].contiguous(), w[:, :nvb].contiguous(), d.lce, d.act, u, parts=14, obj=obj)
    torch.cuda.synchronize()
    qe = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1).double().cpu().numpy()
    ve = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).double().cpu().numpy()
    cpl = o["coupled"].cpu().numpy()
    worst, caps = 0.0, int(o["stats"][:, :, 5].sum())
    for i, (qi, vi, gt) in enumerate(P):
        a = (qi, vi, np.zeros_like(vi))
        for _ in range(m.nsub):
            a = s.substep(*a)[:3]
        worst = max(worst, np.abs(qe[i] - a[0]).max(), np.abs(ve[i] - a[1]).max() / max(1.0, np.abs(a[1]).max()))
    print(f"\n{dtype}: coupled substeps {int((cpl != 0).sum())} of {cpl.size}, iteration caps {caps}; GPU vs the CPU reference after "
          f"{m.nsub} substeps {worst:.2e}")
    assert int((cpl[0] != 0).sum()) == n, "every placement couples at its first substep"
    assert worst < (1e-8 if dtype == torch.float64 else 1e-3), worst


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_out_of_reach_is_stage2_bitwise(dtype):
    import diffneusim as dn
    m0, m1 = model(False), model(True)
    N = 4
    q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m0.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    init = {"sphere0": dict(pos=[0.5, 1.5, 0.3], linvel=[1.0, 0.0, -2.0], angvel=[0.0, 5.0, 0.0])}
    d0, d1 = dn.Data(m0, n=N, dtype=dtype), dn.Data(m1, n=N, dtype=dtype)
    dn.reset(m0, d0, q0, act=a0, objects=init)
    dn.reset(m1, d1, q0, act=a0, objects=init)
    u = torch.full((N, m0.nmus), 0.1, dtype=dtype, device="cuda")
    for _ in range(30):
        dn.step(m0, d0, u)
        dn.step(m1, d1, u)
        assert int(d1.object_coupled.abs().sum()) == 0
    for a, b in ((d0.q, d1.q), (d0.v, d1.v), (d0.warm, d1.warm), (d0.lce, d1.lce), (d0.act, d1.act)):
        assert torch.equal(a, b), "a scene with pairs out of reach differs from the stage-2 path"


def coupled_data(dn, m, P, dtype):
    """one world per placement: the body's pose (the reset's fibre equilibrium), its and the object's velocities, the object's pose"""
    n = len(P)
    d = dn.Data(m, n=n, dtype=dtype)
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in P]), dtype=dtype, device="cuda")
    nqb, nvb = m.nq_body, m.nv_body
    a0 = torch.full((n, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    dn.reset(m, d, q[:, :nqb], act=a0, objects={"sphere0": dict(pos=q[:, nqb:nqb + 3], quat=q[:, nqb + 3:nqb + 7], linvel=v[:, nvb:nvb + 3],
                                                             angvel=v[:, nvb + 3:nvb + 6])})
    d.v[:, :nvb] = v[:, :nvb]
    return d


def test_diff_step_gradients_coupled(placements):
    """float64, one control step from the 40 coupled placements: the adjoint's directional derivative along random directions in the body's
    and the object's velocities and the object's position, against central differences of the engine's own forward (checked against the CPU
    reference above), on the worlds whose Newton solves converged in every substep (the model's 6 iterations: a capped solve's a* is
    off the optimum, so the implicit-function gradient and the differences of the unconverged forward part; those are reported)"""
    import diffneusim as dn
    TB, s, L, P = placements
    m = model(True)
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(3)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    loss = (x[0] * cq).sum() + (x[1] * cv).sum()
    gq, gv = torch.autograd.grad(loss, (q, v))
    tape.reset()   # (refuses a window the adjoint flagged)

    def f(qq, vv):   # the loss per world after one control step of the engine's forward
        k = len(m.objects)
        obj = dict(q=qq[:, nqb:].reshape(n, k, 7).contiguous(), v=vv[:, nvb:].reshape(n, k, 6).contiguous(),
                   warm=d.warm[:, nvb:].reshape(n, k, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
                   geoms=d.object_geoms)
        o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u, obj=obj)
        q1 = torch.cat([o["qpos"], obj["q"].reshape(n, 7 * k)], 1)
        v1 = torch.cat([o["qvel"], obj["v"].reshape(n, 6 * k)], 1)
        return (q1 * cq).sum(1) + (v1 * cv).sum(1)
    dv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    dq = torch.zeros(n, m.nq, dtype=dt, device="cuda")
    dq[:, nqb:nqb + 3] = torch.tensor(rng.standard_normal((n, 3)), dtype=dt, device="cuda") * 0.01
    eps = 1e-6
    with torch.no_grad():
        fd = (f(d.q + eps * dq, d.v + eps * dv) - f(d.q - eps * dq, d.v - eps * dv)) / (2 * eps)
        # the adjoint is the implicit-function gradient at a*, exact where the Newton solve converged: a substep that stopped at the
        # model's iteration cap leaves a* off the optimum, and the differences then see the unconverged forward (reported, not asserted)
        k = len(m.objects)
        obj = dict(q=d.q[:, nqb:].reshape(n, k, 7).contiguous(), v=d.v[:, nvb:].reshape(n, k, 6).contiguous(),
                   warm=d.warm[:, nvb:].reshape(n, k, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
                   geoms=d.object_geoms)
        o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u, obj=obj)
        capped = (o["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    ad = (gq * dq).sum(1) + (gv * dv).sum(1)
    rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).cpu().numpy()
    ok = ~capped
    print(f"\ncoupled gradients: {n} worlds, {int(ok.sum())} converged in every substep; adjoint vs central differences (relative) on those: "
          f"median {np.median(rel[ok]):.2e}, p90 {np.percentile(rel[ok], 90):.2e}, max {rel[ok].max():.2e}; the {int(capped.sum())} capped "
          f"worlds (not asserted): median {np.median(rel[capped]) if capped.any() else 0:.2e}, max {rel[capped].max() if capped.any() else 0:.2e}")
    assert ok.sum() >= n // 4, f"only {int(ok.sum())} of {n} worlds converged in every substep"
    assert np.median(rel[ok]) < 1e-5 and np.percentile(rel[ok], 90) < 1e-4, rel[ok]


def test_diff_step_out_of_reach_is_stage2_bitwise():
    """float64: with the object out of reach, the gradients of a scene with pairs are the stage-2 path's bit for bit"""
    import diffneusim as dn
    m0, m1 = model(False), model(True)
    N, dt = 4, torch.float64
    q0 = torch.tensor(np.loadtxt(m0.model_path.with_name(m0.model_path.stem + "_qk.txt")), dtype=dt, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m0.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
    init = {"sphere0": dict(pos=[0.5, 1.5, 0.3], linvel=[1.0, 0.0, -2.0], angvel=[0.0, 5.0, 0.0])}
    rng = np.random.default_rng(0)
    cq = torch.tensor(rng.standard_normal((N, m0.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((N, m0.nv)), dtype=dt, device="cuda")
    grads = []
    for m in (m0, m1):
        d = dn.Data(m, n=N, dtype=dt)
        dn.reset(m, d, q0, act=a0, objects=init)
        t = dn.Tape(m, d, horizon=3)
        t.reset()
        u = torch.full((N, m.nmus), 0.1, dtype=dt, device="cuda").requires_grad_(True)
        q = d.q.clone().requires_grad_(True)
        v = d.v.clone().requires_grad_(True)
        x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
        for _ in range(3):
            x = dn.diff.step(m, t, x[0], x[1], x[2], x[3], u, x[4])
        loss = (x[0] * cq).sum() + (x[1] * cv).sum()
        grads.append(torch.autograd.grad(loss, (u, q, v)))
        t.reset()
    for a, b in zip(grads[0], grads[1]):
        assert torch.equal(a, b), "a scene with pairs out of reach differs from the stage-2 path in its gradients"


def _coupled_grads(dn, m, d, u, cq, cv, **tape_kw):
    """one diff.step from d's state: (gq, gv, the tape's capped log after reset)"""
    tape = dn.Tape(m, d, horizon=1, **tape_kw)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    gq, gv = torch.autograd.grad((x[0] * cq).sum() + (x[1] * cv).sum(), (q, v))
    return gq, gv, tape


def test_capped_coupled_world_contributes_no_gradient(placements):
    """must pass: by default a world whose coupled substep stopped at the iteration cap gets no gradient (zeros) and is counted in
    tape.capped; every other world's gradient is the explicit capped_gradients='keep' run's bit for bit, and in that run the capped
    worlds' gradients are not zero (so the zeros are the rule's), recorded as kept"""
    import diffneusim as dn
    TB, s, L, P = placements
    m = model(True)
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n = d.n
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(5)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    gq, gv, t0 = _coupled_grads(dn, m, d, u, cq, cv)
    t0.reset()
    gq1, gv1, t1 = _coupled_grads(dn, m, d, u, cq, cv, capped_gradients="keep")
    t1.reset()
    dropped = sorted({w for e in t0.capped for w, dr in zip(e["worlds"], e["dropped"]) if dr})
    capped = sorted({w for e in t0.capped for w in e["worlds"]})
    print(f"\ncapped worlds {len(capped)} of {n}, dropped by default {len(dropped)}")
    assert dropped, "the placements give capped coupled solves (the test needs some)"
    assert t0.window.n_capped_dropped == len(dropped)
    keep = torch.ones(n, dtype=torch.bool, device="cuda")
    keep[dropped] = False
    assert torch.count_nonzero(gq[~keep]) == 0 and torch.count_nonzero(gv[~keep]) == 0, "a dropped world passed a gradient"
    assert torch.equal(gq[keep], gq1[keep]) and torch.equal(gv[keep], gv1[keep]), "the rule changed a kept world's gradient"
    assert bool((gv1[~keep].abs().sum(1) > 0).all()), "with 'keep' the capped worlds' gradients must be there"
    assert all(e["rule"] == "keep" and not any(e["dropped"]) for e in t1.capped) and sorted({w for e in t1.capped for w in e["worlds"]}) == capped


def test_capped_rule_refuses_a_planted_cap(placements):
    """must refuse: a converged world whose record is marked capped (the solve's kNonconv bit planted into its coupled substep's record
    between the forward and the backward) loses its gradient under the default; the rule reads the record, so a capped world cannot pass
    silently. And an unknown capped_gradients value is refused"""
    import diffneusim as dn
    TB, s, L, P = placements
    m = model(True)
    dt = torch.float64
    d = coupled_data(dn, m, P, dt)
    n = d.n
    u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
    rng = np.random.default_rng(6)
    cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
    cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
    _, gv_ref, t_ref = _coupled_grads(dn, m, d, u, cq, cv)
    t_ref.reset()
    capped = {w for e in t_ref.capped for w in e["worlds"]}
    w = next(i for i in range(n) if i not in capped)
    assert float(gv_ref[w].abs().sum()) > 0
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    q = d.q.clone().requires_grad_(True)
    v = d.v.clone().requires_grad_(True)
    x = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
    fw = tape.window.flag_word
    word = tape.window.rec[0, 0, w, fw:fw + 1].view(torch.int64)   # substep 0 (every placement couples there)
    word |= tape.window.kNonconv
    gq, gv = torch.autograd.grad((x[0] * cq).sum() + (x[1] * cv).sum(), (q, v))
    tape.reset()
    assert torch.count_nonzero(gq[w]) == 0 and torch.count_nonzero(gv[w]) == 0, "a planted capped world passed its gradient"
    assert any(w in e["worlds"] and e["dropped"][e["worlds"].index(w)] for e in tape.capped)
    with pytest.raises(AssertionError):
        dn.Tape(m, d, horizon=1, capped_gradients="maybe")


# ---- a diverged world with objects coupled to the body: the full cycle a training run makes (step, the
# divergence, the caller's reset of that world, backward, the window's check at the next reset), on the coupled placements
H, DIV = 3, 1


def _div_cycle(dn, m, d, tape, bad, runaway=None, dof=10):
    """one window from d's state; runaway: the speed (rad/s) world `bad` gets in velocity entry dof (a body joint by default) before
    step DIV. After that step the caller ends the world (torch.where back to the start state, body and objects). Returns each step's u gradient (H, n, nmus)"""
    tape.reset()
    n = d.n
    q0, v0, l0, a0, w0 = d.q.clone(), d.v.clone(), d.lce.clone(), d.act.clone(), d.warm.clone()
    q, v, lce, a, w = q0.clone(), v0.clone(), l0.clone(), a0.clone(), w0.clone()
    mask = torch.zeros(n, 1, dtype=torch.bool, device="cuda")
    mask[bad] = True
    us, loss = [], 0.0
    for t in range(H):
        if runaway is not None and t == DIV:
            v = torch.where(mask, v.index_fill(1, torch.tensor([dof], device="cuda"), runaway), v)
        u = torch.full((n, m.nmus), 0.1 + 0.05 * t, dtype=q.dtype, device="cuda", requires_grad=True)
        q, v, lce, a, w = dn.diff.step(m, tape, q, v, lce, a, u, w)
        us.append(u)
        loss = loss + torch.where(torch.isfinite(q), q, torch.zeros_like(q)).sum()
        if runaway is not None and t == DIV:
            q, v, lce, a, w = (torch.where(mask, s0, x) for s0, x in ((q0, q), (v0, v), (l0, lce), (a0, a), (w0, w)))
    loss.backward()
    return torch.stack([x.grad for x in us])


@pytest.fixture(scope="module")
def div_scene(placements):
    import diffneusim as dn
    TB, s, L, P = placements
    m = model(True)
    d = coupled_data(dn, m, P, torch.float64)
    ref_tape = dn.Tape(m, d, horizon=H)
    ref = _div_cycle(dn, m, d, ref_tape, 0)
    ref_tape.reset()
    capped = {w for e in ref_tape.capped for w in e["worlds"]}
    bad = next(i for i in range(d.n) if i not in capped)   # a world the capped rule never drops (so the drop seen is divergence's)
    return dn, m, d, ref, bad


@pytest.mark.parametrize("runaway", [1e7, float("nan")])
def test_diverged_coupled_world_gradient_dropped(div_scene, runaway):
    """must pass: under allow_diverged (diverged_grad 'drop', the default) a coupled world's gradient is exactly zero through its
    divergence step and every earlier one; every other world's is the reference window's bit for bit; its steps after the reset are
    kept and are what the adjoint returns. diverged_grad='keep' shows the gradient the drop removes"""
    dn, m, d, ref, bad = div_scene
    keep = dn.Tape(m, d, horizon=H, allow_diverged=True, diverged_grad="keep")
    gk = _div_cycle(dn, m, d, keep, bad, runaway)
    print(f"\n[coupled, diverged_grad=keep] runaway {runaway}: world {bad}'s gradient through steps 0..{DIV}, norm "
          f"{float(gk[:DIV + 1, bad].norm()):.3e} (the reference's {float(ref[:DIV + 1, bad].norm()):.3e})")
    try:
        keep.reset()
    except AssertionError:   # a finite runaway: replaying it, the adjoint may flag the world itself (Step14's behaviour)
        pass
    assert not torch.equal(gk[:DIV + 1, bad], ref[:DIV + 1, bad]), "'keep' must show the runaway's gradient"
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    g = _div_cycle(dn, m, d, tape, bad, runaway)
    tape.reset()
    assert [e["worlds"] for e in tape.window.diverged] == [[bad]] and tape.window.diverged[0]["grad"] == "drop"
    others = [i for i in range(d.n) if i != bad]
    assert torch.equal(g[:, others], ref[:, others]), "another world's gradient changed"
    assert (g[:DIV + 1, bad] == 0).all(), "the diverged world passed a gradient through its divergence step"
    assert torch.isfinite(g).all() and torch.equal(g[DIV + 1:, bad], gk[DIV + 1:, bad])
    assert ref[:DIV + 1, bad].abs().sum() > 0   # the zeros are the drop's


@pytest.mark.parametrize("runaway", [1e7, float("nan")])
def test_diverged_coupled_object_gradient_dropped(div_scene, runaway):
    """must pass: a coupled world whose object alone runs away (the object's spin set to the runaway before step DIV) is the engine's own
    divergence (Window14.mark_diverged_objects): recorded under engine, never caller; its gradient is exactly zero through that step and
    every earlier one; every other world's is the reference window's bit for bit"""
    dn, m, d, ref, bad = div_scene
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    g = _div_cycle(dn, m, d, tape, bad, runaway, dof=m.nv_body + 3)
    tape.reset()
    e = tape.window.diverged
    assert len(e) == 1 and e[0]["worlds"] == [bad] and e[0]["engine"] == [bad] and e[0]["caller"] == [] and e[0]["grad"] == "drop", e
    others = [i for i in range(d.n) if i != bad]
    assert torch.equal(g[:, others], ref[:, others]), "another world's gradient changed"
    assert (g[:DIV + 1, bad] == 0).all(), "the world whose object diverged passed a gradient through its divergence step"
    assert torch.isfinite(g).all()


def test_coupled_no_divergence_is_bit_identical(div_scene):
    """allow_diverged with nothing diverging changes no gradient (objects coupled)"""
    dn, m, d, ref, bad = div_scene
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True)
    assert torch.equal(_div_cycle(dn, m, d, tape, bad), ref)
    tape.reset()
    assert tape.window.diverged == []


def test_diverged_world_object_gradient_dropped_stage2(placements):
    """objects without pairs with the body (the stage-2 path: Step14 and ObjStep): a diverged world's object gradient is dropped with
    its body's (DropDiverged on the objects' step inputs); the other worlds' bit for bit; 'keep' leaves it"""
    import diffneusim as dn
    m = model(False)
    N, dt = 4, torch.float64
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dt, device="cuda").expand(N, -1).contiguous()
    a0 = torch.full((N, m.nmus), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dt, device="cuda")
    out = {}
    for name, kw, run in (("ref", {}, False), ("drop", dict(allow_diverged=True), True), ("keep", dict(allow_diverged=True, diverged_grad="keep"), True)):
        d = dn.Data(m, n=N, dtype=dt)
        dn.reset(m, d, q0, act=a0, objects={"sphere0": dict(pos=[0.5, 1.5, 0.3], linvel=[1.0, 0.0, -2.0], angvel=[0.0, 5.0, 0.0])})
        tape = dn.Tape(m, d, horizon=H, **kw)
        tape.reset()
        q = d.q.clone().requires_grad_(True)
        x = (q, d.v.clone(), d.lce.clone(), d.act.clone(), d.warm.clone())
        loss = 0.0
        for t in range(H):
            v = x[1]
            if run and t == DIV:
                v = torch.where(torch.arange(N, device="cuda")[:, None] == 2, v.index_fill(1, torch.tensor([10], device="cuda"), 1e7), v)
            u = torch.full((N, m.nmus), 0.1, dtype=dt, device="cuda")
            x = dn.diff.step(m, tape, x[0], v, x[2], x[3], u, x[4])
            loss = loss + torch.where(torch.isfinite(x[0]), x[0], torch.zeros_like(x[0])).sum()
            if run and t == DIV:
                x = tuple(torch.where(torch.arange(N, device="cuda")[:, None] == 2, s0, xx) for s0, xx in zip((d.q, d.v, d.lce, d.act, d.warm), x))
        out[name] = torch.autograd.grad(loss, q)[0][:, m.nq_body:]
        try:
            tape.reset()
        except AssertionError:
            pass
    assert torch.equal(out["drop"][[0, 1, 3]], out["ref"][[0, 1, 3]])
    assert torch.count_nonzero(out["drop"][2]) == 0 and torch.count_nonzero(out["keep"][2]) > 0


def _nco_overflow_placement(TB, s, L, mm, base_p):
    """construct a placement that must be held for staging more than objx14.cuh's NCO = 24 object-body contacts: the sphere at the
    centroid of the body with the most geoms (lunate_r's 25 hand geoms, plus neighbouring radius_r), strictly outside every body
    ellipsoid so the hold is contact capacity rather than sphere-inside-ellipsoid"""
    import mujoco
    q0, v0, _ = base_p
    d = mujoco.MjData(mm)
    d.qpos[:] = TB.to_full(L, mm, q0)
    mujoco.mj_kinematics(mm, d)
    bgeoms = [g for g in L["geoms"] if g["body"] > 0]
    hand = [g for g in bgeoms if L["bodies"][g["body"]]["name"] == "lunate_r"]
    assert len(hand) > 24, f"expected lunate_r to have > 24 geoms, got {len(hand)}"
    gids = [mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, g["name"]) for g in hand]
    centre = np.mean([d.geom_xpos[gid] for gid in gids], axis=0)
    for g in bgeoms:
        if g["type"] != 4:
            continue
        gid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, g["name"])
        x = d.geom_xmat[gid].reshape(3, 3).T @ (centre - d.geom_xpos[gid])
        assert float(np.sum((x / np.asarray(g["size"])) ** 2)) > 1.0, f"overflow placement inside ellipsoid {g['name']}"
    q = q0.copy()
    v = np.zeros_like(v0)
    q[L["nq"]:L["nq"] + 3] = centre
    nco = len(s.island(q, v)["con"]["dist"])
    assert nco > 24, f"overflow placement staged only {nco} contacts (needs > 24)"
    return (q, v, 0), nco


def test_held_world_dropped_with_drop_world():
    """a world the engine holds for its capacity (a constructed placement staging more than NCO = 24 object-body contacts) goes
    through on_adjoint_flag='drop_world' as the body path's held worlds do: the window's backward completes, the world is recorded as
    dropped with its bad record (4) and its gradient is zero, and every other world's gradient is bit for bit that of the same window
    without it. (Before, Step14Obj refused drop_world, so a held world stopped the window.)"""
    import diffneusim as dn
    import test_objects_body as TB
    s, L, lay, mm, G = TB.build()
    P = list(TB.placements(s, L, mm, G))
    m = model(True)
    kept = within_capacity(m, P)
    ovf, nco = _nco_overflow_placement(TB, s, L, mm, P[0])
    assert within_capacity(m, [ovf]) == [], f"constructed placement ({nco} contacts) was not held by the engine"
    sel = [ovf] + kept[:5]
    out = {}
    for name, PP in (("with", sel), ("without", sel[1:])):
        d = coupled_data(dn, m, PP, torch.float64)
        n = d.n
        u = torch.full((n, m.nmus), 0.1, dtype=torch.float64, device="cuda")
        rng = np.random.default_rng(3)
        cq = torch.tensor(rng.standard_normal((len(sel), m.nq))[len(sel) - n:], dtype=torch.float64, device="cuda")
        cv = torch.tensor(rng.standard_normal((len(sel), m.nv))[len(sel) - n:], dtype=torch.float64, device="cuda")
        tape = dn.Tape(m, d, horizon=1, on_adjoint_flag="drop_world", max_dropped=4)
        tape.reset()
        q = d.q.clone().requires_grad_(True)
        v = d.v.clone().requires_grad_(True)
        x = dn.diff.step(m, tape, q, v, d.lce.clone(), d.act.clone(), u, d.warm.clone())
        gq, gv = torch.autograd.grad((x[0] * cq).sum() + (x[1] * cv).sum(), (q, v))
        tape.reset()   # (refuses a window with an undroppable flag)
        out[name] = (gq.clone(), gv.clone(), list(tape.dropped))
    gq, gv, dropped = out["with"]
    assert [(e["world"], e["reason"] & 4) for e in dropped] == [(0, 4)], dropped
    assert torch.count_nonzero(gq[0]) == 0 and torch.count_nonzero(gv[0]) == 0, "the held world passed a gradient"
    assert torch.equal(gq[1:], out["without"][0]) and torch.equal(gv[1:], out["without"][1]), "another world's gradient changed"
    assert out["without"][2] == []
    print(f"\nheld world ({nco} contacts) dropped by drop_world: {dropped}; the other {len(sel) - 1} worlds' gradients bit for bit those without it")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_coupled_step_n1_matches_batch_bitwise(tmp_path, dtype):
    """dn.step on a body-coupled objects model at n = 1 against the same world inside a batch (n = 4), bit for bit over 3 control
    steps with active body-object coupling (api.py's coupled branch must clone object buffers so n = 1 does not alias Data storage)"""
    import diffneusim as dn
    from diffneusim.objects import Object, write_model
    pair = dict(condim=3, friction=0.7, solref=(0.02, 1.0), solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.002, gap=0.0)
    sphere = Object.sphere("sphere0", radius=0.1, mass=1.0, inertia="shell")
    path = write_model(tmp_path / f"sphere_n1_{dtype}.dnmodel", "M356C-SRC", [sphere],
                       [dict(object="sphere0", with_=w, law="soft", **pair) for w in ("floor", "body")])
    m = dn.Model.load(path)
    q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=dtype, device="cuda")
    a0_row = torch.full((m.nmus,), 0.5 * (math.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    # world TARGET in the batch shares the exact start state and excitations of the n = 1 run; pos starts ~1 cm clear of tibia_r
    N, TARGET, STEPS = 4, 2, 3
    pos = torch.tensor([[0.50, 1.50, 0.30], [0.14, 0.08, 0.32], [0.10, -0.078, 0.287], [-0.40, -1.20, 0.25]], dtype=dtype, device="cuda")
    lin = torch.tensor([[1.0, 0.0, -2.0], [-1.5, 0.0, -0.5], [-2.5, 0.0, -0.5], [0.5, 0.5, -1.0]], dtype=dtype, device="cuda")
    ang = torch.tensor([[0.0, 5.0, 0.0], [1.0, -2.0, 0.5], [0.5, 1.5, -1.0], [-2.0, 0.0, 1.0]], dtype=dtype, device="cuda")
    d1, db = dn.Data(m, n=1, dtype=dtype), dn.Data(m, n=N, dtype=dtype)
    dn.reset(m, d1, q0[None].contiguous(), act=a0_row[None].contiguous(),
             objects={"sphere0": dict(pos=pos[TARGET:TARGET + 1], linvel=lin[TARGET:TARGET + 1], angvel=ang[TARGET:TARGET + 1])})
    dn.reset(m, db, q0[None].expand(N, -1).contiguous(), act=a0_row[None].expand(N, -1).contiguous(),
             objects={"sphere0": dict(pos=pos, linvel=lin, angvel=ang)})
    g = torch.Generator(device="cuda").manual_seed(60)
    coupled_substeps = 0
    for _ in range(STEPS):
        ub = 0.25 * torch.rand(N, m.nmus, generator=g, dtype=dtype, device="cuda")
        u1 = ub[TARGET:TARGET + 1].contiguous()
        st1, fl1 = dn.step(m, d1, u1)
        stb, flb = dn.step(m, db, ub)
        coupled_substeps += int((d1.object_coupled != 0).sum())
        assert torch.equal(st1[0], stb[TARGET]) and torch.equal(fl1[0], flb[TARGET])
        assert torch.equal(d1.object_coupled[:, 0], db.object_coupled[:, TARGET])
        for a, b in ((d1.q, db.q), (d1.v, db.v), (d1.warm, db.warm), (d1.lce, db.lce), (d1.act, db.act)):
            assert torch.equal(a[0], b[TARGET]), "n = 1 coupled step differs from the same world inside a batch"
    assert coupled_substeps > 0, "expected the sphere to couple with the body during the test steps"
    print(f"\n[n=1 bitwise] {dtype}: {STEPS} steps, {coupled_substeps} coupled substeps, n=1 matches batch world {TARGET} bit for bit")
