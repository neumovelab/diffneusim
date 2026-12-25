"""The impact phase dropping dependent contacts on the GPU (core/soft/gpu/objx14.cuh obj_impact, -DD16_X14_IMPACT_MERGE_TOL; the model option
impact_merge_tol), against the CPU reference (core/soft/x14/law14.h impact_phase with the same rule) and its reverse:
  - M356C-SRC with the arm raised clear of the body and a ball fired at the three lunate geoms (tests/test_impact_redundant.py's scene), whose
    nine rows are dependent: the CPU reference keeps fewer than three of them, the GPU engine's forward control step (float64, parts=14)
    matches the CPU reference's substeps, and diff.step's float64 gradient matches Richardson central differences of the engine's forward
    (the adjoint reads the fired record, which holds the kept contacts only: the check that it sees the forward's kept set)

    python -m pytest tests/test_impact_merge_gpu.py -q -s      (needs a CUDA GPU, mujoco==3.16.0 and the objects build for the merge option)
"""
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

import test_impact_adj_gpu as TG  # noqa: E402
import test_impact_redundant as TR  # noqa: E402
import test_impact_touch as T  # noqa: E402
from diffneusim.objects import write_model  # noqa: E402

MERGE = TR.MERGE


def test_gpu_dependent_contacts_forward_and_reverse():
    import diffneusim as dn
    scene = TR.lunate()
    states = []
    for q, v, _, conv in scene.sample(24):
        scene.s.set_impact_merge_tol(MERGE)
        _, nf, _, conv_k, _ = scene.s.impact(q, v)
        scene.s.set_impact_merge_tol(0.0)
        if nf < 3 and conv_k:   # a state where contacts are dropped, and the kept system converges
            states.append((q, v))
    assert len(states) >= 4, f"only {len(states)} states drop a contact"
    scene.s.set_impact_merge_tol(MERGE)
    path = pathlib.Path(tempfile.mkdtemp()) / "impact_merge_gpu.dnmodel"
    m = dn.Model.load(write_model(path, "M356C-SRC", [T.BALL], TR.BALL_PAIR, option={"impact_merge_tol": MERGE}))
    assert m.impact_merge_tol == MERGE
    TG._check_batch("lunate, dependent contacts dropped", m, scene.s, states[:8], ["sphere0"])


def test_gpu_drops_what_the_cpu_drops():
    """a dependent solution's velocity change is unique, so matching the CPU reference proves the GPU dropped the contacts only where the
    dropped contact's rows were not exactly spanned: on states where dropping changes the ball's velocity by more than 1e-4 m/s, the GPU's
    control step matches the CPU reference with the rule and misses the CPU reference without it"""
    import diffneusim as dn
    scene = TR.lunate()
    s = scene.s
    picked = []
    for q, v, _, conv in scene.sample(120):
        if not conv:
            continue
        v_all = s.impact(q, v)[0]
        s.set_impact_merge_tol(MERGE)
        v_kept, nf, _, conv_k, _ = s.impact(q, v)
        s.set_impact_merge_tol(0.0)
        if nf < 3 and conv_k and np.linalg.norm(v_kept[s.nv:s.nv + 3] - v_all[s.nv:s.nv + 3]) > 1e-4:
            picked.append((q, v))
    assert len(picked) >= 3, f"only {len(picked)} states where dropping a contact changes the ball by more than 1e-4 m/s"
    path = pathlib.Path(tempfile.mkdtemp()) / "impact_merge_gpu2.dnmodel"
    m = dn.Model.load(write_model(path, "M356C-SRC", [T.BALL], TR.BALL_PAIR, option={"impact_merge_tol": MERGE}))
    picked = picked[:6]
    d = TG._reset_states(dn, m, picked, ["sphere0"])
    n, nqb, nvb = d.n, m.nq_body, m.nv_body
    u = torch.zeros((n, m.nmus), dtype=torch.float64, device="cuda")
    with torch.no_grad():
        obj = TG._obj_dict(d, d.q, d.v, d.warm, n, nqb, nvb, 1)
        o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce.clone(),
                                  d.act.clone(), u, parts=14, obj=obj)
        gpu_v = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).cpu().numpy()
    for idx, (q, v) in enumerate(picked):
        err = {}
        for tol in (MERGE, 0.0):
            s.set_impact_merge_tol(tol)
            a = (q.copy(), v.copy(), np.zeros_like(v))
            for _ in range(m.nsub):
                *a, _st = s.substep(*a)
            err[tol] = np.linalg.norm(gpu_v[idx, nvb:nvb + 3] - a[1][nvb:nvb + 3])
        assert err[MERGE] < 1e-7, f"state {idx}: the GPU's ball velocity misses the CPU reference with the rule by {err[MERGE]:.2e} m/s"
        assert err[0.0] > 1e-6, f"state {idx}: the GPU's ball velocity equals the CPU reference without the rule ({err[0.0]:.2e} m/s)"
    # the reverse on these states: a gradient that read the dropped contacts would miss the differences of the kept system's forward
    s.set_impact_merge_tol(MERGE)
    TG._check_batch("kept set differs from the full set", m, s, picked, ["sphere0"])
    s.set_impact_merge_tol(0.0)


@pytest.mark.parametrize("depth", [(0.001, 0.006), (0.0102, 0.014)], ids=["shallow", "deep"])
def test_gpu_restaged_pass_forward_reverse_and_contact_output(depth):
    """a contact touched before the substep started (a leader, a nonzero event time): the positions move onto the event path and the pass
    is staged again, where the fired and the dropped contacts must leave the soft solve. The control step and the gradient match the CPU
    reference, and the contact output (d.object_contact) holds the ball's momentum change over the step less gravity's. At 1 to 6 mm the
    moved positions leave the dropped contacts hardly touching; at 10 to 14 mm they still penetrate, so one left in the soft solve shows"""
    import diffneusim as dn
    scene = TR.lunate(depth=depth)
    s, rng, picked = scene.s, np.random.default_rng(5), []
    for _ in range(600):
        q, v = scene.draw(rng)
        nf_all = s.impact(q, v)[1]
        s.set_impact_merge_tol(MERGE)
        _, nf, _, conv, _ = s.impact(q, v)
        early = nf > 0 and bool(np.any(s.last_impact_tau != 0.0)) and int(s.last_impact_lead.sum()) == 1
        s.set_impact_merge_tol(0.0)
        if early and conv and nf < nf_all:
            picked.append((q, v))
            if len(picked) == 8:
                break
    assert len(picked) >= 4, f"only {len(picked)} states drop a contact with a leader and a nonzero event time"
    path = pathlib.Path(tempfile.mkdtemp()) / "impact_merge_gpu4.dnmodel"
    m = dn.Model.load(write_model(path, "M356C-SRC", [T.BALL], TR.BALL_PAIR, option={"impact_merge_tol": MERGE}))
    s.set_impact_merge_tol(MERGE)
    TG._check_batch(f"restaged, depth {depth[0]:g} to {depth[1]:g} m", m, s, picked, ["sphere0"])
    s.set_impact_merge_tol(0.0)
    n, nqb, nvb = len(picked), m.nq_body, m.nv_body
    d = dn.Data(m, n=n, dtype=torch.float64, object_contact=True)
    q = torch.tensor(np.stack([p[0] for p in picked]), dtype=torch.float64, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in picked]), dtype=torch.float64, device="cuda")
    dn.reset(m, d, q[:, :nqb], objects=dict(sphere0=dict(pos=q[:, nqb:nqb + 3], quat=q[:, nqb + 3:], linvel=v[:, nvb:nvb + 3],
                                                          angvel=v[:, nvb + 3:])))
    d.v[:, :nvb] = v[:, :nvb]
    dn.step(m, d, torch.zeros((n, m.nmus), dtype=torch.float64, device="cuda"))
    g = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float64, device="cuda")
    dp = T.MASS * (d.v[:, nvb:nvb + 3] - v[:, nvb:nvb + 3] - g * (m.timestep * m.nsub))
    cf = d.object_contact[:, 0, :, :3]
    err = (cf.sum(1) - dp).norm(dim=1)
    print(f"\ncontact output vs the ball's momentum change, {n} states: worst {float(err.max()):.2e} N s of {float(dp.norm(dim=1).max()):.2f}")
    assert float(err.max()) < 1e-2, err


def _control_step_ball_v(m, states, dtype):
    import diffneusim as dn
    n, nqb, nvb = len(states), m.nq_body, m.nv_body
    d = dn.Data(m, n=n, dtype=dtype)
    q = torch.tensor(np.stack([p[0] for p in states]), dtype=dtype, device="cuda")
    v = torch.tensor(np.stack([p[1] for p in states]), dtype=dtype, device="cuda")
    a0 = torch.full((n, m.nmus), 0.5 * (np.tanh(-1.5) + 1.0), dtype=dtype, device="cuda")
    dn.reset(m, d, q[:, :nqb], act=a0, objects=dict(sphere0=dict(pos=q[:, nqb:nqb + 3], quat=q[:, nqb + 3:], linvel=v[:, nvb:nvb + 3],
                                                                  angvel=v[:, nvb + 3:])))
    d.v[:, :nvb] = v[:, :nvb]
    u = torch.zeros((n, m.nmus), dtype=dtype, device="cuda")
    with torch.no_grad():
        obj = TG._obj_dict(d, d.q, d.v, d.warm, n, nqb, nvb, 1)
        o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce.clone(),
                                  d.act.clone(), u, parts=14, obj=obj)
        return torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).double().cpu().numpy()[:, nvb:nvb + 3], o["flags"].cpu().numpy()


def test_gpu_float32_drops_like_float64():
    """the training precision: on states where dropping moves the ball by more than 1e-2 m/s, the float32 kernel's ball velocity after the
    control step is within 2e-3 m/s of the float64 kernel's (so it kept and dropped the same contacts), and no world is flagged"""
    import diffneusim as dn
    scene = TR.lunate()
    s, picked = scene.s, []
    for q, v, _, conv in scene.sample(120):
        if not conv:
            continue
        v_all = s.impact(q, v)[0]
        s.set_impact_merge_tol(MERGE)
        v_kept, nf, _, conv_k, _ = s.impact(q, v)
        s.set_impact_merge_tol(0.0)
        if nf < 3 and conv_k and np.linalg.norm(v_kept[s.nv:s.nv + 3] - v_all[s.nv:s.nv + 3]) > 1e-2:
            picked.append((q, v))
    assert len(picked) >= 3, f"only {len(picked)} states where dropping moves the ball by more than 1e-2 m/s"
    path = pathlib.Path(tempfile.mkdtemp()) / "impact_merge_gpu3.dnmodel"
    m = dn.Model.load(write_model(path, "M356C-SRC", [T.BALL], TR.BALL_PAIR, option={"impact_merge_tol": MERGE}))
    v64, f64 = _control_step_ball_v(m, picked[:6], torch.float64)
    v32, f32 = _control_step_ball_v(m, picked[:6], torch.float32)
    assert not (f64 | f32).any(), (f64, f32)
    err = np.linalg.norm(v32 - v64, axis=1)
    print(f"\nfloat32 vs float64 ball velocity after the control step, {len(err)} states: {np.round(err, 6).tolist()}")
    assert err.max() < 2e-3
