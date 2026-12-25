"""GPU checks of the torque actuators on tests/test_torque_actuators.py's body T1 (a muscle and a filter motor on the same hinge, a
<motor> on the knee, a filterexact motor on a slide), in a fresh subprocess (one body build per process), at four states (three seeded
random states in the air, one near the floor):

  1. The model's layout: m.nmot, m.nu = nmus + nmot, m.ctrl_names (the muscles then the motors, each in MJCF order) and m.ctrl_range.
  2. The device forward (dn.step, float64 and float32, three control steps, the muscle on and the motors' controls inside and past
     [-1, 1] with nonzero starting activations) against the CPU engine (the same kernels through the fiber shim) given the same motors'
     force (diffneusim.engine.motors14), with the CPU engine's own float32-vs-float64 difference printed beside it; d.mact against the
     motors' law.
  3. The summed force: the device's recorded tau of substep 0 (the muscles' and the applied force together, k_qfrc14) with a random
     applied force Q, minus the same with a zero force, is Q's substep 0, after 5 control steps of full excitation (the tendon taut,
     so the muscle's own tau is nonzero).
  4. The device backward (dn.diff.step) in float64 against central differences per input, at each state: q (along
     test_mjcf_muscles._perturb's tangent), v, every column of u (the muscle's and the motors': both groups of controls together) and
     mact, through a loss on q1, v1, lce1 and mact1.
  5. The batched backward: the four states as one Data of 4 worlds, each world's loss weights its own, give each world's gradients of
     section 4 (the applied force's cotangent [nsub][n][NV] and the motors' torch path, world by world); the same in float32 against
     float64 (the default dtype's adjoint).
  6. Two control steps on one tape: the step-0 controls (both groups) and mact reach a loss on the second step's outputs, through
     mact1 carried into the second dn.diff.step, against central differences.
  7. Clipped controls: a motor's control past [-1, 1] has gradient 0, the others not.
  8. The state and the API with motors: dn.get_state / dn.set_state of State.MACT (width nmot) and State.PHYSICS (with mact), and
     dn.diff.get_state / dn.diff.set_state's six-element tuple; dn.reset's mact as a list, and its refusal of a wrong shape; dn.step's
     refusal of u [n, nmus] on a body with motors.

Each section prints its numbers as it finishes (a PART line). The tolerances are tests/test_hinge_exp_gpu.py's. All of it once with the
default muscle stage and once with the model option lane_world, whose reverse hands the applied force's cotangent on by itself.

    python -m pytest tests/test_torque_actuators_gpu.py -s      (needs a CUDA GPU)
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

LABELS = ("random 1", "random 2", "random 3", "random, near the floor")
US = [[0.2, 0.4, -0.7, 0.9], [0.3, 1.7, -2.0, -1.3], [0.1, -1.0, 1.0, 0.0], [0.25, 0.6, 0.3, -0.5]]   # [N, nu]: the muscle, then the motors
MACT0 = [[0.1, 0.0, -0.3], [-0.6, 0.0, 0.8], [1.0, 0.0, -1.0], [0.2, 0.0, 0.4]]                       # [N, nmot]
U_ADJ = [0.25, 0.3, -0.5, 0.6]     # the backward's controls, inside (-1, 1) (away from the clip's corners)
MACT_ADJ = [0.15, 0.0, -0.2]

PROBE = """
import json, pathlib, numpy as np, torch, diffneusim as dn

bdir = pathlib.Path({bdir!r})
m = dn.Model.load(bdir)   # first: it names the body build (D16_BODY) that the imports below read
import test_mjcf_muscles as TM
from diffneusim.engine import cpu14, cpu_lib, d16_body as B
from diffneusim.engine.motors14 import Motors
from diffneusim.engine import engine14 as E
assert E.LANE_WORLD == m.lane_world == {lane_world!r}
assert "#define D16_BODY_QFRC" in B.X14.read_text(), "the x14 header does not define D16_BODY_QFRC"
L = json.loads(m.law_path.read_text())
res = dict(layout=dict(nmus=m.nmus, nmot=m.nmot, nu=m.nu, ctrl_names=list(m.ctrl_names), ctrl_range=m.ctrl_range.tolist()))
print("PART layout " + json.dumps(res["layout"]), flush=True)
qs, vs, us, a0s = np.array({qs!r}), np.array({vs!r}), np.array({us!r}), np.array({a0s!r})
N = len(qs)
lib = cpu_lib.build(B.TAG, flags=["-DD16_X14_MILLARD"], no_varinit=True, header_root=B.HEADER_ROOT, headers=B.HEADERS)
cpu = {{}}
for name, dt in (("f64", torch.float64), ("f32", torch.float32)):
    d = dn.Data(m, n=N, dtype=dt)
    dn.reset(m, d, torch.tensor(qs, dtype=dt, device="cuda"), mact=torch.tensor(a0s, dtype=dt, device="cuda"))
    d.v.copy_(torch.tensor(vs, dtype=dt, device="cuda"))
    u = torch.tensor(us, dtype=dt, device="cuda")
    c = cpu14.CpuEngine14(N, dt, str(bdir / "case"), lib)
    mots = Motors(L["motors"], m.nv, m.timestep, dt, "cpu")
    cq, cv, cw, cl, ca = (x.cpu().clone() for x in (d.q, d.v, d.warm, d.lce, d.act))
    cm = torch.tensor(a0s, dtype=dt)
    with torch.no_grad():
        for _ in range(3):
            dn.step(m, d, u)
            f, cm = mots.forces(u.cpu()[:, m.nmus:], cm, m.nsub)
            o = c.control_step(cq, cv, cw, cl, ca, u.cpu()[:, :m.nmus].contiguous(), qfrc=f)
            cq, cv, cw, cl, ca = o["qpos"], o["qvel"], o["warm"], o["lce"], o["a"]
    cpu[name] = (cq.double(), cv.double(), cl.double())
    res[name] = dict(dq=float((d.q.cpu() - cq).abs().max()), dv=float((d.v.cpu() - cv).abs().max()), dlce=float((d.lce.cpu() - cl).abs().max()),
                     dmact=float((d.mact.cpu() - cm).abs().max()), finite=bool(torch.isfinite(d.q).all() and torch.isfinite(d.v).all()))
for i, k in enumerate(("q", "v", "lce")):
    a, b = cpu["f64"][i], cpu["f32"][i]
    scale = 1.0 + float(a.abs().max())
    res["cpu32_d" + k] = float((b - a).abs().max())
    res["cpu32_rel_d" + k], res["gpu32_rel_d" + k] = res["cpu32_d" + k] / scale, res["f32"]["d" + k] / scale
print("PART forward " + json.dumps({{k: v for k, v in res.items() if k != "layout"}}), flush=True)
# the summed force: substep 0's recorded tau with Q minus with zero is Q[0] (the muscles' tau and every other term from the same state)
d = dn.Data(m, n=N, dtype=torch.float64)
dn.reset(m, d, torch.tensor(qs, dtype=torch.float64, device="cuda"))
d.v.copy_(torch.tensor(vs, dtype=torch.float64, device="cuda"))
um = torch.tensor(us, dtype=torch.float64, device="cuda")[:, :m.nmus].contiguous()
u1 = torch.zeros(N, m.nu, dtype=torch.float64, device="cuda"); u1[:, :m.nmus] = 1.0
with torch.no_grad():   # (the muscle excited for 5 control steps: its tendon taut, so its own tau is nonzero and the two forces are summed)
    for _ in range(5):
        dn.step(m, d, u1)
Q = torch.tensor(np.random.default_rng(17).normal(size=(m.nsub, N, m.nv)) * 3.0, dtype=torch.float64, device="cuda")
rt = []
with torch.no_grad():
    for f in (Q, torch.zeros_like(Q)):
        d.engine.control_step(d.q, d.v, d.warm, d.lce, d.act, um, record=True, qfrc=f)
        rt.append(d.engine.rec["tau"][0].clone())
scale = 1.0 + float(rt[1].abs().max())
res["rec_tau"] = dict(err=float((rt[0] - rt[1] - Q[0]).abs().max()) / scale, q_max=float(Q[0].abs().max()),
                      tau_max=float(rt[1].abs().max()))
print("PART rec_tau " + json.dumps(res["rec_tau"]), flush=True)
# the backward in float64 against central differences (q along TM._perturb's tangent per dof, v, every u column, mact), at each state
eps = 1e-6
rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))
res["adj"] = []
for w in range(N):
    d = dn.Data(m, n=1, dtype=torch.float64)
    q0 = torch.tensor(qs[w:w + 1], dtype=torch.float64, device="cuda")
    dn.reset(m, d, q0)
    v0 = torch.tensor(vs[w:w + 1], dtype=torch.float64, device="cuda")
    l0, a0 = d.lce.clone(), d.act.clone()
    w0 = torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
    u0 = torch.tensor([{u_adj!r}], dtype=torch.float64, device="cuda")
    m0 = torch.tensor([{mact_adj!r}], dtype=torch.float64, device="cuda")
    rng = np.random.default_rng(778 + w)
    wq, wv, wl, wm = (torch.tensor(rng.normal(size=(1, k)), dtype=torch.float64, device="cuda") for k in (m.nq, m.nv, m.nmus, m.nmot))
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    qg, vg, lg, ag, ug, mg = (x.clone().requires_grad_(True) for x in (q0, v0, l0, a0, u0, m0))
    qo, vo, lo, ao, _, mo = dn.diff.step(m, tape, qg, vg, lg, ag, ug, w0, mact=mg)
    ((qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum() + (mo * wm).sum()).backward()
    gq, gv, gu, gm = (x.grad[0].cpu().numpy() for x in (qg, vg, ug, mg))

    def loss(qq, vv, uu, mm):
        with torch.no_grad():
            tape.reset()
            q1, v1, l1, _, _, m1 = dn.diff.step(m, tape, qq, vv, l0, a0, uu, w0, mact=mm)
            return float((q1 * wq).sum() + (v1 * wv).sum() + (l1 * wl).sum() + (m1 * wm).sum())

    fq, tq, fv, fu, fm = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nu), np.zeros(m.nmot)
    for j in range(m.nv):
        qp, qm = TM._perturb(qs[w], L, j, eps), TM._perturb(qs[w], L, j, -eps)
        fq[j] = (loss(torch.tensor(qp[None], dtype=torch.float64, device="cuda"), v0, u0, m0)
                 - loss(torch.tensor(qm[None], dtype=torch.float64, device="cuda"), v0, u0, m0)) / (2 * eps)
        tq[j] = float(np.dot(gq, (qp - qm) / (2 * eps)))
        dv = torch.zeros_like(v0); dv[0, j] = eps
        fv[j] = (loss(q0, v0 + dv, u0, m0) - loss(q0, v0 - dv, u0, m0)) / (2 * eps)
    for j in range(m.nu):
        du = torch.zeros_like(u0); du[0, j] = eps
        fu[j] = (loss(q0, v0, u0 + du, m0) - loss(q0, v0, u0 - du, m0)) / (2 * eps)
    for j in range(m.nmot):
        dm = torch.zeros_like(m0); dm[0, j] = eps
        fm[j] = (loss(q0, v0, u0, m0 + dm) - loss(q0, v0, u0, m0 - dm)) / (2 * eps)
    res["adj"].append(dict(state={labels!r}[w], eq=rel(tq, fq), ev=rel(gv, fv), eu_mus=rel(gu[:m.nmus], fu[:m.nmus]),
                           eu_mot=rel(gu[m.nmus:], fu[m.nmus:]), em=rel(gm, fm), gu=gu.tolist(), gm=gm.tolist(), gq=gq.tolist(),
                           gv=gv.tolist()))
print("PART adjoint " + json.dumps([{{k: v for k, v in a.items() if k not in ("gq", "gv")}} for a in res["adj"]]), flush=True)
# 5. the batched backward: all states in one Data, each world's loss weights its own (the seeds of section 4)
def batched(dt):
    d = dn.Data(m, n=N, dtype=dt)
    q0 = torch.tensor(qs, dtype=dt, device="cuda")
    dn.reset(m, d, q0)
    v0 = torch.tensor(vs, dtype=dt, device="cuda")
    W = [[torch.tensor(r.normal(size=(1, k)), dtype=dt, device="cuda") for k in (m.nq, m.nv, m.nmus, m.nmot)]
         for r in (np.random.default_rng(778 + w) for w in range(N))]
    wq, wv, wl, wm = (torch.cat([W[w][i] for w in range(N)]) for i in range(4))
    u0 = torch.tensor([{u_adj!r}] * N, dtype=dt, device="cuda")
    m0 = torch.tensor([{mact_adj!r}] * N, dtype=dt, device="cuda")
    tape = dn.Tape(m, d, horizon=1)
    tape.reset()
    qg, vg, lg, ag, ug, mg = (x.clone().requires_grad_(True) for x in (q0, v0, d.lce.clone(), d.act.clone(), u0, m0))
    qo, vo, lo, ao, _, mo = dn.diff.step(m, tape, qg, vg, lg, ag, ug, torch.zeros_like(v0), mact=mg)
    ((qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum() + (mo * wm).sum()).backward()
    return [x.grad.double().cpu().numpy() for x in (qg, vg, ug, mg)]
ref = [np.array([a[k] for a in res["adj"]]) for k in ("gq", "gv", "gu", "gm")]
g64, g32 = batched(torch.float64), batched(torch.float32)
res["batched"] = dict(n=N, f64_vs_n1=max(rel(a, b) for a, b in zip(g64, ref)), f32_vs_f64=max(rel(a, b) for a, b in zip(g32, g64)))
print("PART batched " + json.dumps(res["batched"]), flush=True)
# 6. two control steps on one tape, state 0: the step-0 controls and mact through mact1 into the second step
d = dn.Data(m, n=1, dtype=torch.float64)
q0 = torch.tensor(qs[:1], dtype=torch.float64, device="cuda")
dn.reset(m, d, q0)
v0 = torch.tensor(vs[:1], dtype=torch.float64, device="cuda")
l0, a0, w0 = d.lce.clone(), d.act.clone(), torch.zeros(1, m.nv, dtype=torch.float64, device="cuda")
u0 = torch.tensor([{u_adj!r}], dtype=torch.float64, device="cuda")
u1 = torch.tensor([[0.4, -0.2, 0.7, 0.1]], dtype=torch.float64, device="cuda")
m0 = torch.tensor([{mact_adj!r}], dtype=torch.float64, device="cuda")
rng = np.random.default_rng(991)
# (the loss reads the fibre lengths too: after the reset the muscle's tendon is slack, so its control reaches q and v only later)
wq, wv, wl, wm = (torch.tensor(rng.normal(size=(1, k)), dtype=torch.float64, device="cuda") for k in (m.nq, m.nv, m.nmus, m.nmot))
tape = dn.Tape(m, d, horizon=2)

def two(uu, mm):
    tape.reset()
    q1, v1, l1, a1, w1, m1 = dn.diff.step(m, tape, q0, v0, l0, a0, uu, w0, mact=mm)
    q2, v2, l2, _, _, m2 = dn.diff.step(m, tape, q1, v1, l1, a1, u1, w1, mact=m1)
    return (q2 * wq).sum() + (v2 * wv).sum() + (l2 * wl).sum() + (m2 * wm).sum()

ug, mg = u0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
two(ug, mg).backward()
gu2, gm2 = ug.grad[0].cpu().numpy(), mg.grad[0].cpu().numpy()
fu2, fm2 = np.zeros(m.nu), np.zeros(m.nmot)
with torch.no_grad():
    for j in range(m.nu):
        du = torch.zeros_like(u0); du[0, j] = eps
        fu2[j] = (float(two(u0 + du, m0)) - float(two(u0 - du, m0))) / (2 * eps)
    for j in range(m.nmot):
        dm = torch.zeros_like(m0); dm[0, j] = eps
        fm2[j] = (float(two(u0, m0 + dm)) - float(two(u0, m0 - dm))) / (2 * eps)
res["two_steps"] = dict(eu=rel(gu2, fu2), em=rel(gm2, fm2), gu=gu2.tolist(), gm=gm2.tolist())
print("PART two_steps " + json.dumps(res["two_steps"]), flush=True)
# 7. clipped controls: the hip and knee motors' controls past [-1, 1]
tape = dn.Tape(m, d, horizon=1)
tape.reset()
ug = torch.tensor([[0.25, 1.4, -1.6, 0.6]], dtype=torch.float64, device="cuda", requires_grad=True)
qo, vo, lo, _, _, mo = dn.diff.step(m, tape, q0, v0, l0, a0, ug, w0, mact=m0)
((qo * wq).sum() + (vo * wv).sum() + (lo * wl).sum() + (mo * wm).sum()).backward()
res["clipped_gu"] = ug.grad[0].cpu().tolist()
print("PART clipped " + json.dumps(res["clipped_gu"]), flush=True)
# 8. the state and the API with motors
d = dn.Data(m, n=2, dtype=torch.float64)
dn.reset(m, d, torch.tensor(qs[:2], dtype=torch.float64, device="cuda"), mact=[0.3, 0.0, -0.4])   # a list, [nmot], every world
ok = dict(reset_list=d.mact.cpu().tolist() == [[0.3, 0.0, -0.4]] * 2)
S = dn.State
ok["mact_size"] = dn.state_size(m, S.MACT) == m.nmot
ok["mact_get"] = bool(torch.equal(dn.get_state(m, d, S.MACT), d.mact))
phys = dn.get_state(m, d, S.PHYSICS)
ok["physics_has_mact"] = phys.shape[1] == dn.state_size(m, S.PHYSICS) and bool(torch.equal(phys[:, -m.nmot:], d.mact))
dn.set_state(m, d, torch.tensor([[0.5, 0.1, 0.2], [-0.5, 0.0, 0.9]], dtype=torch.float64, device="cuda"), S.MACT)
ok["mact_set"] = d.mact.cpu().tolist() == [[0.5, 0.1, 0.2], [-0.5, 0.0, 0.9]]
dn.set_state(m, d, phys, S.PHYSICS)
ok["physics_round_trip"] = bool(torch.equal(dn.get_state(m, d, S.PHYSICS), phys))
x = (d.q.clone(), d.v.clone(), d.lce.clone(), d.act.clone(), d.warm.clone(), d.mact.clone())
ok["diff_get"] = bool(torch.equal(dn.diff.get_state(m, x, S.MACT), x[5]))
x2 = dn.diff.set_state(m, x, torch.zeros(2, m.nmot, dtype=torch.float64, device="cuda"), S.MACT)
ok["diff_set"] = len(x2) == 6 and float(x2[5].abs().max()) == 0.0 and bool(torch.equal(x2[0], x[0]))
refused = {{}}
for name, fn, msg in (("reset mact shape", lambda: dn.reset(m, d, d.q.clone(), mact=torch.zeros(2, m.nmot + 1, dtype=torch.float64, device="cuda")), "mact is"),
                      ("step u without motors", lambda: dn.step(m, d, torch.zeros(2, m.nmus, dtype=torch.float64, device="cuda")), "")):
    import pytest
    with pytest.raises(AssertionError, match=msg) as e:
        fn()
    refused[name] = str(e.value)[:160]
res["api"] = dict(ok=ok, refused=refused)
print("PART api " + json.dumps(res["api"]), flush=True)
print("RESULT " + json.dumps(res))
"""


def gpu_states(B):
    """the four states of LABELS: tests/test_slide_joints.py's seeded random states (the root free, limited coordinates up to 0.05 past
    a bound), the last with the root low, and 0.1-scaled velocities"""
    import test_slide_joints as SJ
    st = SJ._states(B, 3, 61) + SJ._states(B, 1, 62, low=True)
    return [q.tolist() for q, _ in st], [(0.1 * v).tolist() for _, v in st]


@pytest.mark.parametrize("lane_world", (False, True))
def test_gpu_torque_actuators(tmp_path, lane_world):
    pytest.importorskip("mujoco")
    import test_torque_actuators as T
    from diffneusim.model import read_model
    from test_nonfree_root_gpu import F32_FLOOR, F32_SPREAD
    B = T.build_body(tmp_path / "T1")
    model, = pathlib.Path(B["c"]["body_dir"]).glob("*.dnmodel")
    model.write_text(json.dumps(dict(read_model(model), option={"lane_world": lane_world})))
    qs, vs = gpu_states(B)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")
    code = PROBE.format(bdir=str(B["c"]["body_dir"]), lane_world=lane_world, qs=qs, vs=vs, us=US, a0s=MACT0, u_adj=U_ADJ, mact_adj=MACT_ADJ, labels=list(LABELS))
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():   # every finished section's numbers, whatever happens next
        if line.startswith("PART "):
            print(f"[gpu] torque_actuators {line[5:]}")
    assert r.returncode == 0, f"exit {r.returncode}\nSTDOUT:\n{r.stdout[-3000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.loads(r.stdout.split("RESULT ", 1)[1])
    bad = []
    lay = res["layout"]
    if not (lay["nmus"] == 1 and lay["nmot"] == 3 and lay["nu"] == 4 and lay["ctrl_names"] == ["m_hip", "hip_mot", "knee_mot", "ext_mot"]
            and lay["ctrl_range"] == [[0.0, 1.0]] + [[-1.0, 1.0]] * 3):
        bad.append(f"layout {lay}")
    if not (res["f64"]["finite"] and res["f32"]["finite"]):
        bad.append("a non-finite state")
    if not (res["f64"]["dq"] < 1e-12 and res["f64"]["dv"] < 1e-11 and res["f64"]["dlce"] < 1e-12 and res["f64"]["dmact"] < 1e-14):
        bad.append(f"float64 forward {res['f64']}")
    if not res["f32"]["dmact"] < 1e-6:   # (the same torch law on both devices, from the same inputs: the device may contract to an FMA)
        bad.append(f"float32 mact {res['f32']['dmact']}")
    for k in ("q", "v", "lce"):   # the device's float32 against the CPU engine's, against the CPU's own float32 rounding
        bound = F32_SPREAD * res["cpu32_rel_d" + k] + F32_FLOOR
        if not res["gpu32_rel_d" + k] <= bound:
            bad.append(f"float32 forward {k}: {res['gpu32_rel_d' + k]:.3e} over {bound:.3e}")
    if not (res["rec_tau"]["err"] < 1e-14 and res["rec_tau"]["tau_max"] > 1e-3):   # (the muscle's own tau nonzero: a sum, not a copy)
        bad.append(f"summed force {res['rec_tau']}")
    for a in res["adj"]:
        if not (a["eq"] < 1e-5 and a["ev"] < 1e-5 and a["eu_mus"] < 1e-5 and a["eu_mot"] < 1e-5 and a["em"] < 1e-5):
            bad.append(f"adjoint {a['state']}: {a}")
        if not (abs(a["gu"][0]) > 0 and min(abs(x) for x in a["gu"][1:]) > 0):   # both groups of controls reach the loss
            bad.append(f"adjoint {a['state']}: a zero control gradient {a['gu']}")
    b = res["batched"]   # (each world's gradients are its own: the batch's float64 equals the single worlds' to round-off)
    if not (b["f64_vs_n1"] < 1e-12 and b["f32_vs_f64"] < 1e-3):
        bad.append(f"batched backward {b}")
    t = res["two_steps"]
    # (every control reaches the second step; mact only through the filters: a <motor>'s activation is its control, so its mact has none)
    if not (t["eu"] < 1e-5 and t["em"] < 1e-5 and min(abs(x) for x in t["gu"]) > 0 and abs(t["gm"][0]) > 0 and abs(t["gm"][2]) > 0):
        bad.append(f"two control steps {t}")
    c = res["clipped_gu"]   # (the hip and knee motors past [-1, 1]: no gradient; the muscle and the slide's motor inside: some)
    if not (c[1] == 0.0 and c[2] == 0.0 and abs(c[0]) > 0 and abs(c[3]) > 0):
        bad.append(f"clipped controls' gradient {c}")
    if not all(res["api"]["ok"].values()):
        bad.append(f"state / API with motors {res['api']}")
    assert not bad, "; ".join(bad)
