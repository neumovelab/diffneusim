"""The model's impact options on the GPU engine (tests/test_impact_option.py for the option block and readbacks):
  - impact_iterations (cap only, tolerance unset): worlds whose impact solve does not meet tolerance within the cap are held (body and
    object state unchanged), flagged with engine14.FLAG_IMPACT_CAP (1 << 10) beside overflow, counted per step in d.impact_capped
    (untaped) and tape.impact_capped (taped), stay held on subsequent steps without re-solving, and clear once reset (dn.reset untaped,
    dn.diff.set_state taped). On the taped path, on_adjoint_flag="raise" refuses the window (never differentiates an unconverged iterate),
    and on_adjoint_flag="drop_world" zeroes only the capped worlds' gradients while every other world keeps the default build's bits.
  - impact_tolerance (tolerance only, cap unset; and both together): looser tolerance converges a slow impact without holding; tighter
    tolerance below float32 rounding caps even a single-contact impact.
  - unset (default): readback (20000, 0.0), zero IMPACT flags in compiled_options(), and bit-for-bit identical states and gradients on
    converging worlds against the capped build.

    python -m pytest tests/test_impact_option_gpu.py -q      (needs a CUDA GPU; prebuild the objects extensions per option and libsoft14.so on a CPU node so no GPU job builds)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.objects import Object, write_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7), margin=0.002)


def _model(tmp_path, name, option=None):
    objs = [Object.sphere("sphere0", radius=0.11, mass=0.45, inertia="shell")]
    pairs = [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)]
    return write_model(tmp_path / name, BODY, objs, pairs, option=option)


# Synthetic placements on M356C-SRC's standing keyframe (tibia_r at [-0.0539, -0.0759, 0.4448], tibia midpoint at [-0.0539, 0, 0.4448]):
#   0: 2-capsule right-shin hit (stalls at default f64 / cap 50; converges at tol 0.1)
#   1: 4-contact bilateral-shin hit (hits cap 50 in f32 and f64; converges under default 20,000)
#   2: 7-contact floor + right-foot hit (converges < 50 sweeps at default f32 tol; hits cap 20 at tol 1e-12 in f32)
#   3: free air (uncoupled, never caps)
CHILD = r'''
import json, sys
sys.path.insert(0, {root!r})
import numpy as np, torch
import diffneusim as dn

m = dn.Model.load({model!r})
from diffneusim.engine import engine14 as E
dtype = torch.float32 if {dtype!r} == "f32" else torch.float64
d = dn.Data(m, n=4, dtype=dtype)
q0 = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
tr = np.array([-0.0539, -0.0759, 0.4448])
mid = np.array([-0.0539, 0.0, 0.4448])
pos = np.array([
    [tr[0], tr[1] - 0.155, 0.30],
    [mid[0] + 0.03, mid[1], 0.30],
    [tr[0] + 0.145, tr[1], 0.105],
    [mid[0] + 1.0, mid[1], 1.0],
])
vel = np.array([
    [0.0, 2.0, 0.0],
    [-3.0, 0.2, -1.0],
    [-2.0, 0.0, -1.5],
    [0.0, 0.0, 0.0],
])
T = lambda x: torch.tensor(x, dtype=dtype, device="cuda")
qb = T(q0).expand(4, -1).contiguous()
dn.reset(m, d, qb, objects={{"sphere0": dict(pos=T(pos), linvel=T(vel))}})
q_init, v_init, l_init, a_init, w_init = (x.clone() for x in (d.q, d.v, d.lce, d.act, d.warm))
u = torch.full((4, m.nmus), 0.1, dtype=dtype, device="cuda")

# Untaped: 2 steps from start (held worlds stay held and latched on step 1)
_, fl0 = dn.step(m, d, u)
q_step0, v_step0 = d.q.clone(), d.v.clone()
_, fl1 = dn.step(m, d, u)
q_step1, v_step1 = d.q.clone(), d.v.clone()

# Untaped reset check: reset world 0 to inside pelvis ellipsoid mm55 (the sphere-ellipsoid inside path) and world 1 to free air; step once.
# World 0's latch must clear and hit the inside hold (overflow, NOT FLAG_IMPACT_CAP, coupled = inside|mask = 1); world 1 moves freely.
mask01 = torch.tensor([True, True, False, False], device="cuda")
pos_reset = pos.copy()
pos_reset[0] = np.array([q0[0] - 0.08, q0[1] - 0.07, q0[2] - 0.03])
pos_reset[1] = pos[3]
vel_reset = vel.copy(); vel_reset[:2] = vel[3]
dn.reset(m, d, qb, mask=mask01, objects={{"sphere0": dict(pos=T(pos_reset), linvel=T(vel_reset))}})
q_after_reset = d.q.clone()
_, fl2 = dn.step(m, d, u)
inside_held = bool(torch.equal(d.q[0], q_after_reset[0]))
inside_coupled = int(d.object_coupled[0, 0])
moved_w1_after_reset = not torch.equal(d.q[1], q_after_reset[1])
# Reset world 0 from inside ellipsoid to free air and step: inside hold must not arm the impact-cap latch
pos_clear = pos.copy(); pos_clear[:2] = pos[3]
vel_clear = vel.copy(); vel_clear[:2] = vel[3]
dn.reset(m, d, qb, mask=torch.tensor([True, False, False, False], device="cuda"),
         objects={{"sphere0": dict(pos=T(pos_clear), linvel=T(vel_clear))}})
q_after_inside = d.q.clone()
_, fl3 = dn.step(m, d, u)
moved_w0_after_inside = not torch.equal(d.q[0], q_after_inside[0])

# Taped: verify raise on default on_adjoint_flag when any world is capped
raised = False
raise_msg = ""
raise_logged = []
if {check_taped!r}:
    t_raise = dn.Tape(m, d, horizon=1)
    qr = q_init.clone().requires_grad_(True)
    ur = u.clone().requires_grad_(True)
    q1, v1, _, _, _ = dn.diff.step(m, t_raise, qr, v_init.clone(), l_init.clone(), a_init.clone(), ur, w_init.clone())
    (q1.sum() + v1.sum()).backward()
    try:
        t_raise.reset()
    except AssertionError as exc:
        raise_msg = str(exc)
        assert "the adjoint flagged" in raise_msg, raise_msg
        raised = True
        raise_logged = [(e["step"], e["worlds"]) for e in t_raise.impact_capped]

# Taped with drop_world: 2 steps, then verify mid-window diff.set_state clears the latch
# (capped_gradients="keep" isolates adjoint overflow drops from the body Newton cap on world 2's coupled hit)
t_drop = dn.Tape(m, d, horizon=2, on_adjoint_flag="drop_world", max_dropped=10, allow_cut=True, capped_gradients="keep")
q_in = q_init.clone().requires_grad_(True)
u_in = u.clone().requires_grad_(True)
q, v, l, a, w = q_in, v_init.clone(), l_init.clone(), a_init.clone(), w_init.clone()
for _ in range(2):
    q, v, l, a, w = dn.diff.step(m, t_drop, q, v, l, a, u_in, w)
iv_rec = torch.int32 if dtype == torch.float32 else torch.int64
cap_rec_flags = t_drop.window.rec[0, 0, :, t_drop.window.flag_word].contiguous().view(iv_rec).cpu().tolist()
(q.sum() + v.sum()).backward()
t_drop.reset()
drop_logged = [(e["step"], e["worlds"]) for e in t_drop.impact_capped]
dropped = [(e["world"], e["reason"]) for e in t_drop.dropped]
qgrad_zero = [bool((q_in.grad[i] == 0).all()) for i in range(4)]
ugrad_zero = [bool((u_in.grad[i] == 0).all()) for i in range(4)]
grads_finite = bool(torch.isfinite(q_in.grad).all() and torch.isfinite(u_in.grad).all())

# Taped inside-ellipsoid hold (world 0 inside pelvis ellipsoid mm55, worlds 1..3 free air): must carry kTapeOverflow WITHOUT kTapeImpactCap and drop reason=4
t_in = dn.Tape(m, d, horizon=1, on_adjoint_flag="drop_world", max_dropped=10, allow_cut=True, capped_gradients="keep")
pos_in = pos.copy(); pos_in[0] = pos_reset[0]; pos_in[1:] = pos[3]
vel_in = vel.copy(); vel_in[:] = vel[3]
dn.reset(m, d, qb, objects={{"sphere0": dict(pos=T(pos_in), linvel=T(vel_in))}})
qi_in = d.q.clone().requires_grad_(True)
ui_in = u.clone().requires_grad_(True)
q1i, v1i, _, _, _ = dn.diff.step(m, t_in, qi_in, d.v.clone(), d.lce.clone(), d.act.clone(), ui_in, d.warm.clone())
inside_rec_flags = t_in.window.rec[0, 0, :, t_in.window.flag_word].contiguous().view(iv_rec).cpu().tolist()
(q1i.sum() + v1i.sum()).backward()
t_in.reset()
inside_dropped = [(e["world"], e["reason"]) for e in t_in.dropped]

# Mid-window diff.set_state reset check: step 0 caps worlds 0,1; reset world 0 to world 3's clean state before step 1
t_mid = dn.Tape(m, d, horizon=2, on_adjoint_flag="drop_world", max_dropped=10, allow_cut=True)
dn.reset(m, d, qb, objects={{"sphere0": dict(pos=T(pos_clear), linvel=T(vel_clear))}})
spec = dn.State.INTEGRATION & ~dn.State.OBJECT_ACTIVE
clean_row = dn.get_state(m, d, spec)[3]
q, v, l, a, w = q_init.clone().requires_grad_(True), v_init.clone(), l_init.clone(), a_init.clone(), w_init.clone()
q, v, l, a, w = dn.diff.step(m, t_mid, q, v, l, a, u.clone().requires_grad_(True), w)
m0 = torch.tensor([True, False, False, False], device="cuda")
q, v, l, a, w = dn.diff.set_state(m, (q, v, l, a, w), clean_row, spec, mask=m0)
q, v, l, a, w = dn.diff.step(m, t_mid, q, v, l, a, u.clone().requires_grad_(True), w)
(q.sum() + v.sum()).backward()
t_mid.reset()
mid_logged = [(e["step"], e["worlds"]) for e in t_mid.impact_capped]

if {out!r}:
    torch.save(dict(q0=q_step0.cpu(), v0=v_step0.cpu(), q1=q_step1.cpu(), v1=v_step1.cpu(),
                    qgrad=q_in.grad.cpu(), ugrad=u_in.grad.cpu()), {out!r})

default_stall = None
if {check_default_stall!r}:
    pos_st = pos.copy(); vel_st = vel.copy()
    pos_st[0] = np.array([-0.0289, -0.0697, 0.3594])
    vel_st[0] = np.array([-0.3717, -3.7510, 0.0046])
    dn.reset(m, d, qb, objects={{"sphere0": dict(pos=T(pos_st), linvel=T(vel_st))}})
    q_st0 = d.q.clone()
    v_st0, l_st0, a_st0, w_st0 = d.v.clone(), d.lce.clone(), d.act.clone(), d.warm.clone()
    _, fl_st = dn.step(m, d, u)
    t_st = dn.Tape(m, d, horizon=1, on_adjoint_flag="drop_world", max_dropped=10, allow_cut=True, capped_gradients="keep")
    q_st_in = q_st0.clone().requires_grad_(True)
    u_st_in = u.clone().requires_grad_(True)
    q1s, v1s, _, _, _ = dn.diff.step(m, t_st, q_st_in, v_st0, l_st0, a_st0, u_st_in, w_st0)
    st_rec_flags = t_st.window.rec[0, 0, :, t_st.window.flag_word].contiguous().view(iv_rec).cpu().tolist()
    (q1s.sum() + v1s.sum()).backward()
    t_st.reset()
    default_stall = dict(
        fl_cap=((fl_st & E.FLAG_IMPACT_CAP) != 0).cpu().tolist(),
        fl_ovf=((fl_st & 1) != 0).cpu().tolist(),
        w0_body_held=bool(torch.equal(d.q[0, :m.nq_body], q_st0[0, :m.nq_body])),
        w0_obj_held=bool(torch.equal(d.q[0, m.nq_body:], q_st0[0, m.nq_body:])),
        rec_flags=st_rec_flags,
        dropped=[(e["world"], e["reason"]) for e in t_st.dropped],
    )

imp_flags = [f for fl in dn.compiled_options().values() for f in fl if "IMPACT" in f]
held0 = [bool(torch.equal(q_step0[i], q_init[i]) and torch.equal(v_step0[i], v_init[i])) for i in range(4)]
held1 = [bool(torch.equal(q_step1[i], q_init[i]) and torch.equal(v_step1[i], v_init[i])) for i in range(4)]
print("RESULT " + json.dumps(dict(
    m_imp=[m.impact_iterations, m.impact_tolerance],
    ext_imp=[int(d.engine.ext.impact_iterations()), float(d.engine.ext.impact_tolerance())],
    imp_flags=imp_flags,
    fl0_cap=((fl0 & E.FLAG_IMPACT_CAP) != 0).cpu().tolist(),
    fl0_ovf=((fl0 & 1) != 0).cpu().tolist(),
    fl1_cap=((fl1 & E.FLAG_IMPACT_CAP) != 0).cpu().tolist(),
    fl2_cap=((fl2 & E.FLAG_IMPACT_CAP) != 0).cpu().tolist(),
    fl2_ovf=((fl2 & 1) != 0).cpu().tolist(),
    fl3_cap=((fl3 & E.FLAG_IMPACT_CAP) != 0).cpu().tolist(),
    fl3_ovf=((fl3 & 1) != 0).cpu().tolist(),
    held0=held0, held1=held1, inside_held=inside_held, inside_coupled=inside_coupled,
    moved_after_reset=[moved_w0_after_inside, moved_w1_after_reset],
    d_capped=d.impact_capped,
    raised=raised, raise_msg=raise_msg, raise_logged=raise_logged,
    cap_rec_flags=cap_rec_flags, inside_rec_flags=inside_rec_flags, inside_dropped=inside_dropped,
    drop_logged=drop_logged, dropped=dropped,
    qgrad_zero=qgrad_zero, ugrad_zero=ugrad_zero, grads_finite=grads_finite,
    mid_logged=mid_logged,
    default_stall=default_stall,
)))
'''


def _run(model, dtype="f32", out="", check_taped=True, check_default_stall=False):
    code = CHILD.format(root=str(ROOT), model=str(model), dtype=dtype, out=str(out), check_taped=check_taped,
                        check_default_stall=check_default_stall)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stderr:\n{r.stderr[-4000:]}\nstdout:\n{r.stdout[-2000:]}"
    return json.loads(r.stdout.split("RESULT ", 1)[1])


def test_gpu_impact_cap_holds_flags_counts_and_skips_until_reset(tmp_path):
    """impact_iterations=50 (tolerance unset): holds and flags capped worlds on untaped and taped paths, drops only their gradients,
    skips re-solving until reset (dn.reset and dn.diff.set_state), and matches default bit for bit on converging worlds"""
    cap_pt, def_pt = tmp_path / "cap50.pt", tmp_path / "def.pt"
    r = _run(_model(tmp_path, "cap50.dnmodel", {"impact_iterations": 50}), dtype="f32", out=cap_pt)
    assert r["m_imp"] == [50, None] and r["ext_imp"] == [50, 0.0], r
    assert r["imp_flags"] == ["-DD16_X14_IMPACT_ITERS=50"], r["imp_flags"]
    assert r["fl0_cap"] == [True, True, False, False], r["fl0_cap"]
    assert r["fl0_ovf"] == [True, True, False, False], r["fl0_ovf"]
    assert r["fl1_cap"] == [True, True, False, False], r["fl1_cap"]
    assert r["held0"] == [True, True, False, False] and r["held1"] == [True, True, False, False], (r["held0"], r["held1"])
    assert r["fl2_cap"] == [False, False, False, False], r["fl2_cap"]
    assert r["fl2_ovf"] == [True, False, False, False], r["fl2_ovf"]
    assert r["inside_held"] and r["inside_coupled"] == 1, (r["inside_held"], r["inside_coupled"])
    assert r["fl3_cap"] == [False, False, False, False] and r["fl3_ovf"] == [False, False, False, False], (r["fl3_cap"], r["fl3_ovf"])
    assert r["moved_after_reset"] == [True, True], r["moved_after_reset"]
    assert r["d_capped"] == [2, 2, 0, 0], r["d_capped"]
    assert r["raised"] and r["raise_logged"] == [[0, [0, 1]]], (r["raised"], r["raise_logged"])
    assert "16: impact sweep cap" in r["raise_msg"] and "world 0 bits 16" in r["raise_msg"], r["raise_msg"]
    assert r["drop_logged"] == [[0, [0, 1]], [1, [0, 1]]], r["drop_logged"]
    assert r["dropped"] == [[0, 16], [1, 16]], r["dropped"]
    k_ovf, k_cap = 1, 1 << 16
    assert all((fl & (k_ovf | k_cap)) == (k_ovf | k_cap) for fl in r["cap_rec_flags"][:2]), r["cap_rec_flags"]
    assert all((fl & (k_ovf | k_cap)) == 0 for fl in r["cap_rec_flags"][2:]), r["cap_rec_flags"]
    assert (r["inside_rec_flags"][0] & k_ovf) != 0 and (r["inside_rec_flags"][0] & k_cap) == 0, r["inside_rec_flags"]
    assert r["inside_dropped"] == [[0, 4]], r["inside_dropped"]
    assert r["qgrad_zero"] == [True, True, False, False] and r["ugrad_zero"] == [True, True, False, False], r
    assert r["grads_finite"], r
    # Mid-window diff.set_state reset world 0 to clean state: step 0 caps [0, 1], step 1 caps only [1]
    assert r["mid_logged"] == [[0, [0, 1]], [1, [1]]], r["mid_logged"]

    # Default build (unset): readback (20000, 0.0), zero IMPACT flags, no FLAG_IMPACT_CAP on any world (including worlds 0 and 1
    # and a 20,000-sweep stall world, which overflows without bit 10 or kTapeImpactCap), empty d_capped/drop_logged, and converging
    # worlds 2..3 match cap50
    rd = _run(_model(tmp_path, "default.dnmodel"), dtype="f32", out=def_pt, check_taped=False, check_default_stall=True)
    assert rd["m_imp"] == [20000, None] and rd["ext_imp"] == [20000, 0.0], rd
    assert rd["imp_flags"] == [], rd["imp_flags"]
    assert rd["fl0_cap"] == [False, False, False, False], rd["fl0_cap"]
    assert rd["fl1_cap"] == [False, False, False, False], rd["fl1_cap"]
    assert rd["d_capped"] == [] and rd["drop_logged"] == [], (rd["d_capped"], rd["drop_logged"])
    ds = rd["default_stall"]
    assert ds["fl_cap"] == [False, False, False, False], ds
    assert ds["fl_ovf"][0] and ds["w0_body_held"] and ds["w0_obj_held"], ds
    assert (ds["rec_flags"][0] & k_ovf) != 0 and (ds["rec_flags"][0] & k_cap) == 0, ds["rec_flags"]
    assert ds["dropped"] == [[0, 4]], ds["dropped"]
    a, b = torch.load(cap_pt), torch.load(def_pt)
    for k in ("q0", "v0", "q1", "v1", "qgrad", "ugrad"):
        assert torch.equal(a[k][2:], b[k][2:]), f"{k} differs on converging worlds 2..3"


def test_gpu_impact_tolerance_independent(tmp_path):
    """impact_tolerance alone (cap unset) and together with impact_iterations: loosening converges a stalled f64 solve, tightening below
    float32 rounding caps even a 1-contact impact"""
    # Looser tolerance alone in f64: world 0 (which stalls at default 1e-13 / 20,000 sweeps) now converges without holding
    r_loose = _run(_model(tmp_path, "tol01.dnmodel", {"impact_tolerance": 0.1}), dtype="f64", check_taped=False)
    assert r_loose["m_imp"] == [20000, 0.1] and r_loose["ext_imp"] == [20000, 0.1], r_loose
    assert r_loose["imp_flags"] == ["-DD16_X14_IMPACT_TOL=0.1"], r_loose["imp_flags"]
    assert r_loose["fl0_cap"] == [False, False, False, False], r_loose["fl0_cap"]
    assert r_loose["held0"] == [False, False, False, False] and r_loose["d_capped"] == [0, 0, 0, 0], r_loose

    # Tighter tolerance with cap in f32: world 2 (7-contact floor+foot hit, < 50 sweeps at default 1e-6) cannot meet 1e-12 in 20 sweeps
    r_tight = _run(_model(tmp_path, "tight.dnmodel", {"impact_iterations": 20, "impact_tolerance": 1e-12}), dtype="f32")
    assert r_tight["m_imp"] == [20, 1e-12] and r_tight["ext_imp"] == [20, 1e-12], r_tight
    assert r_tight["imp_flags"] == ["-DD16_X14_IMPACT_ITERS=20", "-DD16_X14_IMPACT_TOL=1e-12"], r_tight["imp_flags"]
    assert r_tight["fl0_cap"] == [True, True, True, False], r_tight["fl0_cap"]
    assert r_tight["held0"] == [True, True, True, False] and r_tight["d_capped"] == [3, 3, 1, 1], r_tight
