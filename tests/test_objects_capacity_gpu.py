"""Free objects at the larger contact capacity: the objects build (-DD16_X14_OBJ) with D16_X14_CAP_EXT, a model whose option block carries
nconmax / njmax and whose objects block a sphere paired with the floor and every body geom under the impact law. A body lying flat on the floor needs more
than 64 or 128 contacts (tests/test_capacity_wide_gpu.py's flat states); a sphere rolling into it on the floor couples to it.

The states: the flat body at root heights Z (past 128 contacts) and Z_UNDER (under 128), and the sphere on the floor beside it, rolling
toward its root at 2 m/s from 16 bearings and 12 distances; the engine's own first substep picks the placements whose sphere is coupled
to the body in it (the objects build's coupled mask), so no outside geometry is needed.

Each case runs in a fresh process that loads one model file, so its capacity and every other engine setting are that file's (they are
built into the process's engine at its first import). Where two capacities run the same worlds, the first process picks them at its own
capacity and the second takes the picks by index (the candidates are the same for both: the same body and the same placements).

  - at 192/831 the coupled flat worlds past 128 contacts hold every contact: no substep overflows and no world is held, the coupled
    k_post solves their rows past 256 and past 512; at 128/511 the same worlds overflow and are held
  - a process that loaded one capacity's model file refuses the other's (Model.load), and loads the same file again
  - float64 control steps from coupled flat worlds past 128 contacts against the CPU reference (the law's substep with the sphere in the
    body's island, the impact phase), the GPU's own muscle torques fed to the reference's substeps
  - 128/511 and 192/831 give the same bits on coupled worlds that stay under 128 contacts: the final state and every gradient of a
    taped window, float32 and float64, its capped solves' gradients kept (capped_gradients="keep": their first substeps stop at the
    law's cap while coupled, and the default zeroes such a world's gradient from that step back to the window's start). 192/831 picks
    the worlds, as it sees their contacts past 128: coupled in the first substep, under 128 contacts in every substep of the window,
    and accepted by the window's check (no world held: some are held for another of the forward's limits under 128 contacts, at both
    capacities)
  - the float64 gradient of chained control steps from coupled flat worlds past 128 contacts against central differences (a copy with the
    option iterations 50: the law's cap stops the deep states' first solves)
  - a tape filled with 0xFF bytes before the window gives the same bits as a zeroed one, on coupled worlds past 128 contacts and beside
    them (every record word the adjoint reads, the object block's included, is written by the forward)

    python -m pytest tests/test_objects_capacity_gpu.py -q -s      (a CUDA GPU; the builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"
Z_PAST = (0.0, -0.025)                                     # the flat body past 128 contacts (test_capacity_wide_gpu.py's Z_PAST)
Z_UNDER = (0.07, 0.09)                                     # under 128 contacts
IMPACT = dict(law="impact", friction=0.7, solref=[-10000.0, -1000.0], solreffriction=[-1.0, -350.0],
          impact=dict(speed=0.5, restitution=0.6, friction=0.7))

SCENE = r'''
import json, sys
import numpy as np, torch
sys.path.insert(0, ROOT)
import diffneusim as dn
R = 0.11
def flat_q(m, z):
    """the body file's qk keyframe turned supine (-90 degrees about the world y axis), its root at height z, at rest"""
    qk = np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt"))
    w1, x1, y1, z1 = np.cos(-np.pi / 4), 0.0, np.sin(-np.pi / 4), 0.0
    w2, x2, y2, z2 = qk[3:7]
    q = qk.copy()
    q[3:7] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
              w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
    q[2] = z
    return q
def candidates(m, zs):
    """per flat height, the sphere on the floor beside the body: 16 bearings x 12 distances from the root, rolling toward it at 2 m/s"""
    out = []
    for z in zs:
        qb = flat_q(m, z)
        for i in range(16):
            a = 2 * np.pi * i / 16
            u = np.array([np.cos(a), np.sin(a), 0.0])
            for r in np.linspace(0.15, 0.70, 12):
                p = np.array([qb[0] + r * u[0], qb[1] + r * u[1], R - 3e-4])
                out.append((qb, p, -2.0 * u))
    return out
def reset(m, d, P, dt):
    nqb, nvb = m.nq_body, m.nv_body
    q = torch.tensor(np.stack([p[0] for p in P]), dtype=dt, device="cuda")
    pos = torch.tensor(np.stack([p[1] for p in P]), dtype=dt, device="cuda")
    lv = torch.tensor(np.stack([p[2] for p in P]), dtype=dt, device="cuda")
    dn.reset(m, d, q, objects={"sphere0": dict(pos=pos, linvel=lv)})
def coupled_first(m, P):
    """the candidates whose sphere is coupled to the body in the first substep of a control step, at this build's capacity (float64)"""
    return [P[i] for i in coupled_index(m, P)]
def coupled_index(m, P):
    """coupled_first's candidates by their index in P"""
    d = dn.Data(m, n=len(P), dtype=torch.float64)
    reset(m, d, P, torch.float64)
    nqb, nvb, n = m.nq_body, m.nv_body, len(P)
    obj = dict(q=d.q[:, nqb:].reshape(n, 1, 7).clone(), v=d.v[:, nvb:].reshape(n, 1, 6).clone(), warm=d.warm[:, nvb:].reshape(n, 1, 6).clone(),
               active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms)
    u = torch.zeros(n, m.nmus, dtype=torch.float64, device="cuda")
    o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u, obj=obj)
    c0 = ((o["coupled"][0] & 0x7FFFFFFF) != 0).cpu().numpy()
    return [i for i in range(n) if c0[i]]
def picked(m, ZS, IDX):
    """(the candidates at heights ZS coupled in this process's first substep, or those at IDX, picked by another process; their indices)"""
    C = candidates(m, ZS)
    idx = coupled_index(m, C) if IDX is None else list(IDX)
    return [C[i] for i in idx], idx
def word(x):   # a record word's bits (float32: int32; float64: the low 32 bits of the int64)
    return int(x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int64).item()) & 0xFFFFFFFF
'''


def _model(tmp_path, nconmax, njmax, **more):
    from diffneusim.objects import Object, write_model
    opt = {"nconmax": nconmax, "njmax": njmax, **more}
    p = tmp_path / f"m356c_obj_cap{nconmax}{''.join(f'_{k}{v}' for k, v in more.items())}.dnmodel"
    return write_model(p, BODY, [Object.sphere("sphere0", radius=0.11, mass=0.45, inertia="shell")],
                       [dict(object="sphere0", with_="floor", **IMPACT), dict(object="sphere0", with_="body", **IMPACT)], option=opt)


def _py(code, ok=True):
    r = subprocess.run([sys.executable, "-c", f"ROOT = {str(ROOT)!r}\n" + SCENE + code], capture_output=True, text=True)
    if ok:
        assert r.returncode == 0, r.stderr[-4000:]
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    assert line, (r.stdout[-3000:], r.stderr[-3000:])
    return json.loads(line[-1][7:]), r


HOLD = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14
P, idx = picked(m, ZS, IDX)
n = len(P)
d = dn.Data(m, n=n)
reset(m, d, P, torch.float32)
L = engine14.tape_layout()
L["reserved"] = L["min_nu"] + 1
tape = dn.Tape(m, d, horizon=1, allow_diverged=True)
tape.reset()
g = torch.Generator(device="cuda").manual_seed(3)
u = (0.2 * torch.rand(n, m.nmus, generator=g, device="cuda")).requires_grad_(True)
q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
q0 = d.q.clone()
q1, v1, l1, a1, w1 = dn.diff.step(m, tape, q, v, d.lce, d.act, u, d.warm)
rec = tape.window.rec[0]
out = dict(capacity=list(engine14.CAPACITY), n=n, idx=idx, worlds=[], coupled=[int(x) for x in ((d.engine.obj["crec"] & 0x7FFFFFFF) != 0).any(0).cpu()])
for w in range(n):
    sub = []
    for k in range(m.nsub):
        hdr, res, fl = word(rec[k, w, L["hdr"]]), word(rec[k, w, L["reserved"]]), word(rec[k, w, L["flags"]])
        sub.append(dict(overflow=bool(fl & 1), contacts=(hdr & 255) | (res & 255) << 8, rows=((hdr >> 8) & 255) | ((res >> 8) & 255) << 8))
    out["worlds"].append(dict(sub=sub, held=bool(torch.equal(q1[w, :m.nq_body].detach(), q0[w, :m.nq_body]))))
(q1.sum() + v1.sum()).backward()
out.update(adj_flags=tape.window.flags.tolist(), grad_finite=bool(torch.isfinite(u.grad).all() and torch.isfinite(q.grad).all()))
print("RESULT " + json.dumps(out), flush=True)
'''


def test_coupled_flat_worlds_hold_every_contact(tmp_path):
    m192 = str(_model(tmp_path, 192, 831))
    r, _ = _py(f"MODEL = {m192!r}\nIDX = None\nZS = {list(Z_PAST)!r}\n" + HOLD)
    assert r["capacity"] == [192, 831] and r["n"] >= 8, r
    con0 = [w["sub"][0]["contacts"] for w in r["worlds"]]
    rows = [max(s["rows"] for s in w["sub"]) for w in r["worlds"]]
    assert all(c > 128 for c in con0) and max(rows) > 512, (con0, rows)
    assert all(not s["overflow"] for w in r["worlds"] for s in w["sub"]) and not any(w["held"] for w in r["worlds"]), r
    assert all(r["coupled"]) and not any(f & ~2 & 0xFFFF for f in r["adj_flags"]) and r["grad_finite"], r
    print(f"\n192/831: {r['n']} coupled flat worlds, substep 0 contacts {min(con0)} to {max(con0)}, rows up to {max(rows)}; no overflow, "
          f"none held, adjoint flags {sorted(set(r['adj_flags']))}")
    m128 = str(_model(tmp_path, 128, 511))
    r2, _ = _py(f"MODEL = {m128!r}\nIDX = {r['idx']!r}\nZS = {list(Z_PAST)!r}\n" + HOLD)   # 192/831's picks, in a 128/511 process
    assert r2["capacity"] == [128, 511] and r2["idx"] == r["idx"], r2
    assert all(w["sub"][0]["overflow"] and w["held"] for w in r2["worlds"]), r2
    print(f"128/511: the same {r2['n']} worlds overflow their first substep and are held")


REFUSE = r'''
m = dn.Model.load(FIRST)
from diffneusim.engine import engine14
print("RESULT " + json.dumps(dict(capacity=list(engine14.CAPACITY))), flush=True)
dn.Model.load(SECOND)
print("SECOND LOADED", flush=True)
'''


def test_a_process_refuses_a_second_capacity(tmp_path):
    """the capacity is built into the process's engine at its first import: another capacity's model file is refused after it (the
    cases above run each capacity in its own process for that reason), the same file is loaded again"""
    m128, m192 = str(_model(tmp_path, 128, 511)), str(_model(tmp_path, 192, 831))
    for first, second, cap in ((m128, m192, "128/511"), (m192, m128, "192/831")):
        r, p = _py(f"FIRST = {first!r}\nSECOND = {second!r}\n" + REFUSE, ok=False)
        assert r["capacity"] == [int(x) for x in cap.split("/")], r
        assert p.returncode != 0 and "SECOND LOADED" not in p.stdout, (p.stdout[-2000:], p.stderr[-3000:])
        assert "AssertionError" in p.stderr and f"X14_CAPACITY={cap!r} is set, but " in p.stderr, p.stderr[-3000:]
        assert pathlib.Path(second).name in p.stderr and "nconmax" in p.stderr, p.stderr[-3000:]
    r, p = _py(f"FIRST = {m192!r}\nSECOND = {m192!r}\n" + REFUSE)
    assert r["capacity"] == [192, 831] and "SECOND LOADED" in p.stdout, p.stdout[-2000:]
    print("\na 128/511 process refuses the 192/831 model file and a 192/831 process the 128/511 one; the same file loads again")


REF = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import soft14
from diffneusim.objects import from_model, layout_model
from diffneusim.model import read_model
P = coupled_first(m, candidates(m, ZS))
n = len(P)
d = dn.Data(m, n=n, dtype=torch.float64)
reset(m, d, P, torch.float64)
s = soft14.Soft14()
jm = read_model(MODEL)
o_, _, pp = from_model({"objects": jm["objects"], "object_pairs": jm["object_pairs"]}, s.L)
lay, oo = layout_model(o_, pp, s.nq, s.nv, s.L)
s.set_objects(lay, oo)
nqb, nvb = m.nq_body, m.nv_body
g = torch.Generator(device="cuda").manual_seed(5)
errs, ncon, conv = [], [], []
for step in range(2):
    u = 0.3 * torch.rand(n, m.nmus, generator=g, device="cuda", dtype=torch.float64)
    q0, v0, w0 = d.q.cpu().numpy(), d.v.cpu().numpy(), d.warm.cpu().numpy()
    obj = dict(q=d.q[:, nqb:].reshape(n, 1, 7).clone(), v=d.v[:, nvb:].reshape(n, 1, 6).clone(), warm=d.warm[:, nvb:].reshape(n, 1, 6).clone(),
               active=d.object_active, pk=d.object_pk, goff=d.object_goff, geoms=d.object_geoms)
    o = d.engine.control_step(d.q[:, :nqb].contiguous(), d.v[:, :nvb].contiguous(), d.warm[:, :nvb].contiguous(), d.lce, d.act, u,
                              record=True, obj=obj)
    ncon.append(o["stats"][:, :, 0].tolist())
    capped = (o["stats"][:, :, 5] > 0).any(1).cpu().numpy()
    tau = d.engine.rec["tau"].cpu().numpy()
    q1 = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1).cpu().numpy()
    v1 = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1).cpu().numpy()
    w1 = torch.cat([o["warm"], obj["warm"].reshape(n, 6)], 1)
    e, c = [], []
    for w in range(n):
        a = (q0[w], v0[w], w0[w])
        ok = not capped[w]
        for k in range(m.nsub):
            r_ = s.substep(*a, tau=np.r_[tau[k, w], np.zeros(6)])
            a = r_[:3]
            ok = ok and int(r_[3][5]) == 0
        c.append(bool(ok))
        e.append(max(float(np.abs(a[0] - q1[w]).max() / max(1.0, np.abs(q1[w]).max())),
                     float(np.abs(a[1] - v1[w]).max() / max(1.0, np.abs(v1[w]).max()))))
    errs.append(e)
    conv.append(c)
    d.q.copy_(torch.tensor(q1, device="cuda")); d.v.copy_(torch.tensor(v1, device="cuda")); d.warm.copy_(w1)
    d.lce.copy_(o["lce"]); d.act.copy_(o["a"])
print("RESULT " + json.dumps(dict(errs=errs, ncon=ncon, conv=conv)))
'''


def test_coupled_flat_steps_against_the_cpu_reference(tmp_path):
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831))!r}\nZS = {list(Z_PAST)!r}\n" + REF)
    e = np.array(r["errs"])
    c = np.array(r["conv"])
    worst = float(e[c].max())
    print(f"\n192/831, coupled flat worlds, float64 control steps against the CPU reference: {int(c.sum())} of {c.size} world-steps "
          f"converged in every substep, worst relative (q, v) there {worst:.2e}; contacts per substep (first step) "
          f"{[max(x) for x in r['ncon'][0]]}")
    assert c.sum() >= 4 and min(r["ncon"][0][w][0] for w in range(len(r["ncon"][0]))) > 128, r
    assert worst < 1e-8, r


SAME = r'''
m = dn.Model.load(MODEL)
from diffneusim.engine import engine14
CAND = candidates(m, ZS)
def window(idx, dt, check):
    """the taped window of 3 control steps from the candidates at idx, each candidate's own controls and weights whatever the batch;
    check: the window's check after the backward (refused if the adjoint flagged a world)"""
    P, n, H = [CAND[i] for i in idx], len(idx), 3
    d = dn.Data(m, n=n, dtype=dt)
    reset(m, d, P, dt)
    g = torch.Generator(device="cuda").manual_seed(1208)
    U = (0.3 * torch.rand(H, len(CAND), m.nmus, generator=g, device="cuda", dtype=torch.float64))[:, idx].to(dt)
    C = [torch.randn(len(CAND), k, generator=g, device="cuda", dtype=torch.float64)[idx].to(dt) for k in (m.nq, m.nv, m.nmus, m.nmus)]
    tape = dn.Tape(m, d, horizon=H, allow_diverged=True, capped_gradients="keep")
    tape.reset()
    ins = [d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True), d.lce.clone().requires_grad_(True), d.act.clone().requires_grad_(True)]
    us = [U[t].clone().requires_grad_(True) for t in range(H)]
    q, v, l, a, w = ins[0], ins[1], ins[2], ins[3], d.warm.clone()
    mc = torch.zeros(n, dtype=torch.int32, device="cuda")
    for t in range(H):
        q, v, l, a, w = dn.diff.step(m, tape, q, v, l, a, us[t], w)
        mc = torch.maximum(mc, d.engine.i["stats"][:, :, 0].amax(1))
    J = sum((x * c).sum() for x, c in zip((q, v, l, a), C))
    gr = torch.autograd.grad(J, ins + us)
    flags = tape.window.flags.cpu()
    if check:
        tape.reset()   # the window's check
    return dict(out=[x.detach().cpu() for x in (q, v, l, a, w)], grad=[x.cpu() for x in gr], maxcon=mc.cpu(), flags=flags,
                coupled=((d.engine.obj["crec"] & 0x7FFFFFFF) != 0).any(0).cpu())
idx = coupled_index(m, CAND) if IDX is None else list(IDX)
coupled = len(idx)
if IDX is None:   # this process sees past 128 contacts: the coupled worlds under 128 in every substep that the window accepts
    assert engine14.CAPACITY[0] > 128, engine14.CAPACITY
    keep = torch.ones(len(idx), dtype=torch.bool)
    for dt in (torch.float32, torch.float64):
        r = window(idx, dt, False)
        keep &= (r["maxcon"] < 128) & (r["flags"] == 0)
    idx = [i for i, k in zip(idx, keep.tolist()) if k]
res = dict(capacity=list(engine14.CAPACITY), n=len(idx), idx=idx)
for name, dt in (("f32", torch.float32), ("f64", torch.float64)):
    res[name] = window(idx, dt, True)
torch.save(res, OUT)
print("RESULT " + json.dumps(dict(capacity=res["capacity"], n=res["n"], idx=idx, coupled=coupled)))
'''


def _bits(x):
    return x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int64)


def test_builds_agree_on_coupled_worlds_under_128_contacts(tmp_path):
    out, idx = {}, None
    for nc, nr in ((192, 831), (128, 511)):   # 192/831 picks the worlds, 128/511 runs its picks
        f = tmp_path / f"same{nc}.pt"
        r, _ = _py(f"MODEL = {str(_model(tmp_path, nc, nr))!r}\nIDX = {idx!r}\nZS = {list(Z_UNDER)!r}\nOUT = {str(f)!r}\n" + SAME)
        assert r["capacity"] == [nc, nr] and r["n"] >= 8 and (idx is None or r["idx"] == idx), r
        if idx is None:
            picked_of = r["coupled"]
        idx = r["idx"]
        out[nc] = torch.load(f, weights_only=False)
    n = len(idx)
    for name in ("f32", "f64"):
        a, b = out[128][name], out[192][name]
        for x in (a, b):
            assert int(x["maxcon"].max()) < 128 and int(x["maxcon"].max()) > 64, x["maxcon"]
            assert all(bool(torch.isfinite(g).all()) for g in x["grad"]), name
        live = [int((g.reshape(n, -1) != 0).any(1).sum()) for g in b["grad"]]   # per input, the worlds whose gradient is not zero
        same = all(torch.equal(_bits(x), _bits(y)) for x, y in zip(a["out"] + a["grad"], b["out"] + b["grad"]))
        print(f"\n{name}: {n} of {picked_of} coupled flat worlds, of {int(a['maxcon'].min())} to {int(a['maxcon'].max())} contacts, "
              f"128/511 against 192/831: {'bit for bit' if same else 'DIFFERENT'} (the state after 3 steps and every gradient; worlds "
              f"with a non-zero gradient to q, v, lce, act, u0, u1, u2: {live})")
        assert same and min(live) > 0, live


GRAD = r'''
m = dn.Model.load(MODEL)
P = coupled_first(m, candidates(m, ZS))[:12]
n = len(P)
dt = torch.float64
d = dn.Data(m, n=n, dtype=dt)
reset(m, d, P, dt)
nqb, nvb = m.nq_body, m.nv_body
steps = 2
u = torch.full((n, m.nmus), 0.1, dtype=dt, device="cuda")
rng = np.random.default_rng(7)
cq = torch.tensor(rng.standard_normal((n, m.nq)), dtype=dt, device="cuda")
cv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
tape = dn.Tape(m, d, horizon=steps)
tape.reset()
q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
for _ in range(steps):
    x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
gq, gv = torch.autograd.grad((x[0] * cq).sum() + (x[1] * cv).sum(), (q, v))
tape.reset()
def f(qq, vv):
    lce, act, warm = d.lce.clone(), d.act.clone(), d.warm.clone()
    capped = torch.zeros(n, dtype=torch.bool, device="cuda")
    for _ in range(steps):
        obj = dict(q=qq[:, nqb:].reshape(n, 1, 7).contiguous(), v=vv[:, nvb:].reshape(n, 1, 6).contiguous(),
                   warm=warm[:, nvb:].reshape(n, 1, 6).contiguous(), active=d.object_active, pk=d.object_pk, goff=d.object_goff,
                   geoms=d.object_geoms)
        o = d.engine.control_step(qq[:, :nqb].contiguous(), vv[:, :nvb].contiguous(), warm[:, :nvb].contiguous(), lce, act, u, obj=obj)
        qq = torch.cat([o["qpos"], obj["q"].reshape(n, 7)], 1)
        vv = torch.cat([o["qvel"], obj["v"].reshape(n, 6)], 1)
        warm = torch.cat([o["warm"], obj["warm"].reshape(n, 6)], 1)
        lce, act = o["lce"].clone(), o["a"].clone()
        capped |= (o["stats"][:, :, 5] > 0).any(1)
    return (qq * cq).sum(1) + (vv * cv).sum(1), capped
dv = torch.tensor(rng.standard_normal((n, m.nv)), dtype=dt, device="cuda")
dq = torch.zeros(n, m.nq, dtype=dt, device="cuda")
dq[:, nqb:nqb + 3] = torch.tensor(rng.standard_normal((n, 3)), dtype=dt, device="cuda") * 0.01
eps = 1e-6
with torch.no_grad():
    fp, cp = f(d.q + eps * dq, d.v + eps * dv)
    fm, cm = f(d.q - eps * dq, d.v - eps * dv)
    _, c0 = f(d.q, d.v)
fd = (fp - fm) / (2 * eps)
ad = (gq * dq).sum(1) + (gv * dv).sum(1)
rel = ((ad - fd).abs() / fd.abs().clamp_min(1.0)).cpu().numpy()
capped = (c0 | cp | cm).cpu().numpy()
print("RESULT " + json.dumps(dict(rel=rel.tolist(), capped=capped.tolist(), finite=bool(torch.isfinite(ad).all() and torch.isfinite(fd).all()))))
'''


def test_coupled_flat_gradient_against_central_differences(tmp_path):
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831, iterations=50))!r}\nZS = {list(Z_PAST)!r}\n" + GRAD)
    rel, capped = np.array(r["rel"]), np.array(r["capped"])
    ok = ~capped
    print(f"\n192/831 (iterations 50), coupled flat worlds past 128 contacts, float64 over 2 control steps: {int(ok.sum())} of {rel.size} "
          f"converged; adjoint against central differences (relative) median {np.median(rel[ok]):.2e}, "
          f"p90 {np.percentile(rel[ok], 90):.2e}, max {rel[ok].max():.2e}")
    assert r["finite"] and ok.sum() >= 4
    # At MD::TOLERANCE = 1e-8, an elliptic kCone contact in zone 2 can stop early on MuJoCo's cost-improvement test (kFlagCost) with
    # ||H^-1 grad|| ~ 1e-4 on an ill-conditioned flat solve; match the other coupled elliptic suites on median/p90 and cap the tail.
    assert np.median(rel[ok]) < 1e-5 and np.percentile(rel[ok], 90) < 1e-4 and rel[ok].max() < 1e-3, rel


POISON = r'''
m = dn.Model.load(MODEL)
P = coupled_first(m, candidates(m, ZS))[:16]
n = len(P)
res = {}
for fill in ("zero", "ff"):
    d = dn.Data(m, n=n)
    reset(m, d, P, torch.float32)
    tape = dn.Tape(m, d, horizon=2, allow_diverged=True)
    tape.reset()
    rec = tape.window.rec
    (rec.view(torch.int32).fill_(-1) if fill == "ff" else rec.zero_())
    g = torch.Generator(device="cuda").manual_seed(9)
    u = (0.2 * torch.rand(n, m.nmus, generator=g, device="cuda")).requires_grad_(True)
    q, v = d.q.clone().requires_grad_(True), d.v.clone().requires_grad_(True)
    x = (q, v, d.lce.clone(), d.act.clone(), d.warm.clone())
    for _ in range(2):
        x = dn.diff.step(m, tape, x[0], x[1], x[2], x[3], u, x[4])
    gr = torch.autograd.grad(x[0].sum() + x[1].sum(), (u, q, v))
    res[fill] = [y.detach().cpu() for y in x[:2]] + [y.cpu() for y in gr]
same = all(torch.equal(a, b) for a, b in zip(res["zero"], res["ff"]))
print("RESULT " + json.dumps(dict(n=n, same=same)))
'''


def test_poisoned_tape_with_objects(tmp_path):
    r, _ = _py(f"MODEL = {str(_model(tmp_path, 192, 831))!r}\nZS = {[Z_PAST[0], Z_UNDER[0]]!r}\n" + POISON)
    print(f"\n192/831, {r['n']} coupled worlds past and under 128 contacts: a tape of 0xFF bytes against a zeroed one: "
          f"{'bit for bit' if r['same'] else 'DIFFERENT'}")
    assert r["n"] >= 8 and r["same"], r
